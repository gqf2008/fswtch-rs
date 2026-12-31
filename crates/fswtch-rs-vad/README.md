# fswtch-rs-vad

Standalone voice-activity detection, **no FreeSWITCH symbols**, no `fswtch-rs` / `fswtch-rs-sys`
dependency — safe to link from any host (a cdylib module, a CLI, a server). Three engines behind
Cargo features:

- **`silero` (default) — `SileroVad`**: **Silero VAD v5/v6** (`silero_vad.onnx`, 16 kHz branch) in
  pure Rust. **No ML runtime** (no `candle`, no ONNX Runtime, no C++). The model runtime (ONNX
  weight reader + Silero inference graph) is ported from
  [`tinyasr`](https://github.com/dkaraush/tinyasr) `src/onnx.rs` + `src/vad.rs` (Apache-2.0); weights
  are parsed straight out of the ONNX protobuf and evaluated with a small dense-matrix kernel.
- **`earshot` (default) — `EarshotVad`**: the model-less pure-Rust earshot VAD, migrated from
  the former `fswtch_rs::VadEngine::Earshot` backend. 256-sample (16 ms) frames;
  `VadParams::earshot_default()` mirrors the old FreeSWITCH-style hysteresis (~208 ms onset,
  ~512 ms trailing silence, `end_silence_ratio = 1.0`).
- **`firered` (opt-in) — `FireRedVad`**: the previous FireRedVAD-Stream-VAD DFSMN engine on
  `candle` (CPU; `metal` feature for Metal). Kept for existing consumers and the 25 ms
  (400-sample) frame contract. Enable with
  `fswtch-rs-vad = { version = "0.19", features = ["firered"] }` (add `metal` for GPU).

All engines share `VadEvent`, `SpeechClip`, `VadParams` and the pure-Rust endpoint state machine.

## What it does

Frame-by-frame endpoint detection over 16 kHz mono PCM. Each call to
[`SileroVad::detect_frame`](src/silero_vad.rs) returns the next [`VadEvent`], if any:

- **`SpeechStarted`** — a long-enough run of speech just began (voice chunks first reached
  `min_voice_frames`). Fires at the *onset*, not when speech ends.
- **`SpeechEnded(SpeechClip)`** — the utterance ended (trailing-silence ratio crossed
  `end_silence_ratio`). Carries the full segment PCM.

These are **facts, not decisions.** Whether a `SpeechStarted` is a barge-in depends on whether the
consumer is currently playing TTS, dialogue state, etc. — that judgment belongs to the caller
(e.g. an AI-seat endpoint module, downstream in `vox-seat`), not here.

```text
user starts talking
  → [] … []                          (voice chunks accumulating, < min_voice_frames)
  → [SpeechStarted]                    (onset: min_voice_frames reached)
  → [] … []                          (user keeps talking)
  → [SpeechEnded(SpeechClip)]          (trailing silence crosses end_silence_ratio)
```

## Scope & non-goals

- **16 kHz branch only (Silero).** Silero's ONNX file also carries an 8 kHz branch; this crate
  implements the 16 kHz one. Feed it 16 kHz mono PCM (the helper entry points decode/resample).
- **No AEC.** Echo cancellation is assumed to be handled at the terminal. Feed already-cleaned mic
  PCM.
- **CPU only for Silero, no extra runtime.** The graph is tiny (~0.6 M multiply-adds per 32 ms
  chunk), so plain portable Rust loops meet the real-time budget without SIMD intrinsics or a GPU
  backend. FireRedVad is the candle engine (CPU by default, `metal` opt-in).
- **Not the same surface as `fswtch_rs::Vad`.** `fswtch_rs::Vad` unifies engines behind one enum and
  therefore always references `switch_vad_*` symbols; this crate references zero. They are
  complementary, not interchangeable.

## Usage

```rust
use fswtch_rs_vad::{SileroVad, VadEvent, VadParams};

// SileroVad::new uses VadParams::silero_default(): min_voice_frames=6 ⇒ ~192 ms SpeechStarted
// latency at Silero's 32 ms chunk cadence. Override onset/endpoint latency via VadParams.
let mut vad = SileroVad::new("/path/to/silero_vad.onnx")?;

// Feed 16 kHz mono i16 PCM of ANY length — input is buffered internally to the model's
// 512-sample (32 ms) chunk, so FreeSWITCH's 320-sample (20 ms) frames work directly.
let frame: [i16; 320] = /* … from mic / RTP / file … */;
for ev in vad.detect_frame(&frame)? {
    match ev {
        VadEvent::SpeechStarted => { /* downstream decides: barge-in? */ }
        VadEvent::SpeechEnded(clip) => { /* clip.samples → ASR/LLM */ }
    }
}
```

`VadParams::default()` keeps the legacy FireRedVAD 25 ms-frame values (8 / 15) so existing
`FireRedVad` callers keep their timing; `VadParams::silero_default()` has the 32 ms-tuned values
(6 / 12) used by `SileroVad::new` / `SileroVad::from_onnx_bytes`.

`VadParams` also carries the false-trigger knobs: raise `threshold` toward 0.7 to reject
low-confidence background speech, set `smooth_window_size` to 3–5 (chunks ≈ 96–160 ms) so a lone
probability spike (cough, click) never counts as a voice chunk, and set `min_speech_rms`
(e.g. 0.01, normalized [-1,1] scale) to hard-gate quiet far-field chunks to silence.

`SileroVad::new` accepts either the `silero_vad.onnx` file or a directory containing it;
`SileroVad::from_onnx_bytes` loads the ONNX bytes directly. Both Silero VAD v5 and v6 files are
recognized (v6 prefixes its 16 kHz weights with `16k/`, v5 with `If_0_then_branch__Inline_0__`).

### One model, many concurrent sessions

Both engines work this way: the model handle is `Send + Sync` and read-only during inference
(`SileroModel::chunk` and `DetectModel::forward` take `&self`), while every session owns its own
mutable state — LSTM `h`/`c` + context for Silero, FSMN caches for FireRed, plus endpoint
detector and PCM buffers. One loaded model can drive any number of concurrent calls/threads:

```rust
use std::sync::Arc;
use fswtch_rs_vad::{SileroModel, SileroVad, VadParams};

let model = Arc::new(SileroModel::from_file("/path/to/silero_vad.onnx")?);
// Per call / per media thread:
let mut vad = SileroVad::from_model(model.clone(), VadParams::silero_default())?;
// Or clone the handle from an existing session: `vad.shared_model()`.
```

Under `firered` the same shape is `FireRedModel::from_path(dir)` +
`FireRedVad::from_model(Arc<FireRedModel>, VadParams::default())` / `FireRedVad::shared_model()`.

Streaming entry points for non-16 kHz / non-mono / raw-byte input:
[`detect_frame_f32`](src/silero_vad.rs) (down-mixes + resamples f32 PCM) and
[`detect_frame_bytes`](src/silero_vad.rs) (decodes WAV/MP3 via symphonia, then resamples). Offline
whole-file slicing: [`detect_file`](src/silero_vad.rs).

## Features

| Feature | Default | What it enables |
| --- | --- | --- |
| `silero` | yes | `SileroVad`, `SileroModel`, `VadState`, `CHUNK`, `SAMPLE_RATE`, `FRAME_LENGTH_SAMPLE` (no extra deps) |
| `earshot` | yes | `EarshotVad`, `EARSHOT_FRAME_LENGTH_SAMPLE`, `EARSHOT_SAMPLE_RATE` (depends on the `earshot` crate) |
| `firered` | no | `FireRedModel`, `FireRedVad` (candle-core / candle-nn / kaldi-native-fbank / serde); old modules backed by `firered_audio` |
| `metal` | no | Metal acceleration for `firered` (implies `firered`) |

## Porting lineage

Silero runtime (`onnx.rs` weight reader, `silero.rs` inference graph, `kernels.rs` dense matmul,
`silero_vad.rs` streaming driver) is ported from tinyasr's `src/onnx.rs` + `src/vad.rs`. The shared
`endpoint.rs` state machine comes from the crate's earlier FireRedVAD port (retuned for each
engine's frame size). The earshot engine (`earshot_vad.rs`) was migrated from `fswtch_rs::Vad`,
where it used to be `VadEngine::Earshot`; FireRedVAD itself lives in `firered/` behind the
`firered` feature. The public `audio` module is the candle-free windowed-sinc resampler + symphonia
decode; FireRed's candle-based helpers stay in `firered_audio` under `firered`.

## License

MIT. Model runtime port derived from [`tinyasr`](https://github.com/dkaraush/tinyasr) (Apache-2.0),
which derives from [`tiny-cpm`](https://github.com/jhqxxx/tiny-cpm) / [`aha`](https://github.com/jhqxxx/aha).
Silero VAD itself is MIT (`snakers4/silero-vad`).
