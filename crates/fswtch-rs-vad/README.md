# fswtch-rs-vad

Standalone Rust voice-activity detection for the FireRedVAD-Stream-VAD model, built on
[`candle`](https://crates.io/crates/candle-core) (0.11). **No FreeSWITCH symbols**, no `fswtch-rs` /
`fswtch-rs-sys` dependency — safe to link from any host (a cdylib module, a CLI, a server).

Ported from [`tiny-cpm`](https://github.com/jhqxxx/tiny-cpm) `src/models/fire_red_vad/`, which
itself was ported from [`aha`](https://github.com/jhqxxx/aha).

## What it does

Frame-by-frame endpoint detection over 16 kHz mono PCM. Each call to
[`FireRedVad::detect_frame`](src/vad.rs) returns the next [`VadEvent`], if any:

- **`SpeechStarted`** — a long-enough run of speech just began (voice frames first reached
  `min_voice_frames`). Fires at the *onset*, not when speech ends.
- **`SpeechEnded(SpeechClip)`** — the utterance ended (trailing-silence ratio crossed
  `end_silence_ratio`). Carries the full segment PCM.

These are **facts, not decisions.** Whether a `SpeechStarted` is a barge-in depends on whether the
consumer is currently playing TTS, dialogue state, etc. — that judgment belongs to the caller
(e.g. an AI-seat endpoint module, downstream in `vox-seat`), not here.

```text
user starts talking
  → [] … []                          (voice frames accumulating, < min_voice_frames)
  → [SpeechStarted]                    (onset: min_voice_frames reached)
  → [] … []                          (user keeps talking)
  → [SpeechEnded(SpeechClip)]          (trailing silence crosses end_silence_ratio)
```

## Scope & non-goals

- **Stream VAD only.** The non-stream `FireRedVAD-VAD` and `AED` checkpoints are not loaded. The
  stream model is fully causal (`n2 = 0`, no lookahead).
- **No AEC.** Echo cancellation is assumed to be handled at the terminal. Feed already-cleaned mic
  PCM.
- **CPU by default.** No `metal` feature on; inference runs on the candle CPU backend (the DFSMN is
  small — `h=256`, 8 FSMN blocks). Opt into GPU with the `metal` feature (requires the Metal
  toolchain).
- **Not the same surface as `fswtch_rs::Vad`.** `fswtch_rs::Vad` unifies engines behind one enum and
  therefore always references `switch_vad_*` symbols; this crate references zero. They are
  complementary, not interchangeable.

## Usage

```rust
use fswtch_rs_vad::{FireRedVad, VadEvent, VadParams};

// Default onset gate is tuned for barge-in (min_voice_frames=8 ⇒ ~200 ms SpeechStarted latency;
// aha's stream default is 30). Override onset/endpoint latency via VadParams.
let mut vad = FireRedVad::new("/path/to/FireRedVAD-Stream-VAD")?;

// Feed 16 kHz mono i16 PCM of ANY length — input is buffered internally to the model's
// 400-sample (25 ms) frame, so FreeSWITCH's 320-sample (20 ms) frames work directly.
let frame: [i16; 320] = /* … from mic / RTP / file … */;
for ev in vad.detect_frame(&frame)? {
    match ev {
        VadEvent::SpeechStarted => { /* downstream decides: barge-in? */ }
        VadEvent::SpeechEnded(clip) => { /* clip.samples → ASR/LLM */ }
    }
}
```

`VadParams` also carries the false-trigger knobs (all default to verbatim aha behavior):
raise `threshold` toward 0.7 to reject low-confidence background speech, set
`smooth_window_size` to 3–5 (frames) so a lone probability spike (cough, click) never counts
as a voice frame, and set `min_speech_rms` (e.g. 0.01, normalized [-1,1] scale) to hard-gate
quiet far-field frames to silence.

The model directory must contain `model.safetensors` + `cmvn.json` (the
[FireRedVAD-Stream-VAD](https://modelscope.cn/models/jiangjiangaha/FireRedVAD-Stream-VAD) layout).
Torch `.pth.tar` checkpoints are not loadable.

Streaming entry points for non-16 kHz / non-mono / raw-byte input:
[`detect_frame_f32`](src/vad.rs) (resamples f32 PCM) and
[`detect_frame_bytes`](src/vad.rs) (decodes WAV/MP3 via symphonia). Offline whole-file slicing:
[`detect_file`](src/vad.rs).

## Porting lineage

Model math (`model.rs`, `processor.rs`, `config.rs`) is verbatim from aha/tiny-cpm. The `vad.rs`
framing loop is extended to surface the onset crossing as `SpeechStarted` — aha/tiny-cpm's
`detect_frame` silently returned `None` there (it only reported utterance *end*). Shared helpers
(`conv.rs`, `tensor_utils.rs`, `audio.rs`) are vendored from aha's `common/modules.rs` and
`utils/{tensor_utils,audio_utils}.rs`, trimmed to only what FireRedVAD reaches.

## License

MIT. Model ports are derived from [`aha`](https://github.com/jhqxxx/aha) (Apache-2.0).
