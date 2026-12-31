# fswtch-rs-turn

Standalone streaming **turn-taking** inference for
[`isocue/isocue-turn-adapt`](https://huggingface.co/isocue/isocue-turn-adapt)
(`conv.dyad_turn_adapt.v1`) in pure Rust: **no ML runtime** (no ONNX Runtime, no `candle`, no
C++), **no FreeSWITCH symbols**, no `fswtch-rs` / `fswtch-rs-sys` / `fswtch-rs-vad`
dependency — safe to link from any host (a cdylib module, a CLI, a server).

The model hears **both sides** of a call (the user and the agent's own voice) in 16 kHz
float32 PCM and answers every **10 ms** — causal, zero look-ahead — with four probabilities:

| Output | Meaning |
| --- | --- |
| `take_floor` | The user's turn is over and a reply is wanted now |
| `floor_elsewhere` | The user's last sound was a listener's "mhm", or the partner has the floor |
| `user_speech` | Active user speech |
| `partner_speech` | Active agent speech |

It adapts to the speaker's pacing through its own state tensors; they start at zero, live only
in the stream value, and `reset()` clears them. Nothing is stored or written out.

The ONNX file is read straight out of its protobuf and executed by a small interpreter of the
operators the graph uses (the ONNX reader follows `fswtch-rs-vad`'s Silero reader, which is
adapted from tinyasr's `src/onnx.rs`, Apache-2.0). Both released files work: `model_fp32.onnx`
(float32) and `model_int8.onnx` (dynamic-quantized weights).

## Weights

The Apache-2.0 model is **not vendored** — download it from Hugging Face and keep the SHA-256
in check (the model card lists them):

| File | Size | SHA-256 |
| --- | --- | --- |
| `model_fp32.onnx` | 3.14 MB | `451d30b4428b98c1a77f3d203a7231a18611556d39595551594d333c33f87d5c` |
| `model_int8.onnx` | 1.61 MB | `e0ec80be4a66afbddf5f4ea17c4508d10dd5eccb84d30921fa31dd83743335ff` |

Prefer `model_fp32.onnx` when reproducibility matters: the INT8 file quantizes activations
at run time, so the same audio gives slightly different probabilities from binary to binary
(ONNX Runtime's own fused INT8 kernels differ from the plain operator order by up to ~0.01 on
the test signal), the same caveat the model card notes for Apple Silicon vs x86.

## Usage

```rust
use std::sync::Arc;
use fswtch_rs_turn::{TurnAdapt, TurnAdaptModel};

// Load once (Send + Sync) and share it across every call / media thread.
let model = Arc::new(TurnAdaptModel::from_file("/path/to/model_fp32.onnx")?);
let mut turns = TurnAdapt::new(model);

// 20 ms frames of 16 kHz float32 mono: the user's mic and the agent's own voice.
let (user_frame, partner_frame): ([f32; 320], [f32; 320]) = (/* … */ [0.0; 320], [0.0; 320]);
for step in turns.push(&user_frame, &partner_frame)? {
    if step.probs.take_floor > 0.7 {
        // the user has finished: a reply is wanted
    }
}
```

- `push(user, partner)` takes 16 kHz float32 mono per side in pieces of **any** length and
  buffers them: one step (10 ms) is 160 samples per side (`HOP_SAMPLES`), so a FreeSWITCH
  320-sample (20 ms) frame gives two steps. Read `take_floor` / `floor_elsewhere` in the
  silence after a sound of the user's.
- `push_stereo(interleaved)` takes one `[user0, partner0, user1, partner1, …]` signal — the
  model input `pcm [1, 320]` is exactly one 10 ms hop of it.
- The **user's audio is the clock**: partner audio pushed ahead waits; when the partner is
  behind, silence stands in for the missing stretch (`push(&[], partner_audio)` only
  buffers). A step that fails inside the model (a non-finite audio sample, or a bad graph
  output) closes the stream (`is_closed()`) until `reset()` — partial state is never reused.
- One model handle serves many streams: weights are read-only, every bit of mutable state
  lives in the `TurnAdapt` value.

## Reply policy

`TurnPolicy` is the Python SDK's policy state machine (`isocue.turn_adapt.TurnPolicy`), ported
with the same defaults and step constants (`threshold` 0.7, `action_delay_ms` 200,
`timeout_ms` 2000, `pause_start_threshold` 0.5; `TurnPolicyParams`). Feed it the rows in order
and read the decisions that changed:

```rust
use fswtch_rs_turn::{TurnEvent, TurnPolicy};

let mut policy = TurnPolicy::default();
for decision in turns.push_with_policy(&mut policy, &user_frame, &partner_frame)? {
    match decision.event {
        TurnEvent::Wait => { /* the user is talking: listen */ }
        TurnEvent::TakeFloor => { /* reply now */ }
        TurnEvent::BackchannelHold => { /* "mhm" or the partner' floor: let the agent talk on */ }
    }
}
```

`TurnDecision` carries the row's `track_id` / `step_idx` / `pts_us`, the user's `pause_us`,
and the `take_floor` / `floor_elsewhere` probabilities it was read from. `reset()` forgets
every track, and rows whose `step_idx` is not consecutive start a fresh track by themselves.
`TurnPolicy::push(&rows)` and `push_step(&row)` are the slice / single-row forms for track 0.
One policy can serve several streams: `push_track(track_id, &rows)` / `push_step_track`
keep each track's state apart and may be interleaved in any order.

## Live audio

`push_live(user, partner, now_us)` is `push` for a call as it happens, each side's frames
arriving on their own clock (`now_us` is the caller's monotonic clock in microseconds):

- a user track more than 200 ms overdue (muted or packets lost) has silence stand in for it
  until it comes back;
- partner audio that stays 200 ms ahead of the user's skips forward to the user's clock;
- a gap without a push is taken for a busy program, not a silent user (patience stands still
  for up to 100 ms, and a 2 s gap means the user has gone silent).

`cut_partner()` drops the partner audio still waiting for the user's (after an interruption)
and `advance_clock(steps)` moves the step counter over a gap the model does not hear. The
rules are the SDK's `live=True` push, checked against it on a scripted fake clock.

## Rate and channel conversion

`push_resampled(user, partner, sample_rate, channels)` down-mixes each side's interleaved
channels and converts any rate to 16 kHz with `Resampler` — a stateful polyphase
windowed-sinc converter (the SDK's design: Kaiser window beta 9, 16 zero crossings, cutoff
0.97) that keeps its history across calls, so the rows are the same however the input is
chunked (with `channels > 1` each push must hold whole interleaved frames; a partial frame is
refused). `Resampler` is public for callers that convert on their own. There is no echo
cancellation and no WAV/MP3 decoding.

## Scope & non-goals

- **No AEC, no audio decoding — by design, not a gap.** Echo cancellation belongs to
  `fswtch-rs-apm` (WebRTC AEC3) and decoding to the caller (or `fswtch-rs-vad`'s `audio`
  helpers); this crate takes float samples per side. The model expects separated or
  echo-cancelled tracks, and its own card notes degraded accuracy on noisy narrowband phone
  lines (tune thresholds on live calls).
- **No VAD replacement.** `fswtch-rs-vad` reports speech facts (`SpeechStarted` /
  `SpeechEnded`, 16 kHz mono); this crate answers the turn-taking question over both sides.

## Performance

About 0.3 ms per 10 ms step on one CPU core (release build, Apple Silicon, 3000-step stream):
fp32 mean ~310 µs (p99 ~350 µs), INT8 mean ~330 µs — on par with ONNX Runtime 1.32 on the same
CPU (single thread: ~290 µs). The 10 ms budget leaves ~30× headroom; one step takes ~20 ms in
an unoptimised debug build, so run deployable builds with `--release`. Plain portable Rust
loops — no hand-written SIMD, no ML runtime. Load time ~2 ms; a stream's state is 74 KB.

Where the speed comes from: the interpreter compiles the graph once (slot indices, no
hashing), folds constant transposed Gemm weights (`[N, K]` → `[K, N]`) and the INT8 weights
(`b − b_zero_point` as int32) into the loaded constants, and runs each dense product as an
outer-product loop whose inner loop walks independent output columns (vectorisable, no
reduction chain). Scalar / trailing-broadcast element-wise shapes and single-axis slices take
contiguous fast paths; uniform-shape operators run straight over the buffers.

## Tests

The unit tests (operators, tensor helpers, and the reply policy against the Python SDK's
transitions) need no weights. The golden model tests compare 100 steps against rows produced
by ONNX Runtime 1.32 and run only when `FSWTCH_RS_TURN_MODEL` names a model file:

```sh
FSWTCH_RS_TURN_MODEL=/path/to/model_fp32.onnx cargo test -p fswtch-rs-turn
FSWTCH_RS_TURN_MODEL=/path/to/model_int8.onnx cargo test -p fswtch-rs-turn
```
