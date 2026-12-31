//! `fswtch-rs-turn` — standalone streaming **turn-taking** inference for
//! [`isocue-turn-adapt`](https://huggingface.co/isocue/isocue-turn-adapt) (`conv.dyad_turn_adapt.v1`),
//! in pure Rust, with no FreeSWITCH symbols.
//!
//! The model hears **both sides** of a call (the user and the agent) in 16 kHz float32 PCM and
//! answers every 10 ms — causal, zero look-ahead — with four probabilities:
//! `take_floor` (the user's turn is over, a reply is wanted), `floor_elsewhere` (the user's last
//! sound was a listener's "mhm", or the partner has the floor), `user_speech` and
//! `partner_speech`. It adapts to the speaker's pacing through its own state tensors, which
//! start at zero, live only in the stream value ([`TurnAdapt`]) and are cleared by `reset()` —
//! nothing is stored or written out.
//!
//! # What it is not
//!
//! - **No FreeSWITCH dependency** (`fswtch-rs` / `fswtch-rs-sys` / `switch_*` symbols) and no
//!   `fswtch-rs-vad` dependency: safe to link from any host, like `fswtch-rs-vad`. The
//!   companion VAD crate reports speech facts (`SpeechStarted`/`SpeechEnded`); this crate
//!   answers the turn-taking question on top, and ports the Python SDK's reply policy
//!   ([`TurnPolicy`] → [`TurnDecision`] / [`TurnEvent`]) along with the model.
//! - **No ML runtime.** The ONNX file is read straight out of its protobuf (`onnx`) and its
//!   graph is executed by a small interpreter of the ~40 operators the graph uses
//!   (`ops`, `program`) — no ONNX Runtime, no `candle`, no C++. Both released files are
//!   supported: `model_fp32.onnx` (float32) and `model_int8.onnx` (dynamic-quantized
//!   weights, `DynamicQuantizeLinear` + `MatMulInteger`). The float32 file reproduces the
//!   reference rows to within float rounding; the INT8 file's activations are quantized at
//!   run time, so its probabilities differ from ONNX Runtime's fused INT8 kernels by up to
//!   ~0.01 on a noisy signal — prefer float32 when reproducibility matters.
//! - **Audio at other rates in, but no AEC and no decoding — out of scope by design.**
//!   [`TurnAdapt::push`] takes 16 kHz float32 mono per side; [`TurnAdapt::push_resampled`]
//!   down-mixes channels and converts any rate with [`Resampler`] (a stateful polyphase
//!   windowed-sinc converter with the SDK's design, chunk-invariant across calls; pass whole
//!   interleaved frames when `channels > 1`). Echo
//!   cancellation belongs to `fswtch-rs-apm` and decoding to the caller: the model expects
//!   the two tracks separated or echo-cancelled, and the agent's own voice goes to `partner`.
//! - **Weights are supplied by the caller** ([`TurnAdaptModel::from_file`] /
//!   [`TurnAdaptModel::from_onnx_bytes`]) — the Apache-2.0 model is downloaded from Hugging
//!   Face (its card lists the SHA-256 of each file) and is not vendored here. Load it once
//!   into an `Arc` and run any number of [`TurnAdapt`] streams over it.
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use fswtch_rs_turn::{TurnAdapt, TurnAdaptModel};
//!
//! let model = Arc::new(TurnAdaptModel::from_file("/path/to/model_fp32.onnx")?);
//! let mut turns = TurnAdapt::new(model);
//! // 20 ms frames of 16 kHz float32 mono: the user's mic, and the agent's own voice
//! let (user_frame, partner_frame) = ([0.0f32; 320], [0.0f32; 320]);
//! for step in turns.push(&user_frame, &partner_frame)? {
//!     if step.probs.take_floor > 0.7 {
//!         // the user has finished: a reply is wanted
//!     }
//! }
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! # Reply policy
//!
//! [`TurnPolicy`] ports the SDK's `TurnPolicy`: feed it the rows in order and read the
//! decisions that changed — [`TurnEvent::Wait`] while the user talks, [`TurnEvent::TakeFloor`]
//! when a reply is wanted, [`TurnEvent::BackchannelHold`] when the floor is the partner's (an
//! "mhm", or the agent itself talking). [`TurnPolicyParams`] carries the SDK's four settings
//! (`threshold` 0.7, `action_delay_ms` 200, `timeout_ms` 2000, `pause_start_threshold` 0.5).
//! One policy can serve several streams: [`TurnPolicy::push_track`] takes a `track_id` and
//! keeps each track's state apart ([`TurnDecision::track_id`] says which one decided).
//!
//! ```no_run
//! use std::sync::Arc;
//! use fswtch_rs_turn::{TurnAdapt, TurnAdaptModel, TurnEvent, TurnPolicy};
//!
//! let model = Arc::new(TurnAdaptModel::from_file("/path/to/model_fp32.onnx")?);
//! let mut turns = TurnAdapt::new(model);
//! let mut policy = TurnPolicy::default();
//! # let (user_frame, partner_frame) = ([0.0f32; 320], [0.0f32; 320]);
//! for decision in turns.push_with_policy(&mut policy, &user_frame, &partner_frame)? {
//!     match decision.event {
//!         TurnEvent::Wait => { /* the user is talking: listen */ }
//!         TurnEvent::TakeFloor => { /* reply now */ }
//!         TurnEvent::BackchannelHold => { /* "mhm" or the partner's floor: let the agent talk on */ }
//!     }
//! }
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! # Live audio
//!
//! [`TurnAdapt::push`] takes both sides of the same stretch of time. When the sides arrive
//! in frames of their own (the user's mic and the agent's playback on two clocks),
//! [`TurnAdapt::push_live`] takes the wall-clock time of each push and applies the SDK's
//! live rules: a user track more than 200 ms overdue has silence stand in for it, and partner
//! audio that stays 200 ms ahead of the user's skips forward. [`TurnAdapt::cut_partner`]
//! drops the partner audio still waiting for the user's (after an interruption), and
//! [`TurnAdapt::advance_clock`] moves the step counter over a gap without hearing audio.
//!
//! # Performance
//!
//! About 0.3 ms per 10 ms step on one CPU core (release build, Apple Silicon; fp32 ~310 µs,
//! INT8 ~330 µs — on par with ONNX Runtime's single-thread CPU kernels), ~2 ms to load. Run
//! deployable builds with `--release`: a debug build takes ~20 ms per step.
//!
//! # Audio contract
//!
//! One step is 10 ms: [`HOP_SAMPLES`] (160) samples per side at [`SAMPLE_RATE`] (16 kHz),
//! interleaved user/partner as [`PCM_SAMPLES`] (320) floats — the model input `pcm [1, 320]`.
//! [`TurnAdapt::push`] takes the two sides separately in pieces of any length and buffers
//! them (FreeSWITCH's 320-sample 20 ms frames work directly, two steps per frame);
//! [`TurnAdapt::push_stereo`] takes one interleaved signal, [`TurnAdapt::push_resampled`]
//! audio at another rate or with several channels per side.
//!
//! # Porting lineage
//!
//! The ONNX protobuf reader (`onnx`) follows `fswtch-rs-vad`'s Silero weight reader, itself
//! adapted from [`tinyasr`](https://github.com/dkaraush/tinyasr) `src/onnx.rs` (Apache-2.0);
//! the graph contract, the step semantics, the reply policy and the resampler's design follow
//! the Isocue SDK's `isocue.turn_adapt` / `isocue.resample` (Apache-2.0). The model weights
//! are the work of Isocue and its attributed sources.

mod model;
mod onnx;
mod ops;
mod policy;
mod program;
mod resample;
mod tensor;
mod turn;

pub use model::{PRODUCER_ID, TurnAdaptModel};
pub use policy::{TurnDecision, TurnEvent, TurnPolicy, TurnPolicyParams};
pub use resample::Resampler;
pub use turn::{
    HEADS, HOP_SAMPLES, PCM_SAMPLES, SAMPLE_RATE, STEP_US, TurnAdapt, TurnProbs, TurnStep,
};
