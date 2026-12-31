//! `fswtch-rs-vad` — standalone streaming VAD inference, no FreeSWITCH symbols.
//!
//! Three engines, selected by Cargo feature:
//!
//! - **`silero` (default) — `SileroVad`**: Silero VAD v5/v6, 16 kHz branch of
//!   `silero_vad.onnx`, in pure Rust. Weights are parsed straight out of the ONNX protobuf
//!   (`onnx`) and evaluated with a tiny dense-matrix kernel — no `candle`, no ONNX Runtime, no
//!   C++. The model graph is a STFT convolution → magnitude → 4 convolutions → LSTM cell →
//!   linear → sigmoid, returning one speech probability per 512-sample (32 ms) chunk.
//! - **`earshot` (default) — `EarshotVad`**: the model-less pure-Rust earshot VAD, migrated
//!   from the former `fswtch_rs::VadEngine::Earshot` backend. 256-sample (16 ms) frames;
//!   `VadParams::earshot_default()` reproduces the old FreeSWITCH-style hysteresis (~208 ms
//!   onset, ~512 ms trailing silence).
//! - **`firered` (opt-in) — `FireRedVad`**: the FireRedVAD-Stream-VAD DFSMN model on candle
//!   (CPU by default; the `metal` feature opts into Metal). Kept for existing consumers and for
//!   the original 25 ms (400-sample) frame contract. All engines share [`VadEvent`],
//!   [`SpeechClip`], [`VadParams`] and the pure-Rust endpoint state machine.
//!
//! # Scope & non-goals
//!
//! - **No `fswtch-rs` / `fswtch-rs-sys` dependency.** Unlike `fswtch_rs::Vad` (which unifies
//!   engines behind one enum and therefore always drags in `switch_vad_*` symbols), this crate
//!   references zero FreeSWITCH symbols. It is safe to link from any host.
//! - **No AEC.** Echo cancellation is assumed to be handled at the terminal / device. Feed it
//!   already-cleaned mic PCM.
//! - **Facts, not decisions.** The detector reports [`VadEvent`]s (`SpeechStarted`, `SpeechEnded`).
//!   Whether a `SpeechStarted` constitutes a *barge-in* is a downstream business judgment (it
//!   depends on whether TTS is currently playing, dialogue state, etc.) and lives in the consumer,
//!   not here.
//! - **16 kHz only for Silero.** Silero's ONNX file also carries an 8 kHz branch; this crate
//!   implements the 16 kHz one. Feed 16 kHz mono PCM (the `detect_frame_*` helpers resample).
//! - **One model, many concurrent sessions (Silero / FireRed).** `SileroModel` and `FireRedModel`
//!   are `Send + Sync`; weight inference takes `&self` and all mutable state (Silero LSTM
//!   `h`/`c` + context, FireRed FSMN caches, endpoint detector, PCM buffers) lives in each
//!   `SileroVad` / `FireRedVad` session. Load weights once into an `Arc<…Model>` and create
//!   per-call / per-stream sessions with `SileroVad::from_model` / `FireRedVad::from_model` (or
//!   clone `shared_model()` from an existing session).
//!
//! # Event model
//!
//! `SileroVad::detect_frame` (or `EarshotVad` / `FireRedVad`) feeds 16 kHz mono `i16` PCM of
//! **any length** — input is buffered internally to the model chunk size (512 samples / 32 ms for
//! Silero, 256 samples / 16 ms for earshot, 400 samples / 25 ms for FireRed), so
//! FreeSWITCH-typical 320-sample (20 ms) frames work
//! directly. It returns a `Vec<VadEvent>` (usually empty; a very short utterance can produce both
//! `SpeechStarted` and `SpeechEnded` on the same call). Over the life of one speech utterance the
//! sequence is:
//!
//! ```text
//! user starts talking
//!   → [] … []                          (voice chunks accumulating, < min_voice_frames)
//!   → [SpeechStarted]                    (voice chunks first reach min_voice_frames)
//!   → [] … []                          (user keeps talking)
//!   → [SpeechEnded(SpeechClip)]          (trailing-silence ratio crosses end_silence_ratio)
//! ```
//!
//! `SpeechStarted` fires at the *onset*; `SpeechEnded` fires when the utterance *finishes* and
//! carries the full segment PCM. `min_voice_frames` and `look_back_frames` are counted in engine
//! chunks: [`VadParams::default`] holds the legacy FireRedVAD 25 ms values (8 / 15),
//! [`VadParams::silero_default`] holds the 32 ms Silero values (6 / 12) used by `SileroVad::new`
//! and `SileroVad::from_onnx_bytes`, and [`VadParams::earshot_default`] holds the 16 ms earshot
//! values (13 / 32, `end_silence_ratio = 1.0`) used by `EarshotVad::new`.
//!
//! # Porting lineage
//!
//! Silero runtime (`onnx.rs` weight reader, `silero.rs` inference graph, `kernels.rs` dense matmul,
//! `silero_vad.rs` streaming driver) is ported from [`tinyasr`](https://github.com/dkaraush/tinyasr)
//! `src/onnx.rs` + `src/vad.rs` (Apache-2.0). The FireRedVAD engine (`firered/`) is the previous
//! candle port, retained behind the `firered` feature. The earshot engine (`earshot_vad.rs`) was
//! moved here from `fswtch_rs::Vad` and uses the same `endpoint.rs` state machine. All engines
//! share `endpoint.rs`.

#![cfg_attr(
    not(any(feature = "silero", feature = "earshot", feature = "firered")),
    allow(dead_code)
)]

pub mod audio;
mod endpoint;

#[cfg(feature = "earshot")]
mod earshot_vad;

#[cfg(feature = "silero")]
mod kernels;
#[cfg(feature = "silero")]
mod onnx;
#[cfg(feature = "silero")]
mod silero;
#[cfg(feature = "silero")]
mod silero_vad;

#[cfg(feature = "firered")]
#[path = "firered/config.rs"]
pub mod config;
#[cfg(feature = "firered")]
#[path = "firered/conv.rs"]
pub mod conv;
#[cfg(feature = "firered")]
#[path = "firered/vad.rs"]
mod fire_red;
#[cfg(feature = "firered")]
#[path = "firered/audio.rs"]
pub mod firered_audio;
#[cfg(feature = "firered")]
#[path = "firered/model.rs"]
pub mod model;
#[cfg(feature = "firered")]
#[path = "firered/processor.rs"]
pub mod processor;
#[cfg(feature = "firered")]
#[path = "firered/tensor_utils.rs"]
pub mod tensor_utils;

pub use endpoint::{SpeechClip, VadEvent, VadParams};

#[cfg(feature = "earshot")]
pub use earshot_vad::{EARSHOT_FRAME_LENGTH_SAMPLE, EARSHOT_SAMPLE_RATE, EarshotVad};
#[cfg(feature = "firered")]
pub use fire_red::{FireRedModel, FireRedVad};
#[cfg(feature = "silero")]
pub use silero::{CHUNK, SAMPLE_RATE, SileroModel, VadState};
#[cfg(feature = "silero")]
pub use silero_vad::{FRAME_LENGTH_SAMPLE, SileroVad};
