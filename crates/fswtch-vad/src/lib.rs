//! `fswtch-vad` — FireRedVAD-Stream-VAD inference, standalone (no FreeSWITCH symbols).
//!
//! A pure-Rust voice-activity detector built on the [`candle`](https://crates.io/crates/candle-core)
//! crate (0.11, default CPU backend; opt-in `metal` feature). It ports the FireRedVAD-Stream-VAD
//! DFSMN model — **streaming / causal only** (`n2 = 0`, no lookahead) — and exposes a frame-by-frame
//! endpoint detector.
//!
//! # Scope & non-goals
//!
//! - **No `fswtch` / `fswtch-sys` dependency.** Unlike `fswtch::Vad` (which unifies engines behind one
//!   enum and therefore always drags in `switch_vad_*` symbols), this crate references zero
//!   FreeSWITCH symbols. It is safe to link from any host.
//! - **No AEC.** Echo cancellation is assumed to be handled at the terminal / device. Feed it
//!   already-cleaned mic PCM.
//! - **Stream VAD only.** The non-stream (`FireRedVAD-VAD`) and `AED` checkpoints are not loaded.
//! - **Facts, not decisions.** The detector reports [`VadEvent`]s (`SpeechStart`, `SpeechEnd`).
//!   Whether a `SpeechStart` constitutes a *barge-in* is a downstream business judgment (it depends
//!   on whether TTS is currently playing, dialogue state, etc.) and lives in the consumer, not here.
//!
//! # Event model
//!
//! [`FireRedVad::detect_frame`] feeds one PCM frame (≥ `frame_length_sample` 16 kHz mono `i16`
//! samples; default frame = 400 samples = 25 ms) and returns the event produced on that frame, if
//! any. Over the life of one speech utterance the sequence is:
//!
//! ```text
//! user starts talking
//!   → … None, None, None …             (voice frames accumulating, < min_voice_frames)
//!   → SpeechStart                       (voice frames first reach min_voice_frames)
//!   → … None …                          (user keeps talking)
//!   → SpeechEnd(SpeechClip)             (trailing-silence ratio crosses end_silence_ratio)
//! ```
//!
//! `SpeechStart` fires at the *onset* (≈ `min_voice_frames` × frame duration after opening the
//! mouth); `SpeechEnd` fires when the utterance *finishes* and carries the full segment PCM. The
//! single knob [`VadParams::min_voice_frames`] thus tunes both barge-in latency and minimum slice
//! length — lower = faster/more trigger-happy, higher = more stable/slower.
//!
//! # Porting lineage
//!
//! Ported from [`tiny-cpm`](https://github.com/jhqxxx/tiny-cpm) `src/models/fire_red_vad/`, which
//! itself was ported from [`aha`](https://github.com/jhqxxx/aha) (candle 0.9.2 → 0.11). The model
//! math (`model.rs`, `processor.rs`, `config.rs`) is kept verbatim from aha/tiny-cpm; the
//! `vad.rs` framing loop is extended to surface the onset crossing as `SpeechStart` (tiny-cpm's
//! `detect_frame` silently returned `None` at that point). Shared helpers (`conv.rs`,
//! `tensor_utils.rs`, `audio.rs`) are vendored from aha's `common/modules.rs` and
//! `utils/{tensor_utils,audio_utils}.rs`, trimmed to only what FireRedVAD reaches.

pub mod audio;
pub mod config;
pub mod conv;
pub mod model;
pub mod processor;
pub mod tensor_utils;
mod vad;

pub use vad::{FireRedVad, SpeechClip, VadEvent, VadParams};
