//! `fswtch-rs-vad` — FireRedVAD-Stream-VAD inference, standalone (no FreeSWITCH symbols).
//!
//! A pure-Rust voice-activity detector built on the [`candle`](https://crates.io/crates/candle-core)
//! crate (0.11, default CPU backend; opt-in `metal` feature). It ports the FireRedVAD-Stream-VAD
//! DFSMN model — **streaming / causal only** (`n2 = 0`, no lookahead) — and exposes a frame-by-frame
//! endpoint detector.
//!
//! # Scope & non-goals
//!
//! - **No `fswtch-rs` / `fswtch-rs-sys` dependency.** Unlike `fswtch_rs::Vad` (which unifies engines behind one
//!   enum and therefore always drags in `switch_vad_*` symbols), this crate references zero
//!   FreeSWITCH symbols. It is safe to link from any host.
//! - **No AEC.** Echo cancellation is assumed to be handled at the terminal / device. Feed it
//!   already-cleaned mic PCM.
//! - **Stream VAD only.** The non-stream (`FireRedVAD-VAD`) and `AED` checkpoints are not loaded.
//! - **Facts, not decisions.** The detector reports [`VadEvent`]s (`SpeechStarted`, `SpeechEnded`).
//!   Whether a `SpeechStarted` constitutes a *barge-in* is a downstream business judgment (it depends
//!   on whether TTS is currently playing, dialogue state, etc.) and lives in the consumer, not here.
//!
//! # Event model
//!
//! [`FireRedVad::detect_frame`] feeds 16 kHz mono `i16` PCM of **any length** — input is buffered
//! internally to the model's 400-sample (25 ms) frame size, so FreeSWITCH-typical 320-sample
//! (20 ms) frames work directly. It returns a `Vec<VadEvent>` (usually empty; a very short
//! utterance can produce both `SpeechStarted` and `SpeechEnded` on the same call). Over the life of
//! one speech utterance the sequence is:
//!
//! ```text
//! user starts talking
//!   → [] … []                          (voice frames accumulating, < min_voice_frames)
//!   → [SpeechStarted]                    (voice frames first reach min_voice_frames)
//!   → [] … []                          (user keeps talking)
//!   → [SpeechEnded(SpeechClip)]          (trailing-silence ratio crosses end_silence_ratio)
//! ```
//!
//! `SpeechStarted` fires at the *onset* (≈ `min_voice_frames` × 25 ms after opening the mouth, so the
//! default `min_voice_frames = 8` ⇒ ~200 ms); `SpeechEnded` fires when the utterance *finishes* and
//! carries the full segment PCM. `min_voice_frames` tunes both barge-in latency and minimum slice
//! length — lower = faster/more trigger-happy, higher = more stable/slower.
//!
//! # Porting lineage
//!
//! Ported from [`tiny-cpm`](https://github.com/jhqxxx/tiny-cpm) `src/models/fire_red_vad/`, which
//! itself was ported from [`aha`](https://github.com/jhqxxx/aha) (candle 0.9.2 → 0.11). The model
//! math (`model.rs`, `processor.rs`, `config.rs`) is kept verbatim from aha/tiny-cpm (only panic
//! paths converted to `Result` errors, since this crate injects into a host process). The `vad.rs`
//! framing loop is rewritten: aha/tiny-cpm's `detect_frame` only reported utterance *end* and
//! silently swallowed the onset. This crate splits the endpoint logic into a pure-Rust
//! [`vad::EndpointDetector`] state machine (unit-testable without weights) that correctly honors
//! `look_back_frames` / `end_silence_ratio` as a trailing-silence *ratio* gate. Shared helpers
//! (`conv.rs`, `tensor_utils.rs`, `audio.rs`) are vendored from aha's `common/modules.rs` and
//! `utils/{tensor_utils,audio_utils}.rs`, trimmed to only what FireRedVAD reaches.

pub mod audio;
pub mod config;
pub mod conv;
pub mod model;
pub mod processor;
pub mod tensor_utils;
mod vad;

pub use vad::{FireRedVad, SpeechClip, VadEvent, VadParams};
