//! `fswtch-rs-tinyasr` — standalone speech recognition for FreeSWITCH Rust modules: a thin, safe
//! wrapper over [`tinyasr`](https://github.com/dkaraush/tinyasr) (Zipformer2 INT4 transducer,
//! 75 languages, pure Rust, no dependencies upstream). No FreeSWITCH symbols, no ML runtime, no
//! system libraries — safe to link from any host, like `fswtch-rs-vad` and `fswtch-rs-turn`.
//!
//! tinyasr itself is the recognizer ([`tinyasr`] is re-exported for its types); this crate adds
//! what a FreeSWITCH module needs around it:
//!
//! - [`AsrModels`]: load the recognizer (`.tzf`), Silero VAD (`silero_vad.onnx`), and the optional
//!   `tinypar` paragraph model and `tinylid` language model from a directory or from bytes; share
//!   one loaded instance across calls ([`AsrModels::set_threads`] for intra-call threading);
//!   detect the spoken language with tinylid ([`AsrModels::detect_language`]).
//! - [`AsrSession`]: live recognition one utterance at a time — [`AsrSession::push`] /
//!   [`AsrSession::push_i16`] take 16 kHz mono audio in pieces of any length (a FreeSWITCH
//!   320-sample i16 frame works as is) and return tinyasr's [`Event`]s, while the wrapper keeps
//!   the text: [`AsrSession::committed_text`], [`AsrSession::partial_text`], [`AsrSession::text`].
//!   A session borrows the models and is used on one thread (it is not `Send`: tinyasr's
//!   `Options` holds a clock closure that is not); the models are `Send + Sync`, so one loaded
//!   instance serves any number of sessions on any threads.
//! - [`transcribe`] / [`transcribe_i16`] / [`transcribe_in`]: a finished recording through the
//!   full-context pass ([`Transcript`]: words with times, text, language).
//! - One language per recognition, as tinyasr recognizes in exactly one: a code of
//!   [`AsrModels::langs`] (a code the model does not have is an error listing its languages);
//!   [`AsrModels::detect_language`] (tinylid) picks it among several.
//! - Hotword biasing passes through: [`AsrSession::set_context_phrases`] /
//!   [`AsrSession::set_context`].
//!
//! # Models
//!
//! The Apache-2.0 model files are downloaded from Hugging Face
//! ([`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR)) and are not
//! vendored here. Gunzip the `.gz` files and put them in one directory:
//!
//! | File | Size (gzipped) | What |
//! | --- | --- | --- |
//! | `*.tzf` (e.g. `en-fa.tzf`) | ~30 MB | the recognizer; one per directory |
//! | `silero_vad.onnx` | ~1.9 MB | Silero VAD v5/v6, shared with `fswtch-rs-vad` |
//! | `tinylid.bin` | ~3.9 MB | optional: spoken language identification (78 languages) |
//! | `tinypar.tpar` | ~0.7 MB | optional: paragraph / line-break formatting |
//!
//! [`AsrModels::from_dir`] finds the single `*.tzf` and the other three by name;
//! [`AsrModels::load`] takes bytes (or [`AsrModels::from_dir_with`] names the recognizer).
//!
//! # Example
//!
//! ```no_run
//! use fswtch_rs_tinyasr::{AsrModels, AsrSession, Event};
//!
//! let models = AsrModels::from_dir("/path/to/asr-models")?; // model.tzf, silero_vad.onnx, …
//! let samples: Vec<f32> = vec![0.0; 16_000]; // e.g. the first second of speech of the call
//! // The language: configured, or tinylid's pick among the model's languages
//! // (`guess.prob` is its confidence; a low value means the speech is likely in none of them).
//! let lang = models
//!     .detect_language(&samples)
//!     .map(|guess| guess.lang)
//!     .unwrap_or_else(|| "en".to_string());
//! // Per utterance (e.g. from fswtch-rs-vad's SpeechEnded clip), 16 kHz mono i16 frames:
//! let mut session = AsrSession::in_language(&models, &lang)?;
//! let frame: Vec<i16> = vec![0; 320]; // a FreeSWITCH 20 ms frame
//! for event in session.push_i16(&frame) {
//!     if let Event::Commit(words) = event {
//!         // final words of a finished sentence
//!     }
//! }
//! let tail = session.finish();
//! println!("{}", session.text());
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! # Scope
//!
//! Feed 16 kHz mono float samples (or i16); decoding files (WAV/MP3) and echo cancellation
//! are not this crate's job — decoding lives in `fswtch-rs-vad`'s `audio` module and AEC in
//! `fswtch-rs-apm`. The models are loaded by the caller; tinyasr upstream never writes to
//! disk. The model weights and their training corpora are its authors' and are not
//! redistributed here.
//!
//! # Dependency and licence
//!
//! `tinyasr` is the vendored crate [`fswtch-rs-tinyasr-src`](../../fswtch_rs_tinyasr_src/index.html)
//! — upstream's Apache-2.0 source (commit `c2e03f26`, 2026-12-29) copied verbatim into this
//! workspace, so it builds offline and can be published to crates.io. The `tinyasr` 0.1.0
//! release on crates.io is still GPL-3.0-or-later — do not depend on that one. The upstream git
//! repository carries its model files (~2 GB), which vendoring avoids fetching.

mod models;
mod session;
mod transcript;

/// The upstream recognizer, re-exported: its types ([`Event`], [`Word`], [`tinyasr::Options`], …) and
/// modules this wrapper passes through.
pub use tinyasr;
pub use tinyasr::{DEFAULT_BEAM, Event, SAMPLE_RATE, Word};

pub use models::{AsrModels, LanguageGuess};
pub use session::AsrSession;
pub use transcript::{Transcript, transcribe, transcribe_i16, transcribe_in};

/// Converts 16-bit PCM (FreeSWITCH frames, WAV data) to tinyasr's float range: `s / 32768`.
pub fn pcm_i16_to_f32(pcm: &[i16]) -> Vec<f32> {
    pcm.iter().map(|&s| f32::from(s) / 32_768.0).collect()
}

/// Renders recognized words as text: a space between words, except before a word with `join`
/// (a unit inside the word before it, Chinese characters, Khmer syllables).
pub fn join_text(words: &[Word]) -> String {
    join_words(words)
}

/// [`join_text`] over any iterator of words (e.g. a session's committed and partial words).
pub(crate) fn join_words<'a>(words: impl IntoIterator<Item = &'a Word>) -> String {
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_text_respects_the_join_flag() {
        let w = |text: &str, join: bool| Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.0,
            join,
        };
        let words = [w("hello", false), w("world", false), w("!", true)];
        assert_eq!(join_text(&words), "hello world!");
        let cjk = [w("你", false), w("好", true), w("世界", true)];
        assert_eq!(join_text(&cjk), "你好世界");
        assert_eq!(join_text(&[]), "");
    }

    #[test]
    fn join_words_keeps_a_space_between_committed_and_partial() {
        let w = |text: &str, join: bool| Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.0,
            join,
        };
        let committed = [w("Hello world!", false)];
        let partial = [w("This is", false), w("...", true)];
        assert_eq!(
            join_words(committed.iter().chain(&partial)),
            "Hello world! This is..."
        );
    }

    #[test]
    fn i16_pcm_maps_to_minus_one_to_one() {
        let f = pcm_i16_to_f32(&[0, 16_384, -32_768, 32_767]);
        assert_eq!(f[0], 0.0);
        assert_eq!(f[1], 0.5);
        assert_eq!(f[2], -1.0);
        assert!((f[3] - 1.0).abs() < 1e-4);
    }
}
