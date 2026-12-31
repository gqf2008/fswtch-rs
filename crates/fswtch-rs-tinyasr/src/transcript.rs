//! Recognition of a finished recording: the full-context pass over sentence-sized pieces.

use anyhow::{Result, anyhow};

use crate::models::AsrModels;
use crate::{DEFAULT_BEAM, Word, join_text, pcm_i16_to_f32};

/// A finished recording's transcript.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    /// The words, in order, with their times (seconds from the start of the audio).
    pub words: Vec<Word>,
    /// The words as text (spaces between words, none before a `join` word).
    pub text: String,
    /// The language the recording was recognized in.
    pub lang: String,
}

/// Recognizes a finished recording of 16 kHz mono float audio: tinyasr's full-context pass
/// over sentence-sized pieces, cut at pauses (the model's end-of-turn head, or 3 s of
/// silence), at most 20 s apart.
///
/// `lang`: a code of [`AsrModels::langs`], as for
/// [`AsrSession::new`](crate::AsrSession::new) — one language only; pick it among several with
/// [`AsrModels::detect_language`] first. `beam`: the beam width of the decoder —
/// [`DEFAULT_BEAM`] (4) or 1 for greedy (fastest).
pub fn transcribe(
    models: &AsrModels,
    lang: &str,
    audio: &[f32],
    beam: usize,
) -> Result<Transcript> {
    let mut pass = tinyasr::Transcription::new(models.models(), lang, beam.max(1))
        .map_err(|e| anyhow!("tinyasr: {e}"))?;
    pass.push(audio);
    pass.finish();
    let mut words: Vec<Word> = Vec::new();
    for piece in pass.by_ref() {
        words.extend(piece);
    }
    let text = join_text(&words);
    Ok(Transcript {
        words,
        text,
        lang: pass.lang().to_string(),
    })
}

/// [`transcribe`] for 16-bit PCM (converted as `s / 32768`).
pub fn transcribe_i16(
    models: &AsrModels,
    lang: &str,
    pcm: &[i16],
    beam: usize,
) -> Result<Transcript> {
    transcribe(models, lang, &pcm_i16_to_f32(pcm), beam)
}

/// [`transcribe`] with the default beam.
pub fn transcribe_in(models: &AsrModels, lang: &str, audio: &[f32]) -> Result<Transcript> {
    transcribe(models, lang, audio, DEFAULT_BEAM)
}
