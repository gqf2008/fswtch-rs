//! Live recognition of one utterance: a thin wrapper over tinyasr's `Session` that keeps the
//! recognized text.

use anyhow::{Result, anyhow};

use crate::models::AsrModels;
use crate::{Event, Word, join_words, pcm_i16_to_f32};

/// Live recognition over one conversation's audio. tinyasr's streaming pass writes words as
/// they are heard; pauses re-decode the open sentence with full context, and the model's
/// end-of-turn head ends a sentence and makes its words final ([`Event::Commit`]).
///
/// Feed 16 kHz mono audio in pieces of any length: [`AsrSession::push`] (float) or
/// [`AsrSession::push_i16`] (FreeSWITCH-style 16-bit frames); call [`AsrSession::finish`] at
/// the end of the utterance. Both return tinyasr's [`Event`]s unchanged, while the session
/// keeps the text up to date ([`AsrSession::committed_text`], [`AsrSession::partial_text`],
/// [`AsrSession::text`]).
///
/// Borrows the loaded models. One [`AsrModels`] serves any number of sessions on any threads —
/// but a session itself is used on one thread: it is not `Send` (tinyasr's [`tinyasr::Options`]
/// carries a clock closure that is not), so create it on the thread that owns the call — a
/// FreeSWITCH media thread, say — and keep it there.
pub struct AsrSession<'m> {
    inner: tinyasr::Session<'m>,
    committed: Vec<Word>,
    partial: Vec<Word>,
    finished: bool,
}

impl std::fmt::Debug for AsrSession<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsrSession")
            .field("lang", &self.lang())
            .field("committed_words", &self.committed.len())
            .field("partial_words", &self.partial.len())
            .field("finished", &self.finished)
            .finish()
    }
}

impl<'m> AsrSession<'m> {
    /// A live session recognizing in one language: `lang` is a code of [`AsrModels::langs`]
    /// (case-insensitive; a plain language code picks the model's first variant, e.g. `"uz"`
    /// for a model with `uz-Latn`). A code the model does not have is an error that lists the
    /// model's languages. To pick among several languages, run
    /// [`AsrModels::detect_language`] (tinylid) first and pass its answer.
    pub fn new(
        models: &'m AsrModels,
        lang: &str,
        options: tinyasr::Options,
    ) -> Result<AsrSession<'m>> {
        let inner = tinyasr::Session::new(models.models(), lang, options)
            .map_err(|e| anyhow!("tinyasr: {e}"))?;
        Ok(AsrSession {
            inner,
            committed: Vec::new(),
            partial: Vec::new(),
            finished: false,
        })
    }

    /// [`AsrSession::new`] with the default options.
    pub fn in_language(models: &'m AsrModels, lang: &str) -> Result<AsrSession<'m>> {
        Self::new(models, lang, tinyasr::Options::default())
    }

    /// Feeds 16 kHz mono audio in [-1, 1] of any length and returns what recognition reports,
    /// in order: [`Event::Commit`] (final words), [`Event::Partial`] (the words not final yet,
    /// replacing the previous partial), [`Event::Eou`] (diagnostics), and [`Event::Replace`]
    /// at `finish` when `tinypar` is loaded. Nothing more is reported after
    /// [`AsrSession::finish`].
    pub fn push(&mut self, pcm: &[f32]) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        let events = self.inner.push(pcm);
        self.apply(&events);
        events
    }

    /// [`AsrSession::push`] for 16-bit PCM (FreeSWITCH frames), converted as `s / 32768`.
    pub fn push_i16(&mut self, pcm: &[i16]) -> Vec<Event> {
        self.push(&pcm_i16_to_f32(pcm))
    }

    /// End of the utterance: the remaining words are frozen (the last [`Event::Commit`], and
    /// the formatted words in [`Event::Replace`] when `tinypar` is loaded).
    pub fn finish(&mut self) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        let events = self.inner.finish();
        self.apply(&events);
        self.finished = true;
        events
    }

    fn apply(&mut self, events: &[Event]) {
        for event in events {
            match event {
                Event::Commit(words) => self.committed.extend(words.iter().cloned()),
                Event::Replace(words) => self.committed.clone_from(words),
                Event::Partial { open, tail } => {
                    self.partial.clear();
                    self.partial.extend(open.iter().cloned());
                    self.partial.extend(tail.iter().cloned());
                }
                Event::Eou { .. } => {}
            }
        }
    }

    /// The words that are final so far.
    pub fn committed_words(&self) -> &[Word] {
        &self.committed
    }

    /// The words that are not final yet (the open sentence, then the streaming tail).
    pub fn partial_words(&self) -> &[Word] {
        &self.partial
    }

    /// The final words as text.
    pub fn committed_text(&self) -> String {
        join_words(&self.committed)
    }

    /// The not-yet-final words as text.
    pub fn partial_text(&self) -> String {
        join_words(&self.partial)
    }

    /// Everything recognized so far: the final words followed by the partial ones.
    pub fn text(&self) -> String {
        join_words(self.committed.iter().chain(&self.partial))
    }

    /// The language the session recognizes in (the model's own code for the one given).
    pub fn lang(&self) -> &str {
        self.inner.lang()
    }

    /// Whether [`AsrSession::finish`] has been called.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Bias the full-context re-decodes toward these hotword phrases (`score` <= 0.0 takes
    /// tinyasr's default; an empty list clears them).
    pub fn set_context_phrases(&mut self, phrases: &[&str], score: f32) {
        self.inner.set_context_phrases(phrases, score);
    }

    /// Bias the full-context re-decodes toward rare words taken from raw text sources
    /// `(text, weight)` (`score` <= 0.0 takes tinyasr's default; an empty list clears them).
    pub fn set_context(&mut self, sources: &[(&str, f32)], score: f32) {
        self.inner.set_context(sources, score);
    }
}
