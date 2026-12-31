//! Loading the tinyasr model files and the optional language identifier.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};

/// Name of the Silero VAD file in a model directory (v5 or v6 `silero_vad.onnx`).
pub const VAD_FILE: &str = "silero_vad.onnx";
/// Name of the optional tinylid language-identification file.
pub const LID_FILE: &str = "tinylid.bin";
/// Name of the optional tinypar paragraph-formatting file.
pub const PARA_FILE: &str = "tinypar.tpar";
/// Extension of the recognizer file (`.tzf`, uncompressed).
pub const RECOGNIZER_EXT: &str = "tzf";

/// tinylid's answer: one of the recognizer's language codes and its probability among them.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageGuess {
    /// A code of [`AsrModels::langs`].
    pub lang: String,
    /// Its probability among the model's languages, `0..=1`.
    pub prob: f32,
}

/// The loaded tinyasr models: the recognizer (`.tzf`), Silero VAD (`silero_vad.onnx`), and the
/// optional `tinypar` paragraph model and `tinylid` language model.
///
/// Read-only once loaded and `Send + Sync`, so one instance serves any number of calls and
/// media threads (see [`AsrModels::set_threads`] to let one recognition use several threads).
pub struct AsrModels {
    models: tinyasr::Models,
    lid: Option<tinyasr::lid::Model>,
}

impl std::fmt::Debug for AsrModels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsrModels")
            .field("langs", &self.langs())
            .field("chunk_ms", &self.chunk_ms())
            .field("lid", &self.lid.is_some())
            .finish()
    }
}

impl AsrModels {
    /// Loads the models from `dir`: the one `*.tzf` recognizer, `silero_vad.onnx`, and — when
    /// present — `tinypar.tpar` and `tinylid.bin`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<AsrModels> {
        let dir = dir.as_ref();
        let entries = std::fs::read_dir(dir)
            .with_context(|| format!("read the model directory {}", dir.display()))?;
        let mut recognizers: Vec<PathBuf> = Vec::new();
        for entry in entries {
            let path = entry
                .with_context(|| format!("read the model directory {}", dir.display()))?
                .path();
            if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(RECOGNIZER_EXT))
            {
                recognizers.push(path);
            }
        }
        recognizers.sort();
        ensure!(
            !recognizers.is_empty(),
            "{}: no *.{RECOGNIZER_EXT} recognizer file (download a model from \
             https://huggingface.co/TelegramMessenger/TinyASR, gunzip it, and put it here; \
             {} and the optional {LID_FILE} / {PARA_FILE} go in the same directory)",
            dir.display(),
            VAD_FILE
        );
        ensure!(
            recognizers.len() == 1,
            "{}: several *.{RECOGNIZER_EXT} recognizers ({:?}); name the one to load with \
             AsrModels::from_dir_with",
            dir.display(),
            recognizers
        );
        let name = recognizers[0]
            .file_name()
            .with_context(|| format!("{}: recognizer path has no file name", dir.display()))?;
        Self::from_dir_with(dir, name)
    }

    /// Loads the models from `dir`, taking the recognizer from `recognizer` (a path relative to
    /// `dir`, or an absolute path elsewhere) and the rest from their usual names in `dir`.
    pub fn from_dir_with(dir: impl AsRef<Path>, recognizer: impl AsRef<Path>) -> Result<AsrModels> {
        let dir = dir.as_ref();
        let recognizer = recognizer.as_ref();
        let recognizer = if recognizer.is_absolute() {
            recognizer.to_path_buf()
        } else {
            dir.join(recognizer)
        };
        ensure!(
            recognizer.is_file(),
            "{}: no recognizer file here (download a model from \
             https://huggingface.co/TelegramMessenger/TinyASR, gunzip it, and put it here)",
            recognizer.display()
        );
        let vad = dir.join(VAD_FILE);
        // tinyasr streams the recognizer tensor by tensor from disk, so the raw file never sits
        // in RAM next to the packed model.
        let mut models = tinyasr::Models::load_file(&recognizer, &vad)
            .map_err(|e| anyhow!("{} / {}: tinyasr: {e}", recognizer.display(), vad.display()))?;
        let para = dir.join(PARA_FILE);
        if para.is_file() {
            models
                .set_para_file(Some(&para))
                .map_err(|e| anyhow!("{}: tinyasr: tinypar model: {e}", para.display()))?;
        }
        let lid_file = dir.join(LID_FILE);
        let lid = if lid_file.is_file() {
            let bytes = std::fs::read(&lid_file)
                .with_context(|| format!("read the tinylid model {}", lid_file.display()))?;
            if bytes.is_empty() {
                None
            } else {
                let vad_bytes = std::fs::read(&vad)
                    .with_context(|| format!("read the Silero VAD {}", vad.display()))?;
                Some(load_lid(&lid_file, &bytes, &vad_bytes)?)
            }
        } else {
            None
        };
        Ok(AsrModels { models, lid })
    }

    /// Loads the models from bytes: the recognizer (`.tzf`, uncompressed), Silero VAD
    /// (`silero_vad.onnx`), an optional `tinypar` paragraph model, an optional `tinylid`
    /// language model.
    pub fn load(
        recognizer: &[u8],
        vad: &[u8],
        para: Option<&[u8]>,
        lid: Option<&[u8]>,
    ) -> Result<AsrModels> {
        let mut models = tinyasr::Models::load(tinyasr::Files {
            asr: recognizer,
            vad,
        })
        .map_err(|e| anyhow!("tinyasr: {e}"))?;
        if let Some(p) = para.filter(|p| !p.is_empty()) {
            models
                .set_para(Some(p))
                .map_err(|e| anyhow!("tinyasr: tinypar model: {e}"))?;
        }
        let lid = match lid.filter(|b| !b.is_empty()) {
            Some(bytes) => Some(load_lid(Path::new(LID_FILE), bytes, vad)?),
            None => None,
        };
        Ok(AsrModels { models, lid })
    }

    /// Lets one recognition run its bigger steps on up to `threads` threads (1, the default:
    /// only the calling one). On tinyasr the result is the same for any number of threads;
    /// the extra threads start on first use from the calling thread. Call before sharing the
    /// models between threads.
    pub fn set_threads(&mut self, threads: usize) {
        self.models.set_threads(threads);
        if let Some(lid) = self.lid.as_mut() {
            lid.set_threads(threads);
        }
    }

    /// The languages of the recognizer, as codes (`"en"`, `"uz-Cyrl"`, …), in its order.
    pub fn langs(&self) -> Vec<&str> {
        self.models.langs()
    }

    /// Length of the recognizer's streaming chunk, in milliseconds.
    pub fn chunk_ms(&self) -> u32 {
        self.models.chunk_ms()
    }

    /// The underlying tinyasr models, for the parts this wrapper does not cover.
    pub fn models(&self) -> &tinyasr::Models {
        &self.models
    }

    /// Whether a tinylid language model was loaded.
    pub fn has_lid(&self) -> bool {
        self.lid.is_some()
    }

    /// The tinylid language model, when loaded.
    pub fn lid(&self) -> Option<&tinyasr::lid::Model> {
        self.lid.as_ref()
    }

    /// Which of this recognizer's languages is spoken in `audio` (16 kHz mono float), and how
    /// sure tinylid is (`0..=1`): the one language to recognize the call in. Only the speech
    /// Silero VAD finds is heard, and only its first 30 s. `None` without a tinylid model
    /// loaded, with no speech, or when none of the recognizer's language codes matches one of
    /// tinylid's languages. Otherwise it is always `Some`, the likeliest of the recognizer's
    /// languages even when the speech is in another language; `prob` is then low (tinylid's
    /// mass went to "other" or close languages), so check `prob` when confidence matters.
    ///
    /// The answer is always one of [`AsrModels::langs`], ready for
    /// [`AsrSession::in_language`](crate::AsrSession::in_language) and
    /// [`transcribe`](crate::transcribe).
    pub fn detect_language(&self, audio: &[f32]) -> Option<LanguageGuess> {
        let lid = self.lid.as_ref()?;
        let allowed = self.models.langs();
        let (code, prob) = lid.detect(audio, &allowed)?;
        // Report the recognizer's own code for it when one fits: tinylid may answer with a
        // variant spelling ("uz-Latn") for a model that codes the language bare ("uz").
        let lang = allowed
            .iter()
            .find(|c| c.eq_ignore_ascii_case(&code))
            .or_else(|| {
                allowed
                    .iter()
                    .find(|c| base(c).eq_ignore_ascii_case(base(&code)))
            })
            .map(|c| (*c).to_string())
            .unwrap_or(code);
        Some(LanguageGuess { lang, prob })
    }
}

/// Parses the tinylid model from `bytes` and teaches it the Silero VAD from `vad`.
fn load_lid(path: &Path, bytes: &[u8], vad: &[u8]) -> Result<tinyasr::lid::Model> {
    let mut lid = tinyasr::lid::Model::from_bytes(bytes)
        .map_err(|e| anyhow!("{}: tinyasr: tinylid model: {e}", path.display()))?;
    // tinylid hears only the speech Silero VAD finds (music, noise and silence left out).
    lid.set_vad(vad)
        .map_err(|e| anyhow!("{}: tinyasr: tinylid + {VAD_FILE}: {e}", path.display()))?;
    Ok(lid)
}

/// The base subtag of a language code: `"uz-Cyrl"` -> `"uz"`, `"sr_Latn"` -> `"sr"`.
fn base(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_subtag_is_the_part_before_a_dash_or_underscore() {
        assert_eq!(base("uz-Cyrl"), "uz");
        assert_eq!(base("sr_Latn"), "sr");
        assert_eq!(base("en"), "en");
    }
}
