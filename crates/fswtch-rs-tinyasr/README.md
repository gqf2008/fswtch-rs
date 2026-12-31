# fswtch-rs-tinyasr

Standalone speech recognition for FreeSWITCH Rust modules: a thin, safe wrapper around
[**tinyasr**](https://github.com/dkaraush/tinyasr) — a Zipformer2 INT4 transducer with models
for 75 languages, pure Rust, no dependencies upstream. **No FreeSWITCH symbols**, no ML
runtime, no system libraries: safe to link from any host, like `fswtch-rs-vad` and
`fswtch-rs-turn`.

`tinyasr` is the recognizer (this crate re-exports it as `fswtch_rs_tinyasr::tinyasr`); the
wrapper adds what a FreeSWITCH module needs around it:

- **`AsrModels`** — load the recognizer (`.tzf`), Silero VAD (`silero_vad.onnx`), and the
  optional `tinypar` paragraph model and `tinylid` language model from one directory or from
  bytes. Immutable, `Send + Sync`: load once, share across calls and media threads;
  `set_threads` lets one recognition use several threads. `detect_language` (tinylid, hearing
  only the speech Silero finds) picks the language among the recognizer's own codes; when
  there is speech it is always `Some`, so check `prob` for confidence.
- **`AsrSession`** — live recognition of one utterance: `push` / `push_i16` take 16 kHz mono
  audio in pieces of any length (a FreeSWITCH 320-sample i16 frame works as is) and return
  tinyasr's `Event`s (`Commit`, `Partial`, `Eou`, `Replace`), while the wrapper
  keeps the text: `committed_text()`, `partial_text()`, `text()`. `finish()` freezes the last
  words. A session borrows the models and is used on one thread (it is not `Send`; make it on
  the media thread).
- **`transcribe` / `transcribe_i16` / `transcribe_in`** — a finished recording through the
  full-context pass; `Transcript { words, text, lang }` with word times.
- **Language codes are validated** against the model: a code the model does not have is an
  error listing the model's languages.

## Models

Apache-2.0 model files are downloaded from
[`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) on Hugging
Face and are not vendored here. Gunzip them into one directory:

| File | Size (gzipped) | What |
| --- | --- | --- |
| `*.tzf` (e.g. `en-fa.tzf`) | ~30–38 MB | the recognizer; one per directory |
| `silero_vad.onnx` | ~1.9 MB | Silero VAD v5/v6 (the same file `fswtch-rs-vad` uses) |
| `tinylid.bin` | ~3.9 MB | optional: spoken language identification (78 languages) |
| `tinypar.tpar` | ~0.7 MB | optional: paragraph / line-break formatting |

```sh
base=https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models
for f in en-fa.tzf.gz silero_vad.onnx.gz tinylid.bin.gz tinypar.tpar.gz; do curl -LO "$base/$f"; gunzip "$f"; done
mv en-fa.tzf model.tzf
```

`AsrModels::from_dir(dir)` finds the single `*.tzf` and the three by name;
`from_dir_with(dir, recognizer)` names the recognizer; `load(bytes…)` takes everything as
bytes.

## Usage

```rust
use fswtch_rs_tinyasr::{AsrModels, AsrSession};

let models = AsrModels::from_dir("/path/to/asr-models")?; // model.tzf, silero_vad.onnx, …

// The language: configured, or tinylid's pick from a sample of the call's speech.
let lang = models
    .detect_language(&samples)
    .map(|guess| guess.lang)
    .unwrap_or_else(|| "en".to_string());

// Live: one session per utterance (e.g. per SpeechEnded clip from fswtch-rs-vad).
let mut session = AsrSession::in_language(&models, &lang)?;
for frame in frames_i16 {            // 16 kHz mono, any length
    for event in session.push_i16(&frame) {
        if let tinyasr::Event::Commit(words) = event { /* final words */ }
    }
}
session.finish();
println!("{}", session.text());

// Or a finished recording, full-context pass:
let out = fswtch_rs_tinyasr::transcribe_in(&models, &lang, &audio_f32)?;
println!("{} ({})", out.text, out.lang);
for w in &out.words { /* w.text, w.start, w.end */ }
```

`fswtch_rs_tinyasr::pcm_i16_to_f32` converts FreeSWITCH frames (`s / 32768`);
`join_text` renders `Word`s with the right spacing (CJK characters attach with `join`).

## Scope

- **No audio decoding, no AEC.** Decoding lives in `fswtch-rs-vad`'s `audio` module
  (`decode_audio_to_mono`, `resample_mono`), echo cancellation in `fswtch-rs-apm`; feed
  16 kHz mono float or i16 samples.
- **Models are the caller's** — nothing is bundled and nothing is written to disk.
- **License**: the `tinyasr` dependency is the vendored `fswtch-rs-tinyasr-src` crate —
  upstream's **Apache-2.0** source (commit `c2e03f26`, 2026-12-29) copied verbatim into this
  workspace (see `crates/fswtch-rs-tinyasr-src/README.md`), so it builds offline and
  publishes to crates.io. The `tinyasr` 0.1.0 release on crates.io is still
  **GPL-3.0-or-later** — do not depend on that one. The model training data is YODAS (CC BY
  3.0); Silero VAD is MIT.

## Tests

The unit tests need no weights. `tests/model.rs` runs against a real model directory named by
`FSWTCH_RS_TINYASR_DIR`; the speech tests speak an English sentence with macOS's `say` (and
skip where it, or an English language in the model, is unavailable):

```sh
FSWTCH_RS_TINYASR_DIR=/path/to/asr-models cargo test -p fswtch-rs-tinyasr
```
