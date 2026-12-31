//! Tests against the real tinyasr models. They need a model directory holding the recognizer
//! (`*.tzf`), `silero_vad.onnx` and the optional `tinylid.bin` / `tinypar.tpar`; name it in
//! `FSWTCH_RS_TINYASR_DIR` to run them (without it they skip). The speech tests speak an
//! English sentence with macOS's `say`; where `say` or an English language in the model is not
//! available they skip too.

use std::path::{Path, PathBuf};
use std::process::Command;

use fswtch_rs_tinyasr::{
    AsrModels, AsrSession, DEFAULT_BEAM, Event, SAMPLE_RATE, transcribe, transcribe_i16,
    transcribe_in,
};

fn models() -> Option<AsrModels> {
    let Some(dir) = std::env::var_os("FSWTCH_RS_TINYASR_DIR") else {
        eprintln!("FSWTCH_RS_TINYASR_DIR is not set: skipping the tinyasr model tests");
        return None;
    };
    Some(AsrModels::from_dir(PathBuf::from(dir)).expect("load the tinyasr models"))
}

/// A minimal reader for the PCM16 mono WAV files `say` writes (skips unknown chunks like JUNK).
fn read_wav_pcm16(path: &Path) -> Option<Vec<i16>> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return None;
    }
    let (mut pos, mut channels, mut rate, mut bits) = (12usize, 0u16, 0u32, 0u16);
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let size = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body = &b[pos + 8..(pos + 8).saturating_add(size).min(b.len())];
        match id {
            b"fmt " if body.len() >= 16 => {
                channels = u16::from_le_bytes(body[2..4].try_into().ok()?);
                rate = u32::from_le_bytes(body[4..8].try_into().ok()?);
                bits = u16::from_le_bytes(body[14..16].try_into().ok()?);
            }
            b"data" => {
                if channels == 1 && rate == SAMPLE_RATE && bits == 16 {
                    return Some(
                        body.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| i16::from_le_bytes(*c))
                            .collect(),
                    );
                }
                return None;
            }
            _ => {}
        }
        pos = pos.saturating_add(8 + size + (size & 1));
    }
    None
}

/// Speaks `text` with macOS `say` at 16 kHz mono and returns the samples, or `None` when
/// `say` is not available or cannot write the file.
fn synth_speech(text: &str) -> Option<Vec<i16>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "fswtch-tinyasr-{}-{}.wav",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let ok = Command::new("say")
        .args(["-o"])
        .arg(&path)
        .args(["--data-format=LEI16@16000", text])
        .status()
        .ok()?
        .success();
    let out = if ok { read_wav_pcm16(&path) } else { None };
    let _ = std::fs::remove_file(&path);
    out
}

const SENTENCE: &str =
    "Hello world, this is a test of the speech recognition system. Please continue.";

#[test]
fn loads_models_and_reports_their_languages() {
    let Some(m) = models() else { return };
    let langs = m.langs();
    assert!(!langs.is_empty());
    assert!(m.chunk_ms() > 0);
    eprintln!(
        "langs {langs:?}, chunk {} ms, tinylid {} (optional)",
        m.chunk_ms(),
        if m.has_lid() { "present" } else { "absent" }
    );
}

#[test]
fn refuses_a_language_the_model_does_not_have() {
    let Some(m) = models() else { return };
    let langs = m.langs();
    let err = AsrSession::in_language(&m, "zz").unwrap_err().to_string();
    assert!(err.contains("does not have the language"), "{err}");
    assert!(
        err.contains(langs[0]),
        "{err} should list the model's languages"
    );
    assert!(transcribe(&m, "zz", &[], DEFAULT_BEAM).is_err());
    // The model's own codes work in any case.
    let first = *langs.first().expect("a language");
    assert!(AsrSession::in_language(&m, &first.to_uppercase()).is_ok());
    // No language at all is an error for tinyasr too, and is refused here.
    assert!(AsrSession::in_language(&m, "").is_err());
}

#[test]
fn silence_gives_no_words() {
    let Some(m) = models() else { return };
    let lang = m.langs()[0].to_string();
    let silent = vec![0.0f32; SAMPLE_RATE as usize];
    let out = transcribe_in(&m, &lang, &silent).expect("transcribe silence");
    assert!(out.words.is_empty(), "{:?}", out.words);
    assert_eq!(out.text, "");
    assert_eq!(out.lang, lang);

    let mut session = AsrSession::in_language(&m, &lang).expect("session");
    for _ in 0..5 {
        // Silence can still report an empty Partial (the open sentence is empty), never words.
        for event in session.push_i16(&vec![0i16; 320]) {
            assert!(
                !matches!(event, Event::Commit(_) | Event::Replace(_)),
                "{event:?}"
            );
        }
    }
    for event in session.finish() {
        assert!(
            !matches!(event, Event::Commit(_) | Event::Replace(_)),
            "{event:?}"
        );
    }
    assert_eq!(session.text(), "");
    assert!(session.committed_words().is_empty() && session.partial_words().is_empty());
    assert!(session.is_finished());
    assert!(session.push(&silent).is_empty(), "nothing after finish");
}

#[test]
fn transcribes_synthesized_speech() {
    let Some(m) = models() else { return };
    let Some(pcm) = synth_speech(SENTENCE) else {
        eprintln!("say is not available: skipping the speech test");
        return;
    };
    let Some(en) = m
        .langs()
        .into_iter()
        .find(|l| l.eq_ignore_ascii_case("en"))
        .map(|l| l.to_string())
    else {
        eprintln!("the model has no English: skipping the speech test");
        return;
    };
    let out = transcribe_i16(&m, &en, &pcm, DEFAULT_BEAM).expect("transcribe");
    let text = out.text.to_lowercase();
    eprintln!("transcript: {}", out.text);
    assert!(text.contains("hello") && text.contains("world"), "{text}");
    assert!(text.contains("test"), "{text}");
    assert_eq!(out.lang, en);
    assert!(!out.words.is_empty());
    // Words carry times in order.
    let mut last = 0.0f32;
    for w in &out.words {
        assert!(w.start >= 0.0 && w.end >= w.start, "{w:?}");
        assert!(w.start >= last - 0.01, "{w:?} after {last}");
        last = w.start;
    }
    assert!(last < pcm.len() as f32 / SAMPLE_RATE as f32 + 1.0);

    // The live session over the same audio in FreeSWITCH-sized i16 frames (320 samples = 20 ms).
    let mut session = AsrSession::in_language(&m, &en).expect("session");
    let mut events = 0usize;
    for frame in pcm.chunks(320) {
        events += session.push_i16(frame).len();
    }
    events += session.finish().len();
    let live = session.text().to_lowercase();
    eprintln!("live: {live}");
    assert!(events > 0);
    assert!(
        !session.committed_text().is_empty(),
        "finish freezes the words"
    );
    assert!(live.contains("hello") && live.contains("world"), "{live}");
    assert_eq!(session.lang(), en);
}

#[test]
fn detects_the_spoken_language_with_tinylid() {
    let Some(m) = models() else { return };
    if !m.has_lid() {
        eprintln!("no tinylid.bin in the test directory: skipping");
        return;
    }
    let Some(pcm) = synth_speech(SENTENCE) else {
        eprintln!("say is not available: skipping the speech test");
        return;
    };
    let audio: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32_768.0).collect();
    let guess = m.detect_language(&audio).expect("a language guess");
    eprintln!("detected {} at {:.3}", guess.lang, guess.prob);
    assert!(m.langs().contains(&guess.lang.as_str()), "{guess:?}");
    let Some(en) = m
        .langs()
        .into_iter()
        .find(|l| l.eq_ignore_ascii_case("en"))
        .map(|l| l.to_string())
    else {
        eprintln!("the model has no English: skipping the speech test");
        return;
    };
    assert_eq!(guess.lang, en, "{guess:?}");
    assert!((0.0..=1.0).contains(&guess.prob));
    // Silence gives no guess at all.
    assert!(
        m.detect_language(&vec![0.0f32; SAMPLE_RATE as usize])
            .is_none()
    );
}

#[test]
fn models_are_send_sync_and_serve_another_thread() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<AsrModels>();
    // A session is made and used on another thread while the models are shared. (A session
    // itself is not `Send`: tinyasr's `Options` carries a non-`Send` clock closure — make and
    // use one on the thread that owns the call, as a media thread would.)
    let Some(m) = models() else { return };
    let lang = m.langs()[0].to_string();
    let pcm = vec![0i16; 640];
    let got = std::thread::scope(|s| {
        let h = s.spawn(|| {
            let mut session = AsrSession::in_language(&m, &lang).expect("session");
            session.push_i16(&pcm);
            session.finish();
            session.is_finished()
        });
        h.join().expect("thread")
    });
    assert!(got);
}

/// A unique temp directory removed on drop, so a failed assertion leaves nothing behind.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let dir =
            std::env::temp_dir().join(format!("fswtch-tinyasr-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn directory_errors_explain_what_is_missing() {
    {
        let empty = TempDir::new("empty");
        let err = format!("{:#}", AsrModels::from_dir(&empty.0).unwrap_err());
        assert!(err.contains("tzf"), "{err}");
        std::fs::write(empty.0.join("a.tzf"), b"x").unwrap();
        std::fs::write(empty.0.join("b.tzf"), b"x").unwrap();
        let err = format!("{:#}", AsrModels::from_dir(&empty.0).unwrap_err());
        assert!(err.contains("several"), "{err}");
    }
    // A missing VAD names the file.
    let dir = TempDir::new("novad");
    std::fs::write(dir.0.join("a.tzf"), b"x").unwrap();
    let err = format!("{:#}", AsrModels::from_dir(&dir.0).unwrap_err());
    assert!(err.contains("silero_vad.onnx"), "{err}");
    // A relative recognizer path is inside `dir`, not the current directory.
    let err = format!(
        "{:#}",
        AsrModels::from_dir_with(&dir.0, "a.tzf").unwrap_err()
    );
    assert!(err.contains("silero_vad.onnx"), "{err}");
    assert!(
        err.contains(&dir.0.display().to_string()),
        "{err} should name the path inside dir"
    );
    // A recognizer that is not there at all is refused before anything is read.
    let err = format!(
        "{:#}",
        AsrModels::from_dir_with(&dir.0, "missing.tzf").unwrap_err()
    );
    assert!(err.contains("missing.tzf"), "{err}");
}
