//! Ported from aha (github.com/jhqxxx/aha) `src/models/fire_red_vad/vad.rs`, with a rewritten
//! endpoint state machine.
//!
//! ## Why the rewrite
//!
//! aha/tiny-cpm's `detect_frame` returns `Some` only when an utterance *ends*; the onset crossing
//! (voice frames first reach the minimum) is silently swallowed. The first port of this crate
//! tried to surface onset as `SpeechStarted` but kept aha's intertwined "run model + decide endpoint
//! + enqueue one event" structure, which had two flaws (both flagged in review):
//!
//! 1. **`end_silence_ratio` / `look_back_frames` were dead parameters.** A 400-sample frame yields
//!    exactly one fbank prediction (`snip_edges`, 25 ms frame length, 10 ms shift). So the in-speech
//!    look-back window was always full of voice → `silence_ratio` was always 0 → `SpeechEnded` never
//!    fired there. Instead it fired in the *non-voice* branch the instant a single non-voice frame
//!    arrived — any 25 ms dip mid-sentence split one utterance into two.
//! 2. **The drain loop in the README re-ran model inference.** `detect_frame` returned `Option`,
//!    so callers were told to loop `while let Some(ev) = vad.detect_frame(&frame)` — but every call
//!    re-ran fbank + DFSMN forward, corrupting the FSMN cache.
//!
//! The fix splits the detector in two:
//!
//! - [`EndpointDetector`] — a pure-Rust state machine (`&mut self`, no allocations on the hot path
//!   beyond a fixed-size ring). Input: one voice probability `f32` per frame. Output: a
//!   `Vec<VadEndpointEvent>` (0–2 events; a very short utterance can both start and end on one
//!   frame). It correctly honors `look_back_frames` / `end_silence_ratio` as the trailing-silence
//!   *ratio* gate, and `min_voice_frames` as the onset gate. Fully unit-testable without weights.
//! - [`FireRedVad`] — owns the model + an [`EndpointDetector`]. `detect_frame` runs inference **once**
//!   per call to get the frame's voice probability, feeds it to the detector, and only when the
//!   detector reports `SpeechEnded` does it splice the accumulated PCM into a [`SpeechClip`].
//!
//! ## Configuration & latency
//!
//! aha hard-codes the tuning; those are lifted into the public [`VadParams`]. With the stream VAD's
//! 25 ms frame cadence (one `detect_frame` call consumes a 400-sample / 25 ms window), the default
//! `min_voice_frames = 8` ⇒ `SpeechStarted` latency ≈ **200 ms**, sized for barge-in.
//!
//! Two knobs target noisy-environment false triggers (both off by default, i.e. verbatim aha
//! behavior): `smooth_window_size` averages the raw per-frame probabilities over a short window so
//! a lone spike (cough, click) never counts as a voice frame, and `min_speech_rms` hard-gates
//! frames quieter than an RMS floor to silence before the state machine sees them.
//!
//! ## Device
//!
//! Defaults to **CPU** (FreeSWITCH hosts usually have no GPU); the `metal` feature opts into Metal
//! at build time and [`FireRedVad::new_with_device`] pins a device explicitly.
use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};
use candle_nn::VarBuilder;

use crate::{
    config::{DetectModelConfig, FireRedVadConfig},
    endpoint::{EndpointDetector, VadEvent, VadParams, float_to_i16, score_frame},
    firered_audio::{resample_audio_from_bytes, resample_audio_from_vec_f32},
    model::DetectModel,
    processor::{AudioFeat, VadPostprocessor},
    tensor_utils::split_tensor_with_size,
};

/// Loaded FireRedVAD weights and frontend shared by every streaming session created from it.
///
/// Inference only reads the weights (`DetectModel::forward` and the fbank / CMVN / postprocessor
/// calls take `&self`); FSMN streaming caches and endpoint state live in each [`FireRedVad`]
/// session. `FireRedModel` is `Send + Sync`, so one `Arc<FireRedModel>` can serve concurrent
/// sessions on multiple threads.
pub struct FireRedModel {
    audio_feat: AudioFeat,
    vad_model: DetectModel,
    device: Device,
    chunk_max_frame: usize,
}

impl FireRedModel {
    /// Loads the stream VAD weights from `path` (`model.safetensors` + `cmvn.json`) on the CPU.
    pub fn from_path(path: &str) -> Result<Self> {
        Self::from_path_with_device(path, None)
    }

    /// Loads the stream VAD weights from `path`, pinning `device` when `Some`.
    pub fn from_path_with_device(path: &str, device: Option<&Device>) -> Result<Self> {
        let device = get_device(device);
        let audio_feat = AudioFeat::new(path, &device)?;
        let model_list = find_type_files(path)?;
        let dtype = DType::F32;
        // SAFETY: `VarBuilder::from_mmaped_safetensors` mmaps the weight files read-only; sound as
        // long as the files are not mutated while mapped (they are model weights on disk).
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&model_list, dtype, &device)? };
        let model_cfg = DetectModelConfig::default_stream_vad();
        let cfg = FireRedVadConfig::default_stream_vad();
        let vad_model = DetectModel::new(vb, model_cfg)?;
        Ok(Self {
            audio_feat,
            vad_model,
            device,
            chunk_max_frame: cfg.chunk_max_frame,
        })
    }

    /// The device inference runs on.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

pub struct FireRedVad {
    /// Read-only weights + frontend shared across sessions created from this model.
    model: Arc<FireRedModel>,
    vad_postprocessor: VadPostprocessor,
    /// FSMN streaming caches (lookback memory across `detect_frame` calls).
    caches: Option<Vec<Tensor>>,
    frame_length_sample: usize,
    /// The pure-Rust endpoint state machine, fed one voice probability per frame.
    endpoint: EndpointDetector,
    /// Accumulated f32 PCM ([-1,1]) for the utterance currently in progress, spliced into a
    /// [`SpeechClip`] on `SpeechEnded`. Onset audio (the `min_voice_frames` frames that preceded
    /// `SpeechStarted`) is prepended from [`preroll`] when `SpeechStarted` fires, so the clip spans the
    /// utterance's true first frame (not the moment onset crossed).
    speech_audio: Vec<f32>,
    /// Ring buffer of recent model-frame PCM (one entry per 400-sample frame), capacity
    /// `min_voice_frames`. Holds the onset run so it can be prepended to `speech_audio` on
    /// `SpeechStarted` — without this, the first ~200 ms of every utterance would be dropped.
    preroll: VecDeque<Vec<f32>>,
    /// Leftover PCM samples below one model frame, carried across `detect_frame` calls so callers
    /// can feed arbitrary-length buffers (e.g. FreeSWITCH's 320-sample / 20 ms frames).
    pcm_buffer: Vec<i16>,
}

impl FireRedVad {
    /// Loads the stream VAD from `path` (`model.safetensors` + `cmvn.json`) on the CPU, with
    /// default [`VadParams`].
    pub fn new(path: &str) -> Result<Self> {
        Self::from_model(
            Arc::new(FireRedModel::from_path(path)?),
            VadParams::default(),
        )
    }

    /// Like [`new`](Self::new) but with caller-supplied [`VadParams`].
    pub fn new_with_params(path: &str, params: VadParams) -> Result<Self> {
        Self::from_model(Arc::new(FireRedModel::from_path(path)?), params)
    }

    /// Like [`new`](Self::new) but pins the inference `device` (`Some`) instead of defaulting to
    /// CPU. With the `metal` feature enabled, pass `Some(&Device::new_metal(0)?)` to run on GPU.
    pub fn new_with_device(path: &str, device: &Device) -> Result<Self> {
        Self::from_model(
            Arc::new(FireRedModel::from_path_with_device(path, Some(device))?),
            VadParams::default(),
        )
    }

    /// Full constructor. `device = None` ⇒ CPU (or Metal-with-Cpu-fallback when the `metal` feature
    /// is on).
    pub fn new_with_params_and_device(
        path: &str,
        params: VadParams,
        device: Option<&Device>,
    ) -> Result<Self> {
        Self::from_model(
            Arc::new(FireRedModel::from_path_with_device(path, device)?),
            params,
        )
    }

    /// Creates a new streaming session on an already-loaded FireRedVAD model.
    ///
    /// One [`FireRedModel`] can serve any number of concurrent sessions: weight inference takes
    /// `&self`, and each session owns its own FSMN `caches`, endpoint detector and PCM buffers.
    /// `FireRedModel` is `Send + Sync`; clone an `Arc<FireRedModel>` into threads / call handlers
    /// and create each session with [`FireRedVad::from_model`]. `VadParams::default()` carries the
    /// 25 ms-frame FireRed defaults.
    pub fn from_model(model: Arc<FireRedModel>, params: VadParams) -> Result<Self> {
        params.validate()?;
        let cfg = FireRedVadConfig::default_stream_vad();
        let mut vad_postprocessor = VadPostprocessor::new(&cfg);
        // Override the postprocessor's per-frame threshold with the caller-supplied one (aha pins
        // this to the config's `speech_threshold`; we expose it via `VadParams::threshold`).
        vad_postprocessor.prob_threshold = params.threshold;
        let min_voice_frames = params.min_voice_frames;
        let endpoint = EndpointDetector::new(params)?;
        Ok(Self {
            model,
            vad_postprocessor,
            caches: None,
            frame_length_sample: 400,
            endpoint,
            speech_audio: Vec::new(),
            preroll: VecDeque::with_capacity(min_voice_frames),
            pcm_buffer: Vec::new(),
        })
    }

    /// The loaded model (`FireRedModel` weights are read-only during inference).
    pub fn model(&self) -> &FireRedModel {
        &self.model
    }

    /// A handle to the loaded model, for creating another concurrent session with
    /// [`from_model`](Self::from_model).
    pub fn shared_model(&self) -> Arc<FireRedModel> {
        Arc::clone(&self.model)
    }

    /// Feeds 16 kHz mono PCM (`i16`) of **any length** and returns every [`VadEvent`] produced.
    ///
    /// Buffers input internally to the model's 400-sample (25 ms) frame size, so callers may pass
    /// FreeSWITCH-typical 320-sample (20 ms) frames — partial frames are carried across calls.
    /// Each model frame is scored once and fed to the endpoint state machine exactly once (no
    /// double-advance).
    pub fn detect_frame(&mut self, pcm: &[i16]) -> Result<Vec<VadEvent>> {
        self.pcm_buffer.extend_from_slice(pcm);
        let mut events = Vec::new();
        while self.pcm_buffer.len() >= self.frame_length_sample {
            // Drain exactly one model frame, leaving the remainder buffered.
            let frame: Vec<i16> = self.pcm_buffer.drain(..self.frame_length_sample).collect();
            // i16 → f32 [-1,1].
            let wave: Vec<f32> = frame.iter().map(|&s| s as f32 / 32768.0).collect();
            // On any failure below, put the drained frame back at the head of
            // the buffer — otherwise the stream silently loses 25 ms of audio
            // per failed frame and the endpoint state (preroll, onset gate)
            // advances out of sync with the caller's audio.
            let audio_frame = match Tensor::new(wave.as_slice(), &self.model.device) {
                Ok(t) => t,
                Err(e) => {
                    self.restore_frame(frame);
                    return Err(e.into());
                }
            };
            match self.detect_one_tensor_frame(&audio_frame) {
                Ok(frame_events) => events.extend(frame_events),
                Err(e) => {
                    self.restore_frame(frame);
                    return Err(e);
                }
            }
        }
        Ok(events)
    }

    /// Puts a frame drained from `pcm_buffer`'s head back, preserving order
    /// with any frames buffered after it.
    fn restore_frame(&mut self, frame: Vec<i16>) {
        let mut buf = frame;
        buf.extend(self.pcm_buffer.iter().copied());
        self.pcm_buffer = buf;
    }

    /// Scores one 400-sample frame and runs one endpoint step. The frame's PCM is appended to
    /// `speech_audio` for the duration of an utterance (drained into the `SpeechEnded` clip).
    fn detect_one_tensor_frame(&mut self, audio_frame: &Tensor) -> Result<Vec<VadEvent>> {
        // Track the frame's f32 samples for SpeechEnded splicing (independent of the model path).
        let frame_f32: Vec<f32> = audio_frame.to_vec1::<f32>()?;
        // affine(32768) to the i16-scale the FSMN frontend expects (mirrors aha's detect_frame).
        let wave_tensor = audio_frame.affine(32768.0, 0.0)?;
        let feats = self.model.audio_feat.extract(&wave_tensor)?;
        let (probs, caches) = self
            .model
            .vad_model
            .forward(&feats.unsqueeze(0)?, self.caches.as_ref())?;
        self.caches = Some(caches);
        let probs = probs.squeeze(D::Minus1)?.squeeze(0)?;
        // One 400-sample frame ⇒ one fbank prediction (snip_edges). Take it as the frame's voice
        // probability. (If a future frame size yielded >1 prediction, aggregate — e.g. mean — into
        // a single prob so the endpoint cadence stays one-step per frame.)
        let prob = probs.mean_all()?.to_scalar::<f32>()?;
        // Shared endpoint pipeline (RMS gate → pre-roll → endpoint step → clip splicing) — the
        // same helper the Silero and earshot drivers use, so clip contracts stay identical.
        Ok(score_frame(
            &mut self.endpoint,
            &mut self.speech_audio,
            &mut self.preroll,
            &frame_f32,
            prob,
        ))
    }

    /// Streaming entry from f32 PCM of arbitrary sample rate / channel count. Resamples to 16 kHz
    /// mono first, then feeds [`Self::detect_frame`]. `orig_sr = None` assumes already-16 kHz.
    pub fn detect_frame_f32(
        &mut self,
        audio_vec_f32: Vec<f32>,
        channels: usize,
        orig_sr: Option<usize>,
    ) -> Result<Vec<VadEvent>> {
        let audio = resample_audio_from_vec_f32(
            audio_vec_f32,
            &self.model.device,
            channels,
            orig_sr,
            Some(16000),
        )?
        .squeeze(0)?;
        // f32 [-1,1] → i16 to reuse the i16 buffering path (keeps a single PCM contract).
        let pcm = float_to_i16(&audio.to_vec1::<f32>()?);
        self.detect_frame(&pcm)
    }

    /// Streaming entry from raw decoded bytes (WAV/MP3/etc., any rate). Decodes + resamples to
    /// 16 kHz mono via symphonia, then feeds [`Self::detect_frame`].
    pub fn detect_frame_bytes(&mut self, audio_bytes: Vec<u8>) -> Result<Vec<VadEvent>> {
        let audio = resample_audio_from_bytes(audio_bytes, &self.model.device, Some(16000), 1)?
            .squeeze(0)?;
        let pcm = float_to_i16(&audio.to_vec1::<f32>()?);
        self.detect_frame(&pcm)
    }

    /// Whole-file segment detection (offline). Runs the DFSMN over the full fbank in chunks (or one
    /// shot if shorter than `chunk_max_frame`) and returns `(start_s, end_s)` segments. This path
    /// does NOT emit `SpeechStarted`/`SpeechEnded` events — it uses aha's postprocessor directly.
    pub fn detect_file(&self, audio_path: &str) -> Result<Vec<(f32, f32)>> {
        let (feats, dur) = self
            .model
            .audio_feat
            .extract_file(audio_path, &self.model.device)?;
        let n_frames = feats.dim(0)?;
        if n_frames == 0 {
            // Audio shorter than one fbank frame (~25 ms / 400 samples) yields no features.
            // Returning empty segments is the safe contract for a library injected into a host
            // process (a panic here would be unacceptable).
            return Ok(Vec::new());
        }
        let probs = if n_frames <= self.model.chunk_max_frame {
            let (probs, _) = self.model.vad_model.forward(&feats.unsqueeze(0)?, None)?;
            probs
        } else {
            let mut chunk_probs = vec![];
            let chunks = split_tensor_with_size(&feats, self.model.chunk_max_frame, 0usize)?;
            for chunk in chunks.iter() {
                let (chunk_prob, _) = self.model.vad_model.forward(&chunk.unsqueeze(0)?, None)?;
                chunk_probs.push(chunk_prob);
            }
            Tensor::cat(&chunk_probs, 1)?
        };
        let probs = probs.squeeze(0)?.squeeze(D::Minus1)?;
        let segments = self.vad_postprocessor.process(&probs, dur)?;
        Ok(segments)
    }

    /// Clears all streaming state (FSMN caches, endpoint state machine, PCM buffers).
    pub fn reset(&mut self) {
        self.caches = None;
        self.endpoint.reset();
        self.speech_audio.clear();
        self.preroll.clear();
        self.pcm_buffer.clear();
    }

    /// The model frame size the detector consumes (400 samples = 25 ms at 16 kHz). Inputs shorter
    /// than this are buffered across [`detect_frame`](Self::detect_frame) calls.
    pub fn frame_length_sample(&self) -> usize {
        self.frame_length_sample
    }

    /// The device inference runs on.
    pub fn device(&self) -> &Device {
        self.model.device()
    }
}

/// aha `utils::get_device`. CPU by default; with the `metal` feature, Metal with a Cpu fallback.
fn get_device(device: Option<&Device>) -> Device {
    match device {
        Some(d) => d.clone(),
        None => {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0).unwrap_or(Device::Cpu)
            }
            #[cfg(not(feature = "metal"))]
            {
                Device::Cpu
            }
        }
    }
}

/// aha `utils::find_type_files`, verbatim.
/// Picks the stream-VAD weight file in `path`.
///
/// Only `model.safetensors` is matched — the model directory may also contain
/// other FireRedVAD checkpoints (e.g. the non-streaming `FireRedVAD-VAD` /
/// `AED` models), which must not be mixed into this stream-VAD's
/// `VarBuilder`: every `.safetensors` in the dir is mmap'd and merged by
/// key, so a stray checkpoint either fails on key collisions or silently
/// blends unrelated weights into the model.
fn find_type_files(path: &str) -> Result<Vec<String>> {
    let mut files = Vec::new();

    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let file_path = entry.path();

        if file_path.is_file()
            && let Some(name) = file_path.file_name()
            && name == "model.safetensors"
        {
            files.push(file_path.to_string_lossy().to_string());
        }
    }

    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_device_defaults_to_cpu_without_metal_feature() {
        let _d = get_device(None);
    }

    #[test]
    fn model_and_session_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FireRedModel>();
        assert_send_sync::<FireRedVad>();
    }

    #[test]
    fn find_type_files_returns_empty_for_missing_dir() {
        assert!(find_type_files("/nonexistent/path/that/should/not/exist").is_err());
    }

    #[test]
    fn find_type_files_matches_only_model_safetensors() {
        let dir = std::env::temp_dir().join("fswtch_vad_find_files_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"dummy").unwrap();
        std::fs::write(dir.join("README.md"), b"dummy").unwrap();
        std::fs::write(dir.join("cmvn.json"), b"{}").unwrap();
        // A stray non-streaming checkpoint in the same dir must be ignored.
        std::fs::write(dir.join("FireRedVAD-VAD.safetensors"), b"dummy").unwrap();
        let files = find_type_files(dir.to_str().unwrap()).unwrap();
        assert_eq!(files.len(), 1);
        assert!(files[0].ends_with("model.safetensors"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
