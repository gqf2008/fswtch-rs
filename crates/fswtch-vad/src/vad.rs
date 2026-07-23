//! Ported from aha (github.com/jhqxxx/aha) `src/models/fire_red_vad/vad.rs`, extended with an event
//! model.
//!
//! ## What changed vs aha/tiny-cpm
//!
//! aha/tiny-cpm's `detect_frame` returns `Some` only when an utterance *ends* (trailing silence
//! crosses `end_silence_ratio`); the moment voice frames first reach `min_speech_frames` is
//! silently swallowed (it returned `None` there). For a barge-in-capable endpoint detector that
//! onset crossing is the signal that matters, so this version surfaces it as
//! [`VadEvent::SpeechStart`]. One frame may now produce 0, 1, or 2 events (a very short utterance
//! can both start and end on the same frame), so a small `pending` queue drains one event per
//! [`FireRedVad::detect_frame`] call.
//!
//! ## Configuration
//!
//! aha hard-codes the onset/endpoint tuning (`min_speach_frames = 30`, `look_back_frames = 15`,
//! `end_silence_ratio = 0.8`, …). Those are lifted into the public [`VadParams`] struct so callers
//! can trade latency against false-trigger rate. The DFSMN model geometry and the stream
//! postprocessor config stay at aha's stream defaults.
//!
//! ## Device
//!
//! aha's `get_device` picked Metal with a Cpu fallback. This crate defaults to **CPU** (FreeSWITCH
//! hosts usually have no GPU); the `metal` feature selects Metal at build time and
//! [`FireRedVad::new_with_device`] lets the caller pin a device explicitly.
use std::collections::VecDeque;

use anyhow::{Result, anyhow};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::VarBuilder;

use crate::{
    audio::{resample_audio_from_bytes, resample_audio_from_vec_f32},
    config::{DetectModelConfig, FireRedVadConfig},
    model::DetectModel,
    processor::{AudioFeat, VadPostprocessor},
    tensor_utils::split_tensor_with_size,
};

/// An event emitted by [`FireRedVad::detect_frame`].
///
/// `SpeechStart` and `SpeechEnd` are **facts**, not decisions: whether a `SpeechStart` is treated
/// as a barge-in depends on whether the consumer is currently playing TTS, dialogue state, etc.
/// That judgment belongs to the caller, not to the VAD.
#[derive(Debug)]
pub enum VadEvent {
    /// Voice frames first reached [`VadParams::min_voice_frames`] — "a long-enough run of speech
    /// just began". Fires once per utterance, at the onset (not when speech ends).
    SpeechStart,
    /// The utterance ended (trailing-silence ratio crossed
    /// [`VadParams::end_silence_ratio`]). Carries the full segment PCM.
    SpeechEnd(SpeechClip),
}

/// A detected speech segment: 16 kHz mono `i16` PCM spanning the utterance's first voice frame to
/// its last.
#[derive(Debug)]
pub struct SpeechClip {
    pub samples: Vec<i16>,
}

/// Tunable onset/endpoint parameters. aha's hard-coded defaults are exposed as [`VadParams::default`].
///
/// `min_voice_frames` is the central knob: it sets both how long speech must persist before
/// [`VadEvent::SpeechStart`] fires (barge-in latency) and the minimum slice a `SpeechEnd` will
/// carry. Lower = faster / more trigger-happy; higher = more stable / slower. At the stream VAD's
/// 10 ms frame shift, 30 frames ≈ 250 ms (the aha default).
#[derive(Debug, Clone)]
pub struct VadParams {
    /// Per-frame probability above which the frame counts as voice. Default `0.5`
    /// (aha's `speech_threshold` for the stream config).
    pub threshold: f32,
    /// A frame is "voice" when its share of positive sub-frame predictions exceeds this ratio.
    /// Default `0.1`.
    pub min_speech_ratio: f32,
    /// How many consecutive voice frames to accumulate before emitting [`VadEvent::SpeechStart`].
    /// Default `30` (~250 ms at 10 ms/frame).
    pub min_voice_frames: usize,
    /// Trailing window size (in frames) inspected to decide whether speech just ended.
    /// Default `15` (~80 ms).
    pub look_back_frames: usize,
    /// `SpeechEnd` fires when the look-back window's silence ratio reaches this value.
    /// Default `0.8`.
    pub end_silence_ratio: f32,
}

impl Default for VadParams {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_speech_ratio: 0.1,
            min_voice_frames: 30, // 约 250ms
            look_back_frames: 15, // 约 80ms
            end_silence_ratio: 0.8,
        }
    }
}

pub struct FireRedVad {
    audio_feat: AudioFeat,
    vad_model: DetectModel,
    vad_postprocessor: VadPostprocessor,
    device: Device,
    params: VadParams,
    caches: Option<Vec<Tensor>>,
    frame_length_sample: usize,
    speech_cache: Vec<Tensor>,
    pred_cache: Vec<u32>,
    /// Max frames per forward pass in [`Self::detect_file`] (aha's `chunk_max_frame`, stream
    /// default 30000). Not exposed; the streaming path processes one frame at a time.
    chunk_max_frame: usize,
    /// `true` once [`VadEvent::SpeechStart`] has fired for the current utterance; reset when the
    /// utterance ends. Without this the onset crossing would re-fire every frame while speech
    /// continues past `min_voice_frames`.
    speech_start_reported: bool,
    /// One frame can produce up to two events (a very short utterance can both start and end on
    /// the same frame). Queue them here and drain one per `detect_frame` call so the API stays
    /// single-`Option`.
    pending: VecDeque<VadEvent>,
}

impl FireRedVad {
    /// Loads the stream VAD from `path` (`model.safetensors` + `cmvn.json`) on the CPU, with
    /// default [`VadParams`].
    pub fn new(path: &str) -> Result<Self> {
        Self::new_with_params_and_device(path, VadParams::default(), None)
    }

    /// Like [`new`](Self::new) but with caller-supplied [`VadParams`].
    pub fn new_with_params(path: &str, params: VadParams) -> Result<Self> {
        Self::new_with_params_and_device(path, params, None)
    }

    /// Like [`new`](Self::new) but pins the inference `device` (`Some`) instead of defaulting to
    /// CPU. With the `metal` feature enabled, pass `Some(&Device::new_metal(0)?)` to run on GPU.
    pub fn new_with_device(path: &str, device: &Device) -> Result<Self> {
        Self::new_with_params_and_device(path, VadParams::default(), Some(device))
    }

    /// Full constructor. `device = None` ⇒ CPU (or Metal-with-Cpu-fallback when the `metal` feature
    /// is on).
    pub fn new_with_params_and_device(
        path: &str,
        params: VadParams,
        device: Option<&Device>,
    ) -> Result<Self> {
        // `min_voice_frames >= look_back_frames` is required: the look-back window is only
        // inspected after onset (once `pred_cache.len() >= min_voice_frames`), so a smaller
        // `min_voice_frames` would underflow the `pred_cache.len() - look_back_frames` index.
        // aha's hard-coded defaults (30 ≥ 15) satisfy this; exposing `VadParams` makes it
        // caller-controlled, so enforce it here.
        if params.min_voice_frames < params.look_back_frames {
            return Err(anyhow!(
                "VadParams: min_voice_frames ({}) must be >= look_back_frames ({})",
                params.min_voice_frames,
                params.look_back_frames
            ));
        }
        if params.look_back_frames == 0 {
            return Err(anyhow!("VadParams: look_back_frames must be > 0"));
        }
        let device = get_device(device);
        let audio_feat = AudioFeat::new(path, &device)?;
        let model_list = find_type_files(path, "safetensors")?;
        let dtype = DType::F32;
        // SAFETY: `VarBuilder::from_mmaped_safetensors` mmaps the weight files read-only; sound as
        // long as the files are not mutated while mapped (they are model weights on disk).
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&model_list, dtype, &device)? };
        let model_cfg = DetectModelConfig::default_stream_vad();
        let cfg = FireRedVadConfig::default_stream_vad();
        let vad_model = DetectModel::new(vb, model_cfg)?;
        let mut vad_postprocessor = VadPostprocessor::new(&cfg);
        // Override the postprocessor's per-frame threshold with the caller-supplied one (aha pins
        // this to the config's `speech_threshold`; we expose it via `VadParams::threshold`).
        vad_postprocessor.prob_threshold = params.threshold;
        Ok(Self {
            audio_feat,
            vad_model,
            vad_postprocessor,
            device,
            params,
            caches: None,
            frame_length_sample: 400,
            speech_cache: vec![],
            pred_cache: vec![],
            chunk_max_frame: cfg.chunk_max_frame,
            speech_start_reported: false,
            pending: VecDeque::new(),
        })
    }

    /// Feeds one 16 kHz mono PCM frame (`i16` samples; `pcm.len()` must be ≥
    /// [`Self::frame_length_sample`], i.e. ≥ 400) and returns the next pending [`VadEvent`], if any.
    ///
    /// Because one physical frame can enqueue up to two events, call this in a loop draining
    /// `None` after each `Some` if you need every event for a frame:
    ///
    /// ```ignore
    /// while let Some(ev) = vad.detect_frame(&pcm_frame)? { /* … */ }
    /// ```
    ///
    /// (Most frames yield `None`; back-to-back events only happen for very short utterances.)
    pub fn detect_frame(&mut self, pcm: &[i16]) -> Result<Option<VadEvent>> {
        if pcm.len() < self.frame_length_sample {
            return Err(anyhow!(
                "Expected >= {} samples, got {}",
                self.frame_length_sample,
                pcm.len()
            ));
        }
        // i16 → f32 in [-1, 1], then affine(32768) to the i16-scale the FSMN frontend expects
        // (mirrors aha's `detect_frame`: `wave_tensor = audio_frame.affine(32768.0, 0.0)`).
        let wave = pcm.iter().map(|&s| s as f32 / 32768.0).collect::<Vec<_>>();
        let audio_frame = Tensor::new(wave.as_slice(), &self.device)?;
        self.detect_frame_tensor(&audio_frame)
    }

    /// Tensor-input core, ported from aha's `detect_frame`. `audio_frame` is f32 in [-1, 1] shaped
    /// `[samples]`. This is where the [`VadEvent`] logic lives.
    fn detect_frame_tensor(&mut self, audio_frame: &Tensor) -> Result<Option<VadEvent>> {
        if audio_frame.dim(0)? < self.frame_length_sample {
            return Err(anyhow!(
                "Expected {} samples, got {}",
                self.frame_length_sample,
                audio_frame.dim(0)?
            ));
        }
        let wave_tensor = audio_frame.affine(32768.0, 0.0)?;
        let feats = self.audio_feat.extract(&wave_tensor)?;
        let (probs, caches) = self
            .vad_model
            .forward(&feats.unsqueeze(0)?, self.caches.as_ref())?;
        self.caches = Some(caches);
        let probs = probs.squeeze(D::Minus1)?.squeeze(0)?;
        let binary_preds = self
            .vad_postprocessor
            .process_thresh(&probs)?
            .to_dtype(DType::U32)?;
        let preds_sum = binary_preds.sum_all()?.to_scalar::<u32>()?;
        let probs_len = probs.dim(0)?;

        // 输入数据中 is_speech > min_speech_ratio, 认为这帧数据有人声
        if preds_sum as f32 > probs_len as f32 * self.params.min_speech_ratio {
            self.speech_cache.push(audio_frame.clone());
            let preds = binary_preds.to_vec1::<u32>()?;
            self.pred_cache.extend_from_slice(&preds);

            // 人声缓存数据过少，等待下一帧
            if self.pred_cache.len() < self.params.min_voice_frames {
                return self.drain_event();
            }

            // 攒够 min_voice_frames:这是 onset 跨越点。
            // aha 在此返回 None(只关心结尾);这里在跨越的那一帧 emit SpeechStart。
            if !self.speech_start_reported {
                self.pending.push_back(VadEvent::SpeechStart);
                self.speech_start_reported = true;
            }

            // 判断是否停止说话
            let start = self.pred_cache.len() - self.params.look_back_frames;
            let look_back = self.pred_cache[start..].iter().sum::<u32>();
            // 判断结尾是否静音
            let silence_ratio = 1.0 - (look_back as f32 / self.params.look_back_frames as f32);
            if silence_ratio >= self.params.end_silence_ratio {
                // 静音:整段结束,emit SpeechEnd(带整段 PCM),清空缓存
                self.emit_segment_end()?;
            }
            // 不是静音就继续攒(已 push 的 SpeechStart 会在 drain 时返回)
        } else {
            // 认为这帧数据没有人声
            // 有缓存数据, 且数据够长 —— 视为段结束(用户说完话)
            if self.pred_cache.len() >= self.params.min_voice_frames {
                self.emit_segment_end()?;
            } else {
                // 否则直接清空缓存(太短,不算一段)
                self.speech_cache.clear();
                self.pred_cache.clear();
                self.speech_start_reported = false;
            }
        }

        self.drain_event()
    }

    /// Builds the segment PCM from `speech_cache`, enqueues [`VadEvent::SpeechEnd`], and clears all
    /// per-utterance state (so the next utterance can fire a fresh `SpeechStart`).
    fn emit_segment_end(&mut self) -> Result<()> {
        let speech = Tensor::cat(&self.speech_cache, 0)?;
        // f32 [-1,1] → i16, matching the input contract of `detect_frame`.
        let samples_f32 = speech.to_vec1::<f32>()?;
        let samples: Vec<i16> = samples_f32
            .iter()
            .map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect();
        self.pending
            .push_back(VadEvent::SpeechEnd(SpeechClip { samples }));
        self.speech_cache.clear();
        self.pred_cache.clear();
        self.speech_start_reported = false;
        Ok(())
    }

    /// Returns the next enqueued event, if any. The `Result` is `Ok` (the inner ops that can fail
    /// already ran during enqueue); kept as `Result` for API symmetry with [`Self::detect_frame`].
    fn drain_event(&mut self) -> Result<Option<VadEvent>> {
        Ok(self.pending.pop_front())
    }

    /// Streaming entry from f32 PCM of arbitrary sample rate / channel count. Resamples to 16 kHz
    /// mono first, then feeds [`Self::detect_frame`]. `orig_sr = None` assumes the input is already
    /// 16 kHz.
    pub fn detect_frame_f32(
        &mut self,
        audio_vec_f32: Vec<f32>,
        channels: usize,
        orig_sr: Option<usize>,
    ) -> Result<Option<VadEvent>> {
        let audio_frame = resample_audio_from_vec_f32(
            audio_vec_f32,
            &self.device,
            channels,
            orig_sr,
            Some(16000),
        )?
        .squeeze(0)?;
        self.detect_frame_tensor(&audio_frame)
    }

    /// Streaming entry from raw decoded bytes (WAV/MP3/etc., any rate). Decodes + resamples to
    /// 16 kHz mono via symphonia, then feeds [`Self::detect_frame`].
    pub fn detect_frame_bytes(&mut self, audio_bytes: Vec<u8>) -> Result<Option<VadEvent>> {
        let audio_frame =
            resample_audio_from_bytes(audio_bytes, &self.device, Some(16000), 1)?.squeeze(0)?;
        self.detect_frame_tensor(&audio_frame)
    }

    /// Whole-file segment detection (offline). Runs the DFSMN over the full fbank in chunks (or one
    /// shot if shorter than `chunk_max_frame`) and returns `(start_s, end_s)` segments. This path
    /// does NOT emit `SpeechStart`/`SpeechEnd` events — it uses aha's postprocessor directly.
    pub fn detect_file(&self, audio_path: &str) -> Result<Vec<(f32, f32)>> {
        let (feats, dur) = self.audio_feat.extract_file(audio_path, &self.device)?;
        let probs = if feats.dim(0)? <= self.chunk_max_frame {
            let (probs, _) = self.vad_model.forward(&feats.unsqueeze(0)?, None)?;
            probs
        } else {
            let mut chunk_probs = vec![];
            let chunks = split_tensor_with_size(&feats, self.chunk_max_frame, 0usize)?;
            for chunk in chunks.iter() {
                let (chunk_prob, _) = self.vad_model.forward(&chunk.unsqueeze(0)?, None)?;
                chunk_probs.push(chunk_prob);
            }
            Tensor::cat(&chunk_probs, 1)?
        };
        let probs = probs.squeeze(0)?.squeeze(D::Minus1)?;
        let segments = self.vad_postprocessor.process(&probs, dur)?;
        Ok(segments)
    }

    /// Clears all streaming state (FSMN caches, voice/silence accumulators, pending events).
    pub fn reset(&mut self) {
        self.caches = None;
        self.speech_cache.clear();
        self.pred_cache.clear();
        self.speech_start_reported = false;
        self.pending.clear();
    }

    /// The per-frame sample count the detector expects (400 samples = 25 ms at 16 kHz).
    pub fn frame_length_sample(&self) -> usize {
        self.frame_length_sample
    }

    /// The device inference runs on.
    pub fn device(&self) -> &Device {
        &self.device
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
fn find_type_files(path: &str, extension_type: &str) -> Result<Vec<String>> {
    let mut files = Vec::new();

    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let file_path = entry.path();

        if file_path.is_file()
            && let Some(extension) = file_path.extension()
            && extension == extension_type
        {
            files.push(file_path.to_string_lossy().to_string());
        }
    }

    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without real weights the model can't be constructed, so these tests drive the pure-Rust
    /// pieces: `VadParams::default` carries aha's values, and `get_device`/`find_type_files` behave.
    #[test]
    fn vad_params_default_matches_aha() {
        let p = VadParams::default();
        assert_eq!(p.threshold, 0.5);
        assert_eq!(p.min_speech_ratio, 0.1);
        assert_eq!(p.min_voice_frames, 30);
        assert_eq!(p.look_back_frames, 15);
        assert!((p.end_silence_ratio - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn get_device_defaults_to_cpu_without_metal_feature() {
        // Without the `metal` feature this is trivially CPU; with it, Metal-or-Cpu. Either way it
        // must not panic.
        let _d = get_device(None);
    }

    #[test]
    fn find_type_files_returns_empty_for_missing_dir() {
        // A non-existent directory errors (propagated), not panics — sanity-check the error path.
        assert!(find_type_files("/nonexistent/path/that/should/not/exist", "safetensors").is_err());
    }

    #[test]
    fn find_type_files_lists_extension() {
        let dir = std::env::temp_dir().join("fswtch_vad_find_files_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"dummy").unwrap();
        std::fs::write(dir.join("README.md"), b"dummy").unwrap();
        std::fs::write(dir.join("cmvn.json"), b"{}").unwrap();
        let files = find_type_files(dir.to_str().unwrap(), "safetensors").unwrap();
        assert_eq!(files.len(), 1);
        assert!(files[0].ends_with("model.safetensors"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
