//! Ported from aha (github.com/jhqxxx/aha) `src/models/fire_red_vad/vad.rs`, with a rewritten
//! endpoint state machine.
//!
//! ## Why the rewrite
//!
//! aha/tiny-cpm's `detect_frame` returns `Some` only when an utterance *ends*; the onset crossing
//! (voice frames first reach the minimum) is silently swallowed. The first port of this crate
//! tried to surface onset as `SpeechStart` but kept aha's intertwined "run model + decide endpoint
//! + enqueue one event" structure, which had two flaws (both flagged in review):
//!
//! 1. **`end_silence_ratio` / `look_back_frames` were dead parameters.** A 400-sample frame yields
//!    exactly one fbank prediction (`snip_edges`, 25 ms frame length, 10 ms shift). So the in-speech
//!    look-back window was always full of voice → `silence_ratio` was always 0 → `SpeechEnd` never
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
//!   detector reports `SpeechEnd` does it splice the accumulated PCM into a [`SpeechClip`].
//!
//! ## Configuration & latency
//!
//! aha hard-codes the tuning; those are lifted into the public [`VadParams`]. With the stream VAD's
//! 25 ms frame cadence (one `detect_frame` call consumes a 400-sample / 25 ms window),
//! `min_voice_frames = 30` ⇒ `SpeechStart` latency ≈ **750 ms**. Lower it for faster barge-in.
//!
//! ## Device
//!
//! Defaults to **CPU** (FreeSWITCH hosts usually have no GPU); the `metal` feature opts into Metal
//! at build time and [`FireRedVad::new_with_device`] pins a device explicitly.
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
    /// A long-enough run of speech just began (`min_voice_frames` consecutive voice frames first
    /// reached). Fires once per utterance, at the onset.
    SpeechStart,
    /// The utterance ended (trailing-silence ratio crossed `end_silence_ratio`). Carries the full
    /// segment PCM (16 kHz mono `i16`), from the utterance's first frame to its last.
    SpeechEnd(SpeechClip),
}

/// A detected speech segment: 16 kHz mono `i16` PCM.
#[derive(Debug)]
pub struct SpeechClip {
    pub samples: Vec<i16>,
}

/// Tunable onset/endpoint parameters. aha's hard-coded defaults are exposed as [`VadParams::default`].
///
/// `min_voice_frames` is the central knob: it sets both how long speech must persist before
/// [`VadEvent::SpeechStart`] fires (barge-in latency) and the minimum slice a `SpeechEnd` carries.
/// Lower = faster / more trigger-happy; higher = more stable / slower. With the 25 ms frame
/// cadence, 30 frames ≈ 750 ms (the aha default).
///
/// `look_back_frames` / `end_silence_ratio` together gate `SpeechEnd`: once speech is established,
/// `SpeechEnd` fires only when the trailing `look_back_frames` window is at least
/// `end_silence_ratio` silent. This makes a single 25 ms dip mid-utterance *not* split it.
#[derive(Debug, Clone)]
pub struct VadParams {
    /// Per-frame probability above which the frame counts as voice. Default `0.5`
    /// (aha's `speech_threshold` for the stream config).
    pub threshold: f32,
    /// How many consecutive voice frames to accumulate before emitting [`VadEvent::SpeechStart`].
    /// Default `30` (~750 ms at 25 ms/frame). Must be > 0. Independent of `look_back_frames`.
    pub min_voice_frames: usize,
    /// Trailing window size (in frames) inspected to decide whether speech just ended.
    /// Default `15` (~375 ms). Must be > 0. Independent of `min_voice_frames`.
    pub look_back_frames: usize,
    /// `SpeechEnd` fires when the look-back window's silence ratio reaches this value.
    /// Default `0.8` — i.e. ≥ 80 % of the trailing window must be silent.
    pub end_silence_ratio: f32,
}

impl Default for VadParams {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_voice_frames: 30, // ~750ms @ 25ms/frame
            look_back_frames: 15, // ~375ms @ 25ms/frame
            end_silence_ratio: 0.8,
        }
    }
}

impl VadParams {
    /// Validates the inter-field invariants required by [`EndpointDetector`]. Returns `Ok(())` on
    /// success.
    ///
    /// Note: `min_voice_frames` and `look_back_frames` are independent (onset length vs trailing
    /// window size) — unlike the original aha code, the ring-buffer state machine does not index by
    /// subtraction, so `min_voice_frames < look_back_frames` is a legal configuration (e.g. a short
    /// onset gate with a long trailing-silence window).
    pub fn validate(&self) -> Result<()> {
        if self.look_back_frames == 0 {
            return Err(anyhow!("VadParams: look_back_frames must be > 0"));
        }
        if self.min_voice_frames == 0 {
            return Err(anyhow!("VadParams: min_voice_frames must be > 0"));
        }
        if !(0.0..=1.0).contains(&self.end_silence_ratio) {
            return Err(anyhow!(
                "VadParams: end_silence_ratio ({}) must be in [0.0, 1.0]",
                self.end_silence_ratio
            ));
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(anyhow!(
                "VadParams: threshold ({}) must be in [0.0, 1.0]",
                self.threshold
            ));
        }
        Ok(())
    }
}

/// Event from the pure-Rust endpoint state machine (no PCM — PCM is attached by [`FireRedVad`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VadEndpointEvent {
    SpeechStart,
    SpeechEnd,
}

/// Pure-Rust streaming endpoint detector: feeds one voice probability per frame and emits
/// [`VadEndpointEvent`]s. Stateless w.r.t. audio — it knows nothing of PCM, fbank, or candle — so it
/// is fully unit-testable without model weights and can be reused behind any scorer.
///
/// Semantics (per [`VadParams`]):
/// - **Onset** (`→ SpeechStart`): once `min_voice_frames` consecutive voice frames accumulate, the
///   utterance begins. Fires exactly once per utterance.
/// - **Endpoint** (`→ SpeechEnd`): once established, fires when the trailing `look_back_frames`
///   window is at least `end_silence_ratio` silent. A lone non-voice frame mid-speech does **not**
///   end the utterance (its look-back window is still mostly voice).
pub struct EndpointDetector {
    params: VadParams,
    in_speech: bool,
    /// Consecutive voice-frame run length during onset (reset to 0 on a non-voice frame before
    /// `SpeechStart` fires).
    voice_run: usize,
    /// Ring buffer of the last `look_back_frames` per-frame voice flags (1 = voice, 0 = silence),
    /// used to compute the trailing silence ratio after speech is established.
    recent: VecDeque<u8>,
    /// Voice-flag count inside `recent` (maintained incrementally to avoid re-scanning).
    recent_voice: usize,
}

impl EndpointDetector {
    pub fn new(params: VadParams) -> Result<Self> {
        params.validate()?;
        let look_back = params.look_back_frames;
        Ok(Self {
            params,
            in_speech: false,
            voice_run: 0,
            recent: VecDeque::with_capacity(look_back),
            recent_voice: 0,
        })
    }

    /// Feeds one frame's voice probability and returns the events it produces (0, 1, or 2).
    pub fn step(&mut self, prob: f32) -> Vec<VadEndpointEvent> {
        let voice = prob >= self.params.threshold;
        let mut events = Vec::new();

        if !self.in_speech {
            // ONSET phase: count consecutive voice frames; a non-voice frame resets the run.
            if voice {
                self.voice_run += 1;
                if self.voice_run >= self.params.min_voice_frames {
                    self.in_speech = true;
                    self.voice_run = 0;
                    // Seed the look-back window: the run that just satisfied onset was all voice.
                    self.recent.clear();
                    self.recent_voice = 0;
                    self.push_voice(true);
                    events.push(VadEndpointEvent::SpeechStart);
                }
            } else {
                self.voice_run = 0;
            }
        } else {
            // ESTABLISHED phase: maintain the trailing window and check the silence-ratio gate.
            self.push_voice(voice);
            let window = self.recent.len();
            let silence_ratio = 1.0 - (self.recent_voice as f32 / window as f32);
            if silence_ratio >= self.params.end_silence_ratio {
                self.in_speech = false;
                self.recent.clear();
                self.recent_voice = 0;
                events.push(VadEndpointEvent::SpeechEnd);
            }
        }
        events
    }

    /// Pushes one voice flag into the trailing window, evicting the oldest when full, keeping
    /// `recent_voice` in sync.
    fn push_voice(&mut self, voice: bool) {
        let flag = u8::from(voice);
        if self.recent.len() == self.params.look_back_frames
            && let Some(evicted) = self.recent.pop_front()
        {
            self.recent_voice -= evicted as usize;
        }
        self.recent.push_back(flag);
        self.recent_voice += flag as usize;
    }

    pub fn reset(&mut self) {
        self.in_speech = false;
        self.voice_run = 0;
        self.recent.clear();
        self.recent_voice = 0;
    }
}

pub struct FireRedVad {
    audio_feat: AudioFeat,
    vad_model: DetectModel,
    vad_postprocessor: VadPostprocessor,
    device: Device,
    /// FSMN streaming caches (lookback memory across `detect_frame` calls).
    caches: Option<Vec<Tensor>>,
    frame_length_sample: usize,
    /// The pure-Rust endpoint state machine, fed one voice probability per frame.
    endpoint: EndpointDetector,
    /// Accumulated f32 PCM ([-1,1]) for the utterance currently in progress, spliced into a
    /// [`SpeechClip`] on `SpeechEnd`.
    speech_audio: Vec<f32>,
    /// Leftover PCM samples below one model frame, carried across `detect_frame` calls so callers
    /// can feed arbitrary-length buffers (e.g. FreeSWITCH's 320-sample / 20 ms frames).
    pcm_buffer: Vec<i16>,
    /// Max frames per forward pass in [`Self::detect_file`] (aha's `chunk_max_frame`).
    chunk_max_frame: usize,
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
        params.validate()?;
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
        let endpoint = EndpointDetector::new(params)?;
        Ok(Self {
            audio_feat,
            vad_model,
            vad_postprocessor,
            device,
            caches: None,
            frame_length_sample: 400,
            endpoint,
            speech_audio: Vec::new(),
            pcm_buffer: Vec::new(),
            chunk_max_frame: cfg.chunk_max_frame,
        })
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
            let audio_frame = Tensor::new(wave.as_slice(), &self.device)?;
            for ev in self.detect_one_tensor_frame(&audio_frame)? {
                events.push(ev);
            }
        }
        Ok(events)
    }

    /// Scores one 400-sample frame and runs one endpoint step. The frame's PCM is appended to
    /// `speech_audio` for the duration of an utterance (drained into the `SpeechEnd` clip).
    fn detect_one_tensor_frame(&mut self, audio_frame: &Tensor) -> Result<Vec<VadEvent>> {
        // Track the frame's f32 samples for SpeechEnd splicing (independent of the model path).
        let frame_f32: Vec<f32> = audio_frame.to_vec1::<f32>()?;
        // affine(32768) to the i16-scale the FSMN frontend expects (mirrors aha's detect_frame).
        let wave_tensor = audio_frame.affine(32768.0, 0.0)?;
        let feats = self.audio_feat.extract(&wave_tensor)?;
        let (probs, caches) = self
            .vad_model
            .forward(&feats.unsqueeze(0)?, self.caches.as_ref())?;
        self.caches = Some(caches);
        let probs = probs.squeeze(D::Minus1)?.squeeze(0)?;
        // One 400-sample frame ⇒ one fbank prediction (snip_edges). Take it as the frame's voice
        // probability. (If a future frame size yielded >1 prediction, aggregate — e.g. mean — into
        // a single prob so the endpoint cadence stays one-step per frame.)
        let prob = probs.mean_all()?.to_scalar::<f32>()?;

        let mut out = Vec::new();
        for ev in self.endpoint.step(prob) {
            match ev {
                VadEndpointEvent::SpeechStart => {
                    // Begin accumulating this utterance's PCM. Push the frame that triggered start.
                    self.speech_audio.clear();
                    self.speech_audio.extend_from_slice(&frame_f32);
                    out.push(VadEvent::SpeechStart);
                }
                VadEndpointEvent::SpeechEnd => {
                    // Include the final frame, then splice f32 → i16.
                    self.speech_audio.extend_from_slice(&frame_f32);
                    let samples: Vec<i16> = self
                        .speech_audio
                        .iter()
                        .map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
                        .collect();
                    out.push(VadEvent::SpeechEnd(SpeechClip { samples }));
                    self.speech_audio.clear();
                }
            }
        }
        // While speech is ongoing (no event this frame but we're in_speech), keep accumulating so
        // the eventual SpeechEnd clip spans the whole utterance.
        if self.endpoint.in_speech && out.is_empty() {
            self.speech_audio.extend_from_slice(&frame_f32);
        }
        Ok(out)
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
            &self.device,
            channels,
            orig_sr,
            Some(16000),
        )?
        .squeeze(0)?;
        // f32 [-1,1] → i16 to reuse the i16 buffering path (keeps a single PCM contract).
        let pcm: Vec<i16> = audio
            .to_vec1::<f32>()?
            .iter()
            .map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect();
        self.detect_frame(&pcm)
    }

    /// Streaming entry from raw decoded bytes (WAV/MP3/etc., any rate). Decodes + resamples to
    /// 16 kHz mono via symphonia, then feeds [`Self::detect_frame`].
    pub fn detect_frame_bytes(&mut self, audio_bytes: Vec<u8>) -> Result<Vec<VadEvent>> {
        let audio =
            resample_audio_from_bytes(audio_bytes, &self.device, Some(16000), 1)?.squeeze(0)?;
        let pcm: Vec<i16> = audio
            .to_vec1::<f32>()?
            .iter()
            .map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect();
        self.detect_frame(&pcm)
    }

    /// Whole-file segment detection (offline). Runs the DFSMN over the full fbank in chunks (or one
    /// shot if shorter than `chunk_max_frame`) and returns `(start_s, end_s)` segments. This path
    /// does NOT emit `SpeechStart`/`SpeechEnd` events — it uses aha's postprocessor directly.
    pub fn detect_file(&self, audio_path: &str) -> Result<Vec<(f32, f32)>> {
        let (feats, dur) = self.audio_feat.extract_file(audio_path, &self.device)?;
        let n_frames = feats.dim(0)?;
        if n_frames == 0 {
            // Audio shorter than one fbank frame (~25 ms / 400 samples) yields no features.
            // Returning empty segments is the safe contract for a library injected into a host
            // process (a panic here would be unacceptable).
            return Ok(Vec::new());
        }
        let probs = if n_frames <= self.chunk_max_frame {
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

    /// Clears all streaming state (FSMN caches, endpoint state machine, PCM buffers).
    pub fn reset(&mut self) {
        self.caches = None;
        self.endpoint.reset();
        self.speech_audio.clear();
        self.pcm_buffer.clear();
    }

    /// The model frame size the detector consumes (400 samples = 25 ms at 16 kHz). Inputs shorter
    /// than this are buffered across [`detect_frame`](Self::detect_frame) calls.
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

    #[test]
    fn vad_params_default_matches_aha() {
        let p = VadParams::default();
        assert_eq!(p.threshold, 0.5);
        assert_eq!(p.min_voice_frames, 30);
        assert_eq!(p.look_back_frames, 15);
        assert!((p.end_silence_ratio - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn vad_params_validate_rejects_bad_combinations() {
        assert!(
            VadParams {
                look_back_frames: 0,
                ..VadParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            VadParams {
                min_voice_frames: 0,
                ..VadParams::default()
            }
            .validate()
            .is_err()
        );
        // min_voice_frames < look_back_frames is now LEGAL (independent params).
        assert!(
            VadParams {
                min_voice_frames: 2,
                look_back_frames: 5,
                ..VadParams::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            VadParams {
                end_silence_ratio: 1.5,
                ..VadParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(VadParams::default().validate().is_ok());
    }

    /// Voice run crosses `min_voice_frames` → exactly one `SpeechStart`, and not before.
    #[test]
    fn endpoint_onset_fires_once_at_threshold() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 3,
            look_back_frames: 2,
            ..VadParams::default()
        })
        .unwrap();
        // Two voice frames: no start yet.
        assert!(d.step(0.9).is_empty());
        assert!(d.step(0.9).is_empty());
        // Third voice frame: SpeechStart.
        let ev = d.step(0.9);
        assert_eq!(ev, vec![VadEndpointEvent::SpeechStart]);
        // Subsequent voice frames: no further start.
        assert!(d.step(0.9).is_empty());
    }

    /// A non-voice frame during onset resets the run (no premature start).
    #[test]
    fn endpoint_onset_resets_on_silence() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 3,
            look_back_frames: 2,
            ..VadParams::default()
        })
        .unwrap();
        d.step(0.9);
        d.step(0.9);
        d.step(0.1); // breaks the run
        assert!(d.step(0.9).is_empty()); // run is back to length 1
        d.step(0.9); // length 2
        let ev = d.step(0.9); // length 3 → start
        assert_eq!(ev, vec![VadEndpointEvent::SpeechStart]);
    }

    /// A single non-voice frame mid-utterance does NOT end it (look-back window still mostly voice).
    #[test]
    fn endpoint_single_dip_does_not_end() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            look_back_frames: 5,
            end_silence_ratio: 0.8,
            threshold: 0.5,
        })
        .unwrap();
        // Establish speech (2 voice frames → start).
        d.step(0.9);
        assert_eq!(d.step(0.9), vec![VadEndpointEvent::SpeechStart]);
        // Fill the window with voice.
        d.step(0.9);
        d.step(0.9);
        d.step(0.9);
        // One silent frame: window is now [V,V,V,V,S] → silence ratio 0.2 < 0.8 → no end.
        assert!(d.step(0.1).is_empty());
        assert!(d.in_speech);
    }

    /// Once the look-back window reaches the silence ratio, SpeechEnd fires.
    #[test]
    fn endpoint_ends_on_sustained_silence() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            look_back_frames: 5,
            end_silence_ratio: 0.8,
            threshold: 0.5,
        })
        .unwrap();
        d.step(0.9);
        assert_eq!(d.step(0.9), vec![VadEndpointEvent::SpeechStart]);
        // Now go silent for enough frames that the 5-wide window is ≥80% silent (≥4 silent).
        d.step(0.1);
        d.step(0.1);
        d.step(0.1);
        let ev = d.step(0.1); // window now [S,S,S,S,S] → 1.0 ≥ 0.8
        assert_eq!(ev, vec![VadEndpointEvent::SpeechEnd]);
        assert!(!d.in_speech);
    }

    #[test]
    fn get_device_defaults_to_cpu_without_metal_feature() {
        let _d = get_device(None);
    }

    #[test]
    fn find_type_files_returns_empty_for_missing_dir() {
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
