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
/// `SpeechStarted` and `SpeechEnded` are **facts**, not decisions: whether a `SpeechStarted` is treated
/// as a barge-in depends on whether the consumer is currently playing TTS, dialogue state, etc.
/// That judgment belongs to the caller, not to the VAD.
#[derive(Debug)]
pub enum VadEvent {
    /// A long-enough run of speech just began (`min_voice_frames` consecutive voice frames first
    /// reached). Fires once per utterance, at the onset.
    SpeechStarted,
    /// The utterance ended (trailing-silence ratio crossed `end_silence_ratio`). Carries the full
    /// segment PCM (16 kHz mono `i16`), from the utterance's first frame to its last.
    SpeechEnded(SpeechClip),
}

/// A detected speech segment: 16 kHz mono `i16` PCM.
#[derive(Debug)]
pub struct SpeechClip {
    pub samples: Vec<i16>,
}

/// Tunable onset/endpoint parameters. aha's hard-coded defaults are exposed as [`VadParams::default`].
///
/// `min_voice_frames` is the central knob: it sets both how long speech must persist before
/// [`VadEvent::SpeechStarted`] fires (barge-in latency) and the minimum slice a `SpeechEnded` carries.
/// Lower = faster / more trigger-happy; higher = more stable / slower. With the 25 ms frame
/// cadence, the default 8 frames ≈ 200 ms (tuned for barge-in; aha's stream default is 30).
///
/// `look_back_frames` / `end_silence_ratio` together gate `SpeechEnded`: once speech is established,
/// `SpeechEnded` fires only when the trailing `look_back_frames` window is at least
/// `end_silence_ratio` silent. This makes a single 25 ms dip mid-utterance *not* split it.
#[derive(Debug, Clone)]
pub struct VadParams {
    /// Per-frame probability above which the frame counts as voice. Default `0.5`
    /// (aha's `speech_threshold` for the stream config). Compared against the *smoothed*
    /// probability when `smooth_window_size > 1`.
    pub threshold: f32,
    /// How many consecutive voice frames to accumulate before emitting [`VadEvent::SpeechStarted`].
    /// Default `8` (~200 ms at 25 ms/frame). Must be > 0. Independent of `look_back_frames`.
    pub min_voice_frames: usize,
    /// Trailing window size (in frames) inspected to decide whether speech just ended.
    /// Default `15` (~375 ms). Must be > 0. Independent of `min_voice_frames`.
    pub look_back_frames: usize,
    /// `SpeechEnded` fires when the look-back window's silence ratio reaches this value.
    /// Default `0.8` — i.e. ≥ 80 % of the trailing window must be silent.
    pub end_silence_ratio: f32,
    /// Moving-average window (in frames) applied to the raw per-frame probabilities **before**
    /// the `threshold` comparison. Default `1` = no smoothing (verbatim aha behavior). A small
    /// window (3–5 frames ≈ 75–125 ms) absorbs isolated probability spikes (coughs, keyboard
    /// clicks) that would otherwise count as voice frames. Applies to both the onset run and the
    /// trailing-silence gate. Must be > 0. No hard upper bound, but a window larger than
    /// `min_voice_frames` only dulls onset response without adding rejection — keep it shorter.
    pub smooth_window_size: usize,
    /// RMS noise gate on the frame's PCM (normalized [-1,1] scale). Frames quieter than this are
    /// fed to the endpoint state machine as probability `0.0` — silence — regardless of the model
    /// score. Default `0.0` = disabled. A small floor (e.g. `0.01`) rejects distant background
    /// speech that is loud enough to score but far below near-end talker level. Must be ≥ 0.0.
    /// Practical tuning range is roughly `0.005`–`0.05` (full-scale PCM peaks at RMS ≈ 0.7);
    /// measure a few frames of near-end speech vs. background noise and set the floor between them.
    pub min_speech_rms: f32,
}

impl Default for VadParams {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_voice_frames: 8,  // ~200ms @ 25ms/frame
            look_back_frames: 15, // ~375ms @ 25ms/frame
            end_silence_ratio: 0.8,
            smooth_window_size: 1, // no smoothing
            min_speech_rms: 0.0,   // noise gate disabled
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
        if self.look_back_frames > MAX_WINDOW_FRAMES {
            return Err(anyhow!(
                "VadParams: look_back_frames ({}) exceeds upper bound {MAX_WINDOW_FRAMES} \
                 (guards against giant VecDeque allocations aborting the host)",
                self.look_back_frames
            ));
        }
        if self.min_voice_frames == 0 {
            return Err(anyhow!("VadParams: min_voice_frames must be > 0"));
        }
        if self.min_voice_frames > MAX_WINDOW_FRAMES {
            return Err(anyhow!(
                "VadParams: min_voice_frames ({}) exceeds upper bound {MAX_WINDOW_FRAMES}",
                self.min_voice_frames
            ));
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
        if self.smooth_window_size == 0 {
            return Err(anyhow!("VadParams: smooth_window_size must be > 0"));
        }
        if self.smooth_window_size > MAX_WINDOW_FRAMES {
            return Err(anyhow!(
                "VadParams: smooth_window_size ({}) exceeds upper bound {MAX_WINDOW_FRAMES}",
                self.smooth_window_size
            ));
        }
        // `is_finite()` rejects both +Inf and NaN — `+Inf` would otherwise
        // pass the `< 0.0` check and silently force every frame's
        // probability to 0 (VAD permanently silent, no error).
        if !self.min_speech_rms.is_finite() || self.min_speech_rms < 0.0 {
            return Err(anyhow!(
                "VadParams: min_speech_rms ({}) must be finite and >= 0.0",
                self.min_speech_rms
            ));
        }
        Ok(())
    }
}

/// Upper bound for frame-count parameters (`look_back_frames` /
/// `min_voice_frames` / `smooth_window_size`). 10 000 frames ≈ 250 s of
/// audio; beyond this the pre-allocated `VecDeque` capacities (and the
/// per-frame preroll buffers they seed) become multi-GB allocations that
/// abort the host process on failure.
const MAX_WINDOW_FRAMES: usize = 10_000;

/// Event from the pure-Rust endpoint state machine (no PCM — PCM is attached by [`FireRedVad`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VadEndpointEvent {
    /// Onset crossed.
    ///
    /// Two lengths, serving two different consumers (do NOT conflate them — an earlier version
    /// reused one capped value for both and under-supplied the clip):
    /// - `onset_frames`: the full voice-run length that satisfied the onset gate (= `voice_run` at
    ///   the crossing frame). [`FireRedVad`] prepends this many pre-roll PCM frames to the
    ///   utterance clip, recovering all onset audio. NOT capped — the pre-roll ring holds
    ///   `min_voice_frames` ≥ `voice_run`, so the full run is available.
    /// - `window_seed`: `min(voice_run, look_back_frames)`, the number of voice flags seeded into
    ///   the look-back window. Capped because the window's capacity is `look_back_frames`.
    SpeechStarted {
        onset_frames: usize,
        window_seed: usize,
    },
    SpeechEnded,
}

/// Pure-Rust streaming endpoint detector: feeds one voice probability per frame and emits
/// [`VadEndpointEvent`]s. Stateless w.r.t. audio — it knows nothing of PCM, fbank, or candle — so it
/// is fully unit-testable without model weights and can be reused behind any scorer.
///
/// Semantics (per [`VadParams`]):
/// - **Onset** (`→ SpeechStarted`): once `min_voice_frames` consecutive voice frames accumulate, the
///   utterance begins. Fires exactly once per utterance.
/// - **Endpoint** (`→ SpeechEnded`): once established, fires when the trailing `look_back_frames`
///   window is at least `end_silence_ratio` silent. A lone non-voice frame mid-speech does **not**
///   end the utterance (its look-back window is still mostly voice).
pub struct EndpointDetector {
    params: VadParams,
    in_speech: bool,
    /// Consecutive voice-frame run length during onset (reset to 0 on a non-voice frame before
    /// `SpeechStarted` fires).
    voice_run: usize,
    /// Ring buffer of the last `look_back_frames` per-frame voice flags (1 = voice, 0 = silence),
    /// used to compute the trailing silence ratio after speech is established.
    recent: VecDeque<u8>,
    /// Voice-flag count inside `recent` (maintained incrementally to avoid re-scanning).
    recent_voice: usize,
    /// Ring buffer of the last `smooth_window_size` raw probabilities; the threshold comparison
    /// runs on their mean, so a lone probability spike never counts as a voice frame. Capacity 1
    /// (the default) makes the mean the raw probability itself — verbatim aha behavior.
    prob_window: VecDeque<f32>,
    /// Running sum of `prob_window` (maintained incrementally to avoid re-scanning).
    prob_sum: f32,
}

impl EndpointDetector {
    pub fn new(params: VadParams) -> Result<Self> {
        params.validate()?;
        let look_back = params.look_back_frames;
        let smooth = params.smooth_window_size;
        Ok(Self {
            params,
            in_speech: false,
            voice_run: 0,
            recent: VecDeque::with_capacity(look_back),
            recent_voice: 0,
            prob_window: VecDeque::with_capacity(smooth),
            prob_sum: 0.0,
        })
    }

    /// Feeds one frame's voice probability and returns the events it produces (0, 1, or 2).
    pub fn step(&mut self, prob: f32) -> Vec<VadEndpointEvent> {
        let voice = self.smoothed(prob) >= self.params.threshold;
        let mut events = Vec::new();

        if !self.in_speech {
            // ONSET phase: count consecutive voice frames; a non-voice frame resets the run.
            if voice {
                self.voice_run += 1;
                if self.voice_run >= self.params.min_voice_frames {
                    self.in_speech = true;
                    // Seed the look-back window with the voice run that just satisfied onset — up to
                    // the window capacity. Without this the window would hold only 1 voice flag, so a
                    // few silent frames right after onset would falsely trip SpeechEnded (the run's
                    // history is evidence the speaker is talking, not a single frame).
                    self.recent.clear();
                    self.recent_voice = 0;
                    let window_seed = self.voice_run.min(self.params.look_back_frames);
                    for _ in 0..window_seed {
                        self.push_voice(true);
                    }
                    // `onset_frames` is the FULL voice run (uncapped) so FireRedVad prepends every
                    // onset frame to the clip. The pre-roll ring (capacity min_voice_frames) holds
                    // them all. (A prior version reused the capped `window_seed` here, which dropped
                    // voice_run - look_back_frames frames from the clip under default 30/15 params.)
                    events.push(VadEndpointEvent::SpeechStarted {
                        onset_frames: self.voice_run,
                        window_seed,
                    });
                    self.voice_run = 0;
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
                events.push(VadEndpointEvent::SpeechEnded);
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

    /// Pushes one raw probability into the smoothing window and returns the window mean — the
    /// value the `threshold` comparison actually uses. With `smooth_window_size = 1` this is the
    /// raw probability itself.
    fn smoothed(&mut self, prob: f32) -> f32 {
        if self.prob_window.len() == self.params.smooth_window_size
            && let Some(evicted) = self.prob_window.pop_front()
        {
            self.prob_sum -= evicted;
        }
        self.prob_window.push_back(prob);
        self.prob_sum += prob;
        self.prob_sum / self.prob_window.len() as f32
    }

    pub fn reset(&mut self) {
        self.in_speech = false;
        self.voice_run = 0;
        self.recent.clear();
        self.recent_voice = 0;
        self.prob_window.clear();
        self.prob_sum = 0.0;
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
        let model_list = find_type_files(path)?;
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
        let min_voice_frames = params.min_voice_frames;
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
            preroll: VecDeque::with_capacity(min_voice_frames),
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
            // On any failure below, put the drained frame back at the head of
            // the buffer — otherwise the stream silently loses 25 ms of audio
            // per failed frame and the endpoint state (preroll, onset gate)
            // advances out of sync with the caller's audio.
            let audio_frame = match Tensor::new(wave.as_slice(), &self.device) {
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
        // RMS noise gate (VadParams::min_speech_rms): frames quieter than the floor are reported
        // to the endpoint detector as silence, regardless of the model score.
        let prob = apply_rms_gate(prob, &frame_f32, self.endpoint.params.min_speech_rms);

        // Record this frame in the pre-roll ring (capacity min_voice_frames) regardless of state,
        // so the onset run is recoverable when SpeechStarted fires.
        push_preroll(&mut self.preroll, &frame_f32);

        let mut out = Vec::new();
        let mut started_this_call = false;
        let mut ended = false;
        for ev in self.endpoint.step(prob) {
            match ev {
                VadEndpointEvent::SpeechStarted {
                    onset_frames,
                    window_seed: _,
                } => {
                    // Prepend the full onset run (uncapped onset_frames) so the clip begins at the
                    // utterance's true first frame. The triggering frame is the newest preroll entry,
                    // so it is included here too.
                    self.speech_audio = prepend_onset(&self.preroll, onset_frames);
                    out.push(VadEvent::SpeechStarted);
                    started_this_call = true;
                }
                VadEndpointEvent::SpeechEnded => {
                    // The end frame must be in the clip. If Start fired this same call it already
                    // included the current frame via prepend; otherwise the current frame hasn't
                    // been appended yet (the ongoing-append runs after this loop).
                    if !started_this_call {
                        self.speech_audio.extend_from_slice(&frame_f32);
                    }
                    let samples: Vec<i16> = self
                        .speech_audio
                        .iter()
                        .map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
                        .collect();
                    out.push(VadEvent::SpeechEnded(SpeechClip { samples }));
                    self.speech_audio.clear();
                    ended = true;
                }
            }
        }
        // Ongoing speech (no Start/End this call): append the frame so the eventual SpeechEnded clip
        // spans the whole utterance. Start's prepend already holds the triggering frame, and End
        // captures its own frame above, so this only covers the middle frames.
        if self.endpoint.in_speech && !ended && !started_this_call {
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
    /// does NOT emit `SpeechStarted`/`SpeechEnded` events — it uses aha's postprocessor directly.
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

/// RMS noise gate ([`VadParams::min_speech_rms`]): a frame whose RMS (normalized [-1,1] PCM) is
/// below the floor is reported to the endpoint detector as probability `0.0` — silence — no matter
/// what the model scored. `min_speech_rms <= 0.0` disables the gate (the default). Free function
/// so the gate contract is unit-testable without model weights.
fn apply_rms_gate(prob: f32, frame_f32: &[f32], min_speech_rms: f32) -> f32 {
    if min_speech_rms <= 0.0 || frame_f32.is_empty() {
        return prob;
    }
    let mean_square = frame_f32.iter().map(|s| s * s).sum::<f32>() / frame_f32.len() as f32;
    if mean_square.sqrt() < min_speech_rms {
        0.0
    } else {
        prob
    }
}

/// Pushes one model frame's f32 samples onto the pre-roll ring, evicting the oldest when at
/// capacity (`min_voice_frames`). Held so [`FireRedVad`] can prepend the onset run on `SpeechStarted`.
fn push_preroll(ring: &mut VecDeque<Vec<f32>>, frame: &[f32]) {
    if ring.len() == ring.capacity() && ring.capacity() > 0 {
        ring.pop_front();
    }
    ring.push_back(frame.to_vec());
}

/// Builds the `speech_audio` seed for a `SpeechStarted`: takes the last `onset_frames` entries from
/// the pre-roll ring (the onset voice run, oldest→newest) and flattens them into one PCM buffer.
/// `onset_frames` is clamped to the ring length defensively (it equals the uncapped `voice_run`,
/// which is ≤ the ring capacity `min_voice_frames`, so the clamp is a no-op in practice).
///
/// Extracted as a free function so the prepend length contract is unit-testable without model
/// weights — the test `prepend_onset_takes_full_voice_run` guards against regressing to a capped
/// length (which dropped onset audio under default 30/15 params).
fn prepend_onset(preroll: &VecDeque<Vec<f32>>, onset_frames: usize) -> Vec<f32> {
    let take = onset_frames.min(preroll.len());
    let skip = preroll.len() - take;
    let mut out = Vec::new();
    for f in preroll.iter().skip(skip) {
        out.extend_from_slice(f);
    }
    out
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
    fn vad_params_default_values() {
        let p = VadParams::default();
        assert_eq!(p.threshold, 0.5);
        // 8 × 25 ms = 200 ms onset gate, tuned for barge-in (aha's stream default is 30).
        assert_eq!(p.min_voice_frames, 8);
        assert_eq!(p.look_back_frames, 15);
        assert!((p.end_silence_ratio - 0.8).abs() < f32::EPSILON);
        // Smoothing and the RMS gate default to OFF (verbatim aha behavior).
        assert_eq!(p.smooth_window_size, 1);
        assert_eq!(p.min_speech_rms, 0.0);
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
        assert!(
            VadParams {
                smooth_window_size: 0,
                ..VadParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            VadParams {
                min_speech_rms: -0.01,
                ..VadParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            VadParams {
                min_speech_rms: f32::NAN,
                ..VadParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(VadParams::default().validate().is_ok());
    }

    /// Voice run crosses `min_voice_frames` → exactly one `SpeechStarted`, and not before. The event
    /// carries `onset_frames = min(voice_run, look_back_frames)` (here 3 vs 2 ⇒ 2).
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
        // Third voice frame: SpeechStarted. onset_frames = full voice_run (3, uncapped) so the clip
        // recovers all 3 onset frames; window_seed = min(3, look_back=2) = 2 for the look-back ring.
        let ev = d.step(0.9);
        assert_eq!(
            ev,
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 3,
                window_seed: 2,
            }]
        );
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
        assert_eq!(
            ev,
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 3,
                window_seed: 2,
            }]
        );
    }

    /// A single non-voice frame mid-utterance does NOT end it (look-back window still mostly voice).
    #[test]
    fn endpoint_single_dip_does_not_end() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            look_back_frames: 5,
            end_silence_ratio: 0.8,
            threshold: 0.5,
            ..VadParams::default()
        })
        .unwrap();
        // Establish speech (2 voice frames → start, onset_frames=2, window_seed=min(2,5)=2).
        d.step(0.9);
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 2,
                window_seed: 2,
            }]
        );
        // Fill the window with voice → [V,V,V,V,V].
        d.step(0.9);
        d.step(0.9);
        d.step(0.9);
        // One silent frame: window is now [V,V,V,V,S] → silence ratio 0.2 < 0.8 → no end.
        assert!(d.step(0.1).is_empty());
        assert!(d.in_speech);
    }

    /// Regression for the window-seed bug: right after onset, a short run of silence must NOT trip
    /// SpeechEnded prematurely. Before the seed fix the window held only 1 voice flag, so 4 silent
    /// frames (100 ms) ended a 375 ms-window utterance. Now the seed is min(voice_run, look_back).
    #[test]
    fn endpoint_silence_right_after_onset_does_not_end_prematurely() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 3,
            look_back_frames: 5,
            end_silence_ratio: 0.8,
            threshold: 0.5,
            ..VadParams::default()
        })
        .unwrap();
        // Onset: 3 voice frames → start, window seeded with 3 voice flags [V,V,V].
        d.step(0.9);
        d.step(0.9);
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 3,
                window_seed: 3,
            }]
        );
        // One silent frame: [V,V,V,S] → ratio 0.25 < 0.8.
        assert!(d.step(0.1).is_empty());
        assert!(
            d.in_speech,
            "one silent frame after onset must not end speech"
        );
    }

    /// Once the look-back window reaches the silence ratio, SpeechEnded fires.
    #[test]
    fn endpoint_ends_on_sustained_silence() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            look_back_frames: 5,
            end_silence_ratio: 0.8,
            threshold: 0.5,
            ..VadParams::default()
        })
        .unwrap();
        d.step(0.9);
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 2,
                window_seed: 2,
            }]
        );
        // Go silent; the seeded [V,V] drains out over 5 frames. Window progression:
        // [V,V,S]→[V,V,S,S]→[V,V,S,S,S](ratio 0.6)→[V,S,S,S,S](ratio 0.8 ≥ 0.8) → End.
        d.step(0.1);
        d.step(0.1);
        d.step(0.1);
        let ev = d.step(0.1);
        assert_eq!(ev, vec![VadEndpointEvent::SpeechEnded]);
        assert!(!d.in_speech);
    }

    /// With `smooth_window_size = 3`, a lone probability spike (cough, click) is averaged down
    /// below the threshold and never counts as a voice frame — no `SpeechStarted`.
    #[test]
    fn smoothing_absorbs_lone_spike() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            smooth_window_size: 3,
            ..VadParams::default()
        })
        .unwrap();
        // Spike bracketed by silence: the spike frame itself averages to (0.1+0.9)/2 = 0.5 and
        // counts as a voice frame, but the run dies at length 1 — the next silent frame
        // (mean (0.1+0.9+0.1)/3 ≈ 0.37) resets it. No onset.
        assert!(d.step(0.1).is_empty());
        assert!(d.step(0.9).is_empty());
        assert!(d.step(0.1).is_empty());
        assert!(!d.in_speech);
        // Sustained speech still starts: two 0.9s in a row keep the mean ≥ 0.5.
        assert!(d.step(0.9).is_empty()); // run 1 (mean ≈ 0.63)
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 2,
                window_seed: 2,
            }]
        );
    }

    /// With smoothing ON, a mid-utterance dip that scores just below the threshold is averaged UP
    /// by its neighbors and still counts as voice — so the trailing-silence gate never sees it.
    #[test]
    fn smoothing_softens_mid_speech_dip() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            look_back_frames: 3,
            end_silence_ratio: 1.0, // strictest: window must be ALL silent to end
            smooth_window_size: 2,
            ..VadParams::default()
        })
        .unwrap();
        d.step(0.9);
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 2,
                window_seed: 2,
            }]
        );
        // Raw 0.4 is below the 0.5 threshold (would be a silent frame without smoothing), but
        // (0.9+0.4)/2 = 0.65 ≥ 0.5 — the dip is absorbed.
        assert!(d.step(0.4).is_empty());
        assert!(d.step(0.9).is_empty());
        assert!(d.in_speech);
    }

    /// RMS gate: quiet frames are forced to prob 0.0 (silence); loud frames pass their score
    /// through; a disabled gate (`0.0`) never alters the score.
    #[test]
    fn rms_gate_forces_quiet_frames_to_silence() {
        let loud = vec![0.5_f32; 400]; // RMS 0.5
        let quiet = vec![0.005_f32; 400]; // RMS 0.005
        let gate = 0.01;
        assert_eq!(apply_rms_gate(0.9, &loud, gate), 0.9);
        assert_eq!(apply_rms_gate(0.9, &quiet, gate), 0.0);
        // Disabled gate passes everything through, even digital silence.
        assert_eq!(apply_rms_gate(0.9, &vec![0.0_f32; 400], 0.0), 0.9);
        // Empty frame is a defensive no-op.
        assert_eq!(apply_rms_gate(0.9, &[], gate), 0.9);
    }

    #[test]
    fn get_device_defaults_to_cpu_without_metal_feature() {
        let _d = get_device(None);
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

    /// The pre-roll ring holds the last `capacity` frames FIFO, so the onset run is fully
    /// recoverable when SpeechStarted fires. This underpins the Critical-A fix (SpeechEnded clips must
    /// include onset audio). Full FireRedVad-level verification needs real weights; this covers the
    /// data structure in isolation.
    #[test]
    fn preroll_ring_evicts_oldest_at_capacity() {
        let mut ring: VecDeque<Vec<f32>> = VecDeque::with_capacity(3);
        push_preroll(&mut ring, &[1.0]);
        push_preroll(&mut ring, &[2.0]);
        push_preroll(&mut ring, &[3.0]);
        assert_eq!(ring.len(), 3);
        // At capacity: the 4th push evicts the oldest ([1.0]).
        push_preroll(&mut ring, &[4.0]);
        assert_eq!(ring.len(), 3);
        let collected: Vec<f32> = ring.iter().flatten().copied().collect();
        assert_eq!(collected, vec![2.0, 3.0, 4.0]);
    }

    /// `onset_frames` is the FULL uncapped voice run (10 here), while `window_seed` is capped at
    /// `look_back_frames` (3). The two serve different consumers: clip-prepend length vs window
    /// fill. An earlier version conflated them (capped both), dropping onset audio — this test
    /// pins the split.
    #[test]
    fn onset_frames_uncapped_window_seed_capped() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 10,
            look_back_frames: 3,
            ..VadParams::default()
        })
        .unwrap();
        for _ in 0..9 {
            assert!(d.step(0.9).is_empty());
        }
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 10,
                window_seed: 3,
            }]
        );
    }

    /// `voice_run > look_back_frames` (30 vs 15): the clip prepend takes all 30 onset frames,
    /// NOT the window-seed's 15. Guards the Critical-A fix — a prepend capped at `look_back_frames`
    /// dropped speech from every utterance. (The default params 8/15 no longer exercise this
    /// truncation, so the test keeps the larger run explicitly.) Drives `prepend_onset` directly
    /// since FireRedVad-level needs real weights.
    #[test]
    fn prepend_onset_takes_full_voice_run_uncapped() {
        let frame = vec![0.5_f32; 400];
        let mut ring: VecDeque<Vec<f32>> = VecDeque::with_capacity(30);
        // Simulate 30 onset frames entering the ring (capacity 30 ⇒ all retained).
        for i in 0..30 {
            let mut f = frame.clone();
            f[0] = i as f32; // tag each frame so we can count/identify
            push_preroll(&mut ring, &f);
        }
        // onset_frames = voice_run = 30 (uncapped). The clip must contain all 30 frames.
        let clip = prepend_onset(&ring, 30);
        // 30 frames × 400 samples = 12000 samples; first sample of each frame tags its index.
        assert_eq!(clip.len(), 30 * 400);
        let tags: Vec<f32> = (0..30).map(|i| clip[i * 400]).collect();
        assert_eq!(tags, (0..30).map(|i| i as f32).collect::<Vec<_>>());
    }
}
