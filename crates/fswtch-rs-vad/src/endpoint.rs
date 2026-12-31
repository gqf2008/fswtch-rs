//! Shared streaming endpoint detection state machine and event/parameter types.
//!
//! Both VAD engines (`SileroVad` and `FireRedVad`) use the same pure-Rust `EndpointDetector`:
//! input is one voice probability per model chunk; output is a `Vec<VadEndpointEvent>` (0–2 events;
//! a very short utterance can both start and end on one chunk). It honors `min_voice_frames` as
//! the onset gate and `look_back_frames` / `end_silence_ratio` as a trailing-silence *ratio* gate,
//! so a single silent chunk mid-utterance does **not** split it. Fully unit-testable without
//! weights.

use std::collections::VecDeque;

use anyhow::{Result, anyhow};

/// An event emitted by a streaming VAD driver (`SileroVad` / `FireRedVad`).
///
/// `SpeechStarted` and `SpeechEnded` are **facts**, not decisions: whether a `SpeechStarted` is
/// treated as a barge-in depends on whether the consumer is currently playing TTS, dialogue state,
/// etc. That judgment belongs to the caller, not to the VAD.
#[derive(Debug)]
pub enum VadEvent {
    /// A long-enough run of speech just began (`min_voice_frames` consecutive voice chunks first
    /// reached). Fires once per utterance, at the onset.
    SpeechStarted,
    /// The utterance ended (trailing-silence ratio crossed `end_silence_ratio`). Carries the full
    /// segment PCM (16 kHz mono `i16`), from the utterance's first chunk to its last.
    SpeechEnded(SpeechClip),
}

/// A detected speech segment: 16 kHz mono `i16` PCM.
#[derive(Debug)]
pub struct SpeechClip {
    pub samples: Vec<i16>,
}

/// Tunable onset/endpoint parameters.
///
/// `min_voice_frames` is the central knob: it sets both how long speech must persist before
/// [`VadEvent::SpeechStarted`] fires (barge-in latency) and the minimum slice a `SpeechEnded`
/// carries. Lower = faster / more trigger-happy; higher = more stable / slower. With Silero's
/// 32 ms chunk cadence, the default 6 chunks ≈ 192 ms.
///
/// `look_back_frames` / `end_silence_ratio` together gate `SpeechEnded`: once speech is
/// established, `SpeechEnded` fires only when the trailing `look_back_frames` window is at least
/// `end_silence_ratio` silent. This makes a single 32 ms dip mid-utterance *not* split it.
#[derive(Debug, Clone)]
pub struct VadParams {
    /// Per-chunk probability above which the chunk counts as voice. Default `0.5`. Compared
    /// against the *smoothed* probability when `smooth_window_size > 1`.
    pub threshold: f32,
    /// How many consecutive voice chunks to accumulate before emitting
    /// [`VadEvent::SpeechStarted`]. Default `6` (~192 ms at 32 ms/chunk). Must be > 0.
    /// Independent of `look_back_frames`.
    pub min_voice_frames: usize,
    /// Trailing window size (in chunks) inspected to decide whether speech just ended. Default
    /// `12` (~384 ms). Must be > 0. Independent of `min_voice_frames`.
    pub look_back_frames: usize,
    /// `SpeechEnded` fires when the look-back window's silence ratio reaches this value.
    /// Default `0.8` — i.e. ≥ 80 % of the trailing window must be silent.
    pub end_silence_ratio: f32,
    /// Moving-average window (in chunks) applied to the raw per-chunk probabilities **before** the
    /// `threshold` comparison. Default `1` = no smoothing. A small window (3–5 chunks ≈ 96–160 ms)
    /// absorbs isolated probability spikes (coughs, keyboard clicks) that would otherwise count
    /// as voice chunks. Applies to both the onset run and the trailing-silence gate. Must be > 0.
    pub smooth_window_size: usize,
    /// RMS noise gate on the chunk's PCM (normalized [-1,1] scale). Chunks quieter than this are
    /// fed to the endpoint state machine as probability `0.0` — silence — regardless of the model
    /// score. Default `0.0` = disabled. A small floor (e.g. `0.01`) rejects distant background
    /// speech that is loud enough to score but far below near-end talker level. Must be finite
    /// and ≥ 0.0.
    pub min_speech_rms: f32,
}

impl Default for VadParams {
    /// Legacy FireRedVAD defaults (25 ms frames): `min_voice_frames = 8` (~200 ms onset),
    /// `look_back_frames = 15` (~375 ms trailing window). For Silero VAD's 32 ms chunks use
    /// [`VadParams::silero_default`].
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_voice_frames: 8,  // ~200 ms @ 25 ms/frame
            look_back_frames: 15, // ~375 ms @ 25 ms/frame
            end_silence_ratio: 0.8,
            smooth_window_size: 1, // no smoothing
            min_speech_rms: 0.0,   // noise gate disabled
        }
    }
}

impl VadParams {
    /// Defaults tuned for Silero VAD's 32 ms (512-sample) chunk cadence: `min_voice_frames = 6`
    /// (~192 ms onset), `look_back_frames = 12` (~384 ms trailing window). `SileroVad::new` and
    /// `SileroVad::from_onnx_bytes` use these defaults.
    pub fn silero_default() -> Self {
        Self {
            threshold: 0.5,
            min_voice_frames: 6,
            look_back_frames: 12,
            end_silence_ratio: 0.8,
            smooth_window_size: 1,
            min_speech_rms: 0.0,
        }
    }

    /// Defaults tuned for earshot's 16 ms (256-sample) frame cadence and FreeSWITCH-style
    /// hysteresis: `min_voice_frames = 13` (~208 ms onset, matching `voice_ms = 200`),
    /// `look_back_frames = 32` (~512 ms, matching `silence_ms = 500`) with
    /// `end_silence_ratio = 1.0` (speech ends only after the full trailing window is silent,
    /// mirroring earshot's silence accumulator). `EarshotVad::new` uses these defaults.
    pub fn earshot_default() -> Self {
        Self {
            threshold: 0.5,
            min_voice_frames: 13,
            look_back_frames: 32,
            end_silence_ratio: 1.0,
            smooth_window_size: 1,
            min_speech_rms: 0.0,
        }
    }

    /// Validates the inter-field invariants required by `EndpointDetector`. Returns `Ok(())` on
    /// success.
    pub fn validate(&self) -> Result<()> {
        if self.look_back_frames == 0 {
            return Err(anyhow!("VadParams: look_back_frames must be > 0"));
        }
        if self.look_back_frames > MAX_WINDOW_FRAMES {
            return Err(anyhow!(
                "VadParams: look_back_frames ({}) exceeds upper bound {MAX_WINDOW_FRAMES}",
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
        if !self.min_speech_rms.is_finite() || self.min_speech_rms < 0.0 {
            return Err(anyhow!(
                "VadParams: min_speech_rms ({}) must be finite and >= 0.0",
                self.min_speech_rms
            ));
        }
        Ok(())
    }
}

/// Upper bound for chunk-count parameters (`look_back_frames` / `min_voice_frames` /
/// `smooth_window_size`). 10 000 chunks ≈ 320 s of audio; beyond this the pre-allocated ring
/// capacities become multi-GB allocations that abort the host process on failure.
pub(crate) const MAX_WINDOW_FRAMES: usize = 10_000;

/// Event from the pure-Rust endpoint state machine (no PCM — PCM is attached by [`SileroVad`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VadEndpointEvent {
    /// Onset crossed.
    ///
    /// - `onset_frames`: the full voice-run length that satisfied the onset gate (`voice_run` at
    ///   the crossing chunk). [`SileroVad`] prepends this many pre-roll chunks to the utterance
    ///   clip, recovering all onset audio.
    /// - `window_seed`: `min(voice_run, look_back_frames)`, the number of voice flags seeded into
    ///   the look-back window.
    SpeechStarted {
        onset_frames: usize,
        window_seed: usize,
    },
    SpeechEnded,
}

/// Pure-Rust streaming endpoint detector: feeds one voice probability per chunk and emits
/// [`VadEndpointEvent`]s. Stateless w.r.t. audio, so it is fully unit-testable without weights and
/// can be reused behind any scorer.
pub(crate) struct EndpointDetector {
    pub(crate) params: VadParams,
    pub(crate) in_speech: bool,
    /// Consecutive voice-chunk run length during onset (reset to 0 on a non-voice chunk before
    /// `SpeechStarted` fires).
    voice_run: usize,
    /// Ring buffer of the last `look_back_frames` per-chunk voice flags (1 = voice, 0 = silence),
    /// used to compute the trailing silence ratio after speech is established.
    recent: VecDeque<u8>,
    /// Voice-flag count inside `recent` (maintained incrementally).
    recent_voice: usize,
    /// Ring buffer of the last `smooth_window_size` raw probabilities.
    prob_window: VecDeque<f32>,
    /// Running sum of `prob_window`.
    prob_sum: f32,
}

impl EndpointDetector {
    pub(crate) fn new(params: VadParams) -> Result<Self> {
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

    /// Feeds one chunk's voice probability and returns the events it produces (0 or 1; the
    /// onset and the endpoint gate run in disjoint phases, so at most one event per chunk).
    pub(crate) fn step(&mut self, prob: f32) -> Vec<VadEndpointEvent> {
        let voice = self.smoothed(prob) >= self.params.threshold;
        let mut events = Vec::new();

        if !self.in_speech {
            // ONSET phase: count consecutive voice chunks; a non-voice chunk resets the run.
            if voice {
                self.voice_run += 1;
                if self.voice_run >= self.params.min_voice_frames {
                    self.in_speech = true;
                    self.recent.clear();
                    self.recent_voice = 0;
                    let window_seed = self.voice_run.min(self.params.look_back_frames);
                    for _ in 0..window_seed {
                        self.push_voice(true);
                    }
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

    /// Pushes one voice flag into the trailing window, evicting the oldest when full.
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

    /// Pushes one raw probability into the smoothing window and returns its mean.
    ///
    /// A non-finite probability (only reachable from a corrupt model file whose weights carry
    /// NaN/inf through inference) is treated as silence instead of being accumulated: an f32
    /// running sum poisoned by one NaN would never recover and would silently disable the
    /// detector until `reset`.
    fn smoothed(&mut self, prob: f32) -> f32 {
        let prob = if prob.is_finite() { prob } else { 0.0 };
        if self.prob_window.len() == self.params.smooth_window_size
            && let Some(evicted) = self.prob_window.pop_front()
        {
            self.prob_sum -= evicted;
        }
        self.prob_window.push_back(prob);
        self.prob_sum += prob;
        self.prob_sum / self.prob_window.len() as f32
    }

    pub(crate) fn reset(&mut self) {
        self.in_speech = false;
        self.voice_run = 0;
        self.recent.clear();
        self.recent_voice = 0;
        self.prob_window.clear();
        self.prob_sum = 0.0;
    }

    /// Updates the per-chunk threshold (clamped to `[0, 1]`).
    #[cfg(feature = "silero")]
    pub(crate) fn set_threshold(&mut self, threshold: f32) {
        self.params.threshold = threshold.clamp(0.0, 1.0);
    }

    /// Updates the onset gate (in chunks; at least 1, at most [`MAX_WINDOW_FRAMES`] — the same
    /// bound `VadParams::validate` enforces at construction, so runtime retuning cannot trigger
    /// the multi-GB ring allocations the bound exists to prevent).
    #[cfg(feature = "silero")]
    pub(crate) fn set_min_voice_frames(&mut self, frames: usize) {
        self.params.min_voice_frames = frames.clamp(1, MAX_WINDOW_FRAMES);
    }

    /// Updates the trailing look-back window and silence ratio; trims the ring if it shrinks.
    /// `frames` is clamped to `[1, MAX_WINDOW_FRAMES]` (same bound as construction).
    #[cfg(feature = "silero")]
    pub(crate) fn set_look_back_frames(&mut self, frames: usize, end_silence_ratio: f32) {
        let frames = frames.clamp(1, MAX_WINDOW_FRAMES);
        self.params.look_back_frames = frames;
        self.params.end_silence_ratio = end_silence_ratio.clamp(0.0, 1.0);
        while self.recent.len() > frames {
            if let Some(evicted) = self.recent.pop_front() {
                self.recent_voice -= evicted as usize;
            }
        }
    }
}

/// RMS noise gate ([`VadParams::min_speech_rms`]): a chunk whose RMS (normalized [-1,1] PCM) is
/// below the floor is reported to the endpoint detector as probability `0.0` — silence — no matter
/// what the model scored. `min_speech_rms <= 0.0` disables the gate.
pub(crate) fn apply_rms_gate(prob: f32, frame_f32: &[f32], min_speech_rms: f32) -> f32 {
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

/// Feeds one scored model frame through the endpoint pipeline: RMS gate, pre-roll update,
/// endpoint step, and `SpeechEnded` clip splicing. `raw_prob` is the model's probability for
/// `frame_f32` (normalized [-1, 1] PCM). Shared by every engine driver (Silero, earshot,
/// FireRed).
pub(crate) fn score_frame(
    endpoint: &mut EndpointDetector,
    speech_audio: &mut Vec<f32>,
    preroll: &mut VecDeque<Vec<f32>>,
    frame_f32: &[f32],
    raw_prob: f32,
) -> Vec<VadEvent> {
    let prob = apply_rms_gate(raw_prob, frame_f32, endpoint.params.min_speech_rms);
    push_preroll(preroll, frame_f32);

    let mut out = Vec::new();
    let mut started_this_call = false;
    let mut ended = false;
    for ev in endpoint.step(prob) {
        match ev {
            VadEndpointEvent::SpeechStarted { onset_frames, .. } => {
                *speech_audio = prepend_onset(preroll, onset_frames);
                out.push(VadEvent::SpeechStarted);
                started_this_call = true;
            }
            VadEndpointEvent::SpeechEnded => {
                if !started_this_call {
                    speech_audio.extend_from_slice(frame_f32);
                }
                let samples: Vec<i16> = float_to_i16(speech_audio);
                out.push(VadEvent::SpeechEnded(SpeechClip { samples }));
                speech_audio.clear();
                ended = true;
            }
        }
    }
    if endpoint.in_speech && !ended && !started_this_call {
        speech_audio.extend_from_slice(frame_f32);
    }
    out
}

/// Pushes one model chunk's f32 samples onto the pre-roll ring, evicting the oldest when at
/// capacity (`min_voice_frames`). Held so the driver can prepend the onset run on
/// `SpeechStarted`. The evicted buffer is reused for the new frame, so a streaming session at
/// a steady ring does one allocation per ring slot total, not one per chunk.
pub(crate) fn push_preroll(ring: &mut VecDeque<Vec<f32>>, frame: &[f32]) {
    if ring.len() == ring.capacity()
        && let Some(mut reused) = ring.pop_front()
    {
        reused.clear();
        reused.extend_from_slice(frame);
        ring.push_back(reused);
    } else {
        ring.push_back(frame.to_vec());
    }
}

/// Builds the `speech_audio` seed for a `SpeechStarted`: takes the last `onset_frames` entries from
/// the pre-roll ring (oldest→newest) and flattens them into one PCM buffer.
pub(crate) fn prepend_onset(preroll: &VecDeque<Vec<f32>>, onset_frames: usize) -> Vec<f32> {
    let take = onset_frames.min(preroll.len());
    let skip = preroll.len() - take;
    let mut out = Vec::new();
    for f in preroll.iter().skip(skip) {
        out.extend_from_slice(f);
    }
    out
}

/// Converts normalized [-1, 1] f32 PCM to `i16` with round + clamp. One canonical helper so
/// every engine's clip boundaries round identically.
pub(crate) fn float_to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: usize = 512;

    #[test]
    fn vad_params_default_values() {
        // Legacy FireRedVAD defaults (25 ms frames).
        let p = VadParams::default();
        assert_eq!(p.threshold, 0.5);
        assert_eq!(p.min_voice_frames, 8);
        assert_eq!(p.look_back_frames, 15);
        assert!((p.end_silence_ratio - 0.8).abs() < f32::EPSILON);
        assert_eq!(p.smooth_window_size, 1);
        assert_eq!(p.min_speech_rms, 0.0);
        // Silero VAD defaults (32 ms chunks) keep the same wall-clock latency.
        let s = VadParams::silero_default();
        assert_eq!(s.min_voice_frames, 6);
        assert_eq!(s.look_back_frames, 12);
        assert_eq!(s.threshold, 0.5);
        assert_eq!(s.min_speech_rms, 0.0);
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

    #[test]
    fn endpoint_onset_fires_once_at_threshold() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 3,
            look_back_frames: 2,
            ..VadParams::default()
        })
        .unwrap();
        assert!(d.step(0.9).is_empty());
        assert!(d.step(0.9).is_empty());
        let ev = d.step(0.9);
        assert_eq!(
            ev,
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 3,
                window_seed: 2,
            }]
        );
        assert!(d.step(0.9).is_empty());
    }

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
        d.step(0.1);
        assert!(d.step(0.9).is_empty());
        d.step(0.9);
        let ev = d.step(0.9);
        assert_eq!(
            ev,
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 3,
                window_seed: 2,
            }]
        );
    }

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
        d.step(0.9);
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 2,
                window_seed: 2,
            }]
        );
        d.step(0.9);
        d.step(0.9);
        d.step(0.9);
        assert!(d.step(0.1).is_empty());
        assert!(d.in_speech);
    }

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
        d.step(0.9);
        d.step(0.9);
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 3,
                window_seed: 3,
            }]
        );
        assert!(d.step(0.1).is_empty());
        assert!(
            d.in_speech,
            "one silent chunk after onset must not end speech"
        );
    }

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
        d.step(0.1);
        d.step(0.1);
        d.step(0.1);
        assert_eq!(d.step(0.1), vec![VadEndpointEvent::SpeechEnded]);
        assert!(!d.in_speech);
    }

    #[test]
    fn smoothing_absorbs_lone_spike() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            smooth_window_size: 3,
            ..VadParams::default()
        })
        .unwrap();
        assert!(d.step(0.1).is_empty());
        assert!(d.step(0.9).is_empty());
        assert!(d.step(0.1).is_empty());
        assert!(!d.in_speech);
        assert!(d.step(0.9).is_empty());
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 2,
                window_seed: 2,
            }]
        );
    }

    #[test]
    fn smoothing_softens_mid_speech_dip() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            look_back_frames: 3,
            end_silence_ratio: 1.0,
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
        assert!(d.step(0.4).is_empty());
        assert!(d.step(0.9).is_empty());
        assert!(d.in_speech);
    }

    #[test]
    fn rms_gate_forces_quiet_frames_to_silence() {
        let loud = vec![0.5_f32; FRAME];
        let quiet = vec![0.005_f32; FRAME];
        let gate = 0.01;
        assert_eq!(apply_rms_gate(0.9, &loud, gate), 0.9);
        assert_eq!(apply_rms_gate(0.9, &quiet, gate), 0.0);
        assert_eq!(apply_rms_gate(0.9, &vec![0.0_f32; FRAME], 0.0), 0.9);
        assert_eq!(apply_rms_gate(0.9, &[], gate), 0.9);
    }

    #[test]
    fn smoothing_treats_non_finite_prob_as_silence() {
        let mut d = EndpointDetector::new(VadParams {
            min_voice_frames: 2,
            smooth_window_size: 2,
            ..VadParams::default()
        })
        .unwrap();
        // A NaN probability (corrupt-weights path) must not poison the running sum: it counts
        // as silence and the detector keeps working on subsequent finite probabilities. With
        // smoothing window 2 the NaN->0.0 chunk is silent, the next chunk averages 0.45 (still
        // silent), and two clean voice chunks then reach the onset gate.
        assert!(d.step(f32::NAN).is_empty());
        assert!(d.step(0.9).is_empty());
        assert!(d.step(0.9).is_empty());
        assert_eq!(
            d.step(0.9),
            vec![VadEndpointEvent::SpeechStarted {
                onset_frames: 2,
                window_seed: 2,
            }]
        );
    }

    #[test]
    fn preroll_ring_evicts_oldest_at_capacity() {
        let mut ring: VecDeque<Vec<f32>> = VecDeque::with_capacity(3);
        push_preroll(&mut ring, &[1.0]);
        push_preroll(&mut ring, &[2.0]);
        push_preroll(&mut ring, &[3.0]);
        assert_eq!(ring.len(), 3);
        push_preroll(&mut ring, &[4.0]);
        assert_eq!(ring.len(), 3);
        let collected: Vec<f32> = ring.iter().flatten().copied().collect();
        assert_eq!(collected, vec![2.0, 3.0, 4.0]);
    }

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

    #[test]
    fn prepend_onset_takes_full_voice_run_uncapped() {
        let frame = vec![0.5_f32; FRAME];
        let mut ring: VecDeque<Vec<f32>> = VecDeque::with_capacity(30);
        for i in 0..30 {
            let mut f = frame.clone();
            f[0] = i as f32;
            push_preroll(&mut ring, &f);
        }
        let clip = prepend_onset(&ring, 30);
        assert_eq!(clip.len(), 30 * FRAME);
        let tags: Vec<f32> = (0..30).map(|i| clip[i * FRAME]).collect();
        assert_eq!(tags, (0..30).map(|i| i as f32).collect::<Vec<_>>());
    }
}
