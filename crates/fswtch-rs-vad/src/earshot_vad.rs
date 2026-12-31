//! Earshot VAD engine (model-less pure-Rust neural VAD) behind the crate's streaming event API.
//!
//! Ported from `fswtch-rs::Vad`'s former `VadEngine::Earshot` backend (moved here when the
//! FreeSWITCH-coupled `Vad` wrapper switched its optional neural engine to Silero). Earshot scores
//! 256-sample (16 ms) frames at 16 kHz with a built-in model; this driver re-frames arbitrary PCM
//! input to 256-sample frames, feeds the score into the shared endpoint state machine and emits
//! the same [`VadEvent`] / [`SpeechClip`](crate::SpeechClip) stream as [`crate::SileroVad`] and
//! [`crate::FireRedVad`]. No FreeSWITCH symbols.

use std::collections::VecDeque;

use anyhow::Result;

use crate::{
    audio::{load_audio_with_resample, resample_audio_from_bytes, resample_audio_from_vec_f32},
    endpoint::{
        EndpointDetector, VadEndpointEvent, VadEvent, VadParams, apply_rms_gate, float_to_i16,
        score_frame,
    },
};

/// Samples per earshot frame (256 = 16 ms at 16 kHz), from earshot's exported constant.
pub const EARSHOT_FRAME_LENGTH_SAMPLE: usize = earshot::FRAME_SIZE;
/// Sample rate earshot's model operates at (16 kHz).
pub const EARSHOT_SAMPLE_RATE: usize = earshot::SAMPLE_RATE;

/// Streaming earshot VAD driver: buffers PCM into 256-sample frames, scores each with earshot and
/// turns per-frame probabilities into onset/endpoint [`VadEvent`]s.
pub struct EarshotVad {
    detector: Box<earshot::Detector>,
    endpoint: EndpointDetector,
    /// Accumulated f32 PCM ([-1,1]) for the utterance in progress, spliced into a `SpeechClip` on
    /// `SpeechEnded`.
    speech_audio: Vec<f32>,
    /// Ring buffer of recent earshot-frame PCM, capacity `min_voice_frames`.
    preroll: VecDeque<Vec<f32>>,
    /// Leftover PCM samples below one earshot frame, carried across `detect_frame` calls.
    pcm_buffer: Vec<i16>,
}

impl EarshotVad {
    /// Creates a new earshot detector with default [`VadParams::earshot_default`] (threshold 0.5,
    /// ~208 ms onset, ~512 ms trailing silence — the same hysteresis as the old FreeSWITCH-backed
    /// `VadEngine::Earshot`).
    pub fn new() -> Result<Self> {
        Self::new_with_params(VadParams::earshot_default())
    }

    /// Like [`new`](Self::new) but with caller-supplied [`VadParams`]. Frame counts are in
    /// 256-sample (16 ms) frames.
    pub fn new_with_params(params: VadParams) -> Result<Self> {
        let endpoint = EndpointDetector::new(params)?;
        let min_voice_frames = endpoint.params.min_voice_frames;
        Ok(Self {
            detector: Box::new(earshot::Detector::default()),
            endpoint,
            speech_audio: Vec::new(),
            preroll: VecDeque::with_capacity(min_voice_frames),
            pcm_buffer: Vec::new(),
        })
    }

    /// Feeds 16 kHz mono PCM (`i16`) of **any length** and returns every [`VadEvent`] produced.
    ///
    /// Buffers input internally to earshot's 256-sample (16 ms) frame size, so callers may pass
    /// FreeSWITCH-typical 320-sample (20 ms) frames — partial frames carry across calls.
    /// Feeds 16 kHz mono PCM (`i16`) of **any length** and returns every [`VadEvent`] produced.
    ///
    /// Buffers input internally to earshot's 256-sample (16 ms) frame size, so callers may pass
    /// FreeSWITCH-typical 320-sample (20 ms) frames — partial frames carry across calls. The
    /// buffered PCM is compacted once per call, so feeding a large block in one call is linear
    /// in the block size.
    pub fn detect_frame(&mut self, pcm: &[i16]) -> Result<Vec<VadEvent>> {
        self.pcm_buffer.extend_from_slice(pcm);
        // Take the buffer out and compact once after the loop (draining inside the loop would
        // memmove the unconsumed tail for every frame, which is quadratic for bulk feeds — the
        // regression the old `EarshotInner::process_16k` explicitly avoided).
        let mut buf = std::mem::take(&mut self.pcm_buffer);
        let full = buf.len() - buf.len() % EARSHOT_FRAME_LENGTH_SAMPLE;
        let mut events = Vec::new();
        for frame in buf[..full].as_chunks::<EARSHOT_FRAME_LENGTH_SAMPLE>().0 {
            events.extend(self.process_chunk(frame));
        }
        buf.drain(..full);
        self.pcm_buffer = buf;
        Ok(events)
    }

    fn process_chunk(&mut self, frame_i16: &[i16]) -> Vec<VadEvent> {
        let mut frame_f32 = [0.0f32; EARSHOT_FRAME_LENGTH_SAMPLE];
        for (w, &s) in frame_f32.iter_mut().zip(frame_i16) {
            *w = s as f32 / 32768.0;
        }
        let raw_prob = self.detector.predict(frame_i16).as_f32();
        score_frame(
            &mut self.endpoint,
            &mut self.speech_audio,
            &mut self.preroll,
            &frame_f32,
            raw_prob,
        )
    }

    /// Streaming entry from f32 PCM of arbitrary sample rate / channel count. Resamples to 16 kHz
    /// mono first, then feeds [`Self::detect_frame`]. `orig_sr = None` assumes already-16 kHz.
    pub fn detect_frame_f32(
        &mut self,
        audio_vec_f32: Vec<f32>,
        channels: usize,
        orig_sr: Option<usize>,
    ) -> Result<Vec<VadEvent>> {
        let mono = resample_audio_from_vec_f32(
            audio_vec_f32,
            channels,
            orig_sr,
            Some(EARSHOT_SAMPLE_RATE),
        )?;
        self.detect_frame(&float_to_i16(&mono))
    }

    /// Streaming entry from raw decoded bytes (WAV/MP3/etc., any rate). Decodes + resamples to
    /// 16 kHz mono via symphonia, then feeds [`Self::detect_frame`].
    pub fn detect_frame_bytes(&mut self, audio_bytes: Vec<u8>) -> Result<Vec<VadEvent>> {
        let mono = resample_audio_from_bytes(audio_bytes, Some(EARSHOT_SAMPLE_RATE))?;
        self.detect_frame(&float_to_i16(&mono))
    }

    /// Whole-file segment detection (offline). Runs earshot sequentially with a fresh detector and
    /// returns `(start_s, end_s)` segments using the same onset/endpoint rules as streaming. Does
    /// not touch the streaming state.
    pub fn detect_file(&self, audio_path: &str) -> Result<Vec<(f32, f32)>> {
        let audio = load_audio_with_resample(audio_path, Some(EARSHOT_SAMPLE_RATE))?;
        let frame_dur = EARSHOT_FRAME_LENGTH_SAMPLE as f32 / EARSHOT_SAMPLE_RATE as f32;
        let mut detector = earshot::Detector::default();
        let mut endpoint = EndpointDetector::new(self.endpoint.params.clone())?;
        let mut segments = Vec::new();
        let mut seg_start: Option<f32> = None;
        let mut frames = 0usize;
        for frame in audio.as_chunks::<EARSHOT_FRAME_LENGTH_SAMPLE>().0.iter() {
            frames += 1;
            let frame_i16 = float_to_i16(frame);
            let raw_prob = detector.predict(&frame_i16).as_f32();
            let prob = apply_rms_gate(raw_prob, frame, endpoint.params.min_speech_rms);
            let end_t = frames as f32 * frame_dur;
            for ev in endpoint.step(prob) {
                match ev {
                    VadEndpointEvent::SpeechStarted { onset_frames, .. } => {
                        seg_start = Some((end_t - onset_frames as f32 * frame_dur).max(0.0));
                    }
                    VadEndpointEvent::SpeechEnded => {
                        if let Some(start) = seg_start.take() {
                            segments.push((start, end_t));
                        }
                    }
                }
            }
        }
        if let Some(start) = seg_start {
            segments.push((start, frames as f32 * frame_dur));
        }
        Ok(segments)
    }

    /// Clears all streaming state (earshot detector, endpoint state machine, PCM buffers).
    pub fn reset(&mut self) {
        self.detector.reset();
        self.endpoint.reset();
        self.speech_audio.clear();
        self.preroll.clear();
        self.pcm_buffer.clear();
    }

    /// The model frame size the detector consumes (256 samples = 16 ms at 16 kHz).
    pub fn frame_length_sample(&self) -> usize {
        EARSHOT_FRAME_LENGTH_SAMPLE
    }

    /// The sample rate the model operates at (16 kHz).
    pub fn sample_rate(&self) -> usize {
        EARSHOT_SAMPLE_RATE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speech-like fixture: a voiced source (harmonics with 1/k decay, ~120 Hz f0) shaped by an
    /// onset/offset envelope plus low-level deterministic noise. Earshot is trained on real
    /// speech, so a pure 220 Hz tone may not score as voice.
    fn synthetic_speech(rate: u32, silence_ms: u32, speech_ms: u32, amp: i16) -> Vec<i16> {
        let n = rate as usize * (silence_ms * 2 + speech_ms) as usize / 1000;
        let mut pcm = vec![0i16; n];
        let off = rate as usize * silence_ms as usize / 1000;
        let len = rate as usize * speech_ms as usize / 1000;
        let f0 = 120.0; // Hz — typical male voice
        let ramp = (rate as usize / 20).min(len / 4); // ~50 ms onset/offset ramp
        let mut rng: u32 = 0x5EED;
        for i in 0..len {
            let t = i as f64 / rate as f64;
            let mut s = 0.0;
            for k in 1..=6_u32 {
                let amp_k = amp as f64 / k as f64;
                s += amp_k * (2.0 * std::f64::consts::PI * f0 * k as f64 * t).sin();
            }
            s /= 6.0;
            let env = if i < ramp {
                i as f64 / ramp as f64
            } else if i > len.saturating_sub(ramp) {
                ((len - i) as f64 / ramp as f64).max(0.0)
            } else {
                1.0
            };
            s *= env;
            rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
            let noise = (rng as f64 / u32::MAX as f64 * 2.0 - 1.0) * (amp as f64 * 0.05);
            s += noise;
            pcm[off + i] = s.round().clamp(-32768.0, 32767.0) as i16;
        }
        pcm
    }

    #[test]
    fn frame_length_and_rate_match_earshot() {
        let vad = EarshotVad::new().unwrap();
        assert_eq!(vad.frame_length_sample(), 256);
        assert_eq!(vad.sample_rate(), 16_000);
    }

    #[test]
    fn silence_produces_no_events() {
        let mut vad = EarshotVad::new().unwrap();
        let silence = vec![0i16; 16_000];
        assert!(vad.detect_frame(&silence).unwrap().is_empty());
    }

    #[test]
    fn speech_raises_start_talking() {
        let pcm = synthetic_speech(16_000, 500, 1000, 12_000);
        let mut vad = EarshotVad::new().unwrap();
        let mut saw_start = false;
        for chunk in pcm.as_chunks::<EARSHOT_FRAME_LENGTH_SAMPLE>().0 {
            for ev in vad.detect_frame(chunk).unwrap() {
                if matches!(ev, VadEvent::SpeechStarted) {
                    saw_start = true;
                }
            }
        }
        assert!(saw_start, "speech-like audio must trigger SpeechStarted");
    }

    #[test]
    fn speech_segments_with_30ms_frames_are_not_dropped() {
        let pcm = synthetic_speech(16_000, 500, 1000, 12_000);
        let mut vad = EarshotVad::new().unwrap();
        // Feed 30 ms (480-sample) chunks: each call completes 1-2 earshot frames.
        let mut seen = false;
        for chunk in pcm.chunks(480) {
            if !vad.detect_frame(chunk).unwrap().is_empty() {
                seen = true;
            }
        }
        assert!(seen, "30 ms framing must still yield events");
    }

    #[test]
    fn detect_file_runs_on_synthetic_wav_bytes() {
        // 16 kHz mono S16 WAV with speech-like content.
        let pcm = synthetic_speech(16_000, 500, 1000, 12_000);
        let data_len = pcm.len() * 2;
        let mut wav = Vec::with_capacity(44 + data_len);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&(16_000u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_len as u32).to_le_bytes());
        for s in &pcm {
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let path = std::env::temp_dir().join("fswtch_vad_earshot_test.wav");
        std::fs::write(&path, &wav).unwrap();
        let mut vad = EarshotVad::new().unwrap();
        let events = vad.detect_frame_bytes(wav).unwrap();
        assert!(events.iter().any(|e| matches!(e, VadEvent::SpeechStarted)));
        let segments = vad.detect_file(path.to_str().unwrap()).unwrap();
        assert!(!segments.is_empty(), "detect_file should find speech");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn detector_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<EarshotVad>();
    }
}
