//! Streaming Silero VAD driver with an explicit onset/endpoint state machine.
//!
//! [`SileroVad`] owns the Silero model ([`crate::silero::SileroModel`], parsed from
//! `silero_vad.onnx`) plus the shared endpoint detector. `detect_frame` runs inference **once** per
//! 512-sample (32 ms) chunk to get its voice probability, feeds it to the detector, and only when
//! the detector reports `SpeechEnded` does it splice the accumulated PCM into a [`SpeechClip`].
//!
//! Two knobs target noisy-environment false triggers (both off by default): `smooth_window_size`
//! averages the raw per-chunk probabilities over a short window so a lone spike (cough, click)
//! never counts as a voice chunk, and `min_speech_rms` hard-gates chunks quieter than an RMS floor
//! to silence before the state machine sees them.

use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::Result;

use crate::{
    audio::{load_audio_with_resample, resample_audio_from_bytes, resample_audio_from_vec_f32},
    endpoint::{
        EndpointDetector, VadEndpointEvent, VadEvent, VadParams, apply_rms_gate, float_to_i16,
        score_frame,
    },
    silero::{CHUNK, SAMPLE_RATE, SileroModel, VadState},
};

/// Number of samples per model chunk (512 = 32 ms at 16 kHz).
pub const FRAME_LENGTH_SAMPLE: usize = CHUNK;

/// Streaming Silero VAD driver: buffers PCM into 512-sample chunks, runs the model, and turns
/// per-chunk probabilities into onset/endpoint [`VadEvent`]s.
pub struct SileroVad {
    /// Weights shared by every session created from this model (read-only during inference).
    model: Arc<SileroModel>,
    /// LSTM cell state + 64-sample context carried across chunks.
    state: VadState,
    endpoint: EndpointDetector,
    /// Accumulated f32 PCM ([-1,1]) for the utterance in progress, spliced into a [`SpeechClip`]
    /// on `SpeechEnded`.
    speech_audio: Vec<f32>,
    /// Ring buffer of recent model-chunk PCM, capacity `min_voice_frames`, so the onset run can be
    /// prepended to `speech_audio` when `SpeechStarted` fires.
    preroll: VecDeque<Vec<f32>>,
    /// Leftover PCM samples below one model chunk, carried across `detect_frame` calls so callers
    /// can feed arbitrary-length buffers (e.g. FreeSWITCH's 320-sample / 20 ms frames).
    pcm_buffer: Vec<i16>,
}

impl SileroVad {
    /// Loads Silero VAD from the `silero_vad.onnx` file at `path` (a directory containing
    /// `silero_vad.onnx` is also accepted), with default [`VadParams`].
    pub fn new(path: &str) -> Result<Self> {
        Self::new_with_params(path, VadParams::silero_default())
    }

    /// Like [`new`](Self::new) but with caller-supplied [`VadParams`].
    pub fn new_with_params(path: &str, params: VadParams) -> Result<Self> {
        Self::from_model(Arc::new(SileroModel::from_file(path)?), params)
    }

    /// Loads Silero VAD straight from `silero_vad.onnx` bytes, with default [`VadParams`].
    pub fn from_onnx_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_onnx_bytes_with_params(bytes, VadParams::silero_default())
    }

    /// Full constructor from ONNX bytes.
    pub fn from_onnx_bytes_with_params(bytes: &[u8], params: VadParams) -> Result<Self> {
        params.validate()?;
        let model = Arc::new(SileroModel::from_onnx(bytes)?);
        Self::from_model(model, params)
    }

    /// Creates a new streaming session on an already-loaded model.
    ///
    /// One [`SileroModel`] can serve any number of concurrent sessions: [`SileroModel::chunk`]
    /// takes `&self` (only reads the weights, all allocations are local), and every bit of
    /// mutable state lives in this session's own `VadState`, endpoint detector and PCM buffers.
    /// `SileroModel` is `Send + Sync`, so an `Arc<SileroModel>` can be cloned into threads / call
    /// handlers and each session created with [`SileroVad::from_model`].
    pub fn from_model(model: Arc<SileroModel>, params: VadParams) -> Result<Self> {
        let endpoint = EndpointDetector::new(params)?;
        let min_voice_frames = endpoint.params.min_voice_frames;
        Ok(Self {
            model,
            state: VadState::new(),
            endpoint,
            speech_audio: Vec::new(),
            preroll: VecDeque::with_capacity(min_voice_frames),
            pcm_buffer: Vec::new(),
        })
    }

    /// The loaded model (`SileroModel` weights are read-only during inference).
    pub fn model(&self) -> &SileroModel {
        &self.model
    }

    /// A handle to the loaded model, for creating another concurrent session with
    /// [`from_model`](Self::from_model).
    pub fn shared_model(&self) -> Arc<SileroModel> {
        Arc::clone(&self.model)
    }

    /// Feeds 16 kHz mono PCM (`i16`) of **any length** and returns every [`VadEvent`] produced.
    ///
    /// Buffers input internally to the model's 512-sample (32 ms) chunk size, so callers may pass
    /// FreeSWITCH-typical 320-sample (20 ms) frames — partial chunks carry across calls. Each
    /// chunk is scored once and fed to the endpoint state machine exactly once. The buffered PCM
    /// is compacted once per call (not once per chunk), so feeding a large block in one call is
    /// linear in the block size, and each chunk is converted through a fixed-size stack buffer.
    pub fn detect_frame(&mut self, pcm: &[i16]) -> Result<Vec<VadEvent>> {
        self.pcm_buffer.extend_from_slice(pcm);
        // Take the buffer out so chunks can be processed against `&mut self` without aliasing,
        // then compact once after the loop (draining inside the loop would memmove the
        // unconsumed tail for every chunk, which is quadratic for bulk feeds).
        let mut buf = std::mem::take(&mut self.pcm_buffer);
        let full = buf.len() - buf.len() % CHUNK;
        let mut events = Vec::new();
        for chunk in buf[..full].as_chunks::<CHUNK>().0 {
            let mut wave = [0.0f32; CHUNK];
            for (w, &s) in wave.iter_mut().zip(chunk) {
                *w = s as f32 / 32768.0;
            }
            events.extend(self.process_chunk(&wave));
        }
        buf.drain(..full);
        self.pcm_buffer = buf;
        Ok(events)
    }

    /// Scores one 512-sample chunk and runs one endpoint step. The chunk's PCM is appended to
    /// `speech_audio` for the duration of an utterance (drained into the `SpeechEnded` clip).
    fn process_chunk(&mut self, frame_f32: &[f32]) -> Vec<VadEvent> {
        let raw_prob = self.model.chunk(&mut self.state, frame_f32);
        score_frame(
            &mut self.endpoint,
            &mut self.speech_audio,
            &mut self.preroll,
            frame_f32,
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
        let mono =
            resample_audio_from_vec_f32(audio_vec_f32, channels, orig_sr, Some(SAMPLE_RATE))?;
        self.detect_frame(&float_to_i16(&mono))
    }

    /// Streaming entry from raw decoded bytes (WAV/MP3/etc., any rate). Decodes + resamples to
    /// 16 kHz mono via symphonia, then feeds [`Self::detect_frame`].
    pub fn detect_frame_bytes(&mut self, audio_bytes: Vec<u8>) -> Result<Vec<VadEvent>> {
        let mono = resample_audio_from_bytes(audio_bytes, Some(SAMPLE_RATE))?;
        self.detect_frame(&float_to_i16(&mono))
    }

    /// Whole-file segment detection (offline). Runs the model sequentially with a fresh state and
    /// returns `(start_s, end_s)` segments using the same onset/endpoint rules as streaming. Does
    /// not touch the streaming state.
    pub fn detect_file(&self, audio_path: &str) -> Result<Vec<(f32, f32)>> {
        let audio = load_audio_with_resample(audio_path, Some(SAMPLE_RATE))?;
        let chunk_dur = CHUNK as f32 / SAMPLE_RATE as f32;
        let mut state = VadState::new();
        let mut endpoint = EndpointDetector::new(self.endpoint.params.clone())?;
        let mut segments = Vec::new();
        let mut seg_start: Option<f32> = None;
        let mut chunks = 0usize;
        for (i, chunk) in audio.as_chunks::<CHUNK>().0.iter().enumerate() {
            chunks = i + 1;
            let prob = self.model.chunk(&mut state, chunk);
            let prob = apply_rms_gate(prob, chunk, endpoint.params.min_speech_rms);
            let end_t = chunks as f32 * chunk_dur;
            for ev in endpoint.step(prob) {
                match ev {
                    VadEndpointEvent::SpeechStarted { onset_frames, .. } => {
                        seg_start = Some((end_t - onset_frames as f32 * chunk_dur).max(0.0));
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
            segments.push((start, chunks as f32 * chunk_dur));
        }
        Ok(segments)
    }

    /// Clears all streaming state (LSTM context, endpoint state machine, PCM buffers).
    pub fn reset(&mut self) {
        self.state = VadState::new();
        self.endpoint.reset();
        self.speech_audio.clear();
        self.preroll.clear();
        self.pcm_buffer.clear();
    }

    /// The model chunk size the detector consumes (512 samples = 32 ms at 16 kHz). Inputs shorter
    /// than this are buffered across [`detect_frame`](Self::detect_frame) calls.
    pub fn frame_length_sample(&self) -> usize {
        FRAME_LENGTH_SAMPLE
    }

    /// The sample rate the model operates at (16 kHz).
    pub fn sample_rate(&self) -> usize {
        SAMPLE_RATE
    }

    /// Updates the per-chunk probability threshold (clamped to `[0, 1]`).
    pub fn set_threshold(&mut self, threshold: f32) {
        self.endpoint.set_threshold(threshold);
    }

    /// Sets the onset gate in milliseconds, converted to whole 32 ms chunks (`ceil`), clamped to
    /// the detector's `[1, MAX_WINDOW_FRAMES]` bound (the same cap `VadParams::validate`
    /// enforces at construction — an unclamped value would make the preroll `reserve` below
    /// attempt a multi-GB allocation that aborts the host process). Mirrors
    /// `set_param("voice_ms", …)`.
    pub fn set_voice_ms(&mut self, voice_ms: u32) {
        let frames = ms_to_frames(voice_ms, CHUNK, SAMPLE_RATE);
        self.endpoint.set_min_voice_frames(frames);
        // Re-read the clamped value: `set_min_voice_frames` caps it at MAX_WINDOW_FRAMES.
        let frames = self.endpoint.params.min_voice_frames;
        if self.preroll.capacity() < frames {
            self.preroll.reserve(frames - self.preroll.len());
        }
    }

    /// Sets the trailing silence in milliseconds: `look_back_frames = ceil(ms / 32 ms)` with
    /// `end_silence_ratio = 1.0`, so `SpeechEnded` fires after that many consecutive silent
    /// chunks (up to the whole chunk extent). Mirrors `set_param("silence_ms", …)`.
    pub fn set_silence_ms(&mut self, silence_ms: u32) {
        let frames = ms_to_frames(silence_ms, CHUNK, SAMPLE_RATE);
        self.endpoint.set_look_back_frames(frames, 1.0);
    }
}

/// Milliseconds → whole model chunks (`ceil`, at least one).
fn ms_to_frames(ms: u32, chunk: usize, rate: usize) -> usize {
    let samples = ms as u64 * rate as u64 / 1000;
    let frames = samples.div_ceil(chunk as u64);
    frames.max(1) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_to_i16_rounds_and_clamps() {
        assert_eq!(
            float_to_i16(&[0.0, 1.0, -1.0, 2.0]),
            vec![0, 32767, -32768, 32767]
        );
    }

    #[test]
    fn model_and_session_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SileroModel>();
        assert_send_sync::<VadState>();
        assert_send_sync::<SileroVad>();
    }

    #[test]
    fn model_load_errors_are_contextual() {
        let Err(err) = SileroVad::new("/nonexistent/path/silero_vad.onnx") else {
            panic!("missing model file must fail");
        };
        assert!(err.to_string().contains("silero_vad.onnx"));
        assert!(SileroVad::from_onnx_bytes(b"not onnx").is_err());
    }
}
