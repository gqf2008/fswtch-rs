//! Ported from aha (github.com/jhqxxx/aha) `src/models/fire_red_vad/config.rs`.
//!
//! Trimmed to the **stream** model only: `default_vad` / `default_aed` constructors are dropped
//! (this crate loads neither the non-stream `FireRedVAD-VAD` nor the `AED` checkpoint). The field
//! sets of [`FireRedVadConfig`] / [`DetectModelConfig`] are kept intact because `processor.rs`
//! (`VadPostprocessor`) and `model.rs` (`DFSMN`) read them by field name.

/// Per-frame postprocessing thresholds for the stream VAD. Field set matches aha; only the stream
/// defaults are constructed here. [`FireRedVadConfig::default_stream_vad`] is the sole constructor.
pub struct FireRedVadConfig {
    pub smooth_window_size: usize,
    pub speech_threshold: f32,
    pub singing_threshold: f32,
    pub music_threshold: f32,
    pub pad_start_frame: usize,
    pub min_speech_frame: usize,
    pub max_speech_frame: usize,
    pub min_event_frame: usize,
    pub max_event_frame: usize,
    pub min_silence_frame: usize,
    pub merge_silence_frame: usize,
    pub extend_speech_frame: usize,
    pub chunk_max_frame: usize,
}

impl FireRedVadConfig {
    pub fn default_stream_vad() -> Self {
        Self {
            smooth_window_size: 1,
            speech_threshold: 0.5,
            singing_threshold: 0.5,
            music_threshold: 0.5,
            pad_start_frame: 5,
            min_speech_frame: 8,
            max_speech_frame: 2000,
            min_event_frame: 20,
            max_event_frame: 2000,
            min_silence_frame: 20,
            merge_silence_frame: 0,
            extend_speech_frame: 0,
            chunk_max_frame: 30000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct CMVNData {
    pub cmvn: Vec<Vec<f32>>,
}

/// DFSMN geometry for the stream model (`n2 = 0` ⇒ no lookahead filter ⇒ fully causal).
pub struct DetectModelConfig {
    pub idim: usize,
    pub r: usize,
    pub m: usize,
    pub h: usize,
    pub p: usize,
    pub n1: usize,
    pub s1: usize,
    pub n2: usize,
    pub s2: usize,
    pub odim: usize,
}

impl DetectModelConfig {
    pub fn default_stream_vad() -> Self {
        Self {
            idim: 80,
            r: 8,
            m: 1,
            h: 256,
            p: 128,
            n1: 20,
            s1: 1,
            n2: 0,
            s2: 1,
            odim: 1,
        }
    }
}
