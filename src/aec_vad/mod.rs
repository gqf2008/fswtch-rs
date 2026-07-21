//! VAD audio processing subsystem (shared source; see freeswitch/shared/aec_vad).
//!
//! The substantive DSP logic (bug/vad/resample/events) lives in
//! `freeswitch/shared/aec_vad/` and is compiled into this crate via `#[path]`,
//! so `mod_voice_seat` and `ai_agent_seat` build from the SAME source
//! (the only per-module difference is the log tag below). This avoids a
//! per-module fork of ~700 lines that previously drifted in lockstep on every
//! change.
//!
//! Echo cancellation is handled by FreeSWITCH's built-in `preprocess` dialplan
//! app; this module runs VAD only.

/// Log tag used throughout the shared aec_vad source (via `super::LOG_TAG`).
pub(crate) const LOG_TAG: &str = "ai_agent_seat";

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/aec_vad/bug.rs"]
pub mod bug;
#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/aec_vad/events.rs"]
pub mod events;
#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/aec_vad/tts_downsample.rs"]
pub mod tts_downsample;
#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/aec_vad/vad.rs"]
pub mod vad;

// ── Codec rate detection (tag-free leaf utils; kept per-module) ──────────────

/// Detect the codec sample rate from the session's read codec.
///
/// Returns the actual sample rate (e.g., 8000 for PCMA/PCMU, 16000 for OPUS wideband).
/// Falls back to 8000 if the codec cannot be queried (defensive default for narrowband).
///
/// Behavior note vs the pre-migration hand-written FFI: the old code fell back
/// from `actual_samples_per_second` to `samples_per_second` before 8000. The fork's
/// `Session::read_sample_rate` returns `actual_samples_per_second` only (no
/// `samples_per_second` accessor exists), so a codec with `actual==0` but
/// `samples_per_second!=0` now yields 8000 instead of the real rate. This is rare
/// (a partially-initialized codec where actual is unset but samples_per_second is)
/// and was deemed acceptable over reintroducing raw `unsafe` codec-field access;
/// if it ever bites, add a `samples_per_second` fallback to the fork.
pub fn get_codec_rate(session: fswtch::Session) -> u32 {
    let rate = session.read_sample_rate();
    if rate == 0 { 8000 } else { rate }
}

// ── Channel info extraction ─────────────────────────────────────────────────

/// Extract Unique-ID and Channel-Name from a session's channel.
pub fn get_channel_info(session: fswtch::Session) -> (String, String) {
    let unique_id = session.uuid().unwrap_or_else(|| "unknown".to_owned());
    let channel_name = session
        .channel()
        .and_then(|ch| ch.name())
        .unwrap_or_else(|| "unknown".to_owned());
    (unique_id, channel_name)
}
