//! Endpoint I/O for ai_agent_seat — VAD (write_frame) + TTS playback (read_frame).
//!
//! Ported from `mod_voice_seat/src/bug.rs` (media-bug architecture). The single
//! media bug's two legs become two `EndpointIoRoutines` callbacks:
//!
//! - `write_frame` (caller audio INTO the endpoint) ← `on_read_replace`: runs
//!   the earshot VAD inline, fires speech events, assembles speech segments,
//!   ships `SpeechSignal`s to the CallActor.
//! - `read_frame` (audio OUT of the endpoint toward the caller) ←
//!   `on_write_replace`: drains the TTS channel, downsamples 16 kHz → codec
//!   rate, writes into the frame, applies barge-in fade-out.
//!
//! Per-call state lives in [`CALLS`]: a `DashMap<uuid, CallState>` keyed by
//! session UUID — endpoint I/O callbacks carry **no `user_data`** parameter
//! (unlike media bugs), so per-call state is recovered by UUID. This is the
//! standard FreeSWITCH endpoint pattern.
//!
//! The conversation state machine (`CallActor` / `Orchestrator` in the `agent`
//! crate) is reused from `mod_voice_seat` unchanged — only the media-bug ↔
//! endpoint I/O boundary is rewritten. The three-channel contract (tts mpsc,
//! speech mpsc, `ai_speaking: Arc<AtomicBool>`) is preserved exactly.

use std::collections::VecDeque;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dashmap::DashMap;
use fswtch::{
    CallDirection, CallerProfile, ChannelState, EndpointInterfaceRef, EndpointIoRoutines, FALSE,
    Frame, FrameMut, OriginateFlag, OutgoingResult, SUCCESS, Session, SpeexEcho, SpeexPreprocess,
    Status, request_session,
};
use tokio::sync::mpsc;

use agent::speech::{SpeechSignal, SpeechTurn};
use fswtch::dsp::Agc;
use voice_core::TtsSignal;

use crate::aec_vad::bug::VadBug;
use crate::aec_vad::vad::{SpeechEvent, SpeechSink, VadConfig};

const LOG_TAG: &str = "ai_agent_seat";

/// Set by `switch_module_shutdown` before teardown begins. `outgoing_channel`
/// (and `actor::init_call`, as a race backstop) refuse new legs once set — a
/// bridge racing the unload would otherwise create a leg whose media
/// callbacks keep running after the cdylib is dlclose'd.
pub(crate) static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

/// Hard cap on a single accumulating speech segment, in samples at the
/// pipeline rate (16 kHz). See `mod_voice_seat/src/bug.rs` for rationale —
/// stops runaway growth at ~30 s; overflow is dropped (segment ships truncated).
pub const MAX_SPEECH_SAMPLES: usize = fswtch::dsp::PIPELINE_SAMPLE_RATE as usize * 30;

/// Per-call state. Mirrors `mod_voice_seat::bug::VoiceSeatBug` field-for-field;
/// lives in [`CALLS`] keyed by session UUID because endpoint I/O callbacks get
/// no `user_data` slot.
pub struct CallState {
    vad: Option<VadBug>,
    /// TTS playback pipeline — channel drain → accumulator → barge-in fade →
    /// 16 kHz→codec downsample → write frame. Shared source in
    /// `freeswitch/shared/aec_vad/tts_downsample.rs` (single source of truth
    /// shared with `mod_voice_seat::bug::VoiceSeatBug`).
    tts: crate::aec_vad::tts_downsample::TtsDownsampler,
    /// True when tts_accum had unplayed audio played this frame. Shared with
    /// the CallActor (barge-in gate + hangup-watcher). See `mod_voice_seat`.
    /// The TTS helper holds its own Arc clone (it does the stores); this one
    /// is for the read-side `process_capture` load.
    ai_speaking: Arc<AtomicBool>,
    /// Paused flag: when true, `write_frame` and `read_frame` short-circuit
    /// (no VAD, no TTS drain). Set true during attended transfer so the FS
    /// originate loop's read/write frames don't trigger VAD (hearing ringback
    /// as user speech) or TTS injection (overwriting ringback audio). Shared
    /// with the orchestrator + CallActor (same Arc).
    paused: Arc<AtomicBool>,
    /// ── In-bug speexdsp AEC + NS + self-AGC ── (mirrors mod_voice_seat::bug)
    /// AEC runs in `write_frame` (near-end→VAD) BEFORE `process_capture`, using
    /// `cur_play` (far-end stashed from `read_frame`'s TTS write) as the speex
    /// reference. The endpoint's near-end is immutable (`frame.pcm_i16()`), so
    /// `echo.cancellation` writes the cleaned output to `aec_out` (scratch) and
    /// `process_capture` reads `&aec_out` (immutable signature matches).
    echo: Option<SpeexEcho>,
    preproc: Option<SpeexPreprocess>,
    agc: Option<Agc>,
    cur_play: Vec<i16>,
    aec_out: Vec<i16>,
    aec_cfg: Option<voice_core::config::AecConfig>,
    /// Frame size the speex DSP chain was built for (0 = not initialized).
    /// Speex's `frame_size` is fixed at init — a near-end frame size change
    /// (ptime renegotiation) must trigger a rebuild, otherwise a longer frame
    /// panics on the `aec_out` slice and a shorter one reads/writes past the
    /// buffers (heap OOB).
    aec_frame_size: usize,
    /// One-shot warning latch for a persistent far-end/near-end frame-size
    /// mismatch (`cur_play.len() != fs` every frame → AEC silently never
    /// runs). Mirrors mod_voice_seat::bug.
    aec_mismatch_warned: AtomicBool,
    /// Sender to the CallActor's speech-drain task. Completed turns + barge-in
    /// signals cross here. Bounded; full channel drops the turn (logged).
    speech_tx: mpsc::Sender<SpeechSignal>,
    /// Optional continuous-PCM tap for the Qwen-Audio-Realtime engine
    /// (smart_turn mode). Mirrors mod_voice_seat. None in non-realtime
    /// pipeline modes.
    realtime_tx: Option<mpsc::Sender<Vec<i16>>>,
    /// RMS threshold for the realtime tap gate (stored for write_frame access).
    min_speech_rms: f32,
    /// Shared buffer between CallState and the sink closure inside VadBug. The
    /// sink pushes SpeechEvents here under try_lock; `write_frame` drains it
    /// right after `process_capture` returns. Contention impossible (single
    /// FS media thread).
    pending: Arc<Mutex<Vec<SpeechEvent>>>,
    pre_roll: VecDeque<i16>,
    pre_roll_samples: usize,
    speech_buf: Vec<i16>,
    collecting: bool,
    input_sample_rate: u32,
    barge_events: AtomicU64,
    read_pushed: AtomicU64,
    turns_emitted: AtomicU64,
    logged_first_read: AtomicBool,
    logged_first_write: AtomicBool,
    speech_capped_warned: AtomicBool,
}

impl CallState {
    /// Build per-call state. Takes the TTS channel receiver (16 kHz chunks from
    /// drain_speech_events) and the speech-signal sender (completed turns +
    /// barge-in → CallActor). Ported from `VoiceSeatBug::from_session`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session: Session,
        unique_id: String,
        channel_name: String,
        tts_rx: mpsc::Receiver<TtsSignal>,
        speech_tx: mpsc::Sender<SpeechSignal>,
        fade_out_ms: u64,
        vad_cfg: VadConfig,
        min_speech_rms: f32,
        tts_buffer_secs: u64,
        tts_resample_quality: i32,
        pre_roll_ms: u64,
        ai_speaking: Arc<AtomicBool>,
        paused: Arc<AtomicBool>,
        aec_cfg: voice_core::config::AecConfig,
        realtime_tx: Option<mpsc::Sender<Vec<i16>>>,
        vad_detection_enabled: bool,
    ) -> Self {
        // Shared event buffer: the sink closure (runs inside process_capture
        // on the FS media thread) pushes SpeechEvents here; write_frame drains
        // it right after process_capture returns.
        let pending: Arc<Mutex<Vec<SpeechEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let pending_for_sink = Arc::clone(&pending);
        let speech_sink: SpeechSink = Arc::new(move |ev: SpeechEvent| {
            if let Ok(mut buf) = pending_for_sink.try_lock() {
                buf.push(ev);
            }
        });

        let input_sample_rate = crate::aec_vad::get_codec_rate(session).max(8000);
        let pipeline_rate = fswtch::dsp::PIPELINE_SAMPLE_RATE as usize;
        let pre_roll_samples = pipeline_rate * (pre_roll_ms as usize) / 1000;

        let vad = match VadBug::from_session(
            session,
            unique_id.clone(),
            channel_name.clone(),
            vad_cfg,
            min_speech_rms,
            Some(speech_sink),
            vad_detection_enabled,
        ) {
            Ok(b) => {
                if let Some((reason, fatal)) = b.vad_error() {
                    let reason = reason.to_owned();
                    let sev = if fatal { "fatal" } else { "degraded" };
                    fswtch::log_warning(
                        LOG_TAG,
                        format!("VAD init {sev}: {reason} — {channel_name}"),
                    );
                    crate::aec_vad::events::fire_init_failed(
                        session,
                        &unique_id,
                        &channel_name,
                        &reason,
                        fatal,
                    );
                }
                fswtch::log_info(
                    LOG_TAG,
                    format!(
                        "call init: VAD, pre_roll={}smp@{}Hz (16kHz direct path)",
                        pre_roll_samples, pipeline_rate
                    ),
                );
                Some(b)
            }
            Err(reason) => {
                fswtch::log_error(
                    LOG_TAG,
                    format!("Call init failed ({reason}) — {channel_name}"),
                );
                None
            }
        };

        // TTS downsample pipeline — see mod_voice_seat bug.rs. Shared source
        // in freeswitch/shared/aec_vad/tts_downsample.rs.
        let tts = crate::aec_vad::tts_downsample::TtsDownsampler::new(
            tts_rx,
            input_sample_rate,
            tts_buffer_secs,
            fade_out_ms,
            tts_resample_quality,
            Arc::clone(&ai_speaking),
            LOG_TAG,
        );

        Self {
            vad,
            tts,
            ai_speaking,
            paused,
            echo: None,
            preproc: None,
            agc: None,
            cur_play: Vec::new(),
            aec_out: Vec::new(),
            aec_cfg: Some(aec_cfg),
            aec_frame_size: 0,
            aec_mismatch_warned: AtomicBool::new(false),
            speech_tx,
            realtime_tx,
            min_speech_rms,
            pending,
            pre_roll: VecDeque::with_capacity(pre_roll_samples),
            pre_roll_samples,
            speech_buf: Vec::new(),
            collecting: false,
            input_sample_rate,
            barge_events: AtomicU64::new(0),
            read_pushed: AtomicU64::new(0),
            turns_emitted: AtomicU64::new(0),
            logged_first_read: AtomicBool::new(false),
            logged_first_write: AtomicBool::new(false),
            speech_capped_warned: AtomicBool::new(false),
        }
    }

    /// In-bug AEC + NS + (self-developed) AGC on the 8 kHz near-end frame,
    /// run BEFORE `process_capture` (VAD). Mirrors `VoiceSeatBug::process_aec`
    /// but the endpoint's near-end is immutable (`frame.pcm_i16()`), so the
    /// cleaned output goes into `aec_out` (scratch) and the caller passes
    /// `&aec_out` to `process_capture` (whose signature is `&[i16]`).
    ///
    /// The three stages are INDEPENDENTLY gated: `aec_enabled` (speex echo
    /// cancellation), `aec_ns_enabled` (speex NS), `aec_agc_enabled` (self
    /// AGC). "AEC off + NS+AGC on" works (e.g. when the device does its own
    /// AEC), and so does AGC-only. The speex chain is (re)built on the first
    /// frame AND whenever the frame size changes (ptime renegotiation):
    /// speex's `frame_size` is fixed at init, so a mismatched frame is OOB
    /// (shorter) or a slice panic (longer). Returns `true` if any DSP ran and
    /// `aec_out[..pcm.len()]` holds the result; `false` → caller feeds the
    /// original `pcm` to VAD.
    fn process_aec(&mut self, pcm: &[i16]) -> bool {
        let Some(cfg) = self.aec_cfg.as_ref().copied() else {
            return false;
        };
        let fs = pcm.len();
        if fs == 0 || (!cfg.enabled && !cfg.ns_enabled && !cfg.agc_enabled) {
            return false;
        }
        // Ensure the AGC-only scratch buffer covers this frame. The speex
        // (re)build below resizes `aec_out` only when `enabled || ns_enabled`;
        // an AGC-only config (device does its own AEC/NS) never enters it, so
        // without this the `aec_out[..fs]` slice below would panic on the
        // first frame of every call (empty Vec) — degrading to a dropped
        // channel via the catch_unwind boundary.
        if self.aec_out.len() < fs {
            self.aec_out.resize(fs, 0);
        }
        // (Re)build the speex chain on first frame or frame-size change.
        if (cfg.enabled || cfg.ns_enabled) && (self.preproc.is_none() || self.aec_frame_size != fs)
        {
            let fsi = fs as i32;
            let sr = self.input_sample_rate as i32;
            let Some(pp) = SpeexPreprocess::new(fsi, sr) else {
                fswtch::log_error(
                    LOG_TAG,
                    format!("SpeexPreprocess::new(frame={fsi}, sr={sr}) failed — AEC/NS disabled"),
                );
                self.aec_cfg = None;
                return false;
            };
            pp.set_denoise(cfg.ns_enabled);
            pp.set_noise_suppress(cfg.ns_db);
            pp.set_echo_suppress(cfg.echo_suppress_db);
            // Drop any stale echo built for a different frame size BEFORE
            // attempting the rebuild — a size-mismatched echo must never run.
            self.echo = None;
            if cfg.enabled {
                if let Some(echo) = SpeexEcho::new(fsi, cfg.tail) {
                    echo.set_sampling_rate(sr);
                    pp.set_echo_state(&echo);
                    self.echo = Some(echo);
                } else {
                    fswtch::log_error(
                        LOG_TAG,
                        format!(
                            "SpeexEcho::new(frame={fsi}, tail={}) failed — AEC off (NS still runs)",
                            cfg.tail
                        ),
                    );
                }
            }
            fswtch::log_info(
                LOG_TAG,
                format!(
                    "in-bug DSP init: frame={fsi}@{sr}Hz aec={} tail={} ns={}dB (enabled={}) echo_suppress={}dB agc={}",
                    cfg.enabled,
                    cfg.tail,
                    cfg.ns_db,
                    cfg.ns_enabled,
                    cfg.echo_suppress_db,
                    cfg.agc_enabled
                ),
            );
            self.aec_out.resize(fs.max(1), 0);
            self.aec_frame_size = fs;
            self.preproc = Some(pp);
        }
        // AGC is gated independently of the speex chain — "AEC off + NS off +
        // AGC on" (device does its own AEC/NS) must still work.
        if cfg.agc_enabled && self.agc.is_none() {
            self.agc = Some(Agc::new(cfg.agc_target_rms, cfg.agc_max_gain_db));
        }
        if cfg.enabled && self.echo.is_some() {
            // AEC + NS + AGC. Need the current-cycle far-end (stashed by
            // read_frame). rec=pcm (immutable), out=aec_out (scratch).
            let Some(pp) = self.preproc.as_ref() else {
                return false;
            };
            if self.cur_play.len() != fs {
                // No far-end ref yet, or read/write ptime differ. The first
                // frames legitimately miss the ref; a persistent mismatch
                // means AEC can NEVER run this call — warn once.
                if self.read_pushed.load(Ordering::Relaxed) > 100
                    && !self.aec_mismatch_warned.swap(true, Ordering::Relaxed)
                {
                    fswtch::log_warning(
                        LOG_TAG,
                        format!(
                            "AEC far-end size mismatch persists (play={} vs rec={fs}) — AEC skipped; check read/write ptime",
                            self.cur_play.len()
                        ),
                    );
                }
                return false;
            }
            let Some(echo) = self.echo.as_ref() else {
                return false;
            };
            let out: &mut [i16] = self.aec_out[..fs].as_mut();
            let play: &[i16] = &self.cur_play[..fs];
            echo.cancellation(pcm, play, out);
            let _ = pp.run(out);
            if let Some(agc) = self.agc.as_mut() {
                agc.process(out);
            }
            true
        } else if cfg.ns_enabled {
            // NS only (no AEC). Endpoint near-end is immutable → copy to
            // aec_out, run NS+AGC in-place. Device does its own AEC.
            let Some(pp) = self.preproc.as_ref() else {
                return false;
            };
            let out: &mut [i16] = self.aec_out[..fs].as_mut();
            out.copy_from_slice(pcm);
            let _ = pp.run(out);
            if let Some(agc) = self.agc.as_mut() {
                agc.process(out);
            }
            true
        } else if cfg.agc_enabled {
            // AGC-only — no speex preproc needed at all.
            let out: &mut [i16] = self.aec_out[..fs].as_mut();
            out.copy_from_slice(pcm);
            if let Some(agc) = self.agc.as_mut() {
                agc.process(out);
            }
            true
        } else {
            false
        }
    }

    /// Push a frame into the pre-roll ring, evicting the oldest samples to
    /// keep it at `pre_roll_samples`. Ported from `VoiceSeatBug::push_pre_roll`.
    fn push_pre_roll(&mut self, pcm: &[i16]) {
        if self.pre_roll_samples == 0 {
            return;
        }
        self.pre_roll.extend(pcm.iter().copied());
        if self.pre_roll.len() > self.pre_roll_samples {
            let drop_n = self.pre_roll.len() - self.pre_roll_samples;
            self.pre_roll.drain(..drop_n);
        }
    }

    /// Drain `pending` (filled by the sink during the last process_capture)
    /// and apply each event: Start flushes pre_roll + begins collection, End
    /// finishes + ships the turn, BargeIn/IdleSilence signal the actor.
    /// Ported from `VoiceSeatBug::drain_pending`.
    fn drain_pending(&mut self) {
        let events: Vec<SpeechEvent> = {
            let mut buf = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *buf)
        };
        for ev in events {
            match ev {
                SpeechEvent::Start => {
                    if !self.logged_first_read.swap(true, Ordering::Relaxed) {
                        fswtch::log_info(LOG_TAG, "speech: first voiced_start");
                    }
                    // A full channel here drops the VoicedStart signal (this
                    // turn's audio is already lost) — log it so the loss is
                    // observable instead of silent.
                    if self.speech_tx.try_send(SpeechSignal::VoicedStart).is_err() {
                        fswtch::log_debug(
                            LOG_TAG,
                            "speech channel full/closed — VoicedStart dropped",
                        );
                    }
                    self.collecting = true;
                    self.speech_capped_warned.store(false, Ordering::Relaxed);
                    self.speech_buf.clear();
                    self.speech_buf.extend(self.pre_roll.iter().copied());
                }
                SpeechEvent::End { silence_ms } => {
                    self.collecting = false;
                    self.pre_roll.clear();
                    if self.speech_buf.is_empty() {
                        continue;
                    }
                    let n = self.speech_buf.len();
                    let pipeline_rate = fswtch::dsp::PIPELINE_SAMPLE_RATE;
                    let dur_ms = n as u32 * 1000 / pipeline_rate.max(1);
                    let audio_16k = std::mem::take(&mut self.speech_buf);
                    fswtch::log_info(
                        LOG_TAG,
                        format!(
                            "speech turn end (≈{}ms, {}ms silence) → shipped to LLM",
                            dur_ms, silence_ms
                        ),
                    );
                    let turn = SpeechTurn {
                        audio: audio_16k,
                        confirmed: false,
                    };
                    match self.speech_tx.try_send(SpeechSignal::Turn(turn)) {
                        Ok(()) => {
                            let _ = self.turns_emitted.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(mpsc::error::TrySendError::Full(_)) => {
                            fswtch::log_warning(LOG_TAG, "speech channel full — turn dropped");
                        }
                        Err(mpsc::error::TrySendError::Closed(_)) => {
                            // Actor already stopped (hangup in progress) —
                            // nothing to deliver; don't count the turn.
                            fswtch::log_debug(LOG_TAG, "speech channel closed — turn dropped");
                        }
                    }
                }
                SpeechEvent::BargeIn { voiced_ms } => {
                    let prev = self.barge_events.fetch_add(1, Ordering::Relaxed) + 1;
                    if prev == 1 || prev.is_multiple_of(50) {
                        fswtch::log_info(
                            LOG_TAG,
                            format!(
                                "speech: barge_in confirmed ({}ms voiced) #{prev}",
                                voiced_ms
                            ),
                        );
                    }
                    // Do NOT double-signal the actor: VoicedStart (Start) already
                    // fired at onset. BargeIn here is diagnostics/counters only.
                }
                SpeechEvent::IdleSilence { ms } => {
                    fswtch::log_info(
                        LOG_TAG,
                        format!("speech: idle silence ({}ms) — sending SilencePrompt", ms),
                    );
                    let _ = self.speech_tx.try_send(SpeechSignal::SilencePrompt { ms });
                }
            }
        }
    }
}

/// Per-call state registry. Endpoint I/O callbacks recover CallState by session
/// UUID — endpoints get no `user_data` parameter, unlike media bugs. DashMap
/// shards across cores so the 50 Hz media-thread lookups don't contend.
pub static CALLS: LazyLock<DashMap<String, CallState>> = LazyLock::new(DashMap::new);

// SAFETY: `CallState` lives in a `DashMap`, which requires `Send + Sync` for
// values. It is only ever accessed via `CALLS.get_mut(&uuid)` — an exclusive
// `&mut` borrow — and `write_frame` / `read_frame` / `kill_channel` for the
// same uuid run sequentially on the single FS media thread, never concurrently.
// The `Session` handle inside `VadBug` is a non-owning FS pointer (thread-safe
// under FreeSWITCH's session-lock model); the speex resampler inside `VadBug`
// is stateful and NOT thread-safe, but the `get_mut` exclusivity guarantees no
// concurrent access. `tokio::sync::mpsc::Receiver/Sender` are `Send` but not
// `Sync` — again fine under `&mut`-only access. This impl is sound as long as
// no code ever holds a shared `&CallState` across threads (only `&mut` via
// `DashMap::get_mut`).
unsafe impl Send for CallState {}
unsafe impl Sync for CallState {}

// ── The endpoint ───────────────────────────────────────────────────────────

/// Unit type carrying the `EndpointIoRoutines` impl. Per-call state lives in
/// [`CALLS`]; behavior is fixed per-type (trait is associated-function-style).
pub struct AiAgent;

impl EndpointIoRoutines for AiAgent {
    const NAME: &'static str = "ai_agent";

    /// FreeSWITCH is bridging to `ai_agent/<dest>` — create the B leg.
    ///
    /// Mirrors `mod_voice_seat`'s `voice_seat` app setup, minus the media bug:
    /// request a session on our endpoint, install caller profile + name, mark
    /// answered, flag audio media, init L16 codecs, drive the state machine to
    /// `CS_CONSUME_MEDIA`, then `actor::init_call` (builds VadBug + CallState +
    /// spawns CallActor). The originator session's `vc_*` channel vars are read
    /// here to construct `CallParams` (same vars mod_voice_seat reads post-answer).
    ///
    /// We do NOT call `thread_launch` — `switch_ivr_originate` does that after
    /// we return `CAUSE_SUCCESS`.
    fn outgoing_channel(
        session: Option<&Session>,
        caller_profile: Option<CallerProfile>,
        endpoint: &EndpointInterfaceRef,
        flags: OriginateFlag,
    ) -> OutgoingResult {
        if SHUTTING_DOWN.load(Ordering::Relaxed) {
            fswtch::log_warning(
                LOG_TAG,
                "outgoing_channel: refusing leg during module shutdown",
            );
            return OutgoingResult::refused();
        }
        let Some(new_session) = request_session(endpoint, CallDirection::OUTBOUND, flags) else {
            fswtch::log_error(LOG_TAG, "outgoing_channel: request_session returned null");
            return OutgoingResult::refused();
        };
        let Some(channel) = new_session.channel() else {
            fswtch::log_error(LOG_TAG, "outgoing_channel: new session has no channel");
            return OutgoingResult::refused();
        };

        // Inherit a caller profile on the B leg. `bridge ai_agent/1000`
        // passes caller_profile=None; without one the B leg's
        // channel->caller_profile stays NULL, and the subsequent FS C ops
        // (set_name / mark_answered / set_state) deref it → SIGSEGV (NULL+0x18).
        // Fall back to the originator (A leg) session's profile when FS didn't
        // pass one. `set_caller_profile` duplicates the profile in FS C, so the
        // borrowed handle (which aliases the originator channel's profile) is
        // safe to drop once the call returns.
        let profile = caller_profile.or_else(|| {
            session
                .and_then(|s| s.channel())
                .and_then(|c| c.caller_profile())
        });
        if let Some(profile) = profile {
            channel.set_caller_profile(&profile);
        }
        let _ = channel.set_name("ai_agent");

        // Mark answered (A leg's bridge completes) + flag audio media (FS wires
        // our read/write_frame callbacks into the bridge).
        let _ = channel.mark_answered();
        channel.set_audio_flag();

        // L16 8 kHz / 20 ms / mono. Without a read codec, switch_core_io hangs
        // the leg up with INCOMPATIBLE_DESTINATION on the first media exchange.
        if let Err(e) = new_session.init_read_codec("L16", 8000, 20, 1) {
            fswtch::log_warning(LOG_TAG, format!("init_read_codec failed: {e}"));
        }
        if let Err(e) = new_session.init_write_codec("L16", 8000, 20, 1) {
            fswtch::log_warning(LOG_TAG, format!("init_write_codec failed: {e}"));
        }

        // Drive the state machine out of CS_NEW into CS_CONSUME_MEDIA (terminal
        // "wait for media" state). Without this FS abandons the session after
        // its grace period with WRONG_CALL_STATE.
        channel.set_state(ChannelState::CONSUME_MEDIA);

        // Read per-call channel vars from the ORIGINATOR (A leg) — same vars
        // mod_voice_seat reads post-answer. The originator session is `session`.
        let params = read_call_params(session);
        let uuid = channel.uuid().unwrap_or_default();
        if !uuid.is_empty()
            && let Err(e) = crate::actor::init_call(&uuid, new_session, params)
        {
            fswtch::log_warning(LOG_TAG, format!("init_call for {uuid} failed: {e}"));
        }

        fswtch::log_info(LOG_TAG, format!("outgoing_channel: created leg {uuid}"));
        OutgoingResult::success(new_session)
    }

    /// Caller audio INTO the endpoint ← `on_read_replace`. Runs VAD inline,
    /// assembles speech segments, ships `SpeechSignal`s to the CallActor.
    /// The frame is NOT modified (VAD is read-only; AEC is dialplan-side
    /// `preprocess`). Ported from `VoiceSeatBug::on_read_replace`.
    fn write_frame(session: &Session, frame: &Frame) -> Status {
        let Some(uuid) = session.uuid() else {
            return FALSE;
        };
        let Some(pcm) = frame.pcm_i16() else {
            return SUCCESS;
        };
        let mut state = match CALLS.get_mut(&uuid) {
            Some(s) => s,
            None => return SUCCESS, // frame arrived before outgoing_channel finished init
        };
        let st = &mut *state;

        // Paused: attended transfer in progress — suppress VAD so the FS
        // originate loop's read frames (ringback/bridge audio) don't trigger
        // speech detection. The frame passes through unmodified.
        if st.paused.load(Ordering::Relaxed) {
            return SUCCESS;
        }

        if !st.logged_first_read.swap(true, Ordering::Relaxed) {
            fswtch::log_info(
                LOG_TAG,
                format!(
                    "first write_frame ({} samples) — vad.is_some()={}",
                    pcm.len(),
                    st.vad.is_some()
                ),
            );
        }
        let n = st.read_pushed.fetch_add(1, Ordering::Relaxed) + 1;
        // In-bug AEC + NS + AGC (8 kHz, BEFORE VAD). The endpoint's near-end is
        // immutable, so AEC writes to aec_out; process_capture then reads the
        // cleaned slice. No-op → cleaned == pcm (raw). Mirrors mod_voice_seat::bug.
        let aec_ran = st.process_aec(pcm);
        let cleaned: &[i16] = if aec_ran {
            &st.aec_out[..pcm.len()]
        } else {
            pcm
        };
        if let Some(vad) = st.vad.as_mut() {
            if n <= 5 || n % 100 == 0 {
                let rms = if !cleaned.is_empty() {
                    let sum_sq: f64 = cleaned.iter().map(|&s| (s as f64).powi(2)).sum();
                    (sum_sq / cleaned.len() as f64).sqrt()
                } else {
                    0.0
                };
                fswtch::log_info(
                    LOG_TAG,
                    format!(
                        "write_frame #{}: {} samples, rms={:.1}",
                        n,
                        cleaned.len(),
                        rms
                    ),
                );
            }
            vad.process_capture(cleaned, st.ai_speaking.load(Ordering::Relaxed));
        }

        // 16 kHz up-sampled capture audio for the segment (avoids 16k→8k→16k
        // round-trip). take_cleaned_16k returns owned Vec, swaps spare buffer.
        // NOTE: the AEC'd audio reaches pre_roll/speech_buf via cleaned_16k
        // (the VAD was fed `cleaned` = AEC'd 8k, so its 16k output is AEC'd).
        // When cleaned_16k is empty (chunk boundary) the fallback is `pcm`
        // (raw) — can't borrow st.aec_out here: push_pre_roll is &mut self and
        // would conflict. Minor boundary-only inconsistency, acceptable.
        let cleaned_16k = st
            .vad
            .as_mut()
            .map(|a| a.take_cleaned_16k())
            .unwrap_or_default();
        // Realtime tap: RMS-gated forward of cleaned 16 kHz audio to the
        // Qwen-Audio-Realtime engine (mirrors mod_voice_seat::bug).
        if let Some(tx) = &st.realtime_tx
            && !cleaned_16k.is_empty()
        {
            let sum_sq: f64 = cleaned_16k.iter().map(|&s| (s as f64).powi(2)).sum();
            let rms = ((sum_sq / cleaned_16k.len() as f64).sqrt() / 32768.0) as f32;
            if rms >= st.min_speech_rms {
                let _ = tx.try_send(cleaned_16k.clone());
            }
        }
        let segment_ref: &[i16] = if cleaned_16k.is_empty() {
            pcm
        } else {
            &cleaned_16k
        };
        st.push_pre_roll(segment_ref);
        if st.collecting {
            if st.speech_buf.len() < MAX_SPEECH_SAMPLES {
                let room = MAX_SPEECH_SAMPLES - st.speech_buf.len();
                st.speech_buf
                    .extend_from_slice(&segment_ref[..segment_ref.len().min(room)]);
            } else {
                // Cap hit: reset engine streaming state (bounds FireRedVAD's
                // internal speech_audio which grows unbounded when stuck).
                if let Some(vad) = st.vad.as_mut() {
                    vad.reset_vad();
                }
                if !st.speech_capped_warned.swap(true, Ordering::Relaxed) {
                    fswtch::log_warning(
                        LOG_TAG,
                        format!(
                            "speech segment hit {}-sample cap; truncated + engine reset",
                            MAX_SPEECH_SAMPLES
                        ),
                    );
                }
            }
        }
        // Advance segment state from events the inline VAD just fired.
        st.drain_pending();

        if n % 500 == 0 {
            fswtch::log_info(
                LOG_TAG,
                format!(
                    "write: {n} frames, turns={}, barge={}",
                    st.turns_emitted.load(Ordering::Relaxed),
                    st.barge_events.load(Ordering::Relaxed)
                ),
            );
        }
        SUCCESS
    }

    /// Audio OUT of the endpoint toward the caller ← `on_write_replace`.
    /// Drains the TTS channel, downsamples 16 kHz → codec rate, writes into the
    /// frame, applies barge-in fade-out. Ported from `VoiceSeatBug::on_write_replace`.
    fn read_frame(session: &Session, frame: &mut FrameMut) -> Status {
        let Some(uuid) = session.uuid() else {
            return FALSE;
        };
        // pcm_i16_output sizes the slice from codec `samples` + buffer `buflen`
        // (NOT datalen, which is 0 on a fresh frame) and sets datalen for us.
        // Without it FS sees an empty frame → read break → tears the bridge down.
        let Some(pcm) = frame.pcm_i16_output() else {
            return SUCCESS;
        };
        let mut state = match CALLS.get_mut(&uuid) {
            Some(s) => s,
            None => {
                // No state yet — emit silence.
                for s in pcm.iter_mut() {
                    *s = 0;
                }
                return SUCCESS;
            }
        };
        let st = &mut *state;

        // Paused: attended transfer in progress — suppress TTS injection so
        // the FS originate/bridge audio (ringback, far-end voice) passes
        // through unmodified. Without this, read_frame would drain tts_accum
        // over the ringback audio and the user would hear TTS instead of
        // ringback.
        if st.paused.load(Ordering::Relaxed) {
            return SUCCESS;
        }

        if !st.logged_first_write.swap(true, Ordering::Relaxed) {
            fswtch::log_info(
                LOG_TAG,
                format!("first read_frame ({} samples) — TTS draining", pcm.len()),
            );
        }

        // TTS drain + barge-in fade + 16 kHz→codec downsample + write into
        // `pcm`. All per-call TTS state lives in the shared helper; see
        // mod_voice_seat bug.rs for why `barge_events` is passed in (the VAD
        // side also bumps it).
        st.tts.process_frame(pcm, &st.barge_events);

        // Stash the just-played far-end (the read frame = TTS/silence written
        // to the caller) as `cur_play` — the AEC reference for the next
        // write_frame. speex_echo keeps the play history internally
        // (filter_length), so only the current-cycle far-end is needed; the
        // read/write cycle offset is absorbed by the tail.
        st.cur_play.clear();
        st.cur_play.extend_from_slice(pcm);

        // 3. Far-end render feed: SKIPPED. `render_history` is write-only dead
        //    state (the barge-in correlation gate that read it was removed).
        //    `process_render` would upsample + i16→f32 + ring-push every 20ms
        //    on the real-time media thread for nothing. Flip the const to
        //    re-enable (and re-audit the correlation gate).
        const RENDER_HISTORY_ENABLED: bool = false;
        if RENDER_HISTORY_ENABLED && let Some(vad) = st.vad.as_mut() {
            vad.process_render(pcm);
        }
        SUCCESS
    }

    /// Call teardown — drop CallState. Only `SIG_KILL` (1) ends the call;
    /// BREAK(3)/XFER(2) are media-control signals sent during bridge setup /
    /// mid-call, and cleaning up on them would orphan the call.
    fn kill_channel(session: &Session, sig: i32) -> Status {
        const SIG_KILL: i32 = 1;
        if sig != SIG_KILL {
            return SUCCESS;
        }
        let Some(uuid) = session.uuid() else {
            return SUCCESS;
        };
        if let Some((_, state)) = CALLS.remove(&uuid) {
            // 计数:detach 回调已跑完,unload 的媒体等待可以放行。
            crate::runtime::media_detach();
            let s = state.tts.stats();
            fswtch::log_info(
                LOG_TAG,
                format!(
                    "kill_channel: removed {uuid} (turns={}, barge={}, tts_recv={}, tts_drop={}, write={}, accum={}, silence={}, read={})",
                    state.turns_emitted.load(Ordering::Relaxed),
                    state.barge_events.load(Ordering::Relaxed),
                    s.received,
                    s.dropped,
                    s.write_popped,
                    s.accum_len,
                    s.silence,
                    state.read_pushed.load(Ordering::Relaxed),
                ),
            );
        }
        // Dropping CallState drops tts_rx + speech_tx → channels close →
        // CallActor's drain_speech_events task exits cleanly.
        SUCCESS
    }
}

/// Read per-call `vc_*` channel variables from the originator (A leg) session
/// into `CallParams`. Same vars mod_voice_seat reads post-answer in the
/// `voice_seat` app. Falls back to defaults if the originator session is gone.
fn read_call_params(originator: Option<&Session>) -> agent::CallParams {
    let Some(session) = originator else {
        return agent::CallParams::default();
    };
    let channel = session.channel();
    let read_var = |name: &str| -> String {
        channel
            .and_then(|ch| ch.variable(name).ok().flatten())
            .unwrap_or_default()
    };
    agent::CallParams {
        prompt: read_var(voice_core::config::wire::VC_PROMPT),
        voice: read_var(voice_core::config::wire::VC_VOICE),
        task_id: read_var(voice_core::config::wire::VC_TASK_ID),
        llm_provider: read_var(voice_core::config::wire::VC_LLM_PROVIDER),
        tts_provider: read_var(voice_core::config::wire::VC_TTS_PROVIDER),
        llm_base_url: read_var(voice_core::config::wire::VC_LLM_BASE_URL),
        llm_key: read_var(voice_core::config::wire::VC_LLM_KEY),
        llm_model: read_var(voice_core::config::wire::VC_LLM_MODEL),
        tts_voice: read_var(voice_core::config::wire::VC_TTS_VOICE),
        transfer_dial_template: read_var(voice_core::config::wire::VC_TRANSFER_DIAL_TEMPLATE),
        transfer_sip_headers: read_var(voice_core::config::wire::VC_TRANSFER_SIP_HEADERS),
        transfer_timeout_secs: read_var(voice_core::config::wire::VC_TRANSFER_TIMEOUT_SECS)
            .parse()
            .unwrap_or(0),
        did: read_var(voice_core::config::wire::VC_DID),
        caller_id: read_var("caller_id_number"),
    }
}
