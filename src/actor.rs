//! ⚠️ A/B 双活副本：本文件与 `freeswitch/mod_voice_seat/src/actor.rs` 逐字同步。修改必须
//!    双侧同改（同一 PR 成对出现）；A/B 对比结束后删除其中一个变体。

//! Per-call actor launcher: spawns the `CallActor` (kameo) on the module's
//! tokio runtime, wires the in-process control plane (FswtchControl), and feeds
//! it the speech + TTS channels via `SetupMedia`.

use std::sync::Arc;
use std::time::Duration;

use agent::control::CallControl;
use agent::{AnswerCall, CallActor, CallActorArgs, SetupMedia};
use kameo::actor::Spawn;

/// Default max call duration (seconds) before the watchdog force-hangups.
/// 0 = disabled (LLM-driven hangup only). Overridable via config
/// `voice_seat.max_call_secs`.
const DEFAULT_MAX_CALL_SECS: u64 = 0;

/// Launch the per-call `CallActor` on the module's tokio runtime.
///
/// `speech_rx` is the speech-signal receiver (finished turns + barge-in from
/// the FS media thread); `tts_tx` is the TTS channel sender (drain_speech_events
/// pushes chunks directly to the FS media bug). Both channel ends are owned by
/// the actor; the other ends are held by the FS media-bug handler.
pub fn spawn_call_actor(
    uuid: String,
    _channel_name: String,
    speech_rx: tokio::sync::mpsc::Receiver<agent::speech::SpeechSignal>,
    tts_tx: tokio::sync::mpsc::Sender<voice_core::TtsSignal>,
    ai_speaking: std::sync::Arc<std::sync::atomic::AtomicBool>,
    paused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    params: agent::CallParams,
    realtime_rx: Option<tokio::sync::mpsc::Receiver<Vec<i16>>>,
) {
    let Some(config) = crate::config::get() else {
        fswtch::log_error(
            "ai_agent_seat",
            format!("call {}: AI config not loaded — actor launch skipped", uuid),
        );
        return;
    };

    let control: Arc<dyn CallControl> = Arc::new(crate::control::FswtchControl);
    let watchdog_uuid = uuid.clone();

    // Spawn the CallActor on the tokio runtime. AnswerCall creates the
    // orchestrator; SetupMedia wires tts_tx + speech_rx and spawns the
    // drain-speech-events task. An unbounded mailbox preserves the old actix
    // `do_send` non-blocking semantics. kameo processes `on_start` (which
    // registers the actor under its uuid) before these externally-sent
    // messages, so the registry is populated before AnswerCall is handled.
    crate::runtime::spawn(async move {
        let actor_ref = CallActor::spawn_with_mailbox(
            CallActorArgs {
                uuid: uuid.clone(),
                config,
                control,
                params,
            },
            kameo::mailbox::unbounded(),
        );
        let _ = actor_ref
            .tell(AnswerCall {
                uuid: uuid.clone(),
                ai_speaking: ai_speaking.clone(),
                paused: paused.clone(),
                tts_tx: tts_tx.clone(),
            })
            .await;
        let _ = actor_ref
            .tell(SetupMedia {
                speech_rx,
                tts_tx,
                ai_speaking,
                realtime_rx,
            })
            .await;
        fswtch::log_info(
            "ai_agent_seat",
            format!(
                "CallActor launched for {} (AnswerCall + SetupMedia dispatched)",
                uuid
            ),
        );
    });

    // Control-plane watchdog: optional max call duration. 0 = disabled
    // (LLM-driven hangup via tools is the primary teardown path). Routes
    // through FswtchControl (same path the real actor's control ops use).
    let max_call_secs = crate::config::get()
        .map(|c| c.voice_seat.max_call_secs)
        .unwrap_or(DEFAULT_MAX_CALL_SECS);
    if max_call_secs == 0 {
        fswtch::log_info(
            "ai_agent_seat",
            format!(
                "watchdog disabled for {watchdog_uuid} (max_call_secs=0, LLM-driven hangup only)"
            ),
        );
        return;
    }
    let control: Arc<dyn CallControl> = Arc::new(crate::control::FswtchControl);
    crate::runtime::spawn(async move {
        tokio::time::sleep(Duration::from_secs(max_call_secs)).await;
        match control.hangup(&watchdog_uuid).await {
            Ok(()) => fswtch::log_info(
                "ai_agent_seat",
                format!("watchdog: auto-hangup {watchdog_uuid} after {max_call_secs}s"),
            ),
            Err(e) => fswtch::log_debug(
                "ai_agent_seat",
                format!("watchdog: hangup {watchdog_uuid} no-op ({e})"),
            ),
        }
    });
}

/// Initialize per-call state for a new endpoint leg: build the TTS + speech
/// channels + `ai_speaking` flag, construct `CallState` (VadBug + TTS
/// accumulator + speech collector), insert into `io::CALLS`, and spawn the
/// `CallActor` with the channel ends it needs.
///
/// Called from `io::outgoing_channel`. The `INIT_LOCK` serializes the
/// `contains_key` + `insert` pair so a race between `outgoing_channel` and the
/// first `write_frame` (both can call this) can't spawn two CallActors + two
/// TTS pipelines for one uuid (one would leak).
pub fn init_call(
    uuid: &str,
    session: fswtch::Session,
    params: agent::CallParams,
) -> anyhow::Result<()> {
    use std::sync::Mutex as StdMutex;
    static INIT_LOCK: StdMutex<()> = StdMutex::new(());
    let _guard = INIT_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // Race backstop for `outgoing_channel`'s own check: shutdown may have
    // started after that check but before this insert.
    if crate::io::SHUTTING_DOWN.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(anyhow::anyhow!("module shutting down"));
    }

    if crate::io::CALLS.contains_key(uuid) {
        return Ok(()); // already initialized — outgoing_channel won the race
    }

    // TTS channel: drain_speech_events (producer, tokio worker) → read_frame
    // (consumer, FS media thread) via try_recv.
    let (tts_tx, tts_rx) = tokio::sync::mpsc::channel::<voice_core::TtsSignal>(64);
    // Speech-signal channel: write_frame (producer, FS media thread) →
    // CallActor's drain task (consumer, tokio worker).
    let (speech_tx, speech_rx) = tokio::sync::mpsc::channel::<agent::speech::SpeechSignal>(16);
    let ai_speaking = Arc::new(std::sync::atomic::AtomicBool::new(false));

    // Realtime audio channel (qwen_realtime mode only). Mirrors mod_voice_seat.
    let is_realtime = crate::config::get()
        .map(|c| c.api.pipeline_mode == "qwen_realtime")
        .unwrap_or(false);
    let (realtime_tx, realtime_rx) = if is_realtime {
        let pair = tokio::sync::mpsc::channel::<Vec<i16>>(200);
        (Some(pair.0), Some(pair.1))
    } else {
        (None, None)
    };

    // Shared paused flag: set true during attended transfer to suppress VAD +
    // TTS injection in CallState; set false on failure recovery. Same pattern
    // as ai_speaking — created here, cloned into CallState and the actor
    // (via the AnswerCall message).
    let paused = Arc::new(std::sync::atomic::AtomicBool::new(false));

    // Config-derived VAD + TTS params (same extraction as mod_voice_seat's
    // voice_seat app). Falls back to defaults if config not loaded.
    let (
        fade_out_ms,
        vad_cfg,
        min_speech_rms,
        tts_buffer_secs,
        tts_resample_quality,
        pre_roll_ms,
        aec_cfg,
        vad_detection_enabled,
    ) = crate::config::get()
        .map(|c| {
            // Per-call overrides: aec_* channel vars (no app data — endpoint
            // is a bridge target). Reuses apply_param (same names as conf.xml).
            let mut cfg = (*c).clone();
            let chan = session.channel();
            let read_var = |name: &str| -> Option<String> {
                chan.as_ref()
                    .and_then(|ch| ch.variable(name).ok().flatten())
            };
            cfg.apply_call_overrides(None, read_var);
            let fade = cfg.audio.fade_out_ms;
            let min_rms = cfg.vad.min_speech_rms;
            let v = &cfg.vad;
            // Same field-for-field construction as mod_voice_seat's
            // `voice_seat` app (actor.rs) — keeps the two modules in lockstep.
            let mv = crate::aec_vad::vad::VadConfig {
                backend: match v.backend {
                    voice_core::config::VadBackend::Earshot => {
                        crate::aec_vad::vad::VadBackend::Earshot
                    }
                    voice_core::config::VadBackend::FireRed => {
                        crate::aec_vad::vad::VadBackend::FireRed
                    }
                },
                speech_threshold: v.speech_threshold,
                silence_timeout_ms: v.silence_timeout_ms as f32,
                idle_silence_ms: v.idle_silence_ms as f32,
                sample_rate: 16000,
                min_speech_rms: min_rms,
                speech_onset_ms: v.speech_onset_ms,
                firered_model_path: v.firered_model_path.clone(),
                firered_min_voice_frames: v.firered_min_voice_frames,
                firered_look_back_frames: v.firered_look_back_frames,
                firered_end_silence_ratio: v.firered_end_silence_ratio,
                firered_smooth_window_size: v.firered_smooth_window_size,
                firered_max_frame_us: crate::aec_vad::vad::FIRERED_MAX_FRAME_US_DEFAULT,
            };
            (
                fade,
                mv,
                min_rms,
                cfg.voice_seat.tts_buffer_secs,
                cfg.voice_seat.tts_resample_quality,
                v.pre_roll_ms,
                cfg.aec,
                v.vad_detection_enabled,
            )
        })
        .unwrap_or_else(|| {
            (
                200,
                crate::aec_vad::vad::VadConfig::default(),
                0.01,
                voice_core::config::VoiceSeatConfig::default().tts_buffer_secs,
                voice_core::config::VoiceSeatConfig::default().tts_resample_quality,
                voice_core::config::VadConfig::default().pre_roll_ms,
                voice_core::config::AecConfig::default(),
                voice_core::config::VadConfig::default().vad_detection_enabled,
            )
        });

    let (_uuid_again, channel_name) = crate::aec_vad::get_channel_info(session);
    let state = crate::io::CallState::new(
        session,
        uuid.to_string(),
        channel_name.clone(),
        tts_rx,
        speech_tx,
        fade_out_ms,
        vad_cfg,
        min_speech_rms,
        tts_buffer_secs,
        tts_resample_quality,
        pre_roll_ms,
        ai_speaking.clone(),
        paused.clone(),
        aec_cfg,
        realtime_tx,
        vad_detection_enabled,
    );
    // 计数先 +1 再入表:insert 后 kill_channel(FS 媒体线程)即可摘除
    // (-1);若先 insert 后 +1,那次 -1 会被 saturating 吞掉,随后 +1 让
    // 计数永久卡 1(下次 unload 白等 3s)。insert 不会失败,无需回退分支。
    crate::runtime::media_attach();
    crate::io::CALLS.insert(uuid.to_string(), state);

    spawn_call_actor(
        uuid.to_string(),
        channel_name,
        speech_rx,
        tts_tx,
        ai_speaking,
        paused.clone(),
        params,
        realtime_rx,
    );
    Ok(())
}
