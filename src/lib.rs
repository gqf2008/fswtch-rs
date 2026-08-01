//! ai_agent_seat — FreeSWITCH in-process AI seat (endpoint architecture).
//!
//! Endpoint-architecture port of `mod_voice_seat`. Instead of a dialplan app +
//! media bug, this module registers a `switch_endpoint_interface` named
//! `ai_agent`; dialplan `bridge ai_agent/<num>` creates a B leg whose
//! media is driven by `EndpointIoRoutines` (`read_frame`/`write_frame`/
//! `outgoing_channel`/`kill_channel`) — see `io.rs`. The VAD (`aec_vad/`) and
//! conversation state machine (`CallActor`/`Orchestrator` in the `agent` crate)
//! are reused from `mod_voice_seat` unchanged.
//!
//! `mod_voice_seat` (media-bug + app architecture) is retained alongside this
//! module; the two coexist for A/B comparison.

mod actor;
mod aec_vad;
mod boundary;
mod config;
mod control;
mod event_sub;
// FreeSWITCH `switch_*` symbol stubs for test binaries only — see module doc.
#[cfg(test)]
mod fs_test_stubs;
mod io;
mod latency_api;
mod logging;
mod runtime;

use fswtch::{EndpointIoBuilder, ModuleBuilder, StateHandlerTable};

// mimalloc for multi-threaded workloads (same as mod_voice_seat). NOTE: this
// module MUST be loaded via FS autoload (modules.conf.xml `<load
// module="ai_agent_seat"/>`), NOT a runtime `fs_cli load`. mimalloc
// initializes its thread-local heap lazily per thread; a runtime dlopen leaves
// already-existing session threads without this cdylib's TLS, so the first
// allocation on the originate thread crashes inside `mi_thread_init`
// (NULL+0x18 → SIGSEGV). Loading at FS startup (autoload) registers the TLS
// before session threads are created, matching mod_voice_seat's load timing.
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

// ── Module lifecycle ────────────────────────────────────────────────────────

fn do_module_load(module: ModuleBuilder) -> fswtch::Result<ModuleBuilder> {
    // fswtch's `module_load!` macro has NO panic boundary (unlike the
    // api/app/event/endpoint callback trampolines) — a panic unwinding out of
    // the extern "C" load fn would abort the whole FS process (Rust's
    // implicit extern "C" abort shim). Trap it here and downgrade to a load
    // failure: FS keeps running, the module just isn't loaded.
    match boundary::catch_fs(|| do_module_load_inner(module)) {
        Some(result) => result,
        None => Err(fswtch::SwitchError::new(fswtch::FALSE)),
    }
}

fn do_module_load_inner(module: ModuleBuilder) -> fswtch::Result<ModuleBuilder> {
    // Load may fail mid-way (e.g. endpoint/api registration errors). Since
    // FreeSWITCH does NOT call `switch_module_shutdown` when a module load
    // returns failure, any resource started before the failing step would
    // leak: the tokio runtime threads, the latency metrics task and the
    // event binder. Run the body in a closure and roll those back on error.
    let result = (|| -> fswtch::Result<ModuleBuilder> {
        fswtch::log_info(
            "ai_agent_seat",
            "loading module v0.1.0 (endpoint architecture)",
        );

        // tracing→fswtch subscriber FIRST so actor-crate tracing::info! lands in
        // freeswitch.log. Without this the whole pipeline is invisible.
        logging::install();

        // Load the AI Config BEFORE starting the runtime + registering the
        // endpoint, so a fast inbound call can't race a pending load. Schema errors
        // fall back to Config::default(); missing ASR/TTS endpoints abort module
        // load (require_endpoints).
        config::load()?;

        // Start the tokio runtime BEFORE registering the endpoint, so a fast
        // inbound call can't race a still-pending runtime (kameo actors spawn on
        // this runtime).
        runtime::start()?;

        // Spawn the global latency metrics background task (single-writer, no
        // locks on the write path; ESL reads use a cached RwLock snapshot) +
        // register the ESL API command for querying it.
        // Use spawn_on(handle) because we're on the FS module-load thread, NOT
        // inside a tokio runtime context (tokio::spawn would panic).
        let rt_handle =
            runtime::handle().expect("runtime must be started before spawning metrics task");
        let metrics_handle = agent::global_latency::GlobalMetricsHandle::spawn_on(rt_handle);
        agent::global_latency::init(metrics_handle);

        // Subscribe to external CUSTOM ai_agent::command events (control
        // plane / fs_cli / ESL dispatch hangup/send_dtmf to a call by uuid).
        // After runtime start so a fast event can't race a pending runtime.
        event_sub::bind();

        // Build the I/O routines table from the trait impl (fswtch supplies the
        // extern "C" trampolines, each wrapped in catch_unwind so a Rust panic
        // degrades to a logged error instead of crashing FreeSWITCH), and an
        // all-NULL state-handler table (required non-null by switch_core_session_run;
        // NULL on_* entries are treated as no-op success).
        let io = EndpointIoBuilder::build::<io::AiAgent>()?;
        let state_handler = StateHandlerTable::new_null();

        // Register the endpoint interface. Inbound calls bridge to
        // `ai_agent/<number>`; FreeSWITCH routes the call's media through
        // the I/O callbacks in io.rs.
        let module = module.endpoint("ai_agent", io, state_handler)?;

        // Register the ESL API command for querying latency stats.
        // Usage: fs_cli -x "ai_agent_latency_stats"
        let module = module.api(
            "ai_agent_latency_stats",
            "Query 7781 latency stats (min/max/avg)",
            "ai_agent_latency_stats",
            latency_api::LATENCY_STATS_API,
        )?;

        fswtch::log_info("ai_agent_seat", "module loaded (endpoint: ai_agent)");
        Ok(module)
    })();

    if result.is_err() {
        // Roll back what the body started: unbind the event subscriber and
        // stop the runtime (dropping the metrics task with it). Safe to run
        // even when a step above never ran (both are idempotent no-ops on an
        // unbound/stopped state).
        let _ = boundary::catch_fs(event_sub::unbind);
        let _ = boundary::catch_fs(runtime::stop);
    }
    result
}

fswtch::module_load! {
    fn switch_module_load(module) for "ai_agent_seat" {
        do_module_load(module)
    }
}

fswtch::module_exports! {
    module = ai_agent_seat,
    load = switch_module_load,
    shutdown = Some(switch_module_shutdown),
    runtime = None,
}

fswtch::module_shutdown! {
    fn switch_module_shutdown() {
        // Order is critical: refuse-new-legs → unbind → hangup → clear calls →
        // drain actors → stop. Each step is wrapped in the panic boundary
        // individually, so a panicking early step must not skip the later ones
        // (skipping hangup would leave live endpoint callbacks calling into
        // unmapped code after dlclose). The `module_shutdown!` trampoline adds
        // an outer catch_unwind as a last resort — a panic escaping the whole
        // body can never unwind across the extern "C" boundary into FS.
        // 0. Refuse new legs FIRST: a bridge racing the unload must not create a
        //    CallState whose media callbacks outlive the dlclose'd cdylib.
        io::SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::Relaxed);
        // 1. Unbind SECOND: after this no new `ai_agent::command` events can
        //    arrive, so no new HangupCall/SendDtmf can be enqueued mid-drain.
        let _ = boundary::catch_fs(event_sub::unbind);
        // 2. Force-hangup every active ai_agent_seat channel so FS detaches
        //    endpoint callbacks (kill_channel runs on the FS media thread) BEFORE
        //    the cdylib is unmapped. Without this, a live read_frame/write_frame
        //    callback would call into unmapped code → process crash.
        let _ = boundary::catch_fs(runtime::hangup_active_calls);
        // 3. Clear per-call state BEFORE the runtime drops. Dropping CallState
        //    closes tts_rx + speech_tx → the CallActor's drain_speech_events task
        //    exits cleanly, and any in-flight TTS WS Shutdown runs while the
        //    runtime still lives. By now most channels are already hung up
        //    (step 2), so this is mostly cleanup for any stragglers.
        let _ = boundary::catch_fs(|| io::CALLS.clear());
        // 4. Drain every live CallActor gracefully so on_stop runs (fires the
        //    end-of-call transcript, aborts the speech-drain task) BEFORE the
        //    runtime is dropped — otherwise Runtime::drop hard-aborts kameo
        //    lifecycle tasks and on_stop is skipped, losing transcripts.
        let _ = boundary::catch_fs(|| runtime::drain_actors(std::time::Duration::from_secs(5)));
        // 5. Unregister from the shared runtime (refcounted). If this was the
        //    last user, the runtime is shut down here; any actor that didn't
        //    finish on_stop in the drain window is hard-aborted then.
        let _ = boundary::catch_fs(runtime::stop);
        fswtch::log_info("ai_agent_seat", "module unloaded (shared runtime refcount decremented)");
        fswtch::SUCCESS
    }
}
