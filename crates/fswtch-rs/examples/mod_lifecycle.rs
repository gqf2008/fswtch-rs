use std::sync::atomic::{AtomicUsize, Ordering};

use fswtch_rs::SUCCESS;

static LOADS: AtomicUsize = AtomicUsize::new(0);
static RUNTIME_TICKS: AtomicUsize = AtomicUsize::new(0);
static SHUTDOWNS: AtomicUsize = AtomicUsize::new(0);

fswtch_rs::module_exports! {
    module = mod_lifecycle,
    load = switch_module_load,
    shutdown = Some(switch_module_shutdown),
    runtime = Some(switch_module_runtime),
}

fswtch_rs::api_callback! {
    fn stats_api(_cmd, _session, stream) {
        fswtch_rs::log_info("mod_lifecycle", "fswtch_lifecycle_stats invoked");
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };
        stream.write(
            &format!(
                "loads={} runtime_ticks={} shutdowns={}\n",
                LOADS.load(Ordering::Relaxed),
                RUNTIME_TICKS.load(Ordering::Relaxed),
                SHUTDOWNS.load(Ordering::Relaxed)
            ),
        )
    }
}

fswtch_rs::module_load! {
    fn switch_module_load(module) for "mod_lifecycle" {
        fswtch_rs::log_info("mod_lifecycle", "loading module");
        LOADS.fetch_add(1, Ordering::Relaxed);
        module.api(
            "fswtch_lifecycle_stats",
            "prints module lifecycle counters",
            "fswtch_lifecycle_stats",
            stats_api,
        )
    }
}

// FreeSWITCH invokes runtime callbacks through the module function-table ABI.
// `module_runtime!` generates the `extern "C" fn` trampoline (returning `fswtch_rs::Status`,
// repr-transparent over `switch_status_t`) and wraps the body in catch_unwind — module
// authors write a plain `-> fswtch_rs::Status` body and never touch `sys`.
fswtch_rs::module_runtime! {
    fn switch_module_runtime() {
        RUNTIME_TICKS.fetch_add(1, Ordering::Relaxed);
        fswtch_rs::log_info("mod_lifecycle", "runtime tick");
        SUCCESS
    }
}

// FreeSWITCH invokes shutdown callbacks through the module function-table ABI.
// `module_shutdown!` generates the trampoline with the same panic isolation.
fswtch_rs::module_shutdown! {
    fn switch_module_shutdown() {
        SHUTDOWNS.fetch_add(1, Ordering::Relaxed);
        fswtch_rs::log_info("mod_lifecycle", "shutdown callback invoked");
        SUCCESS
    }
}
