//! Tokio runtime for `fswtch_unicast` — delegated to the process-shared
//! `fswtch-rt` dylib.
//!
//! FreeSWITCH dlopens every Rust module as its own cdylib; a `static` inside a
//! cdylib (or inside an rlib statically linked into it) is duplicated per
//! image. The actual runtime therefore lives in `crates/fswtch-rt`, built as a
//! `dylib` (shared library): the first module loaded maps `libfswtch_rt` and
//! every later module reuses the same image, so `ai_agent_seat`,
//! `fswtch_unicast` (and any future module) share ONE tokio runtime and ONE
//! worker pool.
//!
//! Lifecycle: [`start()`] on module load registers this module (refcounted —
//! the runtime is created on first use); [`stop()`] on module shutdown
//! unregisters it (the runtime is shut down only when the LAST user stops, so
//! one module's unload never tears it out from under another). [`spawn()`] /
//! [`block_on()`] work from any FreeSWITCH media thread (no tokio context).

use fswtch::{GENERR, SwitchError, log_error};

const MODULE: &str = "fswtch_unicast";

/// Register this module with the process-shared tokio runtime.
pub fn start() -> fswtch::Result<()> {
    fswtch_rt::start().map_err(|e| {
        log_error(
            MODULE,
            format!("tokio Runtime creation failed: {e} — module load aborted"),
        );
        SwitchError::new(GENERR)
    })
}

pub use fswtch_rt::{block_on, handle, spawn, stop};

/// Install the shared runtime for unit tests (no FreeSWITCH logging needed —
/// `fswtch-rt` logs via `tracing`). Idempotent, like the previous local runtime.
#[cfg(test)]
pub fn start_for_test() {
    let _ = fswtch_rt::start();
}
