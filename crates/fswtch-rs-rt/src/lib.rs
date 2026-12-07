//! Process-shared tokio runtime for FreeSWITCH Rust modules.
//!
//! FreeSWITCH dlopens each Rust module as its own cdylib. A `static` compiled
//! into a cdylib — or into an `rlib` statically linked into one — is duplicated
//! per image, so every module would otherwise end up with its own tokio runtime
//! and its own worker pool. This crate is built as a **`dylib`** (a shared
//! library): its `static RUNTIME` lives in exactly one process-wide image. The
//! first module dlopened maps `libfswtch_rt`; every later module reuses the same
//! mapping, so all modules share ONE runtime and ONE worker pool.
//!
//! Lifecycle: each module calls [`start()`] once at module load and [`stop()`]
//! once at module shutdown. [`start()`] is reference-counted — the runtime is
//! created on the first call and later calls only bump the counter. [`stop()`]
//! decrements the counter and actually shuts the runtime down (bounded
//! `shutdown_timeout`) only when the last user stops, so one module's unload can
//! never tear the runtime out from under another module.
//!
//! [`spawn()`] / [`block_on()`] / [`handle()`] are the cross-thread entry points
//! (FreeSWITCH media threads have no tokio context).
//!
//! # Deployment
//!
//! The module cdylibs are `dlopen`ed by FreeSWITCH, so the dynamic linker must
//! be able to resolve the dylib (`libfswtch_rs_rt`) at load time: deploy it next
//! to the module `.so` files (or into the FreeSWITCH library dir) and make it
//! findable via rpath / `DYLD_LIBRARY_PATH` (macOS) or `LD_LIBRARY_PATH` /
//! rpath (Linux). Cargo does **not** embed an rpath by default (`rpath` profile
//! setting is false), so a deployed module needs the loader path set explicitly.

use std::io;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::runtime::Runtime;

/// Grace period for the shared runtime to shut down once the last user stops.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Number of modules currently using the runtime ([`start()`] +1, [`stop()`]
/// -1). The runtime is torn down when this drops to 0.
static USERS: AtomicUsize = AtomicUsize::new(0);

/// The shared runtime. Created on the first [`start()`]; taken out and shut
/// down when the user count reaches zero.
static RUNTIME: Mutex<Option<Runtime>> = Mutex::new(None);

/// Register one user and ensure the shared runtime is running.
///
/// Builds a multi-threaded runtime on first use (worker threads spawn eagerly;
/// no driver thread or `block_on` required); later calls only bump the
/// reference count. Returns the tokio build error on first-use failure.
pub fn start() -> io::Result<()> {
    let mut guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    if guard.is_none() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("fswtch-rt")
            .build()?;
        tracing::info!("fswtch_rt: shared tokio runtime started (multi-thread)");
        *guard = Some(rt);
    }
    // The refcount bump must happen UNDER the runtime lock: it is what serializes start()
    // against the refcount-check + take() in stop(). A fetch_add after dropping the guard could
    // interleave with another module's stop() teardown and leave USERS > 0 with RUNTIME = None —
    // that module's spawn()/block_on() would then fail "not started" forever.
    USERS.fetch_add(1, Ordering::SeqCst);
    Ok(())
}

/// Unregister one user. Shuts the runtime down with a bounded
/// `shutdown_timeout` only when the **last** user stops; otherwise it is a
/// no-op that keeps the runtime alive for the remaining modules.
// `try_update` (the 1.99 rename of `fetch_update`) would raise this crate's
// effective MSRV; keep the deprecated name until the workspace MSRV moves.
#[allow(deprecated)]
pub fn stop() {
    // Decrement and decide under the same lock start() mutates, so a concurrent start() cannot
    // slip between the refcount check and the take() (see start()).
    let mut guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let prev = USERS
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
            Some(n.saturating_sub(1))
        })
        .unwrap_or(0);
    match prev {
        0 => {
            tracing::warn!("fswtch_rt: stop() called but the runtime has no users");
        }
        1 => {
            // This was the last user: tear the runtime down. The lock is dropped BEFORE
            // shutdown_timeout blocks (up to SHUTDOWN_TIMEOUT) so concurrent spawn()/block_on()
            // callers fail fast on the empty slot instead of piling up behind the shutdown.
            let taken = guard.take();
            drop(guard);
            match taken {
                Some(rt) => {
                    rt.shutdown_timeout(SHUTDOWN_TIMEOUT);
                    tracing::info!("fswtch_rt: shared tokio runtime stopped");
                }
                None => tracing::warn!("fswtch_rt: stop() found no runtime to shut down"),
            }
        }
        _ => {
            // Other modules still use the runtime; keep it alive.
        }
    }
}

/// Clone the runtime handle (e.g. for `spawn_on`-style APIs that take a
/// `tokio::runtime::Handle`). `None` if the runtime hasn't been started.
pub fn handle() -> Option<tokio::runtime::Handle> {
    let guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    guard.as_ref().map(|rt| rt.handle().clone())
}

/// Spawn a future on the shared runtime from an arbitrary (non-tokio) thread —
/// the use case is a FreeSWITCH media/app thread creating a per-call task. The
/// future runs on the runtime's worker pool, never on the calling thread.
/// Returns `None` (with a log) if the runtime isn't up yet.
pub fn spawn<F>(future: F) -> Option<tokio::task::JoinHandle<F::Output>>
where
    F: std::future::Future + Send + 'static,
    F::Output: Send + 'static,
{
    let guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let Some(rt) = guard.as_ref() else {
        tracing::error!("fswtch_rt: spawn() called before start()");
        return None;
    };
    Some(rt.spawn(future))
}

/// Drive a future to completion on the shared runtime, blocking the calling
/// thread. Legal from any thread that is not itself inside a runtime; all
/// FreeSWITCH callback threads qualify. The slot lock is held across the call
/// so a concurrent [`stop()`] cannot tear the runtime down mid-flight (the
/// future must therefore not call back into this crate — that would deadlock).
pub fn block_on<F: std::future::Future>(future: F) -> Option<F::Output> {
    let guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let Some(rt) = guard.as_ref() else {
        tracing::error!("fswtch_rt: block_on() called before start()");
        return None;
    };
    Some(rt.block_on(future))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Refcount lifecycle + spawn/handle/block_on. A single test on purpose:
    /// the counters are process-global, so parallel tests would race.
    #[test]
    fn shared_runtime_lifecycle() {
        assert_eq!(USERS.load(Ordering::SeqCst), 0);

        // First start creates the runtime.
        start().expect("first start builds the runtime");
        assert_eq!(USERS.load(Ordering::SeqCst), 1);
        assert!(RUNTIME.lock().unwrap().is_some());

        // A second user reuses it, only bumps the refcount.
        start().expect("second start reuses the runtime");
        assert_eq!(USERS.load(Ordering::SeqCst), 2);

        // spawn/handle/block_on work from a non-tokio thread.
        let _h = handle().expect("handle after start");
        let join = spawn(async { 42 }).expect("spawn after start");
        assert_eq!(
            block_on(join)
                .expect("block_on needs a started runtime")
                .expect("task failed"),
            42
        );

        // One user leaves: runtime stays up.
        stop();
        assert_eq!(USERS.load(Ordering::SeqCst), 1);
        assert!(RUNTIME.lock().unwrap().is_some());

        // Last user leaves: runtime is shut down.
        stop();
        assert_eq!(USERS.load(Ordering::SeqCst), 0);
        assert!(RUNTIME.lock().unwrap().is_none());

        // stop() beyond start() is a logged no-op, never underflows.
        stop();
        assert_eq!(USERS.load(Ordering::SeqCst), 0);
    }
}
