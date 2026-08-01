//! Tokio runtime lifecycle for `ai_agent_seat`.
//!
//! The tokio `Runtime` itself does NOT live here anymore: it is owned by the
//! process-shared [`fswtch_rt`] dylib (see `crates/fswtch-rt`). Every Rust
//! module loaded into the same FreeSWITCH process (today: `ai_agent_seat` and
//! `fswtch_unicast`) shares ONE runtime and ONE worker pool through it; this
//! module only registers/unregisters with it (`start`/`stop`, reference-counted
//! inside `fswtch_rt`) and provides the spawn entry points.
//!
//! Per-module state stays here and is deliberately NOT shared:
//! - the live media-callback counter (`ACTIVE_MEDIA`) — each module waits for
//!   its own detach callbacks on unload;
//! - the shutdown helpers [`drain_actors`] / [`hangup_active_calls`].
//!
//! (Replaces the previous `#[path]` include of vox-seat's
//! `freeswitch/shared/runtime.rs`, which was shared *source* but compiled a
//! separate `static RUNTIME` into every cdylib that included it.)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

pub(crate) const LOG_TAG: &str = "ai_agent_seat";

// ── Process-shared runtime (fswtch-rt dylib) ─────────────────────────────────
//
// Production builds delegate `start`/`stop`/`handle`/`spawn` to the
// process-shared `fswtch-rt` dylib. **Test builds do NOT**: linking a Rust
// dylib (which pulls a dynamically-linked `libstd-*.dylib`) into an
// *executable* that uses mimalloc as its global allocator aborts at startup on
// macOS (`malloc: pointer being freed was not allocated`). Production is
// unaffected — the module is a cdylib dlopened by FreeSWITCH (verified: a
// mimalloc cdylib dlopened by a C host loads `libfswtch_rt` and shares the
// runtime fine). So `#[cfg(test)]` swaps in a local throwaway runtime and the
// linker drops the dylib (unreferenced dylibs are omitted), keeping the test
// binary allocator-safe.

#[cfg(not(test))]
mod shared_runtime {
    use super::LOG_TAG;

    /// Register this module with the process-shared tokio runtime. The runtime
    /// is created on first use; later modules only bump the reference count.
    pub fn start() -> fswtch::Result<()> {
        fswtch_rt::start().map_err(|e| {
            fswtch::log_error(
                LOG_TAG,
                format!("tokio runtime build failed: {e} — module load aborted"),
            );
            fswtch::SwitchError::new(fswtch::GENERR)
        })
    }

    /// Unregister this module from the shared runtime. `fswtch_rt` shuts the
    /// runtime down only when the last user stops.
    pub use fswtch_rt::stop;

    /// Clone the shared runtime handle (e.g. to spawn the global metrics task
    /// with `spawn_on` from the non-tokio module-load thread).
    pub use fswtch_rt::handle;

    /// Spawn a future on the shared runtime from an arbitrary (non-tokio)
    /// thread. Returns immediately; the future runs on the runtime's pool.
    pub fn spawn<F>(future: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let _ = fswtch_rt::spawn(future);
    }
}

/// Test-only local runtime — mirrors the production API so the test binary
/// compiles identically without referencing (and thus linking) `fswtch-rt`.
#[cfg(test)]
mod shared_runtime {
    use std::sync::Mutex;

    use super::LOG_TAG;

    static RUNTIME: Mutex<Option<tokio::runtime::Runtime>> = Mutex::new(None);

    pub fn start() -> fswtch::Result<()> {
        let mut guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_none() {
            let rt = tokio::runtime::Runtime::new().map_err(|e| {
                fswtch::log_error(LOG_TAG, format!("test tokio runtime build failed: {e}"));
                fswtch::SwitchError::new(fswtch::GENERR)
            })?;
            *guard = Some(rt);
        }
        Ok(())
    }

    pub fn stop() {
        let taken = RUNTIME.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(rt) = taken {
            rt.shutdown_timeout(std::time::Duration::from_secs(5));
        }
    }

    pub fn handle() -> Option<tokio::runtime::Handle> {
        let guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        guard.as_ref().map(|rt| rt.handle().clone())
    }

    pub fn spawn<F>(future: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        match guard.as_ref() {
            Some(rt) => {
                drop(rt.spawn(future));
            }
            None => fswtch::log_error(
                LOG_TAG,
                "spawn() called before runtime start (test runtime)",
            ),
        }
    }
}

pub use shared_runtime::{handle, spawn, start, stop};

// ── Per-module state (NOT shared) ────────────────────────────────────────────

/// 存活的媒体回调数:endpoint `CallState` 入表时 +1([`media_attach`]),
/// `kill_channel` 摘除时 -1([`media_detach`])。`hangup_active_calls` 轮询它
/// 归零,代替固定的 sleep——确认 FS 媒体线程真的跑完了 detach 回调才继续
/// unload,否则回调会撞 unmapped code 崩掉整个进程。
///
/// 与 `fswtch-rt` 的共享 runtime 不同,这个计数必须每个模块各有一份:每个
/// 模块只等自己的媒体回调。
static ACTIVE_MEDIA: AtomicUsize = AtomicUsize::new(0);

/// 登记一个新的媒体回调挂载点(+1)。attach 成功后调用。
pub fn media_attach() {
    ACTIVE_MEDIA.fetch_add(1, Ordering::SeqCst);
}

/// 登记一个媒体回调摘除(-1)。`kill_channel` 里调用。
/// saturating:异常路径上的重复 detach 不会把计数打成下溢。
pub fn media_detach() {
    let _ = ACTIVE_MEDIA.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
        Some(n.saturating_sub(1))
    });
}

/// 当前存活的媒体回调数(诊断 + 测试用)。
pub fn active_media_count() -> usize {
    ACTIVE_MEDIA.load(Ordering::SeqCst)
}

/// 轮询等待媒体回调清零(50ms 间隔),超时返回 false。回调真清零立即返回
/// (正常远快于固定 sleep),高负载下也能等够;上限有界,绝不死等。
async fn wait_media_detached(timeout: Duration) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    while ACTIVE_MEDIA.load(Ordering::SeqCst) > 0 {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    true
}

/// Drain every active CallActor gracefully BEFORE the shared runtime stops, so
/// `on_stop` runs (fires the end-of-call transcript, aborts the speech-drain
/// task, resets the orchestrator) instead of being skipped by the runtime's
/// forced shutdown.
///
/// Runs the drain coordination on a dedicated one-shot `current_thread` runtime
/// built on the FS unload thread (which is not a tokio worker, so this is
/// sound). The actors' lifecycle tasks keep running on the SHARED runtime
/// (still alive — we haven't unregistered yet), so `on_stop` + its spawned work
/// actually schedule. Bounded by `deadline`; per-actor timeout so one stuck
/// actor doesn't starve the rest. Channels are NOT force-hung-up here (FS tears
/// them down on its own media thread).
pub fn drain_actors(deadline: Duration) {
    let live = agent::registry::drain_all();
    if live.is_empty() {
        return;
    }
    fswtch::log_info(
        LOG_TAG,
        format!("shutdown drain: {} live CallActor(s)", live.len()),
    );

    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            fswtch::log_warning(
                LOG_TAG,
                format!("drain runtime build failed: {e} — skipping drain"),
            );
            return;
        }
    };

    rt.block_on(async move {
        let overall = tokio::time::timeout(deadline, async {
            // Send Shutdown to each + await its on_stop, concurrently. A
            // per-actor timeout caps the worst case so a stuck actor doesn't
            // eat the whole aggregate budget; the aggregate `deadline` caps
            // the unload-thread park.
            let mut joins = Vec::new();
            for addr in &live {
                let addr = addr.clone();
                joins.push(tokio::spawn(async move {
                    // tell(Shutdown).await enqueues the message (a normal
                    // mailbox message processed after current ones). The
                    // Shutdown handler calls cleanup_media + ctx.stop.
                    // NOTE: wait_for_shutdown resolves when the actor's
                    // mailbox CLOSES (actor loop exited) — it does NOT wait
                    // for on_stop to finish. The per-actor 3s timeout below
                    // is the real bound; on_stop keeps running on the shared
                    // runtime past a mailbox-close wakeup.
                    let _ = addr.tell(agent::Shutdown).await;
                    let _ = tokio::time::timeout(Duration::from_secs(3), addr.wait_for_shutdown())
                        .await;
                }));
            }
            for j in joins {
                let _ = j.await;
            }
        })
        .await;

        if overall.is_err() {
            fswtch::log_warning(
                LOG_TAG,
                format!(
                    "shutdown drain: aggregate deadline {:?} exceeded — some                      on_stop hooks did not complete; if this module is the last                      runtime user those transcripts are lost",
                    deadline
                ),
            );
        }
    });
    drop(rt);
}

/// Force-hangup every active channel BEFORE draining actors, so FS detaches the
/// per-call callbacks (`kill_channel`, on the FS media thread) BEFORE the
/// module's cdylib is unmapped. Without this, a live callback would call into
/// unmapped code → process crash on `mod unload` with active calls.
///
/// Calls `FswtchControl::hangup` (synchronous FS API) for each registered UUID,
/// then waits for the media-callback counter (`ACTIVE_MEDIA`, bumped at attach /
/// decremented in `kill_channel`) to drain to zero — the real signal that FS
/// media threads ran the detach callbacks. Bounded at 3s: on timeout we log and
/// continue (the unload must stay bounded).
pub fn hangup_active_calls() {
    use agent::control::CallControl;

    let uuids = agent::registry::active_uuids();
    if uuids.is_empty() && active_media_count() == 0 {
        return;
    }
    if !uuids.is_empty() {
        fswtch::log_info(
            LOG_TAG,
            format!(
                "shutdown: hanging up {} active call(s) before drain",
                uuids.len()
            ),
        );
    }

    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            fswtch::log_warning(
                LOG_TAG,
                format!("hangup runtime build failed: {e} — skipping force-hangup"),
            );
            return;
        }
    };

    let control = crate::control::FswtchControl;
    rt.block_on(async {
        for uuid in &uuids {
            if let Err(e) = control.hangup(uuid).await {
                tracing::debug!("shutdown hangup {} failed (already gone?): {}", uuid, e);
            }
        }
        // 等 FS 媒体线程跑完 detach 回调(kill_channel → media_detach):
        // 清零即返回;上限 3s 兜底,超时告警后继续。
        const MEDIA_DETACH_TIMEOUT: Duration = Duration::from_secs(3);
        if !wait_media_detached(MEDIA_DETACH_TIMEOUT).await {
            fswtch::log_warning(
                LOG_TAG,
                format!(
                    "shutdown: {} media callback(s) still attached after {:?} —                      continuing unload anyway",
                    active_media_count(),
                    MEDIA_DETACH_TIMEOUT
                ),
            );
        }
    });
    drop(rt);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 串行覆盖计数 + 等待逻辑(计数是进程级 static,不能拆成并行用例)。
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn media_detach_counter_and_wait() {
        // attach/detach 平衡 + 重复 detach 不下溢。
        media_attach();
        media_attach();
        assert_eq!(active_media_count(), 2);
        media_detach();
        media_detach();
        assert_eq!(active_media_count(), 0);
        media_detach();
        assert_eq!(active_media_count(), 0);

        // 已清零:立即返回 true。
        assert!(wait_media_detached(Duration::from_millis(200)).await);

        // 卡住的回调:等到超时返回 false。
        media_attach();
        let started = std::time::Instant::now();
        assert!(!wait_media_detached(Duration::from_millis(150)).await);
        assert!(started.elapsed() >= Duration::from_millis(150));

        // 等待期间 detach:被唤醒并返回 true(远早于超时)。
        tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(60)).await;
            media_detach();
        });
        assert!(wait_media_detached(Duration::from_secs(2)).await);
        assert_eq!(active_media_count(), 0);
    }
}
