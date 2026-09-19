//! Background task scheduler showcase.
//!
//! Demonstrates `fswtch-rs`'s wrapper over FreeSWITCH's `switch_scheduler` engine: implement
//! [`fswtch_rs::TaskHandler`], schedule the handler with [`fswtch_rs::spawn`] backed by a
//! [`fswtch_rs::TaskConfig`], and read the returned [`fswtch_rs::TaskHandle`] id.
//!
//! The handler here increments a `LazyLock`-backed counter, and `run` flips the task into a
//! recurring one via [`fswtch_rs::Task::set_repeat`] so the counter climbs on each tick.
//!
//! Load with `load mod_scheduler_task;` then, from `fs_cli`:
//! - `fswtch_scheduler_spawn`  — schedules a recurring counter task and writes its task id;
//! - `fswtch_scheduler_count`  — writes the current counter value.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, Ordering};

static COUNTER: AtomicU32 = AtomicU32::new(0);

static LAST_TASK_ID: LazyLock<AtomicU32> = LazyLock::new(|| AtomicU32::new(0));

/// A scheduler handler that bumps the shared counter on every firing and reschedules itself
/// every second so the showcase keeps ticking.
struct CounterHandler;

impl fswtch_rs::TaskHandler for CounterHandler {
    fn run(&mut self, task: &mut fswtch_rs::Task) {
        let count = COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
        let id = task.task_id();
        fswtch_rs::log_info(
            "mod_scheduler_task",
            format_args!("scheduler task {id} fired, count={count}"),
        );
        // Reschedule one second out so the counter keeps climbing until the task is cancelled.
        task.set_repeat(1);
    }
}

fswtch_rs::module_exports! {
    module = mod_scheduler_task,
    load = switch_module_load,
    shutdown = Some(switch_module_shutdown),
    runtime = None,
}

fswtch_rs::module_shutdown! {
    fn switch_module_shutdown() {
        // Cancel every pending counter task: a recurring task left scheduled at unload would
        // fire its callback into the dlclose'd cdylib (SEGV). The boxed handler state of a
        // cancelled task is leaked (documented in fswtch-rs's scheduler wrapper) — a small
        // one-time leak instead of a use-after-free. `fswtch_rs::stop()` is deliberately NOT
        // called: the scheduler thread is a FreeSWITCH-core engine other modules may share.
        let cancelled = fswtch_rs::cancel_group("fswtch_scheduler").unwrap_or(0);
        fswtch_rs::log_info(
            "mod_scheduler_task",
            format_args!("cancelled {cancelled} scheduled task(s)"),
        );
        fswtch_rs::SUCCESS
    }
}

fswtch_rs::api_callback! {
    fn spawn_api(_cmd, _session, stream) {
        fswtch_rs::log_info("mod_scheduler_task", "fswtch_scheduler_spawn invoked");
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };

        let outcome: Result<String, String> = (|| {
            // `runtime == 0` fires immediately; `TaskConfig::new` leaks the static C strings once.
            let config = fswtch_rs::TaskConfig::new(0, "rust counter", "fswtch_scheduler")
                .map_err(|e| format!("TaskConfig build failed: {e}"))?;
            let handle = fswtch_rs::spawn(CounterHandler, config)
                .map_err(|e| format!("scheduler spawn failed: {e}"))?;
            let id = handle.id();
            LAST_TASK_ID.store(id, Ordering::Relaxed);
            // Detach the handle so the recurring task is not cancelled when it drops at end of scope.
            std::mem::forget(handle);
            Ok(format!("scheduled counter task id={id}\n"))
        })();

        match outcome {
            Ok(line) => stream.write(&line),
            Err(line) => stream.write(&format!("error: {line}\n")),
        }
    }
}

fswtch_rs::api_callback! {
    fn count_api(_cmd, _session, stream) {
        fswtch_rs::log_info("mod_scheduler_task", "fswtch_scheduler_count invoked");
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };
        let count = COUNTER.load(Ordering::Relaxed);
        let last = LAST_TASK_ID.load(Ordering::Relaxed);
        stream.write(&format!("count={count} last_task_id={last}\n"))
    }
}

fswtch_rs::module_load! {
    fn switch_module_load(module) for "mod_scheduler_task" {
        fswtch_rs::log_info("mod_scheduler_task", "loading module");
        // Ensure the FreeSWITCH scheduler thread is running before we schedule onto it.
        fswtch_rs::start();
        module
            .api(
                "fswtch_scheduler_spawn",
                "schedules a recurring counter task on the FreeSWITCH scheduler",
                "fswtch_scheduler_spawn",
                spawn_api,
            )
            .and_then(|module| {
                module.api(
                    "fswtch_scheduler_count",
                    "prints the scheduler counter task firing count",
                    "fswtch_scheduler_count",
                    count_api,
                )
            })
    }
}
