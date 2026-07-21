//! Bridge `tracing` events into the FreeSWITCH log via `fswtch::log_*`. Shared
//! source: see `freeswitch/shared/logging.rs` — compiled into both modules via
//! `#[path]`; the only per-module difference is the log tag below.

pub(crate) const LOG_TAG: &str = "ai_agent_seat";

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/logging.rs"]
mod logging_impl;

pub use logging_impl::*;
