//! Tokio runtime lifecycle — shared source (see `freeswitch/shared/runtime.rs`).
//! Per-module difference: the log tag below.

pub(crate) const LOG_TAG: &str = "ai_agent_seat";

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/runtime.rs"]
mod runtime_impl;

pub use runtime_impl::*;
