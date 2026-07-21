//! FS event subscription — shared source (see `freeswitch/shared/event_sub.rs`).
//! Per-module differences: the log tag + command subclass below.

pub(crate) const LOG_TAG: &str = "ai_agent_seat";
pub(crate) const COMMAND_SUBCLASS: &str = "ai_agent::command";

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/event_sub.rs"]
mod event_sub_impl;

pub use event_sub_impl::*;
