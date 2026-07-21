//! AI seat configuration — shared source (see `freeswitch/shared/config.rs`).
//! Per-module differences: the log tag + FS config name below.

pub(crate) const LOG_TAG: &str = "ai_agent_seat";
pub(crate) const CONF_NAME: &str = "ai_agent_seat.conf";

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/config.rs"]
mod config_impl;

pub use config_impl::*;
