//! The single FS-thread → Rust panic boundary (design §6.4). Shared source:
//! see `freeswitch/shared/boundary.rs` — compiled into both modules via
//! `#[path]`; the only per-module difference is the log tag below.

pub(crate) const LOG_TAG: &str = "ai_agent_seat";

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/boundary.rs"]
mod boundary_impl;

pub use boundary_impl::*;
