//! `FswtchControl` (in-process `CallControl`) — shared source.
//!
//! The substantive logic lives in `freeswitch/shared/control.rs` and is
//! compiled into `ai_agent_seat` (and `mod_voice_seat`) from that one
//! source via `#[path]`, so the two modules' control planes can't drift apart.

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/control.rs"]
mod control_impl;

pub use control_impl::FswtchControl;
