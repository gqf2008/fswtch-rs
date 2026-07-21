//! ESL latency-stats API command — shared source (see `freeswitch/shared/latency_api.rs`).
//! The command name (`ai_agent_latency_stats`) is supplied at registration in `lib.rs`;
//! the per-module difference here is the stats header label.

pub(crate) const STATS_LABEL: &str = "Global latency stats:";

#[path = "/Users/sqb/Documents/GitHub/vox-seat/freeswitch/shared/latency_api.rs"]
mod latency_api_impl;

pub(crate) use latency_api_impl::LATENCY_STATS_API;
