---
title: The owner of a call must not hand back a raw copy of it.
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-70ee3b34
scope: repo
status: active
src: init-sessions
touches:
  - crates/fswtch-rs/src/session.rs
  - "crates/fswtch-rs-src/freeswitch/src/include/switch_cpp.h#running"
  - "crates/fswtch-rs/src/session.rs#running"
  - "crates/fswtch-rs/src/channel.rs#uuid"
  - "crates/fswtch-rs/src/session.rs#uuid"
  - "crates/fswtch-rs/src/lib.rs#channel"
  - "crates/fswtch-rs/src/session.rs#channel"
  - "crates/fswtch-rs/src/session.rs#init_read_codec"
  - "crates/fswtch-rs/src/session.rs#init_write_codec"
  - "crates/fswtch-rs/src/session.rs#RequestedSession"
---

## Tried and ruled out
- The first version of the owning wrapper forwarded to the inner copyable handle. Review showed safe code could copy that handle out and launch or hang up the call behind the wrapper's back, causing a use-after-free.
- In the code: Do not add `Deref` or any accessor returning `Session` to `RequestedSession` (`crates/fswtch-rs/src/session.rs`). Use delegated methods (`uuid`, `id`, `channel`, sample-rate/packet-length getters, `init_read_codec`, `init_write_codec`, `set_external_id`, `running`, `started`); `into_session(self)` is the only raw-handle path.

_From past Claude sessions here, Dec 7._
