---
title: Tearing down a rejected call must follow the same protocol as a normal hangup.
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-d9830fee
scope: repo
status: active
src: init-sessions
touches:
  - "crates/fswtch-rs-src/freeswitch/src/include/switch_core.h#switch_core_session_write_lock"
  - "crates/fswtch-rs-src/freeswitch/src/include/switch_cpp.h#destroy"
  - "crates/fswtch-rs/src/session.rs#destroy"
---

## Decided
- Calling the bare destroy function on a session whose thread may still be running risks use-after-free. The fix copies the library's own shutdown sequence instead.
- In the code: `destroy()` / `Drop` in `session.rs`: `switch_core_session_write_lock`, re-check `running()/started()`, mark the channel `CS_HANGUP`, then destroy. Never call `switch_core_session_destroy` on a running or started session.

_From past Claude sessions here, Dec 7._
