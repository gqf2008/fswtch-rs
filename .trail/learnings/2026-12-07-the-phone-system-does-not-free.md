---
title: The phone system does not free a rejected call; our code must.
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-eda514bf
scope: repo
status: active
src: init-sessions
touches:
  - crates/fswtch-rs/src/endpoint.rs
  - "crates/fswtch-rs-src/freeswitch/src/include/switch_cpp.h#destroy"
  - "crates/fswtch-rs/src/session.rs#destroy"
  - "crates/fswtch-rs/examples/mod_endpoint_skeleton.rs#outgoing_channel"
  - "crates/fswtch-rs/src/endpoint.rs#outgoing_channel"
  - "crates/fswtch-rs/src/endpoint.rs#outgoing_channel~2"
  - "crates/fswtch-rs/src/endpoint.rs#request_session"
---

## Watch out
- A refused incoming channel was never destroyed. The C library reports the failure but leaves the requested session and its memory pool allocated, so every rejection leaked memory.
- In the code: `request_session()` in `crates/fswtch-rs/src/endpoint.rs` returns `Option<RequestedSession>`. On every refusal path call `destroy()` or drop it; hand over only via `OutgoingResult::success(requested)`. FreeSWITCH's `outgoing_channel` failure path does not free `*new_session`.

_From past Claude sessions here, Dec 7._
