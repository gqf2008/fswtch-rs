---
title: "Passing a call to the phone system consumes it, so callers cannot reuse it."
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-5c208637
scope: repo
status: active
src: init-sessions
touches:
  - "crates/fswtch-rs/src/endpoint.rs#refused"
  - "crates/fswtch-rs/src/session.rs#RequestedSession"
---

## Decided
- The handover result used to accept a copied session, so safe code could keep a second reference. Making the method take the owner and hiding the result's fields turns misuse into a compile error.
- In the code: `OutgoingResult::success(requested)` consumes the `RequestedSession`; its fields are private. Non-success results use `refused()` / `refused_with(cause)`. `success(*requested)` and `success(requested.clone())` are now compile errors.

_From past Claude sessions here, Dec 7._
