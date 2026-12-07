---
title: C bindings silently break when the binding tool lags the installed C library
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-158c1ce1
scope: repo
status: active
src: init-review
touches:
  - crates/fswtch-rs-sys/Cargo.toml
  - crates/fswtch-rs-apm-sys/Cargo.toml
---

## Watch out
- On Windows, an older binding generator paired with libclang 22 emitted 65 of 209 structs as opaque placeholders, which surfaced as 180 unrelated-looking compile errors and cost a full debugging round.
- In the code: Keep bindgen at 0.72 in `crates/fswtch-rs-sys/Cargo.toml` and `crates/fswtch-rs-apm-sys/Cargo.toml` (they were `fswtch-sys` / `fswtch-apm-sys` when this was fixed). If struct fields vanish or generated code shows `pub _address: u8`, the bindgen/libclang pair is suspect; validate with `cargo check -p fswtch-rs --locked` on a machine with libclang 22.

_From PR #3 here, Sep 19._
