---
title: "Live media-bug validation needs a bridge with active playback, not sleep"
author: "高庆丰"
date: 2026-12-07
branch: master
cost: { minutes: 50, tokens: 156225 }
id: l-e2899782
scope: repo
status: active
src: agent
touches:
  - CHANGELOG.md
  - Cargo.lock
  - Cargo.toml
  - crates/fswtch-rs-apm/Cargo.toml
  - crates/fswtch-rs-sys/Cargo.toml
  - crates/fswtch-rs/Cargo.toml
  - crates/fswtch-rs-apm/USAGE.md
  - crates/fswtch-rs-apm/examples/mod_apm.rs
  - crates/fswtch-rs-apm/examples/mod_aec3.rs
---

## Decided
- Validate the APM media path with `originate loopback/9196/default &bridge(loopback/9299/default)` where the APM leg plays a tone; this produced `rate=16000 ch=1 frames=286-292` per call.

## Tried and ruled out
- `originate loopback/.../default &park()` plus a B-leg `sleep` or dialplan `sleep`: the media bug attaches and closes but sees `frames=0`; sleep blocks the session media thread, so no read/write callbacks fire.

## Watch out
- The loopback endpoint ignores per-call `absolute_codec_string`/`codec_string`; set `loopback_initial_codec=L16@16000h` as a global in `conf/vars.xml` to get 16 kHz. At the default 8 kHz AEC3 refuses and the module passes through.
- `mod_apm`/`mod_aec3` log the final `media bug closing (rate=... frames=...)`; that line is the fastest way to prove the live media path actually ran.

In the code: crates/fswtch-rs-apm/examples/mod_apm.rs, crates/fswtch-rs-apm/examples/mod_aec3.rs
