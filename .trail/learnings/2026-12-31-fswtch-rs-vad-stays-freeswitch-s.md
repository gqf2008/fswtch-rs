---
title: "fswtch_rs::Vad stays FreeSWITCH's switch_vad wrapper; external VAD users take fswtch-rs-vad / fswtch-rs-apm"
author: "高庆丰"
date: 2026-12-31
branch: master
cost: { minutes: 2, tokens: 12341 }
id: l-36eaee4f
scope: repo
status: active
src: agent
touches:
  - crates/fswtch-rs/src/vad.rs
  - crates/fswtch-rs/Cargo.toml
  - README.md
---

## Decided
`fswtch-rs` 0.18.0 is the FreeSWITCH-adaptation crate: `fswtch_rs::Vad` keeps FreeSWITCH's built-in `switch_vad_t` engine always compiled (next to the default `silero` `VadEngine::Silero`), so it always references `switch_vad_*` symbols. That is by design.

External projects that need VAD (outside FreeSWITCH modules) use the standalone crates instead: `fswtch-rs-vad` (Silero / earshot / FireRed, zero FreeSWITCH symbols) and `fswtch-rs-apm` (WebRTC APM). voice-core follows this: it depends only on `fswtch-rs-vad` 0.18.0 and `fswtch-rs-apm`, never on `fswtch-rs`.

## Tried and ruled out
- Feature-gating the FreeSwitch VAD engine out of `fswtch-rs` behind a `switch-vad` feature (first default-on, then default-off): the maintainer rejected it and reverted. 0.18.0 is correct; do not make `switch_vad_*` optional in `fswtch-rs`.
- Releasing it as 0.19.0: branch `feat/switch-vad-feature` (b96ea15, 9522eb2) was deleted locally and on both remotes; never merged, tagged, or published.

## Watch out
- Do not add new `fswtch_rs::Vad` consumers expecting FreeSWITCH-free linking; `fswtch-rs-vad` is the FS-free crate.
- `fswtch-rs-vad` stays independent of `fswtch-rs`; the dependency direction is `fswtch-rs` -> `fswtch-rs-vad` (optional `silero` feature), never the reverse.

In the code: `crates/fswtch-rs/src/vad.rs`, `crates/fswtch-rs/Cargo.toml` (`silero` feature), `crates/fswtch-rs-vad/Cargo.toml`.
