---
title: MSRV is 1.95 now that earshot 2.0 is the default VAD
author: "高庆丰"
date: 2026-12-07
branch: master
cost: { minutes: 109, tokens: 571095 }
id: l-41f62c1e
scope: repo
status: active
replaces: l-89f7aa06
src: agent
touches:
  - ".github/workflows/ci.yml"
  - CHANGELOG.md
  - CLAUDE.md
  - Cargo.lock
  - Cargo.toml
  - README.md
  - crates/fswtch-rs-apm/Cargo.toml
  - crates/fswtch-rs-sys/Cargo.toml
  - crates/fswtch-rs/Cargo.toml
  - crates/fswtch-rs/src/vad.rs
---

## Decided
The declared MSRV is now 1.95 because the default `earshot` feature depends on earshot 2.0, which requires Rust 1.95. The earlier 1.88 figure (driven by edition-2024 let-chains) is superseded; do not revert `rust-version` to 1.88.

In the code:
- crates/fswtch-rs/Cargo.toml: rust-version = "1.95"
- .github/workflows/ci.yml: MSRV job uses dtolnay/rust-toolchain@1.95.0
