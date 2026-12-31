---
title: Alternate VAD engines stay available behind Cargo features instead of being deleted
author: "高庆丰"
date: 2026-12-31
branch: master
cost: { minutes: 71, tokens: 1449941 }
id: l-74cef320
scope: repo
status: active
src: agent
touches:
  - crates/fswtch-rs-vad/Cargo.toml
  - crates/fswtch-rs-vad/src/lib.rs
  - crates/fswtch-rs/Cargo.toml
  - crates/fswtch-rs/src/vad.rs
  - ".github/workflows/release.yml"
---

## Decided
VAD engines are split by FreeSWITCH coupling. Every pure-Rust engine (Silero, earshot, FireRed) lives in `fswtch-rs-vad` behind its own Cargo feature, all sharing `VadEvent` / `SpeechClip` / `VadParams` and the endpoint state machine. earshot moved there from `fswtch_rs::Vad`.

`fswtch_rs::Vad` keeps exactly two engines: FreeSwitch and `VadEngine::Silero(Arc<SileroModel>)` behind the default `silero` feature. Swapping the default runtime does not delete the previous engine; existing FireRed consumers opt in with `features = ["firered"]` and keep their code.

The Silero model is a shared `Arc<SileroModel>`: load the ONNX once, one session per call, run them concurrently. Each session owns its own state; the weights are only read.

Each engine has its own frame-count default: `VadParams::default()` keeps the legacy 25 ms FireRed values, `silero_default()` and `earshot_default()` are tuned per engine.

## Tried and ruled out
- Deleting FireRedVad and replacing it with Silero: the maintainer asked for feature gating instead.
- A FreeSwitch engine inside `fswtch-rs-vad`: that crate's value is having zero FreeSWITCH symbols.
- `VadEngine::Silero { model_path }`, or a model path from an environment variable: every session would reload the model.

## Watch out
- `fswtch-rs` now depends on `fswtch-rs-vad`, so publish `fswtch-rs-vad` first.
- `VadEngine` is no longer `Copy` because it holds the shared model handle.
- In `fswtch_rs::Vad`, `set_param("voice_ms" | "silence_ms")` counts 32 ms Silero chunks, and input that is not 16 kHz still goes through FreeSWITCH's resampler, so that path needs a live FreeSWITCH.
- Do not intra-doc-link feature-gated items unconditionally; plain backticks in cross-feature docs.
- A consumer that builds its detector per call reloads the FireRed model every call unless it caches `FireRedModel` by path.

In the code: `crates/fswtch-rs-vad/Cargo.toml` (features `silero`, `earshot`, `firered`, `metal`); `crates/fswtch-rs-vad/src/lib.rs` (engine wiring); `crates/fswtch-rs/Cargo.toml` (`silero` feature); `crates/fswtch-rs/src/vad.rs` (`VadEngine`); `.github/workflows/release.yml` (publish order).
