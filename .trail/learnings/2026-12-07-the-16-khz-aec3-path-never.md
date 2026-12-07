---
title: The 16 kHz AEC3 path never used the QMF; only 32 kHz does
author: "高庆丰"
date: 2026-12-07
branch: release/0.13.0-alpha
cost: { minutes: 66, tokens: 456452 }
id: l-6edde8b8
scope: repo
status: active
src: agent
touches:
  - CHANGELOG.md
  - crates/fswtch-rs-apm-sys/cpp/CMakeLists.txt
  - crates/fswtch-rs-apm-sys/cpp/wrapper/agc2_c_api.cc
  - crates/fswtch-rs-apm-sys/cpp/wrapper/agc2_full_c_api.cc
  - crates/fswtch-rs-apm-sys/cpp/wrapper/agc2_full_c_api.h
  - crates/fswtch-rs-apm/USAGE.md
  - crates/fswtch-rs-apm/src/agc2_full.rs
  - crates/fswtch-rs-apm/porting-docs/porting-record.md
  - crates/fswtch-rs-apm-sys/cpp/VENDORED_PIN
  - crates/fswtch-rs-apm-sys/cpp/api/audio/audio_view.h
---

## Decided
- Pin the vendored WebRTC tree to main `f08981a2` (2026-12-01): 183 of the 194 existing files already matched it byte-for-byte, so the old 2025-05 pin was a downgrade, not a baseline.
- Keep the real upstream float QMF and the real PushResampler/SincResampler; keep `EchoCanceller3`'s public constructor at 16/48 kHz and cover the 32 kHz two-band path with an internal test.
- Port full AGC2 (adaptive digital, input volume controller, RNN VAD, pffft/rnnoise) rather than only the fixed-gain stage.

## Tried and ruled out
- Re-vendoring AEC3/NS from the older `e10dfc9` pin: it would have dropped the neural residual-echo header and `std::span` APIs for no benefit.

## Watch out
- `AudioBuffer` is single-band at 16 kHz (160 frames), two-band at 32 kHz (320), three-band at 48 kHz; the QMF is unreachable at 16 kHz, so the old fake QMF shim was dormant there.
- libstdc++ (GCC 15, Ubuntu CI) needs an explicit `<cstring>` in `api/audio/audio_view.h`; libc++ finds `memcpy` transitively. The local patch is under `cpp/patches/`.
- NaN AGC2 tuning passes relational range checks and reaches a float->int16 conversion; validate with `std::isfinite` at the C ABI boundary.

In the code: crates/fswtch-rs-apm-sys/cpp/VENDORED_PIN, cpp/patches/, cpp/wrapper/agc2_full_c_api.cc, crates/fswtch-rs-apm/src/agc2_full.rs
