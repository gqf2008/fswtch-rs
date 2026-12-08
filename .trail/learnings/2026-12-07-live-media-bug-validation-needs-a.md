---
title: "Live media-bug validation needs a bridge with active playback, not sleep"
author: "高庆丰"
date: 2026-12-07
branch: master
cost: { minutes: 79, tokens: 300153 }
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
  - crates/fswtch-rs-apm-sys/cpp/wrapper/aec3_c_api.cc
---

## Decided
- Validate the APM media path with `originate loopback/9196/default &bridge(loopback/9299/default)` where the APM leg plays a tone; this produced `rate=16000 ch=1 frames=286-292` per call.
- Expose the whole `EchoCanceller3Config::Delay` group through a new v2 C ABI (`fswtch_aec3_config_v2_t` + `fswtch_aec3_create_v2`) and Rust `Config` builders.
- Production long-path shape: 32/32 filter blocks, 512-sample delay headroom, `delay_num_filters = 32`, plus `set_delay()` as a hint.

## Tried and ruled out
- `originate loopback/.../default &park()` plus a B-leg `sleep` or dialplan `sleep`: the media bug attaches and closes but sees `frames=0`; sleep blocks the session media thread, so no read/write callbacks fire.
- Only raising filter blocks + delay headroom + `SetAudioBufferDelay` (the v1 knobs) reaches 27.3 dB at 600 ms and 13.1 dB at 1100 ms; the default 5-filter delay estimator search window is the bottleneck.

## Watch out
- The loopback endpoint ignores per-call `absolute_codec_string`/`codec_string`; set `loopback_initial_codec=L16@16000h` as a global in `conf/vars.xml` to get 16 kHz. At the default 8 kHz AEC3 refuses and the module passes through.
- `mod_apm`/`mod_aec3` log the final `media bug closing (rate=... frames=...)`; that line is the fastest way to prove the live media path actually ran.

In the code: crates/fswtch-rs-apm/examples/mod_apm.rs, crates/fswtch-rs-apm/examples/mod_aec3.rs
- `set_audio_buffer_delay` is a hint, not estimator configuration; `delay_use_external_delay_estimator` is the only mode where it replaces the internal estimator.
- Keep v1 `fswtch_aec3_config_t`/`fswtch_aec3_create` unchanged; the new struct carries `struct_size`/`abi_version`, and a NULL v1 config must stay sample-identical to the v2 defaults.
- Verified: 600/1100 ms at 16 kHz -> 62.9 dB ERLE, ~0.88 ms/frame release (32 filters).

In the code: crates/fswtch-rs-apm-sys/cpp/wrapper/aec3_c_api.h, crates/fswtch-rs-apm/src/aec3.rs
