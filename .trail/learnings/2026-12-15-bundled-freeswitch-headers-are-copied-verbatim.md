---
title: "Bundled FreeSWITCH headers are copied verbatim from the official tag, and the previous baseline was v1.11.0"
author: "高庆丰"
date: 2026-12-15
branch: master
cost: { minutes: 51, tokens: 273474 }
id: l-c29abdd6
scope: repo
status: active
src: agent
touches:
  - CHANGELOG.md
  - Cargo.lock
  - Cargo.toml
  - README.md
  - crates/fswtch-rs-apm/Cargo.toml
  - crates/fswtch-rs-src/freeswitch/src/include/switch_channel.h
  - crates/fswtch-rs-src/freeswitch/src/include/switch_core.h
  - crates/fswtch-rs-src/freeswitch/src/include/switch_core_video.h
  - crates/fswtch-rs-src/freeswitch/src/include/switch_cpp.h
  - crates/fswtch-rs-src/freeswitch/src/include/switch_image.h
---

## Decided
Copy `freeswitch/src/include`, `libs/apr/include` and `libs/libteletone/src` byte-for-byte from the official upstream tag (v1.11.5 at the time of the 0.17.0 release) instead of hand-patching headers. `libs/speexdsp` is not part of FreeSWITCH upstream and stays as its own vendored copy.
Record the baseline tag and commit in `crates/fswtch-rs-src/src/lib.rs` so the next upgrade does not have to diff every tag to find where it started.

## Tried and ruled out
Trying to preserve compatibility with pre-1.11.5 non-bundled headers by renaming back or adding cfg guards. The safe wrappers reference new binding names unconditionally, so the minimum non-bundled header version is now documented as v1.11.5+ instead.

## Watch out
The 0.17.0 upgrade from v1.11.0 changed ABI-visible values, not just names: `SWITCH_EVENT_CERT_RELOAD` was inserted before `SWITCH_EVENT_ALL` (ALL 92 -> 93), and `switch_image.h` renumbered the packed image-format discriminant (ABI version 4 -> 5). Safe `ImageFormat::{NONE,I420,I42016}` values stayed 0/258/2306. Modules must be compiled against the same FreeSWITCH header version as the runtime they load into.
Upstream's `switch_image.h` is not self-contained (uses `SWITCH_DECLARE` without including the defining header) and the `switch_img_raw_*` declarations lack `SWITCH_DECLARE`; those are upstream properties and were deliberately left untouched.

In the code: `crates/fswtch-rs-src/freeswitch/`, `crates/fswtch-rs-src/src/lib.rs`, `crates/fswtch-rs/src/video.rs`, `crates/fswtch-rs/src/event.rs`. Upstream tags are in `/Volumes/DataExt/GitHub/freeswitch` (`git archive v1.11.5 ...`).
