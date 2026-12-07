---
title: Breaking API changes get a minor version bump and a changelog entry.
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-1327c269
scope: repo
status: active
src: init-sessions
touches:
  - Cargo.lock
  - CHANGELOG.md
  - "crates/fswtch-rs/src/buffer.rs#lock"
---

## Decided
- The breaking signature change was first shipped as a patch version, and the maintainer corrected it. The release now records the break in the changelog under a minor bump.
- In the code: On an API break, bump `[workspace.package]`, every path dependency and `Cargo.lock` to the new minor version (0.11.0 here), and add a `CHANGELOG.md` entry. Do not ship a breaking change as a patch version.

_From past Claude sessions here, Dec 7._
