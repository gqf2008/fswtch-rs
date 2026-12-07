---
title: Packages take an rs suffix because the shorter names were already used on the registry
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-d6a51489
scope: repo
status: active
src: init-review
---

## Decided
- The plain names could not be published, so all seven packages were renamed as one family, including matching library names and import paths.
- In the code: Current packages are `fswtch-rs`, `fswtch-rs-sys`, `fswtch-rs-src`, `fswtch-rs-apm`, `fswtch-rs-apm-sys`, `fswtch-rs-rt`, `fswtch-rs-vad`, with libs `fswtch_rs*` and imports `use fswtch_rs::...`. Cargo `links` values stay `freeswitch` / `fswtch_apm`.

_From PR #7 here, Sep 19._
