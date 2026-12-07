---
title: Renaming the packages deliberately left the names the phone system sees unchanged
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-0ff85c72
scope: repo
status: active
src: init-review
---

## Decided
- The rename was scoped to package identity only; module names, log prefixes, event names and Python-facing protocol names are contracts with running systems and external peers, and the vendored code and FFI symbols belong to upstream.
- In the code: Never rename `fswtch_hello`, `fswtch_ping`, `fswtch_apm`, `fswtch::vad`, `fswtch::uplink_pcm`/`downlink_pcm`, log prefixes, the `brain/` ESL event subclass names, `crates/fswtch-rs-src/freeswitch/**`, `crates/fswtch-rs-apm-sys/cpp/**`, or the `links` values. A blind search-and-replace across the repo will break all of these.

_From PR #7 here, Sep 19._
