---
title: "The plain test command needs the real phone system library, so only unit tests run"
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-50c4bc14
scope: repo
status: active
src: init-review
---

## Watch out
- Testing the whole crate also builds two example shared libraries that link against FreeSWITCH symbols, and neither developer machines nor CI have that import library, so CI deliberately skips tests entirely.
- In the code: Use `cargo test -p fswtch-rs-apm --lib` for the 26 unit tests. Without `--lib` it compiles the `mod_aec3` / `mod_apm` cdylib examples and fails with `could not find native static library fswtch_apm`.

_From PR #5 here, Sep 19._
