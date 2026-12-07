---
title: Windows builds need the Microsoft compiler toolchain; the default one chokes on path spaces
author: "高庆丰"
date: 2026-12-07
standing: true
id: l-7375b68f
scope: repo
status: active
src: init-review
---

## Watch out
- With the default GNU host and no generator set, the CMake wrapper picks an MSYS make generator and fails when the CMake install path contains a space, an existing condition that looks like a code regression.
- In the code: Build with `cargo +1.97-x86_64-pc-windows-msvc ...` (picks Visual Studio 17 2022) or set `CMAKE_GENERATOR` explicitly. Under the default `x86_64-pc-windows-gnu` host, `cargo check -p fswtch-rs-apm-sys` exits 101 with `sh: /C/Program Files/CMake/bin/cmake.exe: not found`.

_From PR #5 here, Sep 19._
