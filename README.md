# fswtch-rs

A complete Rust toolchain for writing FreeSWITCH modules — raw ABI bindings,
high-level safe wrappers, and compile-checked module examples.

> Originally forked from [`RustedBytes/fswtch`](https://github.com/RustedBytes/fswtch);
> the safe-wrapper surface and audio-processing bindings have been substantially
> rewritten. Deployable endpoint modules built on this toolchain live downstream
> (e.g. the `vox-seat` repo). See `CLAUDE.md` for the layering contract.

## Why

FreeSWITCH modules are traditionally written in C against the `switch_*` ABI.
`fswtch-rs` lets you write them in Rust with **no `unsafe` on the module side**:
every `switch_*` call sits behind a focused safe helper, a Rust panic can never
unwind across the FFI boundary into FreeSWITCH, and `fswtch_rs::sys` is kept
`pub(crate)` so no raw `*-sys` type ever appears in a public signature.

## What's in the workspace

**Library crates** — the bindings toolchain:

| Crate | Role |
| --- | --- |
| [`fswtch-rs`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs) | High-level safe wrappers: session, channel, events, media bug, codec/timer, resample, VAD, jitter buffer, RTP/ACL/NAT, SQLite, regex, XML, scheduler, logging, … |
| [`fswtch-rs-sys`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-sys) | Raw FreeSWITCH ABI via bindgen (`links = "freeswitch"`). |
| [`fswtch-rs-src`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-src) | Packaged FreeSWITCH headers for the default bundled build. |
| [`fswtch-rs-apm`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-apm) | Safe wrappers over vendored WebRTC audio-processing C++ (AEC3 / HPF / NS / full AGC2). |
| [`fswtch-rs-apm-sys`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-apm-sys) | Raw bindings to the vendored WebRTC audio-processing C++. |
| [`fswtch-rs-vad`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-vad) | Standalone streaming VAD: Silero VAD (v5/v6, pure Rust, default), earshot (default), and FireRedVAD (candle, `firered` feature); no FreeSWITCH symbols. |
| [`fswtch-rs-turn`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-turn) | Standalone streaming turn-taking inference: isocue-turn-adapt (16 kHz, 10 ms steps, pure Rust, ONNX weights parsed directly, no ML runtime); no FreeSWITCH symbols. |
| [`fswtch-rs-tinyasr`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-tinyasr) | Standalone speech recognition: tinyasr (Zipformer2 INT4, 75 languages, pure Rust) with directory/bytes model loading, live sessions and one-shot transcription; no FreeSWITCH symbols. |
| [`fswtch-rs-rt`](https://github.com/gqf2008/fswtch-rs/tree/master/crates/fswtch-rs-rt) | Process-shared tokio runtime (`dylib`) shared by deployable modules. |

**Deployable modules** — cdylib endpoint interfaces built on `fswtch-rs` live
**downstream** (e.g. the `vox-seat` repo), not in this workspace. The
compile-checked examples under `crates/fswtch-rs/examples/` are the in-repo
reference for how a module is put together.

## Architecture

```
fswtch-rs-sys  ──bindgen──▶  FreeSWITCH switch_* ABI
   ▲
   │  pub(crate)
fswtch-rs  ───────────────▶  safe wrappers (Status, Session, Channel, Event, …)
   ▲
   │  safe helpers + macros
modules  ──────────────▶  examples/*  (+ downstream endpoint modules)
```

Invariants enforced by construction:

- `fswtch_rs::sys` is `pub(crate)` — no `*-sys` type appears in any documented signature.
- Every `*_callback!` / `module_load!` / `module_shutdown!` / `module_runtime!` body runs inside `catch_unwind`; on panic it logs and returns `Status::GENERR`, never unwinding into FreeSWITCH.
- `Status` is `#[repr(transparent)]` over `switch_status_t`, so `extern "C" fn() -> Status` is ABI-identical to what FreeSWITCH expects.

## Quick start

A minimal module (compile-checked source: [`mod_hello.rs`](https://github.com/gqf2008/fswtch-rs/blob/master/crates/fswtch-rs/examples/mod_hello.rs)):

```rust
fswtch_rs::module_exports! {
    module = mod_hello,
    load = switch_module_load,
}

fswtch_rs::api_callback! {
    fn hello_api(_cmd, _session, stream) {
        fswtch_rs::log_info("mod_hello", "fswtch_hello invoked");
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };
        stream.write("hello from Rust\n")
    }
}

fswtch_rs::module_load! {
    fn switch_module_load(module) for "mod_hello" {
        fswtch_rs::log_info("mod_hello", "loading module");
        module.api(
            "fswtch_hello",
            "prints a Rust greeting",
            "fswtch_hello",
            hello_api,
        )
    }
}
```

The macros (`module_exports!`, `module_load!`, `api_callback!`, `app_callback!`,
`chat_callback!`, `event_callback!`, `module_shutdown!`, `module_runtime!`)
expand to `sys`-free code at the call site — that is how the module stays
`unsafe`-free. (`module_shutdown!` / `module_runtime!` take no parameters.)

## Build

Default build uses the bundled FreeSWITCH headers (no system FreeSWITCH needed):

```sh
cargo check -p fswtch-rs-sys
cargo check -p fswtch-rs --examples        # examples are cdylib modules — type-check, don't run
cargo test --workspace
cargo clippy --workspace --all-targets
```

The library crates build and their tests link without FreeSWITCH. The cdylib
**examples** link FreeSWITCH's `switch_*` symbols, so fully building them
(`cargo build -p fswtch-rs --examples`) only succeeds when a real FreeSWITCH link
library is present (`FREESWITCH_LIB_DIR` or pkg-config). `cargo check` (no
link) always works under the default headers-only `bundled` build.

Bindings from a local FreeSWITCH install (configured headers must be
FreeSWITCH **v1.11.5** or later, matching the bundled header baseline):

```sh
FREESWITCH_INCLUDE_DIR=/usr/include/freeswitch \
  cargo check -p fswtch-rs-sys --no-default-features --features bindgen
```

### `fswtch-rs` features

- `bundled` *(default)* — bindings from packaged headers, no system FreeSWITCH.
- `denoise` *(default)* — RNNoise AI denoising (`dsp::DenoiseStage`).
- `silero` *(default)* — Silero neural VAD engine (`VadEngine::Silero(Arc<SileroModel>)`, via `fswtch-rs-vad`); disable by rebuilding with `default-features = false, features = ["bundled"]` (add `denoise` if wanted) to keep only the FreeSwitch engine.
- `live_fs` — enables tests that call the live FreeSWITCH C API (needs a real build via `FREESWITCH_LIB_DIR` or pkg-config).

MSRV: **Rust 1.95**.

## Deployable module naming

FreeSWITCH derives a module's `dlsym` symbol as `<basename>_module_interface`
from the installed filename and does **not** strip a `mod_` prefix, so the
cdylib `[lib]` name, the installed `.so` basename, and the
`module_exports! { module = … }` ident must all agree (the in-repo examples use
the `mod_*` form, e.g. `mod_hello.so` → `mod_hello_module_interface`) —
mismatched names fail to load with "no symbol found".

## Examples

`crates/fswtch-rs/examples/` ships two dozen compile-checked module examples —
API/app/chat callbacks, media bugs, inbound/outbound events, endpoint I/O,
SQLite, RTP, ACL, scheduling, VAD, and more. They double as runnable reference
patterns. Start with [`mod_hello.rs`](https://github.com/gqf2008/fswtch-rs/blob/master/crates/fswtch-rs/examples/mod_hello.rs) and
[`mod_api_suite.rs`](https://github.com/gqf2008/fswtch-rs/blob/master/crates/fswtch-rs/examples/mod_api_suite.rs).

## Further docs

- [`CLAUDE.md`](https://github.com/gqf2008/fswtch-rs/blob/master/CLAUDE.md) / [`AGENTS.md`](https://github.com/gqf2008/fswtch-rs/blob/master/AGENTS.md) — workspace layout, build/test mechanics, and the cross-cutting architecture (FFI layering, panic isolation, endpoint I/O model, `Send` requirements).
- Per-module rustdoc — `cargo doc -p fswtch-rs --open` for the full safe-wrapper API surface.

## License

MIT (see [`LICENSE`](https://github.com/gqf2008/fswtch-rs/blob/master/LICENSE)).
