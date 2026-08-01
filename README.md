# fswtch-rs

A complete Rust toolchain for writing FreeSWITCH modules — raw ABI bindings,
high-level safe wrappers, and deployable endpoint modules built on top.

> Originally forked from [`RustedBytes/fswtch`](https://github.com/RustedBytes/fswtch);
> the safe-wrapper surface, audio-processing bindings, and both deployable
> modules maintained here have been substantially rewritten. See `CLAUDE.md`
> for the layering contract.

## Why

FreeSWITCH modules are traditionally written in C against the `switch_*` ABI.
`fswtch-rs` lets you write them in Rust with **no `unsafe` on the module side**:
every `switch_*` call sits behind a focused safe helper, a Rust panic can never
unwind across the FFI boundary into FreeSWITCH, and `fswtch::sys` is kept
`pub(crate)` so no raw `*-sys` type ever appears in a public signature.

## What's in the workspace

**Library crates** — the bindings toolchain:

| Crate | Role |
| --- | --- |
| [`fswtch`](crates/fswtch) | High-level safe wrappers: session, channel, events, media bug, codec/timer, resample, VAD, jitter buffer, RTP/ACL/NAT, SQLite, regex, XML, scheduler, logging, … |
| [`fswtch-sys`](crates/fswtch-sys) | Raw FreeSWITCH ABI via bindgen (`links = "freeswitch"`). |
| [`fswtch-src`](crates/fswtch-src) | Packaged FreeSWITCH headers for the default bundled build. |
| [`fswtch-apm`](crates/fswtch-apm) | Safe wrappers over vendored WebRTC audio-processing C++ (AEC3 / HPF / NS / AGC2). |
| [`fswtch-apm-sys`](crates/fswtch-apm-sys) | Raw bindings to the vendored WebRTC audio-processing C++. |

**Deployable modules** — cdylib endpoint interfaces built on `fswtch`:

| Crate | Role |
| --- | --- |
| `ai-agent-seat` (root package, [`src/`](src)) | In-process AI agent endpoint — audio-native LLM + Volcano/Doubao TTS, kameo actors, mimalloc. `cargo build` with no `-p` builds this. |
| [`fswtch-unicast`](crates/fswtch-unicast) | Endpoint bridging a call's media over a single raw-PCM UDP socket. |

## Architecture

```
fswtch-sys  ──bindgen──▶  FreeSWITCH switch_* ABI
   ▲
   │  pub(crate)
fswtch  ───────────────▶  safe wrappers (Status, Session, Channel, Event, …)
   ▲
   │  safe helpers + macros
modules  ──────────────▶  examples/* + ai-agent-seat + fswtch-unicast
```

Invariants enforced by construction:

- `fswtch::sys` is `pub(crate)` — no `*-sys` type appears in any documented signature.
- Every `*_callback!` / `module_load!` / `module_shutdown!` / `module_runtime!` body runs inside `catch_unwind`; on panic it logs and returns `Status::GENERR`, never unwinding into FreeSWITCH.
- `Status` is `#[repr(transparent)]` over `switch_status_t`, so `extern "C" fn() -> Status` is ABI-identical to what FreeSWITCH expects.

## Quick start

A minimal module (compile-checked source: [`mod_hello.rs`](crates/fswtch/examples/mod_hello.rs)):

```rust
fswtch::module_exports! {
    module = mod_hello,
    load = switch_module_load,
}

fswtch::api_callback! {
    fn hello_api(_cmd, _session, stream) {
        fswtch::log_info("mod_hello", "fswtch_hello invoked");
        let Some(stream) = stream else {
            return fswtch::FALSE;
        };
        stream.write("hello from Rust\n")
    }
}

fswtch::module_load! {
    fn switch_module_load(module) for "mod_hello" {
        fswtch::log_info("mod_hello", "loading module");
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
cargo check -p fswtch-sys
cargo check -p fswtch --examples        # examples are cdylib modules — type-check, don't run
cargo test --workspace
cargo clippy --workspace --all-targets
```

Deployable modules link FreeSWITCH's `switch_*` symbols, so a final
`cargo build` only succeeds when a real FreeSWITCH link library is present
(`FREESWITCH_LIB_DIR` or pkg-config). `cargo check` (no link) always works:

```sh
cargo build -p fswtch-unicast --release   # → fswtch_unicast.so
cargo build -p ai-agent-seat --release    # → libai_agent_seat.so
```

Bindings from a local FreeSWITCH install:

```sh
FREESWITCH_INCLUDE_DIR=/usr/include/freeswitch \
  cargo check -p fswtch-sys --no-default-features --features bindgen
```

### `fswtch` features

- `bundled` *(default)* — bindings from packaged headers, no system FreeSWITCH.
- `denoise` *(default)* — RNNoise AI denoising (`dsp::DenoiseStage`).
- `earshot` *(default)* — neural VAD engine (`VadEngine::Earshot`).
- `live_fs` — enables tests that call the live FreeSWITCH C API (needs a real build via `FREESWITCH_LIB_DIR` or pkg-config).

MSRV: **Rust 1.87**.

## Deployable module naming

Installed `.so` modules use their **bare name with no `mod_` prefix**
(`fswtch_unicast.so`, **not** `mod_fswtch_unicast.so`). FreeSWITCH derives the
`dlsym` symbol as `<basename>_module_interface` and does not strip `mod_`, so
the cdylib `[lib]` name, the installed `.so` basename, and the
`module_exports! { module = … }` ident must all agree — mismatched names fail
to load with "no symbol found".

## Examples

`crates/fswtch/examples/` ships two dozen compile-checked module examples —
API/app/chat callbacks, media bugs, inbound/outbound events, endpoint I/O,
SQLite, RTP, ACL, scheduling, VAD, and more. They double as runnable reference
patterns. Start with [`mod_hello.rs`](crates/fswtch/examples/mod_hello.rs) and
[`mod_api_suite.rs`](crates/fswtch/examples/mod_api_suite.rs).

## Further docs

- [`CLAUDE.md`](CLAUDE.md) / [`AGENTS.md`](AGENTS.md) — workspace layout, build/test mechanics, and the cross-cutting architecture (FFI layering, panic isolation, endpoint I/O model, `Send` requirements).
- Per-module rustdoc — `cargo doc -p fswtch --open` for the full safe-wrapper API surface.

## License

MIT (see [`LICENSE`](LICENSE)).
