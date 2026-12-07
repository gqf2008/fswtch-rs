# AGENTS.md

## Scope

These instructions apply to the whole repository.

> **Do NOT touch the sibling `vox-seat` project** (`/Users/sqb/Documents/GitHub/vox-seat`,
> a.k.a. `/Volumes/Workspace/GitHub/vox-seat`): no edits, no builds, no test runs,
> no git operations there. (Owner instruction, 2026-07-21.) This workspace no longer
> reads vox-seat at all: the root `ai-agent-seat` crate that path-depended on it
> (`agent`, `voice-core`) and `#[path]`-included its shared sources was removed on
> 2026-08-12 — deployable modules now live entirely in vox-seat.

This is a Rust workspace for FreeSWITCH module bindings. It is a **virtual
workspace** — there is no root package; all crates live under `crates/`:

- `crates/fswtch-rs`: safe-ish helper API and compile-checked Rust module examples.
- `crates/fswtch-rs-sys`: raw FreeSWITCH ABI bindings and bindgen build script.
- `crates/fswtch-rs-src`: packaged FreeSWITCH headers used by default bundled builds.
- `crates/fswtch-rs-apm`: safe Rust wrappers over the vendored WebRTC audio-processing C++ (AEC3 / high-pass filter / noise suppressor / AGC2).
- `crates/fswtch-rs-apm-sys`: raw generated bindings to the vendored WebRTC audio-processing C++.
- `crates/fswtch-rs-vad`: standalone FireRedVAD-Stream-VAD inference (candle, CPU) — streaming endpoint detection. No FreeSWITCH symbols, no `fswtch-rs`/`fswtch-rs-sys` dependency (unlike `fswtch_rs::Vad`). Reports `SpeechStarted`/`SpeechEnded` facts; barge-in judgment is downstream.
- `crates/fswtch-rs-rt`: process-shared tokio runtime built as a `dylib` — every deployable cdylib module shares ONE runtime/worker pool through it (`start`/`stop` are reference-counted).

Deployable endpoint modules built on `fswtch-rs` live **downstream** (in the
`vox-seat` repo), not in this workspace. A deployable cdylib module's `[lib]`
name and `module_exports! { module = … }` ident must match the installed `.so`
basename, because FreeSWITCH's loader derives the `dlsym` lookup name as
`<basename>_module_interface` (it does not strip a `mod_` prefix).

The `crates/fswtch-rs-src/freeswitch/` tree contains vendored upstream FreeSWITCH
headers, and `crates/fswtch-rs-apm-sys/cpp/` contains vendored WebRTC audio-processing
C++. Treat them as third-party inputs. Do not reformat or refactor vendored files
unless the task explicitly requires changing vendored content.

## Build And Check Commands

Prefer focused checks while developing:

```sh
cargo check -p fswtch-rs-sys
cargo check -p fswtch-rs
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets
```

After bulk edits (many files at once), run `cargo clean -p fswtch-rs && cargo check -p fswtch-rs` —
incremental compilation can produce false-clean results by reusing stale object caches.

For bindings against a local configured FreeSWITCH install:

```sh
FREESWITCH_INCLUDE_DIR=/usr/include/freeswitch cargo check -p fswtch-rs-sys --no-default-features --features bindgen
```

If link metadata is not available through `pkg-config`, use:

```sh
FREESWITCH_LIB_DIR=/usr/lib/freeswitch cargo build
```

## Coding Guidelines

- Keep Rust code formatted with `cargo fmt`.
- Preserve workspace lints in `Cargo.toml`: `unsafe_op_in_unsafe_fn = "deny"` and Clippy `missing_safety_doc = "deny"`.
- For public unsafe functions, document the safety contract with a `# Safety` section.
- Keep unsafe blocks small and local to the FFI operation they justify.
- Prefer `NonNull`, `CStr`, and explicit status conversion helpers over unchecked raw pointer handling in the higher-level `fswtch-rs` crate.
- Do not hand-edit generated bindgen output in `OUT_DIR`; update `crates/fswtch-rs-sys/build.rs` or the relevant headers instead.
- Avoid broad allowlists in bindgen unless the public ABI surface intentionally expands.

## FreeSWITCH Binding Notes

- Default builds use the `bundled` feature, which generates bindings from headers packaged by `fswtch-rs-src`.
- The bundled feature does not compile or statically link FreeSWITCH itself.
- `FREESWITCH_INCLUDE_DIR` must point at configured FreeSWITCH headers when using non-bundled bindgen; the build script expects `switch_am_config.h` to exist there.
- `FREESWITCH_NO_PKG_CONFIG=1` disables `pkg-config` probing in `fswtch-rs-sys`.
- `FREESWITCH_LIB_DIR` links without pkg-config: the build script then emits
  `link-lib=freeswitch` **and** `link-lib=speexdsp` (Windows FreeSWITCH embeds
  speexdsp in `FreeSwitch.dll` without exporting it, so `fswtch-rs`'s `speex.rs`
  needs it directly). On Windows point it at a dir holding `freeswitch.lib` (a
  copy of `FreeSwitchCore.lib`) + `speexdsp.lib`, and put the `FreeSwitch.dll`
  dir on `PATH` to run linked binaries. See CLAUDE.md "Linking on Windows (MSVC)".
- `fswtch-rs-apm` (WebRTC AEC3) links and tests green on Windows x64 too: the
  vendored tree carries the x86 SIMD/`cpu_info` TUs, compiled in an x86-only
  CMake block (`/arch:AVX2` for the `*_avx2.cc`). See CLAUDE.md "Linking on
  Windows (MSVC)".

## Publishing

The published crates (`fswtch-rs`, `fswtch-rs-sys`, `fswtch-rs-src`, `fswtch-rs-apm`,
`fswtch-rs-apm-sys`, `fswtch-rs-vad`, `fswtch-rs-rt`) are released to crates.io in
dependency order.

```sh
cargo publish -p fswtch-rs-src
cargo publish -p fswtch-rs-sys
cargo publish -p fswtch-rs
cargo publish -p fswtch-rs-apm-sys
cargo publish -p fswtch-rs-apm
cargo publish -p fswtch-rs-vad
cargo publish -p fswtch-rs-rt
```

Before publishing, run the focused Rust checks.

Tag pushes (`v*`) run `.github/workflows/release.yml`, which verifies that the
tag matches the workspace version and publishes the seven crates in dependency
order. The workflow requires a `CARGO_REGISTRY_TOKEN` repository secret.

Downstream crates cannot be `cargo package`-verified until their `0.11.x`
dependencies are live on crates.io. To pre-verify locally, patch the workspace
crate into the registry lookup:

```sh
cargo package -p fswtch-rs-sys --allow-dirty \
  --config 'patch.crates-io.fswtch-rs-src.path="crates/fswtch-rs-src"'
```
