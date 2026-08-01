# AGENTS.md

## Scope

These instructions apply to the whole repository.

> **Do NOT touch the sibling `vox-seat` project** (`/Users/sqb/Documents/GitHub/vox-seat`,
> a.k.a. `/Volumes/Workspace/GitHub/vox-seat`): no edits, no builds, no test runs,
> no git operations there. The root crate's path dependencies (`agent`, `voice-core`)
> and `#[path]`-included shared sources point into it, so `cargo build`/`check` here
> reads those files as compilation inputs — that read-only use is unavoidable and
> fine; making any change there is not. (Owner instruction, 2026-07-21.)

This is a Rust workspace for FreeSWITCH module bindings. The workspace **root
package** is `ai-agent-seat` — an in-process FreeSWITCH AI agent endpoint module
built as a cdylib, with its `src/` at the repo root. The library/helper crates
live under `crates/`:

- `crates/fswtch`: safe-ish helper API and compile-checked Rust module examples.
- `crates/fswtch-sys`: raw FreeSWITCH ABI bindings and bindgen build script.
- `crates/fswtch-src`: packaged FreeSWITCH headers used by default bundled builds.
- `crates/fswtch-apm`: safe Rust wrappers over the vendored WebRTC audio-processing C++ (AEC3 / high-pass filter / noise suppressor / AGC2).
- `crates/fswtch-apm-sys`: raw generated bindings to the vendored WebRTC audio-processing C++.
- `crates/fswtch-vad`: standalone FireRedVAD-Stream-VAD inference (candle, CPU) — streaming endpoint detection. No FreeSWITCH symbols, no `fswtch`/`fswtch-sys` dependency (unlike `fswtch::Vad`). Reports `SpeechStart`/`SpeechEnd` facts; barge-in judgment is downstream.
- `crates/fswtch-unicast`: deployable cdylib endpoint module bridging call media over a single raw-PCM UDP socket.
- `crates/fswtch-rt`: process-shared tokio runtime built as a `dylib` — every deployable cdylib module shares ONE runtime/worker pool through it (`start`/`stop` are reference-counted).

Both deployable modules (`ai-agent-seat` at the root, `crates/fswtch-unicast`)
are cdylib endpoint modules. Their `[lib]` name and `module_exports! { module = … }`
ident intentionally match the installed `.so` basename (no `mod_` prefix), because
FreeSWITCH's loader derives the `dlsym` lookup name as `<basename>_module_interface`.

The `crates/fswtch-src/freeswitch/` tree contains vendored upstream FreeSWITCH
headers, and `crates/fswtch-apm-sys/cpp/` contains vendored WebRTC audio-processing
C++. Treat them as third-party inputs. Do not reformat or refactor vendored files
unless the task explicitly requires changing vendored content.

## Build And Check Commands

Prefer focused checks while developing:

```sh
cargo check -p fswtch-sys
cargo check -p fswtch
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets
```

⚠️ `cargo fmt --all` (and `--check`) also covers the `vox-seat` path
dependencies (`agent`, `voice-core`, and the `#[path]`-included shared
sources): vox-seat files are not rustfmt-clean, so `cargo fmt --all --check`
fails on their diffs — that failure is pre-existing and NOT caused by local
edits. Never run bare `cargo fmt --all` to "fix" it: it would rewrite
vox-seat files (a scope violation). Instead run `rustfmt` only on this
repo's own files, e.g.
`rustfmt --edition 2024 $(git ls-files '*.rs')`.

After bulk edits (many files at once), run `cargo clean -p fswtch && cargo check -p fswtch` —
incremental compilation can produce false-clean results by reusing stale object caches.

For bindings against a local configured FreeSWITCH install:

```sh
FREESWITCH_INCLUDE_DIR=/usr/include/freeswitch cargo check -p fswtch-sys --no-default-features --features bindgen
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
- Prefer `NonNull`, `CStr`, and explicit status conversion helpers over unchecked raw pointer handling in the higher-level `fswtch` crate.
- Do not hand-edit generated bindgen output in `OUT_DIR`; update `crates/fswtch-sys/build.rs` or the relevant headers instead.
- Avoid broad allowlists in bindgen unless the public ABI surface intentionally expands.

## FreeSWITCH Binding Notes

- Default builds use the `bundled` feature, which generates bindings from headers packaged by `fswtch-src`.
- The bundled feature does not compile or statically link FreeSWITCH itself.
- `FREESWITCH_INCLUDE_DIR` must point at configured FreeSWITCH headers when using non-bundled bindgen; the build script expects `switch_am_config.h` to exist there.
- `FREESWITCH_NO_PKG_CONFIG=1` disables `pkg-config` probing in `fswtch-sys`.

## Publishing

The published crates (`fswtch`, `fswtch-sys`, `fswtch-src`, `fswtch-apm`,
`fswtch-apm-sys`) are released to crates.io in dependency order. The deployable
modules (`ai-agent-seat`, `crates/fswtch-unicast`) are not published.

```sh
cargo publish -p fswtch-src
cargo publish -p fswtch-sys
cargo publish -p fswtch
cargo publish -p fswtch-apm-sys
cargo publish -p fswtch-apm
```

Before publishing, run the focused Rust checks.
