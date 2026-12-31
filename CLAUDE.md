# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Rust workspace providing safe bindings and helper APIs for writing FreeSWITCH
modules. Originally forked from `RustedBytes/fswtch` (now `gqf2008/fswtch-rs`),
this codebase has since been fully rewritten; the maintained surface is the
extra crates on top of the upstream three.

`AGENTS.md` (repo root) and `README.md` cover scope, per-subsystem API coverage,
and coding guidelines in depth — read them. This file captures the build/test
mechanics and the cross-cutting architecture that is only obvious after reading
several files.

## Workspace layout

This is a **virtual workspace** — there is no root package. All crates live
under `crates/`:

- `fswtch-rs` — safe-ish wrapper API + compile-checked examples (MSRV **1.95**).
- `fswtch-rs-sys` — raw FreeSWITCH ABI via bindgen (`links = "freeswitch"`).
- `fswtch-rs-src` — packaged FreeSWITCH headers; the `bundled` build reads these.
- `fswtch-rs-apm` / `fswtch-rs-apm-sys` — safe + raw wrappers over the vendored
  WebRTC audio-processing C++ (AEC3 / HPF / NS / full AGC2).
- `fswtch-rs-vad` — standalone **streaming** VAD, no FreeSWITCH symbols; reports
  `SpeechStarted`/`SpeechEnded` facts only (barge-in judgment is downstream). Default
  `silero` feature = Silero VAD (v5/v6, 16 kHz) in pure Rust (ONNX weights parsed
  directly, no ML runtime); default `earshot` feature = model-less earshot engine
  (`EarshotVad`, migrated from `fswtch_rs::Vad`); opt-in `firered` feature keeps the
  original FireRedVAD (candle, 25 ms frames).
- `fswtch-rs-turn` — standalone streaming **turn-taking** inference over the
  `isocue-turn-adapt` ONNX graph (16 kHz, 10 ms steps, both sides of a call, four
  probabilities), pure Rust with ONNX weights parsed directly (no ML runtime); also ports
  the SDK's reply policy (`TurnPolicy` → `TurnEvent`), the chunk-invariant `Resampler` /
  `push_resampled` and the live `push_live` rules; no FreeSWITCH symbols.
- `fswtch-rs-tinyasr-src` — vendored tinyasr source (Apache-2.0, upstream `c2e03f26`, copied
  verbatim; `doctest = false`, its lints allowed in its `Cargo.toml`). Publish before
  `fswtch-rs-tinyasr`.
- `fswtch-rs-tinyasr` — standalone speech recognition wrapping the `tinyasr` crate
  (Zipformer2 INT4, 75 languages, pure Rust): model-directory loading (`*.tzf` +
  `silero_vad.onnx`, optional `tinylid.bin`/`tinypar.tpar`), live `AsrSession` and one-shot
  `transcribe`; no FreeSWITCH symbols. Its `tinyasr` dependency is the vendored
  `fswtch-rs-tinyasr-src` crate: upstream's Apache-2.0 source copied verbatim (commit
  `c2e03f26`); crates.io `tinyasr` 0.1.0 is GPL-3.0-or-later and the upstream git repo carries
  ~2 GB of models — never depend on either. The vendored crate's own lints are allowed in its
  `Cargo.toml` and its upstream tests are off (`test = false`; they panic in debug builds on
  aarch64, pass in release) — run `cargo test --workspace --lib --exclude
  fswtch-rs-tinyasr-src`. Do not reformat its source.
- `fswtch-rs-rt` — process-shared tokio runtime `dylib` shared by deployable modules.

`fswtch-rs-apm` and `fswtch-rs-apm-sys` are workspace members through
`fswtch-rs`'s path dev-dependency even though the root `[workspace] members`
list does not name them, so `cargo … --workspace` covers all ten crates.

Deployable endpoint modules built on `fswtch-rs` live **downstream** (e.g. the
`vox-seat` repo), not in this workspace. **Owner rule (from `AGENTS.md`): do not
touch the sibling `vox-seat` project** — no edits, builds, tests, or git
operations there.

`brain/` is a **Python** outbound-ESL "brain" (external ASR/LLM/TTS
orchestration for the VAD endpoint module, which now lives in `vox-seat`; its
`brain/README.md` reference to `examples/mod_vad_detect.rs` is stale) — not
Rust, not part of the cargo workspace. `conf/ai_agent_seat.conf.xml` is a
sample config for that downstream endpoint.

## Critical: deployable module naming

FreeSWITCH derives a module's `dlsym` lookup symbol as
`<basename>_module_interface` from the installed filename and does **not**
strip a `mod_` prefix. Therefore the cdylib `[lib]` `name`, the installed `.so`
basename, and the `module_exports! { module = … }` ident must all agree (the
in-repo examples use the `mod_*` form, e.g. `mod_hello.so` →
`mod_hello_module_interface`). Get this wrong and the module fails to load with
"no symbol found".

## Build, check, test

Prefer focused checks during development (full matrix in README "Build"):

```sh
cargo check -p fswtch-rs-sys
cargo check -p fswtch-rs --examples        # examples are cdylib modules — type-check, don't run
cargo check -p fswtch-rs-apm --examples
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets
```

CI (`.github/workflows/ci.yml`) runs `cargo fmt --all --check`,
`cargo check --workspace --all-targets`, and `cargo clippy --workspace
--all-targets -- -D warnings` on ubuntu + macos. It also runs a macOS
`cargo test --workspace --lib --exclude fswtch-rs-tinyasr-src` job plus `cargo test -p fswtch-rs-turn --locked`
(covering `tests/golden.rs` and its doctests) and `cargo test -p
fswtch-rs-tinyasr --locked` (its `tests/model.rs` and doctest; the model tests
skip when `FSWTCH_RS_TINYASR_DIR` is unset; the FreeSWITCH-linked test binaries
leave `switch_*` symbols undefined, which Linux's linker rejects), an MSRV 1.95
job (`cargo check -p fswtch-rs --lib --locked`, `cargo check -p fswtch-rs-turn
--all-targets --locked` and `cargo check -p fswtch-rs-tinyasr --all-targets
--locked`), and a `cargo package --list` job for all ten crates. Match that gate
before pushing.

An untracked local `.cargo/config.toml` may redirect `target-dir` outside the
repo (on the maintainer's machine: `/Volumes/DataExt/tmp/cargo-target/fswtch-rs`),
so build artifacts are not necessarily under `./target`.

This is a virtual workspace, so bare `cargo build` / `cargo test` / `cargo check`
(with no `-p`) operate on **all** member crates. The library crates build and
their tests link cleanly. The cdylib **examples** under `crates/*/examples/`,
however, link FreeSWITCH's `switch_*` symbols, so fully building them only
succeeds when a real FreeSWITCH link library is present (`FREESWITCH_LIB_DIR`
or pkg-config) — see the `live_fs` caveat below. `cargo check` (no link) always
works under the default headers-only `bundled` build, including `--examples`
and `--all-targets`.

Run a single test: `cargo test -p fswtch-rs <name>` (e.g.
`cargo test -p fswtch-rs resample::tests`). Tests live inline in each
`crates/fswtch-rs/src/*.rs` module, not in a separate `tests/` dir;
`crates/fswtch-rs-turn` keeps its model-gated golden tests in `tests/golden.rs`,
`crates/fswtch-rs-tinyasr` its model-gated tests in `tests/model.rs`.

### Features (`fswtch-rs`)

- `bundled` *(default)* — bindings from packaged headers; no system FreeSWITCH.
- `denoise` *(default)* — RNNoise denoising (`dsp::DenoiseStage`, `nnnoiseless`).
- `silero` *(default)* — Silero neural VAD engine (`VadEngine::Silero(Arc<SileroModel>)`, via `fswtch-rs-vad`).
- `live_fs` — tests that call the live FreeSWITCH C API (see below).

### `live_fs` feature — common false-failure source

The default `bundled` feature is **headers-only**: bindgen generates bindings
from packaged headers but does **not** compile or link FreeSWITCH. Tests that
call into the live FreeSWITCH C API are gated behind the `live_fs` feature and
will fail to link under the default build. They only run when a real FreeSWITCH
build is reachable:

```sh
FREESWITCH_LIB_DIR=/usr/lib/freeswitch cargo test -p fswtch-rs --features live_fs
# or via pkg-config automatically
```

`cargo test --workspace` builds the cdylib examples too, so on a host without a
linkable FreeSWITCH (e.g. Windows `bundled`) it fails at example **link** time —
that is expected, not a regression; gate on `cargo check`/`clippy`/`fmt` there.
`live_fs` tests are gated with `#[cfg(all(test, feature = "live_fs"))]` in
`buffer.rs`, `core_db.rs`, `pool.rs`, `plc.rs`, `resample.rs`, `scheduler.rs`,
`regex.rs`, `rtp.rs`, `status.rs`, `utils.rs`, `vad.rs`, `video.rs`, etc. If
`cargo test --workspace` fails with link errors, check whether the failing test
needs `live_fs`.

### Incremental false-clean caveat

After bulk edits across many files, run
`cargo clean -p fswtch-rs && cargo check -p fswtch-rs` — incremental compilation can
report false-clean by reusing stale object caches.

### Bindings against a local FreeSWITCH install

```sh
FREESWITCH_INCLUDE_DIR=/usr/include/freeswitch \
  cargo check -p fswtch-rs-sys --no-default-features --features bindgen
# FREESWITCH_INCLUDE_DIR must contain a configured switch_am_config.h (i.e. ./configure ran).
# Linking without pkg-config: FREESWITCH_LIB_DIR=/usr/lib/freeswitch cargo build
# FREESWITCH_NO_PKG_CONFIG=1 disables pkg-config probing entirely.
```

### Linking on Windows (MSVC)

Windows has no pkg-config and no analogue of `-undefined dynamic_lookup`, so a
module/example/test that links `switch_*` needs real import libraries. Given a
Windows FreeSWITCH build (source `x64\Release` output):

- `FREESWITCH_LIB_DIR` must point at a directory containing **`freeswitch.lib`**
  (a copy of `FreeSwitchCore.lib`, the import lib for `FreeSwitch.dll`) **and
  `speexdsp.lib`** (a copy of the statically-linked `libspeexdsp.lib` — Windows
  FreeSWITCH embeds speexdsp in `FreeSwitch.dll` without exporting it, so
  `fswtch-rs`'s `speex.rs` needs it linked directly). `build.rs` emits both
  `link-lib=freeswitch` and `link-lib=speexdsp` on this path.
- The directory holding `FreeSwitch.dll` and its dependency DLLs (e.g.
  `x64\Release`) must be on `PATH` for any linked binary to **run** (`cargo test`).

With those set, `cargo build -p fswtch-rs --examples` produces real `.dll` modules
and `cargo test` links and runs the non-`live_fs` suite. Keep the default
`bundled` headers for bindgen — they match the local ABI for everything fswtch-rs
links; only `switch_xml_idx` was not `dllexport`-visible (handled in `xml.rs` by
walking the transparent `switch_xml.next` field instead).

`fswtch-rs-apm` (WebRTC AEC3) also links and tests green on Windows x64. The base
AEC3 TUs dispatch at runtime (`switch (Aec3Optimization)` under
`WEBRTC_ARCH_X86_FAMILY`, which `arch.h` defines on x86/x64) to `*_avx2.cc` /
ooura `*_SSE2` / `cpu_info::Supports` symbols, so the vendored tree carries those
TUs and `CMakeLists.txt` compiles them in an **x86-only** block (`arm64` is
excluded, leaving Apple Silicon scalar/untouched): the `*_avx2.cc` get
`/arch:AVX2` (MSVC) / `-mavx2 -mfma` (GCC/Clang) and run only when
`cpu_info::Supports(kAVX2)` is true; `cpu_info.cc` gets `WEBRTC_ENABLE_AVX2` +
the OS macro. One vendored deviation: `matched_filter_avx2.cc` used GNU
vector-subscripting (`__m256[i]`/`__m128[i]`) that MSVC `cl.exe` rejects
(upstream builds Windows with clang-cl); the lane reads/writes were rewritten via
a float-pointer / `_mm_setr_ps`, marked with `fswtch-rs MSVC port` comments.

## Architecture: the layering contract

`fswtch-rs-sys` → `fswtch-rs` → examples/modules. The single most important
invariant: **`fswtch_rs::sys` is `pub(crate)`**. No `*-sys` type may appear in any
documented public signature. This is enforced by construction:

- All callback macros (`api_callback!`, `app_callback!`, `chat_callback!`,
  `event_callback!`, `module_load!`) take pointee-erased `*mut c_void` /
  `*const c_char` parameters; `module_shutdown!` / `module_runtime!` take none
  (module-table entry points, `extern "C" fn() -> Status`). `module_exports!`
  materializes the interface table. All expand to **sys-free** code at the
  downstream call site.
- The one FFI struct the macros materialize (`module_exports!`'s module-interface
  table) is built through the `#[doc(hidden)] __ModuleFunctionTable` wrapper.
- The `pub(crate) FFI-bridge` methods on wrapper types (raw `as_ptr`/`from_raw`,
  `queue_dtmf`, `dequeue_event`, etc.) are the **complete internal escape
  surface** for FreeSWITCH calls; `lib.rs` carries `#![allow(dead_code)]` so this
  surface stays complete without per-item `#[allow]` noise.

When extending coverage, **prefer adding a focused safe helper to `fswtch-rs`** over
reaching for raw `sys::` types in a downstream module. cJSON is deliberately not
wrapped — use `serde_json` in modules.

## Architecture: FFI callback macros and panic isolation

Every `*_callback!` / `module_load!` / `module_shutdown!` / `module_runtime!` body runs inside `__panic_boundary!`
(`catch_unwind` + `AssertUnwindSafe`), so a Rust panic can never unwind across
the `unsafe extern "C"` boundary into FreeSWITCH (which would abort the whole FS
process). On panic, it logs via `fswtch_rs::log_error` and returns
`Status::GENERR` (status-returning callbacks) or unit (void callbacks).

Consequences:

- Downstream modules **must** build with `panic = "unwind"` (the cargo default — no
  crate in this workspace overrides it, and none may). Do not switch a deployable
  module to `panic = "abort"`.
- `Status` is `#[repr(transparent)]` over `switch_status_t`, so
  `extern "C" fn() -> Status` is ABI-identical to the `-> switch_status_t`
  FreeSWITCH expects — no `.raw()` conversion at the boundary.
- `module_shutdown!` / `module_runtime!` generate the remaining module-table
  entry points with the same panic isolation, so no module needs a
  hand-written `extern "C"` lifecycle fn.

## Architecture: endpoint I/O model (deployable modules)

An endpoint interface built on `fswtch-rs` is driven by an `IoRoutines` table
built via `fswtch_rs::EndpointIoBuilder::build::<T>()`. The `write_frame` /
`read_frame` / `kill_channel` callbacks run on FreeSWITCH's **per-session media
thread at 50 Hz (20 ms frames)** — a hard real-time budget. Because these
callbacks receive **no `user_data`** parameter, per-call state typically lives
in a process-global map keyed by session UUID, removed in `kill_channel`;
force-hang-up any still-attached channels before unload so their media
callbacks don't outlive the cdylib. (The `ai-agent-seat` endpoint that
demonstrated this pattern now lives downstream in the `vox-seat` repo.)

`request_session` returns an owning `RequestedSession` (not the `Copy` `Session`).
FreeSWITCH does **not** destroy the requested session when the endpoint's
`outgoing_channel` returns a non-`SUCCESS` cause, so a refused leg must release it
with `destroy()` (or by dropping the wrapper); the accepted path passes the
wrapper itself to `OutgoingResult::success(requested)`, which consumes it.

`RequestedSession` deliberately exposes no `Deref`, no `Channel`, and no
`into_session()`: `Session`/`Channel` are `Copy`, so a bare handle could outlive
the wrapper and touch a session FreeSWITCH already freed. Configure through its
delegated methods (`uuid`, `set_variable`, codec init, caller profile, …).

The wrapper holds a FreeSWITCH session **read lock** for its lifetime, acquired
through `switch_core_session_perform_locate` after requesting a caller-generated
UUID (so a concurrent kill cannot free the session before the lock is taken), so
the session cannot be freed underneath it (FreeSWITCH teardown needs the write
lock). On refusal, `destroy()`/drop hangs the channel up and lets FreeSWITCH's own
state-machine thread run teardown (`SSF_DESTROYED`, write lock, destroy); on
acceptance, `OutgoingResult::success` keeps the read lock until the trampoline has
published the session, then releases it. Rust never calls
`switch_core_session_destroy` here.

A synthesized accepted leg must also leave `CS_NEW`
(`requested.set_state(ChannelState::INIT)`), call `set_audio_flag()`, and
`mark_answered()` before `OutgoingResult::success(requested)`; otherwise the
state machine abandons the call with `WRONG_CALL_STATE`.

## Architecture: shared tokio runtime (`fswtch-rs-rt`)

Each Rust module is its own cdylib, and a `static` compiled into a cdylib (or
into an rlib linked into one) is duplicated per image — every module would
otherwise build its own tokio runtime. `fswtch-rs-rt` is therefore a **`dylib`**
whose `RUNTIME` lives in exactly one process-wide image. `start()` is
reference-counted (first caller creates the runtime, later calls bump the
counter) and `stop()` shuts it down only when the last module stops, so one
module's unload cannot tear the runtime out from under another. Deployment:
keep the dylib (`libfswtch_rs_rt`, from crate `fswtch-rs-rt`) findable next to
the module `.so` files (rpath / `DYLD_LIBRARY_PATH` / `LD_LIBRARY_PATH`).
Cargo does **not** embed an rpath for `cargo build` (`profile.*.rpath` defaults
to false), so a deployed module needs the loader path set explicitly.

## Architecture: `Send` requirements and DSP state

Since 0.3.0, `MediaBugHandler` and `TaskHandler` are `Send` — the boxed handler
is moved from the registration thread to FreeSWITCH's per-session media thread
and reached via `&mut self`. Handler state that embeds auto-`!Send` types (raw
pointers, the WebRTC DSP handles in `fswtch-rs-apm`) must `unsafe impl Send`; this
is sound because each handler's callbacks are serialized by the trampoline on the
single media thread. See `crates/fswtch-rs-apm/examples/mod_aec3.rs` for the worked
pattern.

## Coding guidelines (workspace-enforced)

Workspace lints in the root `Cargo.toml` are **deny**-level and must stay green:

- `unsafe_op_in_unsafe_fn = "deny"` (rust)
- clippy `missing_safety_doc = "deny"` — every public `unsafe fn` needs a
  `# Safety` section documenting the contract.
- Keep `unsafe` blocks small and local to the FFI operation they justify.
- Prefer `NonNull`, `CStr`, and the status-conversion helpers
  (`status_to_result`, `SwitchError`) over unchecked raw pointers in `fswtch-rs`.
- Never hand-edit generated bindgen output in `OUT_DIR`. Update
  `crates/fswtch-rs-sys/build.rs` or the relevant headers; bindgen allowlist stays
  narrow (`switch_.*`, `speex_.*`) unless the public ABI surface intentionally
  expands.
- `qualirs.toml` is the structural-quality config. It excludes vendored trees,
  `crates/fswtch-rs-sys/src/fallback.rs` (raw fallback ABI where binding-shape
  smells are expected), tests, and examples from analysis.

## Vendored / third-party — do not reformat or refactor

- `crates/fswtch-rs-src/freeswitch/` — FreeSWITCH headers.
- `crates/fswtch-rs-apm-sys/cpp/` — vendored WebRTC audio-processing C++.
- `crates/fswtch-rs-sys/src/fallback.rs` — raw fallback ABI declarations.
- A root-level `freeswitch/` tree, if present, is also vendored. The non-bundled
  local-include fallback in `crates/fswtch-rs-sys/build.rs`
  (`local_workspace_include_dirs`) expects `freeswitch/src/include` and sibling
  libs at the repo root; it is only reached when neither `bundled` nor
  `FREESWITCH_INCLUDE_DIR` is set.

## Publishing

Publish in dependency order (run focused checks first):

```sh
cargo publish -p fswtch-rs-src
cargo publish -p fswtch-rs-sys
cargo publish -p fswtch-rs-vad
cargo publish -p fswtch-rs-turn
cargo publish -p fswtch-rs
cargo publish -p fswtch-rs-apm-sys
cargo publish -p fswtch-rs-apm
cargo publish -p fswtch-rs-rt
```

`fswtch-rs-tinyasr` is not publishable while `tinyasr` is a git-only dependency:
`cargo publish` requires a version requirement on every dependency (the crates.io
0.1.0 is GPL-3.0-or-later), so it is left out of `release.yml` until an Apache-2.0
`tinyasr` release is on crates.io.

`fswtch-rs`'s dev-dependency on `fswtch-rs-apm` is deliberately **path-only
(no `version`)**: `fswtch-rs-apm` dev-depends back on `fswtch-rs`, and giving
the first one a version makes the two un-publishable — whichever is published
first fails its verify build resolving the other. Cargo drops path-only dev
dependencies from the published manifest, which breaks the cycle. Do not "fix"
this by adding a version.
