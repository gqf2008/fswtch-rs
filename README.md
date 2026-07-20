# fswtch

[![Crates.io Version](https://img.shields.io/crates/v/fswtch)](https://crates.io/crates/fswtch)
[![fswtch-sys](https://img.shields.io/crates/v/fswtch-sys?label=fswtch-sys)](https://crates.io/crates/fswtch-sys)

Rust bindings and helper APIs for writing FreeSWITCH modules.

This workspace contains seven crates. The library crates (`fswtch`,
`fswtch-sys`, `fswtch-src`, `fswtch-apm`, `fswtch-apm-sys`) are published to
crates.io; the two deployable modules are not.

- `fswtch`: safe-ish helpers for module exports, module interface creation, API command registration, stream writes, status conversion, and example logging.
- `fswtch-sys`: raw FreeSWITCH ABI bindings generated with bindgen.
- `fswtch-src`: packaged FreeSWITCH headers used by default bundled builds.
- `fswtch-apm`: safe Rust wrappers over the vendored WebRTC audio-processing C++ (AEC3 / high-pass filter / noise suppressor / AGC2); see [`## fswtch-apm`](#fswtch-apm).
- `fswtch-apm-sys`: raw generated bindings to the vendored WebRTC audio-processing C++.
- `fswtch-unicast` (under `crates/`): deployable cdylib endpoint module that bridges a call's media over a single raw-PCM UDP socket — the single-channel UDP-media analogue of FreeSWITCH's built-in `mod_unicast`.
- `ai-agent-seat`: deployable cdylib endpoint module — an in-process AI agent seat (audio-native LLM + TTS, kameo actors, mimalloc allocator). This is the workspace **root package**: its `src/` lives at the repo root, and `cargo build` with no `-p` builds `libai_agent_seat.so`.

## Wrapper API

The `fswtch` crate provides a higher-level layer over the raw FreeSWITCH ABI. It covers the parts every module needs first and is organized into focused subsystems.

Core (session, channel, caller):

- `module_exports!` declares the exported FreeSWITCH module table.
- `module_load!` generates the FreeSWITCH load callback while giving the body a `ModuleBuilder`.
- `Module::add_api`, `Module::add_application`, and `Module::add_chat_application` register common FreeSWITCH interfaces without hand-writing interface allocation and field assignment. (Endpoint interfaces are registered via `ModuleBuilder::endpoint` — see Endpoint IO below.)
- `ModuleBuilder` chains module and interface registration in load callbacks.
- `api_callback!`, `app_callback!`, and `chat_callback!` generate FreeSWITCH ABI callbacks while giving the callback body typed wrapper values.
- `Session` and `SessionGuard` wrap common application callback operations such as answering, sleeping, and file playback. `Session::from_raw` bridges from a raw `switch_core_session_t` pointer; `SessionGuard::locate` looks up a session by UUID and read-locks it (RAII unlock on drop).
- `Channel` exposes channel state, hangup cause helpers (`cause_to_str`, `str_to_cause`), call-state round-trip (`callstate_to_str`, `str_to_callstate`, `Channel::set_callstate`), presence (`Channel::presence`), and channel variable get/set over a live session.
- `CallerProfile` reads caller-profile fields such as `username` and `caller_id_number`.
- `command_text` converts nullable FreeSWITCH callback command pointers into trimmed Rust strings.
- Core helpers `get_domain`, `get_hostname`, `get_switchname`, `get_uuid`, `get_variable`, `set_variable`, `session_count`, `uptime`, `sessions_per_second`, and the batch-hangup family `hupall` / `hupall_endpoint` / `hupall_matching_var` / `hupall_matching_vars` (selected by `HupType`) read and write core/global state from Rust strings.

Events:

- `Event`, `EventRef`, and `EventBinder` wrap custom event creation, headers, firing, cleanup, and inbound event header reads while accepting Rust strings. `Event::new(EventType)` creates a typed event; `Event::custom(subclass)` creates a `CUSTOM` subclass event. `EventBinder::bind` registers an `event_callback!`-generated function for a specific event node; `bind_permanent` registers a non-removable subscription.
- `event_callback!` generates a FreeSWITCH event callback that wraps the raw event pointer in an `EventRef` for a safe body.
- `channel_permission_clear`, `channel_permission_modify`, and `channel_permission_verify` gate event-channel publishing; `event_running` reports whether the event subsystem is up.

Media (codec, timer, media bug, resample, VAD, video, jitter buffer):

- `Codec` wraps `switch_codec` initialization and negotiation.
- `Timer` wraps `switch_timer` over a named interval.
- `MediaBugConfig`, `MediaBugFlags`, `MediaBugHandler`, `MediaFrame`, and `attach_media_bug` provide a higher-level media bug API for bidirectional read/write audio stream callbacks and read/write replacement hooks.
- `Resample` and the `Agc`/`AgcConfig` types wrap the resampler and automatic-gain-control interfaces; `StreamingResample` is a streaming resampler with an integer-ratio linear-interpolation fast path and zero per-frame allocation. Helpers like `change_sln_volume`, `mux_channels`, `merge_sln`, `unmerge_sln`, `short_to_float`, `float_to_short`, `calc_buffer_size`, `generate_sln_silence`, and `swap_linear` operate on SLN PCM frames.
- `Vad`, `VadState`, `VadEngine` (`FreeSwitch` or, behind the `earshot` feature, the neural `Earshot` engine), `SpeechSegment`, and `snap_segments` feed PCM frames to FreeSWITCH's voice activity detector and report silence/speech with energy-snapped segment bounds.
- `Chromakey`, `Color`, `Image`, and `ImageFormat` wrap video frame helpers for image overlay and chromakey setup.
- `JitterBuffer`, `JitterBufferConfig`, `JbFrames`, `JbFlag`, and `JbKind` configure and drive the jitter buffer.

Audio DSP (`dsp` module):

- `SampleRateConverter` is a streaming rubato-backed converter (i16 in/out); `rms` is a SIMD-optimized RMS helper; `Agc` applies in-place automatic gain control; `PcmFrame` aliases a mono i16 frame; `PIPELINE_SAMPLE_RATE` (16 kHz) and `TELEPHONY_SAMPLE_RATE` (8 kHz) are the canonical rate constants.
- `DenoiseStage` (behind the `denoise` feature) wraps RNNoise (nnnoiseless) AI denoising.

Codec-DSP extras:

- `Plc` wraps packet-loss concealment (`rx` feeds received frames, `fillin` generates concealment audio).
- `SpeexEcho`, `SpeexPreprocess`, and `SpeexResampler` wrap the Speex echo canceller, preprocessor (denoise/AGC/VAD/residual-echo suppression), and resampler.
- `KalmanEstimator` and `CusumDetector` smooth noisy measurements and detect slow-link conditions (`is_slow_link` combines a packet-loss estimator with an RTT estimator).
- `Packetizer` and `BitstreamType` wrap video NAL packetization for H.264 / VP8 / VP9 bitstreams.

IVR:

- `park` and `record_file` wrap the common IVR application entry points.
- `execute_application` runs a dialplan application on a `Session`; `execute_application_async(uuid, app, arg)` is the free-function variant that sends an application to a session by UUID via `sendmsg`.

Storage (core_db, limit, file):

- `CoreDb`, `Stmt`, `StmtRows`, and `TableRows` wrap the in-memory SQLite (`switch_core_db`) handle with bound-parameter INSERT, SELECT iteration, `column_text` reads, convenience openers (`open_file` / `open_in_memory`), retrying execution (`persistant_execute` / `persistant_execute_trans`), the create-if-absent pattern (`test_reactive`), and whole-result-set reads (`get_table`). `cache_db_type` / `CacheDbType` report the runtime database backend.
- `limit` exposes `incr`, `release`, `reset`, `interval_reset`, `usage`, `status`, `fire_event`, and `backend` over FreeSWITCH's limit backends.
- `file_remove`, `file_rename`, and `file_exists` wrap FreeSWITCH's pool-backed file operations.

Utilities (buffer, regex, utils, console):

- `Buffer` wraps `switch_buffer` with write/peek/read, `toss`, and `inuse`/`len`/`freespace` accounting.
- `Regex`, `RegexMatch`, and `CaptureCallback` wrap PCRE2 (`switch_regex`) with `compile`, `matches`, `is_match`, and capture iteration; free functions `is_match` and `is_match_partial` are available for one-shot checks.
- `utils` provides `escape_string`, `format_number`, `url_encode`, and `find_end_paren` string utilities.
- `console` exposes `complete`, `execute`, `execute_api` (separated cmd/arg + optional session, over `switch_api_execute`), `expand_alias`, `CompletionFunc`, and `CompletionMatches` for console completion and alias expansion.

Networking (RTP, ACL, NAT):

- `Rtp`, `RtpConfig`, and `request_port` wrap `switch_rtp` session creation and port allocation.
- `NetworkList` and `AclVerdict` wrap `switch_network_list` (the programmatic face of `acl.conf.xml`): CIDR / host-mask rules with a default allow/deny, longest-prefix-match validation over IPv4/IPv6.
- `nat_*` functions (`nat_init`, `nat_add_mapping`, `nat_del_mapping`, `nat_type_str`, …) wrap the NAT-traversal (UPnP / NAT-PMP) port-mapping lifecycle.

Scheduling:

- `scheduler` exposes `TaskHandler`, `spawn`, `start`, `stop`, `cancel_group`, `TaskConfig`, `TaskFlags`, and `TaskHandle` over FreeSWITCH's background task scheduler.

Endpoint IO:

- `endpoint` exposes `EndpointIoBuilder`, `Frame`, `FrameMut`, `IoFlags`, `SessionMessage`, `Dtmf`, and `DtmfSource` for endpoint I/O routine table construction and inbound frame/DTMF handling.

Memory:

- `Pool` wraps `switch_memory_pool_t` allocation and lifetimes.

Logging, status, stream, and XML helpers (shared across subsystems):

- `Status`, `SwitchError`, and `status_to_result` convert common FreeSWITCH status handling into Rust `Result` values.
- `LogLevel`, `log`, and convenience helpers such as `log_info`, `log_warning`, `log_error`, and `log_debug1` through `log_debug10` route module logs through FreeSWITCH logging.
- `Stream` and `ApiStream` wrap `switch_stream_handle_t` for byte and string responses.
- `XmlConfig` and `XmlNode` wrap FreeSWITCH XML config loading and traversal.
- Module registration, media bug config, session playback, XML helpers, and event helpers convert Rust strings to C strings inside `fswtch`.

cJSON is intentionally not wrapped. Use Rust `serde_json` for JSON in modules; anything not yet wrapped is an internal `fswtch::sys` detail and is NOT part of the public API.

The raw `fswtch-sys` crate is deliberately hidden: `fswtch::sys` is `pub(crate)`, no `*-sys` type appears in any documented signature, all `#[macro_export]` macros expand to `sys`-free code, and the module-interface table is built through the `#[doc(hidden)]` `__ModuleFunctionTable` wrapper. Examples use only the safe wrappers + macros — endpoint I/O routine tables (`EndpointIoBuilder::build::<T>()`), lifecycle callbacks (`module_exports!` with `-> fswtch::Status`), and state-change hooks (`EndpointIoRoutines::state_change`) all stay in safe Rust. Prefer adding focused safe helpers to `fswtch` over reaching for raw types.

Media bug handlers are owned by FreeSWITCH until the close callback. A module can implement `MediaBugHandler` to observe read and write frames, mutate replacement frames, or pull frames explicitly through `MediaBugContext`:

```rust
struct Meter;

impl fswtch::MediaBugHandler for Meter {
    fn on_read(
        &mut self,
        _ctx: &mut fswtch::MediaBugContext<'_>,
        frame: fswtch::MediaFrame<'_>,
    ) -> fswtch::MediaBugAction {
        fswtch::log_debug("mod_meter", format!("read {} bytes", frame.data_len()));
        fswtch::MediaBugAction::Continue
    }
}

let config = fswtch::MediaBugConfig::new(
    "mod_meter",
    "read-write",
    fswtch::MediaBugFlags::READ_STREAM
        | fswtch::MediaBugFlags::WRITE_STREAM
        | fswtch::MediaBugFlags::NO_PAUSE,
)?;

session.attach_media_bug(config, Meter)?;
```

`MediaBugHandler` (and `TaskHandler`) have required `Send` since 0.3.0: the boxed handler is moved from the registration thread to FreeSWITCH's per-session media thread. Handler state that is auto-`!Send` — e.g. types holding raw pointers, like the WebRTC DSP handles in `fswtch-apm` — must assert `Send`; see the `fswtch-apm` examples for the worked `unsafe impl Send` pattern.

## Subsystem coverage

| Subsystem | fswtch type(s) | Example |
| --- | --- | --- |
| Module / load interface | `module_exports!`, `module_load!`, `ModuleBuilder`, `Module` | [`mod_hello.rs`](crates/fswtch/examples/mod_hello.rs) |
| API / app / chat callbacks | `api_callback!`, `app_callback!`, `chat_callback!` | [`mod_api_suite.rs`](crates/fswtch/examples/mod_api_suite.rs) |
| Session | `Session`, `SessionGuard`, `SessionGuard::locate` | [`mod_app_playback_control.rs`](crates/fswtch/examples/mod_app_playback_control.rs) |
| Channel | `Channel`, `cause_to_str`, `str_to_cause`, `callstate_to_str`, `str_to_callstate` | [`mod_channel_vars.rs`](crates/fswtch/examples/mod_channel_vars.rs) |
| Caller profile | `CallerProfile` | [`mod_channel_vars.rs`](crates/fswtch/examples/mod_channel_vars.rs) |
| Core helpers | `get_domain`, `get_hostname`, `get_switchname`, `get_uuid`, `get_variable`, `set_variable`, `session_count`, `uptime`, `sessions_per_second` | [`mod_channel_vars.rs`](crates/fswtch/examples/mod_channel_vars.rs) |
| Batch hangup | `hupall`, `hupall_endpoint`, `hupall_matching_var`, `hupall_matching_vars`, `HupType` | — |
| Events | `Event`, `EventRef`, `EventBinder`, `event_callback!` | [`mod_event_listener.rs`](crates/fswtch/examples/mod_event_listener.rs) |
| Event firing | `Event` (create/fire) | [`mod_event_sink.rs`](crates/fswtch/examples/mod_event_sink.rs) |
| Codec | `Codec` | [`mod_media_bug_meter.rs`](crates/fswtch/examples/mod_media_bug_meter.rs) |
| Timer | `Timer` | [`mod_media_bug_meter.rs`](crates/fswtch/examples/mod_media_bug_meter.rs) |
| Media bug | `MediaBug`, `MediaBugConfig`, `MediaBugFlags`, `MediaBugHandler`, `Session::attach_media_bug` | [`mod_media_bug_meter.rs`](crates/fswtch/examples/mod_media_bug_meter.rs) |
| Resample / AGC | `Resample`, `StreamingResample`, `Agc`, `AgcConfig`, `change_sln_volume`, `mux_channels` | [`mod_stream_tools.rs`](crates/fswtch/examples/mod_stream_tools.rs) |
| VAD | `Vad`, `VadState`, `VadEngine`, `SpeechSegment`, `snap_segments` | — |
| Audio DSP | `SampleRateConverter`, `rms`, `Agc` (`dsp`), `DenoiseStage` (`denoise` feature) | — |
| PLC | `Plc` | — |
| Speex DSP | `SpeexEcho`, `SpeexPreprocess`, `SpeexResampler` | — |
| Estimators | `KalmanEstimator`, `CusumDetector`, `is_slow_link` | — |
| Packetizer | `Packetizer`, `BitstreamType` | [`mod_endpoint_skeleton.rs`](crates/fswtch/examples/mod_endpoint_skeleton.rs) |
| Video | `Chromakey`, `Color`, `Image`, `ImageFormat` | [`mod_endpoint_skeleton.rs`](crates/fswtch/examples/mod_endpoint_skeleton.rs) |
| Jitter buffer | `JitterBuffer`, `JitterBufferConfig`, `JbFrames`, `JbFlag`, `JbKind` | [`mod_endpoint_skeleton.rs`](crates/fswtch/examples/mod_endpoint_skeleton.rs) |
| IVR | `park`, `record_file`, `execute_application`, `execute_application_async` | [`mod_app_playback_control.rs`](crates/fswtch/examples/mod_app_playback_control.rs) |
| Core DB (SQLite) | `CoreDb`, `Stmt`, `StmtRows`, `TableRows`, `CacheDbType`, `cache_db_type` | [`mod_db_lookup.rs`](crates/fswtch/examples/mod_db_lookup.rs) |
| Limit | `limit::incr`, `release`, `reset`, `usage`, `fire_event`, `backend` | [`mod_rate_limiter.rs`](crates/fswtch/examples/mod_rate_limiter.rs) |
| File ops | `file_remove`, `file_rename`, `file_exists` | — |
| Buffer | `Buffer` | [`mod_buffer_demo.rs`](crates/fswtch/examples/mod_buffer_demo.rs) |
| Regex (PCRE2) | `Regex`, `RegexMatch`, `CaptureCallback`, `is_match` | [`mod_regex_match.rs`](crates/fswtch/examples/mod_regex_match.rs) |
| Utils | `escape_string`, `format_number`, `url_encode`, `find_end_paren` | [`mod_utils_demo.rs`](crates/fswtch/examples/mod_utils_demo.rs) |
| Console | `complete`, `execute`, `execute_api`, `expand_alias`, `CompletionFunc`, `CompletionMatches` | [`mod_lifecycle.rs`](crates/fswtch/examples/mod_lifecycle.rs) |
| RTP | `Rtp`, `RtpConfig`, `request_port` | [`mod_remote_vad.rs`](crates/fswtch/examples/mod_remote_vad.rs) |
| ACL / network list | `NetworkList`, `AclVerdict` | — |
| NAT traversal | `nat_init`, `nat_add_mapping`, `nat_del_mapping`, `nat_type_str` | — |
| Scheduler | `TaskHandler`, `spawn`, `TaskConfig`, `TaskHandle`, `cancel_group` | [`mod_scheduler_task.rs`](crates/fswtch/examples/mod_scheduler_task.rs) |
| Endpoint IO | `EndpointIoBuilder`, `Frame`, `FrameMut`, `IoFlags`, `SessionMessage`, `Dtmf` | [`mod_endpoint_skeleton.rs`](crates/fswtch/examples/mod_endpoint_skeleton.rs) |
| Memory pool | `Pool` | [`mod_endpoint_skeleton.rs`](crates/fswtch/examples/mod_endpoint_skeleton.rs) |
| Status / Result | `Status`, `SwitchError`, `status_to_result`, `Cause` | [`mod_hello.rs`](crates/fswtch/examples/mod_hello.rs) |
| Logging | `LogLevel`, `log`, `log_info` .. `log_debug10` | [`mod_hello.rs`](crates/fswtch/examples/mod_hello.rs) |
| Stream | `Stream`, `ApiStream` | [`mod_stream_tools.rs`](crates/fswtch/examples/mod_stream_tools.rs) |
| XML config | `XmlConfig`, `XmlNode` | [`mod_config_xml.rs`](crates/fswtch/examples/mod_config_xml.rs) |

cJSON is intentionally not wrapped; use `serde_json` from modules. The raw `fswtch-sys` types are an internal (`pub(crate)`) implementation detail and are not part of the public API.

## fswtch-apm

The `fswtch-apm` crate (companion to `fswtch`) provides safe Rust wrappers over the vendored WebRTC audio-processing C++ tree: `EchoCanceller3` (AEC3), `HighPassFilter`, `NoiseSuppressor`, and `GainController2` (AGC2). Each is an owned, RAII handle over the raw `extern "C"` ABI in `fswtch-apm-sys` (`NonNull` handle, `Drop` frees the C object, `# Safety` contracts on public `unsafe fn`) — the same conventions as the `fswtch` wrappers.

A typical module consumes them from inside a `MediaBugHandler`: the handler holds the DSP state and feeds far-end render / near-end capture frames per 10 ms media-bug callback. Because the WebRTC C++ state is mutated through `&self`-shaped accessors and is not thread-safe, the DSP handles are deliberately `!Send`/`!Sync`; handler state that embeds them must assert `Send` (sound because each media bug's callbacks are serialized by the trampoline on FreeSWITCH's per-session media thread, and the handler is reached via `&mut self`, not shared). See [`mod_aec3.rs`](crates/fswtch-apm/examples/mod_aec3.rs) and [`mod_apm.rs`](crates/fswtch-apm/examples/mod_apm.rs).

## Build

Default builds use the bundled FreeSWITCH headers from `fswtch-src`:

```sh
cargo check -p fswtch-sys
cargo check -p fswtch --examples
cargo check -p fswtch-apm --examples
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets
```

The default `bundled` feature only generates Rust bindings from packaged headers. It does not compile or statically link FreeSWITCH.

### Features

`fswtch`'s default feature set is `["bundled", "denoise", "earshot"]`:

- `bundled` — generate bindings from the headers packaged by `fswtch-src` (no system FreeSWITCH needed). On by default; disable with `--no-default-features` and combine with the `bindgen` flow below to generate from a local install.
- `denoise` — AI denoising via `nnnoiseless` (RNNoise), exposing `fswtch::dsp::DenoiseStage`. On by default; disable with `--no-default-features` to drop the `nnnoiseless` dependency.
- `earshot` — the neural VAD engine `VadEngine::Earshot` (pure-Rust, 16 kHz model). On by default; disable to ship only the FreeSWITCH engine. (The FreeSWITCH engine is always compiled, so `Vad` always references `switch_vad_*` symbols — the `Vad`-level earshot path is not FreeSWITCH-link-free; see the `vad.rs` module docs.)
- `live_fs` — enables unit tests that call into the live FreeSWITCH C API. These tests cannot link in the headers-only `bundled` build (no freeswitch library is linked); enable `live_fs` only when a real FreeSWITCH build is available via `FREESWITCH_LIB_DIR` or pkg-config.

The declared MSRV is **Rust 1.87** (`crates/fswtch` sets `rust-version = "1.87"`), required by the `earshot` dependency and `usize::is_multiple_of`.

### Deployable modules

The two deployable modules are cdylibs whose final `cargo build` links FreeSWITCH's `switch_*` symbols — so a build only succeeds when a real FreeSWITCH link library is present. `cargo check` (no link) always works under the default `bundled` build.

```sh
cargo build -p fswtch-unicast --release   # → target/release/libfswtch_unicast.so
cargo build -p ai-agent-seat --release    # → target/release/libai_agent_seat.so
```

`cargo build` with no `-p` builds the workspace root package (`ai-agent-seat`).

### Bindings from a local FreeSWITCH install

To generate bindings from a configured local FreeSWITCH install:

```sh
FREESWITCH_INCLUDE_DIR=/usr/include/freeswitch \
  cargo check -p fswtch-sys --no-default-features --features bindgen
```

If link metadata is not available through `pkg-config`, set the library directory explicitly:

```sh
FREESWITCH_LIB_DIR=/usr/lib/freeswitch cargo build
```

Set `FREESWITCH_NO_PKG_CONFIG=1` to disable `pkg-config` probing.

## Module Shape

A minimal module exports a FreeSWITCH load callback:

```rust
fswtch::module_exports! {
    module = mod_hello,
    load = switch_module_load,
}
```

Use `module_load!` to create the typed load callback and register one or more APIs:

```rust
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

Examples use `fswtch::log_info` and `fswtch::log_error`, which route through FreeSWITCH logging.

## Examples

All `fswtch` examples live in `crates/fswtch/examples` and are compiled as FreeSWITCH modules.

Basic module and API patterns:

- `mod_hello`: minimal API command.
- `mod_api_suite`: multiple API commands in one module.
- `mod_stream_tools`: stream responses and command argument parsing.
- `mod_lifecycle`: load, runtime, and shutdown callbacks.
- `mod_utils_demo`: `escape_string`, `format_number`, `url_encode`, `find_end_paren`.
- `mod_channel_vars`: channel variables, caller profile, and core helpers.

Operational and integration patterns:

- `mod_async_job_queue`: background worker queue with bounded result history.
- `mod_event_sink`: JSON-to-custom-event bridge.
- `mod_event_listener`: inbound custom-event subscription via `EventBinder` / `event_callback!`.
- `mod_http_webhook`: queued plain HTTP webhook delivery.
- `mod_registration_check`: async registration validation and custom event emission.
- `mod_rate_limiter`: token-bucket style API rate limiting with bounded cardinality.
- `mod_metrics`: Prometheus-style metrics output with bounded cardinality.
- `mod_config_xml`: FreeSWITCH XML config loading and reload.
- `mod_db_lookup`: in-memory SQLite lookup via `CoreDb` / `Stmt`.
- `mod_cdr_enricher`: CDR JSON enrichment and custom event emission.
- `mod_buffer_demo`: `switch_buffer` read/write/toss accounting.
- `mod_regex_match`: PCRE2 compile / match / capture iteration.
- `mod_scheduler_task`: background scheduler task with cancellation.

FreeSWITCH interface skeletons:

- `mod_app_playback_control`: dialplan application interface that answers and plays a supplied target.
- `mod_media_bug_meter`: media bug application that counts observed read/write-stream audio frames.
- `mod_endpoint_skeleton`: endpoint interface registration skeleton (video + jitter buffer).
- `mod_chatbot_bridge`: chat application interface that emits chatbot bridge events.
- `mod_remote_vad`: async websocket VAD worker with custom event reporting.

Audio processing (`fswtch-apm` crate, in `crates/fswtch-apm/examples`):

- `mod_aec3`: WebRTC AEC3 echo canceller as a read/write media bug (far-end render + near-end capture).
- `mod_apm`: full WebRTC APM chain (HPF → AEC3 → NS → AGC2) as a media bug.

## Production Notes

The examples are production-oriented examples, not drop-in production services. Before deploying a module, review:

- Session lifetime and locking for any work that touches a live `switch_core_session_t` outside the original callback.
- Backpressure and queue limits for background work.
- Timeout and retry policy for network integrations.
- Secret handling for API keys and webhook credentials.
- Cardinality limits for metrics, rate limiters, and per-call state.
- Cleanup and ownership rules for FreeSWITCH events, media bugs, XML roots, and allocated user data.

Unsafe blocks are kept small and local to FFI operations. Public unsafe APIs in the wrapper should document a `# Safety` contract.

## Repository Layout

- Root package `ai-agent-seat` (`src/` at the repo root): in-process FreeSWITCH AI agent seat cdylib module.
- `crates/fswtch`: wrapper API and compile-checked Rust module examples.
- `crates/fswtch-sys`: raw generated FreeSWITCH bindings and bindgen build script.
- `crates/fswtch-src`: packaged FreeSWITCH headers.
- `crates/fswtch-apm`: safe wrappers over the vendored WebRTC audio-processing C++.
- `crates/fswtch-apm-sys`: raw generated bindings to the vendored WebRTC audio-processing C++.
- `crates/fswtch-unicast`: deployable cdylib endpoint module bridging call media over a single raw-PCM UDP socket.

The vendored FreeSWITCH headers (`crates/fswtch-src/freeswitch/`) and the vendored WebRTC audio-processing C++ (`crates/fswtch-apm-sys/cpp/`) are third-party inputs. Avoid reformatting or refactoring them unless intentionally updating vendored content.
