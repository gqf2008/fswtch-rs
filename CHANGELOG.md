# Changelog

All notable changes to this workspace.

## Unreleased

- **New crate `fswtch-rs-tinyasr`**: standalone speech recognition wrapping the
  [`tinyasr`](https://github.com/dkaraush/tinyasr) crate (Zipformer2 INT4 transducer, 75
  languages, pure Rust, no ML runtime, no FreeSWITCH symbols). `AsrModels` loads a model
  directory (`*.tzf` recognizer, `silero_vad.onnx`, optional `tinylid.bin` and
  `tinypar.tpar`) or the same as bytes, rejects a language code the model does not have (an
  error listing the model's languages), and offers tinylid language detection
  (`detect_language`; when there is speech it is always one of the model's languages, so
  check `prob` for confidence). `AsrSession` is the live session over 16 kHz mono audio
  (`push`, `push_i16` for FreeSWITCH-style frames, `finish`): it returns tinyasr's `Event`s
  and keeps `committed_text` / `partial_text` / `text` up to date. `transcribe` /
  `transcribe_i16` / `transcribe_in` run the full-context pass over a finished recording
  (`Transcript { words, text, lang }`). Models are downloaded from Hugging Face
  (TelegramMessenger/TinyASR), not vendored; model tests run when `FSWTCH_RS_TINYASR_DIR` is
  set. The recognizer comes from the new `fswtch-rs-tinyasr-src` crate: upstream tinyasr's
  Apache-2.0 source (commit `c2e03f26`) copied verbatim into the workspace — crates.io
  `tinyasr` 0.1.0 is GPL-3.0-or-later and the upstream git repository carries ~2 GB of model
  files, so neither is depended on. Because `cargo publish` refuses a
  dependency without a version requirement, `fswtch-rs-tinyasr` is left out of the release
  publish loop until an Apache-2.0 `tinyasr` release is on crates.io.

## 0.19.0

- **New crate `fswtch-rs-turn`**: standalone streaming turn-taking inference over the
  `isocue/isocue-turn-adapt` ONNX graph (`conv.dyad_turn_adapt.v1`) in pure Rust — no ML
  runtime (no ONNX Runtime, no candle), no FreeSWITCH symbols, no dependency on `fswtch-rs`
  or `fswtch-rs-vad`. `TurnAdaptModel::from_file` / `from_onnx_bytes` read `model_fp32.onnx`
  or `model_int8.onnx` straight from their protobuf (the graph contract is checked against
  the model metadata) and execute the graph with a small interpreter of the operators it
  uses. `TurnAdapt::push(user, partner)` / `push_stereo` take 16 kHz float32 mono audio per
  side — interleaved 10 ms hops of 160 samples per side, the user's audio being the clock —
  and return a `TurnStep` per hop with `take_floor`, `floor_elsewhere`, `user_speech` and
  `partner_speech`. State tensors start at zero, live only in the stream, and `reset()`
  clears them; one `Arc<TurnAdaptModel>` serves any number of streams. The SDK's reply
  policy is ported too: `TurnPolicy` (`TurnPolicyParams`: `threshold` 0.7, `action_delay_ms`
  200, `timeout_ms` 2000, `pause_start_threshold` 0.5) consumes the rows and returns each
  changed `TurnDecision` — `track_id`, `step_idx`, `pts_us`, `pause_us`, the row's
  probabilities and a `TurnEvent` (`Wait` / `TakeFloor` / `BackchannelHold`);
  `push_track(track_id, rows)` lets one policy serve several streams;
  `TurnAdapt::push_with_policy` / `push_stereo_with_policy` chain inference and policy.
  Audio support matches the SDK's runner: `TurnAdapt::push_resampled` down-mixes channels
  and converts any rate with the public stateful `Resampler` (polyphase windowed sinc,
  chunk-invariant); `TurnAdapt::push_live(user, partner, now_us)` applies the SDK's live
  rules (silence for a user track more than 200 ms overdue, a skip for partner audio that
  stays 200 ms ahead), `cut_partner()` drops waiting partner audio and `advance_clock(steps)`
  moves the step counter over a gap. Tensor buffers are shared behind an `Arc`, so the
  shape-only operators and `Tensor::clone` no longer copy values. Golden tests compare 100 steps
  against ONNX Runtime rows and run when `FSWTCH_RS_TURN_MODEL` names a model file; the
  policy tests replay the embedded golden rows and the SDK's transition expectations without
  weights. Performance: ~0.3 ms per 10 ms step (release, Apple Silicon; fp32 ~310 µs, INT8
  ~330 µs — on par with ONNX Runtime's single-thread CPU kernels), ~2 ms to load, 74 KB of
  state per stream.
- All eight crates move to 0.19.0 together (a new crate cannot be published under the
  already-released 0.18.0 tag).

## 0.18.0

- **Breaking default (`fswtch-rs-vad`): the default engine is now Silero VAD (v5/v6, 16 kHz
  branch) in pure Rust; the FireRedVAD / candle engine is kept behind the new opt-in
  `firered` feature.** The `silero` (default) feature reads `silero_vad.onnx` directly — an
  ONNX protobuf weight reader plus the Silero inference graph (STFT conv → magnitude → 4
  convs → LSTM → linear → sigmoid) ported from tinyasr's `onnx.rs` + `vad.rs`, with a small
  dense-matrix kernel and no ML runtime. Candle / kaldi-native-fbank / serde are only pulled
  in when `firered` is enabled.
  - Default build: `FireRedVad` is replaced by `SileroVad` (`new` / `new_with_params` take
    the `silero_vad.onnx` path or a directory containing it; `from_onnx_bytes` /
    `from_onnx_bytes_with_params` load the bytes directly; `new_with_device` / `device` are
    Silero-absent). The model chunk is **512 samples (32 ms)**; `SileroVad::new` uses the new
    `VadParams::silero_default()` (6 / 12 chunks ≈ 192 ms / 384 ms).
  - `firered` feature: restores `FireRedVad`, its 400-sample (25 ms) frame contract and the
    original `VadParams::default()` (8 / 15 frames); `metal` now implies `firered`. Their
    modules are public again as `config`, `conv`, `model`, `processor`, `tensor_utils`, and
    the candle-based helpers as `firered_audio` (the public `audio` module is the new
    candle-free `Vec<f32>` windowed-sinc resampler + symphonia decode). FireRed also gains
    shared-model sessions matching Silero: `FireRedModel::from_path` /
    `from_path_with_device`, `FireRedVad::from_model(Arc<FireRedModel>, params)`,
    `FireRedVad::model` and `FireRedVad::shared_model`.
  - Both engines share `VadEvent`, `SpeechClip`, `VadParams` and the pure-Rust endpoint
    state machine, so enabling `firered` next to the default `silero` compiles both.
  - `SileroModel` / `VadState` / `CHUNK` / `SAMPLE_RATE` / `FRAME_LENGTH_SAMPLE` are exported
    under `silero` for callers that want per-chunk probabilities. One loaded model can drive
    many concurrent sessions (`SileroModel` is `Send + Sync`, `chunk` takes `&self`): add
    `SileroModel::from_file`, `SileroVad::from_model(Arc<SileroModel>, params)`,
    `SileroVad::model` and `SileroVad::shared_model`.
  - `fswtch_rs_vad::audio` helpers take the encoded bytes by value
    (`decode_audio_to_mono(Vec<u8>)`, `resample_audio_from_bytes(Vec<u8>, _)`) instead of
    copying them, and return an error when no packet could be decoded (a corrupt tail is
    still tolerated, keeping the audio decoded so far). Runtime retuning
    (`SileroVad::set_voice_ms` / `set_silence_ms`) is clamped to the same 10 000-frame bound
    as `VadParams::validate`.
- **Breaking (`fswtch-rs`): earshot moved to `fswtch-rs-vad`; the optional neural VAD engine of
  `fswtch_rs::Vad` is now Silero.** `VadEngine::Earshot` and the `earshot` feature/dependency
  are removed from `fswtch-rs`. `fswtch-rs-vad` gains a default-on `earshot` feature with
  `EarshotVad`, `EARSHOT_FRAME_LENGTH_SAMPLE` / `EARSHOT_SAMPLE_RATE` and
  `VadParams::earshot_default()` (16 ms frames; the old hysteresis maps to 13 / 32 frames with
  `end_silence_ratio = 1.0`), using the shared `VadEvent`/`SpeechClip` endpoint pipeline.
  - New `VadEngine::Silero(Arc<fswtch_rs_vad::SileroModel>)` behind the default `silero`
    feature of `fswtch-rs` (optional dependency on `fswtch-rs-vad`, `default-features = false`,
    `features = ["silero"]`). Load the model once with `SileroModel::from_file` (or
    `from_onnx`) and share the `Arc` across concurrent `Vad` sessions.
  - `VadEngine` is no longer `Copy` (it holds the shared model handle); it still implements
    `Clone`, `Debug`, `PartialEq`/`Eq` (Silero variants compare by `Arc::ptr_eq`) and `Default`
    (FreeSwitch). `Vad::process` maps Silero's `SpeechStarted`/`SpeechEnded` events onto
    `START_TALKING`/`TALKING`/`STOP_TALKING`; `set_mode` / `set_param("voice_ms" |
    "silence_ms" | "threshold")` map onto Silero's threshold and 32 ms chunk gates
    (`min_voice_frames`, `look_back_frames` with `end_silence_ratio = 1.0`).
  - Publish order changes: `fswtch-rs-vad` must be published before `fswtch-rs` (release
    workflow, docs and the `cargo package` CI patch updated).
- All seven crates move to 0.18.0 together.

## 0.17.0

- **Bundled headers upgraded to official FreeSWITCH v1.11.5.** `fswtch-rs-src`
  now ships `freeswitch/src/include`, `freeswitch/libs/apr/include` and
  `freeswitch/libs/libteletone/src` verbatim from the upstream `v1.11.5` tag
  (commit `4bd5e80`); the previous baseline was `v1.11.0`. The vendored
  speexdsp headers are unchanged (FreeSWITCH does not vendor speexdsp).
  `fswtch-rs-src`'s crate docs record the baseline for future upgrades.
- Bindgen results change accordingly: `switch_types.h` adds
  `SWITCH_EVENT_CERT_RELOAD` immediately before `SWITCH_EVENT_ALL`, so
  `SWITCH_EVENT_ALL` moves to 93 (was 92); new declarations appear for
  `switch_channel_expand_variables_callback` / `switch_expand_variables_cb_t`,
  `switch_loadable_module_dump_interface_allowlist`, `switch_is_ip_address`,
  and `switch_stun_packet_verify_integrity` (plus
  `SWITCH_STUN_ATTR_MESSAGE_INTEGRITY_SHA256`). `switch_core.h` gains
  `dtls_client_cert_verify_t` (outside the `switch_.*` allowlist, so it does
  not enter the bindings).
- **Breaking (`fswtch-rs-sys` bindings only):** `switch_image.h` now declares
  the image layer directly in the `switch_` namespace and `switch_vpx.h` is
  gone, so `sys::vpx_img_fmt_VPX_IMG_FMT_*` becomes
  `sys::switch_img_fmt_SWITCH_IMG_FMT_*`, `switch_img_raw_alloc` /
  `switch_img_raw_wrap` / `switch_img_raw_free` replace the old `vpx_img_*`
  declarations, and `switch_img_set_rect` moves from `switch_core_video.h` to
  `switch_image.h` with the same signature. Upstream also renumbered the
  packed `switch_img_fmt_t` discriminants (`SWITCH_IMAGE_ABI_VERSION` 4 → 5);
  the safe `ImageFormat::{NONE,I420,I42016}` values (0, 258, 2306) are
  unchanged. The safe `fswtch-rs` surface gains only
  `EventType::CERT_RELOAD`, but `EventType::ALL` is now 93, so modules must
  be built against the same 1.11.5 headers as the runtime they load into;
  `video.rs` was updated to the new sys names.
- Non-bundled builds (`FREESWITCH_INCLUDE_DIR`) now require FreeSWITCH
  v1.11.5-or-later headers: `fswtch-rs` references `SWITCH_EVENT_CERT_RELOAD`
  and the new `switch_img_fmt_*` names unconditionally, so pre-1.11.5
  configured headers no longer compile against this release.
- Verified with `cargo check --workspace --all-targets`, `cargo test
  --workspace` (135 passed), `cargo clippy --workspace --all-targets` and
  `cargo fmt --all --check`. All seven crates move to 0.17.0 together.

## 0.16.0

- **Breaking (default features):** `fswtch-rs-apm` now defaults to `aec3`
  only. The NS, HPF and full-AGC2 Rust APIs and C ABIs require the `ns` /
  `hpf` / `agc2` features; the `all` convenience feature re-enables the
  previous set. Downstream code that relied on the old default must opt in.
- Cargo features are forwarded to CMake, which only compiles the selected
  modules' C++ translation units and C ABIs. Disabling `ns` / `agc2` / `hpf`
  removes their sources (and, for AGC2, the RNN-VAD / pffft / rnnoise closure)
  from the build, cutting build time and archive size.
- CI checks the default AEC3 build, all features (49 APM tests), and each of
  `aec3` / `ns` / `agc2` / `hpf` in isolation, plus no-module compilation.
- The `mod_apm` example declares `required-features = ["aec3","ns","agc2","hpf"]`;
  `mod_aec3` requires `aec3` (the default).

## 0.15.0

Post-release review fixes for the new delay-estimator configuration.

- **Breaking (Rust):** `Aec3Error` is now `#[non_exhaustive]` and gains
  `ExternalDelayNotSet` and `FrameOrder`; downstream exhaustive matches need a
  wildcard/extra arms. The severity matches a minor release because the new
  external-estimator contract needs distinct errors.
- The v1 C ABI remains layout- and entry-point-compatible.

- Reject delay configs that could index the render-delay buffer out of bounds:
  `default_delay` and `delay_headroom_samples` are checked against the buffer
  capacity (`24 * num_filters + 33` blocks), `fixed_capture_delay_samples` is
  capped at 5000, `down_sampling_factor` must be 4 or 8, and the selection
  thresholds must be in `[1, 250]` with `initial <= converged`. WebRTC only
  `RTC_DCHECK`s several of these (compiled out in Release).
- Clamp `fswtch_aec3_set_audio_buffer_delay` to the same capacity, so negative
  or oversized hints cannot store negative circular-buffer indices.
- External-estimator mode now enforces its contract in the C ABI:
  `process_capture` returns the new `FSWTCH_AEC3_E_NO_DELAY` (mapped to
  `Aec3Error::ExternalDelayNotSet`) until `set_delay` is called, and
  `FSWTCH_AEC3_E_ORDER` (mapped to `Aec3Error::FrameOrder`) unless render and
  capture calls alternate one-to-one. This also covers handles adopted through
  `from_raw`; without it WebRTC would skip echo removal or skew the delay.
- The long-delay clamp test now verifies both bounds through
  `get_metrics().delay_ms`; the acceptance tests are split so libtest
  parallelizes. APM suite: 49 tests.
- Docs: header status codes, external-mode pairing contract, buffer-capacity
  limits, and clamping wording.

## 0.14.0

- **AEC3 delay-estimator configuration is now exposed.** New C ABI
  `fswtch_aec3_config_v2_t`, `fswtch_aec3_default_config_v2()`,
  `fswtch_aec3_create_v2()`, and `fswtch_aec3_config_v2_abi_version()` add
  `EchoCanceller3Config::Delay`: `default_delay`, `down_sampling_factor`,
  `num_filters`, `hysteresis_limit_blocks`, `fixed_capture_delay_samples`,
  `estimate_smoothing`, `estimate_smoothing_delay_found`,
  `candidate_detection_threshold`, the initial/converged selection thresholds,
  and `use_external_delay_estimator`. The v1 struct and
  `fswtch_aec3_create()` are unchanged; a NULL v1 config is sample-identical to
  the v2 defaults (tested).
- The safe `Config` gains matching builder methods. `set_delay` is documented
  as a hint, not the estimator configuration.
- Long-delay acceptance (16 kHz mono, echo gain 0.35, 20 s, ERLE over 8-20 s):
  with 32/32 filter blocks, 512-sample headroom, and `delay_num_filters(32)`,
  600 ms and 1100 ms paths both reach **62.9 dB ERLE** and process at
  ~0.87 ms/frame in a debug build. Reproduce with
  `cargo test -p fswtch-rs-apm long_delay_cancellation_600_and_1100ms -- --nocapture`.

## 0.13.1

Post-release review fixes (no public Rust API changes):

- AEC3 C ABI now rejects sample rates other than 16/32/48 kHz. An 8 kHz request
  could construct zero-band internals and crash on the first process call.
- AGC2 C ABI: construct `GainController2` as enabled when driving it directly,
  seed `fswtch_agc2_full_config_default` from upstream's own defaults, validate
  through `GainController2::Validate` plus finite/range/overflow caps, and skip
  the `Analyze` frame copy when the input-volume controller is disabled.
- CMake: escape the AppleDouble `._*` exclusion regex so macOS resource-fork
  files cannot be compiled.
- CI: the crate-size gate picks the newest `.crate` instead of an arbitrary one.
- Docs: corrected APM test breakdown, the input-volume `0` sentinel semantics,
  aarch64 vs pffft SIMD behavior, and removed stale Docker-smoke references.

## 0.13.0

Stable release of the narrowed WebRTC APM port. Same code as the intermediate
`0.13.0-alpha.1` prerelease (see below), promoted after the final validation pass:

- 16 kHz live FreeSWITCH media-path call through `mod_apm` (loopback bridge +
  tone): `rate=16000 ch=1`, 286-292 frames processed per call, no crash.
- The in-process `fswtch_apm_smoke` / `fswtch_aec3_smoke` remain green at
  16 kHz (ERLE 58.2 dB / 67.2 dB).
- Scope and exclusions are unchanged from alpha.1: AEC3, NS, full AGC2 with RNN
  VAD, HPF, real QMF/resampler; no unified `webrtc::AudioProcessing`, AGC1,
  AECM, GMM VAD, or RER.

## 0.13.0-alpha.1

Pre-release of the narrowed WebRTC APM port: AEC3, NS, full AGC2, and HPF.
The unified `webrtc::AudioProcessing` runtime, AGC1, AECM, GMM VAD, and RER
remain out of scope.

- Vendored WebRTC pinned to main `f08981a2` (2026-12-01), replacing the
  previous partial snapshot; the remaining upstream deltas are synced and the
  MSVC AVX2 lane-access patch is recorded under `cpp/patches/`.
- The two-band QMF used by AEC3 at 32 kHz is now the real WebRTC float
  `WebRtcSpl_AnalysisQMF`/`SynthesisQMF`; the previous shim was a simple
  even/odd deinterleave and did not implement the all-pass QMF. (At 16 kHz
  `AudioBuffer` uses a single band; at 48 kHz it uses the three-band filter
  bank.) A new 32 kHz internal test covers the QMF path; the public Rust
  wrapper still accepts 16/48 kHz only.
- The real `PushResampler` / `PushSincResampler` / `SincResampler` replace the
  copy/zero-fill shim, together with the upstream aligned-malloc helper.
- **Full AGC2:** the upstream `GainController2` with input volume controller,
  adaptive digital gain, saturation protector, clipping predictor, speech
  level estimator, RNN VAD, PFFFT, and the rnnoise weights. New safe `Agc2` /
  `Agc2Config` / `Agc2Error` Rust API over a new `fswtch_agc2_full_*` C ABI.
  The existing `GainController2` fixed-gain + limiter stage type is unchanged.
  AGC2 tuning is validated before it reaches the DSP: non-finite values are
  rejected (a NaN gain would otherwise reach the float -> int16 conversion),
  as are out-of-range input-volume settings and channel counts outside 1-2.
- `mod_apm` now runs the full `Agc2` in the media path (input-volume controller,
  adaptive digital gain, RNN VAD); its smoke keeps the default AGC2 config so
  the ERLE gate stays gain-neutral.
- WebRTC `LICENSE` / `PATENTS` / `AUTHORS`, `VENDORED_PIN`,
  `THIRD_PARTY_LICENSES.md`, and a third-party README are included.
- Existing stage APIs and C ABIs are unchanged.
- CI gains an Ubuntu `fswtch-rs-apm` lib-test job and a 10 MB crate-size gate.
- APM test suite: 38 tests (11 full-AGC2, 20 AEC3/NS/HPF/QMF incl. the 32 kHz QMF
  case, 5 legacy AGC2-stage, 2 API smoke). The `fswtch-rs-apm-sys` package is
  344 files / 364 KiB compressed.

Not in this alpha (tracked for the next release):

- No unified `webrtc::AudioProcessing` runtime, AGC1, AECM, GMM VAD, or RER.
- `EchoCanceller3` still accepts 16/48 kHz only; the real 32 kHz two-band QMF
  path is covered by an internal test. 16 kHz remains the primary deployment
  rate.

## 0.12.1

- VAD fixes found by review:
  - `speech_segments` no longer drops utterances when the caller's `frame_ms`
    spans more than one internal 16 ms earshot frame (e.g. 30/50 ms); it tracks
    the speaking category instead of exact START/STOP equality.
  - `EARSHOT_FRAME`/`EARSHOT_RATE` derive from `earshot::FRAME_SIZE`/
    `SAMPLE_RATE`, so a 2.x geometry change cannot silently mis-feed the model.
  - `SpeechSegment::duration_ms` uses u64 math (no overflow past ~268 s).
  - `coarse_segments` compacts the staging buffer once per call (was quadratic
    for large buffers).
  - `Vad::reset()` now also resets the earshot resampler (`Resample::reset`,
    a new additive API).
  - `speech_segments` clamps `frame_ms` to the buffer length, so an oversized
    frame cannot trigger a huge allocation.
  - `SpeechSegment::samples` clamps both ends, including reversed ranges.
- New link-free earshot speech tests pin the 2.0 model behavior in the default
  build.

## 0.12.0

- **Breaking:** MSRV raised to Rust 1.95. The default `earshot` feature now
  depends on earshot 2.0, whose MSRV is 1.95.
- `VadEngine::Earshot` upgraded to earshot 2.0 (new architecture, 8-bit
  quantized model, SIMD preprocessor/predictor). The public `Vad` API is
  unchanged; per-frame scores come from `Score::as_f32()`.

## 0.11.2

- No public API changes. Internal cleanup: inline test modules moved to file
  ends, `as_*` accessors take `&self`, unused internal APM accessors removed.
- CI now denies warnings (`cargo clippy --workspace --all-targets -- -D
  warnings`), runs workspace lib tests on macOS, checks MSRV 1.88, verifies
  `cargo package --list` contents, and has a tag-triggered release workflow.
- Lockfile: `earshot` 1.1.0 -> 1.2.2 (accuracy/speed fixes; the `earshot = "1"`
  requirement is unchanged).

## 0.11.1

- Give `fswtch-rs-apm` / `fswtch-rs-apm-sys` crate-specific descriptions.
- Remove the no-op `bundled` feature from `fswtch-rs-apm-sys`; its build script
  always compiles the vendored AEC3 C++.
- Use absolute GitHub links in the README so packaged READMEs resolve on
  crates.io.
- Silence the Rust 1.99 `fetch_update` deprecation in `fswtch-rs-rt` without
  raising its MSRV.
- CI: workspace lib tests (macOS), MSRV 1.88, `cargo package --list` checks, and
  a tag-triggered release workflow (idempotent: versions already on crates.io
  are skipped).

## 0.11.0

- **`fswtch-rs` (breaking):** `endpoint::request_session` now returns the owning
  `RequestedSession` instead of a `Copy` `Session`. This fixes the session +
  memory-pool leak when an endpoint requested a session and then refused the
  outgoing leg: FreeSWITCH's `switch_core_session_outgoing_channel` returns a
  non-`SUCCESS` cause without destroying `*new_session`, and
  `switch_ivr_originate` only logs the failure.
  - `RequestedSession` holds a session **read lock** for its lifetime, acquired
    through `switch_core_session_perform_locate` after requesting a
    caller-generated UUID, so a concurrent `uuid_kill` cannot free the session
    before the lock is taken. FreeSWITCH teardown needs the write lock and cannot
    free it afterwards either.
  - Refusal (`destroy()` or drop) hangs the channel up and lets FreeSWITCH's own
    state-machine thread run teardown (`SSF_DESTROYED`, write lock, destroy).
    Rust never calls `switch_core_session_destroy` on a requested session.
  - Acceptance: `OutgoingResult::success(requested)` consumes the wrapper and
    keeps the read lock until the trampoline has published the session.
    `OutgoingResult`'s fields are private; construct with `refused`,
    `refused_with` or `success`.
  - A synthesized endpoint must drive the accepted leg before handover:
    `set_state(ChannelState::INIT)` (mandatory — otherwise FreeSWITCH abandons
    the call with `WRONG_CALL_STATE`), `set_audio_flag()`, and
    `mark_answered()`.
  - `RequestedSession` exposes no `Deref`, no `Channel` and no `into_session()`:
    `Session`/`Channel` are `Copy`, so a bare handle could outlive the wrapper and
    touch a freed session. Pre-handover configuration goes through delegated
    methods (`uuid`, `variable`/`set_variable`, `set_caller_profile`, `set_name`,
    codec init, sample rates, `set_external_id`, …).
  - The `outgoing_channel` trampoline no longer writes the result cause into the
    caller's `cancel_cause` flag (which cancelled accepted legs and stopped
    originate failover), and no longer writes the donated-pool in-param.
  - A new leg now always carries a caller profile: `set_caller_profile` clones
    onto the requested session's pool, and the trampoline clones the originator's
    profile when the endpoint did not set one. Without this, `originate` crashes
    dereferencing a NULL profile after an accepted leg.

Migration:

```rust
// before (0.10.x)
let session = request_session(&endpoint, CallDirection::OUTBOUND, flags)?;
// session.channel()?.set_state(ChannelState::INIT);
OutgoingResult::success(session)

// after (0.11.x)
let requested = request_session(&endpoint, CallDirection::OUTBOUND, flags)?;
requested.set_state(ChannelState::INIT);
requested.set_audio_flag();
requested.mark_answered()?;
OutgoingResult::success(requested)
// refusal instead: requested.destroy(); (or just drop it)
```
