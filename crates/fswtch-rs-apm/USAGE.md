# fswtch-rs-apm

Safe Rust bindings over the vendored WebRTC audio-processing C++: **AEC3** (acoustic echo
cancellation), **NS** (noise suppression), **HPF** (high-pass filter), and the full **AGC2**
(automatic gain control: input-volume controller, adaptive digital gain, RNN VAD, limiter). Built
as an FFI bridge and wrapped in the `fswtch-rs` FFI style (`NonNull` + `Drop` + `# Safety`).

> Echo cancellation removes the far-end (loudspeaker) signal that leaks into the near-end
> microphone. Feed what the caller hears (`render`) and what the mic picks up (`capture`); AEC3
> returns the cleaned `capture`.

## Crate layout

| Crate | Role |
|-------|------|
| `fswtch-rs-apm-sys` | Builds the vendored WebRTC C++ (`crates/fswtch-rs-apm-sys/cpp/`) via CMake into `libfswtch_apm.a`, runs `bindgen` on the thin C ABIs in `cpp/wrapper/`, and links the C++ runtime. Raw `extern "C"` bindings live here. |
| `fswtch-rs-apm` | Safe, owned wrappers ([`EchoCanceller3`], [`NoiseSuppressor`], [`HighPassFilter`], [`GainController2`], and the full [`Agc2`]) over the raw ABIs. This is the crate to depend on. |

On x86/x64 the build compiles the upstream AVX2/SSE2 kernels with runtime CPU dispatch. On
aarch64 the WebRTC DSP kernels stay on the portable scalar paths (no WebRTC NEON kernels are
vendored), while pffft — used by the full-AGC2 RNN VAD — auto-selects its own NEON path. The
two-band QMF (32 kHz) and the
`PushResampler`/`SincResampler` are the real upstream implementations, not stubs. The neural
residual echo estimator is not vendored (AEC3 receives `nullptr` and uses the traditional
residual-echo path).

## Feature flags

`fswtch-rs-apm` builds AEC3 by default. NS, HPF and full AGC2 are opt-in; each
feature compiles only that module's Rust wrapper, C ABI and C++ translation
units (AGC2 also brings the RNN-VAD / pffft / rnnoise closure). The shared
`AudioBuffer` / resampler / QMF foundation is always built.

| Feature | Default | Adds |
|---|---|---|
| `aec3` | yes | `EchoCanceller3`, `Config`, delay-estimator config, `fswtch_aec3_*` |
| `ns` | no | `NoiseSuppressor`, `NsLevel`, `fswtch_ns_*` |
| `agc2` | no | legacy `GainController2`, full `Agc2`, `fswtch_agc2_*` / `fswtch_agc2_full_*` |
| `hpf` | no | standalone `HighPassFilter`, `fswtch_hpf_*` (AEC3's internal HPF is separate) |
| `all` | no | convenience alias for all four |

```toml
# AEC3 only (default):
fswtch-rs-apm = "0.16"

# AEC3 + NS + full AGC2:
fswtch-rs-apm = { version = "0.16", default-features = false, features = ["aec3", "agc2", "ns"] }

# Everything:
fswtch-rs-apm = { version = "0.16", features = ["all"] }
```

Disabling a feature removes its Rust items, so exhaustive code that used NS /
AGC2 / HPF must enable the corresponding feature.

## Quick start

```rust
use fswtch_rs_apm::{EchoCanceller3, Aec3Error};

const RATE: i32 = 16_000;       // recommended: 16 kHz / 1 band
const CH:   usize = 1;         // mono
const FRAME: usize = (RATE as usize) / 100 * CH; // 160 samples = one 10 ms frame

let mut aec = EchoCanceller3::new(RATE, CH, CH)?;   // default config, neural off

// Per 10 ms tick (e.g. FreeSWITCH media-bug callback at 50 Hz on 20 ms frames → two ticks):
aec.analyze_render(&render_frame, CH)?;             // far-end (loudspeaker)
aec.process_capture(&mut capture_frame, CH, false)?; // near-end (mic) — echo removed in place
// capture_frame now holds the de-echoed mic signal.
```

`render_frame` / `capture_frame` are interleaved `i16` (FreeSWITCH `SLIN16`) of exactly
`rate/100 * num_channels` samples. Rust validates the length + channel count **before** crossing
the FFI boundary (the C ABI only sees a raw pointer).

## Key concepts

- **One 10 ms frame per call.** AEC3 processes `sample_rate_hz / 100` samples per channel per call.
  FreeSWITCH hands 20 ms SLIN frames — split into two 10 ms calls (see `mod_aec3` example).
- **`render` = far-end** (audio written to the channel = played to the caller = the echo source).
  **`capture` = near-end** (mic). `process_capture` modifies `capture` in place.
- **`level_change`**: set `true` when the capture gain is known to have changed since the last
  frame (toggles AEC3's filter-divergence protection). `false` is correct for steady gain.
- **Sample rates:** `EchoCanceller3` accepts `16000` and `48000`; **`16000` is recommended**
  (single band, no band splitting). `48000` uses the real `three_band_filter_bank`. The real
  two-band QMF used at 32 kHz is vendored and covered by an internal test, but the public
  `EchoCanceller3` constructor still rejects 32 kHz; `Agc2` accepts 16/32/48 kHz.
- **Concurrency:** `AnalyzeRender` is the only method safe to call concurrently with the capture
  side. All capture-side calls (`process_capture`, `set_delay`, …) must be serialized by the
  caller — `EchoCanceller3` is `!Send` / `!Sync`.
- **Reset:** there is no `reset()`; destroy + recreate the handle.

## Errors

[`Aec3Error`](crate::Aec3Error) covers `InvalidArg`, `ChannelMismatch`, `InvalidFrameLength`,
`Exception` (a C++ exception crossed the FFI boundary), `CreateFailed`, and `Unknown(code)`.
The C ABI's status codes (`0`/`1`/`2`/`-1`) map onto these.

[`Agc2Error`](crate::Agc2Error) covers the full-AGC2 C ABI: `NullArg`, `UnsupportedRate`,
`InvalidFrameLength`, `InvalidChannels`, `InvalidConfig`, `Exception`, and `Unknown(code)`.

## Tuning (`Config`)

[`Config`] mirrors the high-frequency knobs of WebRTC's `EchoCanceller3Config`; all other fields
stay at the WebRTC defaults. Build from the defaults then override, and pass to
[`EchoCanceller3::with_config`]:

```rust
use fswtch_rs_apm::{Config, EchoCanceller3};

let cfg = Config::default()
    .filter_refined_length_blocks(20)   // longer filter for a long echo tail (~80 ms at 16 kHz)
    .filter_coarse_length_blocks(20)
    .delay_headroom_samples(64)         // larger render->capture delay headroom
    .erle_max_l(6.0);                   // allow more low-band suppression (~15 dB)
let aec = EchoCanceller3::with_config(&cfg, 16_000, 1, 1)?;
```

| Field | Default | Meaning |
|-------|---------|---------|
| `filter_refined_length_blocks` | 13 | adaptive filter length in 64-sample blocks (~4 ms); must cover the echo tail. Increase for large rooms / long paths. |
| `filter_coarse_length_blocks` | 13 | coarse filter length (blocks); AEC3 clamps the initial refined/coarse lengths to <= this. |
| `delay_headroom_samples` | 32 | delay-estimator headroom (samples, max 5000 and within the buffer capacity); increase for large/variable render->capture delay. |
| `ep_strength_default_len` | 0.83 | echo-path length prior (0..1); a known prior speeds convergence. |
| `erle_min` | 1.0 | ERLE estimate floor (linear, not dB). |
| `erle_max_l` | 4.0 | ERLE cap, low bands (linear; ~12 dB). |
| `erle_max_h` | 1.5 | ERLE cap, high bands (linear; ~3.5 dB). |

### Long render-to-capture paths (600–1100 ms)

WebRTC's default delay estimator uses a 5-filter matched-filter bank, which is too narrow for
long acoustic/system delays. Expose the whole `EchoCanceller3Config::Delay` group and widen
the bank for those paths:

```rust
use fswtch_rs_apm::{Config, EchoCanceller3};

let cfg = Config::default()
    .filter_refined_length_blocks(32)
    .filter_coarse_length_blocks(32)
    .delay_headroom_samples(512)      // samples
    .delay_num_filters(32)            // matched-filter bank width
    .delay_default_delay(150);        // optional seed, blocks of 4 ms (150 = 600 ms)
let mut aec = EchoCanceller3::with_config(&cfg, 16_000, 1, 1)?;
aec.set_delay(600);                   // hint; update it if the path delay changes
# Ok::<(), fswtch_rs_apm::Aec3Error>(())
```

`set_delay` is only a hint to the internal estimator (it takes effect when the render-delay
buffer resets); the widened matched-filter bank is what recovers long paths. To drive AEC3 from
an external delay estimator instead, set `delay_use_external_delay_estimator(true)` and call
`set_delay` before processing — WebRTC skips echo removal entirely until an external delay has
been supplied. In that mode the calls must alternate strictly, one `analyze_render` per
`process_capture` (otherwise `Aec3Error::FrameOrder`); WebRTC adds the call-count skew to the
external delay without clamping it. Hints beyond the render-delay buffer capacity
(`24 * delay_num_filters + 33` blocks) are clamped; raise `delay_num_filters` for longer paths.

| Builder method | WebRTC default | Meaning |
|---|---|---|
| `delay_default_delay` | 5 | initial delay estimate, blocks of 4 ms; at most `24 * delay_num_filters + 33` |
| `delay_down_sampling_factor` | 4 | estimator downsampling factor; must be 4 or 8 |
| `delay_num_filters` | 5 | matched-filter bank width (search window) |
| `delay_hysteresis_limit_blocks` | 1 | delay-switch hysteresis, blocks |
| `delay_fixed_capture_delay_samples` | 0 | fixed capture-side delay, samples (max 5000) |
| `delay_estimate_smoothing` | 0.7 | delay-estimate smoothing, [0,1] |
| `delay_estimate_smoothing_delay_found` | 0.7 | smoothing after a reliable delay, [0,1] |
| `delay_candidate_detection_threshold` | 0.2 | candidate threshold, [0,1] |
| `delay_selection_thresholds(initial, converged)` | 5 / 20 | new-delay adoption thresholds, blocks, each in [1,250] with initial <= converged |
| `delay_use_external_delay_estimator` | false | skip the internal estimator |

Out-of-range delay values are rejected: `EchoCanceller3::with_config` returns
`Aec3Error::CreateFailed` rather than running an unsupported or unsafe estimator configuration.

Verified acceptance case (16 kHz mono, echo gain 0.35, ERLE over 8–20 s):

```sh
cargo test -p fswtch-rs-apm long_delay_cancellation -- --nocapture
# delay=600 ms:  ERLE=62.9 dB, ~0.87 ms/frame (debug build)
# delay=1100 ms: ERLE=62.9 dB, ~0.87 ms/frame (debug build)
```

The v1 C ABI (`fswtch_aec3_config_t` / `fswtch_aec3_create`) keeps its original layout and entry
points (non-finite or out-of-range tuning values are now rejected). The new
`fswtch_aec3_config_v2_t` carries `struct_size` / `abi_version` and the delay fields; a NULL v1
config is sample-identical to the v2 defaults (covered by a test).

## Full AGC2 (`Agc2`)

The full upstream `GainController2`: input-volume controller, adaptive digital gain, saturation
protector, clipping predictor, speech level estimator, RNN VAD, and the fixed digital gain +
limiter. This is distinct from the older [`GainController2`] stage type, which remains the
fixed-gain + limiter path for compatibility.

```rust
use fswtch_rs_apm::{Agc2, Agc2Config};

let cfg = Agc2Config::new(16_000, 1)?
    .input_volume_controller(true)
    .adaptive_digital(true)
    .fixed_digital_gain_db(0.0);
let mut agc = Agc2::new(&cfg)?;

// Per 10 ms tick:
agc.analyze(applied_input_volume, &frame)?;       // clipping prediction / input-volume analysis
agc.process(input_volume_changed, &mut frame)?;   // adaptive + fixed gain + limiter, in place
if let Some(volume) = agc.recommended_input_volume().filter(|&v| v > 0) {
    // Apply at the audio HAL / mixer. `Some(0)` is the controller's
    // "no applied volume" sentinel (what `analyze(0, …)` yields), not a mute.
}
# Ok::<(), fswtch_rs_apm::Agc2Error>(())
```

- Frames are interleaved `i16`, exactly `sample_rate_hz / 100` samples per channel (10 ms).
- Rates: 16/32/48 kHz; 1 or 2 channels. `Agc2` is `!Send` / `!Sync`; serialize calls per handle.
- `recommended_input_volume()` returns `Some` after processing when the input-volume controller
  is enabled and has produced a recommendation. A recommendation of `0` means "no applied
  volume" (what `analyze(0, …)` yields from the second frame on; the first `process` may report
  the one-time startup minimum); only apply a recommendation greater than zero.
- `set_fixed_gain_db` and `set_capture_output_used` update runtime state without recreating the
  controller.

## FreeSWITCH integration (`mod_aec3`)

The `mod_aec3` example (`crates/fswtch-rs-apm/examples/mod_aec3.rs`) is a loadable FreeSWITCH
`cdylib` module exposing:

- **`fswtch_aec3_smoke` API** — runs the real AEC3 on a synthetic echo in-process and prints
  `aec3 ok rate=16000 erle=<dB>`. Proves the module loads + the AEC3 C++ links/runs inside the
  FreeSWITCH process. (Asserted by the in-process smoke and the live loopback run.)
- **`fswtch_aec3` dialplan application** — attaches a media bug (`WRITE_STREAM` = render,
  `READ_REPLACE` = capture), splits 20 ms SLIN into 10 ms AEC3 ticks, and writes the de-echoed
  capture back. Lazily creates the canceller at the first frame's rate; any error or unsupported
  rate falls through to passthrough so a call is never crashed.

Build it where a FreeSWITCH lib is available (`FREESWITCH_LIB_DIR` / pkg-config):

```sh
FREESWITCH_INCLUDE_DIR=/usr/include/freeswitch \
FREESWITCH_LIB_DIR=/usr/lib/freeswitch \
  cargo build -p fswtch-rs-apm --example mod_aec3 --release
# → target/release/examples/libmod_aec3.so  (copy to FreeSWITCH's mod/ dir, autoload, load)
```

Install + load into a running FreeSWITCH (verified locally; no Docker):

```sh
cp target/release/examples/libmod_aec3.so <FS_PREFIX>/lib/freeswitch/mod/mod_aec3.so
fs_cli -x "load mod_aec3"
fs_cli -x "fswtch_aec3_smoke"   # → aec3 ok rate=16000 erle=67.2db
# mod_apm: cargo build -p fswtch-rs-apm --example mod_apm --release; cp .../libmod_apm.so .../mod_apm.so;
#          fs_cli -x "load mod_apm"; fs_cli -x "fswtch_apm_smoke"   # → apm ok rate=16000 erle=58.2db
```

## Build from a non-bundled FreeSWITCH

`fswtch-rs-apm-sys` only needs the AEC3 C++ tree (vendored under `cpp/`); it does **not** depend on
FreeSWITCH. The `mod_aec3` *example* additionally links FreeSWITCH via `fswtch-rs`/`fswtch-rs-sys` —
provide `FREESWITCH_INCLUDE_DIR` + `FREESWITCH_LIB_DIR` (or pkg-config) for it.

## Known limitations

- **SIMD** — x86/x64 compiles the upstream AVX2/SSE2 AEC3, AGC2 RNN-VAD and resampler kernels
  with runtime dispatch. On aarch64 the WebRTC DSP kernels are the portable scalar paths (no
  WebRTC NEON kernels are vendored); pffft, used by the AGC2 RNN VAD, uses its own NEON path.
- **Neural residual echo estimator disabled** — the constructor receives `nullptr`, selecting the
  traditional residual-echo-estimator path (no protobuf / model runtime needed).
- **`EchoCanceller3` accepts 16/48 kHz only** — the real 32 kHz QMF path is vendored and tested
  internally, but not exposed through the public AEC3 constructor. Use `16000` (recommended) or
  `48000`.
- **`Config` exposes the high-frequency knobs** (filter lengths, delay headroom, `ep_strength`,
  ERLE bounds); other `EchoCanceller3Config` fields stay at the WebRTC defaults.
- **`!Send` / `!Sync`** — capture-side calls must be serialized (one thread per handle).

## Verification

- `cargo test -p fswtch-rs-apm --all-features --lib` — 49 unit tests (24 in the default AEC3-only build), incl. `cancels_a_real_echo` (a synthetic
  broadband-noise echo is cancelled to **~67 dB ERLE** on aarch64, proving the wrapper feeds
  render/capture in sync), the 32 kHz two-band QMF path, the AEC3/NS/HPF suites, and the
  full-AGC2 adaptive/IVC/RNN-VAD/determinism/stability/NaN-rejection and 32/48 kHz process tests,
  plus the long-delay 600/1100 ms AEC3 acceptance case.
- `cargo check --example mod_aec3` — type-checks the FreeSWITCH module without linking.
- A live loopback media-path run (loopback bridge with active playback; see the repo trail
  learning on live media-bug validation) is the end-to-end gate. The in-process smokes above
  cover the chain per call; no Docker infrastructure is required.

See `porting-docs/porting-record.md` for the FFI/shim strategy, vendored-file manifest, and the
key build decisions (C++20, `WEBRTC_APM_DEBUG_DUMP=0`, the split/merge guard fix, etc.).
