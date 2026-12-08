//! Safe, owned wrapper over WebRTC `EchoCanceller3`.
//!
//! [`EchoCanceller3`] is an RAII handle: [`EchoCanceller3::new`] allocates the underlying C++
//! object (default AEC3 config, neural residual echo estimator disabled) and [`Drop`] calls the
//! matching destroy. The handle is neither [`Send`] nor [`Sync`] — AEC3's capture-side methods
//! (`AnalyzeCapture`/`ProcessCapture`) must be serialized, and they mutate C++ state through
//! `&self`-shaped accessors in the WebRTC API.
//!
//! Frames are interleaved signed 16-bit PCM (FreeSWITCH `SLIN16`), one 10 ms frame per call
//! (`sample_rate_hz / 100` samples per channel). The Rust side validates the slice length and
//! channel count before crossing the FFI boundary, since the C ABI only receives a raw pointer
//! and cannot guard a short buffer.

use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::sys;

/// Errors returned by [`EchoCanceller3`] processing.
///
/// `#[non_exhaustive]`: new C-ABI status codes can add variants without a breaking change.
#[non_exhaustive]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Aec3Error {
    /// A pointer argument was NULL, the sample rate/channel count was unsupported, or a
    /// frame slice was too short.
    InvalidArg,
    /// The channel count didn't match the value passed at [`EchoCanceller3::new`].
    ChannelMismatch,
    /// The frame length isn't exactly `rate/100 * num_channels` samples.
    InvalidFrameLength,
    /// A C++ exception was caught inside the FFI boundary.
    Exception,
    /// Handle allocation / construction failed, including an out-of-range configuration.
    CreateFailed,
    /// The config selected the external delay estimator, but [`EchoCanceller3::set_delay`]
    /// has not been called yet. WebRTC skips echo removal entirely in that state.
    ExternalDelayNotSet,
    /// External-delay-estimator mode requires strict pairing: exactly one
    /// [`EchoCanceller3::analyze_render`] between
    /// [`EchoCanceller3::process_capture`] calls.
    FrameOrder,
    /// An unrecognized non-zero status code returned by the C ABI.
    Unknown(i32),
}

impl std::fmt::Display for Aec3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArg => write!(f, "invalid argument (null/short/unsupported)"),
            Self::ChannelMismatch => write!(f, "channel count does not match creation"),
            Self::InvalidFrameLength => write!(f, "frame length is not rate/100 * num_channels"),
            Self::Exception => write!(f, "C++ exception inside the FFI boundary"),
            Self::CreateFailed => {
                write!(f, "EchoCanceller3 creation failed (allocation or config)")
            }
            Self::ExternalDelayNotSet => {
                write!(
                    f,
                    "external delay estimator selected but set_delay not called"
                )
            }
            Self::FrameOrder => {
                write!(
                    f,
                    "external delay estimator requires one analyze_render per process_capture"
                )
            }
            Self::Unknown(code) => write!(f, "unknown AEC3 status code {code}"),
        }
    }
}

impl std::error::Error for Aec3Error {}

pub type Result<T> = std::result::Result<T, Aec3Error>;

/// Maps a non-zero C ABI status to an [`Aec3Error`]; `0` -> `Ok`.
pub(crate) fn check(status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        1 => Err(Aec3Error::InvalidArg),
        2 => Err(Aec3Error::ChannelMismatch),
        3 => Err(Aec3Error::FrameOrder),
        4 => Err(Aec3Error::ExternalDelayNotSet),
        -1 => Err(Aec3Error::Exception),
        other => Err(Aec3Error::Unknown(other)),
    }
}

/// Echo-return-loss metrics reported by the canceller.
#[derive(Debug, Copy, Clone, Default, PartialEq)]
pub struct Metrics {
    /// Echo return loss (dB) of the echo path.
    pub echo_return_loss: f64,
    /// Echo return loss enhancement (dB) achieved by the canceller.
    pub echo_return_loss_enhancement: f64,
    /// Estimated render-to-capture delay (ms), or 0 if none estimated.
    pub delay_ms: i32,
}

/// AEC3 tuning config — a safe mirror of the key fields of WebRTC's
/// `EchoCanceller3Config`. [`Config::default`] / [`Config::new`] return the WebRTC
/// defaults; override fields with the builder methods and pass to
/// [`EchoCanceller3::with_config`].
///
/// Filter length is in 64-sample blocks (~4 ms at 16 kHz); it must cover the echo
/// tail. The WebRTC default is 13 blocks (~52 ms); increase for large rooms / long
/// acoustic paths. ERLE values are **linear** (not dB).
#[derive(Debug, Clone, Copy)]
pub struct Config {
    raw: sys::fswtch_aec3_config_v2_t,
}

impl Default for Config {
    fn default() -> Self {
        // SAFETY: `fswtch_aec3_default_config_v2` returns a pointer to a static const struct
        // holding the WebRTC defaults; reading through it is safe.
        Self {
            raw: unsafe { *sys::fswtch_aec3_default_config_v2() },
        }
    }
}

impl Config {
    /// AEC3 defaults (WebRTC `EchoCanceller3Config`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adaptive filter (refined) length in 64-sample blocks; default 13 (~52 ms at 16 kHz).
    /// Must cover the echo tail; increase for long echo paths.
    pub fn filter_refined_length_blocks(mut self, blocks: usize) -> Self {
        self.raw.filter_refined_length_blocks = blocks;
        self
    }

    /// Coarse filter length in 64-sample blocks; default 13. AEC3 clamps the initial
    /// refined/coarse lengths to be <= these.
    pub fn filter_coarse_length_blocks(mut self, blocks: usize) -> Self {
        self.raw.filter_coarse_length_blocks = blocks;
        self
    }

    /// Delay-estimator headroom in samples; default 32. Increase for large/variable
    /// render-to-capture delay; the maximum is 5000 (WebRTC's validated range), and it must
    /// also fit the render-delay buffer (`headroom / 64 <= 24 * delay_num_filters + 33`).
    pub fn delay_headroom_samples(mut self, samples: usize) -> Self {
        self.raw.delay_headroom_samples = samples;
        self
    }

    /// Echo-path length prior (0..1); default 0.83. A known prior speeds convergence.
    pub fn ep_strength_default_len(mut self, len: f32) -> Self {
        self.raw.ep_strength_default_len = len;
        self
    }

    /// ERLE estimate floor (linear); default 1.0.
    pub fn erle_min(mut self, min: f32) -> Self {
        self.raw.erle_min = min;
        self
    }

    /// ERLE cap, low bands (linear); default 4.0 (~12 dB).
    pub fn erle_max_l(mut self, max: f32) -> Self {
        self.raw.erle_max_l = max;
        self
    }

    /// ERLE cap, high bands (linear); default 1.5 (~3.5 dB).
    pub fn erle_max_h(mut self, max: f32) -> Self {
        self.raw.erle_max_h = max;
        self
    }

    /// Initial delay estimate in blocks (one block is 4 ms at 16 kHz); default 5.
    /// Together with [`delay_num_filters`](Self::delay_num_filters) this seeds the delay
    /// estimator's search. Raise it for long render-to-capture paths, but keep it at most
    /// `24 * delay_num_filters + 33` (the render-delay buffer capacity); larger values are
    /// rejected by [`EchoCanceller3::with_config`].
    pub fn delay_default_delay(mut self, blocks: u32) -> Self {
        self.raw.delay_default_delay = blocks;
        self
    }

    /// Downsampling factor used by the delay estimator; default 4. WebRTC only supports
    /// **4 or 8**; other values are rejected by [`EchoCanceller3::with_config`].
    pub fn delay_down_sampling_factor(mut self, factor: u32) -> Self {
        self.raw.delay_down_sampling_factor = factor;
        self
    }

    /// Matched-filter bank width (the delay search window); default 5. This is the key
    /// knob for long echo paths: a wider bank covers more delay candidates. The long-delay
    /// acceptance test uses 32 for 600-1100 ms paths.
    pub fn delay_num_filters(mut self, filters: u32) -> Self {
        self.raw.delay_num_filters = filters;
        self
    }

    /// Delay-switch hysteresis in blocks; default 1.
    pub fn delay_hysteresis_limit_blocks(mut self, blocks: u32) -> Self {
        self.raw.delay_hysteresis_limit_blocks = blocks;
        self
    }

    /// Fixed capture-side delay in samples; default 0, maximum 5000.
    pub fn delay_fixed_capture_delay_samples(mut self, samples: u32) -> Self {
        self.raw.delay_fixed_capture_delay_samples = samples;
        self
    }

    /// Delay-estimate smoothing in [0, 1]; default 0.7.
    pub fn delay_estimate_smoothing(mut self, smoothing: f32) -> Self {
        self.raw.delay_estimate_smoothing = smoothing;
        self
    }

    /// Smoothing used once a reliable delay is found, in [0, 1]; default 0.7.
    pub fn delay_estimate_smoothing_delay_found(mut self, smoothing: f32) -> Self {
        self.raw.delay_estimate_smoothing_delay_found = smoothing;
        self
    }

    /// Candidate detection threshold in [0, 1]; default 0.2.
    pub fn delay_candidate_detection_threshold(mut self, threshold: f32) -> Self {
        self.raw.delay_candidate_detection_threshold = threshold;
        self
    }

    /// Initial/converged delay-selection thresholds in blocks; default 5/20. Each must be
    /// in `1..=250`, with `initial <= converged`.
    pub fn delay_selection_thresholds(mut self, initial: i32, converged: i32) -> Self {
        self.raw.delay_selection_threshold_initial = initial;
        self.raw.delay_selection_threshold_converged = converged;
        self
    }

    /// If set, AEC3 skips its internal delay estimator and relies on
    /// [`EchoCanceller3::set_delay`]. Default false (internal estimator runs).
    ///
    /// In this mode WebRTC's echo remover only runs once an external delay has been
    /// supplied, and the render/capture calls must alternate strictly (exactly one
    /// [`analyze_render`](EchoCanceller3::analyze_render) between
    /// [`process_capture`](EchoCanceller3::process_capture) calls); violations return
    /// [`Aec3Error::ExternalDelayNotSet`] / [`Aec3Error::FrameOrder`] instead of silently
    /// passing the echo through or corrupting the alignment state.
    pub fn delay_use_external_delay_estimator(mut self, enabled: bool) -> Self {
        self.raw.delay_use_external_delay_estimator = enabled as i32;
        self
    }
}

/// An owned WebRTC `EchoCanceller3` handle.
///
/// Constructed with [`EchoCanceller3::new`]; destroyed on [`Drop`] via the C ABI. Feed the
/// far-end (loudspeaker) signal with [`analyze_render`](Self::analyze_render) and remove echo
/// from the near-end (microphone) signal in place with
/// [`process_capture`](Self::process_capture). `AnalyzeRender` is the only method the WebRTC API
/// documents as concurrency-safe with the capture side; all capture-side calls must be
/// serialized by the caller, so this handle is `!Send` / `!Sync`.
pub struct EchoCanceller3 {
    raw: NonNull<sys::fswtch_aec3_t>,
    sample_rate_hz: i32,
    num_render_channels: usize,
    num_capture_channels: usize,
    // `EchoCanceller3` C++ state is mutated through `&self`-shaped accessors and is not
    // thread-safe; capture-side calls must be serialized.
    _marker: PhantomData<*const ()>,
}

impl EchoCanceller3 {
    /// Creates a canceller with the default AEC3 config (neural estimator disabled) —
    /// equivalent to [`EchoCanceller3::with_config`]`(&Config::default(), …)`.
    ///
    /// `sample_rate_hz` must be 16000 or 48000 (16 kHz recommended). 32 kHz is supported by
    /// the underlying C++ (via the real 2-band QMF) but this wrapper currently exposes only
    /// 16/48 kHz. **8 kHz is NOT supported** — WebRTC's `NumBandsForRate(8000) = 0` and
    /// `ValidFullBandRate(8000) = false`, so the AEC3 would construct with zero internal bands
    /// and crash on the first `analyze_render`/`process_capture` call (the `RTC_DCHECK`s that
    /// would catch this are compiled out in Release). Returns [`Aec3Error::InvalidArg`] on bad
    /// args, [`Aec3Error::CreateFailed`] if the C++ allocation/construction fails.
    pub fn new(
        sample_rate_hz: i32,
        num_render_channels: usize,
        num_capture_channels: usize,
    ) -> Result<Self> {
        Self::with_config(
            &Config::default(),
            sample_rate_hz,
            num_render_channels,
            num_capture_channels,
        )
    }

    /// Creates a canceller with a custom [`Config`] (the neural residual echo estimator is
    /// always disabled). See [`Config`] for the tunable fields and their WebRTC defaults.
    pub fn with_config(
        config: &Config,
        sample_rate_hz: i32,
        num_render_channels: usize,
        num_capture_channels: usize,
    ) -> Result<Self> {
        if !matches!(sample_rate_hz, 16000 | 48000)
            || num_render_channels == 0
            || num_capture_channels == 0
        {
            return Err(Aec3Error::InvalidArg);
        }
        // SAFETY: `fswtch_aec3_create_v2` performs no I/O; `&config.raw` is a valid pointer
        // to a stack struct for the duration of the call; a null return signals bad args,
        // validation failure, or allocation/construction failure (mapped to CreateFailed).
        let raw = unsafe {
            sys::fswtch_aec3_create_v2(
                &config.raw,
                sample_rate_hz,
                num_render_channels,
                num_capture_channels,
            )
        };
        let raw = NonNull::new(raw).ok_or(Aec3Error::CreateFailed)?;
        Ok(Self {
            raw,
            sample_rate_hz,
            num_render_channels,
            num_capture_channels,
            _marker: PhantomData,
        })
    }

    /// Number of interleaved samples in one 10 ms frame for `num_channels` channels.
    fn frame_len(&self, num_channels: usize) -> usize {
        (self.sample_rate_hz as usize / 100) * num_channels
    }

    /// Feeds one 10 ms far-end (loudspeaker) render frame to the canceller.
    ///
    /// `frame` must contain exactly `rate/100 * num_render_channels` interleaved samples;
    /// `num_channels` must equal the render channel count passed to [`new`](Self::new).
    ///
    /// With [`Config::delay_use_external_delay_estimator`] the calls must alternate strictly
    /// with [`process_capture`](Self::process_capture); a second render before a capture
    /// returns [`Aec3Error::FrameOrder`].
    pub fn analyze_render(&mut self, frame: &[i16], num_channels: usize) -> Result<()> {
        if num_channels != self.num_render_channels {
            return Err(Aec3Error::ChannelMismatch);
        }
        if frame.len() != self.frame_len(num_channels) {
            return Err(Aec3Error::InvalidFrameLength);
        }
        // SAFETY: `self.raw` is a live owned handle. `frame.as_ptr()`/`len()` describe a valid
        // `int16_t` buffer of exactly `frame_len` samples for the duration of the call (validated
        // above); AEC3 reads `rate/100 * num_channels` samples from it.
        let status = unsafe {
            sys::fswtch_aec3_analyze_render(self.raw.as_ptr(), frame.as_ptr(), num_channels)
        };
        check(status)
    }

    /// Removes echo from one 10 ms near-end (microphone) capture frame, in place.
    ///
    /// Analyzes saturation then processes the capture signal, writing the cleaned samples back
    /// into `frame`. `frame` must contain exactly `rate/100 * num_capture_channels` interleaved
    /// samples; `num_channels` must equal the capture channel count passed to
    /// [`new`](Self::new). Set `level_change` when the capture gain is known to have changed
    /// since the last frame (toggles AEC3's filter-divergence protection).
    ///
    /// Returns [`Aec3Error::ExternalDelayNotSet`] when the config selected the external delay
    /// estimator and [`set_delay`](Self::set_delay) has not been called yet, and
    /// [`Aec3Error::FrameOrder`] when the matching
    /// [`analyze_render`](Self::analyze_render) call has not been made (the C ABI enforces
    /// this for handles adopted through [`from_raw`](Self::from_raw) too).
    pub fn process_capture(
        &mut self,
        frame: &mut [i16],
        num_channels: usize,
        level_change: bool,
    ) -> Result<()> {
        if num_channels != self.num_capture_channels {
            return Err(Aec3Error::ChannelMismatch);
        }
        if frame.len() != self.frame_len(num_channels) {
            return Err(Aec3Error::InvalidFrameLength);
        }
        // SAFETY: `self.raw` is a live owned handle. `frame.as_mut_ptr()`/`len()` describe a valid
        // mutable `int16_t` buffer of exactly `frame_len` samples; AEC3 reads and writes back at
        // most that many samples. Capture-side calls are serialized (this method takes `&mut self`).
        let status = unsafe {
            sys::fswtch_aec3_process_capture(
                self.raw.as_ptr(),
                frame.as_mut_ptr(),
                num_channels,
                level_change as i32,
            )
        };
        check(status)
    }

    /// Sets an external estimate of the render-to-capture audio buffer delay (ms).
    ///
    /// This is a **hint** to the internal estimator; it does not configure the estimator's
    /// search window. For long paths also raise [`Config::delay_num_filters`] /
    /// [`Config::delay_default_delay`], or set
    /// [`Config::delay_use_external_delay_estimator`] and keep this value current.
    ///
    /// With `delay_use_external_delay_estimator` this is the sole delay input: WebRTC's
    /// echo remover does not run until it has been called, so
    /// [`process_capture`](Self::process_capture) returns
    /// [`Aec3Error::ExternalDelayNotSet`] before the first call.
    ///
    /// The value is clamped to the render-delay buffer's representable range (raise
    /// [`Config::delay_num_filters`] for longer paths); negative values clamp to its lower
    /// bound.
    pub fn set_delay(&mut self, delay_ms: i32) {
        // SAFETY: `self.raw` is live; `SetAudioBufferDelay` takes an int and stores it.
        unsafe { sys::fswtch_aec3_set_audio_buffer_delay(self.raw.as_ptr(), delay_ms) };
    }

    /// Whether the canceller is actively processing.
    pub fn active_processing(&self) -> bool {
        // SAFETY: `self.raw` is live; `ActiveProcessing` is a const read-only call.
        let active = unsafe {
            sys::fswtch_aec3_active_processing(self.raw.as_ptr() as *const sys::fswtch_aec3_t)
        };
        active != 0
    }

    /// Current echo-return-loss metrics.
    pub fn get_metrics(&self) -> Metrics {
        let mut erl = 0.0_f64;
        let mut erle = 0.0_f64;
        let mut delay_ms = 0_i32;
        // SAFETY: `self.raw` is live; `GetMetrics` writes into the three out-pointers, which are
        // valid `f64`/`i32` locals for the duration of the call.
        unsafe {
            sys::fswtch_aec3_get_metrics(
                self.raw.as_ptr() as *const sys::fswtch_aec3_t,
                &mut erl,
                &mut erle,
                &mut delay_ms,
            );
        }
        Metrics {
            echo_return_loss: erl,
            echo_return_loss_enhancement: erle,
            delay_ms,
        }
    }

    /// Wraps an existing raw handle created elsewhere.
    ///
    /// # Safety
    ///
    /// `raw` must point to a live `fswtch_aec3_t` that the caller is willing to hand over for
    /// destruction via `fswtch_aec3_destroy` when this [`EchoCanceller3`] is dropped. The
    /// `sample_rate_hz` / channel counts must match those the handle was created with, since
    /// they drive frame-length validation. Wrapping a handle already owned by another
    /// `EchoCanceller3` (or any RAII guard) is unsound — it would be freed twice.
    pub unsafe fn from_raw<T>(
        raw: *mut T,
        sample_rate_hz: i32,
        num_render_channels: usize,
        num_capture_channels: usize,
    ) -> Option<Self> {
        NonNull::new(raw as *mut sys::fswtch_aec3_t).map(|raw| Self {
            raw,
            sample_rate_hz,
            num_render_channels,
            num_capture_channels,
            _marker: PhantomData,
        })
    }
}

impl Drop for EchoCanceller3 {
    fn drop(&mut self) {
        // SAFETY: `self.raw` owns exactly one `fswtch_aec3_t` allocated by `fswtch_aec3_create`
        // in `new`. `fswtch_aec3_destroy` releases the C++ allocation; the handle is not shared
        // — this `EchoCanceller3` owns it exclusively — so a single destroy is correct.
        unsafe { sys::fswtch_aec3_destroy(self.raw.as_ptr()) };
    }
}

impl std::fmt::Debug for EchoCanceller3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EchoCanceller3")
            .field("ptr", &self.raw)
            .field("rate_hz", &self.sample_rate_hz)
            .field("render_ch", &self.num_render_channels)
            .field("capture_ch", &self.num_capture_channels)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: i32 = 16_000;
    const CH: usize = 1;
    const FRAME: usize = (RATE / 100) as usize * CH; // 160 samples / 10 ms

    #[test]
    fn new_constructs_and_drops_cleanly() {
        let aec = EchoCanceller3::new(RATE, CH, CH);
        assert!(aec.is_ok());
        // Drop runs here; under ASan/LSan this would surface a leak or double-free.
        drop(aec.unwrap());
    }

    #[test]
    fn rejects_bad_config() {
        assert_eq!(
            EchoCanceller3::new(0, CH, CH).unwrap_err(),
            Aec3Error::InvalidArg
        );
        assert_eq!(
            EchoCanceller3::new(RATE, 0, CH).unwrap_err(),
            Aec3Error::InvalidArg
        );
        // 32 kHz is valid for the C++ (real QMF) but the safe wrapper deliberately restricts
        // callers to 16/48 kHz; it must reject it, not silently misbehave.
        assert_eq!(
            EchoCanceller3::new(32_000, CH, CH).unwrap_err(),
            Aec3Error::InvalidArg
        );
        // 8 kHz is rejected: WebRTC's NumBandsForRate(8000) = 0, so the AEC3 would construct
        // with zero internal bands and crash on the first process call. The RTC_DCHECKs that
        // guard this are compiled out in Release, so the Rust wrapper must reject 8 kHz itself.
        assert_eq!(
            EchoCanceller3::new(8_000, CH, CH).unwrap_err(),
            Aec3Error::InvalidArg
        );
    }

    #[test]
    fn process_pipeline_runs_on_real_aec3() {
        let mut aec = EchoCanceller3::new(RATE, CH, CH).expect("create");
        let render = vec![0i16; FRAME];
        let mut capture = vec![0i16; FRAME];
        for _ in 0..20 {
            aec.analyze_render(&render, CH).expect("analyze_render");
            aec.process_capture(&mut capture, CH, false)
                .expect("process_capture");
        }
        // active_processing + metrics are observable without crashing; exact values depend on
        // the (zero) signal and aren't asserted here — equivalence is Phase 5.
        let _active = aec.active_processing();
        let _metrics = aec.get_metrics();
    }

    #[test]
    fn channel_mismatch_is_rejected_before_ffi() {
        let mut aec = EchoCanceller3::new(RATE, CH, CH).expect("create");
        let render = vec![0i16; FRAME];
        // Wrong channel count (2 vs creation's 1) — must be caught in Rust, never reach the C ABI.
        assert_eq!(
            aec.analyze_render(&render, 2).unwrap_err(),
            Aec3Error::ChannelMismatch
        );
    }

    #[test]
    fn wrong_frame_length_is_rejected() {
        let mut aec = EchoCanceller3::new(RATE, CH, CH).expect("create");
        let short = vec![0i16; FRAME - 1];
        assert_eq!(
            aec.analyze_render(&short, CH).unwrap_err(),
            Aec3Error::InvalidFrameLength
        );
    }

    #[test]
    fn set_delay_does_not_panic() {
        let mut aec = EchoCanceller3::new(RATE, CH, CH).expect("create");
        aec.set_delay(50);
    }

    /// Functional echo-cancellation check (Phase 5). Feeds deterministic broadband noise as the
    /// render (far-end) and a delayed copy of it as the capture (pure echo, no near-end). A
    /// correctly-wired wrapper plus a working AEC3 must suppress the echo: post-convergence
    /// output energy should be well below input energy (high ERLE). If the framing/buffering were
    /// wrong, the adaptive filter could never align render with capture and ERLE would stay near
    /// 0 dB. (>6 dB is lenient; AEC3 on pure broadband echo typically reaches >15 dB.)
    #[test]
    fn cancels_a_real_echo() {
        let mut aec = EchoCanceller3::new(RATE, CH, CH).expect("create");
        const N_FRAMES: usize = 300; // 3 s
        const WARMUP: usize = 150; // 1.5 s for filter convergence
        const ECHO_DELAY: usize = 64; // 4 ms, within AEC3's delay search range
        // Deterministic LCG so the test is reproducible.
        let mut lcg = 1u32;
        let mut render = vec![0i16; N_FRAMES * FRAME];
        for s in render.iter_mut() {
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = (((lcg >> 16) as i32 % 8000) - 4000) as i16;
        }
        // capture = render delayed by ECHO_DELAY (pure echo); zero before the delay fills.
        let mut capture = vec![0i16; N_FRAMES * FRAME];
        capture[ECHO_DELAY..].copy_from_slice(&render[..render.len() - ECHO_DELAY]);

        let mut in_energy = 0.0_f64;
        let mut out_energy = 0.0_f64;
        for f in 0..N_FRAMES {
            let r = &render[f * FRAME..(f + 1) * FRAME];
            let c = &mut capture[f * FRAME..(f + 1) * FRAME];
            aec.analyze_render(r, CH).expect("analyze_render");
            if f >= WARMUP {
                for &s in c.iter() {
                    in_energy += (s as f64) * (s as f64);
                }
            }
            aec.process_capture(c, CH, false).expect("process_capture");
            if f >= WARMUP {
                for &s in c.iter() {
                    out_energy += (s as f64) * (s as f64);
                }
            }
        }
        let erle_db = 10.0 * (in_energy / out_energy.max(1e-12)).log10();
        // Observed ~67 dB on aarch64 (pure echo, no near-end → near-full cancellation). >15 dB is
        // a safe-but-meaningful bar: a broken wrapper (out-of-sync render/capture) stays ~0 dB.
        assert!(
            erle_db > 15.0,
            "AEC3 did not suppress the echo: ERLE = {erle_db:.1} dB \
             (in_energy={in_energy:.0}, out_energy={out_energy:.0})"
        );
    }

    /// Exercises the **2-band QMF** path directly. `AudioBuffer` selects
    /// `NumBandsFromFramesPerChannel`: 160 frames/channel (16 kHz) is single-band and never
    /// touches the QMF; 320 frames/channel (32 kHz) is the 2-band path that calls the real
    /// `WebRtcSpl_AnalysisQMF` / `WebRtcSpl_SynthesisQMF` (`common_audio/signal_processing/
    /// splitting_filter.c`). The safe wrapper intentionally restricts `EchoCanceller3::new` to
    /// 16/48 kHz, so this test drives the C ABI directly (test-only; no public API is added) to
    /// prove the vendored QMF both links and behaves: output must stay finite and the echo must
    /// be suppressed (ERLE) with a delayed copy of the render as capture.
    #[test]
    fn qmf_two_band_path_cancels_echo_at_32khz() {
        // RAII guard: `fswtch_aec3_destroy` runs even if an assertion panics.
        struct RawAec(*mut crate::sys::fswtch_aec3_t);
        impl Drop for RawAec {
            fn drop(&mut self) {
                // SAFETY: `self.0` is the handle returned by `fswtch_aec3_create` below and is
                // owned exclusively by this guard; it is destroyed exactly once here.
                unsafe { crate::sys::fswtch_aec3_destroy(self.0) };
            }
        }

        const RATE: i32 = 32_000; // 320 frames/channel -> 2 bands -> QMF
        const FRAME: usize = (RATE / 100) as usize;
        const N_FRAMES: usize = 300; // 3 s
        const WARMUP: usize = 150; // 1.5 s for filter convergence
        const ECHO_DELAY: usize = 128; // 4 ms at 32 kHz

        // SAFETY: null config selects the WebRTC defaults; the remaining args are valid.
        let raw = unsafe { crate::sys::fswtch_aec3_create(std::ptr::null(), RATE, 1, 1) };
        assert!(!raw.is_null(), "32 kHz AEC3 create failed");
        let aec = RawAec(raw);

        let mut lcg = 1u32;
        let mut render = vec![0i16; N_FRAMES * FRAME];
        for s in render.iter_mut() {
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = (((lcg >> 16) as i32 % 8000) - 4000) as i16;
        }
        let mut capture = vec![0i16; N_FRAMES * FRAME];
        capture[ECHO_DELAY..].copy_from_slice(&render[..render.len() - ECHO_DELAY]);

        let mut in_energy = 0.0_f64;
        let mut out_energy = 0.0_f64;
        for f in 0..N_FRAMES {
            let r = &render[f * FRAME..(f + 1) * FRAME];
            let c = &mut capture[f * FRAME..(f + 1) * FRAME];
            // SAFETY: `aec.0` is live; `r` holds exactly FRAME interleaved samples (1 channel).
            let st = unsafe { crate::sys::fswtch_aec3_analyze_render(aec.0, r.as_ptr(), 1) };
            assert_eq!(st, 0, "analyze_render failed: {st}");
            if f >= WARMUP {
                for &s in c.iter() {
                    in_energy += (s as f64) * (s as f64);
                }
            }
            // SAFETY: `aec.0` is live; `c` is a unique, exactly-FRAME-sample buffer (1 channel).
            let st =
                unsafe { crate::sys::fswtch_aec3_process_capture(aec.0, c.as_mut_ptr(), 1, 0) };
            assert_eq!(st, 0, "process_capture failed: {st}");
            if f >= WARMUP {
                for &s in c.iter() {
                    out_energy += (s as f64) * (s as f64);
                }
            }
        }
        assert!(
            in_energy.is_finite() && out_energy.is_finite(),
            "QMF path produced non-finite energy (in={in_energy}, out={out_energy})"
        );
        let erle_db = 10.0 * (in_energy / out_energy.max(1e-12)).log10();
        eprintln!("32 kHz 2-band QMF ERLE = {erle_db:.1} dB");
        assert!(
            erle_db > 10.0,
            "real QMF path did not cancel the echo: ERLE = {erle_db:.1} dB \
             (in_energy={in_energy:.0}, out_energy={out_energy:.0})"
        );
    }

    /// Deterministic broadband noise used by the echo tests below.
    fn fill_noise(buf: &mut [i16], lcg: &mut u32) {
        for s in buf.iter_mut() {
            *lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = (((*lcg >> 16) as i32 % 8000) - 4000) as i16;
        }
    }

    /// Long render-to-capture paths (600 ms / 1100 ms) need a wider delay-estimator
    /// matched-filter bank than the WebRTC default of 5. The production configuration is
    /// 32/32 filter blocks + 512 samples of headroom + `num_filters = 32`. The internal
    /// estimator recovers the delay from that widened bank (the 40 dB bar is also cleared
    /// without the `set_delay` hint below, which WebRTC applies only on a render-delay-buffer
    /// reset). This is the acceptance case from the downstream long-delay requirement (echo
    /// gain 0.35, ERLE computed over 8-20 s).
    fn long_delay_erle(delay_ms: i32) -> f64 {
        const N_FRAMES: usize = 2_000; // 20 s at 16 kHz
        const WARMUP: usize = 800; // measure 8-20 s
        let delay_samples = (RATE as usize / 1_000) * delay_ms as usize;

        let cfg = Config::default()
            .filter_refined_length_blocks(32)
            .filter_coarse_length_blocks(32)
            .delay_headroom_samples(512)
            .delay_num_filters(32);
        let mut aec = EchoCanceller3::with_config(&cfg, RATE, CH, CH).expect("create");
        aec.set_delay(delay_ms);

        let mut lcg = 1u32;
        let mut render = vec![0i16; N_FRAMES * FRAME];
        fill_noise(&mut render, &mut lcg);
        // Echo gain 0.35, then delayed by the real path delay.
        let mut capture = vec![0i16; N_FRAMES * FRAME];
        for (dst, &src) in capture[delay_samples..]
            .iter_mut()
            .zip(render.iter().take(render.len() - delay_samples))
        {
            *dst = ((src as f32) * 0.35) as i16;
        }

        let mut in_energy = 0.0_f64;
        let mut out_energy = 0.0_f64;
        let start = std::time::Instant::now();
        for f in 0..N_FRAMES {
            let r = &render[f * FRAME..(f + 1) * FRAME];
            let c = &mut capture[f * FRAME..(f + 1) * FRAME];
            aec.analyze_render(r, CH).expect("analyze_render");
            if f >= WARMUP {
                for &s in c.iter() {
                    in_energy += (s as f64) * (s as f64);
                }
            }
            aec.process_capture(c, CH, false).expect("process_capture");
            if f >= WARMUP {
                for &s in c.iter() {
                    out_energy += (s as f64) * (s as f64);
                }
            }
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0 / N_FRAMES as f64;
        let erle = 10.0 * (in_energy / out_energy.max(1e-12)).log10();
        eprintln!("delay={delay_ms} ms: ERLE={erle:.1} dB, {elapsed_ms:.3} ms/frame");
        erle
    }

    // Split into two tests so libtest can run the two 20 s simulations in parallel.
    #[test]
    fn long_delay_cancellation_600ms() {
        let erle = long_delay_erle(600);
        assert!(erle >= 40.0, "600 ms ERLE = {erle:.1} dB (< 40)");
    }

    #[test]
    fn long_delay_cancellation_1100ms() {
        let erle = long_delay_erle(1_100);
        assert!(erle >= 40.0, "1100 ms ERLE = {erle:.1} dB (< 40)");
    }

    #[test]
    fn config_defaults_match_webrtc() {
        // Mirrors the WebRTC EchoCanceller3Config defaults (see echo_canceller3_config.h).
        let c = Config::default();
        assert_eq!(c.raw.filter_refined_length_blocks, 13);
        assert_eq!(c.raw.filter_coarse_length_blocks, 13);
        assert_eq!(c.raw.delay_headroom_samples, 32);
        assert!((c.raw.ep_strength_default_len - 0.83).abs() < 1e-6);
        assert!((c.raw.erle_min - 1.0).abs() < 1e-6);
        assert!((c.raw.erle_max_l - 4.0).abs() < 1e-6);
        assert!((c.raw.erle_max_h - 1.5).abs() < 1e-6);
        // Delay estimator defaults (EchoCanceller3Config::Delay).
        assert_eq!(c.raw.delay_default_delay, 5);
        assert_eq!(c.raw.delay_down_sampling_factor, 4);
        assert_eq!(c.raw.delay_num_filters, 5);
        assert_eq!(c.raw.delay_hysteresis_limit_blocks, 1);
        assert_eq!(c.raw.delay_fixed_capture_delay_samples, 0);
        assert!((c.raw.delay_estimate_smoothing - 0.7).abs() < 1e-6);
        assert!((c.raw.delay_estimate_smoothing_delay_found - 0.7).abs() < 1e-6);
        assert!((c.raw.delay_candidate_detection_threshold - 0.2).abs() < 1e-6);
        assert_eq!(c.raw.delay_selection_threshold_initial, 5);
        assert_eq!(c.raw.delay_selection_threshold_converged, 20);
        assert_eq!(c.raw.delay_use_external_delay_estimator, 0);

        // The v1 default table and the v1 prefix of the v2 table are separate literals but
        // `fswtch_aec3_create(NULL, ...)` seeds from the v2 table, while
        // `fswtch_aec3_default_config()` still returns the v1 table. Keep them in sync.
        // SAFETY: both accessors return pointers to static const structs; copy them.
        let v1 = unsafe { *crate::sys::fswtch_aec3_default_config() };
        let v2 = unsafe { *crate::sys::fswtch_aec3_default_config_v2() };
        assert_eq!(
            v1.filter_refined_length_blocks,
            v2.filter_refined_length_blocks
        );
        assert_eq!(
            v1.filter_coarse_length_blocks,
            v2.filter_coarse_length_blocks
        );
        assert_eq!(v1.delay_headroom_samples, v2.delay_headroom_samples);
        assert_eq!(v1.ep_strength_default_len, v2.ep_strength_default_len);
        assert_eq!(v1.erle_min, v2.erle_min);
        assert_eq!(v1.erle_max_l, v2.erle_max_l);
        assert_eq!(v1.erle_max_h, v2.erle_max_h);
    }

    #[test]
    fn config_builder_overrides_fields() {
        let c = Config::default()
            .filter_refined_length_blocks(20)
            .delay_headroom_samples(64)
            .erle_max_l(6.0);
        assert_eq!(c.raw.filter_refined_length_blocks, 20);
        assert_eq!(c.raw.filter_coarse_length_blocks, 13); // untouched
        assert_eq!(c.raw.delay_headroom_samples, 64);
        assert!((c.raw.erle_max_l - 6.0).abs() < 1e-6);

        let c = Config::default()
            .delay_num_filters(32)
            .delay_default_delay(150)
            .delay_down_sampling_factor(4)
            .delay_hysteresis_limit_blocks(2)
            .delay_fixed_capture_delay_samples(16)
            .delay_estimate_smoothing(0.6)
            .delay_estimate_smoothing_delay_found(0.8)
            .delay_candidate_detection_threshold(0.3)
            .delay_selection_thresholds(10, 40)
            .delay_use_external_delay_estimator(true);
        assert_eq!(c.raw.delay_num_filters, 32);
        assert_eq!(c.raw.delay_default_delay, 150);
        assert_eq!(c.raw.delay_hysteresis_limit_blocks, 2);
        assert_eq!(c.raw.delay_fixed_capture_delay_samples, 16);
        assert!((c.raw.delay_estimate_smoothing - 0.6).abs() < 1e-6);
        assert!((c.raw.delay_estimate_smoothing_delay_found - 0.8).abs() < 1e-6);
        assert!((c.raw.delay_candidate_detection_threshold - 0.3).abs() < 1e-6);
        assert_eq!(c.raw.delay_selection_threshold_initial, 10);
        assert_eq!(c.raw.delay_selection_threshold_converged, 40);
        assert_eq!(c.raw.delay_use_external_delay_estimator, 1);
    }

    #[test]
    fn rejects_invalid_delay_estimator_config() {
        for cfg in [
            Config::default().delay_num_filters(0),
            Config::default().delay_down_sampling_factor(0),
            // WebRTC only supports the 4/8 decimation factors.
            Config::default().delay_down_sampling_factor(5),
            // default_delay beyond the default 5-filter buffer capacity (24*5 + 33 = 153).
            Config::default().delay_default_delay(154),
            Config::default().delay_estimate_smoothing(2.0),
            Config::default().delay_candidate_detection_threshold(-0.1),
            Config::default().delay_selection_thresholds(-1, 20),
            Config::default().delay_selection_thresholds(0, 20),
            Config::default().delay_selection_thresholds(5, 251),
            // initial > converged violates MatchedFilterLagAggregator's invariant.
            Config::default().delay_selection_thresholds(40, 20),
            Config::default().delay_fixed_capture_delay_samples(5001),
            // WebRTC's validated headroom cap, and the buffer-capacity coupling:
            // 3712 / 64 = 58 blocks > 24 * 1 + 33 = 57.
            Config::default().delay_headroom_samples(5001),
            Config::default()
                .delay_num_filters(1)
                .delay_headroom_samples(3712),
        ] {
            assert_eq!(
                EchoCanceller3::with_config(&cfg, RATE, CH, CH).unwrap_err(),
                Aec3Error::CreateFailed
            );
        }
    }

    #[test]
    fn external_delay_estimator_requires_set_delay() {
        let cfg = Config::default().delay_use_external_delay_estimator(true);
        let mut aec = EchoCanceller3::with_config(&cfg, RATE, CH, CH).expect("create");
        let mut capture = vec![0i16; FRAME];
        // WebRTC skips the echo remover entirely until an external delay is supplied.
        assert_eq!(
            aec.process_capture(&mut capture, CH, false).unwrap_err(),
            Aec3Error::ExternalDelayNotSet
        );
        aec.set_delay(600);
        let render = vec![0i16; FRAME];
        aec.analyze_render(&render, CH).expect("analyze_render");
        aec.process_capture(&mut capture, CH, false)
            .expect("process_capture after set_delay");
    }

    #[test]
    fn accepts_supported_down_sampling_factors() {
        // Both of WebRTC's decimation factors must stay accepted.
        for factor in [4, 8] {
            let cfg = Config::default().delay_down_sampling_factor(factor);
            assert!(
                EchoCanceller3::with_config(&cfg, RATE, CH, CH).is_ok(),
                "factor {factor} rejected"
            );
        }
    }

    #[test]
    fn external_delay_estimator_requires_paired_render() {
        let cfg = Config::default().delay_use_external_delay_estimator(true);
        let mut aec = EchoCanceller3::with_config(&cfg, RATE, CH, CH).expect("create");
        aec.set_delay(600);
        let render = vec![0i16; FRAME];
        let mut capture = vec![0i16; FRAME];
        // Capture without a preceding render would carry a negative call-count skew into
        // AlignFromExternalDelay, so the C ABI rejects it.
        assert_eq!(
            aec.process_capture(&mut capture, CH, false).unwrap_err(),
            Aec3Error::FrameOrder
        );
        aec.analyze_render(&render, CH).expect("analyze_render");
        aec.process_capture(&mut capture, CH, false)
            .expect("paired capture");
        // Two renders before one capture are rejected as well.
        aec.analyze_render(&render, CH).expect("analyze_render");
        assert_eq!(
            aec.analyze_render(&render, CH).unwrap_err(),
            Aec3Error::FrameOrder
        );
        aec.process_capture(&mut capture, CH, false)
            .expect("paired capture");
    }

    #[test]
    fn set_delay_clamps_to_buffer_capacity() {
        let cfg = Config::default().delay_use_external_delay_estimator(true);
        let mut aec = EchoCanceller3::with_config(&cfg, RATE, CH, CH).expect("create");
        let render = vec![0i16; FRAME];
        let mut capture = vec![0i16; FRAME];
        // Out-of-range hints must be clamped while they are the active value. The applied
        // delay is observable through the metrics; the default 5-filter capacity is
        // 153 blocks = 612 ms.
        for (delay_ms, expected) in [(-10_000, 0..=4), (600, 596..=604), (10_000_000, 600..=620)] {
            aec.set_delay(delay_ms);
            for _ in 0..20 {
                aec.analyze_render(&render, CH).expect("analyze_render");
                aec.process_capture(&mut capture, CH, false)
                    .expect("process_capture");
            }
            let applied = aec.get_metrics().delay_ms;
            assert!(
                expected.contains(&applied),
                "hint {delay_ms} applied as {applied} ms"
            );
        }
    }

    #[test]
    fn from_raw_external_handle_still_requires_delay() {
        // The external-mode state checks live in the C ABI, so they must hold for a handle
        // adopted through from_raw (which cannot know the creating config).
        let cfg = Config::default().delay_use_external_delay_estimator(true);
        // SAFETY: `cfg.raw` is a valid v2 config; the rate/channel args are valid.
        let raw = unsafe { crate::sys::fswtch_aec3_create_v2(&cfg.raw, RATE, 1, 1) };
        assert!(!raw.is_null(), "v2 external-mode create failed");
        // SAFETY: `raw` is a live handle created just above; this wrapper takes ownership.
        let mut aec = unsafe { EchoCanceller3::from_raw(raw, RATE, 1, 1) }.expect("wrap");
        let mut capture = vec![0i16; FRAME];
        assert_eq!(
            aec.process_capture(&mut capture, CH, false).unwrap_err(),
            Aec3Error::ExternalDelayNotSet
        );
        aec.set_delay(600);
        aec.analyze_render(&vec![0i16; FRAME], CH)
            .expect("analyze_render");
        aec.process_capture(&mut capture, CH, false)
            .expect("paired capture");
    }

    #[test]
    fn accepts_default_delay_at_buffer_capacity() {
        // The render-delay buffer holds 24 blocks per matched filter + 33.
        let at_capacity = Config::default()
            .delay_num_filters(1)
            .delay_default_delay(57);
        assert!(EchoCanceller3::with_config(&at_capacity, RATE, CH, CH).is_ok());
        let over = Config::default()
            .delay_num_filters(1)
            .delay_default_delay(58);
        assert_eq!(
            EchoCanceller3::with_config(&over, RATE, CH, CH).unwrap_err(),
            Aec3Error::CreateFailed
        );
    }

    #[test]
    fn v2_rejects_bad_abi_header() {
        // SAFETY: pure accessor with no pointer arguments.
        let abi = unsafe { crate::sys::fswtch_aec3_config_v2_abi_version() };
        assert_eq!(abi, 2, "FSWTCH_AEC3_CONFIG_V2_ABI_VERSION changed");
        // SAFETY: the default v2 config is a static const struct; copy it.
        let mut cfg = unsafe { *crate::sys::fswtch_aec3_default_config_v2() };
        cfg.abi_version = 99;
        // SAFETY: the struct is valid; the ABI header is intentionally wrong.
        let bad = unsafe { crate::sys::fswtch_aec3_create_v2(&cfg, RATE, 1, 1) };
        assert!(bad.is_null(), "v2 accepted an unknown abi_version");
        // SAFETY: take a fresh copy so only struct_size is wrong.
        let mut cfg = unsafe { *crate::sys::fswtch_aec3_default_config_v2() };
        cfg.struct_size = 0;
        // SAFETY: the struct is valid; struct_size is intentionally truncated.
        let bad = unsafe { crate::sys::fswtch_aec3_create_v2(&cfg, RATE, 1, 1) };
        assert!(bad.is_null(), "v2 accepted a truncated struct_size");
    }

    /// The v1 `fswtch_aec3_create(NULL, ...)` path must remain sample-identical to the v2
    /// default config; existing 0.13.x consumers must not change behavior.
    #[test]
    fn v1_null_config_matches_v2_default() {
        // SAFETY: null config selects the WebRTC defaults; args are valid.
        let raw = unsafe { crate::sys::fswtch_aec3_create(std::ptr::null(), RATE, 1, 1) };
        assert!(!raw.is_null(), "v1 AEC3 create failed");
        // SAFETY: `raw` is a live handle created just above; this wrapper takes ownership and
        // destroys it on drop, and the rate/channel counts match the create call.
        let mut v1 = unsafe { EchoCanceller3::from_raw(raw, RATE, 1, 1) }.expect("v1 wrap");
        let mut v2 = EchoCanceller3::new(RATE, CH, CH).expect("v2 create");

        let mut lcg = 1u32;
        let mut render = vec![0i16; FRAME];
        let mut capture_v1 = vec![0i16; FRAME];
        let mut capture_v2 = vec![0i16; FRAME];
        for f in 0..100 {
            fill_noise(&mut render, &mut lcg);
            capture_v1.copy_from_slice(&render);
            capture_v2.copy_from_slice(&render);
            v1.analyze_render(&render, CH).expect("v1 analyze_render");
            v2.analyze_render(&render, CH).expect("v2 analyze_render");
            v1.process_capture(&mut capture_v1, CH, false)
                .expect("v1 process_capture");
            v2.process_capture(&mut capture_v2, CH, false)
                .expect("v2 process_capture");
            assert_eq!(
                capture_v1, capture_v2,
                "v1 and v2 default configs diverged at frame {f}"
            );
        }
    }

    #[test]
    fn with_config_runs_pipeline() {
        // A tuned config (longer filter, larger delay headroom) must flow Rust -> C ABI ->
        // EchoCanceller3 ctor and still process without error.
        let cfg = Config::default()
            .filter_refined_length_blocks(20)
            .filter_coarse_length_blocks(20)
            .delay_headroom_samples(64);
        let mut aec = EchoCanceller3::with_config(&cfg, RATE, CH, CH).expect("create");
        let render = vec![0i16; FRAME];
        let mut capture = vec![0i16; FRAME];
        for _ in 0..20 {
            aec.analyze_render(&render, CH).expect("analyze_render");
            aec.process_capture(&mut capture, CH, false)
                .expect("process_capture");
        }
        let _ = aec.get_metrics();
    }
}
