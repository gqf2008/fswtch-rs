//! Safe owned wrapper over the **full** WebRTC AGC2 (`GainController2`).
//!
//! This is distinct from [`crate::GainController2`], which exposes only the fixed-gain + limiter
//! stage with the adaptive path disabled. [`Agc2`] drives the complete adaptive controller:
//!
//! * the analog **input volume controller** (recommends a capture volume; it does not change the
//!   samples itself),
//! * the **adaptive digital gain** (RNN-VAD speech detection + speech-level estimation),
//! * the **saturation protector** and **clipping predictor**, and
//! * the **fixed digital gain + limiter** stage.
//!
//! [`Agc2`] is an RAII handle: [`Agc2::new`] allocates the underlying C++ object and [`Drop`]
//! calls the matching destroy. It is `!Send` / `!Sync` because the C++ state is mutated through
//! `&self`-shaped accessors and must be serialized.
//!
//! Frames are interleaved signed 16-bit PCM (FreeSWITCH `SLIN16`/`SLIN32`/`SLIN48`), exactly one
//! **10 ms** frame per call — `sample_rate_hz / 100` samples per channel. The 20 ms FreeSWITCH
//! default frame is rejected with [`Agc2Error::InvalidFrameLength`] at the Rust layer; split it
//! into two 10 ms frames before calling.

use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::sys;

/// Errors returned by [`Agc2`].
///
/// One variant per negative status code exposed by `fswtch_agc2_full_c_api.h`; the enum is
/// `#[non_exhaustive]` so new codes can be added without a breaking change.
#[non_exhaustive]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Agc2Error {
    /// The C ABI received a null handle or buffer (code `-1`).
    NullArg,
    /// The sample rate is not one of 16000 / 32000 / 48000 (code `-2`).
    UnsupportedRate,
    /// The frame length is not exactly `sample_rate_hz / 100` samples per channel (code `-3`).
    /// Also returned by the Rust layer for a 20 ms frame.
    InvalidFrameLength,
    /// The channel count is not 1 or 2 (code `-4`).
    InvalidChannels,
    /// A tuning value was out of range, or handle construction failed (code `-5`, and a null
    /// return from `fswtch_agc2_full_create`, which also covers allocation failure).
    InvalidConfig,
    /// A C++ exception was caught inside the FFI boundary (code `-6`).
    Exception,
    /// An unrecognized status code.
    Unknown(i32),
}

impl std::fmt::Display for Agc2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NullArg => write!(f, "null handle or buffer"),
            Self::UnsupportedRate => write!(f, "sample rate is not 16000/32000/48000"),
            Self::InvalidFrameLength => {
                write!(f, "frame is not one 10 ms frame (rate/100 samples/channel)")
            }
            Self::InvalidChannels => write!(f, "channel count is not 1 or 2"),
            Self::InvalidConfig => write!(f, "invalid AGC2 tuning or handle allocation failure"),
            Self::Exception => write!(f, "C++ exception inside the FFI boundary"),
            Self::Unknown(code) => write!(f, "unknown AGC2 status code {code}"),
        }
    }
}

impl std::error::Error for Agc2Error {}

/// Result alias for [`Agc2`] operations.
pub type Agc2Result<T> = std::result::Result<T, Agc2Error>;

fn error_from_code(code: i32) -> Agc2Error {
    match code {
        -1 => Agc2Error::NullArg,
        -2 => Agc2Error::UnsupportedRate,
        -3 => Agc2Error::InvalidFrameLength,
        -4 => Agc2Error::InvalidChannels,
        -5 => Agc2Error::InvalidConfig,
        -6 => Agc2Error::Exception,
        other => Agc2Error::Unknown(other),
    }
}

fn check(status: i32) -> Agc2Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(error_from_code(status))
    }
}

/// Safe builder over `fswtch_agc2_full_config_t`.
///
/// [`Agc2Config::new`] starts from the upstream default tuning exposed by
/// `fswtch_agc2_full_config_default()` and then lets you override individual fields. Only sample
/// rates 16000 / 32000 / 48000 and 1 or 2 channels are accepted; [`Agc2::new`] re-validates the
/// config so a builder call that sets an unsupported rate/channel count is rejected there too.
///
/// The input-volume-controller and adaptive-digital-gain groups each have an `enable` switch. Both
/// default to off, so a default config is just the fixed-gain + limiter stage (set
/// [`fixed_digital_gain_db`](Self::fixed_digital_gain_db)).
#[derive(Debug, Clone, Copy)]
pub struct Agc2Config {
    raw: sys::fswtch_agc2_full_config_t,
}

impl Default for Agc2Config {
    /// Default tuning for 16 kHz mono (the common FreeSWITCH `SLIN16` endpoint rate).
    fn default() -> Self {
        Self::new(16_000, 1).expect("16 kHz mono is a supported AGC2 configuration")
    }
}

impl Agc2Config {
    /// Starts from the upstream default tuning for `sample_rate_hz` / `num_channels`.
    ///
    /// Returns [`Agc2Error::UnsupportedRate`] unless the rate is 16000, 32000 or 48000, and
    /// [`Agc2Error::InvalidChannels`] unless the channel count is 1 or 2.
    pub fn new(sample_rate_hz: i32, num_channels: usize) -> Agc2Result<Self> {
        // Reject before the `as i32` cast: a huge `usize` would otherwise wrap
        // into a different, apparently valid channel count.
        let num_channels = i32::try_from(num_channels).map_err(|_| Agc2Error::InvalidChannels)?;
        let mut raw = sys::fswtch_agc2_full_config_t::default();
        // SAFETY: `&mut raw` is a valid, writable `fswtch_agc2_full_config_t` for the duration of
        // the call; the function only writes into it and reads by-value primitives.
        let status =
            unsafe { sys::fswtch_agc2_full_config_default(&mut raw, sample_rate_hz, num_channels) };
        if status != 0 {
            return Err(error_from_code(status));
        }
        let config = Self { raw };
        config.validate()?;
        Ok(config)
    }

    /// Returns the supported sample rates.
    pub const fn supported_rates() -> [i32; 3] {
        [16_000, 32_000, 48_000]
    }

    fn validate(&self) -> Agc2Result<()> {
        if !Self::supported_rates().contains(&self.raw.sample_rate_hz) {
            return Err(Agc2Error::UnsupportedRate);
        }
        if !matches!(self.raw.num_channels, 1 | 2) {
            return Err(Agc2Error::InvalidChannels);
        }
        Ok(())
    }

    /// Sets the sample rate (16000, 32000 or 48000). Validated when passed to [`Agc2::new`].
    pub fn sample_rate_hz(mut self, sample_rate_hz: i32) -> Self {
        self.raw.sample_rate_hz = sample_rate_hz;
        self
    }

    /// Sets the channel count (1 or 2). Validated when passed to [`Agc2::new`].
    pub fn num_channels(mut self, num_channels: usize) -> Self {
        // Out-of-range values must not wrap into a valid count; map them to a
        // sentinel that `validate`/the C ABI rejects.
        self.raw.num_channels = i32::try_from(num_channels).unwrap_or(i32::MAX);
        self
    }

    // ---- Input volume controller -------------------------------------------------------------

    /// Enables the analog input volume controller (off by default).
    pub fn input_volume_controller(mut self, enabled: bool) -> Self {
        self.raw.enable_input_volume_controller = enabled as i32;
        self
    }

    /// Minimum input volume the controller may recommend (default 20).
    pub fn min_input_volume(mut self, volume: i32) -> Self {
        self.raw.min_input_volume = volume;
        self
    }

    /// Input volume considered "clipped" (default 70).
    pub fn clipped_level_min(mut self, level: i32) -> Self {
        self.raw.clipped_level_min = level;
        self
    }

    /// Input-volume step applied when clipping is detected (default 15).
    pub fn clipped_level_step(mut self, step: i32) -> Self {
        self.raw.clipped_level_step = step;
        self
    }

    /// Fraction of clipped samples that triggers a volume step (default 0.1).
    pub fn clipped_ratio_threshold(mut self, ratio: f32) -> Self {
        self.raw.clipped_ratio_threshold = ratio;
        self
    }

    /// Frames to wait after a clipping event (default 300).
    pub fn clipped_wait_frames(mut self, frames: i32) -> Self {
        self.raw.clipped_wait_frames = frames;
        self
    }

    /// Enables the clipping predictor (on by default).
    pub fn clipping_predictor(mut self, enabled: bool) -> Self {
        self.raw.enable_clipping_predictor = enabled as i32;
        self
    }

    /// Target speech-level range in dBFS. Both bounds are stored as separate fields upstream;
    /// pass `max_dbfs` (default -12) and `min_dbfs` (default -50).
    pub fn target_range_dbfs(mut self, max_dbfs: i32, min_dbfs: i32) -> Self {
        self.raw.target_range_max_dbfs = max_dbfs;
        self.raw.target_range_min_dbfs = min_dbfs;
        self
    }

    /// Frames between recommended input-volume updates (default 100).
    pub fn update_input_volume_wait_frames(mut self, frames: i32) -> Self {
        self.raw.update_input_volume_wait_frames = frames;
        self
    }

    /// Speech-probability threshold used by the input volume controller (default 0.7).
    pub fn speech_probability_threshold(mut self, threshold: f32) -> Self {
        self.raw.speech_probability_threshold = threshold;
        self
    }

    /// Speech-ratio threshold used by the input volume controller (default 0.6).
    pub fn speech_ratio_threshold(mut self, threshold: f32) -> Self {
        self.raw.speech_ratio_threshold = threshold;
        self
    }

    // ---- Adaptive digital gain ---------------------------------------------------------------

    /// Enables the adaptive digital gain (off by default).
    pub fn adaptive_digital(mut self, enabled: bool) -> Self {
        self.raw.enable_digital_adaptive = enabled as i32;
        self
    }

    /// Headroom below full scale kept by the adaptive gain (default 5 dB).
    pub fn headroom_db(mut self, headroom_db: f32) -> Self {
        self.raw.headroom_db = headroom_db;
        self
    }

    /// Maximum adaptive gain (default 50 dB).
    pub fn max_gain_db(mut self, max_gain_db: f32) -> Self {
        self.raw.max_gain_db = max_gain_db;
        self
    }

    /// Initial adaptive gain (default 15 dB; use 0 for a "grow from unity" test).
    pub fn initial_gain_db(mut self, initial_gain_db: f32) -> Self {
        self.raw.initial_gain_db = initial_gain_db;
        self
    }

    /// Maximum gain change per second (default 6 dB/s).
    pub fn max_gain_change_db_per_second(mut self, rate_db_per_sec: f32) -> Self {
        self.raw.max_gain_change_db_per_second = rate_db_per_sec;
        self
    }

    /// Maximum estimated output noise level in dBFS (default -50 dBFS).
    pub fn max_output_noise_level_dbfs(mut self, dbfs: f32) -> Self {
        self.raw.max_output_noise_level_dbfs = dbfs;
        self
    }

    // ---- Fixed digital gain ------------------------------------------------------------------

    /// Fixed digital gain in dB, in `[0, 50)` (default 0).
    pub fn fixed_digital_gain_db(mut self, gain_db: f32) -> Self {
        self.raw.fixed_digital_gain_db = gain_db;
        self
    }
}

/// An owned full WebRTC AGC2 (`GainController2`) handle.
///
/// Feed one 10 ms interleaved frame at a time. When the input volume controller is enabled, call
/// [`analyze`](Self::analyze) before [`process`](Self::process) on the same frame to feed clipping
/// prediction / input-volume analysis; otherwise [`process`](Self::process) alone is sufficient.
pub struct Agc2 {
    raw: NonNull<sys::fswtch_agc2_full_t>,
    sample_rate_hz: i32,
    num_channels: usize,
    // The C++ controller mutates state through `&self`-shaped accessors and is not thread-safe;
    // all calls must be serialized.
    _marker: PhantomData<*const ()>,
}

impl Agc2 {
    /// Creates the full AGC2 controller from `config`.
    ///
    /// Returns [`Agc2Error::UnsupportedRate`] / [`Agc2Error::InvalidChannels`] for an unsupported
    /// rate or channel count, and [`Agc2Error::InvalidConfig`] when the C ABI rejects the tuning
    /// or allocation fails.
    pub fn new(config: &Agc2Config) -> Agc2Result<Self> {
        config.validate()?;
        // SAFETY: `&config.raw` is a valid pointer to a fully initialized config for the duration
        // of the call. A null return signals a rejected config / allocation failure.
        let raw = unsafe { sys::fswtch_agc2_full_create(&config.raw) };
        let raw = NonNull::new(raw).ok_or(Agc2Error::InvalidConfig)?;
        Ok(Self {
            raw,
            sample_rate_hz: config.raw.sample_rate_hz,
            num_channels: config.raw.num_channels as usize,
            _marker: PhantomData,
        })
    }

    /// Samples per channel in one 10 ms frame.
    fn frames_per_channel(&self) -> usize {
        self.sample_rate_hz as usize / 100
    }

    /// Total interleaved samples in one 10 ms frame.
    fn expected_frame_len(&self) -> usize {
        self.frames_per_channel() * self.num_channels
    }

    /// Analyzes one 10 ms interleaved frame (clipping prediction + input-volume analysis).
    ///
    /// `frame` must contain exactly `sample_rate_hz / 100 * num_channels` samples (160 / 320 /
    /// 480 per channel at 16 / 32 / 48 kHz); a 20 ms frame is rejected before reaching the C ABI.
    /// `applied_input_volume` is the volume currently applied by the caller, in `[0, 255]`.
    /// Pass 0 when the applied volume is unknown or no analog volume is applied: upstream treats
    /// 0 as "no applied volume", so the input-volume controller suspends its updates and
    /// [`recommended_input_volume`](Self::recommended_input_volume) reports `Some(0)` from the
    /// second processed frame on (the first `process` may report the one-time startup minimum).
    /// When the controller was created with the input-volume controller disabled, this call is
    /// a no-op.
    /// The C ABI clamps out-of-range values.
    pub fn analyze(&mut self, applied_input_volume: i32, frame: &[i16]) -> Agc2Result<()> {
        if frame.len() != self.expected_frame_len() {
            return Err(Agc2Error::InvalidFrameLength);
        }
        // SAFETY: `self.raw` is a live owned handle; `frame.as_ptr()`/`len()` describe a valid
        // `int16_t` buffer of exactly `frames_per_channel * num_channels` samples for the call.
        let status = unsafe {
            sys::fswtch_agc2_full_analyze(
                self.raw.as_ptr(),
                applied_input_volume,
                frame.as_ptr(),
                self.frames_per_channel(),
            )
        };
        check(status)
    }

    /// Processes one 10 ms interleaved frame in place (adaptive digital + fixed gain + limiter).
    ///
    /// `frame` must contain exactly `sample_rate_hz / 100 * num_channels` samples; the processed
    /// samples overwrite it. `input_volume_changed` signals that the caller changed the applied
    /// input volume since the previous frame.
    pub fn process(&mut self, input_volume_changed: bool, frame: &mut [i16]) -> Agc2Result<()> {
        if frame.len() != self.expected_frame_len() {
            return Err(Agc2Error::InvalidFrameLength);
        }
        // SAFETY: `self.raw` is a live owned handle; `frame.as_mut_ptr()`/`len()` describe a valid
        // mutable `int16_t` buffer of exactly `frames_per_channel * num_channels` samples; the C
        // side reads and writes back at most that many.
        let status = unsafe {
            sys::fswtch_agc2_full_process(
                self.raw.as_ptr(),
                input_volume_changed as i32,
                frame.as_mut_ptr(),
                self.frames_per_channel(),
            )
        };
        check(status)
    }

    /// The input volume recommended by the controller, or `None` when no recommendation is
    /// available (including when the input volume controller is disabled, or on an internal
    /// error). Values are in the same `[0, 255]` scale as `analyze`'s `applied_input_volume`.
    ///
    /// `Some(0)` is the controller's "no applied volume" sentinel (it is what `analyze(0, …)`
    /// yields from the second processed frame on; the first `process` may report the startup
    /// minimum). Do not apply it as a mute; only apply a recommendation greater than zero.
    pub fn recommended_input_volume(&self) -> Option<i32> {
        let mut out = 0_i32;
        // SAFETY: `self.raw` is live; `&mut out` is a valid writable `int32_t` for the call. The
        // C ABI takes a non-const handle pointer but only reads controller state.
        let status =
            unsafe { sys::fswtch_agc2_full_recommended_input_volume(self.raw.as_ptr(), &mut out) };
        if status == 1 { Some(out) } else { None }
    }

    /// Sets the fixed digital gain (dB in `[0, 50)`).
    ///
    /// Out-of-range values are ignored by the C ABI; this method deliberately has no `Result`
    /// because the valid range is small and a rejected update leaves the previous gain in place.
    pub fn set_fixed_gain_db(&mut self, gain_db: f32) {
        // SAFETY: `self.raw` is live; the C ABI only stores the value after range-checking it.
        let _status =
            unsafe { sys::fswtch_agc2_full_set_fixed_gain_db(self.raw.as_ptr(), gain_db) };
    }

    /// Tells the input volume controller whether the capture output is actually used.
    pub fn set_capture_output_used(&mut self, used: bool) {
        // SAFETY: `self.raw` is live; the C ABI only forwards the boolean to the controller.
        let _status = unsafe {
            sys::fswtch_agc2_full_set_capture_output_used(self.raw.as_ptr(), used as i32)
        };
    }

    /// The sample rate this controller was created with (Hz).
    pub fn sample_rate_hz(&self) -> i32 {
        self.sample_rate_hz
    }

    /// The channel count this controller was created with.
    pub fn num_channels(&self) -> usize {
        self.num_channels
    }
}

impl Drop for Agc2 {
    fn drop(&mut self) {
        // SAFETY: `self.raw` owns exactly one `fswtch_agc2_full_t` allocated by
        // `fswtch_agc2_full_create`; the handle is exclusively owned, so a single destroy is
        // correct.
        unsafe { sys::fswtch_agc2_full_destroy(self.raw.as_ptr()) };
    }
}

impl std::fmt::Debug for Agc2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Agc2")
            .field("ptr", &self.raw)
            .field("rate_hz", &self.sample_rate_hz)
            .field("channels", &self.num_channels)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: i32 = 16_000;
    const CH: usize = 1;
    const FRAME: usize = (RATE as usize) / 100 * CH; // 160 samples / 10 ms

    fn sine(amp: f32, rate: i32, len: usize) -> Vec<i16> {
        (0..len)
            .map(|i| {
                (amp * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / rate as f32).sin()) as i16
            })
            .collect()
    }

    fn rms(frame: &[i16]) -> f64 {
        let sum: f64 = frame.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum / frame.len() as f64).sqrt()
    }

    /// Speech-like stimulus for the adaptive path: a voiced 200 Hz harmonic series with formant
    /// emphasis near 700 / 1200 Hz, amplitude-modulated at 4 Hz (full depth). This is the shape
    /// that WebRTC's RNN VAD reliably scores as speech, which is required before the adaptive
    /// digital gain is allowed to rise. One 10 ms frame per channel; `start_sample` is the global
    /// sample index so phase is continuous across frames.
    fn speech_like_frame(start_sample: usize, amp: f32, rate: i32, len: usize) -> Vec<i16> {
        const F0_HZ: f32 = 200.0;
        const HARMONICS: usize = 20;
        let mut frame = Vec::with_capacity(len);
        for i in 0..len {
            let n = (start_sample + i) as f32;
            let t = n / rate as f32;
            let mut sample = 0.0_f32;
            for k in 1..=HARMONICS {
                let freq = F0_HZ * k as f32;
                // Weak formant emphasis near 700 Hz and 1200 Hz makes this a voiced vowel-like
                // signal rather than a flat harmonic stack.
                let weight = 1.0 / k as f32
                    + 3.0 * (-((freq - 700.0) / 150.0).powi(2)).exp()
                    + 2.0 * (-((freq - 1200.0) / 200.0).powi(2)).exp();
                sample += weight * (2.0 * std::f32::consts::PI * freq * n / rate as f32).sin();
            }
            let modulation = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
            frame.push((amp * modulation * sample) as i16);
        }
        frame
    }

    #[test]
    fn constructs_at_supported_rates_and_channels() {
        for &rate in &[16_000, 32_000, 48_000] {
            let config = Agc2Config::new(rate, 1).expect("config");
            let agc = Agc2::new(&config).expect("create mono");
            assert_eq!(agc.sample_rate_hz(), rate);
            assert_eq!(agc.num_channels(), 1);
        }
        let config = Agc2Config::new(16_000, 2).expect("config");
        let agc = Agc2::new(&config).expect("create stereo");
        assert_eq!(agc.num_channels(), 2);
    }

    #[test]
    fn rejects_unsupported_rate_and_channels() {
        assert_eq!(
            Agc2Config::new(8_000, 1).unwrap_err(),
            Agc2Error::UnsupportedRate
        );
        assert_eq!(
            Agc2Config::new(44_100, 1).unwrap_err(),
            Agc2Error::UnsupportedRate
        );
        assert_eq!(
            Agc2Config::new(16_000, 0).unwrap_err(),
            Agc2Error::InvalidChannels
        );
        assert_eq!(
            Agc2Config::new(16_000, 3).unwrap_err(),
            Agc2Error::InvalidChannels
        );
        // A channel count wider than `i32` must not wrap into a valid count.
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            Agc2Config::new(16_000, (1usize << 32) + 2).unwrap_err(),
            Agc2Error::InvalidChannels
        );
        // A builder that invalidates the config must be caught by `Agc2::new` as well.
        let bad = Agc2Config::new(16_000, 1).unwrap().sample_rate_hz(22_050);
        assert_eq!(Agc2::new(&bad).unwrap_err(), Agc2Error::UnsupportedRate);
        let bad = Agc2Config::new(16_000, 1).unwrap().num_channels(6);
        assert_eq!(Agc2::new(&bad).unwrap_err(), Agc2Error::InvalidChannels);
    }

    #[test]
    fn rejects_20ms_frame_before_ffi() {
        let config = Agc2Config::new(RATE, CH).unwrap();
        let mut agc = Agc2::new(&config).expect("create");
        let twenty_ms = vec![0_i16; FRAME * 2];
        assert_eq!(
            agc.process(false, &mut twenty_ms.clone()).unwrap_err(),
            Agc2Error::InvalidFrameLength
        );
        assert_eq!(
            agc.analyze(0, &twenty_ms).unwrap_err(),
            Agc2Error::InvalidFrameLength
        );
    }

    #[test]
    fn fixed_gain_doubles_rms() {
        let config = Agc2Config::new(RATE, CH)
            .unwrap()
            .fixed_digital_gain_db(6.0);
        let mut agc = Agc2::new(&config).expect("create");

        let input = sine(1000.0, RATE, FRAME);
        let in_rms = rms(&input);
        let mut out = input.clone();
        agc.process(false, &mut out).expect("process");
        let out_rms = rms(&out);
        let ratio = out_rms / in_rms;
        assert!(
            (1.8..=2.2).contains(&ratio),
            "+6 dB fixed gain should roughly double RMS: ratio = {ratio:.3} \
             (in_rms = {in_rms:.1}, out_rms = {out_rms:.1})"
        );
    }

    #[test]
    fn adaptive_digital_gain_rises() {
        const AMP: f32 = 500.0; // ~-36 dBFS peak: low enough that the gain can grow.
        const N_FRAMES: usize = 300; // 3 s
        const MEASURE_FROM: usize = 200; // average the last 1 s (steady state)
        let config = Agc2Config::new(RATE, CH)
            .unwrap()
            .adaptive_digital(true)
            .initial_gain_db(0.0)
            .max_gain_db(30.0);
        let mut agc = Agc2::new(&config).expect("create");

        let mut in_energy = 0.0_f64;
        let mut out_energy = 0.0_f64;
        let mut in_count = 0usize;
        for f in 0..N_FRAMES {
            let start = f * FRAME;
            let input = speech_like_frame(start, AMP, RATE, FRAME);
            let mut frame = input.clone();
            agc.process(false, &mut frame).expect("process");
            if f >= MEASURE_FROM {
                in_energy += input.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>();
                out_energy += frame.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>();
                in_count += FRAME;
            }
        }
        let in_rms = (in_energy / in_count as f64).sqrt();
        let out_rms = (out_energy / in_count as f64).sqrt();
        let gain_db = 20.0 * (out_rms / in_rms.max(1e-9)).log10();
        eprintln!(
            "adaptive AGC2 gain after 3 s: {gain_db:.2} dB (in_rms = {in_rms:.1}, out_rms = {out_rms:.1})"
        );
        assert!(
            gain_db >= 6.0,
            "adaptive digital gain did not rise by at least 6 dB: {gain_db:.2} dB"
        );
    }

    #[test]
    fn recommended_input_volume_available_when_controller_enabled() {
        let config = Agc2Config::new(RATE, CH)
            .unwrap()
            .input_volume_controller(true);
        let mut agc = Agc2::new(&config).expect("create");
        assert_eq!(agc.recommended_input_volume(), None);

        // Feed 3 s of a speech-like signal; the controller updates every 100 frames by default.
        // A non-zero applied volume is required: 0 is the "no applied volume" sentinel and
        // would suppress every recommendation (the test would then only observe Some(0)).
        for f in 0..300 {
            let frame = speech_like_frame(f * FRAME, 800.0, RATE, FRAME);
            agc.analyze(100, &frame).expect("analyze");
            let mut frame = frame;
            agc.process(false, &mut frame).expect("process");
        }
        let volume = agc.recommended_input_volume();
        assert!(
            volume.is_some(),
            "input volume controller enabled but no recommendation after 3 s"
        );
        if let Some(v) = volume {
            assert!(
                (1..=255).contains(&v),
                "recommended volume out of range (0 means no applied volume): {v}"
            );
        }
    }

    #[test]
    fn two_instances_are_deterministic() {
        let config = Agc2Config::new(RATE, CH)
            .unwrap()
            .adaptive_digital(true)
            .initial_gain_db(0.0);
        let mut a = Agc2::new(&config).expect("create a");
        let mut b = Agc2::new(&config).expect("create b");
        for f in 0..100 {
            let input = speech_like_frame(f * FRAME, 800.0, RATE, FRAME);
            let mut fa = input.clone();
            let mut fb = input;
            a.process(false, &mut fa).expect("a");
            b.process(false, &mut fb).expect("b");
            assert_eq!(fa, fb, "frames diverged at frame {f}");
        }
    }

    #[test]
    fn thirty_seconds_are_stable() {
        let config = Agc2Config::new(RATE, CH)
            .unwrap()
            .input_volume_controller(true)
            .adaptive_digital(true)
            .initial_gain_db(0.0);
        let mut agc = Agc2::new(&config).expect("create");
        let mut out_energy = 0.0_f64;
        for f in 0..3_000 {
            let frame = speech_like_frame(f * FRAME, 800.0, RATE, FRAME);
            agc.analyze(0, &frame).expect("analyze");
            let mut frame = frame;
            agc.process(false, &mut frame).expect("process");
            out_energy += frame.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>();
        }
        assert!(
            out_energy.is_finite() && out_energy > 0.0,
            "30 s of processing produced a pathological output energy: {out_energy}"
        );
        assert!(agc.recommended_input_volume().is_some());
    }

    #[test]
    fn stereo_processes_interleaved_frames() {
        let mut agc = Agc2::new(&Agc2Config::new(16_000, 2).unwrap()).expect("create");
        // 160 frames/channel * 2 channels = 320 interleaved samples.
        let mut frame = vec![0_i16; 320];
        agc.process(false, &mut frame).expect("process stereo");
        assert_eq!(frame.len(), 320);
    }

    #[test]
    fn rejects_non_finite_tuning() {
        let cases = [
            Agc2Config::new(16_000, 1)
                .unwrap()
                .fixed_digital_gain_db(f32::NAN),
            Agc2Config::new(16_000, 1)
                .unwrap()
                .adaptive_digital(true)
                .headroom_db(f32::INFINITY),
            Agc2Config::new(16_000, 1)
                .unwrap()
                .input_volume_controller(true)
                .clipped_ratio_threshold(f32::NAN),
            // A finite but huge initial gain would overflow DbToRatio to +inf
            // and turn zero samples into NaN before the limiter.
            Agc2Config::new(16_000, 1)
                .unwrap()
                .adaptive_digital(true)
                .initial_gain_db(1e30),
        ];
        for config in cases {
            assert!(
                matches!(Agc2::new(&config), Err(Agc2Error::InvalidConfig)),
                "non-finite tuning was accepted"
            );
        }
        // Below the adaptive output-noise floor that upstream only RTC_DCHECKs.
        let too_quiet = Agc2Config::new(16_000, 1)
            .unwrap()
            .adaptive_digital(true)
            .max_output_noise_level_dbfs(-100.0);
        assert!(matches!(
            Agc2::new(&too_quiet),
            Err(Agc2Error::InvalidConfig)
        ));
    }

    #[test]
    fn processes_at_32k_and_48k() {
        for rate in [32_000_i32, 48_000] {
            let frames = rate as usize / 100;
            let config = Agc2Config::new(rate, 1)
                .unwrap()
                .adaptive_digital(true)
                .initial_gain_db(0.0);
            let mut agc = Agc2::new(&config).expect("create");
            let mut energy = 0.0_f64;
            for f in 0..20 {
                let mut frame = speech_like_frame(f * frames, 800.0, rate, frames);
                agc.analyze(0, &frame).expect("analyze");
                agc.process(false, &mut frame).expect("process");
                energy += frame.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>();
            }
            assert!(energy.is_finite() && energy > 0.0, "rate {rate}");
        }
    }
}
