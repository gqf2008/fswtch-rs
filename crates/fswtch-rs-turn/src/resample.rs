//! Streaming sample-rate conversion to the model's 16 kHz input.
//!
//! A polyphase windowed-sinc resampler with the design the Isocue SDK's `Resampler` uses
//! (FFmpeg `swr`'s defaults: Kaiser window, beta 9, 16 zero crossings either side, cutoff
//! 0.97 of the output Nyquist when downsampling and of the input Nyquist when upsampling).
//! The conversion is causal (output sample `k` sits at input time `k / out_rate` and reads
//! only samples at or before that time, silence before the stream starts) and chunk-invariant:
//! the same samples come out however the input is chunked. Equal rates pass samples through.
//!
//! Work happens in f64 with f32 in and out.

use anyhow::{Result, ensure};

const ZERO_CROSSINGS: usize = 16;
const CUTOFF: f64 = 0.97;
const KAISER_BETA: f64 = 9.0;
const MAX_TAPS: usize = 1 << 20;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let p = std::f64::consts::PI * x;
        p.sin() / p
    }
}

/// Modified Bessel function of the first kind, order 0 (power series; converges in a few
/// terms for the argument range a Kaiser window uses).
fn i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half = x * 0.5;
    for k in 1..64 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-18 * sum {
            break;
        }
    }
    sum
}

fn kaiser(n: usize, beta: f64) -> Vec<f64> {
    let denom = i0(beta);
    (0..n)
        .map(|i| {
            let r = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
            i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom
        })
        .collect()
}

/// A stateful mono converter from `in_rate` to `out_rate` Hz; call [`Resampler::process`] on
/// consecutive chunks of one stream.
#[derive(Clone, Debug)]
pub struct Resampler {
    in_rate: u32,
    out_rate: u32,
    up: usize,
    down: usize,
    /// `[phase][tap]` (phase-major); `None` when the rates are equal and samples pass through.
    table: Option<Vec<f64>>,
    taps: usize,
    /// Input samples received.
    consumed: u64,
    /// Output samples returned.
    emitted: u64,
    /// The newest `taps - 1` input samples (f64).
    history: Vec<f64>,
}

impl Resampler {
    /// A converter from `in_rate` to `out_rate` Hz, starting with silence behind it.
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Resampler> {
        ensure!(
            in_rate > 0 && out_rate > 0,
            "sample rates must be positive, got {in_rate} -> {out_rate}"
        );
        let g = gcd(in_rate as usize, out_rate as usize);
        let up = out_rate as usize / g;
        let down = in_rate as usize / g;
        let (table, taps) = if up == down {
            (None, 1)
        } else {
            let factor = (out_rate as f64 * CUTOFF / in_rate as f64).min(1.0);
            let taps = (2.0 * ZERO_CROSSINGS as f64 / factor).ceil() as usize;
            let length = taps.checked_mul(up).ok_or_else(|| {
                anyhow::anyhow!("{in_rate} -> {out_rate} Hz: filter length overflows")
            })?;
            ensure!(
                length <= MAX_TAPS,
                "{in_rate} -> {out_rate} Hz needs a {length}-tap filter; use standard rates"
            );
            let fc = factor / (2.0 * up as f64);
            let win = kaiser(length, KAISER_BETA);
            let mid = (length - 1) as f64 / 2.0;
            let mut proto: Vec<f64> = (0..length)
                .map(|i| 2.0 * fc * sinc(2.0 * fc * (i as f64 - mid)) * win[i])
                .collect();
            let sum: f64 = proto.iter().sum();
            ensure!(sum != 0.0, "{in_rate} -> {out_rate} Hz: empty filter");
            for v in &mut proto {
                *v *= up as f64 / sum;
            }
            // [p][j] = proto[p + j * up]
            let mut table = vec![0.0f64; up * taps];
            for p in 0..up {
                for j in 0..taps {
                    table[p * taps + j] = proto[p + j * up];
                }
            }
            (Some(table), taps)
        };
        Ok(Resampler {
            in_rate,
            out_rate,
            up,
            down,
            table,
            taps,
            consumed: 0,
            emitted: 0,
            history: vec![0.0; taps - 1],
        })
    }

    /// The converter's input rate, in Hz.
    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    /// The converter's output rate, in Hz.
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Forget the stream: the next sample is input sample 0, with silence before it.
    pub fn reset(&mut self) {
        self.consumed = 0;
        self.emitted = 0;
        self.history.iter_mut().for_each(|v| *v = 0.0);
    }

    /// Converts the next chunk: returns every output sample whose newest input has arrived.
    pub fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        let Some(table) = &self.table else {
            return samples.to_vec();
        };
        let taps = self.taps;
        let hist = self.history.len();
        let mut window = Vec::with_capacity(hist + samples.len());
        window.extend_from_slice(&self.history);
        window.extend(samples.iter().map(|&x| x as f64));
        let total = self.consumed + samples.len() as u64;
        let end = (total * self.up as u64).div_ceil(self.down as u64);
        let mut out = Vec::with_capacity((end - self.emitted) as usize);
        for k in self.emitted..end {
            let pos = k * self.down as u64;
            let newest = pos / self.up as u64;
            let phase = (pos % self.up as u64) as usize;
            let base = (newest - self.consumed) as isize + hist as isize;
            let row = &table[phase * taps..(phase + 1) * taps];
            let mut acc = 0.0f64;
            for (j, &w) in row.iter().enumerate() {
                acc += w * window[(base - j as isize) as usize];
            }
            out.push(acc as f32);
        }
        if hist > 0 {
            let start = window.len() - hist;
            self.history.copy_from_slice(&window[start..]);
        }
        self.consumed = total;
        self.emitted = end;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, hz: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    #[test]
    fn equal_rates_pass_samples_through() {
        let mut r = Resampler::new(16_000, 16_000).unwrap();
        let x = sine(16_000, 440.0, 320);
        assert_eq!(r.process(&x), x);
    }

    #[test]
    fn output_length_is_the_rate_ratio() {
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        assert_eq!(r.process(&[0.5f32; 480]).len(), 160); // 480/3 = 160
        assert_eq!(r.process(&[0.5f32; 1]).len(), 1); // 481/3 -> 161
        assert_eq!(r.process(&[0.5f32; 1]).len(), 0); // 482/3 -> 161
        assert_eq!(r.process(&[0.5f32; 2]).len(), 1); // 484/3 -> 162
        let mut r = Resampler::new(8_000, 16_000).unwrap();
        assert_eq!(r.process(&[0.5f32; 80]).len(), 160);
        assert_eq!(r.process(&[0.5f32; 1]).len(), 2);
    }

    #[test]
    fn the_conversion_is_chunk_invariant() {
        let x = sine(48_000, 1_000.0, 4_800);
        let mut whole = Resampler::new(48_000, 16_000).unwrap();
        let want = whole.process(&x);
        for chunk in [1usize, 7, 160, 137, 801] {
            let mut r = Resampler::new(48_000, 16_000).unwrap();
            let mut got = Vec::new();
            for c in x.chunks(chunk) {
                got.extend(r.process(c));
            }
            assert_eq!(got, want, "chunk size {chunk}");
        }
    }

    #[test]
    fn a_passband_sine_survives_the_conversion() {
        // 1 kHz at 48 kHz -> 16 kHz: after the filter's half-length delay the sine is still
        // 1 kHz with its amplitude (the delay is ~1 ms, a few output samples).
        let x = sine(48_000, 1_000.0, 48_000);
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        let y = r.process(&x);
        assert_eq!(y.len(), 16_000);
        let tail = &y[4_000..];
        let peak = tail.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!((peak - 1.0).abs() < 0.01, "peak {peak}");
        // Zero crossings are still 16 samples apart (1 kHz at 16 kHz).
        let crossings: Vec<usize> = tail
            .windows(2)
            .enumerate()
            .filter(|(_, w)| w[0] <= 0.0 && w[1] > 0.0)
            .map(|(i, _)| i)
            .collect();
        assert!(crossings.len() > 10);
        for w in crossings.windows(2) {
            assert!(
                (w[1] - w[0]).abs_diff(16) <= 1,
                "period {} != 16",
                w[1] - w[0]
            );
        }
    }

    #[test]
    fn a_signal_above_the_output_nyquist_is_filtered_out() {
        // 7.5 kHz at 48 kHz is above 0.97 * 8 kHz cutoff... the transition band starts at
        // 0.97 * 8 kHz = 7.76 kHz, so use 10 kHz: well into the stop band.
        let x = sine(48_000, 10_000.0, 48_000);
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        let y = r.process(&x);
        let tail = &y[4_000..];
        let peak = tail.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(peak < 0.02, "stop-band leak {peak}");
    }

    #[test]
    fn dc_gain_is_one_and_rates_are_validated() {
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        let y = r.process(&vec![0.25f32; 4_800]);
        let tail = &y[100..];
        for &v in tail {
            assert!((v - 0.25).abs() < 1e-3, "dc level {v}");
        }
        assert!(Resampler::new(0, 16_000).is_err());
        assert!(Resampler::new(16_000, 0).is_err());
    }

    #[test]
    fn reset_starts_the_stream_over() {
        let mut r = Resampler::new(16_000, 8_000).unwrap();
        let x = sine(16_000, 500.0, 1_600);
        let a = r.process(&x);
        r.reset();
        let b = r.process(&x);
        assert_eq!(a, b);
    }
}
