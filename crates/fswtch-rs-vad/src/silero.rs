//! Silero VAD v5 / v6 (16 kHz branch of `silero_vad.onnx`): speech probability per 512-sample chunk.
//!
//! Inference graph: STFT as a convolution (256-sample window, hop 128) → magnitude → 4 convolutions
//! (k=3) with ReLU → LSTM cell (128) → ReLU → linear → sigmoid. The model sees 64 samples of the
//! previous chunk before each chunk.
//!
//! Ported from `tinyasr/src/vad.rs` (Apache-2.0); the weights are read straight out of the ONNX
//! file by [`crate::onnx`], so no ONNX runtime or tensor crate is needed.

use std::path::Path;

use anyhow::{Context, Result, anyhow};

use crate::{
    kernels::{Dense, gemm, sigmoid, tanh},
    onnx::Graph,
};

/// Samples per model chunk (32 ms at 16 kHz).
pub const CHUNK: usize = 512;
/// Sample rate the model is defined at.
pub const SAMPLE_RATE: usize = 16_000;
const CTX: usize = 64;
const H: usize = 128;

struct Conv {
    /// `out x (in * 3)`, laid out `[in channel][tap]`.
    w: Dense,
    b: Vec<f32>,
    stride: usize,
}

pub struct SileroModel {
    /// 258 x 256: rows 0..129 real, 129..258 imaginary.
    basis: Dense,
    convs: Vec<Conv>,
    w_ih: Dense,
    w_hh: Dense,
    /// `b_ih + b_hh`.
    b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: f32,
}

/// The running state of one audio stream (LSTM cell state + the 64-sample context).
#[derive(Clone)]
pub struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    ctx: Vec<f32>,
}

impl VadState {
    pub fn new() -> VadState {
        VadState {
            h: vec![0.0; H],
            c: vec![0.0; H],
            ctx: vec![0.0; CTX],
        }
    }
}

impl Default for VadState {
    fn default() -> VadState {
        VadState::new()
    }
}

impl SileroModel {
    /// Loads `silero_vad.onnx` from `path`; a directory is resolved to its `silero_vad.onnx`
    /// entry.
    pub fn from_file(path: &str) -> Result<SileroModel> {
        let p = Path::new(path);
        let file = if p.is_dir() {
            p.join("silero_vad.onnx")
        } else {
            p.to_path_buf()
        };
        let bytes = std::fs::read(&file)
            .with_context(|| format!("read Silero VAD model {}", file.display()))?;
        Self::from_onnx(&bytes)
    }

    /// Parses the weights of `silero_vad.onnx` (Silero VAD v5 or v6).
    pub fn from_onnx(bytes: &[u8]) -> Result<SileroModel> {
        let g = Graph::parse(bytes).map_err(|e| anyhow!("silero_vad.onnx: {e}"))?;
        // Weights of the 16 kHz branch: v6 prefixes them with "16k/", v5 with
        // "If_0_then_branch__Inline_0__".
        let pfx = if g.tensor("16k/stft.forward_basis_buffer").is_ok() {
            "16k/"
        } else {
            "If_0_then_branch__Inline_0__"
        };
        let w = |name: &str| -> Result<Vec<f32>> {
            let key = format!("{pfx}{name}");
            Ok(g.tensor(&key)
                .map_err(|_| {
                    anyhow!(
                        "silero_vad.onnx: weights not found ({key}; Silero VAD v5 or v6 expected)"
                    )
                })?
                .f32s())
        };
        // A weight of exactly `n` values.
        let wn = |name: &str, n: usize| -> Result<Vec<f32>> {
            let v = w(name)?;
            if v.len() == n {
                Ok(v)
            } else {
                Err(anyhow!(
                    "silero_vad.onnx: weight {name} has {} values, expected {n} \
                     (Silero VAD v5 or v6 expected)",
                    v.len()
                ))
            }
        };
        let basis = wn("stft.forward_basis_buffer", 258 * 256)?;
        let mut convs = Vec::with_capacity(4);
        for (i, (cin, cout, stride)) in [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)]
            .into_iter()
            .enumerate()
        {
            let wt = wn(&format!("encoder.{i}.reparam_conv.weight"), cout * cin * 3)?;
            convs.push(Conv {
                w: Dense::from_rows(&wt, cout, cin * 3),
                b: wn(&format!("encoder.{i}.reparam_conv.bias"), cout)?,
                stride,
            });
        }
        let bi = wn("decoder.rnn.bias_ih", 4 * H)?;
        let bh = wn("decoder.rnn.bias_hh", 4 * H)?;
        Ok(SileroModel {
            basis: Dense::from_rows(&basis, 258, 256),
            convs,
            w_ih: Dense::from_rows(&wn("decoder.rnn.weight_ih", 4 * H * H)?, 4 * H, H),
            w_hh: Dense::from_rows(&wn("decoder.rnn.weight_hh", 4 * H * H)?, 4 * H, H),
            b: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            out_w: wn("decoder.decoder.2.weight", H)?,
            out_b: wn("decoder.decoder.2.bias", 1)?[0],
        })
    }

    /// Speech probability of the next 512 samples.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != CHUNK` (512): the model consumes exactly one 512-sample chunk per
    /// call. The streaming driver ([`crate::SileroVad`]) buffers arbitrary-length input to this
    /// chunk size — feed it PCM of any length instead of calling this directly.
    pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        assert_eq!(x.len(), CHUNK, "Silero VAD consumes 512-sample chunks");
        // Context + chunk, reflect-padded by 64 on the right.
        let n = CTX + CHUNK;
        let mut a = vec![0.0; n + 64];
        a[..CTX].copy_from_slice(&st.ctx);
        a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            a[n + i] = a[n - 2 - i];
        }
        st.ctx.copy_from_slice(&x[CHUNK - CTX..]);
        // STFT magnitudes: 4 frames x 129 bins (time-major).
        let t = (a.len() - 256) / 128 + 1;
        let mut frames = vec![0.0; t * 256];
        for (i, f) in frames.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            f.copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let spec = gemm(&frames, t, &self.basis, None);
        let mut h: Vec<f32> = spec
            .as_chunks::<258>()
            .0
            .iter()
            .flat_map(|r| (0..129).map(move |k| (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt()))
            .collect();
        let (mut frames, mut ch) = (t, 129);
        for c in &self.convs {
            let out_t = (frames - 1) / c.stride + 1;
            let col = im2col(&h, frames, ch, out_t, c.stride);
            h = gemm(&col, out_t, &c.w, Some(&c.b));
            for v in &mut h {
                *v = v.max(0.0);
            }
            (frames, ch) = (out_t, c.w.n);
        }
        // One frame of 128 left: LSTM cell (gates i, f, g, o).
        let gi = gemm(&h[..H], 1, &self.w_ih, Some(&self.b));
        let gh = gemm(&st.h, 1, &self.w_hh, None);
        for j in 0..H {
            let g = |k: usize| gi[k * H + j] + gh[k * H + j];
            let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            st.c[j] = f * st.c[j] + i * c;
            st.h[j] = o * tanh(st.c[j]);
        }
        let z: f32 =
            st.h.iter()
                .zip(&self.out_w)
                .map(|(h, w)| h.max(0.0) * w)
                .sum::<f32>()
                + self.out_b;
        sigmoid(z)
    }
}

/// Rows of `[channel][tap]` for a k=3, pad=1 convolution over time-major input (frames x ch).
fn im2col(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize) -> Vec<f32> {
    let mut col = vec![0.0; out_frames * ch * 3];
    for (t, row) in col.chunks_exact_mut(ch * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                continue;
            }
            let s = &x[src as usize * ch..(src as usize + 1) * ch];
            for (i, v) in s.iter().enumerate() {
                row[i * 3 + j] = *v;
            }
        }
    }
    col
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn im2col_pads_time_edges_with_zeros() {
        // 3 frames, 1 channel, k=3, stride=1, pad=1.
        let x = [1.0, 2.0, 3.0];
        let col = im2col(&x, 3, 1, 3, 1);
        assert_eq!(col, vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 0.0]);
    }

    #[test]
    fn from_onnx_reports_bad_input() {
        assert!(SileroModel::from_onnx(&[]).is_err());
        assert!(SileroModel::from_onnx(b"definitely not an onnx file").is_err());
    }
}
