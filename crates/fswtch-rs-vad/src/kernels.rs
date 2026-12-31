//! Minimal dense f32 matrix helpers for Silero VAD inference.
//!
//! Silero VAD is tiny (about 0.6 M multiply-adds per 512-sample chunk), so plain portable loops
//! are enough and the crate stays free of an ML runtime. The weight layout matches PyTorch's
//! `Linear` (row `j` is output column `j`), i.e. the same packing tinyasr uses.

/// Dense weights as `n` output rows of length `k` (PyTorch `[out, in]` layout).
pub struct Dense {
    pub n: usize,
    pub k: usize,
    data: Vec<f32>,
}

impl Dense {
    /// Packs `w` (`n * k` row-major values, row = output column) into a `Dense` matrix.
    pub fn from_rows(w: &[f32], n: usize, k: usize) -> Dense {
        assert_eq!(w.len(), n * k, "weight size must be n * k");
        Dense {
            n,
            k,
            data: w.to_vec(),
        }
    }

    fn row(&self, j: usize) -> &[f32] {
        &self.data[j * self.k..(j + 1) * self.k]
    }
}

/// `out (m x n) = a (m x k) * Dense^T (+ bias per column)`.
pub fn gemm(a: &[f32], m: usize, b: &Dense, bias: Option<&[f32]>) -> Vec<f32> {
    assert!(a.len() >= m * b.k, "input rows must be m * k");
    let mut out = vec![0.0f32; m * b.n];
    for (r, o_row) in out.chunks_exact_mut(b.n).enumerate() {
        let a_row = &a[r * b.k..(r + 1) * b.k];
        for (j, o) in o_row.iter_mut().enumerate() {
            let w = b.row(j);
            let mut sum = bias.map_or(0.0, |b| b[j]);
            for (x, y) in a_row.iter().zip(w) {
                sum += *x * *y;
            }
            *o = sum;
        }
    }
    out
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn tanh(x: f32) -> f32 {
    x.tanh()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_computes_linear_rows_with_bias() {
        // out[j] = sum_p a[p] * w[j][p] + bias[j]
        let w = Dense::from_rows(&[1.0, 2.0, 3.0, 4.0], 2, 2);
        let out = gemm(&[1.0, 1.0], 1, &w, Some(&[0.5, -0.5]));
        assert_eq!(out, vec![3.5, 6.5]);
        // Two rows at once.
        let out = gemm(&[1.0, 0.0, 0.0, 1.0], 2, &w, None);
        assert_eq!(out, vec![1.0, 3.0, 2.0, 4.0]);
    }
}
