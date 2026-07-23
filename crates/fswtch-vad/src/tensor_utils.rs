//! Vendored from aha (github.com/jhqxxx/aha) `src/utils/tensor_utils.rs` — only the four helpers
//! FireRedVAD reaches (`masked_fill_zeros`, `get_mask_from_lengths`, `split_tensor_with_size`,
//! `apply_threshold`). The rest of aha's tensor_utils (attention masks, scatter, padding, topk, …)
//! serves other models and is dropped here.
use anyhow::Result;
use candle_core::{D, DType, IndexOp, Tensor, shape::Dim};

pub fn masked_fill_zeros(hidden_states: &Tensor, mask: &Tensor) -> Result<Tensor> {
    // hidden_states: (bs, seq_len, hidden_dim)
    // mask: (bs, seq_len)
    let on_false = hidden_states.zeros_like()?;
    let mask = mask
        .unsqueeze(D::Minus1)?
        .broadcast_as(hidden_states.shape())?;
    let hidden_states = mask.where_cond(hidden_states, &on_false)?;
    Ok(hidden_states)
}

pub fn get_mask_from_lengths(length: &Tensor) -> Result<Tensor> {
    // length: [5u32, 4, 3, 6]
    // mask:
    // [[0, 0, 0, 0, 0, 1],
    // [0, 0, 0, 0, 1, 1],
    // [0, 0, 0, 1, 1, 1],
    // [0, 0, 0, 0, 0, 0]]
    let n = length.dim(0)?;
    let t = length.max_all()?.to_scalar::<u32>()? as usize;
    let mut mask = Tensor::zeros((n, t), DType::U32, length.device())?;
    for i in 0..n {
        let index = length.i(i)?.to_scalar::<u32>()? as usize;
        let len = t - index;
        if len == 0 {
            continue;
        }
        let slice = Tensor::ones((1, len), DType::U32, length.device())?;
        mask = mask.slice_assign(&[(i..i + 1), (index..t)], &slice)?;
    }
    Ok(mask)
}

pub fn split_tensor_with_size<D: Dim>(
    t: &Tensor,
    splits_size: usize,
    dim: D,
) -> Result<Vec<Tensor>> {
    // 按给定size切分tensor
    // 例： t:(25), splits: 5 dim: 0,
    // 返回vec len=5, 其中tensor维度分别是:(5), (5), (5), (5), (5)
    let dim = dim.to_index(t.shape(), "split")?;
    let mut split_res = Vec::new();
    let dim_size = t.dim(dim)?;
    for (i, split) in (0..dim_size).step_by(splits_size).enumerate() {
        let size = splits_size.min(dim_size - i * splits_size);
        split_res.push(t.narrow(dim, split, size)?);
    }
    Ok(split_res)
}

pub fn apply_threshold(probs: &Tensor, threshold: f32) -> Result<Tensor> {
    // probs shape: (m)
    let m = probs.dim(0)?;
    let thres_vec = vec![threshold; m];
    let thres_t = Tensor::new(thres_vec, probs.device())?;
    let res = probs.ge(&thres_t)?;
    Ok(res)
}
