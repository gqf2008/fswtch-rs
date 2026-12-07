//! Vendored from aha (github.com/jhqxxx/aha) `src/models/common/modules.rs` — only the conv helpers
//! that FireRedVAD reaches (`get_conv1d`, `conv1d_depthwise`, `native_conv1d`). aha's file pulls in
//! `crate::position_embed::rope` / `crate::utils::tensor_utils` for attention/MLP helpers that
//! FireRedVAD does not use; those imports are dropped here.
use anyhow::{Result, anyhow};
use candle_core::{D, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, VarBuilder, conv1d, conv1d_no_bias};

/// Builds a `Conv1d` from explicit config fields (aha mirrors PyTorch's conv1d construction).
// Mirrors the upstream (aha) conv1d builder signature; kept verbatim.
#[allow(clippy::too_many_arguments)]
pub fn get_conv1d(
    vb: VarBuilder,
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    bias: bool,
) -> Result<Conv1d> {
    let cfg = Conv1dConfig {
        padding,
        stride,
        dilation,
        groups,
        cudnn_fwd_algo: None,
    };
    let conv1d = if bias {
        conv1d(in_c, out_c, kernel_size, cfg, vb)?
    } else {
        conv1d_no_bias(in_c, out_c, kernel_size, cfg, vb)?
    };
    Ok(conv1d)
}

// refer to https://github.com/huggingface/candle/issues/3389
pub fn conv1d_depthwise(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    // group = dim, stride= 1
    // input: (bs, dim, len)
    // weight: (dim, 1, k) -> (dim, k)
    // input already padding
    let len_in = input.dim(2)?;
    let weight = weight.squeeze(1)?.to_dtype(input.dtype())?;
    let kernel_size = weight.dim(1)?;
    // len_out = (len_in - k + 2p) / s + 1, p = 0, s = 1
    let len_out = len_in - kernel_size + 1;
    let mut out = input
        .narrow(2, 0, len_out)?
        .broadcast_mul(&weight.narrow(1, 0, 1)?.unsqueeze(0)?)?;
    for k in 1..kernel_size {
        out = (out
            + input
                .narrow(2, k, len_out)?
                .broadcast_mul(&weight.narrow(1, k, 1)?.unsqueeze(0)?)?)?;
    }
    match bias {
        None => Ok(out),
        Some(bias) => {
            let b = bias.dims1()?;
            let bias = bias.reshape((1, b, 1))?.to_dtype(input.dtype())?;
            Ok(out.broadcast_add(&bias)?)
        }
    }
}

pub fn native_conv1d(input: &Tensor, weight: &Tensor, mode: &str) -> Result<Tensor> {
    // input: shape: (n)
    // weight: shape: (kernel_size)
    // mode: 'full', 'same', 'valid'
    // full : out_len = n + kernel_size - 1
    // same : out_len = n
    // valid: out_len = n - kernel_size + 1
    let kernel_size: usize = weight.dim(0)?;
    let pad = match mode {
        "full" => {
            let pad = kernel_size - 1;
            input.pad_with_zeros(0, pad, pad)?
        }
        "same" => {
            let pad = (kernel_size - 1) / 2;
            input.pad_with_zeros(0, pad, pad)?
        }
        "valid" => input.clone(),
        _ => {
            return Err(anyhow!(
                "native_conv1d only support mode is 'full', 'same', 'valid'"
            ));
        }
    };
    let in_len = pad.dim(0)?;
    let len_out = in_len - kernel_size + 1;
    let mut out = pad
        .narrow(D::Minus1, 0, len_out)?
        .broadcast_mul(&weight.narrow(D::Minus1, 0, 1)?)?;
    for k in 1..kernel_size {
        out = (out
            + pad
                .narrow(D::Minus1, k, len_out)?
                .broadcast_mul(&weight.narrow(D::Minus1, k, 1)?)?)?;
    }
    Ok(out)
}
