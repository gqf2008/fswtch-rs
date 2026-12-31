//! The ONNX operators the turn-taking graph uses, implemented in plain portable Rust.
//!
//! Every function takes whole tensors and returns a new one; shapes are computed per call from
//! the inputs (the graph is static-shape, but nothing here assumes that). Float32 is the model's
//! working type; the integer / bool tensors carry shapes, indices and masks.

use anyhow::{Result, bail, ensure};

use crate::tensor::{
    DType, Data, Tensor, broadcast_shape, broadcast_shapes, broadcast_strides, for_each_broadcast,
    product, strides,
};

/// Upper bound on an operator output's element count, so a malformed model cannot make an op
/// panic on capacity overflow or try to allocate an absurd buffer.
const MAX_ELEMENTS: usize = 1 << 28;

/// Checks an operator output's element count: the product is computed without overflow and
/// must stay within `MAX_ELEMENTS`, so a malformed model cannot make an op panic on capacity
/// overflow or try to allocate an absurd buffer.
fn output_numel(shape: &[usize]) -> Result<usize> {
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("operator output shape {shape:?} is too large"))?;
    ensure!(
        n <= MAX_ELEMENTS,
        "operator output of {n} elements is too large ({shape:?})"
    );
    Ok(n)
}

/// An empty tensor's data for `dtype`, for zero-element outputs.
fn empty_data(dtype: DType) -> Data {
    match dtype {
        DType::F32 => Data::f32(Vec::new()),
        DType::I64 => Data::i64(Vec::new()),
        DType::I32 => Data::i32(Vec::new()),
        DType::I8 => Data::i8(Vec::new()),
        DType::U8 => Data::u8(Vec::new()),
        DType::Bool => Data::bool(Vec::new()),
    }
}

/// Rebinds `$data` (a `Data`) into a new `Data` of the same element type, building the values
/// with the generic expression `$body` applied to `$v` (the `Vec` of that variant).
macro_rules! map_data {
    ($data:expr, |$v:ident| $body:expr) => {
        match $data {
            Data::F32($v) => Data::f32($body),
            Data::I64($v) => Data::i64($body),
            Data::I32($v) => Data::i32($body),
            Data::I8($v) => Data::i8($body),
            Data::U8($v) => Data::u8($body),
            Data::Bool($v) => Data::bool($body),
        }
    };
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum UnOp {
    Log,
    Exp,
    Sqrt,
    Reciprocal,
    Neg,
    Abs,
    Erf,
    Sigmoid,
    Not,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum CmpOp {
    Greater,
    GreaterOrEqual,
    Less,
    LessOrEqual,
    Equal,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ReduceKind {
    Sum,
    Mean,
    Max,
}

/// Error function, evaluated in double precision as `|x| * P(x^2)` where `P` is a degree-28
/// Chebyshev series on `x^2` in `[0, 16]` (`|x| <= 4`; beyond that float32 `erfc` is below
/// 2^-25, so the result is exactly ±1). The series is accurate to ~1e-13, so the float32
/// result is correctly rounded — the model's GELU runs through `erf`, and even a 1-ulp error
/// there can flip a quantized activation's rounding boundary in the INT8 graph.
///
/// The coefficients were fitted in double precision (`erf(sqrt(t)) / sqrt(t)` at the
/// Chebyshev nodes of `t = 8 (s + 1)`, pinned so `P` is exact at `x = 0`).
pub(crate) fn erf(x: f32) -> f32 {
    const P: [f64; 29] = [
        0.485_912_956_902_883_16,
        -0.345_407_855_004_949_8,
        0.161_829_101_213_646_02,
        -0.076_482_756_105_508_85,
        0.034_669_936_800_507_44,
        -0.014_811_864_147_814_676,
        0.005_922_937_956_231_914,
        -0.002_211_840_658_810_036_5,
        0.000_771_415_427_840_103_7,
        -0.000_251_596_587_809_342_85,
        7.688_658_221_050_218e-05,
        -2.206_549_593_856_630_6e-05,
        5.961_274_040_943_882e-06,
        -1.519_775_070_832_819_6e-06,
        3.664_930_425_614_872e-07,
        -8.378_998_300_942_368e-08,
        1.820_144_791_591_63e-08,
        -3.764_477_166_771_583e-09,
        7.427_354_172_308_803e-10,
        -1.400_521_384_688_357e-10,
        2.528_112_585_176_539_5e-11,
        -4.375_549_730_968_55e-12,
        7.259_480_373_155_885e-13,
        -1.153_100_603_507_231_5e-13,
        1.633_942_023_827_644_3e-14,
        -1.607_909_208_077_812_9e-15,
        -1.255_700_524_403_625_3e-15,
        9.800_589_458_760_002e-16,
        -1.500_715_260_872_625_4e-15,
    ];
    let xd = x as f64;
    let ax = xd.abs();
    if ax > 4.0 {
        return if xd < 0.0 { -1.0 } else { 1.0 };
    }
    let s = ax * ax * 0.125 - 1.0; // x^2 in [0, 16] -> s in [-1, 1]
    let (mut b1, mut b2) = (0.0f64, 0.0f64);
    for &c in P[1..].iter().rev() {
        let b0 = 2.0 * s * b1 - b2 + c;
        b2 = b1;
        b1 = b0;
    }
    let p = s * b1 - b2 + P[0];
    (ax * p).copysign(xd) as f32
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let ax = if axis < 0 { axis + rank as i64 } else { axis };
    ensure!(
        ax >= 0 && (ax as usize) < rank,
        "axis {axis} is out of range for rank {rank}"
    );
    Ok(ax as usize)
}

fn apply_bin(x: f32, y: f32, op: BinOp) -> f32 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => x / y,
        // The graph raises to 2.0 and 0.5 only: skip the libm call for those.
        BinOp::Pow => {
            if y == 2.0 {
                x * x
            } else if y == 0.5 {
                x.sqrt()
            } else {
                x.powf(y)
            }
        }
    }
}

fn apply_cmp(x: f32, y: f32, op: CmpOp) -> u8 {
    let b = match op {
        CmpOp::Greater => x > y,
        CmpOp::GreaterOrEqual => x >= y,
        CmpOp::Less => x < y,
        CmpOp::LessOrEqual => x <= y,
        CmpOp::Equal => x == y,
    };
    b as u8
}

/// Whether broadcasting `small` into `out` makes it constant over each contiguous run of
/// `inner` output elements (one scalar per output row), e.g. `[2, 1, 1]` against
/// `[2, 1, 56]` gives 56, and so does `[2, 1]` against `[2, 56]`.
fn row_scalar_inner(small: &[usize], out: &[usize]) -> Option<usize> {
    if small.len() > out.len() {
        return None;
    }
    let pad = out.len() - small.len();
    let aligned = |d: usize| if d < pad { 1 } else { small[d - pad] };
    let mut k = out.len();
    while k > 0 && aligned(k - 1) == 1 {
        k -= 1;
    }
    if (0..k).any(|d| aligned(d) != out[d]) {
        return None;
    }
    let inner = product(&out[k..]);
    if inner > 1 && product(&out[..k]) == product(small) {
        Some(inner)
    } else {
        None
    }
}

fn is_suffix(small: &[usize], out: &[usize]) -> bool {
    small.len() <= out.len() && small == &out[out.len() - small.len()..]
}

/// Element-wise `a op b` over float tensors, numpy broadcasting. The shapes the graph
/// actually broadcasts — a scalar, a vector repeating along the trailing dimensions, a
/// keepdims scalar per row — have contiguous fast paths so their inner loops vectorise; the
/// general stride walk is the fallback.
pub(crate) fn binary(a: &Tensor, b: &Tensor, op: BinOp) -> Result<Tensor> {
    let da = a.as_f32()?;
    let db = b.as_f32()?;
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let n = output_numel(&out_shape)?;
    if n == 0 {
        return Ok(Tensor::f32s(out_shape, Vec::new()));
    }
    let mut out = Vec::with_capacity(n);
    if a.shape == b.shape {
        for (&x, &y) in da.iter().zip(db) {
            out.push(apply_bin(x, y, op));
        }
    } else if da.len() == 1 {
        let x = da[0];
        out.extend(db.iter().map(|&y| apply_bin(x, y, op)));
    } else if db.len() == 1 {
        let y = db[0];
        out.extend(da.iter().map(|&x| apply_bin(x, y, op)));
    } else if a.shape == out_shape
        && let Some(inner) = row_scalar_inner(&b.shape, &out_shape)
    {
        for (chunk, &y) in da.chunks_exact(inner).zip(db) {
            out.extend(chunk.iter().map(|&x| apply_bin(x, y, op)));
        }
    } else if b.shape == out_shape
        && let Some(inner) = row_scalar_inner(&a.shape, &out_shape)
    {
        for (chunk, &x) in db.chunks_exact(inner).zip(da) {
            out.extend(chunk.iter().map(|&y| apply_bin(x, y, op)));
        }
    } else if a.shape == out_shape && is_suffix(&b.shape, &out_shape) {
        let m = db.len();
        for chunk in da.chunks_exact(m) {
            for (&x, &y) in chunk.iter().zip(db) {
                out.push(apply_bin(x, y, op));
            }
        }
    } else if b.shape == out_shape && is_suffix(&a.shape, &out_shape) {
        let m = da.len();
        for chunk in db.chunks_exact(m) {
            for (&y, &x) in chunk.iter().zip(da) {
                out.push(apply_bin(x, y, op));
            }
        }
    } else {
        let sa = broadcast_strides(&a.shape, &out_shape);
        let sb = broadcast_strides(&b.shape, &out_shape);
        for_each_broadcast(&[sa, sb], &out_shape, |o| {
            out.push(apply_bin(da[o[0]], db[o[1]], op));
        });
    }
    Ok(Tensor::f32s(out_shape, out))
}

/// Element-wise comparison of two float tensors → a bool tensor.
pub(crate) fn compare(a: &Tensor, b: &Tensor, op: CmpOp) -> Result<Tensor> {
    let da = a.as_f32()?;
    let db = b.as_f32()?;
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let n = output_numel(&out_shape)?;
    let mut out = Vec::with_capacity(n);
    if a.shape == b.shape {
        for (&x, &y) in da.iter().zip(db) {
            out.push(apply_cmp(x, y, op));
        }
    } else if da.len() == 1 {
        let x = da[0];
        out.extend(db.iter().map(|&y| apply_cmp(x, y, op)));
    } else if db.len() == 1 {
        let y = db[0];
        out.extend(da.iter().map(|&x| apply_cmp(x, y, op)));
    } else {
        let sa = broadcast_strides(&a.shape, &out_shape);
        let sb = broadcast_strides(&b.shape, &out_shape);
        for_each_broadcast(&[sa, sb], &out_shape, |o| {
            out.push(apply_cmp(da[o[0]], db[o[1]], op));
        });
    }
    Ok(Tensor::new(out_shape, Data::bool(out)))
}

/// Element-wise `And` / `Or` of two bool tensors.
pub(crate) fn logical(a: &Tensor, b: &Tensor, is_and: bool) -> Result<Tensor> {
    let (Data::Bool(da), Data::Bool(db)) = (&a.data, &b.data) else {
        bail!(
            "logical op expects bool tensors, got {} and {}",
            a.dtype().name(),
            b.dtype().name()
        );
    };
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let n = output_numel(&out_shape)?;
    let mut out = Vec::with_capacity(n);
    let sa = broadcast_strides(&a.shape, &out_shape);
    let sb = broadcast_strides(&b.shape, &out_shape);
    for_each_broadcast(&[sa, sb], &out_shape, |o| {
        let (x, y) = (da[o[0]] != 0, db[o[1]] != 0);
        out.push((if is_and { x && y } else { x || y }) as u8);
    });
    Ok(Tensor::new(out_shape, Data::bool(out)))
}

/// Element-wise unary op, float tensors (or `Not` on bool).
pub(crate) fn unary(a: &Tensor, op: UnOp) -> Result<Tensor> {
    if let UnOp::Not = op {
        let Data::Bool(d) = &a.data else {
            bail!("Not expects a bool tensor, got {}", a.dtype().name());
        };
        return Ok(Tensor::new(
            a.shape.clone(),
            Data::bool(d.iter().map(|&x| (x == 0) as u8).collect()),
        ));
    }
    let d = a.as_f32()?;
    let f: fn(f32) -> f32 = match op {
        UnOp::Log => f32::ln,
        UnOp::Exp => f32::exp,
        UnOp::Sqrt => f32::sqrt,
        UnOp::Reciprocal => |x| 1.0 / x,
        UnOp::Neg => |x| -x,
        UnOp::Abs => f32::abs,
        UnOp::Erf => erf,
        UnOp::Sigmoid => sigmoid,
        UnOp::Not => unreachable!("Not is handled above"),
    };
    let out: Vec<f32> = d.iter().map(|&x| f(x)).collect();
    Ok(Tensor::f32s(a.shape.clone(), out))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `Clip(x, min, max)` with optional scalar bounds.
pub(crate) fn clip(a: &Tensor, min: Option<&Tensor>, max: Option<&Tensor>) -> Result<Tensor> {
    let d = a.as_f32()?;
    let lo = match min {
        Some(t) => Some(scalar_f32(t)?),
        None => None,
    };
    let hi = match max {
        Some(t) => Some(scalar_f32(t)?),
        None => None,
    };
    let out = d
        .iter()
        .map(|&x| {
            let mut v = x;
            if let Some(lo) = lo {
                v = if v.is_nan() || lo.is_nan() {
                    f32::NAN
                } else {
                    v.max(lo)
                };
            }
            if let Some(hi) = hi {
                v = if v.is_nan() || hi.is_nan() {
                    f32::NAN
                } else {
                    v.min(hi)
                };
            }
            v
        })
        .collect();
    Ok(Tensor::f32s(a.shape.clone(), out))
}

fn scalar_f32(t: &Tensor) -> Result<f32> {
    let v = t.as_f32()?;
    ensure!(v.len() == 1, "expected a scalar, got shape {:?}", t.shape);
    Ok(v[0])
}

/// `Where(cond, x, y)` over a bool condition and float branches, numpy broadcasting.
pub(crate) fn where_op(cond: &Tensor, x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let Data::Bool(cd) = &cond.data else {
        bail!(
            "Where expects a bool condition, got {}",
            cond.dtype().name()
        );
    };
    let xd = x.as_f32()?;
    let yd = y.as_f32()?;
    let out_shape = broadcast_shapes(&[&cond.shape, &x.shape, &y.shape])?;
    let n = output_numel(&out_shape)?;
    let sc = broadcast_strides(&cond.shape, &out_shape);
    let sx = broadcast_strides(&x.shape, &out_shape);
    let sy = broadcast_strides(&y.shape, &out_shape);
    let mut out = Vec::with_capacity(n);
    for_each_broadcast(&[sc, sx, sy], &out_shape, |o| {
        out.push(if cd[o[0]] != 0 { xd[o[1]] } else { yd[o[2]] });
    });
    Ok(Tensor::f32s(out_shape, out))
}

/// Element-wise cast: float32, int64 and bool targets, every source type.
pub(crate) fn cast(a: &Tensor, to: crate::tensor::DType) -> Result<Tensor> {
    use crate::tensor::DType;
    let shape = a.shape.clone();
    let as_f32 = |v: Vec<f32>| Tensor::f32s(shape.clone(), v);
    match to {
        DType::F32 => {
            let out = match &a.data {
                Data::F32(v) => v.as_ref().clone(),
                Data::I64(v) => v.iter().map(|&x| x as f32).collect(),
                Data::I32(v) => v.iter().map(|&x| x as f32).collect(),
                Data::I8(v) => v.iter().map(|&x| x as f32).collect(),
                Data::U8(v) => v.iter().map(|&x| x as f32).collect(),
                Data::Bool(v) => v.iter().map(|&x| x as f32).collect(),
            };
            Ok(as_f32(out))
        }
        DType::I64 => {
            let out: Vec<i64> = match &a.data {
                Data::F32(v) => v.iter().map(|&x| x as i64).collect(),
                Data::I64(v) => v.as_ref().clone(),
                Data::I32(v) => v.iter().map(|&x| x as i64).collect(),
                Data::I8(v) => v.iter().map(|&x| x as i64).collect(),
                Data::U8(v) => v.iter().map(|&x| x as i64).collect(),
                Data::Bool(v) => v.iter().map(|&x| x as i64).collect(),
            };
            Ok(Tensor::i64s(shape, out))
        }
        DType::Bool => {
            let out: Vec<u8> = match &a.data {
                Data::F32(v) => v.iter().map(|&x| (x != 0.0) as u8).collect(),
                Data::I64(v) => v.iter().map(|&x| (x != 0) as u8).collect(),
                Data::I32(v) => v.iter().map(|&x| (x != 0) as u8).collect(),
                Data::I8(v) => v.iter().map(|&x| (x != 0) as u8).collect(),
                Data::U8(v) => v.iter().map(|&x| (x != 0) as u8).collect(),
                Data::Bool(v) => v.as_ref().clone(),
            };
            Ok(Tensor::new(shape, Data::bool(out)))
        }
        other => bail!("Cast to {} is not supported", other.name()),
    }
}

/// `Reshape` with the ONNX meaning of `0` (copy the input dimension) and `-1` (infer).
pub(crate) fn reshape(a: &Tensor, dims: &[i64], allowzero: bool) -> Result<Tensor> {
    let n = a.numel();
    let mut out: Vec<usize> = Vec::with_capacity(dims.len());
    let mut infer = None;
    for (i, &d) in dims.iter().enumerate() {
        if d == -1 {
            ensure!(infer.is_none(), "Reshape: more than one -1");
            infer = Some(i);
            out.push(1);
        } else if d == 0 && !allowzero {
            ensure!(
                i < a.shape.len(),
                "Reshape: 0 at a new dimension {i} (input rank {})",
                a.shape.len()
            );
            out.push(a.shape[i]);
        } else {
            ensure!(d >= 0, "Reshape: negative dimension {d}");
            out.push(d as usize);
        }
    }
    let known = out
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("Reshape: shape {out:?} is too large"))?;
    if let Some(i) = infer {
        ensure!(
            known > 0 && n.is_multiple_of(known),
            "Reshape: cannot infer a dimension for {n} elements in {out:?}"
        );
        out[i] = n / known;
    }
    let total = out
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("Reshape: shape {out:?} is too large"))?;
    ensure!(total == n, "Reshape: {n} elements cannot become {out:?}");
    Ok(Tensor::new(out, a.data.clone()))
}

fn permute<T: Copy>(data: &[T], shape: &[usize], perm: &[usize]) -> Vec<T> {
    let in_strides = strides(shape);
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let n = product(&out_shape);
    let rank = shape.len();
    let mut out = Vec::with_capacity(n);
    let mut idx = vec![0usize; rank];
    for _ in 0..n {
        let mut off = 0;
        for d in 0..rank {
            off += idx[d] * in_strides[perm[d]];
        }
        out.push(data[off]);
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// `Transpose`; `perm` defaults to the reversed dimensions.
pub(crate) fn transpose(a: &Tensor, perm: Option<&[i64]>) -> Result<Tensor> {
    let rank = a.shape.len();
    let perm: Vec<usize> = match perm {
        Some(p) => p
            .iter()
            .map(|&x| normalize_axis(x, rank))
            .collect::<Result<_>>()?,
        None => (0..rank).rev().collect(),
    };
    ensure!(
        perm.len() == rank,
        "Transpose: perm {perm:?} for rank {rank}"
    );
    let mut seen = vec![false; rank];
    for &p in &perm {
        ensure!(!seen[p], "Transpose: perm {perm:?} repeats a dimension");
        seen[p] = true;
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| a.shape[p]).collect();
    let data = map_data!(&a.data, |v| permute(v, &a.shape, &perm));
    Ok(Tensor::new(out_shape, data))
}

fn select_indices(start: i64, end: i64, step: i64, dim: usize) -> Result<Vec<usize>> {
    let d = dim as i128;
    let st = step as i128;
    ensure!(st != 0, "Slice: step must not be 0");
    let mut s = start as i128;
    let mut e = end as i128;
    if s < 0 {
        s += d;
    }
    if e < 0 {
        e += d;
    }
    let mut sel = Vec::new();
    if st > 0 {
        let s = s.clamp(0, d);
        let e = e.clamp(0, d);
        let mut x = s;
        while x < e {
            sel.push(x as usize);
            x += st;
        }
    } else {
        let s = s.clamp(-1, d - 1);
        let e = e.clamp(-1, d - 1);
        let mut x = s;
        while x > e {
            sel.push(x as usize);
            x += st;
        }
    }
    Ok(sel)
}

fn gather_by_index<T: Copy>(
    data: &[T],
    in_strides: &[usize],
    sels: &[Vec<usize>],
    out_shape: &[usize],
) -> Vec<T> {
    let n = product(out_shape);
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let rank = out_shape.len();
    // Input offset of the first output element (a sliced axis need not start at 0); every
    // step then moves it by the difference of the two selected indices on the axis that
    // changed.
    let mut off: isize = sels
        .iter()
        .zip(in_strides)
        .map(|(sel, &st)| (sel[0] * st) as isize)
        .sum();
    let mut idx = vec![0usize; rank];
    for i in 0..n {
        out.push(data[off as usize]);
        if i + 1 == n {
            break;
        }
        for d in (0..rank).rev() {
            let old = idx[d];
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                off += (sels[d][idx[d]] as isize - sels[d][old] as isize) * in_strides[d] as isize;
                break;
            }
            off += (sels[d][0] as isize - sels[d][old] as isize) * in_strides[d] as isize;
            idx[d] = 0;
        }
    }
    out
}

/// `Slice` (opset 13): `starts`/`ends` per axis in `axes`, each moving by `steps` (default 1).
/// Out-of-range and negative values follow the ONNX clamping rules; `i128` keeps the
/// int64-extreme sentinels (`INT64_MIN` / `INT64_MAX`) from overflowing.
pub(crate) fn slice(
    a: &Tensor,
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
) -> Result<Tensor> {
    let rank = a.shape.len();
    ensure!(
        starts.len() == ends.len(),
        "Slice: starts/ends length mismatch"
    );
    let k = starts.len();
    let axes: Vec<i64> = match axes {
        Some(ax) => {
            ensure!(ax.len() == k, "Slice: axes length mismatch");
            ax.to_vec()
        }
        None => (0..k as i64).collect(),
    };
    let steps: Vec<i64> = match steps {
        Some(st) => {
            ensure!(st.len() == k, "Slice: steps length mismatch");
            st.to_vec()
        }
        None => vec![1; k],
    };
    let mut sels: Vec<Option<Vec<usize>>> = vec![None; rank];
    let mut touched = vec![false; rank];
    for i in 0..k {
        let ax = normalize_axis(axes[i], rank)?;
        ensure!(!touched[ax], "Slice: axis {ax} appears twice");
        touched[ax] = true;
        sels[ax] = Some(select_indices(starts[i], ends[i], steps[i], a.shape[ax])?);
    }
    let out_shape: Vec<usize> = (0..rank)
        .map(|d| match &sels[d] {
            Some(sel) => sel.len(),
            None => a.shape[d],
        })
        .collect();
    let touched_axes: Vec<usize> = (0..rank).filter(|&d| touched[d]).collect();
    let data = if let [ax] = touched_axes[..] {
        // One axis sliced, every other axis full: copy contiguous runs.
        let inner = product(&a.shape[ax + 1..]);
        let outer = product(&a.shape[..ax]);
        let sel = sels[ax].as_deref().expect("a sliced axis has a selector");
        let dim = a.shape[ax];
        map_data!(&a.data, |v| {
            if outer == 0 || sel.is_empty() || inner == 0 {
                Vec::new()
            } else {
                let mut out = Vec::with_capacity(outer * sel.len() * inner);
                for o in 0..outer {
                    let base = o * dim * inner;
                    for &i in sel {
                        out.extend_from_slice(&v[base + i * inner..base + (i + 1) * inner]);
                    }
                }
                out
            }
        })
    } else {
        let in_strides = strides(&a.shape);
        let sels: Vec<Vec<usize>> = sels
            .into_iter()
            .enumerate()
            .map(|(d, sel)| sel.unwrap_or_else(|| (0..a.shape[d]).collect()))
            .collect();
        map_data!(&a.data, |v| gather_by_index(
            v,
            &in_strides,
            &sels,
            &out_shape
        ))
    };
    Ok(Tensor::new(out_shape, data))
}

/// One element type, for the dtype-generic shape operators (concat, split).
pub(crate) trait Elem: Copy {
    fn view(d: &Data) -> Option<&[Self]>;
    fn wrap(v: Vec<Self>) -> Data;
}

impl Elem for f32 {
    fn view(d: &Data) -> Option<&[Self]> {
        match d {
            Data::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    fn wrap(v: Vec<Self>) -> Data {
        Data::f32(v)
    }
}
impl Elem for i64 {
    fn view(d: &Data) -> Option<&[Self]> {
        match d {
            Data::I64(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    fn wrap(v: Vec<Self>) -> Data {
        Data::i64(v)
    }
}
impl Elem for i32 {
    fn view(d: &Data) -> Option<&[Self]> {
        match d {
            Data::I32(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    fn wrap(v: Vec<Self>) -> Data {
        Data::i32(v)
    }
}
impl Elem for i8 {
    fn view(d: &Data) -> Option<&[Self]> {
        match d {
            Data::I8(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    fn wrap(v: Vec<Self>) -> Data {
        Data::i8(v)
    }
}
impl Elem for u8 {
    fn view(d: &Data) -> Option<&[Self]> {
        match d {
            Data::U8(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    fn wrap(v: Vec<Self>) -> Data {
        Data::u8(v)
    }
}
fn parts_of<'a, T: Elem>(inputs: &'a [&'a Tensor]) -> Result<Vec<&'a [T]>> {
    inputs
        .iter()
        .map(|t| {
            T::view(&t.data).ok_or_else(|| anyhow::anyhow!("mixed element types in one operation"))
        })
        .collect()
}

/// `Concat` along `axis`.
pub(crate) fn concat(inputs: &[&Tensor], axis: i64) -> Result<Tensor> {
    ensure!(!inputs.is_empty(), "Concat: no inputs");
    let first = inputs[0];
    let dtype = first.dtype();
    let rank = first.shape.len();
    ensure!(rank > 0, "Concat: scalar inputs have no axis");
    let ax = normalize_axis(axis, rank)?;
    for t in inputs {
        ensure!(
            t.dtype() == dtype && t.shape.len() == rank,
            "Concat: input element types/ranks disagree"
        );
        for d in 0..rank {
            ensure!(
                d == ax || t.shape[d] == first.shape[d],
                "Concat: dimension {d} differs ({:?} vs {:?})",
                t.shape,
                first.shape
            );
        }
    }
    let outer = product(&first.shape[..ax]);
    let inner = product(&first.shape[ax + 1..]);
    let sizes: Vec<usize> = inputs.iter().map(|t| t.shape[ax]).collect();
    let axis_total = sizes
        .iter()
        .try_fold(0usize, |acc, &s| acc.checked_add(s))
        .ok_or_else(|| anyhow::anyhow!("Concat: axis sizes are too large"))?;
    let mut out_shape = first.shape.clone();
    out_shape[ax] = axis_total;
    let n = output_numel(&out_shape)?;
    if n == 0 {
        return Ok(Tensor::new(out_shape, empty_data(dtype)));
    }
    let data = match dtype {
        DType::F32 => concat_one::<f32>(inputs, outer, inner, &sizes)?,
        DType::I64 => concat_one::<i64>(inputs, outer, inner, &sizes)?,
        DType::I32 => concat_one::<i32>(inputs, outer, inner, &sizes)?,
        DType::I8 => concat_one::<i8>(inputs, outer, inner, &sizes)?,
        DType::U8 => concat_one::<u8>(inputs, outer, inner, &sizes)?,
        DType::Bool => concat_bool(inputs, outer, inner, &sizes)?,
    };
    Ok(Tensor::new(out_shape, data))
}

fn concat_one<T: Elem>(
    inputs: &[&Tensor],
    outer: usize,
    inner: usize,
    sizes: &[usize],
) -> Result<Data> {
    let parts = parts_of::<T>(inputs)?;
    let total: usize = sizes.iter().sum();
    let mut out = Vec::with_capacity(outer * total * inner);
    for o in 0..outer {
        for (data, &n_axis) in parts.iter().zip(sizes) {
            let start = o * n_axis * inner;
            out.extend_from_slice(&data[start..start + n_axis * inner]);
        }
    }
    Ok(T::wrap(out))
}

fn concat_bool(inputs: &[&Tensor], outer: usize, inner: usize, sizes: &[usize]) -> Result<Data> {
    let parts: Vec<&[u8]> = inputs
        .iter()
        .map(|t| match &t.data {
            Data::Bool(v) => Ok(v.as_slice()),
            _ => bail!("Concat: mixed element types"),
        })
        .collect::<Result<_>>()?;
    let total: usize = sizes.iter().sum();
    let mut out = Vec::with_capacity(outer * total * inner);
    for o in 0..outer {
        for (data, &n_axis) in parts.iter().zip(sizes) {
            let start = o * n_axis * inner;
            out.extend_from_slice(&data[start..start + n_axis * inner]);
        }
    }
    Ok(Data::bool(out))
}

/// `Split` into `parts` outputs along `axis`, by `sizes` (or evenly when absent).
pub(crate) fn split(
    a: &Tensor,
    axis: i64,
    sizes: Option<&[i64]>,
    parts: usize,
) -> Result<Vec<Tensor>> {
    let rank = a.shape.len();
    let ax = normalize_axis(axis, rank)?;
    let dim = a.shape[ax];
    ensure!(parts > 0, "Split: no outputs");
    let sizes: Vec<usize> = match sizes {
        Some(s) => s
            .iter()
            .map(|&x| usize::try_from(x).map_err(|_| anyhow::anyhow!("Split: negative size")))
            .collect::<Result<_>>()?,
        None => {
            // ONNX: equal chunks of ceil(dim / parts), the last chunk taking the remainder
            // (and zero-length chunks when there are more outputs than elements).
            let div = dim.div_ceil(parts);
            let mut sizes = Vec::with_capacity(parts);
            let mut left = dim;
            for _ in 0..parts {
                let n = div.min(left);
                sizes.push(n);
                left -= n;
            }
            sizes
        }
    };
    ensure!(
        sizes.len() == parts,
        "Split: {} sizes for {parts} outputs",
        sizes.len()
    );
    let total = sizes
        .iter()
        .try_fold(0usize, |a, &n| a.checked_add(n))
        .ok_or_else(|| anyhow::anyhow!("Split: sizes are too large"))?;
    ensure!(total == dim, "Split: sizes {:?} do not sum to {dim}", sizes);
    let outer = product(&a.shape[..ax]);
    let inner = product(&a.shape[ax + 1..]);
    let shapes: Vec<Vec<usize>> = sizes
        .iter()
        .map(|&n| {
            let mut sh = a.shape.clone();
            sh[ax] = n;
            sh
        })
        .collect();
    let chunks: Vec<Data> = match &a.data {
        Data::F32(_) => split_one::<f32>(&a.data, outer, dim, inner, &sizes)?,
        Data::I64(_) => split_one::<i64>(&a.data, outer, dim, inner, &sizes)?,
        Data::I32(_) => split_one::<i32>(&a.data, outer, dim, inner, &sizes)?,
        Data::I8(_) => split_one::<i8>(&a.data, outer, dim, inner, &sizes)?,
        Data::U8(_) => split_one::<u8>(&a.data, outer, dim, inner, &sizes)?,
        Data::Bool(v) => {
            let mut outs = Vec::new();
            let mut offset_axis = 0usize;
            for &n in &sizes {
                if outer == 0 || n == 0 || inner == 0 {
                    outs.push(Data::bool(Vec::new()));
                    offset_axis += n;
                    continue;
                }
                let mut out = Vec::with_capacity(outer * n * inner);
                for o in 0..outer {
                    let start = (o * dim + offset_axis) * inner;
                    out.extend_from_slice(&v[start..start + n * inner]);
                }
                outs.push(Data::bool(out));
                offset_axis += n;
            }
            outs
        }
    };
    Ok(chunks
        .into_iter()
        .zip(shapes)
        .map(|(data, shape)| Tensor::new(shape, data))
        .collect())
}

fn split_one<T: Elem>(
    data: &Data,
    outer: usize,
    dim: usize,
    inner: usize,
    sizes: &[usize],
) -> Result<Vec<Data>> {
    let v = T::view(data).ok_or_else(|| anyhow::anyhow!("Split: bad element type"))?;
    let mut outs = Vec::with_capacity(sizes.len());
    let mut offset_axis = 0usize;
    for &n in sizes {
        if outer == 0 || n == 0 || inner == 0 {
            outs.push(T::wrap(Vec::new()));
            offset_axis += n;
            continue;
        }
        let mut out = Vec::with_capacity(outer * n * inner);
        for o in 0..outer {
            let start = (o * dim + offset_axis) * inner;
            out.extend_from_slice(&v[start..start + n * inner]);
        }
        outs.push(T::wrap(out));
        offset_axis += n;
    }
    Ok(outs)
}

/// `Unsqueeze`: insert size-1 dimensions at `axes` (of the output rank).
pub(crate) fn unsqueeze(a: &Tensor, axes: &[i64]) -> Result<Tensor> {
    let out_rank = a.shape.len() + axes.len();
    let mut ins: Vec<usize> = axes
        .iter()
        .map(|&x| normalize_axis(x, out_rank))
        .collect::<Result<_>>()?;
    ins.sort_unstable();
    ensure!(
        ins.windows(2).all(|w| w[0] != w[1]),
        "Unsqueeze: axes {axes:?} repeat"
    );
    let mut shape = a.shape.clone();
    for &i in &ins {
        shape.insert(i, 1);
    }
    Ok(Tensor::new(shape, a.data.clone()))
}

/// `Squeeze`: drop the size-1 dimensions listed in `axes`, or every size-1 dimension when
/// `axes` is `None`.
pub(crate) fn squeeze(a: &Tensor, axes: Option<&[i64]>) -> Result<Tensor> {
    let rank = a.shape.len();
    let mut drop = vec![false; rank];
    match axes {
        Some(ax) => {
            for &x in ax {
                let i = normalize_axis(x, rank)?;
                ensure!(a.shape[i] == 1, "Squeeze: dimension {i} is {}", a.shape[i]);
                drop[i] = true;
            }
        }
        None => {
            for (i, &d) in a.shape.iter().enumerate() {
                drop[i] = d == 1;
            }
        }
    }
    let shape: Vec<usize> = a
        .shape
        .iter()
        .enumerate()
        .filter(|&(i, _)| !drop[i])
        .map(|(_, &d)| d)
        .collect();
    Ok(Tensor::new(shape, a.data.clone()))
}

/// `Gather` along `axis` with an integer index tensor (scalar or any shape).
pub(crate) fn gather(a: &Tensor, indices: &Tensor, axis: i64) -> Result<Tensor> {
    let rank = a.shape.len();
    let ax = normalize_axis(axis, rank)?;
    let mut idx = indices.as_i64s()?;
    let dim = a.shape[ax] as i64;
    if idx.iter().any(|&v| v < 0) {
        for v in idx.to_mut().iter_mut() {
            if *v < 0 {
                *v += dim;
            }
        }
    }
    ensure!(
        idx.iter().all(|&v| v >= 0 && v < dim),
        "Gather: an index is out of range (dim {dim})"
    );
    let mut out_shape: Vec<usize> = a.shape[..ax].to_vec();
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(&a.shape[ax + 1..]);
    let outer = product(&a.shape[..ax]);
    let inner = product(&a.shape[ax + 1..]);
    let dim = a.shape[ax];
    let n = output_numel(&out_shape)?;
    let data = map_data!(&a.data, |v| {
        if n == 0 {
            Vec::new()
        } else {
            let mut out = Vec::with_capacity(n);
            for o in 0..outer {
                for &j in idx.iter() {
                    let start = (o * dim + j as usize) * inner;
                    out.extend_from_slice(&v[start..start + inner]);
                }
            }
            out
        }
    });
    Ok(Tensor::new(out_shape, data))
}

/// `Expand`: broadcast the tensor to `shape` (aligned on the right).
pub(crate) fn expand(a: &Tensor, shape: &[usize]) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, shape)?;
    let s = broadcast_strides(&a.shape, &out_shape);
    let n = out_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("Expand: shape {out_shape:?} is too large"))?;
    ensure!(
        n <= MAX_ELEMENTS,
        "Expand: output of {n} elements is too large"
    );
    let data = map_data!(&a.data, |v| {
        let mut out = Vec::with_capacity(n);
        for_each_broadcast(std::slice::from_ref(&s), &out_shape, |o| {
            out.push(v[o[0]]);
        });
        out
    });
    Ok(Tensor::new(out_shape, data))
}

/// `ReduceSum` / `ReduceMean` / `ReduceMax` over `axes` (all axes when empty).
pub(crate) fn reduce(a: &Tensor, kind: ReduceKind, axes: &[i64], keepdims: bool) -> Result<Tensor> {
    let d = a.as_f32()?;
    let rank = a.shape.len();
    let mut red = vec![false; rank];
    if axes.is_empty() {
        red.fill(true);
    } else {
        for &ax in axes {
            red[normalize_axis(ax, rank)?] = true;
        }
    }
    // Output shape with the reduced dimensions kept as 1 (used for `keepdims`), and each kept
    // input dimension's position among them.
    let mut kept_shape = Vec::with_capacity(rank);
    let mut pos = vec![0usize; rank];
    let mut n_kept = 0;
    for i in 0..rank {
        if red[i] {
            kept_shape.push(1);
        } else {
            pos[i] = n_kept;
            n_kept += 1;
            kept_shape.push(a.shape[i]);
        }
    }
    let out_shape: Vec<usize> = if keepdims {
        kept_shape
    } else {
        kept_shape
            .iter()
            .enumerate()
            .filter(|&(i, _)| !red[i])
            .map(|(_, &d)| d)
            .collect()
    };
    let out_str = strides(&out_shape);
    // With `keepdims` the output keeps the input's rank (reduced dimensions become 1), so a
    // kept dimension's stride sits at its own index; without it, at its position among kept
    // dimensions.
    let kept_stride: Vec<usize> = (0..rank)
        .map(|i| {
            if red[i] {
                0
            } else if keepdims {
                out_str[i]
            } else {
                out_str[pos[i]]
            }
        })
        .collect();
    let out_n = output_numel(&out_shape)?;
    if out_n == 0 {
        return Ok(Tensor::f32s(out_shape, Vec::new()));
    }
    let mut acc = vec![
        match kind {
            ReduceKind::Max => f32::NEG_INFINITY,
            _ => 0.0,
        };
        out_n
    ];
    let mut count = vec![0usize; out_n];
    let mut idx = vec![0usize; rank];
    for &x in d {
        let mut off = 0;
        for i in 0..rank {
            off += idx[i] * kept_stride[i];
        }
        match kind {
            ReduceKind::Max => {
                acc[off] = if acc[off].is_nan() || x.is_nan() {
                    f32::NAN
                } else {
                    acc[off].max(x)
                };
            }
            _ => acc[off] += x,
        }
        count[off] += 1;
        for i in (0..rank).rev() {
            idx[i] += 1;
            if idx[i] < a.shape[i] {
                break;
            }
            idx[i] = 0;
        }
    }
    if let ReduceKind::Mean = kind {
        for (a, c) in acc.iter_mut().zip(&count) {
            *a = if *c > 0 { *a / *c as f32 } else { f32::NAN };
        }
    }
    Ok(Tensor::f32s(out_shape, acc))
}

/// `MatMul`: batched matrix multiply with numpy broadcasting of the batch dimensions.
pub(crate) fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let da = a.as_f32()?;
    let db = b.as_f32()?;
    ensure!(
        a.shape.len() >= 2 && b.shape.len() >= 2,
        "MatMul: operands must have rank >= 2, got {:?} and {:?}",
        a.shape,
        b.shape
    );
    let (m, k) = (a.shape[a.shape.len() - 2], a.shape[a.shape.len() - 1]);
    let (k2, n) = (b.shape[b.shape.len() - 2], b.shape[b.shape.len() - 1]);
    ensure!(k == k2, "MatMul: inner dimensions differ ({k} vs {k2})");
    let abatch = &a.shape[..a.shape.len() - 2];
    let bbatch = &b.shape[..b.shape.len() - 2];
    let batch = broadcast_shape(abatch, bbatch)?;
    let mut out_shape = batch.clone();
    out_shape.push(m);
    out_shape.push(n);
    let total = output_numel(&out_shape)?;
    if total == 0 {
        return Ok(Tensor::f32s(out_shape, Vec::new()));
    }
    let nb = product(&batch);
    let sa = broadcast_strides(abatch, &batch);
    let sb = broadcast_strides(bbatch, &batch);
    let mut out = vec![0.0f32; total];
    let mut idx = vec![0usize; batch.len()];
    for bi in 0..nb {
        let mut oa = 0;
        let mut ob = 0;
        for d in 0..batch.len() {
            oa += idx[d] * sa[d];
            ob += idx[d] * sb[d];
        }
        let ap = &da[oa * m * k..(oa + 1) * m * k];
        let bp = &db[ob * k * n..(ob + 1) * k * n];
        let op = &mut out[bi * m * n..(bi + 1) * m * n];
        for r in 0..m {
            let arow = &ap[r * k..(r + 1) * k];
            let orow = &mut op[r * n..(r + 1) * n];
            for (kk, &av) in arow.iter().enumerate() {
                let brow = &bp[kk * n..(kk + 1) * n];
                for (o, &bv) in orow.iter_mut().zip(brow) {
                    *o = av.mul_add(bv, *o);
                }
            }
        }
        for d in (0..batch.len()).rev() {
            idx[d] += 1;
            if idx[d] < batch[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::f32s(out_shape, out))
}

/// `Gemm`: `alpha * A' * B' + beta * C` with optional transposes and bias.
pub(crate) fn gemm(
    a: &Tensor,
    b: &Tensor,
    c: Option<&Tensor>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
) -> Result<Tensor> {
    let da = a.as_f32()?;
    let db = b.as_f32()?;
    ensure!(
        a.shape.len() == 2 && b.shape.len() == 2,
        "Gemm: operands must be 2-D, got {:?} and {:?}",
        a.shape,
        b.shape
    );
    let (m, k) = if trans_a {
        (a.shape[1], a.shape[0])
    } else {
        (a.shape[0], a.shape[1])
    };
    let (k2, n) = if trans_b {
        (b.shape[1], b.shape[0])
    } else {
        (b.shape[0], b.shape[1])
    };
    ensure!(k == k2, "Gemm: inner dimensions differ ({k} vs {k2})");
    let total = output_numel(&[m, n])?;
    if total == 0 {
        return Ok(Tensor::f32s(vec![m, n], Vec::new()));
    }
    let dc = match c {
        Some(t) => {
            let fits = broadcast_shape(&t.shape, &[m, n])?;
            ensure!(
                fits.len() == 2 && fits[0] == m && fits[1] == n,
                "Gemm: C of shape {:?} cannot broadcast to a {m}x{n} product",
                t.shape
            );
            Some((t.as_f32()?, broadcast_strides(&t.shape, &[m, n])))
        }
        None => None,
    };
    let mut out = vec![0.0f32; total];
    if trans_b {
        // B is [N, K]: each output column is a dot product over one contiguous row of B.
        // (The compiled model folds its constant transposed weights into [K, N] instead;
        // this path serves a weight that is not a constant or is shared.)
        for r in 0..m {
            for col in 0..n {
                let brow = &db[col * k..(col + 1) * k];
                let mut sum = 0.0f32;
                for (kk, &bv) in brow.iter().enumerate() {
                    let av = if trans_a {
                        da[kk * m + r]
                    } else {
                        da[r * k + kk]
                    };
                    sum = av.mul_add(bv, sum);
                }
                out[r * n + col] = sum;
            }
        }
    } else {
        // B is [K, N]: out[r, :] += a[r, kk] * B[kk, :] — the inner loop runs over
        // independent columns, so it vectorises and carries no reduction chain.
        for r in 0..m {
            let orow = &mut out[r * n..(r + 1) * n];
            for kk in 0..k {
                let av = if trans_a {
                    da[kk * m + r]
                } else {
                    da[r * k + kk]
                };
                let brow = &db[kk * n..(kk + 1) * n];
                for (o, &bv) in orow.iter_mut().zip(brow) {
                    *o = av.mul_add(bv, *o);
                }
            }
        }
    }
    if alpha != 1.0 {
        out.iter_mut().for_each(|v| *v *= alpha);
    }
    if let Some((cd, cs)) = dc
        && beta != 0.0
    {
        if cs[0] == 0 && cs[1] == 1 {
            for r in 0..m {
                for col in 0..n {
                    out[r * n + col] += beta * cd[col];
                }
            }
        } else {
            for r in 0..m {
                for col in 0..n {
                    out[r * n + col] += beta * cd[r * cs[0] + col * cs[1]];
                }
            }
        }
    }
    Ok(Tensor::f32s(vec![m, n], out))
}

/// 1-D convolution (`Conv` with a one-dimensional kernel): `x [N, C, L]`, `w [Cout, C/group, K]`.
///
/// Written as a sum of shifted, scaled copies of each input plane: the inner loop runs over
/// the output positions (independent, contiguous for stride 1), so it vectorises and adds in
/// the same order (`ci` outer, kernel tap inner) as the obvious triple loop.
pub(crate) fn conv1d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    group: usize,
    pads: [usize; 2],
    stride: usize,
    dilation: usize,
) -> Result<Tensor> {
    let dx = x.as_f32()?;
    let dw = w.as_f32()?;
    ensure!(
        x.shape.len() == 3 && w.shape.len() == 3,
        "Conv: expected x [N, C, L] and w [Cout, C/group, K], got {:?} and {:?}",
        x.shape,
        w.shape
    );
    let (nb, c_in, len) = (x.shape[0], x.shape[1], x.shape[2]);
    let (c_out, c_per_group, ksize) = (w.shape[0], w.shape[1], w.shape[2]);
    ensure!(ksize > 0, "Conv: the kernel is empty");
    ensure!(
        group >= 1 && c_in % group == 0,
        "Conv: {c_in} channels in {group} groups"
    );
    ensure!(
        c_per_group * group == c_in,
        "Conv: weight expects {} input channels, x has {c_in}",
        c_per_group * group
    );
    ensure!(
        c_out % group == 0,
        "Conv: {c_out} outputs in {group} groups"
    );
    let db = bias.map(|t| t.as_f32()).transpose()?;
    if let Some(bd) = db {
        ensure!(
            bd.len() == c_out,
            "Conv: bias has {} values for {c_out} outputs",
            bd.len()
        );
    }
    let span = dilation
        .checked_mul(ksize - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| anyhow::anyhow!("Conv: kernel span is too large"))?;
    let padded = len
        .checked_add(pads[0])
        .and_then(|v| v.checked_add(pads[1]))
        .ok_or_else(|| anyhow::anyhow!("Conv: padded input length is too large"))?;
    ensure!(
        padded >= span,
        "Conv: input length {len} with pads {pads:?} is shorter than the dilated kernel {span}"
    );
    let out_len = (padded - span) / stride + 1;
    let c_out_per_group = c_out / group;
    let out_elems = nb
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(out_len))
        .ok_or_else(|| anyhow::anyhow!("Conv: output shape is too large"))?;
    ensure!(
        out_elems <= MAX_ELEMENTS,
        "Conv: output of {out_elems} elements is too large"
    );
    let mut out = vec![0.0f32; out_elems];
    for n in 0..nb {
        for co in 0..c_out {
            let orow = &mut out[(n * c_out + co) * out_len..][..out_len];
            orow.fill(db.map_or(0.0, |bd| bd[co]));
            let cin_base = (co / c_out_per_group) * c_per_group;
            for ci in 0..c_per_group {
                let xplane = &dx[(n * c_in + cin_base + ci) * len..][..len];
                let wrow = &dw[(co * c_per_group + ci) * ksize..][..ksize];
                for (kk, &wv) in wrow.iter().enumerate() {
                    // Output positions whose tap lands inside the input.
                    let shift = (kk * dilation) as i64 - pads[0] as i64;
                    let s = stride as i64;
                    // ceil(-shift / stride) = -floor(shift / stride)
                    let lo = (-(shift.div_euclid(s))).max(0);
                    let hi = ((len as i64 - 1 - shift).div_euclid(s) + 1).min(out_len as i64);
                    for ol in lo.max(0)..hi.max(0) {
                        let pos = (ol * s + shift) as usize;
                        orow[ol as usize] = wv.mul_add(xplane[pos], orow[ol as usize]);
                    }
                }
            }
        }
    }
    Ok(Tensor::f32s(vec![nb, c_out, out_len], out))
}

/// `DynamicQuantizeLinear`: float32 → uint8 with computed scale and zero point (ONNX spec:
/// the range always includes 0, the rounding is round-half-to-even, the result is saturated).
pub(crate) fn dynamic_quantize_linear(x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let d = x.as_f32()?;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &v in d {
        min = min.min(v);
        max = max.max(v);
    }
    let min = min.min(0.0);
    let max = max.max(0.0);
    let scale = (max - min) / 255.0;
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let zp = (-min / scale).round_ties_even().clamp(0.0, 255.0) as u8;
    let q: Vec<u8> = d
        .iter()
        .map(|&v| ((v / scale).round_ties_even() + zp as f32).clamp(0.0, 255.0) as u8)
        .collect();
    Ok((
        Tensor::new(x.shape.clone(), Data::u8(q)),
        Tensor::f32s(vec![], vec![scale]),
        Tensor::new(vec![], Data::u8(vec![zp])),
    ))
}

pub(crate) fn as_i32_vec(t: &Tensor) -> Result<Vec<i32>> {
    match &t.data {
        Data::U8(v) => Ok(v.iter().map(|&x| x as i32).collect()),
        Data::I8(v) => Ok(v.iter().map(|&x| x as i32).collect()),
        Data::I32(v) => Ok(v.as_ref().clone()),
        _ => bail!(
            "MatMulInteger expects uint8/int8/int32 operands, got {}",
            t.dtype().name()
        ),
    }
}

/// A zero point per row/column: a scalar, or one value per row/column.
fn zero_points(t: Option<&Tensor>, count: usize) -> Result<Vec<i32>> {
    let Some(t) = t else {
        return Ok(vec![0; count]);
    };
    let v = as_i32_vec(t)?;
    if v.len() == 1 {
        Ok(vec![v[0]; count])
    } else if v.len() == count {
        Ok(v)
    } else {
        bail!(
            "MatMulInteger: {} zero points for {count} rows/columns",
            v.len()
        )
    }
}

/// `MatMulInteger`: quantized matrix product `sum_k (a - a_zp) * (b - b_zp)` → int32,
/// accumulated as an outer product over the output columns (independent lanes, no reduction
/// chain; integer sums are exact whatever the order).
pub(crate) fn matmul_integer(
    a: &Tensor,
    b: &Tensor,
    a_zp: Option<&Tensor>,
    b_zp: Option<&Tensor>,
) -> Result<Tensor> {
    ensure!(
        a.shape.len() == 2 && b.shape.len() == 2,
        "MatMulInteger: operands must be 2-D, got {:?} and {:?}",
        a.shape,
        b.shape
    );
    let (m, k) = (a.shape[0], a.shape[1]);
    let (k2, n) = (b.shape[0], b.shape[1]);
    ensure!(
        k == k2,
        "MatMulInteger: inner dimensions differ ({k} vs {k2})"
    );
    let total = output_numel(&[m, n])?;
    if total == 0 {
        return Ok(Tensor::new(vec![m, n], Data::i32(Vec::new())));
    }
    let azp = zero_points(a_zp, m)?;
    let ac = centered_rows(a, &azp, m, k)?;
    // A pre-centered int32 weight (`b - b_zero_point`, folded in at load time) is used as
    // is; any other operand is centered here.
    let centered_b;
    let bc: &[i32] = match (&b.data, b_zp) {
        (Data::I32(v), None) => v.as_slice(),
        _ => {
            let bzp = zero_points(b_zp, n)?;
            centered_b = centered_cols(b, &bzp, k, n)?;
            &centered_b
        }
    };
    let mut out = vec![0i32; total];
    for r in 0..m {
        let orow = &mut out[r * n..(r + 1) * n];
        let arow = &ac[r * k..(r + 1) * k];
        for (kk, &a) in arow.iter().enumerate() {
            let brow = &bc[kk * n..(kk + 1) * n];
            for (o, &bv) in orow.iter_mut().zip(brow) {
                *o += a * bv;
            }
        }
    }
    Ok(Tensor::new(vec![m, n], Data::i32(out)))
}

/// A `[rows, cols]` quantized operand as int32 with one zero point per row removed.
fn centered_rows(t: &Tensor, zp: &[i32], rows: usize, cols: usize) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(rows * cols);
    match &t.data {
        Data::U8(v) => {
            for r in 0..rows {
                let z = zp[r];
                out.extend(
                    v[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&x| i32::from(x) - z),
                );
            }
        }
        Data::I8(v) => {
            for r in 0..rows {
                let z = zp[r];
                out.extend(
                    v[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&x| i32::from(x) - z),
                );
            }
        }
        Data::I32(v) => {
            for r in 0..rows {
                let z = zp[r];
                out.extend(v[r * cols..(r + 1) * cols].iter().map(|&x| x - z));
            }
        }
        _ => bail!(
            "MatMulInteger expects uint8/int8/int32 operands, got {}",
            t.dtype().name()
        ),
    }
    Ok(out)
}

/// A `[rows, cols]` quantized operand as int32 with one zero point per column removed.
fn centered_cols(t: &Tensor, zp: &[i32], rows: usize, cols: usize) -> Result<Vec<i32>> {
    let mut out = vec![0i32; rows * cols];
    macro_rules! fill {
        ($v:expr) => {
            for r in 0..rows {
                let row = &$v[r * cols..(r + 1) * cols];
                for (c, (o, &x)) in out[r * cols..(r + 1) * cols]
                    .iter_mut()
                    .zip(row)
                    .enumerate()
                {
                    *o = x as i32 - zp[c];
                }
            }
        };
    }
    match &t.data {
        Data::U8(v) => fill!(v),
        Data::I8(v) => {
            for r in 0..rows {
                let row = &v[r * cols..(r + 1) * cols];
                for (c, (o, &x)) in out[r * cols..(r + 1) * cols]
                    .iter_mut()
                    .zip(row)
                    .enumerate()
                {
                    *o = i32::from(x) - zp[c];
                }
            }
        }
        Data::I32(v) => {
            for r in 0..rows {
                let row = &v[r * cols..(r + 1) * cols];
                for (c, (o, &x)) in out[r * cols..(r + 1) * cols]
                    .iter_mut()
                    .zip(row)
                    .enumerate()
                {
                    *o = x - zp[c];
                }
            }
        }
        _ => bail!(
            "MatMulInteger expects uint8/int8/int32 operands, got {}",
            t.dtype().name()
        ),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(shape: &[usize], data: &[f32]) -> Tensor {
        Tensor::f32s(shape.to_vec(), data.to_vec())
    }

    fn i64t(shape: &[usize], data: &[i64]) -> Tensor {
        Tensor::i64s(shape.to_vec(), data.to_vec())
    }

    #[test]
    fn binary_broadcasts_a_column_against_a_row() {
        let a = f(&[2, 1], &[10.0, 20.0]);
        let b = f(&[3], &[1.0, 2.0, 3.0]);
        let out = binary(&a, &b, BinOp::Add).unwrap();
        assert_eq!(out.shape, vec![2, 3]);
        assert_eq!(out.as_f32().unwrap(), &[11.0, 12.0, 13.0, 21.0, 22.0, 23.0]);
        // Same shape takes the zipped path.
        let out = binary(&a, &f(&[2, 1], &[1.0, 2.0]), BinOp::Mul).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[10.0, 40.0]);
    }

    #[test]
    fn compare_and_where_produce_bool_masks_and_select() {
        let a = f(&[3], &[1.0, 5.0, 9.0]);
        let b = f(&[1], &[5.0]);
        let m = compare(&a, &b, CmpOp::GreaterOrEqual).unwrap();
        assert_eq!(m.shape, vec![3]);
        let Data::Bool(v) = &m.data else {
            panic!("bool expected")
        };
        assert_eq!(v.as_slice(), &[0, 1, 1]);
        let out = where_op(&m, &f(&[1], &[7.0]), &f(&[3], &[-1.0, -2.0, -3.0])).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[-1.0, 7.0, 7.0]);
    }

    #[test]
    fn unary_ops_match_known_values() {
        let x = f(&[3], &[-1.0, 0.0, 1.0]);
        let e = unary(&x, UnOp::Erf).unwrap();
        let v = e.as_f32().unwrap();
        assert_eq!(v[0], -0.842_700_8f32);
        assert_eq!(v[1], 0.0);
        assert_eq!(v[2], 0.842_700_8f32);
        // Against IEEE double erf rounded to float32, within one ulp.
        for (xv, want) in [
            (0.1f32, 0.112_462_915f32),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (1.5, 0.966_105_16),
            (2.0, 0.995_322_3),
            (3.0, 0.999_977_9),
            (3.9, 0.999_999_94),
            (10.0, 1.0),
            (-2.5, -0.999_593),
        ] {
            let got = erf(xv);
            assert!(
                (got - want).abs() <= f32::EPSILON * want.abs().max(1.0) * 1.5,
                "erf({xv}) = {got}, want {want}"
            );
        }
        let s = unary(&f(&[1], &[0.0]), UnOp::Sigmoid).unwrap();
        assert_eq!(s.as_f32().unwrap(), &[0.5]);
    }

    #[test]
    fn clip_takes_scalar_bounds() {
        let x = f(&[4], &[-1.0, 0.25, 0.5, 2.0]);
        let out = clip(&x, Some(&f(&[], &[0.0])), Some(&f(&[], &[1.0]))).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[0.0, 0.25, 0.5, 1.0]);
        let out = clip(&x, Some(&f(&[], &[0.0])), None).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[0.0, 0.25, 0.5, 2.0]);
    }

    #[test]
    fn reshape_handles_zero_and_minus_one() {
        let x = f(&[2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let out = reshape(&x, &[3, -1], false).unwrap();
        assert_eq!(out.shape, vec![3, 2]);
        let out = reshape(&x, &[0, -1], false).unwrap();
        assert_eq!(out.shape, vec![2, 3]);
        let out = reshape(&x, &[2, 3], true).unwrap();
        assert_eq!(out.shape, vec![2, 3]);
        assert!(reshape(&x, &[4, -1], false).is_err());
    }

    #[test]
    fn reshape_rejects_a_shape_whose_product_overflows() {
        let x = f(&[], &[0.0]);
        assert!(reshape(&x, &[1i64 << 33, 1i64 << 33], true).is_err());
    }

    #[test]
    fn transpose_uses_perm_or_reverses() {
        let x = f(&[2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let out = transpose(&x, Some(&[1, 0])).unwrap();
        assert_eq!(out.shape, vec![3, 2]);
        assert_eq!(out.as_f32().unwrap(), &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        let out = transpose(&x, None).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn slice_clamps_extremes_and_walks_backwards() {
        let x = f(&[1, 2, 5], &(0..10).map(|i| i as f32).collect::<Vec<_>>());
        // Channels 0..2 of the last axis (the graph's feature split).
        let out = slice(&x, &[0], &[257], Some(&[1]), None).unwrap();
        assert_eq!(out.shape, vec![1, 2, 5]);
        // Reversed axis 1 (the graph's flip: starts -1, ends INT64_MIN, step -1).
        let out = slice(&x, &[-1], &[i64::MIN], Some(&[1]), Some(&[-1])).unwrap();
        assert_eq!(out.shape, vec![1, 2, 5]);
        assert_eq!(out.as_f32().unwrap()[..5], [5.0, 6.0, 7.0, 8.0, 9.0]);
        // Last axis, negative ends, negative start with positive step.
        let out = slice(&x, &[-2], &[257], Some(&[-1]), None).unwrap();
        assert_eq!(out.shape, vec![1, 2, 2]);
        let out = slice(&x, &[4], &[i64::MIN], Some(&[2]), Some(&[-1])).unwrap();
        assert_eq!(out.shape, vec![1, 2, 5]);
        assert_eq!(out.as_f32().unwrap()[..5], [4.0, 3.0, 2.0, 1.0, 0.0]);
        // Empty result is allowed.
        let out = slice(&x, &[3], &[3], Some(&[2]), None).unwrap();
        assert_eq!(out.shape, vec![1, 2, 0]);
    }

    #[test]
    fn concat_and_split_are_inverse_on_the_axis() {
        let a = f(&[2, 1, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = f(
            &[2, 3, 2],
            &[
                5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
            ],
        );
        let c = concat(&[&a, &b], 1).unwrap();
        assert_eq!(c.shape, vec![2, 4, 2]);
        assert_eq!(
            c.as_f32().unwrap(),
            &[
                1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0
            ]
        );
        let parts = split(&c, 1, Some(&[1, 3]), 2).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].shape, vec![2, 1, 2]);
        assert_eq!(parts[0].as_f32().unwrap(), a.as_f32().unwrap());
        assert_eq!(parts[1].shape, vec![2, 3, 2]);
        assert_eq!(parts[1].as_f32().unwrap(), b.as_f32().unwrap());
        // Even split without sizes: 4 -> 2 + 2.
        let even = split(&c, 1, None, 2).unwrap();
        assert_eq!(even[0].shape, vec![2, 2, 2]);
        assert_eq!(even[1].shape, vec![2, 2, 2]);
    }

    #[test]
    fn squeeze_and_unsqueeze_add_and_remove_size_one_dimensions() {
        let x = f(&[2, 1, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let out = squeeze(&x, Some(&[1])).unwrap();
        assert_eq!(out.shape, vec![2, 3]);
        let out = squeeze(&x, None).unwrap();
        assert_eq!(out.shape, vec![2, 3]);
        let out = unsqueeze(&out, &[-1]).unwrap();
        assert_eq!(out.shape, vec![2, 3, 1]);
        let out = squeeze(&out, Some(&[-1])).unwrap();
        assert_eq!(out.shape, vec![2, 3]);
        assert!(squeeze(&x, Some(&[0])).is_err(), "dimension 0 is 2, not 1");
    }

    #[test]
    fn gather_takes_a_scalar_index_and_a_last_element_index() {
        let x = f(&[1, 2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        // Gather axis 1 with index 0 (val_13) and with index -1 (val_104).
        let first = gather(&x, &i64t(&[], &[0]), 1).unwrap();
        assert_eq!(first.shape, vec![1, 3]);
        assert_eq!(first.as_f32().unwrap(), &[0.0, 1.0, 2.0]);
        let last = gather(&x, &i64t(&[], &[-1]), 1).unwrap();
        assert_eq!(last.as_f32().unwrap(), &[3.0, 4.0, 5.0]);
        // A vector of indices inserts its shape.
        let both = gather(&x, &i64t(&[2], &[0, 1]), 1).unwrap();
        assert_eq!(both.shape, vec![1, 2, 3]);
        assert_eq!(both.as_f32().unwrap(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(gather(&x, &i64t(&[], &[2]), 1).is_err());
    }

    #[test]
    fn expand_broadcasts_right_aligned() {
        let x = f(&[1, 3], &[1.0, 2.0, 3.0]);
        let out = expand(&x, &[2, 3]).unwrap();
        assert_eq!(out.shape, vec![2, 3]);
        assert_eq!(out.as_f32().unwrap(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        let out = expand(&x, &[2, 1, 3]).unwrap();
        assert_eq!(out.shape, vec![2, 1, 3]);
    }

    #[test]
    fn reduce_sums_means_and_maxes_along_axes() {
        let x = f(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let s = reduce(&x, ReduceKind::Sum, &[-1], false).unwrap();
        assert_eq!(s.shape, vec![2]);
        assert_eq!(s.as_f32().unwrap(), &[6.0, 15.0]);
        let s = reduce(&x, ReduceKind::Sum, &[1], true).unwrap();
        assert_eq!(s.shape, vec![2, 1]);
        assert_eq!(s.as_f32().unwrap(), &[6.0, 15.0]);
        let m = reduce(&x, ReduceKind::Mean, &[0, 1], false).unwrap();
        assert_eq!(m.shape, Vec::<usize>::new());
        assert_eq!(m.as_f32().unwrap(), &[3.5]);
        let mx = reduce(&x, ReduceKind::Max, &[-1], true).unwrap();
        assert_eq!(mx.shape, vec![2, 1]);
        assert_eq!(mx.as_f32().unwrap(), &[3.0, 6.0]);
        // Interleaved axes with keepdims = false keep the right strides for the rest.
        let y = f(&[2, 2, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let s = reduce(&y, ReduceKind::Sum, &[1], false).unwrap();
        assert_eq!(s.shape, vec![2, 2]);
        assert_eq!(s.as_f32().unwrap(), &[2.0, 4.0, 10.0, 12.0]);
    }

    #[test]
    fn matmul_broadcasts_batches_and_gemm_transposes() {
        // [1, 2, 3] @ [3, 2] -> [1, 2, 2]
        let a = f(&[1, 2, 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let b = f(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let out = matmul(&a, &b).unwrap();
        assert_eq!(out.shape, vec![1, 2, 2]);
        assert_eq!(out.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        // Gemm with transB and a bias: out = A [1,3] * W^T [3,2]^T + bias.
        let x = f(&[1, 3], &[1.0, 2.0, 3.0]);
        let w = f(&[2, 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let bias = f(&[2], &[10.0, 20.0]);
        let out = gemm(&x, &w, Some(&bias), 1.0, 1.0, false, true).unwrap();
        assert_eq!(out.shape, vec![1, 2]);
        assert_eq!(out.as_f32().unwrap(), &[11.0, 22.0]);
        let out = gemm(&x, &w, Some(&bias), 2.0, 0.5, false, true).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[7.0, 14.0]);
        let _ = i64t(&[1], &[0]);
    }

    #[test]
    fn conv1d_computes_a_depthwise_kernel_without_padding() {
        // Depthwise (group = channels) over one channel: x = [1, 1, 5], k = 3, stride 1.
        let x = f(&[1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let w = f(&[1, 1, 3], &[1.0, 10.0, 100.0]);
        let out = conv1d(&x, &w, None, 1, [0, 0], 1, 1).unwrap();
        assert_eq!(out.shape, vec![1, 1, 3]);
        assert_eq!(out.as_f32().unwrap(), &[321.0, 432.0, 543.0]);
        // Group 2, two channels, kernel 1: each output sees its own channel.
        let x = f(&[1, 2, 2], &[1.0, 2.0, 10.0, 20.0]);
        let w = f(&[2, 1, 1], &[2.0, 3.0]);
        let out = conv1d(&x, &w, Some(&f(&[2], &[1.0, -1.0])), 2, [0, 0], 1, 1).unwrap();
        assert_eq!(out.shape, vec![1, 2, 2]);
        assert_eq!(out.as_f32().unwrap(), &[3.0, 5.0, 29.0, 59.0]);
        // Stride 2, dilation 2.
        let x = f(&[1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let w = f(&[1, 1, 2], &[1.0, 1.0]);
        let out = conv1d(&x, &w, None, 1, [0, 0], 2, 2).unwrap();
        assert_eq!(out.shape, vec![1, 1, 2]);
        assert_eq!(out.as_f32().unwrap(), &[1.0 + 3.0, 3.0 + 5.0]);
    }

    #[test]
    fn matmul_integer_subtracts_both_zero_points() {
        let a = Tensor::new(vec![1, 3], Data::u8(vec![11, 12, 13]));
        let b = Tensor::new(vec![3, 2], Data::i8(vec![1, 2, 3, 4, 5, 6]));
        let azp = Tensor::new(vec![], Data::u8(vec![10]));
        let bzp = Tensor::new(vec![], Data::i8(vec![1]));
        let out = matmul_integer(&a, &b, Some(&azp), Some(&bzp)).unwrap();
        let Data::I32(v) = &out.data else {
            panic!("int32 expected")
        };
        // (a-10) = [1,2,3]; (b-1) rows = [0,1],[2,3],[4,5] -> [1*0+2*2+3*4, 1*1+2*3+3*5]
        assert_eq!(v.as_slice(), &[16, 22]);
    }

    #[test]
    fn reduce_keeps_dimensions_and_strides_when_axes_are_mixed() {
        let x = f(&[2, 2, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        // Axes [1] with keepdims=1 keeps dimensions before and after the reduced one.
        let s = reduce(&x, ReduceKind::Sum, &[1], true).unwrap();
        assert_eq!(s.shape, vec![2, 1, 2]);
        assert_eq!(s.as_f32().unwrap(), &[2.0, 4.0, 10.0, 12.0]);
        // Reducing a leading axis with keepdims=1 puts the stride at index 0 of the output.
        let s = reduce(&x, ReduceKind::Sum, &[0], true).unwrap();
        assert_eq!(s.shape, vec![1, 2, 2]);
        assert_eq!(s.as_f32().unwrap(), &[4.0, 6.0, 8.0, 10.0]);
    }

    #[test]
    fn reduce_of_a_zero_size_output_returns_an_empty_tensor() {
        let z = f(&[2, 0], &[]);
        let out = reduce(&z, ReduceKind::Sum, &[0], false).unwrap();
        assert_eq!(out.shape, vec![0]);
        assert_eq!(out.as_f32().unwrap().len(), 0);
        let m = reduce(&z, ReduceKind::Mean, &[1], false).unwrap();
        assert_eq!(m.shape, vec![2]);
        assert!(m.as_f32().unwrap().iter().all(|v| v.is_nan()));
    }

    #[test]
    fn conv1d_handles_strided_left_padding() {
        let x = f(&[1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let w = f(&[1, 1, 2], &[1.0, 1.0]);
        let out = conv1d(&x, &w, None, 1, [1, 0], 2, 1).unwrap();
        assert_eq!(out.shape, vec![1, 1, 3]);
        // ol=0: pad + x[0]; ol=1: x[1] + x[2]; ol=2: x[3] + x[4].
        assert_eq!(out.as_f32().unwrap(), &[1.0, 5.0, 9.0]);
    }

    #[test]
    fn split_without_sizes_puts_the_remainder_in_the_last_chunk() {
        let x = f(&[7], &(0..7).map(|i| i as f32).collect::<Vec<_>>());
        let parts = split(&x, 0, None, 3).unwrap();
        assert_eq!(
            parts.iter().map(|p| p.shape[0]).collect::<Vec<_>>(),
            vec![3, 3, 1]
        );
        assert_eq!(parts[2].as_f32().unwrap(), &[6.0]);
        let many = split(&x, 0, None, 9).unwrap();
        assert_eq!(
            many.iter().map(|p| p.shape[0]).collect::<Vec<_>>(),
            vec![1, 1, 1, 1, 1, 1, 1, 0, 0]
        );
        assert!(split(&x, 0, None, 0).is_err());
    }

    #[test]
    fn binary_on_zero_size_tensors_returns_empty() {
        let out = binary(&f(&[2, 0], &[]), &f(&[0], &[]), BinOp::Add).unwrap();
        assert_eq!(out.shape, vec![2, 0]);
        assert_eq!(out.as_f32().unwrap().len(), 0);
        let out = binary(&f(&[0], &[]), &f(&[2, 0], &[]), BinOp::Add).unwrap();
        assert_eq!(out.shape, vec![2, 0]);
    }

    #[test]
    fn gemm_broadcasts_scalar_and_column_bias() {
        let a = f(&[2, 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let w = f(&[2, 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let scalar = f(&[], &[5.0]);
        let out = gemm(&a, &w, Some(&scalar), 1.0, 1.0, false, true).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[6.0, 5.0, 5.0, 6.0]);
        let col = f(&[2, 1], &[10.0, 20.0]);
        let out = gemm(&a, &w, Some(&col), 1.0, 1.0, false, true).unwrap();
        assert_eq!(out.as_f32().unwrap(), &[11.0, 10.0, 20.0, 21.0]);
    }

    #[test]
    fn clip_and_max_propagate_nan() {
        let x = f(&[1], &[f32::NAN]);
        let out = clip(&x, Some(&f(&[], &[0.0])), Some(&f(&[], &[1.0]))).unwrap();
        assert!(out.as_f32().unwrap()[0].is_nan());
        let out = clip(&f(&[1], &[0.5]), Some(&f(&[], &[f32::NAN])), None).unwrap();
        assert!(out.as_f32().unwrap()[0].is_nan());
        let m = reduce(&f(&[2], &[f32::NAN, 1.0]), ReduceKind::Max, &[], false).unwrap();
        assert!(m.as_f32().unwrap()[0].is_nan());
    }

    #[test]
    fn operators_refuse_absurd_output_shapes() {
        // Empty operands can carry huge dimensions; the products an operator computes from
        // them must be bounded before any allocation (a malformed model may contain them).
        let a = Tensor::new(vec![1_000_000_000, 0], Data::f32(Vec::new()));
        let b = Tensor::new(vec![0, 1_000_000_000], Data::f32(Vec::new()));
        assert!(matmul(&a, &b).is_err());
        assert!(gemm(&a, &b, None, 1.0, 1.0, false, false).is_err());
        let ai = Tensor::new(vec![1_000_000_000, 0], Data::u8(Vec::new()));
        let bi = Tensor::new(vec![0, 1_000_000_000], Data::i8(Vec::new()));
        assert!(matmul_integer(&ai, &bi, None, None).is_err());
        let z = Tensor::new(vec![1_000_000_000, 0], Data::f32(Vec::new()));
        assert!(reduce(&z, ReduceKind::Sum, &[1], false).is_err());
        // Broadcast operands can be tiny while the output is huge.
        let row = f(&[100_000, 1], &vec![0.0; 100_000]);
        let col = f(&[1, 100_000], &vec![0.0; 100_000]);
        assert!(binary(&row, &col, BinOp::Add).is_err());
        assert!(compare(&row, &col, CmpOp::Less).is_err());
        // Zero-element outputs still return an empty tensor of the right shape.
        let e = expand(&f(&[1], &[1.0]), &[2, 0]).unwrap();
        assert_eq!(e.shape, vec![2, 0]);
    }
}
