//! The runtime tensor: a row-major value of one of the element types the model uses, plus the
//! shape helpers the operators share (row-major strides, numpy-style broadcasting).

use std::borrow::Cow;
use std::sync::Arc;

use anyhow::{Result, bail};

/// Element type of a tensor (ONNX `TensorProto.DataType` names, shortened).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DType {
    F32,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "float32",
            DType::I64 => "int64",
            DType::I32 => "int32",
            DType::I8 => "int8",
            DType::U8 => "uint8",
            DType::Bool => "bool",
        }
    }
}

/// A tensor's values. Behind an `Arc` so the shape-only operators (`Reshape`, `Squeeze`,
/// `Unsqueeze`, `Identity`) and `Tensor::clone` share the buffer instead of copying it.
#[derive(Clone, Debug)]
pub(crate) enum Data {
    F32(Arc<Vec<f32>>),
    I64(Arc<Vec<i64>>),
    I32(Arc<Vec<i32>>),
    I8(Arc<Vec<i8>>),
    U8(Arc<Vec<u8>>),
    /// 0 or 1 per element.
    Bool(Arc<Vec<u8>>),
}

impl Data {
    pub fn f32(v: Vec<f32>) -> Data {
        Data::F32(Arc::new(v))
    }

    pub fn i64(v: Vec<i64>) -> Data {
        Data::I64(Arc::new(v))
    }

    pub fn i32(v: Vec<i32>) -> Data {
        Data::I32(Arc::new(v))
    }

    pub fn i8(v: Vec<i8>) -> Data {
        Data::I8(Arc::new(v))
    }

    pub fn u8(v: Vec<u8>) -> Data {
        Data::U8(Arc::new(v))
    }

    pub fn bool(v: Vec<u8>) -> Data {
        Data::Bool(Arc::new(v))
    }

    pub fn len(&self) -> usize {
        match self {
            Data::F32(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::I32(v) => v.len(),
            Data::I8(v) => v.len(),
            Data::U8(v) => v.len(),
            Data::Bool(v) => v.len(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Data) -> Tensor {
        debug_assert_eq!(product(&shape), data.len(), "shape and data disagree");
        Tensor { shape, data }
    }

    pub fn f32s(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
        Tensor::new(shape, Data::f32(data))
    }

    pub fn i64s(shape: Vec<usize>, data: Vec<i64>) -> Tensor {
        Tensor::new(shape, Data::i64(data))
    }

    pub fn zeros_f32(shape: Vec<usize>) -> Tensor {
        let n = product(&shape);
        Tensor::f32s(shape, vec![0.0; n])
    }

    pub fn dtype(&self) -> DType {
        match self.data {
            Data::F32(_) => DType::F32,
            Data::I64(_) => DType::I64,
            Data::I32(_) => DType::I32,
            Data::I8(_) => DType::I8,
            Data::U8(_) => DType::U8,
            Data::Bool(_) => DType::Bool,
        }
    }

    pub fn numel(&self) -> usize {
        product(&self.shape)
    }

    pub fn as_f32(&self) -> Result<&[f32]> {
        match &self.data {
            Data::F32(v) => Ok(v.as_slice()),
            _ => bail!("expected a float32 tensor, got {}", self.dtype().name()),
        }
    }

    /// The values as `i64`, for the integer parameters (axes, starts, indices, shapes …).
    pub fn as_i64s(&self) -> Result<Cow<'_, [i64]>> {
        match &self.data {
            Data::I64(v) => Ok(Cow::Borrowed(v.as_slice())),
            Data::I32(v) => Ok(Cow::Owned(v.iter().map(|&x| x as i64).collect())),
            _ => bail!(
                "expected an int64 parameter tensor, got {}",
                self.dtype().name()
            ),
        }
    }
}

/// Product of a shape (1 for a scalar).
pub(crate) fn product(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Row-major strides of a shape.
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

/// Numpy-style broadcast of two shapes (aligned on the right).
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let db = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            bail!("shapes {a:?} and {b:?} cannot be broadcast together");
        };
    }
    Ok(out)
}

/// Broadcast of any number of shapes.
pub(crate) fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::new();
    for s in shapes {
        out = broadcast_shape(&out, s)?;
    }
    Ok(out)
}

/// Strides of `shape` as seen from `out` (a broadcast dimension has stride 0, a prepended
/// dimension too).
pub(crate) fn broadcast_strides(shape: &[usize], out: &[usize]) -> Vec<usize> {
    let rank = out.len();
    let base = (rank - shape.len()) as isize;
    let s = strides(shape);
    (0..rank)
        .map(|d| {
            let sd = d as isize - base;
            if sd < 0 || shape[sd as usize] == 1 {
                0
            } else {
                s[sd as usize]
            }
        })
        .collect()
}

/// Calls `f` once per element of the broadcast output, passing each operand's flat offset
/// (row-major order). `operand_strides` are the operands' broadcast strides (from
/// [`broadcast_strides`]); the offsets are advanced incrementally, so an element costs a
/// handful of additions rather than a coordinate decomposition.
pub(crate) fn for_each_broadcast(
    operand_strides: &[Vec<usize>],
    out_shape: &[usize],
    mut f: impl FnMut(&[usize]),
) {
    let rank = out_shape.len();
    let n = product(out_shape);
    if n == 0 {
        return;
    }
    let mut idx = vec![0usize; rank];
    let mut offs = vec![0usize; operand_strides.len()];
    for i in 0..n {
        f(&offs);
        if i + 1 == n {
            break;
        }
        for d in (0..rank).rev() {
            idx[d] += 1;
            for (o, st) in offs.iter_mut().zip(operand_strides) {
                *o += st[d];
            }
            if idx[d] < out_shape[d] {
                break;
            }
            for (o, st) in offs.iter_mut().zip(operand_strides) {
                *o -= st[d] * out_shape[d];
            }
            idx[d] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_are_row_major() {
        assert_eq!(strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(strides(&[5]), vec![1]);
        assert_eq!(strides(&[]), Vec::<usize>::new());
    }

    #[test]
    fn broadcast_aligns_on_the_right_and_rejects_mismatches() {
        assert_eq!(broadcast_shape(&[1, 2, 3], &[3]).unwrap(), vec![1, 2, 3]);
        assert_eq!(broadcast_shape(&[2, 1], &[1, 4]).unwrap(), vec![2, 4]);
        assert_eq!(broadcast_shape(&[], &[2]).unwrap(), vec![2]);
        assert!(broadcast_shape(&[2], &[3]).is_err());
        assert_eq!(
            broadcast_strides(&[1, 3], &[2, 3]),
            vec![0, 1],
            "a size-1 dimension repeats"
        );
        assert_eq!(broadcast_strides(&[3], &[2, 3]), vec![0, 1]);
        assert_eq!(broadcast_strides(&[1, 3], &[2, 1, 3]), vec![0, 0, 1]);
    }

    #[test]
    fn broadcast_iteration_visits_every_element_in_row_major_order() {
        let out = vec![2, 3];
        let sa = broadcast_strides(&[1, 3], &out);
        let sb = broadcast_strides(&[2, 1], &out);
        let mut seen = Vec::new();
        for_each_broadcast(&[sa, sb], &out, |o| seen.push((o[0], o[1])));
        assert_eq!(seen, vec![(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]);
    }
}
