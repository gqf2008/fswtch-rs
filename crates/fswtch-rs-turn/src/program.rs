//! Compiles the ONNX graph into one flat list of executable steps and runs it.
//!
//! Names are resolved once at load time: every operand becomes a constant index or a slot in
//! the per-step value table, so a step walks the ops in graph order with no hashing. The
//! interpreter keeps values in a [`Scratch`] the caller owns (one per stream), which is what
//! lets one loaded model serve any number of concurrent sessions.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::onnx::{self, AttrKind, Node};
use crate::ops::{self, BinOp, CmpOp, ReduceKind, UnOp};
use crate::tensor::{DType, Data, Tensor, product};

#[derive(Clone, Copy, Debug)]
enum Operand {
    Const(usize),
    Run(usize),
}

enum Op {
    Binary {
        kind: BinOp,
        a: Operand,
        b: Operand,
        out: usize,
    },
    Logical {
        is_and: bool,
        a: Operand,
        b: Operand,
        out: usize,
    },
    Compare {
        kind: CmpOp,
        a: Operand,
        b: Operand,
        out: usize,
    },
    Unary {
        kind: UnOp,
        a: Operand,
        out: usize,
    },
    Where {
        cond: Operand,
        x: Operand,
        y: Operand,
        out: usize,
    },
    Cast {
        a: Operand,
        to: DType,
        out: usize,
    },
    Clip {
        data: Operand,
        min: Option<Operand>,
        max: Option<Operand>,
        out: usize,
    },
    Reshape {
        data: Operand,
        shape: Operand,
        allowzero: bool,
        out: usize,
    },
    Transpose {
        data: Operand,
        perm: Option<Vec<i64>>,
        out: usize,
    },
    Slice {
        data: Operand,
        starts: Operand,
        ends: Operand,
        axes: Option<Operand>,
        steps: Option<Operand>,
        out: usize,
    },
    Concat {
        inputs: Vec<Operand>,
        axis: i64,
        out: usize,
    },
    Unsqueeze {
        data: Operand,
        axes: Operand,
        out: usize,
    },
    Squeeze {
        data: Operand,
        axes: Option<Operand>,
        out: usize,
    },
    Split {
        data: Operand,
        split: Option<Operand>,
        axis: i64,
        out: Vec<usize>,
    },
    Gather {
        data: Operand,
        indices: Operand,
        axis: i64,
        out: usize,
    },
    Expand {
        data: Operand,
        shape: Operand,
        out: usize,
    },
    Reduce {
        kind: ReduceKind,
        data: Operand,
        axes: Option<Operand>,
        keepdims: bool,
        noop_with_empty_axes: bool,
        out: usize,
    },
    MatMul {
        a: Operand,
        b: Operand,
        out: usize,
    },
    Gemm {
        a: Operand,
        b: Operand,
        c: Option<Operand>,
        out: usize,
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    },
    Conv {
        x: Operand,
        w: Operand,
        b: Option<Operand>,
        out: usize,
        group: usize,
        pads: [usize; 2],
        stride: usize,
        dilation: usize,
    },
    DynamicQuantizeLinear {
        x: Operand,
        y: usize,
        scale: usize,
        zp: usize,
    },
    MatMulInteger {
        a: Operand,
        b: Operand,
        a_zp: Option<Operand>,
        b_zp: Option<Operand>,
        out: usize,
    },
    Identity {
        a: Operand,
        out: usize,
    },
}

/// Per-stream value table for [`Program::run`].
pub(crate) struct Scratch {
    slots: Vec<Option<Tensor>>,
}

impl Scratch {
    fn new(slots: usize) -> Scratch {
        Scratch {
            slots: (0..slots).map(|_| None).collect(),
        }
    }
}

struct AttrLookup<'a>(&'a Node);

impl<'a> AttrLookup<'a> {
    fn kind(&self, name: &str) -> Option<&'a AttrKind> {
        self.0
            .attrs
            .iter()
            .find(|a| a.name == name)
            .map(|a| &a.kind)
    }

    fn int(&self, name: &str) -> Option<i64> {
        match self.kind(name) {
            Some(AttrKind::Int(v)) => Some(*v),
            _ => None,
        }
    }

    fn ints(&self, name: &str) -> Option<Vec<i64>> {
        match self.kind(name) {
            Some(AttrKind::Ints(v)) => Some(v.clone()),
            Some(AttrKind::Int(v)) => Some(vec![*v]),
            _ => None,
        }
    }

    fn float(&self, name: &str) -> Option<f32> {
        match self.kind(name) {
            Some(AttrKind::Float(v)) => Some(*v),
            _ => None,
        }
    }

    fn string(&self, name: &str) -> Option<&'a str> {
        match self.kind(name) {
            Some(AttrKind::String(v)) => Some(v.as_str()),
            _ => None,
        }
    }
}

/// One loaded graph: read-only weights plus the compiled step list.
pub(crate) struct Program {
    consts: Vec<Tensor>,
    ops: Vec<Op>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    input_shapes: Vec<Vec<usize>>,
    slots: usize,
}

fn convert(t: &onnx::Tensor) -> Result<Tensor> {
    let data = match &t.data {
        onnx::Data::F32(v) => Data::f32(v.clone()),
        onnx::Data::I64(v) => Data::i64(v.clone()),
        onnx::Data::I32(v) => Data::i32(v.clone()),
        onnx::Data::I8(v) => Data::i8(v.clone()),
        onnx::Data::U8(v) => Data::u8(v.clone()),
    };
    ensure!(
        product(&t.dims) == data.len(),
        "ONNX model: a weight's size does not match its shape {:?}",
        t.dims
    );
    Ok(Tensor::new(t.dims.clone(), data))
}

fn static_shape(vi: &onnx::ValueInfo) -> Result<Vec<usize>> {
    vi.dims
        .iter()
        .map(|&d| {
            usize::try_from(d).with_context(|| {
                format!(
                    "ONNX model: '{}' has a dynamic dimension {:?} (a single stream is expected)",
                    vi.name, vi.dims
                )
            })
        })
        .collect()
}

fn req(ins: &[Option<Operand>], i: usize, node: &Node) -> Result<Operand> {
    ins.get(i).copied().flatten().ok_or_else(|| {
        anyhow!(
            "ONNX node '{}' ({}) is missing input {i}",
            node.name,
            node.op
        )
    })
}

fn one(outs: &[Option<usize>], node: &Node) -> Result<usize> {
    match outs {
        [Some(o)] => Ok(*o),
        _ => bail!(
            "ONNX node '{}' ({}) should have one output, has {}",
            node.name,
            node.op,
            outs.iter().flatten().count()
        ),
    }
}

fn all(outs: &[Option<usize>], node: &Node) -> Result<Vec<usize>> {
    outs.iter()
        .map(|o| {
            o.ok_or_else(|| {
                anyhow!(
                    "ONNX node '{}' ({}) has an empty output name",
                    node.name,
                    node.op
                )
            })
        })
        .collect()
}

/// A scalar float constant for an older-opset attribute (Clip's `min` / `max`).
fn float_const(consts: &mut Vec<Tensor>, v: f32) -> Operand {
    consts.push(Tensor::f32s(vec![], vec![v]));
    Operand::Const(consts.len() - 1)
}

/// An int64 vector constant for an older-opset attribute (axes, split sizes, ...).
fn ints_const(consts: &mut Vec<Tensor>, values: Vec<i64>) -> Operand {
    consts.push(Tensor::i64s(vec![values.len()], values));
    Operand::Const(consts.len() - 1)
}

impl Program {
    pub fn compile(g: &onnx::Graph) -> Result<Program> {
        let mut consts = Vec::with_capacity(g.tensors.len());
        let mut map: HashMap<String, Operand> = HashMap::with_capacity(g.tensors.len() + 1024);
        for (name, t) in &g.tensors {
            consts.push(convert(t).with_context(|| format!("ONNX weight '{name}'"))?);
            map.insert(name.clone(), Operand::Const(consts.len() - 1));
        }
        let mut slots = 0usize;
        let mut inputs = Vec::with_capacity(g.inputs.len());
        for vi in &g.inputs {
            ensure!(
                !map.contains_key(&vi.name),
                "ONNX model: input '{}' is also a weight",
                vi.name
            );
            map.insert(vi.name.clone(), Operand::Run(slots));
            inputs.push(slots);
            slots += 1;
        }

        // How many node inputs each weight feeds: a Gemm's transposed weight is folded in
        // place only when that Gemm is its sole consumer.
        let mut uses: HashMap<&str, usize> = HashMap::new();
        for node in &g.nodes {
            for name in &node.inputs {
                if matches!(map.get(name), Some(Operand::Const(_))) {
                    *uses.entry(name.as_str()).or_insert(0) += 1;
                }
            }
        }

        let mut ops = Vec::with_capacity(g.nodes.len());
        for node in &g.nodes {
            if node.op == "Constant" {
                continue; // its value is already in `consts`
            }
            let mut ins: Vec<Option<Operand>> = Vec::with_capacity(node.inputs.len());
            for name in &node.inputs {
                if name.is_empty() {
                    ins.push(None);
                } else {
                    let op = *map.get(name).ok_or_else(|| {
                        anyhow!(
                            "ONNX node '{}' ({}) reads unknown tensor '{name}'",
                            node.name,
                            node.op
                        )
                    })?;
                    ins.push(Some(op));
                }
            }
            let mut outs: Vec<Option<usize>> = Vec::with_capacity(node.outputs.len());
            for name in &node.outputs {
                if name.is_empty() {
                    outs.push(None);
                    continue;
                }
                ensure!(
                    !map.contains_key(name),
                    "ONNX model: value '{name}' is produced twice"
                );
                map.insert(name.clone(), Operand::Run(slots));
                outs.push(Some(slots));
                slots += 1;
            }
            if !node.domain.is_empty() && node.domain != "ai.onnx" {
                bail!(
                    "ONNX node '{}' ({}) is from unsupported domain {:?}",
                    node.name,
                    node.op,
                    node.domain
                );
            }
            let a = AttrLookup(node);
            let op = match node.op.as_str() {
                "Add" => Op::Binary {
                    kind: BinOp::Add,
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "Sub" => Op::Binary {
                    kind: BinOp::Sub,
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "Mul" => Op::Binary {
                    kind: BinOp::Mul,
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "Div" => Op::Binary {
                    kind: BinOp::Div,
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "Pow" => Op::Binary {
                    kind: BinOp::Pow,
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "And" | "Or" => Op::Logical {
                    is_and: node.op == "And",
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" | "Equal" => Op::Compare {
                    kind: match node.op.as_str() {
                        "Greater" => CmpOp::Greater,
                        "GreaterOrEqual" => CmpOp::GreaterOrEqual,
                        "Less" => CmpOp::Less,
                        "LessOrEqual" => CmpOp::LessOrEqual,
                        _ => CmpOp::Equal,
                    },
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "Log" | "Exp" | "Sqrt" | "Reciprocal" | "Neg" | "Abs" | "Erf" | "Sigmoid"
                | "Not" => Op::Unary {
                    kind: match node.op.as_str() {
                        "Log" => UnOp::Log,
                        "Exp" => UnOp::Exp,
                        "Sqrt" => UnOp::Sqrt,
                        "Reciprocal" => UnOp::Reciprocal,
                        "Neg" => UnOp::Neg,
                        "Abs" => UnOp::Abs,
                        "Erf" => UnOp::Erf,
                        "Sigmoid" => UnOp::Sigmoid,
                        _ => UnOp::Not,
                    },
                    a: req(&ins, 0, node)?,
                    out: one(&outs, node)?,
                },
                "Where" => Op::Where {
                    cond: req(&ins, 0, node)?,
                    x: req(&ins, 1, node)?,
                    y: req(&ins, 2, node)?,
                    out: one(&outs, node)?,
                },
                "Cast" => {
                    let to = match a.int("to").unwrap_or(1) {
                        1 => DType::F32,
                        7 => DType::I64,
                        9 => DType::Bool,
                        other => bail!(
                            "ONNX node '{}': Cast to type {other} is not supported",
                            node.name
                        ),
                    };
                    Op::Cast {
                        a: req(&ins, 0, node)?,
                        to,
                        out: one(&outs, node)?,
                    }
                }
                "Clip" => {
                    let min = ins
                        .get(1)
                        .copied()
                        .flatten()
                        .or_else(|| a.float("min").map(|v| float_const(&mut consts, v)));
                    let max = ins
                        .get(2)
                        .copied()
                        .flatten()
                        .or_else(|| a.float("max").map(|v| float_const(&mut consts, v)));
                    Op::Clip {
                        data: req(&ins, 0, node)?,
                        min,
                        max,
                        out: one(&outs, node)?,
                    }
                }
                "Reshape" => Op::Reshape {
                    data: req(&ins, 0, node)?,
                    shape: req(&ins, 1, node)?,
                    allowzero: a.int("allowzero").unwrap_or(0) != 0,
                    out: one(&outs, node)?,
                },
                "Transpose" => Op::Transpose {
                    data: req(&ins, 0, node)?,
                    perm: a.ints("perm"),
                    out: one(&outs, node)?,
                },
                "Slice" => Op::Slice {
                    data: req(&ins, 0, node)?,
                    starts: req(&ins, 1, node)?,
                    ends: req(&ins, 2, node)?,
                    axes: ins.get(3).copied().flatten(),
                    steps: ins.get(4).copied().flatten(),
                    out: one(&outs, node)?,
                },
                "Concat" => Op::Concat {
                    inputs: ins
                        .iter()
                        .map(|o| {
                            o.ok_or_else(|| {
                                anyhow!("ONNX node '{}' (Concat) has an empty input", node.name)
                            })
                        })
                        .collect::<Result<_>>()?,
                    axis: a.int("axis").unwrap_or(0),
                    out: one(&outs, node)?,
                },
                "Unsqueeze" => {
                    let axes = match ins.get(1).copied().flatten() {
                        Some(op) => op,
                        None => {
                            let values = a.ints("axes").ok_or_else(|| {
                                anyhow!("ONNX node '{}' (Unsqueeze) is missing its axes", node.name)
                            })?;
                            ints_const(&mut consts, values)
                        }
                    };
                    Op::Unsqueeze {
                        data: req(&ins, 0, node)?,
                        axes,
                        out: one(&outs, node)?,
                    }
                }
                "Squeeze" => {
                    let axes = match ins.get(1).copied().flatten() {
                        Some(op) => Some(op),
                        None => a.ints("axes").map(|v| ints_const(&mut consts, v)),
                    };
                    Op::Squeeze {
                        data: req(&ins, 0, node)?,
                        axes,
                        out: one(&outs, node)?,
                    }
                }
                "Split" => {
                    let split = match ins.get(1).copied().flatten() {
                        Some(op) => Some(op),
                        None => a.ints("split").map(|v| ints_const(&mut consts, v)),
                    };
                    Op::Split {
                        data: req(&ins, 0, node)?,
                        split,
                        axis: a.int("axis").unwrap_or(0),
                        out: all(&outs, node)?,
                    }
                }
                "Gather" => {
                    ensure!(
                        a.int("batch_dims").unwrap_or(0) == 0,
                        "ONNX node '{}' (Gather): batch_dims is not supported",
                        node.name
                    );
                    Op::Gather {
                        data: req(&ins, 0, node)?,
                        indices: req(&ins, 1, node)?,
                        axis: a.int("axis").unwrap_or(0),
                        out: one(&outs, node)?,
                    }
                }
                "Expand" => Op::Expand {
                    data: req(&ins, 0, node)?,
                    shape: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "ReduceSum" | "ReduceMean" | "ReduceMax" => {
                    let axes = match ins.get(1).copied().flatten() {
                        Some(op) => Some(op),
                        None => a.ints("axes").map(|v| ints_const(&mut consts, v)),
                    };
                    Op::Reduce {
                        kind: match node.op.as_str() {
                            "ReduceSum" => ReduceKind::Sum,
                            "ReduceMean" => ReduceKind::Mean,
                            _ => ReduceKind::Max,
                        },
                        data: req(&ins, 0, node)?,
                        axes,
                        keepdims: a.int("keepdims").unwrap_or(1) != 0,
                        noop_with_empty_axes: a.int("noop_with_empty_axes").unwrap_or(0) != 0,
                        out: one(&outs, node)?,
                    }
                }
                "MatMul" => Op::MatMul {
                    a: req(&ins, 0, node)?,
                    b: req(&ins, 1, node)?,
                    out: one(&outs, node)?,
                },
                "Gemm" => {
                    let trans_a = a.int("transA").unwrap_or(0) != 0;
                    let mut trans_b = a.int("transB").unwrap_or(0) != 0;
                    let b = req(&ins, 1, node)?;
                    // A transposed weight is read strided on every step; fold it into a
                    // [K, N] constant once, when this Gemm is its only consumer.
                    if trans_b
                        && uses.get(node.inputs[1].as_str()).copied().unwrap_or(0) == 1
                        && let Operand::Const(i) = b
                        && fold_gemm_weight(&mut consts, i)
                    {
                        trans_b = false;
                    }
                    Op::Gemm {
                        a: req(&ins, 0, node)?,
                        b,
                        c: ins.get(2).copied().flatten(),
                        out: one(&outs, node)?,
                        alpha: a.float("alpha").unwrap_or(1.0),
                        beta: a.float("beta").unwrap_or(1.0),
                        trans_a,
                        trans_b,
                    }
                }
                "Conv" => {
                    if let Some(auto_pad) = a.string("auto_pad")
                        && auto_pad != "NOTSET"
                    {
                        bail!(
                            "ONNX node '{}' (Conv): auto_pad '{auto_pad}' is not supported; \
                             explicit pads are required",
                            node.name
                        );
                    }
                    let pads = a.ints("pads").unwrap_or_else(|| vec![0, 0]);
                    let strides = a.ints("strides").unwrap_or_else(|| vec![1]);
                    let dilations = a.ints("dilations").unwrap_or_else(|| vec![1]);
                    ensure!(
                        pads.len() == 2 && strides.len() == 1 && dilations.len() == 1,
                        "ONNX node '{}' (Conv): a 1-D convolution is expected",
                        node.name
                    );
                    ensure!(
                        pads.iter().all(|&p| p >= 0),
                        "ONNX node '{}' (Conv): pads must be non-negative, got {pads:?}",
                        node.name
                    );
                    ensure!(
                        strides[0] >= 1 && dilations[0] >= 1,
                        "ONNX node '{}' (Conv): strides and dilations must be positive",
                        node.name
                    );
                    let pads = [
                        usize::try_from(pads[0]).map_err(|_| anyhow!("Conv pads are too large"))?,
                        usize::try_from(pads[1]).map_err(|_| anyhow!("Conv pads are too large"))?,
                    ];
                    let stride = usize::try_from(strides[0])
                        .map_err(|_| anyhow!("Conv stride is too large"))?;
                    let dilation = usize::try_from(dilations[0])
                        .map_err(|_| anyhow!("Conv dilation is too large"))?;
                    let group = a.int("group").unwrap_or(1);
                    ensure!(
                        group >= 1,
                        "ONNX node '{}' (Conv): group {group}",
                        node.name
                    );
                    let group =
                        usize::try_from(group).map_err(|_| anyhow!("Conv group is too large"))?;
                    Op::Conv {
                        x: req(&ins, 0, node)?,
                        w: req(&ins, 1, node)?,
                        b: ins.get(2).copied().flatten(),
                        out: one(&outs, node)?,
                        group,
                        pads,
                        stride,
                        dilation,
                    }
                }
                "DynamicQuantizeLinear" => {
                    let three = all(&outs, node)?;
                    ensure!(
                        three.len() == 3,
                        "ONNX node '{}' (DynamicQuantizeLinear) has {} outputs, expected 3",
                        node.name,
                        three.len()
                    );
                    Op::DynamicQuantizeLinear {
                        x: req(&ins, 0, node)?,
                        y: three[0],
                        scale: three[1],
                        zp: three[2],
                    }
                }
                "MatMulInteger" => {
                    let b = req(&ins, 1, node)?;
                    let mut b_zp = ins.get(3).copied().flatten();
                    // Fold a constant quantized weight and its zero point into a centered
                    // int32 constant once, when this node is the weight's only consumer.
                    if uses.get(node.inputs[1].as_str()).copied().unwrap_or(0) == 1
                        && let Operand::Const(i) = b
                        && let Some(Operand::Const(z)) = b_zp
                        && fold_integer_weight(&mut consts, i, z)
                    {
                        b_zp = None;
                    }
                    Op::MatMulInteger {
                        a: req(&ins, 0, node)?,
                        b,
                        a_zp: ins.get(2).copied().flatten(),
                        b_zp,
                        out: one(&outs, node)?,
                    }
                }
                "Identity" => Op::Identity {
                    a: req(&ins, 0, node)?,
                    out: one(&outs, node)?,
                },
                other => bail!(
                    "ONNX operator '{other}' (node '{}') is not supported: fswtch-rs-turn runs the \
                     isocue-turn-adapt step graph (model_fp32.onnx or model_int8.onnx)",
                    node.name
                ),
            };
            ops.push(op);
        }

        let mut outputs = Vec::with_capacity(g.outputs.len());
        for vi in &g.outputs {
            let slot = match map.get(&vi.name) {
                Some(Operand::Run(i)) => *i,
                _ => bail!(
                    "ONNX model: output '{}' is not produced by the graph",
                    vi.name
                ),
            };
            outputs.push(slot);
        }
        let input_shapes = g.inputs.iter().map(static_shape).collect::<Result<_>>()?;
        Ok(Program {
            consts,
            ops,
            inputs,
            outputs,
            input_shapes,
            slots,
        })
    }

    pub fn new_scratch(&self) -> Scratch {
        Scratch::new(self.slots)
    }

    /// One step: `inputs` in the graph's input order (the pcm hop, then the state tensors);
    /// returns the graph's outputs in order (the probabilities, then the next state).
    pub fn run(&self, scratch: &mut Scratch, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        let result = self.run_step(scratch, inputs);
        // Intermediate activations are dead once the step ends (or fails): drop them now so
        // an idle stream keeps only its state tensors, not the last step's whole value table.
        scratch.slots.fill(None);
        result
    }

    fn run_step(&self, scratch: &mut Scratch, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        ensure!(
            inputs.len() == self.inputs.len(),
            "turn model: {} inputs expected, got {}",
            self.inputs.len(),
            inputs.len()
        );
        for (i, (t, want)) in inputs.iter().zip(&self.input_shapes).enumerate() {
            ensure!(
                &t.shape == want,
                "turn model: input {i} has shape {:?}, expected {want:?}",
                t.shape
            );
        }
        for (&slot, t) in self.inputs.iter().zip(inputs) {
            scratch.slots[slot] = Some(t);
        }
        let mut results = Vec::with_capacity(4);
        for op in &self.ops {
            op.run(&self.consts, &mut scratch.slots, &mut results)?;
        }
        let mut outs = Vec::with_capacity(self.outputs.len());
        for &slot in &self.outputs {
            let t = scratch.slots[slot]
                .take()
                .ok_or_else(|| anyhow!("turn model: an output was not computed"))?;
            outs.push(t);
        }
        Ok(outs)
    }
}

/// Replaces a constant weight `[N, K]` with its transpose `[K, N]` in place, for a Gemm
/// whose `transB` would otherwise read the weight strided on every step. Returns false when
/// the weight is not a 2-D float tensor, leaving the generic path in charge.
fn fold_gemm_weight(consts: &mut [Tensor], i: usize) -> bool {
    let Some(t) = consts.get_mut(i) else {
        return false;
    };
    if t.shape.len() != 2 {
        return false;
    }
    let (n, k) = (t.shape[0], t.shape[1]);
    let Ok(src) = t.as_f32().map(<[f32]>::to_vec) else {
        return false;
    };
    let mut out = vec![0.0f32; k * n];
    for r in 0..n {
        for c in 0..k {
            out[c * n + r] = src[r * k + c];
        }
    }
    *t = Tensor::f32s(vec![k, n], out);
    true
}

/// Folds a quantized weight `[K, N]` and its zero point into a centered int32 constant
/// `b - b_zero_point` (replacing the weight in place), so a MatMulInteger step reads the
/// weight without converting or centering it. Returns false and leaves everything untouched
/// when the weight is not a 2-D int8/uint8 tensor with a usable zero point.
fn fold_integer_weight(consts: &mut [Tensor], b: usize, zp: usize) -> bool {
    let out = {
        let (Some(tb), Some(tz)) = (consts.get(b), consts.get(zp)) else {
            return false;
        };
        if tb.shape.len() != 2 {
            return false;
        }
        let (k, n) = (tb.shape[0], tb.shape[1]);
        let Ok(zv) = crate::ops::as_i32_vec(tz) else {
            return false;
        };
        if zv.len() != 1 && zv.len() != n {
            return false;
        }
        let z = |c: usize| -> i32 { if zv.len() == 1 { zv[0] } else { zv[c] } };
        let mut out = Vec::with_capacity(k * n);
        match &tb.data {
            Data::I8(v) => {
                for r in 0..k {
                    for (c, &x) in v[r * n..(r + 1) * n].iter().enumerate() {
                        out.push(i32::from(x) - z(c));
                    }
                }
            }
            Data::U8(v) => {
                for r in 0..k {
                    for (c, &x) in v[r * n..(r + 1) * n].iter().enumerate() {
                        out.push(i32::from(x) - z(c));
                    }
                }
            }
            _ => return false,
        }
        out
    };
    let shape = consts[b].shape.clone();
    consts[b] = Tensor::new(shape, Data::i32(out));
    true
}

fn arg<'a>(consts: &'a [Tensor], slots: &'a [Option<Tensor>], op: Operand) -> Result<&'a Tensor> {
    match op {
        Operand::Const(i) => consts
            .get(i)
            .ok_or_else(|| anyhow!("turn model: bad weight index {i}")),
        Operand::Run(i) => slots
            .get(i)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| anyhow!("turn model: value in slot {i} was never computed")),
    }
}

fn opt<'a>(
    consts: &'a [Tensor],
    slots: &'a [Option<Tensor>],
    op: Option<Operand>,
) -> Result<Option<&'a Tensor>> {
    op.map(|o| arg(consts, slots, o)).transpose()
}

impl Op {
    fn run(
        &self,
        consts: &[Tensor],
        slots: &mut [Option<Tensor>],
        results: &mut Vec<(usize, Tensor)>,
    ) -> Result<()> {
        match self {
            Op::Binary { kind, a, b, out } => {
                results.push((
                    *out,
                    ops::binary(arg(consts, slots, *a)?, arg(consts, slots, *b)?, *kind)?,
                ));
            }
            Op::Logical { is_and, a, b, out } => {
                results.push((
                    *out,
                    ops::logical(arg(consts, slots, *a)?, arg(consts, slots, *b)?, *is_and)?,
                ));
            }
            Op::Compare { kind, a, b, out } => {
                results.push((
                    *out,
                    ops::compare(arg(consts, slots, *a)?, arg(consts, slots, *b)?, *kind)?,
                ));
            }
            Op::Unary { kind, a, out } => {
                results.push((*out, ops::unary(arg(consts, slots, *a)?, *kind)?));
            }
            Op::Where { cond, x, y, out } => {
                results.push((
                    *out,
                    ops::where_op(
                        arg(consts, slots, *cond)?,
                        arg(consts, slots, *x)?,
                        arg(consts, slots, *y)?,
                    )?,
                ));
            }
            Op::Cast { a, to, out } => {
                results.push((*out, ops::cast(arg(consts, slots, *a)?, *to)?));
            }
            Op::Clip {
                data,
                min,
                max,
                out,
            } => {
                let lo = opt(consts, slots, *min)?;
                let hi = opt(consts, slots, *max)?;
                results.push((*out, ops::clip(arg(consts, slots, *data)?, lo, hi)?));
            }
            Op::Reshape {
                data,
                shape,
                allowzero,
                out,
            } => {
                let dims = arg(consts, slots, *shape)?.as_i64s()?;
                results.push((
                    *out,
                    ops::reshape(arg(consts, slots, *data)?, dims.as_ref(), *allowzero)?,
                ));
            }
            Op::Transpose { data, perm, out } => {
                results.push((
                    *out,
                    ops::transpose(arg(consts, slots, *data)?, perm.as_deref())?,
                ));
            }
            Op::Slice {
                data,
                starts,
                ends,
                axes,
                steps,
                out,
            } => {
                let starts = arg(consts, slots, *starts)?.as_i64s()?;
                let ends = arg(consts, slots, *ends)?.as_i64s()?;
                let axes = opt(consts, slots, *axes)?
                    .map(|t| t.as_i64s())
                    .transpose()?;
                let steps = opt(consts, slots, *steps)?
                    .map(|t| t.as_i64s())
                    .transpose()?;
                results.push((
                    *out,
                    ops::slice(
                        arg(consts, slots, *data)?,
                        starts.as_ref(),
                        ends.as_ref(),
                        axes.as_deref(),
                        steps.as_deref(),
                    )?,
                ));
            }
            Op::Concat { inputs, axis, out } => {
                let parts = inputs
                    .iter()
                    .map(|o| arg(consts, slots, *o))
                    .collect::<Result<Vec<_>>>()?;
                results.push((*out, ops::concat(&parts, *axis)?));
            }
            Op::Unsqueeze { data, axes, out } => {
                let axes = arg(consts, slots, *axes)?.as_i64s()?;
                results.push((
                    *out,
                    ops::unsqueeze(arg(consts, slots, *data)?, axes.as_ref())?,
                ));
            }
            Op::Squeeze { data, axes, out } => {
                let axes = match opt(consts, slots, *axes)? {
                    Some(t) => Some(t.as_i64s()?),
                    None => None,
                };
                results.push((
                    *out,
                    ops::squeeze(arg(consts, slots, *data)?, axes.as_deref())?,
                ));
            }
            Op::Split {
                data,
                split,
                axis,
                out,
            } => {
                let sizes = match opt(consts, slots, *split)? {
                    Some(t) => Some(t.as_i64s()?),
                    None => None,
                };
                let parts = ops::split(
                    arg(consts, slots, *data)?,
                    *axis,
                    sizes.as_deref(),
                    out.len(),
                )?;
                for (slot, t) in out.iter().copied().zip(parts) {
                    results.push((slot, t));
                }
            }
            Op::Gather {
                data,
                indices,
                axis,
                out,
            } => {
                results.push((
                    *out,
                    ops::gather(
                        arg(consts, slots, *data)?,
                        arg(consts, slots, *indices)?,
                        *axis,
                    )?,
                ));
            }
            Op::Expand { data, shape, out } => {
                let shape = arg(consts, slots, *shape)?.as_i64s()?;
                let dims: Vec<usize> = shape
                    .iter()
                    .map(|&d| {
                        usize::try_from(d).map_err(|_| anyhow!("Expand: negative shape dimension"))
                    })
                    .collect::<Result<_>>()?;
                results.push((*out, ops::expand(arg(consts, slots, *data)?, &dims)?));
            }
            Op::Reduce {
                kind,
                data,
                axes,
                keepdims,
                noop_with_empty_axes,
                out,
            } => {
                let axes_cow = match opt(consts, slots, *axes)? {
                    Some(t) => Some(t.as_i64s()?),
                    None => None,
                };
                let axes: &[i64] = axes_cow.as_deref().unwrap_or(&[]);
                let t = arg(consts, slots, *data)?;
                let result = if axes.is_empty() && *noop_with_empty_axes {
                    t.clone()
                } else {
                    ops::reduce(t, *kind, axes, *keepdims)?
                };
                results.push((*out, result));
            }
            Op::MatMul { a, b, out } => {
                results.push((
                    *out,
                    ops::matmul(arg(consts, slots, *a)?, arg(consts, slots, *b)?)?,
                ));
            }
            Op::Gemm {
                a,
                b,
                c,
                out,
                alpha,
                beta,
                trans_a,
                trans_b,
            } => {
                results.push((
                    *out,
                    ops::gemm(
                        arg(consts, slots, *a)?,
                        arg(consts, slots, *b)?,
                        opt(consts, slots, *c)?,
                        *alpha,
                        *beta,
                        *trans_a,
                        *trans_b,
                    )?,
                ));
            }
            Op::Conv {
                x,
                w,
                b,
                out,
                group,
                pads,
                stride,
                dilation,
            } => {
                results.push((
                    *out,
                    ops::conv1d(
                        arg(consts, slots, *x)?,
                        arg(consts, slots, *w)?,
                        opt(consts, slots, *b)?,
                        *group,
                        *pads,
                        *stride,
                        *dilation,
                    )?,
                ));
            }
            Op::DynamicQuantizeLinear { x, y, scale, zp } => {
                let (q, s, z) = ops::dynamic_quantize_linear(arg(consts, slots, *x)?)?;
                results.push((*y, q));
                results.push((*scale, s));
                results.push((*zp, z));
            }
            Op::MatMulInteger {
                a,
                b,
                a_zp,
                b_zp,
                out,
            } => {
                results.push((
                    *out,
                    ops::matmul_integer(
                        arg(consts, slots, *a)?,
                        arg(consts, slots, *b)?,
                        opt(consts, slots, *a_zp)?,
                        opt(consts, slots, *b_zp)?,
                    )?,
                ));
            }
            Op::Identity { a, out } => {
                results.push((*out, arg(consts, slots, *a)?.clone()));
            }
        }
        for (slot, t) in results.drain(..) {
            slots[slot] = Some(t);
        }
        Ok(())
    }
}
