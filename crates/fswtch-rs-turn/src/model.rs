//! The `isocue-turn-adapt` step graph: the model contract checked once at load, then one
//! 10 ms step per call.
//!
//! The contract is the one the exporter writes into the ONNX metadata and the Isocue SDK
//! checks: input `pcm` `[1, 320]` is 10 ms of 16 kHz float32 PCM interleaved like a stereo
//! stream (left the user, right the partner), each state tensor comes in as it went out
//! (`<name>` → `<name>_out`, zero at the start), and `probs` `[1, 4]` holds `take_floor`,
//! `floor_elsewhere`, `user_speech`, `partner_speech` in that order.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::onnx;
use crate::program::{Program, Scratch};
use crate::tensor::Tensor;
use crate::turn::{HEADS, PCM_SAMPLES, SAMPLE_RATE, STEP_US};

/// The graph's producer id, from the model metadata.
pub const PRODUCER_ID: &str = "conv.dyad_turn_adapt.v1";

/// Upper bound on the state tensors' element count, each and in all: a malformed model must
/// not be able to make `TurnAdapt::new` allocate an absurd tensor or panic on capacity
/// overflow. The released models hold ~18k elements in all.
const MAX_STATE_ELEMENTS: usize = 1 << 24;

/// Metadata the file must carry (key, value) — the same checks the Python SDK makes.
fn contract() -> [(&'static str, String); 7] {
    [
        ("isocue.producer_id", PRODUCER_ID.to_string()),
        ("isocue.channels", "user,partner".to_string()),
        ("isocue.sample_rate", SAMPLE_RATE.to_string()),
        ("isocue.hop_samples", PCM_SAMPLES.to_string()),
        ("isocue.step_us", STEP_US.to_string()),
        ("isocue.lookahead_us", "0".to_string()),
        ("isocue.outputs", HEADS.join(",")),
    ]
}

/// A loaded `isocue-turn-adapt` model (`model_fp32.onnx` or `model_int8.onnx`).
///
/// Immutable and `Send + Sync`: load it once into an `Arc` and run any number of streams over
/// it with [`crate::TurnAdapt`]. Each stream owns its own state tensors.
pub struct TurnAdaptModel {
    program: Program,
    state_names: Vec<String>,
    state_shapes: Vec<Vec<usize>>,
    quantized: bool,
}

impl std::fmt::Debug for TurnAdaptModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnAdaptModel")
            .field("producer", &PRODUCER_ID)
            .field("quantized", &self.quantized)
            .field("states", &self.state_names)
            .finish()
    }
}

impl TurnAdaptModel {
    /// Loads the model from `path`: an `.onnx` file, or a directory holding
    /// `model_fp32.onnx` (preferred) or `model_int8.onnx`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<TurnAdaptModel> {
        let path = path.as_ref();
        let file = if path.is_dir() {
            let fp32 = path.join("model_fp32.onnx");
            if fp32.is_file() {
                fp32
            } else {
                path.join("model_int8.onnx")
            }
        } else {
            path.to_path_buf()
        };
        let bytes = std::fs::read(&file)
            .with_context(|| format!("read turn-taking model {}", file.display()))?;
        Self::from_onnx_bytes(&bytes)
            .with_context(|| format!("turn-taking model {}", file.display()))
    }

    /// Parses the model straight from its ONNX bytes (no ONNX Runtime, no ML crate).
    pub fn from_onnx_bytes(bytes: &[u8]) -> Result<TurnAdaptModel> {
        let g = onnx::Graph::parse(bytes).map_err(|e| anyhow!("isocue-turn-adapt ONNX: {e}"))?;
        for (key, want) in contract() {
            let got = g.metadata.get(key).map(String::as_str);
            ensure!(
                got == Some(want.as_str()),
                "not an isocue-turn-adapt step graph: metadata '{key}' must be {want:?}, got {got:?}"
            );
        }
        let state_meta = g.metadata.get("isocue.state").ok_or_else(|| {
            anyhow!("not an isocue-turn-adapt step graph: metadata 'isocue.state' is missing")
        })?;
        let state_names: Vec<String> = state_meta.split(',').map(str::to_string).collect();
        ensure!(
            !state_names.is_empty() && state_names.iter().all(|s| !s.is_empty()),
            "isocue.state names no state tensor: {state_meta:?}"
        );
        for (i, a) in state_names.iter().enumerate() {
            ensure!(
                !state_names[..i].contains(a),
                "isocue.state lists '{a}' twice"
            );
        }

        // Graph I/O: pcm, then one input per state; probs, then one output per state.
        let mut want_in = vec!["pcm".to_string()];
        want_in.extend(state_names.iter().cloned());
        let mut want_out = vec!["probs".to_string()];
        want_out.extend(state_names.iter().map(|s| format!("{s}_out")));
        let have_in: Vec<&str> = g.inputs.iter().map(|v| v.name.as_str()).collect();
        let have_out: Vec<&str> = g.outputs.iter().map(|v| v.name.as_str()).collect();
        ensure!(
            have_in == want_in.iter().map(String::as_str).collect::<Vec<_>>(),
            "unexpected graph inputs {have_in:?}, expected {want_in:?}"
        );
        ensure!(
            have_out == want_out.iter().map(String::as_str).collect::<Vec<_>>(),
            "unexpected graph outputs {have_out:?}, expected {want_out:?}"
        );

        let pcm = &g.inputs[0];
        ensure!(
            pcm.elem_type == 1 && pcm.dims == [1, PCM_SAMPLES as i64],
            "input 'pcm' must be float32 [1, {PCM_SAMPLES}], got type {} {:?}",
            pcm.elem_type,
            pcm.dims
        );
        let probs = &g.outputs[0];
        ensure!(
            probs.elem_type == 1 && probs.dims == [1, HEADS.len() as i64],
            "output 'probs' must be float32 [1, {}], got type {} {:?}",
            HEADS.len(),
            probs.elem_type,
            probs.dims
        );
        let mut state_shapes = Vec::with_capacity(state_names.len());
        let mut state_elems = 0usize;
        for (i, name) in state_names.iter().enumerate() {
            let input = &g.inputs[i + 1];
            let output = &g.outputs[i + 1];
            ensure!(
                input.elem_type == 1 && output.elem_type == 1,
                "state '{name}' must be float32, got type {} in / {} out",
                input.elem_type,
                output.elem_type
            );
            ensure!(
                input.dims == output.dims && input.dims.iter().all(|&d| d > 0),
                "state '{name}' must have one static shape of its own, got {:?} in / {:?} out",
                input.dims,
                output.dims
            );
            let dims: Vec<usize> = input
                .dims
                .iter()
                .map(|&d| {
                    usize::try_from(d)
                        .map_err(|_| anyhow!("state '{name}' has a negative dimension {d}"))
                })
                .collect::<Result<_>>()?;
            let numel = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| anyhow!("state '{name}' shape {:?} is too large", input.dims))?;
            ensure!(
                numel <= MAX_STATE_ELEMENTS,
                "state '{name}' has {numel} elements, more than the {MAX_STATE_ELEMENTS} allowed"
            );
            state_elems = state_elems
                .checked_add(numel)
                .filter(|&total| total <= MAX_STATE_ELEMENTS)
                .ok_or_else(|| {
                    anyhow!(
                        "the state tensors hold more than the {MAX_STATE_ELEMENTS} elements allowed in all"
                    )
                })?;
            state_shapes.push(dims);
        }

        let quantized = g.nodes.iter().any(|n| n.op == "MatMulInteger");
        let program = Program::compile(&g).context("isocue-turn-adapt graph")?;
        Ok(TurnAdaptModel {
            program,
            state_names,
            state_shapes,
            quantized,
        })
    }

    /// The state tensors' names, in graph order (the metadata's `isocue.state` list).
    pub fn state_names(&self) -> &[String] {
        &self.state_names
    }

    /// The state tensors' shapes, in graph order.
    pub fn state_shapes(&self) -> &[Vec<usize>] {
        &self.state_shapes
    }

    /// Whether the model is the dynamic-quantized INT8 file (`model_int8.onnx`) rather than
    /// the float32 one (`model_fp32.onnx`).
    pub fn is_quantized(&self) -> bool {
        self.quantized
    }

    pub(crate) fn new_scratch(&self) -> Scratch {
        self.program.new_scratch()
    }

    /// Runs one 10 ms step: `pcm` is the 320 interleaved samples `[user0, partner0, …]`, the
    /// state tensors are updated in place, and the four probabilities are returned in head
    /// order.
    pub(crate) fn step(
        &self,
        scratch: &mut Scratch,
        pcm: &[f32],
        state: &mut Vec<Tensor>,
    ) -> Result<[f32; 4]> {
        ensure!(
            pcm.len() == PCM_SAMPLES,
            "a step reads {PCM_SAMPLES} samples, got {}",
            pcm.len()
        );
        ensure!(
            pcm.iter().all(|v| v.is_finite()),
            "a step read a non-finite audio sample"
        );
        ensure!(
            state.len() == self.state_names.len(),
            "a session holds {} state tensors, got {}",
            self.state_names.len(),
            state.len()
        );
        let mut inputs = Vec::with_capacity(1 + state.len());
        inputs.push(Tensor::f32s(vec![1, PCM_SAMPLES], pcm.to_vec()));
        inputs.append(state);
        let mut outputs = self.program.run(scratch, inputs)?;
        let probs = outputs.remove(0);
        ensure!(
            probs.shape.len() == 2 && probs.shape[0] == 1 && probs.shape[1] == HEADS.len(),
            "the graph returned probs of shape {:?}, expected [1, {}]",
            probs.shape,
            HEADS.len()
        );
        let p = probs.as_f32()?;
        if p.len() != HEADS.len() {
            bail!(
                "the graph returned {} probabilities, expected {}",
                p.len(),
                HEADS.len()
            );
        }
        ensure!(
            p.iter().all(|v| (0.0..=1.0).contains(v)),
            "the graph returned probabilities {p:?}; expected {} values in [0, 1]",
            HEADS.len()
        );
        let mut out = [0.0f32; 4];
        out.copy_from_slice(p);
        ensure!(
            outputs.len() == self.state_shapes.len(),
            "the graph returned {} states, expected {}",
            outputs.len(),
            self.state_shapes.len()
        );
        for ((got, want), name) in outputs
            .iter()
            .zip(&self.state_shapes)
            .zip(&self.state_names)
        {
            ensure!(
                &got.shape == want,
                "the graph returned a state '{name}' of shape {:?}, expected {want:?}",
                got.shape
            );
            ensure!(
                got.as_f32()?.iter().all(|v| v.is_finite()),
                "the graph returned a non-finite state '{name}'"
            );
        }
        *state = outputs;
        Ok(out)
    }
}
