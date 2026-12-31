---
title: "Turn-taking ONNX runner: exact float erf matters for INT8, and ONNX Runtime's fused INT8 kernels will not match bit-for-bit"
author: "高庆丰"
date: 2026-12-31
branch: master
cost: { minutes: 57, tokens: 527850 }
id: l-879fe0c3
scope: repo
status: active
src: agent
---

## Decided
- `fswtch-rs-turn` executes the isocue-turn-adapt ONNX graph with a generic interpreter of the ~40 ops the graph uses (not a hard-coded architecture), so both released files (`model_fp32.onnx`, `model_int8.onnx`) load from the same code and the metadata contract is checked like the Python SDK does.
- Target accuracy: fp32 model matches ONNX Runtime 1.32 rows to ~3e-7 over 100 steps (float summation order only); int8 model is accepted at ~2e-2, because ORT's default optimizers fuse DynamicQuantizeLinear + MatMulInteger + Cast + Mul into a contrib kernel with different rounding.
- Golden tests are gated on `FSWTCH_RS_TURN_MODEL` (the weights are not vendored); tolerance 2e-6 for fp32, 2e-2 for int8.
- `erf` is evaluated in f64 (Taylor series, |x| <= 4, else ±1) so the f32 GELU input is correctly rounded.
- `fswtch-rs-turn` runs ~0.3 ms per 10 ms step in release on Apple Silicon (fp32 ~310 µs, int8 ~330 µs; ONNX Runtime 1.32 single thread: ~290 µs / ~282 µs), ~30× under the 10 ms budget; load ~2 ms; per-stream state 74 KB. Debug builds are ~20 ms/step, so deployable builds must be `--release`.
- At model load, fold constant weights in place (when the weight has a single consumer): Gemm `transB` weights `[N,K]` → `[K,N]`, and MatMulInteger int8 weights → already-centered int32 (`b - b_zero_point`).
- Dense products run as an outer-product loop: for each row r, for each kk, accumulate `a[r,kk] * B[kk, :]` into the independent output columns (vectorises, no reduction dependency chain).
- `erf` evaluated as a degree-28 Chebyshev series in f64 (Clenshaw) on `x^2 ∈ [0,16]`, `|x| > 4` → ±1; max error ~1e-13, float32 result correctly rounded (0 mismatches over 405k sample points).
- Element-wise fast paths in `binary`/`compare` for the shapes the graph actually broadcasts: scalar operand, keepdims row-scalar (`[2,1,56] * [2,1,1]` → one scalar per contiguous row), trailing-vector period (`[...,56] * [56]`); generic stride walk is the fallback.
- Slice with one axis touched is a run copy; broadcast/gather offsets advance incrementally; `Pow 2.0/0.5` special-cased; unary op dispatch hoisted to a fn pointer.
- Maintainer (2026-12-31): `fswtch-rs-turn` does not do audio decoding (WAV/MP3/bytes) or echo cancellation. AEC belongs to `fswtch-rs-apm` (WebRTC AEC3), decoding to the caller (or `fswtch-rs-vad`'s `audio` helpers). The turn crate accepts float samples per side, optionally resampled/down-mixed by its own `Resampler` / `push_resampled`.
- This is out of scope by design, not a TODO: README "Scope & non-goals" and the crate docs say so explicitly.

## Tried and ruled out
- Abramowitz & Stegun 7.1.26 f32 erf (~1.5e-7 error): enough to flip a dynamic-quantization rounding boundary in the int8 graph (divergence appeared at step 73 vs ORT without optimizations). Replaced by the f64 series.
- Half-away-from-zero rounding in DynamicQuantizeLinear: made the int8 divergence worse (step 48); round-half-to-even matches ORT exactly when fed ORT's own inputs.
- Trying to match ORT's default (optimized) int8 output: with `ORT_DISABLE_ALL` the same model matches our runner to ~3e-4; the remaining 1.4e-2 is ORT's fusion. Left documented ("prefer fp32 for reproducibility").
- `mul_add` in MatMul/Gemm: only moved the fp32 error from 4e-7 to 3e-7; kept, not a fix.
- Only restructuring the MatMulInteger loop (no weight conversion) — int8 stayed ~780 µs; the cost was the per-step `i / k`, `i % n` centering and int8→i32 copy, which the load-time fold removes.
- `mul_add` in MatMul/Gemm alone: fp32 error 4e-7 → 3e-7, no speed change.
- Rewriting Conv1D and MatMulInteger loops alone gave ~0 gain; profile showed the actual hotspots were `for_each_broadcast`, Gemm's reduction loop, the f64 Taylor erf loop, and slice.
- `ORT_DISABLE_ALL` is the right ORT baseline for numerics, but for speed compare against default ORT (one thread).
- Adding a symphonia (or other decoder) dependency to `fswtch-rs-turn` so it could accept encoded bytes — the maintainer said decoding is not this module's job.
- Putting AEC in the turn crate — it is `fswtch-rs-apm`'s concern.

## Watch out
- MatMulInteger weight zero point is a per-column vector (shape [Cout]) for the transposed weight, not a scalar; activation zero point is a scalar.
- The graph concatenates bool masks too, so Concat must be dtype-generic (Elem trait + `Data` variants).
- Gather changes rank (inserts the indices' shape), so it cannot share the Slice index-mapping helper.
- Only FP32 evaluation of the ops is exact-parity; the int8 path quantizes activations at run time and is inherently kernel-order sensitive.

In the code:
- `crates/fswtch-rs-turn/src/ops.rs` (`erf`, `dynamic_quantize_linear`, `matmul_integer`, `concat`/`split`, `gather`)
- `crates/fswtch-rs-turn/src/program.rs` (op dispatch, `DynamicQuantizeLinear` 3 outputs, `MatMulInteger`)
- `crates/fswtch-rs-turn/tests/golden.rs` (GOLDEN_FP32 / GOLDEN_INT8 tables, `FSWTCH_RS_TURN_MODEL`)
- Reference generation: onnxruntime 1.32 CPU, 100 steps of 10 ms, LCG noise 0.3 user (steps 10..50) / 0.25 partner (30..70), input interleaved [1,320]; ORT `GraphOptimizationLevel.ORT_DISABLE_ALL` for the no-fusion comparison.
- Run: `FSWTCH_RS_TURN_MODEL=/path/to/model_fp32.onnx cargo test -p fswtch-rs-turn`
- Folding changes memory: int8 weights become i32 (≈4× weight bytes, ~3 MB); original i8 tensor is replaced in place only when the weight has one consumer, otherwise it is copied.
- Preserve the summation order when restructure loops (bias, then ci outer / kernel tap inner for Conv; kk ascending for Gemm); fp32 golden tolerance is 2e-6 and matched before and after.
- Adding fast paths to a broadcasting op: keep the element order row-major, and gate fast paths on the "big" operand matching the output shape exactly.
- Profile with macOS `sample <pid>` on the release test binary; `cargo test --release --test <bench> --no-run --message-format=json` prints the binary path.

- `crates/fswtch-rs-turn/src/ops.rs`: `gemm`, `matmul_integer`, `centered_rows`/`centered_cols`, `conv1d`, `erf`, `binary`/`row_scalar_inner`/`is_suffix`, `compare`, `slice`, `gather_by_index`, `apply_bin`
- `crates/fswtch-rs-turn/src/program.rs`: `fold_gemm_weight`, `fold_integer_weight`, `uses` count at compile
- `crates/fswtch-rs-turn/src/tensor.rs`: incremental `for_each_broadcast`
- Bench harness (temporary, removed): 3000 steps of alternating `push`, timing per step; ONNX Runtime comparison via Python `onnxruntime` 1.32 CPU, `intra_op_num_threads=1`.
- Do not add decoding dependencies or AEC DSP to `fswtch-rs-turn` when asked to "make it handle WAV/MP3" or "clean the echo": point at `fswtch-rs-apm` / the caller instead.
- The model still expects separated or echo-cancelled tracks (the agent's own voice goes to `partner`), and noisy narrowband phone lines degrade it (tune `TurnPolicyParams`).

- `crates/fswtch-rs-turn/src/lib.rs` ("What it is not"), `crates/fswtch-rs-turn/README.md` ("Scope & non-goals")
