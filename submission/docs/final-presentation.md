# Gated DeltaNet Kernel Challenge — final presentation

## Objective and result

Accelerate Qwen3.5-0.8B while preserving every layer and returning its vocabulary logits.
The implementation uses original Triton kernels, an fp16 CUDA execution path and optional
weight-only int8 copies for single-vector projections. All code lives under `submission/`;
the organizer's benchmark is unchanged.

On the private Tesla T4 Kaggle run of `python evaluate.py submission` (development set,
1,712 positions): tie-aware top-1 **0.9994**, strict **0.9761**, mean KL **5.02e-4**,
one top-1 mismatch. Correctness **PASS** (limits: top-1 ≥0.98, KL ≤1e-2). End-to-end
**7.08× geometric mean** in run 39 (table below) and **7.01×** on the identical-source
repeat in run 40. The previous implementation measured 6.11×.

| Scenario | Baseline (ms) | Submission (ms) | Speedup |
|---|---:|---:|---:|
| prefill B=1, T=4096 | 3037.24 | 424.97 | 7.07× |
| prefill B=8, T=512 | 2672.33 | 358.98 | 7.51× |
| decode B=1, context 512 | 40.36 | 5.44 | 7.40× |
| decode B=32, context 256 | 102.15 | 15.87 | 6.38× |

## Why it is fast

1. **Tensor-core execution.** CUDA weights and activations use fp16. GDN state remains
   fp32, as does convolution accumulation. Convolution state is copied in the input dtype.
2. **Fewer projection passes.** Concatenate GDN `qkv+z+b+a`, attention `q+k+v` and MLP
   `gate+up`. Kernels read strided views directly. Precompute the RoPE tables and write
   rotated keys into their cache slices.
3. **Fused data movement.** Triton helpers fuse residual addition plus zero-centred
   RMSNorm, q/k normalization plus partial RoPE, SiLU-multiply, packed GDN output gating
   and attention gating. Only the last position runs the final norm before logits.
4. **Protected GDN scan.** GDN prefill solves 16-token WY systems with a fp32-accumulated
   doubling inverse, then runs four value tiles per head. Each tile splits its state into
   two key fragments, reducing the spills measured with one `[128,32]` fragment. Each
   tensor-core dot still accumulates in fp32. Step size, tile width and warps are specialized
   to the model; small or non-128 inputs use the fused recurrent fallback.
5. **Attention selection.** Prefill expands K/V across query groups and uses causal PyTorch
   SDPA. On this T4 that selects the CUTLASS memory-efficient backend. Decode groups queries
   by KV head, avoiding K/V expansion. Both paths are timed against the reference kernels
   and exercised on multi-head cases.
6. **Single-vector compression.** Vocabulary and MLP gate/up weights also have int8 copies
   quantized in groups of 32 with symmetric fp32 scales. An eight-warp Triton
   kernel reads one fp16 input vector, accumulates int8 products in fp32, applies scales
   and returns fp16. Batched calls retain fp16 GEMMs. This reduces single-token decode
   b1 by 27.6% relative to the prior run; the tradeoff is one additional dev mismatch.
7. **Captured decode.** Persistent caches and per-step CUDA graphs remove launch gaps for
   repeated `(batch, max_len, prompt_len)` configurations. New token IDs and refreshed
   state remain observable to every replay; changed RoPE capacity invalidates graphs.

## Correctness and validation

`python -m unittest discover -s submission -p 'test_*.py'`: 21 tests total; 17 CUDA/Triton
tests passed on T4 and four pass on CPU without CUDA/Triton. The suite covers CPU reference
fallbacks, recurrence equivalence, expanded attention, grouped int8 matvecs (zero rows,
scale application, batched fallback), fp16 residual rounding, cache-slice rotation and all
five optimized kernels against fp32 reference outputs and contract tolerances.

`python submission/rigorous_test.py` on the same private T4 run: **0 failures**, 1,961 compared
positions, tie-aware top-1 **0.99898**, strict **0.98215**, mean KL **5.98e-4**. It checks
boundary/odd shapes, input mutation, strided views, dense decay, batches 1–64, prompts
1–4096, 128 captured decode steps plus 11 eager steps, graph reuse with new tokens, and
RoPE-table growth invalidation. Dedicated single-vector cases add 1,280 positions:
top-1 0.9992, mean KL 6.63e-4, including a 256-step continuation.

The official full run passed every kernel check (10/11/10/11/16 cases for conv prefill,
conv decode, GDN prefill, GDN decode and gated RMSNorm) and the end-to-end test. The full
kernel evaluation reports conv prefill 26.32×, conv decode 6.21×, GDN prefill 3.32×, GDN
decode 5.39× and gated RMSNorm 8.76×, each the geometric mean across its benchmark shapes.

## Limits and provenance

The hidden test set and final scoring GPU are unavailable here. One mismatch in 1,712
positions is within the published threshold but quantization has a measurable accuracy
cost; fp16 activations also require checking on the final hardware. Int8 copies add about
462 MiB; GDN workspaces are proportional to padded token-heads and limited by dispatch.
Logits returned by graph replay are views of a reusable buffer and graphs cover up to
128 repeated steps per key.

All kernels, fusions, graph management and quantization code are original. Triton supplies
the kernel language/runtime; PyTorch, cuBLAS and CUTLASS supply GEMMs, SDPA and graph APIs.
The organizer's `Qwen35` and `SlotBackbone` supply model plumbing, and `gdnbench.reference`
is the correctness oracle and CPU fallback. No packages beyond the handout stack are needed.
Reproduce on the evaluation machine with `python evaluate.py submission`; the private GPU
runner embeds the exact reviewed source.
