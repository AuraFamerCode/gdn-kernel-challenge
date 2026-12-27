# Gated DeltaNet Kernel Challenge: Technical Report

**Project:** Optimising Qwen3.5-0.8B inference on GPU  
**Submission:** IICPC Winter AI Hackathon 2026, GPU Optimisation Track  
**Code:** `submission/solution.py`  
**Measured on:** private Kaggle Tesla T4 run with the official `evaluate.py submission`

## 1. Problem

Qwen3.5-0.8B has 24 layers: 18 Gated DeltaNet (GDN) linear-attention layers and 6 full-attention layers. A GDN layer keeps a fixed 128 by 128 fp32 state per head instead of a growing KV cache, and is built from five operations that the challenge scores separately: `conv1d_prefill`, `conv1d_decode`, `gdn_prefill`, `gdn_decode` and `gated_rmsnorm`.

The submission has two parts. Part 1 replaces the five PyTorch reference functions with Triton kernels that must stay inside the published error limits; the convolution states must be exact copies. Part 2 replaces the whole backbone: it must match the base model's top-1 token on at least 98% of positions (tie-aware) with mean KL below 1e-2, and is then timed on prefill and decode scenarios against the baseline backbone.

Everything was developed on a CPU-only laptop for fallback and syntax checks, and evaluated on a Tesla T4 through a private Kaggle kernel running the unmodified `evaluate.py` and development test set (1,712 compared positions).

## 2. Part 1: the five kernels

All five are written in Triton. They specialise to the model shapes that matter (head dimension 128, convolution width 4, 16 heads) and keep a generic or reference path for other shapes and for CPU inputs. Accumulation is fp32 unless noted.

| Kernel | Design | Speedup | Cases |
|---|---|---:|---:|
| `conv1d_prefill` | 8×256 tile over (time, channels), fp32 causal taps with fused SiLU; the final time tile copies the exact last-K cache rows, so there is no separate state kernel. Accepts token-strided views. | 26.32× | 10/10 |
| `conv1d_decode` | K=4 kernel with a coalesced `[256,4]` cache read/shift/append and fused SiLU; a generic per-channel kernel remains for K≠4. | 6.21× | 11/11 |
| `gdn_prefill` | 16-token chunked WY/UT form: a prep kernel and a scan kernel (below). Small, non-128 or very large inputs use a fused recurrent fallback. | 3.32× | 10/10 |
| `gdn_decode` | One program per value tile (`BLOCK_V` 64, or 128 for large batches) runs decay, delta update, output and the in-place state store in one pass. | 5.39× | 11/11 |
| `gated_rmsnorm` | Single-row kernel for small inputs; 8-row 2D tile kernel for N ≥ 1024 and D ≤ 256, with fp32 reduction, weight and SiLU gate. | 8.76× | 16/16 |

`gdn_prefill` took the most work. The prep kernel builds the causal decay matrix, the strictly lower-triangular WY system `A = (βk)kᵀ ⊙ decay`, and its inverse by three doubling steps, `(I−A)(I+A²)(I+A⁴)(I+A⁸)`. It also produces the chunk matrices `u`, `w`, the intra-chunk attention and the per-chunk decay scalar. The scan kernel then walks the chunks once, holding the state in registers; each program owns 32 value columns and splits the key dimension into two `[64,32]` fp32 fragments. Both fragments feed the same fp32 accumulator, and every tensor-core dot still accumulates in fp32.

Two concrete problems showed up during testing. Computing the doubling inverse with fp16-rounded tensor-core dots lost too much accuracy on chunks with dense decay, so the inverse dots use fp32 IEEE precision (`input_precision="ieee"`). Separately, keeping a single `[128,32]` fp32 state fragment per program caused register spills; splitting it into two `[64,32]` fragments shortened the live dot operands and removed most of the spill cost. The chunked path is used for D=128, T≥64 and `B·H·T ≤ 400,000`; outside that, the fused sequential Triton kernel keeps results correct without the fp16 workspace.

For `conv1d_decode`, values are moved by exact copy rather than arithmetic, which keeps the state update bit-exact. The 2D `[256,4]` block also removes the strided 2-byte gather pattern of the generic kernel.

## 3. Part 2: the backbone

The custom `Backbone` subclasses `SlotBackbone` and swaps in a `Qwen35` variant with the changes below.

- **fp16 CUDA execution.** Weights and activations are converted once in `__init__` (untimed) to fp16 so the T4 tensor cores are used throughout. The GDN state stays fp32 and the convolution state stays in the input dtype. Logits are returned directly in fp16.
- **Fused projections.** Projections that read the same input are concatenated into a single GEMM: GDN `qkv+z+b+a`, attention `q+k+v`, and MLP `gate+up`. The kernels consume the resulting strided views directly.
- **Fused elementwise work.** Small Triton kernels handle residual add plus the next zero-centred RMSNorm (47 layer pairs), q/k RMSNorm with partial RoPE written straight into the KV cache slice, packed SiLU-multiply, GDN output gated RMSNorm read from the packed projection, and the attention output sigmoid gate. The final RMSNorm only processes the last position when returning next-token logits.
- **Attention.** Prefill expands K/V across query groups and calls causal PyTorch SDPA, which selects the CUTLASS memory-efficient backend on T4. Decode reshapes queries to `[B, Hkv, G, 1, D]` and runs grouped matmuls, so the KV cache is never physically expanded.
- **Single-vector int8 projections.** The vocabulary and MLP gate/up matrices get a second int8 copy, quantised symmetrically in groups of 32 with fp32 scales. A grouped GEMV kernel uses it whenever the input is a single vector (the common batch-1 decode case); batched inputs still use fp16 GEMMs. This adds about 462 MiB and reduces those weight reads from 2 to 1.125 bytes per element. It is the main change behind the batch-1 decode improvement (7.52 ms to 5.40 ms per step between the previous submission and this one), at the cost of one extra dev-set mismatch.
- **CUDA graphs for decode.** A persistent cache buffer per `(batch, max_len, prompt_len)` key keeps tensor addresses fixed. After the kernels are warmed by one eager decode, the next prefill of a key captures per-step graphs, up to 128 steps and two cached configurations (four graph keys in total). Each replay copies the new token into a static buffer and returns logits from a shared fp16 buffer. Graph capture failure or steps past the captured range fall back to eager decode; growing the RoPE tables invalidates captured graphs.

**End-to-end results** (run 39; run 40 repeated the same source):

| Scenario | Baseline (ms) | Submission (ms) | Speedup |
|---|---:|---:|---:|
| prefill B=1, T=4096 | 3037.24 | 424.97 | 7.07× |
| prefill B=8, T=512 | 2672.33 | 358.98 | 7.51× |
| decode B=1, context 512 | 40.36 | 5.44 | 7.40× |
| decode B=32, context 256 | 102.15 | 15.87 | 6.38× |
| **Geometric mean** | | | **7.08×** |

Run 40 measured 7.01× and 5.403 ms for the batch-1 decode step, with the same correctness metrics. The previous implementation measured 6.11× and 7.516 ms; these are independent runs, not fixed-clock comparisons.

## 4. Correctness and validation

- **Unit tests:** `python -m unittest discover -s submission -p 'test_*.py'` has 21 tests. Four pass on CPU without CUDA/Triton (fallbacks and attention math); the 17 CUDA/Triton tests all pass on T4. They cover reference fallbacks, recurrence equivalence, expanded attention, grouped int8 matvecs (zero rows, scale application, batched fallback), fp16 residual rounding, cache-slice rotation, and every optimised kernel against the fp32 reference outputs and tolerances.
- **Official full run:** correctness **PASS**. Tie-aware top-1 agreement 0.9994 (one mismatch in 1,712 positions), strict top-1 0.9761, mean KL 5.02e-4, against limits of 0.98 and 1e-2. Every kernel passed all of its correctness cases (10, 11, 10, 11 and 16 cases).
- **Stress suite:** `submission/rigorous_test.py` compares positions across boundary shapes, input-mutation checks, strided views, dense decay, batches 1–64, prompts 1–4096, 128 captured plus 11 eager decode steps, graph reuse with new tokens, and RoPE-table growth invalidation. On T4 it finished with **0 failures** over 1,961 positions: tie-aware top-1 0.99898, strict 0.98215, mean KL 5.98e-4. The dedicated single-vector cases add 1,280 positions at top-1 0.9992 and mean KL 6.63e-4, including a 256-step continuation.

## 5. Limits and things I would do next

- All numbers come from one Tesla T4 and the development set. The hidden test set and final scoring GPU are unseen. SDPA backend selection, int8 thresholds and graph behaviour can differ on other GPUs.
- The approximations have a measurable accuracy cost: fp16 weights/activations and the int8 copies produce one dev mismatch out of 1,712 positions. This is comfortably inside the limits, but it is not lossless.
- The int8 copies add about 462 MiB. Prefill attention expands K/V, and the GDN prefill workspaces scale with padded token-heads (bounded by the dispatch threshold).
- CUDA graphs cover up to 128 repeated steps per key and two cached configurations; returned logits are views of a reusable buffer. Captures that fail fall back to eager decode.
- The GDN scan is still sequential over chunks, and decode launches many small kernels per layer. A persistent decode megakernel and per-architecture tuning are the natural next steps.

## 6. Reproduction and provenance

Run the full evaluation on a CUDA machine with the Qwen3.5-0.8B weights available:

```
pip install -r requirements.txt
python evaluate.py submission
```

CPU-only checks:

```
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s submission -p 'test_*.py'
```

Files: `submission/solution.py` contains the kernels, helpers and backbone; `submission/test_solution.py` and `submission/rigorous_test.py` are the test suites; `submission/docs/` holds one-page kernel notes and the final presentation; `submission/kaggle_gpu_test/bundle.py` rebuilds the private Kaggle runner with the embedded source.

All kernels, fusions, graph management and quantisation code are original to this submission. Triton provides the kernel language and runtime; PyTorch, cuBLAS and CUTLASS provide GEMMs, SDPA and CUDA graph APIs; the organiser's `Qwen35` and `SlotBackbone` provide model plumbing and `gdnbench.reference` is the correctness oracle and CPU fallback. No packages beyond the handout requirements are used.
