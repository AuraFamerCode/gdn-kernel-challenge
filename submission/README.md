# GDN Kernel Challenge submission

Submission for the Gated DeltaNet Kernel Challenge on Qwen3.5-0.8B (24 layers, 18 Gated
DeltaNet layers, 6 full-attention layers).

## Files

- `solution.py`: five Triton kernel slots, fused Triton helpers, optional single-vector int8 projection copies, and the custom `Backbone`.
- `test_solution.py`: 21 tests: CPU fallbacks/attention math (4 tests pass locally), plus CUDA/Triton regression tests.
- `rigorous_test.py`: extended CUDA stress suite, including boundary shapes, dense decay, hidden-range batches/prompts, graphs, and extra single-vector quantization coverage.
- `docs/<kernel>.pdf`: one-page descriptions for all five kernels, with `docs/backbone.pdf` for the custom backbone.
- `docs/kernel-architecture.md`, `docs/final-presentation.md`: implementation notes and final methodology.

## Results

Private Kaggle T4 run 39 (`python evaluate.py submission`, development set, 1,712
positions): correctness **PASS**, tie-aware top-1 **0.9994** (one mismatch), strict
**0.9761**, mean KL **5.02e-4**. Rigorous GPU suite: **0 failures** over 1,961 positions;
top-1 **0.99898**, mean KL **5.98e-4**. All 21 unit tests passed on T4 (17 GPU).

| Kernel | Speedup | Cases |
|---|---:|---:|
| conv1d_prefill | 26.32× | 10/10 |
| conv1d_decode | 6.21× | 11/11 |
| gdn_prefill | 3.32× | 10/10 |
| gdn_decode | 5.39× | 11/11 |
| gated_rmsnorm | 8.76× | 16/16 |

| End-to-end scenario | Baseline (ms) | Submission (ms) | Speedup |
|---|---:|---:|---:|
| prefill b1 t4096 | 3037.24 | 424.97 | 7.07× |
| prefill b8 t512 | 2672.33 | 358.98 | 7.51× |
| decode b1 ctx512 | 40.36 | 5.44 | 7.40× |
| decode b32 ctx256 | 102.15 | 15.87 | 6.38× |
| **Geometric mean** | | | **7.08×** |

Run 40 repeated the full evaluation on the same source: 7.01×, with the same correctness
metrics and 5.403 ms per batch-one decode step. The prior submission measured 6.11× and
7.516 ms respectively. These are independent runs, not fixed-clock comparisons.

## Kernels and backbone

- **conv1d_prefill:** 8×256 tile, fp32 causal taps with fused SiLU; final time tile copies
  the exact last-K cache. Accepts strided views. **26.32×**.
- **conv1d_decode:** K=4 coalesced `[256,4]` cache shift/append and fused fp32 SiLU; exact
  state update. **6.21×**.
- **gdn_prefill:** 16-token WY/UT prep with fp32 IEEE doubling inverse. The scan owns two
  `[64,32]` fp32 key fragments per value tile: shorter MMA operands reduce spills while
  accumulating in fp32. Small or non-128 shapes use the fused recurrent kernel. **3.32×**.
- **gdn_decode:** fp32 state-tile recurrence fused with q/k normalization, decay, beta and
  output; in-place state update. **5.39×**.
- **gated_rmsnorm:** row kernel for small N, 8-row 2D tile kernel for large N; fp32
  reductions/weights and SiLU. **8.76×**.
- **Backbone:** fp16 CUDA weights and activations; fp16 logits. Fuse GDN `qkv+z+b+a`,
  attention `q+k+v`, MLP `gate+up`; residual add plus next zero-centred RMSNorm; q/k norm
  plus partial RoPE writing directly to the cache; packed SiLU-multiply and output gates.
  Prefill uses causal PyTorch SDPA with K/V expanded across groups (selects T4 CUTLASS
  memory-efficient backend). Decode uses grouped queries without expanding the KV cache.
  Persistent caches and per-step CUDA graphs cover repeated decode configurations.
  Single-vector MLP gate/up and vocabulary products use symmetric int8 copies with groups
  of 32 and fp32 scales; activations, accumulators and batched GEMMs remain fp16/fp32.
  Those copies add about 462 MiB and reduce weight bytes per element from 2 to 1.125.

## Correctness, provenance and reproduction

All custom kernels and orchestration are original to this submission. Triton supplies the
kernel language; PyTorch/cuBLAS/CUTLASS supply matrix products, SDPA and CUDA graph APIs;
the organizer's `gdnbench.reference` is the CPU fallback and correctness oracle. Convolution
cache copies are exact; GDN state is fp32; int8 rounding is the disclosed approximation.

Local CPU: `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s submission -p 'test_*.py'`
→ 21 tests, 4 pass, 17 skipped without CUDA/Triton. GPU T4: all 21 pass; 0 rigorous failures.
Full evaluation: `python evaluate.py submission`. The private Kaggle runner embeds the exact
source reviewed here. Rebuild it with `python submission/kaggle_gpu_test/bundle.py` after edits.
Hidden test-set accuracy and other GPU hardware remain unverified.
