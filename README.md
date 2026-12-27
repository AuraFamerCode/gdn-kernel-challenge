# Gated DeltaNet Kernel Challenge — Qwen3.5-0.8B on GPU

Submission for the **IICPC Winter AI Hackathon 2026 — GPU Optimisation Track** (Gated DeltaNet Kernel Challenge).

The submission contains five custom Triton kernels for the Gated DeltaNet operations of Qwen3.5-0.8B and a custom fp16 backbone for the whole model. All new code lives in `submission/`; the organiser's benchmark, reference implementation and model code are unchanged.

## Results

Measured with the official `python evaluate.py submission` on a private Kaggle Tesla T4, development set (1,712 compared positions).

Correctness **PASS**: tie-aware top-1 **0.9994** (one mismatch), strict **0.9761**, mean KL **5.02e-4** (limits: top-1 ≥ 0.98, KL ≤ 1e-2). Rigorous GPU stress suite: **0 failures** over 1,961 positions. All 21 unit tests pass on T4 (4 CPU-only tests also pass locally).

| Kernel | Speedup | Cases |
|---|---:|---:|
| `conv1d_prefill` | 26.32× | 10/10 |
| `conv1d_decode` | 6.21× | 11/11 |
| `gdn_prefill` | 3.32× | 10/10 |
| `gdn_decode` | 5.39× | 11/11 |
| `gated_rmsnorm` | 8.76× | 16/16 |

| End-to-end scenario | Baseline (ms) | Submission (ms) | Speedup |
|---|---:|---:|---:|
| prefill B=1, T=4096 | 3037.24 | 424.97 | 7.07× |
| prefill B=8, T=512 | 2672.33 | 358.98 | 7.51× |
| decode B=1, context 512 | 40.36 | 5.44 | 7.40× |
| decode B=32, context 256 | 102.15 | 15.87 | 6.38× |
| **Geometric mean** | | | **7.08×** |

Run 40 repeated the same source: 7.01× and 5.403 ms for the batch-1 decode step, with the same correctness metrics. The hidden test set and final scoring GPU are not available here, so those remain unverified.

## Repository layout

```
submission/
  solution.py            five Triton kernel slots, fused helpers, int8 copies, Backbone
  test_solution.py       21 unit tests (4 CPU fallbacks + 17 CUDA/Triton)
  rigorous_test.py       extended GPU stress suite (boundary shapes, dense decay, graphs)
  docs/                  one-page kernel notes, architecture notes, final presentation
  kaggle_gpu_test/       private Kaggle runner with the exact embedded source
TECHNICAL_REPORT.md      research and technical document (Markdown)
TECHNICAL_REPORT.pdf     two-page PDF version of the technical report
gdnbench/                organiser benchmark, reference kernels and timing harness
evaluate.py              official checker and timer
data/                    development test set
```

## Reproduce

```
pip install -r requirements.txt
python evaluate.py submission
```

CPU-only test run (no CUDA/Triton):

```
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s submission -p 'test_*.py'
```

The private Kaggle runner embeds the exact source reviewed here; rebuild it with `python submission/kaggle_gpu_test/bundle.py` after edits.

## Documentation

- [Technical report (PDF)](TECHNICAL_REPORT.pdf) and [Markdown](TECHNICAL_REPORT.md)
- [Kernel architecture notes](submission/docs/kernel-architecture.md)
- [Final presentation](submission/docs/final-presentation.md)
- One-page kernel descriptions: `submission/docs/conv1d_prefill.pdf`, `conv1d_decode.pdf`, `gdn_prefill.pdf`, `gdn_decode.pdf`, `gated_rmsnorm.pdf`, `backbone.pdf`
