# Optimising Qwen3.5-0.8B on a Tesla T4

IICPC Winter AI Hackathon 2026 · GPU Optimisation Track · [Two-page report](TECHNICAL_REPORT.pdf)

Both prefill benchmarks ask the model to read 4,096 tokens. One long prompt took 424.974 ms. Eight shorter prompts took 358.975 ms. The difference is almost exactly **66 ms**. Counting tokens alone misses something important about this model: how much work has to happen in order.

I kept all 24 layers and the full vocabulary output. In the 18 Gated DeltaNet (GDN) layers, I separated the work that can run independently for each block of 16 tokens from the work that needs the previous block’s state. During single-token decode, there’s no block of future tokens to prepare. Instead, I traded about 462 MiB of extra weight storage for smaller reads on each step.

## What the evaluator timed

I ran the [unmodified evaluator](evaluate.py) on a Kaggle Tesla T4 with PyTorch 2.11 and Triton 3.6. The baseline is the organisers’ eager PyTorch model with BF16 logits. My CUDA implementation uses FP16 projections and activations, FP32 recurrent state and selected INT8 weight copies. The comparison includes all these changes together.

| Run 39 workload | Baseline | Optimised | Paired speedup |
|---|---:|---:|---:|
| Prefill, one 4,096-token prompt | 3,037.235 ms | 424.974 ms | 7.07× |
| Prefill, eight 512-token prompts | 2,672.327 ms | 358.975 ms | 7.51× |
| Decode, one sequence, 512-token context | 40.358 ms | 5.440 ms | 7.40× |
| Decode, 32 sequences, 256-token context | 102.151 ms | 15.869 ms | 6.38× |

The geometric mean across these four scenarios was **7.08×**. Run 40 repeated the same code at **7.01×**, with the same correctness scores. Neither run measures cold-start latency.

The [timing harness](gdnbench/e2e_bench.py#L143-L191) warms both models, then alternates which runs first. It times 11 pairs per prefill scenario. For decode, it excludes prompt processing and times three rounds of 32 individual steps. The 15.869 ms figure covers one step for all 32 sequences together.

For each pair, the evaluator divides baseline time by submission time, then takes the median of those ratios. That’s why dividing 40.358 by 5.440 gives 7.42 rather than the reported 7.40.

## One long scan or eight short ones

Each GDN head maintains a 128 × 128 matrix. At each token, the head decays the matrix, uses the key to predict a value, then writes a correction proportional to the prediction error. The query reads the **updated** matrix. Computing the prediction before decay or reading the output before the correction changes what the next layer sees.

The [reference](gdnbench/reference.py) already uses the chunkwise formulation of Yang, Kautz and Hatamizadeh (*Gated Delta Networks*, ICLR 2025). It solves triangular systems in blocks of 64. I used blocks of 16 and split the Triton implementation into two kernels:

1. **Prepare each chunk independently.** Compute how strongly each earlier key influences each later update. Solve for the chunk’s local corrections and the coefficients that will multiply its incoming state.
2. **Scan in sequence order.** Four programs per head each own 32 value columns. Each program applies the incoming state to the prepared coefficients, emits 16 outputs and updates its columns for the next chunk.

For one 4,096-token sequence, each program makes 256 dependent updates. Eight 512-token sequences expose eight independent chains of 32 updates. Both workloads have the same number of chunks per head across the batch. Their longest dependency chains differ by a factor of eight.

The six full-attention layers also do different amounts of work. One causal sequence of length 4,096 has 8,390,656 allowed query-key pairs per head. Eight sequences of length 512 have 1,050,624 in total. These are logical pair counts, not measured GPU instructions. The two workloads change both attention and recurrence, so I can’t assign the 66 ms difference to either one alone.

### The 128-token case that exposed a rounding problem

In the [dense-decay regression test](submission/test_solution.py#L398-L408), I set `a = −20`, `b = 3`, `A_log = 0` and `dt_bias = 0`. The retention factor is then `exp(−softplus(−20))`, almost one, while the update gate is `sigmoid(3)`, about 0.953. Earlier updates barely fade and new corrections still have nearly full weight. The test compares every output and the final state against the reference.

Within a chunk, let $c_i$ be cumulative log decay, $k_i$ the normalised key and $\beta_i$ the update gate. For $j<i$, the entry $A_{ij}=\beta_i(k_i^\top k_j)\exp(c_i-c_j)$ describes the contribution of update $j$ to prediction $i$. All other entries are zero. Since $A$ is strictly lower triangular with 16 rows, $A^{16}=0$, so

$$
(I+A)^{-1}=(I-A)(I+A^2)(I+A^4)(I+A^8).
$$

The identity is exact. My first implementation wasn’t: rounding intermediate powers to FP16 lost too much accuracy in this case. FP32 accumulation cannot recover bits already lost from an input. I changed the [products that build the inverse](submission/solution.py#L439-L442) to IEEE FP32 and left the larger per-token work arrays in FP16.

### Splitting the tile without shrinking the state

A single 128 × 32 FP32 tile caused register spills. Two 64 × 32 fragments still hold 4,096 numbers. The benefit comes from shortening the lifetime of the operands used in each dot product. Both fragments contribute to the same FP32 prediction. Only after subtracting that prediction from the prepared value does the scan round the correction to FP16.

The workspace is a separate cost. For one 4,096-token prompt with 16 heads, the four FP16 arrays of width 128 occupy 64 MiB together. Local attention adds 2 MiB and chunk decay scalars add 16 KiB. These figures describe temporary arrays for one invocation, not peak model memory.

The [dispatcher](submission/solution.py#L539-L585) uses this path for 128-wide FP16 or BF16 heads, at least 64 tokens and at most 400,000 batch × head × token combinations. Six 4,096-token prompts fit (393,216); seven don’t (458,752). The latter use a fused sequential kernel without those work arrays.

## What each kernel changed

All 58 correctness cases passed, including odd shapes and real model activations. The [kernel evaluator](gdnbench/kernel_bench.py#L213-L245) divides median times for each shape and takes the geometric mean across shapes. Unlike the full-model score, these ratios compare individual operations against the FP32 reference computation.

| Kernel | Timed shapes, in order | Speedups in the same order | Mean | Checks |
|---|---|---|---:|---:|
| `conv1d_prefill` | 1 × 4,096; 4 × 2,048; 1 × 16,384 | 26.09×; 26.43×; 26.43× | 26.32× | 10/10 |
| `conv1d_decode` | Batches 1, 32, 256 | 5.14×; 5.84×; 7.99× | 6.21× | 11/11 |
| `gdn_prefill` | 1 × 4,096; 4 × 2,048; 1 × 16,384 | 3.34×; 3.05×; 3.60× | 3.32× | 10/10 |
| `gdn_decode` | Batches 1, 32, 256 | 6.27×; 4.94×; 5.05× | 5.39× | 11/11 |
| `gated_rmsnorm` | 16; 4,096; 65,536; 262,144 rows | 7.53×; 6.05×; 11.30×; 11.45× | 8.76× | 16/16 |

Source: [final architecture notes](submission/docs/kernel-architecture.md). Some individual kernel PDFs record different timings. I used the final notes consistently rather than picking the fastest result for each shape.

**Convolution has two outputs with different rules.** For a three-token prompt `[a, b, c]`, the four-entry cache must contain `[0, a, b, c]`. After decoding `d`, it must contain `[a, b, c, d]`. Those are raw inputs, not convolution results. The final 8 × 256 prefill tile copies the inputs directly. Decode shifts 256 channels together and uses the same updated tile for the FP32 weighted sum and SiLU activation.

**GDN decode has a tighter state tolerance than output tolerance.** The [relative L2 limits](gdnbench/settings.py#L31-L37) are 0.1% for the updated state and 1% for the output. I kept the state in FP32 and fused decay, prediction, correction and readout. Each program owns 64 value columns for the model’s end-to-end batches. The 128-column variant starts at batch 128, so the standalone batch-256 test exercises a path the full-model timing scenarios never use.

**Gated normalisation depends on row count.** One token gives 16 head rows. A 4,096-token prompt gives 65,536. The standalone kernel processes one row per program for the former and eight for the latter. The backbone has a separate variant that reads the gate directly from the packed projection.

## Why the packed row is 8,224 elements wide

A GDN layer projects the same hidden vector four times. I concatenated the weights so one multiplication produces 6,144 query/key/value elements, 2,048 gate elements and two sets of 16 scalars. The convolution only wants the first 6,144 elements. Advancing by 6,144 to find the next token would read the current token’s gate instead. The kernel uses the actual stride of 8,224, avoiding a contiguous copy.

I also combined the full-attention query, key and value projections and the feed-forward gate and up projections. The [residual kernel](submission/solution.py#L199-L212) preserves the FP16 addition before converting the sum to FP32 for normalisation. Moving the conversion ahead of the addition would change the rounding point.

For full attention, prefill temporarily expands keys and values so PyTorch can use its memory-efficient CUTLASS backend on the T4. During decode, four query heads share each key/value head. Grouping those queries lets them read the same cache slice without duplicating it at every step.

## The cost of reading a smaller weight row

At batch one, a single vector gets one use out of each projection weight. I kept a second layout for the vocabulary and feed-forward gate/up matrices. Each 1,024-element row contains 32 groups of 32 signed bytes and one FP32 scale per group. That’s **1,152 bytes per row instead of 2,048**, a 43.75% reduction in the weight representation read by this path. It is not a measurement of total GPU memory traffic.

The [kernel](submission/solution.py#L185-L196) sums each group’s products in FP32 before applying its scale. The [dispatch condition](submission/solution.py#L693-L720) checks for exactly one input vector, not a decode flag. A single last-position vocabulary projection can qualify even after a long prompt. Batched products and embedding lookups retain the FP16 weights, which is why the extra layout increases resident memory.

The previous version took 7.516 ms per batch-one step. Run 40 took 5.403 ms, a 28.1% decrease, with one additional tie-aware disagreement. To isolate the contribution of INT8, I’d alternate the two layouts on the same inputs with identical graph settings, then repeat with only the vocabulary projection quantised. The existing runs compare complete versions.

## Forty ties and one disagreement

Strict agreement was 97.61% across 1,712 development positions. That corresponds to 41 different token IDs. At 40 of those positions, the baseline assigned the same highest BF16 logit to both choices. Only one choice scored below the baseline maximum. The [official comparison](gdnbench/e2e_bench.py#L69-L102) therefore counted **1,711 matches out of 1,712**.

| Evaluation | Positions | Tie-aware agreement | Mean KL divergence, baseline to submission |
|---|---:|---:|---:|
| Development set | 1,712 | 99.94% | 0.000502 |
| Stress suite | 1,961 | 99.898% | 0.000598 |
| Additional single-vector cases | 1,280 | 99.92% | 0.000663 |

The challenge requires finite logits, at least 98% tie-aware agreement and mean Kullback–Leibler divergence at most 0.01. The evaluator supplies the same next token to both models even when their predictions differ. It measures agreement on a shared history, not the probability of generating identical text.

### Decode step 129

The timing benchmark ends after 32 steps. The [graph stress case](submission/rigorous_test.py#L291) starts two sequences with 19-token prompts and reserves 140 continuation positions. Prefill supplies the first prediction, leaving 139 decode calls. The first 128 can replay captured CUDA graphs. The remaining 11 run eagerly against the state those graphs updated.

This transition matters because replay uses fixed addresses. Each new prompt must refresh the cache contents without replacing the buffers. Each replay also overwrites the previous logits, so callers that retain them must clone the result. Growing the rotary position tables invalidates the graphs. The stress suite reported zero failed checks, which does not mean every token ID matched.

## Reproducing the measurements

The [implementation](submission/solution.py) extends the organisers’ `Qwen35` and `SlotBackbone`. The [reference kernels](gdnbench/reference.py) supply the comparison outputs and CPU fallback. With the Qwen/Qwen3.5-0.8B checkpoint cached locally or `GDN_MODEL_PATH` pointing to it, run these commands from the repository root on CUDA:

```bash
pip install -r requirements.txt
python evaluate.py submission
python -m unittest discover -s submission -p 'test_*.py'
python submission/rigorous_test.py
```

The recorded T4 run passed all 21 unit tests. Four run without CUDA; those four cannot validate the Triton kernels or reproduce the timings. The hidden evaluation set and final scoring GPU remain untested.
