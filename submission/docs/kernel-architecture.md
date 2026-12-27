# Kernel and backbone architecture notes

Final implementation in `submission/solution.py`. Numbers below are from the official full
`evaluate.py submission` run on a Tesla T4 (Kaggle), development test set.

## `conv1d_prefill` - 26.32x (26.09x / 26.43x / 26.43x)

- Triton tile owns 8 tokens x 256 channels for one batch element; grid
  `(ceil(T/8), ceil(C/256), B)`, 4 warps. It accepts token-strided projection views.
- Accumulates the K causal taps in fp32, fuses SiLU and stores in the input dtype. The final
  time tile copies the last K input rows directly into the `[B,C,K]` cache (zeros before
  t=0), so the state is an exact copy with no separate kernel. K, C and T are parameterized;
  partial tiles are masked.

## `conv1d_decode` - 6.21x (5.14x / 5.84x / 7.99x)

- Specialized K=4 kernel: grid `(B, ceil(C/256))`, 4 warps. Each program loads the shifted
  cache tile as a coalesced `[256,4]` block (`old[1:]`), replaces column 3 with the new
  token, stores the updated cache with one coalesced store, and reduces `state*weight` in
  fp32 followed by SiLU. A generic per-channel kernel remains for K != 4.
- State updates are exact because values are moved without arithmetic; the 2D block access
  removes the strided 2-byte gather pattern of the generic version.

## `gdn_prefill` - 3.32x (3.34x / 3.05x / 3.60x)

Chunkwise WY/UT form with `CHUNK=16`, specialized to the model's D=128 head:

1. **Prep kernel** - grid `(ceil(T/16), H, B)`, 4 warps. Per (batch, head, chunk):
   loads q/k/v, computes l2-normalized q (scaled by `D^-0.5`) and k, `g = -exp(A_log) *
   softplus(a + dt_bias)`, `beta = sigmoid(b)`, cumulative decay `gc`, the causal decay
   matrix, `A = (beta*k) k^T * decay` strictly lower, and `(I+A)^-1` by three doubling
   steps `(I-A)(I+A^2)(I+A^4)(I+A^8)`. The inverse uses fp32 IEEE `tl.dot` (fp16 rounding
   of intermediate powers loses accuracy on dense decay chunks). It then produces
   `u = P(beta*v)`, `w = P(beta*k*exp(gc))`, `qd = q*exp(gc)`,
   `kd = k*exp(gc_last-gc)`, intra-chunk attention `(q k^T)*decay`, and `cd = exp(gc_last)`,
   storing fp16 workspaces and the fp32 scalar.
2. **Scan kernel** - grid `(D/BLOCK_V, H, B)` with `BLOCK_V=32`, 8 warps, 4 pipeline
   stages. Each program owns 32 value columns and keeps two `[64,32]` fp32 state fragments.
   Splitting the key dimension shortens the live dot operands. Both halves contribute to the
   same fp32 accumulator for `w S` and `qd S`. Round `vn = u - w S` once to fp16, compute
   `o = qd S + attn vn`, and update both fragments with `S = cd S + kd^T vn`. Tensor-core
   dots accumulate in fp32. Write outputs in the input dtype and the final fp32 state once.
3. Dispatch: the chunked path is used for D=128, T>=64, bf16/fp16, and
   `B*H*T <= 400000`; otherwise the fused sequential Triton kernel (fp32 state tile per
   batch/head/16-value tile) runs. CPU falls back to `gdnbench.reference`.
- Limit: the scan is sequential over chunks (T/16 iterations per CTA), so long prompts scale
  linearly; prep and scan also need fp16 workspaces (about 1 KB per token-head, bounded by
  the dispatch threshold).

## `gdn_decode` - 5.39x (6.27x / 4.94x / 5.05x)

- Grid `(ceil(D/BLOCK_V), H, B)`; BLOCK_V=64 with 4 warps (BLOCK_V=128, 8 warps for
  batch>=128; BLOCK_V=32 for non-128 D). One program handles a value tile: loads the
  `[D,BLOCK_V]` fp32 state tile, prepares normalized q/k and scalar decay/beta in fp32,
  decays the state, reduces against k, applies the beta delta update, reduces against q,
  stores the updated state in place and writes the output in input dtype.

## `gated_rmsnorm` - 8.76x (7.53x / 6.05x / 11.30x / 11.45x)

- Rows >= 1024 and D <= 256: 2D kernel processes 8 rows per CTA (grid `ceil(N/8)`, 4 warps)
  with fp32 squared reduction per row, fused RMS scale, fp32 weight and SiLU gate.
- Smaller N uses one program per row. Both write the input dtype. D is read from the input.

## Backbone (custom `Backbone` class)

- **Precision:** CUDA weights are converted once in `__init__` to fp16 (allowed
  approximation; 10-bit mantissa, T4 tensor cores). A_log/dt_bias/norm weights are kept
  fp32 as the model expects; GDN state and convolution state caches remain fp32/exact
  input dtype; logits are returned directly in fp16 on CUDA.
- **Single-vector projections:** MLP gate/up and vocabulary matrices have a second int8
  layout for matrix-vector products. For each row, each group of 32 weights uses one fp32
  scale `max(max(abs(w)), 1e-12)/127`. Quantization is symmetric and done in 8192-row tiles
  during initialization. Eight warps compute 8 MLP or 16 vocabulary rows per CTA, accumulating
  partial dot products in fp32 before multiplying each by its scale. Multi-vector inputs use
  fp16 GEMMs. This extra layout costs about 462 MiB and cuts the bytes read for those weights
  from 2 to 1.125 per element. Embedding lookup still uses the fp16 table.
- **Fused projections:** per linear-attention layer `qkv+z+b+a` weights are concatenated
  into one GEMM; per full-attention layer `q+k+v` into one GEMM; per layer MLP `gate+up`
  into one GEMM. Split outputs are consumed as strided views by the kernels.
- **Fused helpers (Triton):** zero-centred RMSNorm (`_rmsnorm_zc_kernel`, batch/time/head
  strides so collapsed T=1 decode strides are handled), packed `silu(gate)*up`
  (`_silu_mul_packed_kernel`, read from packed grid `[B,T,2I]`), per-head q/k RMSNorm +
  partial RoPE writing `[B,H,T,D]` directly (`_qk_norm_rope_kernel`), packed GDN output
  gated RMSNorm (`_gated_rmsnorm_packed_kernel`), and attention output gate
  sigmoid-multiply (`_gate_mul_out_kernel`).
- **Residual stream:** one four-warp CTA per 1024-wide row updates the private residual
  buffer in fp16 and applies the following zero-centred RMSNorm in fp32. This combines 47
  pairs of operations. The final norm only processes the last token for next-token logits.
- **Attention prefill:** write normalized, rotated keys straight into the requested cache
  slice. Expand K/V by the query grouping ratio before causal PyTorch SDPA. Matching head
  counts permit the memory-efficient CUTLASS backend on T4, without a separate causal mask.
- **Attention decode:** `_grouped_attn_decode` reshapes q to `[B,Hkv,G,1,D]` so batched
  matmuls run with `M=G=4` against `[B,Hkv,D,S]`/`[B,Hkv,S,D]`, avoiding expanded K/V
  copies and the SDPA math path. The KV cache slice is read with its strided layout.
- **CUDA graphs:** per-step decode graphs keyed by `(B,max_len,prompt_len)`, captured on
  the second prefill of a key after at least one eager decode (kernels warmed), up to 128
  steps per key with two cached states (oldest inserted evicted first). Persistent cache buffers make pointers stable;
  prefill copies new conv/ssm states into fixed buffers (`cache.fixed_state`); RoPE tables
  are reused while capacity suffices (graphs invalidated if they grow). Graphs share a
  memory pool, are replayed in order, copy the input token into a static buffer, and return
  logits from a shared fp16 buffer. Clone them if retaining across replays. Capture failure
  or steps beyond the captured range fall back to eager decode.
- **Limits:** weight rounding can flip close predictions. Full T4 dev evaluation had one
  tie-aware mismatch in 1712 positions (KL 5.02e-04). Expanded K/V require temporary storage
  proportional to prompt length. Backend selection and throughput vary by GPU.
