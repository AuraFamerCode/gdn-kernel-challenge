"""Triton submission kernels and fused bf16/fp16 backbone for the Gated DeltaNet challenge.

The implementations specialize to the model's common 128-wide GDN head while
keeping the convolution and normalization shapes parameterized. GDN prefill uses
chunkwise WY/UT with a split-key scan and a short-sequence recurrent fallback.
CPU inputs fall back to the organizer references.
On CUDA the backbone runs in fp16 so tensor cores are used on every GPU, fuses
the per-layer projections, and streams strided views straight into the kernels.
"""
import torch
import torch.nn.functional as F

from gdnbench import reference
from gdnbench.backbone import SlotBackbone
from gdnbench.model import Qwen35, rmsnorm_zc, rotate_half
from gdnbench.slots import Slots

try:
    import triton
    import triton.language as tl
except ImportError:  # Keep the submission loadable in CPU-only development environments.
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _conv1d_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr,
                               T: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
                               X_STRIDE_B: tl.constexpr, X_STRIDE_T: tl.constexpr,
                               NT: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        batch = tl.program_id(2)
        t = pid_t * BT + tl.arange(0, BT)
        c = pid_c * BC + tl.arange(0, BC)
        valid = (t[:, None] < T) & (c[None, :] < C)
        acc = tl.zeros((BT, BC), dtype=tl.float32)

        for j in tl.static_range(K):
            src_t = t - (K - 1) + j
            x_val = tl.load(x_ptr + batch * X_STRIDE_B + src_t[:, None] * X_STRIDE_T + c[None, :],
                            mask=valid & (src_t[:, None] >= 0), other=0).to(tl.float32)
            w_val = tl.load(w_ptr + c * K + j, mask=c < C, other=0).to(tl.float32)
            acc += x_val * w_val[None, :]

        y = acc / (1.0 + tl.exp(-acc))
        tl.store(y_ptr + (batch * T + t[:, None]) * C + c[None, :], y, mask=valid)

        # Only the final time tile writes the exact last-K-input cache.
        if pid_t == NT - 1:
            for j in tl.static_range(K):
                src_t_last = T - K + j
                value = tl.load(x_ptr + batch * X_STRIDE_B + src_t_last * X_STRIDE_T + c,
                                mask=(c < C) & (src_t_last >= 0), other=0)
                tl.store(state_ptr + (batch * C + c) * K + j, value, mask=c < C)


    @triton.jit
    def _conv1d_decode_kernel(x_ptr, state_ptr, w_ptr, y_ptr,
                              C: tl.constexpr, K: tl.constexpr,
                              X_STRIDE_B: tl.constexpr, X_STRIDE_C: tl.constexpr,
                              BLOCK: tl.constexpr):
        batch = tl.program_id(0)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = c < C
        state = state_ptr + batch * C * K + c * K
        acc = tl.zeros((BLOCK,), dtype=tl.float32)

        for j in tl.static_range(K - 1):
            value = tl.load(state + j + 1, mask=mask, other=0)
            tl.store(state + j, value, mask=mask)
            weight = tl.load(w_ptr + c * K + j, mask=mask, other=0).to(tl.float32)
            acc += value.to(tl.float32) * weight

        value = tl.load(x_ptr + batch * X_STRIDE_B + c * X_STRIDE_C, mask=mask, other=0)
        tl.store(state + K - 1, value, mask=mask)
        weight = tl.load(w_ptr + c * K + K - 1, mask=mask, other=0).to(tl.float32)
        acc += value.to(tl.float32) * weight
        y = acc / (1.0 + tl.exp(-acc))
        tl.store(y_ptr + batch * C + c, y, mask=mask)


    @triton.jit
    def _conv1d_decode4_kernel(x_ptr, state_ptr, w_ptr, y_ptr,
                               C: tl.constexpr, X_STRIDE_B: tl.constexpr, X_STRIDE_C: tl.constexpr,
                               BLOCK: tl.constexpr):
        batch = tl.program_id(0)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = c < C
        k = tl.arange(0, 4)
        soff = c[:, None] * 4 + k[None, :]
        sbase = state_ptr + batch * C * 4
        shifted = tl.load(sbase + c[:, None] * 4 + (k[None, :] + 1),
                          mask=mask[:, None] & (k[None, :] < 3), other=0)
        x = tl.load(x_ptr + batch * X_STRIDE_B + c * X_STRIDE_C, mask=mask, other=0)
        new = tl.where(k[None, :] == 3, x[:, None], shifted)
        tl.store(sbase + soff, new, mask=mask[:, None])
        w = tl.load(w_ptr + soff, mask=mask[:, None], other=0).to(tl.float32)
        acc = tl.sum(new.to(tl.float32) * w, axis=1)
        y = acc / (1.0 + tl.exp(-acc))
        tl.store(y_ptr + batch * C + c, y, mask=mask)


    @triton.jit
    def _gated_rmsnorm_kernel(x_ptr, z_ptr, w_ptr, y_ptr,
                              D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < D
        x = tl.load(x_ptr + row * D + d, mask=mask, other=0).to(tl.float32)
        z = tl.load(z_ptr + row * D + d, mask=mask, other=0).to(tl.float32)
        weight = tl.load(w_ptr + d, mask=mask, other=0).to(tl.float32)
        mean_square = tl.sum(x * x, axis=0) / D
        normalized = x * tl.rsqrt(mean_square + EPS)
        silu_z = z / (1.0 + tl.exp(-z))
        y = normalized * weight * silu_z
        tl.store(y_ptr + row * D + d, y, mask=mask)


    @triton.jit
    def _gated_rmsnorm_rows_kernel(x_ptr, z_ptr, w_ptr, y_ptr, ROWS,
                                   R: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr,
                                   BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * R + tl.arange(0, R)
        d = tl.arange(0, BLOCK)
        mask = (rows[:, None] < ROWS) & (d[None, :] < D)
        offs = rows[:, None] * D + d[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)
        z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.float32)
        weight = tl.load(w_ptr + d, mask=d < D, other=0).to(tl.float32)
        mean_square = tl.sum(x * x, axis=1) / D
        normalized = x * tl.rsqrt(mean_square[:, None] + EPS)
        silu_z = z / (1.0 + tl.exp(-z))
        y = normalized * weight[None, :] * silu_z
        tl.store(y_ptr + offs, y, mask=mask)


    @triton.jit
    def _gated_rmsnorm_packed_kernel(x_ptr, packed_ptr, w_ptr, y_ptr,
                                     T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                                     Z_OFFSET: tl.constexpr, PACKED_STRIDE_B: tl.constexpr,
                                     PACKED_STRIDE_T: tl.constexpr,
                                     EPS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        token = row // H
        batch = token // T
        time = token % T
        head = row % H
        d = tl.arange(0, BLOCK)
        mask = d < D
        x = tl.load(x_ptr + row * D + d, mask=mask, other=0).to(tl.float32)
        z_offset = batch * PACKED_STRIDE_B + time * PACKED_STRIDE_T + Z_OFFSET + head * D + d
        z = tl.load(packed_ptr + z_offset, mask=mask, other=0).to(tl.float32)
        weight = tl.load(w_ptr + d, mask=mask, other=0).to(tl.float32)
        mean_square = tl.sum(x * x, axis=0) / D
        normalized = x * tl.rsqrt(mean_square + EPS)
        silu_z = z / (1.0 + tl.exp(-z))
        y = normalized * weight * silu_z
        tl.store(y_ptr + row * D + d, y, mask=mask)


    @triton.jit
    def _rmsnorm_zc_kernel(x_ptr, w_ptr, y_ptr,
                           N_HEADS: tl.constexpr, T, D: tl.constexpr, EPS: tl.constexpr,
                           X_BATCH_STRIDE, X_TIME_STRIDE, X_HEAD_STRIDE,
                           Y_TOKEN_STRIDE: tl.constexpr, Y_HEAD_STRIDE: tl.constexpr,
                           BLOCK: tl.constexpr):
        row = tl.program_id(0)
        token = row // N_HEADS
        head = row % N_HEADS
        batch = token // T
        time = token % T
        d = tl.arange(0, BLOCK)
        mask = d < D
        x_off = batch * X_BATCH_STRIDE + time * X_TIME_STRIDE + head * X_HEAD_STRIDE + d
        x = tl.load(x_ptr + x_off, mask=mask, other=0).to(tl.float32)
        w = tl.load(w_ptr + d, mask=mask, other=0).to(tl.float32)
        mean_square = tl.sum(x * x, axis=0) / D
        y = x * tl.rsqrt(mean_square + EPS) * (1.0 + w)
        tl.store(y_ptr + token * Y_TOKEN_STRIDE + head * Y_HEAD_STRIDE + d, y, mask=mask)


    @triton.jit
    def _grouped_gemv_kernel(x_ptr, w_ptr, scale_ptr, y_ptr,
                             K: tl.constexpr, R: tl.constexpr, G: tl.constexpr):
        # The scale is common to a group, so apply it after the partial dot.
        rows = tl.program_id(0) * R + tl.arange(0, R)
        col = tl.arange(0, K)
        x = tl.load(x_ptr + col).to(tl.float32)
        w = tl.load(w_ptr + rows[:, None] * K + col[None, :]).to(tl.float32)
        products = tl.reshape(w * x[None, :], (R, K // G, G))
        scales = tl.load(scale_ptr + rows[:, None] * (K // G) + tl.arange(0, K // G)[None, :])
        y = tl.sum(tl.sum(products, axis=2) * scales, axis=1)
        tl.store(y_ptr + rows, y)


    @triton.jit
    def _add_norm_kernel(residual_ptr, update_ptr, w_ptr, y_ptr,
                         D: tl.constexpr, EPS: tl.constexpr):
        offsets = tl.program_id(0) * D + tl.arange(0, D)
        residual = tl.load(residual_ptr + offsets)
        update = tl.load(update_ptr + offsets)
        # Match the rounding boundary of an eager residual addition. Only
        # overwrite our private hidden buffer, never the caller's input.
        hidden = residual + update
        tl.store(residual_ptr + offsets, hidden)
        x = hidden.to(tl.float32)
        w = tl.load(w_ptr + tl.arange(0, D)).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        tl.store(y_ptr + offsets, x * inv * (1.0 + w))


    @triton.jit
    def _silu_mul_packed_kernel(packed_ptr, y_ptr, INTER: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < INTER
        base = row * (2 * INTER) + col
        gate = tl.load(packed_ptr + base, mask=mask, other=0).to(tl.float32)
        up = tl.load(packed_ptr + base + INTER, mask=mask, other=0).to(tl.float32)
        y = (gate / (1.0 + tl.exp(-gate))) * up
        tl.store(y_ptr + row * INTER + col, y, mask=mask)


    @triton.jit
    def _qk_norm_rope_kernel(x_ptr, w_ptr, cos_ptr, sin_ptr, y_ptr,
                             T, N_HEADS, D: tl.constexpr, ROPE: tl.constexpr, EPS: tl.constexpr,
                             X_BATCH_STRIDE, X_TIME_STRIDE, X_HEAD_STRIDE, COS_STRIDE,
                             Y_BATCH_STRIDE, Y_HEAD_STRIDE, Y_TIME_STRIDE,
                             BLOCK: tl.constexpr):
        row = tl.program_id(0)
        token = row // N_HEADS
        head = row % N_HEADS
        batch = token // T
        time = token % T
        x_base = x_ptr + batch * X_BATCH_STRIDE + time * X_TIME_STRIDE + head * X_HEAD_STRIDE
        d = tl.arange(0, BLOCK)
        mask = d < D
        x = tl.load(x_base + d, mask=mask, other=0).to(tl.float32)
        w = tl.load(w_ptr + d, mask=mask, other=0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        y = x * inv_rms * (1.0 + w)
        y_base = y_ptr + batch * Y_BATCH_STRIDE + head * Y_HEAD_STRIDE + time * Y_TIME_STRIDE
        tl.store(y_base + d, y, mask=(d >= ROPE) & mask)
        dr = tl.arange(0, ROPE)
        half = ROPE // 2
        partner = tl.where(dr < half, dr + half, dr - half)
        sign = tl.where(dr < half, -1.0, 1.0)
        xd = tl.load(x_base + dr).to(tl.float32)
        xp = tl.load(x_base + partner).to(tl.float32)
        wd = tl.load(w_ptr + dr).to(tl.float32)
        wp = tl.load(w_ptr + partner).to(tl.float32)
        xn_d = xd * inv_rms * (1.0 + wd)
        xn_p = xp * inv_rms * (1.0 + wp)
        c = tl.load(cos_ptr + time * COS_STRIDE + dr).to(tl.float32)
        s = tl.load(sin_ptr + time * COS_STRIDE + dr).to(tl.float32)
        out_r = xn_d * c + sign * xn_p * s
        tl.store(y_base + dr, out_r)


    @triton.jit
    def _gate_mul_out_kernel(out_ptr, gate_ptr, y_ptr,
                             T, N_HEADS, D: tl.constexpr,
                             OUT_BATCH_STRIDE, OUT_HEAD_STRIDE, OUT_TIME_STRIDE,
                             GATE_BATCH_STRIDE, GATE_TIME_STRIDE, GATE_HEAD_STRIDE,
                             BLOCK: tl.constexpr):
        row = tl.program_id(0)
        token = row // N_HEADS
        head = row % N_HEADS
        batch = token // T
        time = token % T
        d = tl.arange(0, BLOCK)
        mask = d < D
        o = tl.load(out_ptr + batch * OUT_BATCH_STRIDE + head * OUT_HEAD_STRIDE
                    + time * OUT_TIME_STRIDE + d, mask=mask, other=0).to(tl.float32)
        g = tl.load(gate_ptr + batch * GATE_BATCH_STRIDE + time * GATE_TIME_STRIDE
                    + head * GATE_HEAD_STRIDE + d, mask=mask, other=0).to(tl.float32)
        y = o / (1.0 + tl.exp(-g))
        tl.store(y_ptr + row * D + d, y, mask=mask)


    @triton.jit
    def _gdn_prefill_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dt_ptr, out_ptr, state_ptr,
                            T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                            Q_STRIDE_B: tl.constexpr, Q_STRIDE_T: tl.constexpr,
                            AB_STRIDE_B: tl.constexpr, AB_STRIDE_T: tl.constexpr,
                            BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
                            Q_SCALE: tl.constexpr):
        batch = tl.program_id(2)
        head = tl.program_id(1)
        key_idx = tl.arange(0, BLOCK_K)
        value_idx = tl.program_id(0) * BLOCK_V + tl.arange(0, BLOCK_V)
        key_mask = key_idx < D
        value_mask = value_idx < D
        state = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)
        alog = tl.load(alog_ptr + head).to(tl.float32)
        dt = tl.load(dt_ptr + head).to(tl.float32)

        # Keep the recurrent state in registers and fuse every step of the recurrence.
        for t in range(T):
            token_base = batch * Q_STRIDE_B + t * Q_STRIDE_T + head * D
            q = tl.load(qkv_ptr + token_base + key_idx, mask=key_mask, other=0).to(tl.float32)
            k = tl.load(qkv_ptr + token_base + H * D + key_idx, mask=key_mask, other=0).to(tl.float32)
            v = tl.load(qkv_ptr + token_base + 2 * H * D + value_idx,
                        mask=value_mask, other=0).to(tl.float32)
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * Q_SCALE
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

            ab = batch * AB_STRIDE_B + t * AB_STRIDE_T + head
            decay_input = tl.load(a_ptr + ab).to(tl.float32) + dt
            softplus = tl.maximum(decay_input, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(decay_input)))
            decay = tl.exp(-tl.exp(alog) * softplus)
            beta = 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + ab).to(tl.float32)))

            decayed = state * decay
            kv = tl.sum(decayed * k[:, None], axis=0)
            delta = (v - kv) * beta
            state = decayed + k[:, None] * delta[None, :]
            out = tl.sum(state * q[:, None], axis=0)
            out_offset = (batch * T + t) * (H * D) + head * D + value_idx
            tl.store(out_ptr + out_offset, out, mask=value_mask)

        rows = key_idx[:, None]
        cols = value_idx[None, :]
        state_offset = (batch * H + head) * D * D + rows * D + cols
        state_mask = (rows < D) & (cols < D)
        tl.store(state_ptr + state_offset, state, mask=state_mask)


    @triton.jit
    def _gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dt_ptr, state_ptr, out_ptr,
                           H: tl.constexpr, D: tl.constexpr,
                           Q_STRIDE_B: tl.constexpr, A_STRIDE_B: tl.constexpr,
                           B_STRIDE_B: tl.constexpr, BLOCK_K: tl.constexpr,
                           BLOCK_V: tl.constexpr, Q_SCALE: tl.constexpr):
        batch = tl.program_id(2)
        head = tl.program_id(1)
        k_idx = tl.arange(0, BLOCK_K)
        v_idx = tl.program_id(0) * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = k_idx < D
        v_mask = v_idx < D

        token_base = batch * Q_STRIDE_B + head * D
        q = tl.load(qkv_ptr + token_base + k_idx, mask=k_mask, other=0).to(tl.float32)
        k = tl.load(qkv_ptr + token_base + H * D + k_idx, mask=k_mask, other=0).to(tl.float32)
        v = tl.load(qkv_ptr + token_base + 2 * H * D + v_idx, mask=v_mask, other=0).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * Q_SCALE
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

        a_offset = batch * A_STRIDE_B + head
        b_offset = batch * B_STRIDE_B + head
        decay_input = tl.load(a_ptr + a_offset).to(tl.float32) + tl.load(dt_ptr + head)
        softplus = tl.maximum(decay_input, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(decay_input)))
        decay = tl.exp(-tl.exp(tl.load(alog_ptr + head)) * softplus)
        beta = 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + b_offset).to(tl.float32)))

        rows = k_idx[:, None]
        cols = v_idx[None, :]
        state_offset = (batch * H + head) * D * D + rows * D + cols
        state_mask = (rows < D) & (cols < D)
        state = tl.load(state_ptr + state_offset, mask=state_mask, other=0).to(tl.float32)
        decayed = state * decay
        kv = tl.sum(decayed * k[:, None], axis=0)
        delta = (v - kv) * beta
        updated = decayed + k[:, None] * delta[None, :]
        out = tl.sum(updated * q[:, None], axis=0)

        tl.store(state_ptr + state_offset, updated, mask=state_mask)
        tl.store(out_ptr + (batch * H + head) * D + v_idx, out, mask=v_mask)


    @triton.jit
    def _gdn_prefill_prep_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dt_ptr,
                                 qd_ptr, kd_ptr, w_ptr, u_ptr, attn_ptr, cd_ptr,
                                 T, H, N_CHUNKS,
                                 Q_STRIDE_B, Q_STRIDE_T, AB_STRIDE_B, AB_STRIDE_T,
                                 D: tl.constexpr, CHUNK: tl.constexpr, Q_SCALE: tl.constexpr):
        cid = tl.program_id(0)
        head = tl.program_id(1)
        batch = tl.program_id(2)
        r = tl.arange(0, CHUNK)
        d = tl.arange(0, D)
        t = cid * CHUNK + r
        valid = t < T

        ab_offs = batch * AB_STRIDE_B + t * AB_STRIDE_T + head
        a_val = tl.load(a_ptr + ab_offs, mask=valid, other=0).to(tl.float32)
        b_val = tl.load(b_ptr + ab_offs, mask=valid, other=0).to(tl.float32)
        alog = tl.load(alog_ptr + head).to(tl.float32)
        dt = tl.load(dt_ptr + head).to(tl.float32)
        decay_input = a_val + dt
        softplus = tl.maximum(decay_input, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(decay_input)))
        g = -tl.exp(alog) * softplus
        g = tl.where(valid, g, 0.0)
        beta = 1.0 / (1.0 + tl.exp(-b_val))
        beta = tl.where(valid, beta, 0.0)
        gc = tl.cumsum(g, axis=0)
        gc_last = tl.sum(g, axis=0)
        exp_gc = tl.exp(gc)
        exp_last = tl.exp(gc_last)

        diff = gc[:, None] - gc[None, :]
        causal = r[:, None] >= r[None, :]
        decay = tl.where(causal, tl.exp(tl.minimum(diff, 0.0)), 0.0)
        strict = r[:, None] > r[None, :]

        chunk_base = (batch * H + head) * N_CHUNKS + cid
        mat_offs = r[:, None] * D + d[None, :]
        mat_base = chunk_base * (CHUNK * D)

        qkv_base = batch * Q_STRIDE_B + t * Q_STRIDE_T
        q = tl.load(qkv_ptr + qkv_base[:, None] + head * D + d[None, :],
                    mask=valid[:, None], other=0).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) + 1.0e-6)[:, None] * Q_SCALE
        q16 = q.to(tl.float16)
        qd16 = (q * exp_gc[:, None]).to(tl.float16)
        tl.store(qd_ptr + mat_base + mat_offs, qd16)

        k = tl.load(qkv_ptr + qkv_base[:, None] + H * D + head * D + d[None, :],
                    mask=valid[:, None], other=0).to(tl.float32)
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) + 1.0e-6)[:, None]
        k16 = k.to(tl.float16)
        kd16 = (k * tl.exp(gc_last - gc)[:, None]).to(tl.float16)
        tl.store(kd_ptr + mat_base + mat_offs, kd16)

        v = tl.load(qkv_ptr + qkv_base[:, None] + 2 * H * D + head * D + d[None, :],
                    mask=valid[:, None], other=0).to(tl.float32)
        vb16 = (v * beta[:, None]).to(tl.float16)
        kb16 = (k * beta[:, None]).to(tl.float16)
        kbg16 = (k * (beta * exp_gc)[:, None]).to(tl.float16)

        A = tl.dot(kb16, tl.trans(k16)).to(tl.float32) * decay
        A = tl.where(strict, A, 0.0)
        eye = tl.where(r[:, None] == r[None, :], 1.0, 0.0)
        P = eye - A
        ap = A
        for step in tl.static_range(3):
            ap2 = tl.dot(ap, ap, input_precision="ieee")
            P = P + tl.dot(P, ap2, input_precision="ieee")
            ap = ap2

        P16 = P.to(tl.float16)
        u = tl.dot(P16, vb16).to(tl.float32)
        tl.store(u_ptr + mat_base + mat_offs, u.to(tl.float16))
        w = tl.dot(P16, kbg16).to(tl.float32)
        tl.store(w_ptr + mat_base + mat_offs, w.to(tl.float16))

        attn = tl.dot(q16, tl.trans(k16)).to(tl.float32) * decay
        attn_offs = r[:, None] * CHUNK + r[None, :]
        tl.store(attn_ptr + chunk_base * (CHUNK * CHUNK) + attn_offs, attn.to(tl.float16))
        tl.store(cd_ptr + chunk_base, exp_last)


    @triton.jit
    def _gdn_prefill_scan_kernel(qd_ptr, kd_ptr, w_ptr, u_ptr, attn_ptr, cd_ptr,
                                 out_ptr, state_ptr,
                                 T, H, N_CHUNKS,
                                 D: tl.constexpr, CHUNK: tl.constexpr, BLOCK_V: tl.constexpr):
        pid_v = tl.program_id(0)
        head = tl.program_id(1)
        batch = tl.program_id(2)
        # Split the key dimension so each MMA consumes a shorter fragment. Both
        # halves contribute to one fp32 prediction before the rank update.
        k_idx = tl.arange(0, D // 2)
        r = tl.arange(0, CHUNK)
        v_idx = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        S0 = tl.zeros((D // 2, BLOCK_V), dtype=tl.float32)
        S1 = tl.zeros((D // 2, BLOCK_V), dtype=tl.float32)
        row_k = r[:, None] * D + k_idx[None, :]
        row_v = r[:, None] * D + v_idx[None, :]
        attn_offs = r[:, None] * CHUNK + r[None, :]
        for cid in range(N_CHUNKS):
            chunk_base = (batch * H + head) * N_CHUNKS + cid
            mat_base = chunk_base * (CHUNK * D)
            w0 = tl.load(w_ptr + mat_base + row_k)
            w1 = tl.load(w_ptr + mat_base + row_k + D // 2)
            u = tl.load(u_ptr + mat_base + row_v)
            s0 = S0.to(tl.float16)
            s1 = S1.to(tl.float16)
            vn = (u.to(tl.float32) - tl.dot(w1, s1, tl.dot(w0, s0))).to(tl.float16)
            q0 = tl.load(qd_ptr + mat_base + row_k)
            q1 = tl.load(qd_ptr + mat_base + row_k + D // 2)
            attn = tl.load(attn_ptr + chunk_base * (CHUNK * CHUNK) + attn_offs)
            out = tl.dot(q1, s1, tl.dot(q0, s0)) + tl.dot(attn, vn)
            t = cid * CHUNK + r
            out_offs = (batch * T + t[:, None]) * (H * D) + head * D + v_idx[None, :]
            tl.store(out_ptr + out_offs, out, mask=t[:, None] < T)
            kd0 = tl.load(kd_ptr + mat_base + row_k)
            kd1 = tl.load(kd_ptr + mat_base + row_k + D // 2)
            cd = tl.load(cd_ptr + chunk_base)
            S0 = cd * S0 + tl.dot(tl.trans(kd0), vn)
            S1 = cd * S1 + tl.dot(tl.trans(kd1), vn)
        state_offs = (batch * H + head) * D * D + k_idx[:, None] * D + v_idx[None, :]
        tl.store(state_ptr + state_offs, S0)
        tl.store(state_ptr + state_offs + D * D // 2, S1)


def conv1d_prefill(x, weight):
    """Depthwise causal convolution and final K-input state; accepts token-strided projection views."""
    if triton is None or not x.is_cuda:
        return reference.conv1d_prefill(x, weight)
    batch, time, channels = x.shape
    kernel = weight.shape[1]
    y = torch.empty((batch, time, channels), device=x.device, dtype=x.dtype)
    state = torch.empty((batch, channels, kernel), device=x.device, dtype=x.dtype)
    block_t, block_c = 8, 256
    n_time = triton.cdiv(time, block_t)
    _conv1d_prefill_kernel[(n_time, triton.cdiv(channels, block_c), batch)](
        x, weight, y, state, time, channels, kernel, x.stride(0), x.stride(1),
        n_time, block_t, block_c, num_warps=4,
    )
    return y, state


def conv1d_decode(x, conv_state, weight):
    """Shift the convolution cache, append the new token and apply depthwise SiLU."""
    if triton is None or not x.is_cuda:
        return reference.conv1d_decode(x, conv_state, weight)
    batch, channels = x.shape
    kernel = weight.shape[1]
    y = torch.empty((batch, channels), device=x.device, dtype=x.dtype)
    if kernel == 4:
        block = 256
        _conv1d_decode4_kernel[(batch, triton.cdiv(channels, block))](
            x, conv_state, weight, y, channels, x.stride(0), x.stride(1), block,
            num_warps=4,
        )
    else:
        block = 1024
        _conv1d_decode_kernel[(batch, triton.cdiv(channels, block))](
            x, conv_state, weight, y, channels, kernel, x.stride(0), x.stride(1), block,
            num_warps=4,
        )
    return y


def _gdn_prefill_chunked(qkv, a, b, A_log, dt_bias, batch, time, heads,
                         prep_warps=4, scan_warps=8, block_v=32):
    dim, chunk = 128, 16
    n_chunks = triton.cdiv(time, chunk)
    device = qkv.device
    shape = (batch, heads, n_chunks, chunk, dim)
    qd = torch.empty(shape, device=device, dtype=torch.float16)
    kd = torch.empty_like(qd)
    w = torch.empty_like(qd)
    u = torch.empty_like(qd)
    attn = torch.empty((batch, heads, n_chunks, chunk, chunk), device=device, dtype=torch.float16)
    cd = torch.empty((batch, heads, n_chunks), device=device, dtype=torch.float32)
    out = torch.empty((batch, time, heads, dim), device=device, dtype=qkv.dtype)
    state = torch.empty((batch, heads, dim, dim), device=device, dtype=torch.float32)
    _gdn_prefill_prep_kernel[(n_chunks, heads, batch)](
        qkv, a, b, A_log, dt_bias, qd, kd, w, u, attn, cd,
        time, heads, n_chunks, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
        dim, chunk, dim ** -0.5, num_warps=prep_warps,
    )
    _gdn_prefill_scan_kernel[(dim // block_v, heads, batch)](
        qd, kd, w, u, attn, cd, out, state,
        time, heads, n_chunks, dim, chunk, block_v, num_warps=scan_warps, num_stages=4,
    )
    return out, state


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """Chunked Triton prefill for the 128-wide head, with a fused recurrent fallback."""
    if triton is None or not qkv.is_cuda:
        return reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
    batch, time, channels = qkv.shape
    heads = A_log.numel()
    dim = channels // (3 * heads)
    if (dim == 128 and time >= 64 and qkv.dtype in (torch.bfloat16, torch.float16)
            and batch * heads * time <= 400_000):
        return _gdn_prefill_chunked(qkv, a, b, A_log, dt_bias, batch, time, heads)
    out = torch.empty((batch, time, heads, dim), device=qkv.device, dtype=qkv.dtype)
    state = torch.empty((batch, heads, dim, dim), device=qkv.device, dtype=torch.float32)
    block_k, block_v = triton.next_power_of_2(dim), 16
    _gdn_prefill_kernel[(triton.cdiv(dim, block_v), heads, batch)](
        qkv, a, b, A_log, dt_bias, out, state,
        time, heads, dim, qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
        block_k, block_v, dim ** -0.5, num_warps=8,
    )
    return out, state


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """One recurrent Gated DeltaNet update, tiled over value dimensions."""
    if triton is None or not qkv.is_cuda:
        return reference.gdn_decode(qkv, a, b, A_log, dt_bias, state)
    batch = qkv.shape[0]
    heads = A_log.numel()
    dim = qkv.shape[1] // (3 * heads)
    out = torch.empty((batch, heads, dim), device=qkv.device, dtype=qkv.dtype)
    block_k = triton.next_power_of_2(dim)
    if block_k == 128 and batch >= 128:
        block_v, warps = 128, 8
    elif block_k == 128:
        block_v, warps = 64, 4
    else:
        block_v, warps = 32, 4
    _gdn_decode_kernel[(triton.cdiv(dim, block_v), heads, batch)](
        qkv, a, b, A_log, dt_bias, state, out,
        heads, dim, qkv.stride(0), a.stride(0), b.stride(0),
        block_k, block_v, dim ** -0.5, num_warps=warps,
    )
    return out


def gated_rmsnorm(x, z, weight, eps):
    """Fused fp32 RMS reduction, affine scale and SiLU gate."""
    if triton is None or not x.is_cuda:
        return reference.gated_rmsnorm(x, z, weight, eps)
    rows, dim = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(dim)
    if rows >= 1024 and block <= 256:
        r = 8
        _gated_rmsnorm_rows_kernel[(triton.cdiv(rows, r),)](
            x, z, weight, y, rows, r, dim, eps, block, num_warps=4
        )
    else:
        _gated_rmsnorm_kernel[(rows,)](x, z, weight, y, dim, eps, block, num_warps=4)
    return y


def _gated_rmsnorm_projected(x, packed, z_offset, heads, weight, eps):
    """Apply per-head gated RMSNorm directly from the fused projection's strided output."""
    dim = x.shape[-1]
    batch, time, _ = packed.shape
    if triton is None or not x.is_cuda:
        z = packed[..., z_offset:z_offset + heads * dim].reshape(-1, dim)
        return gated_rmsnorm(x, z, weight, eps)
    y = torch.empty_like(x)
    block = triton.next_power_of_2(dim)
    _gated_rmsnorm_packed_kernel[(batch * time * heads,)](
        x, packed, weight, y, time, heads, dim, z_offset,
        packed.stride(0), packed.stride(1), eps, block, num_warps=4,
    )
    return y


def _qk_norm_rope(x, w, cos, sin, dims, out=None):
    """Normalize each q/k head and apply partial RoPE, writing [B, H, T, D] directly."""
    batch, time, heads, dim = x.shape
    y = out if out is not None else torch.empty((batch, heads, time, dim), device=x.device, dtype=x.dtype)
    block = triton.next_power_of_2(dim)
    _qk_norm_rope_kernel[(batch * time * heads,)](
        x, w, cos, sin, y,
        time, heads, dim, dims.rotary_dim, dims.eps,
        x.stride(0), x.stride(1), x.stride(2), cos.stride(0),
        y.stride(0), y.stride(1), y.stride(2),
        block, num_warps=4,
    )
    return y


def _gate_mul_out(out, gate, dims):
    """Fuse the attention output-gate sigmoid and multiply into [B, T, H*D]."""
    batch, heads, time, dim = out.shape
    y = torch.empty((batch, time, heads, dim), device=out.device, dtype=out.dtype)
    block = triton.next_power_of_2(dim)
    _gate_mul_out_kernel[(batch * time * heads,)](
        out, gate, y, time, heads, dim,
        out.stride(0), out.stride(1), out.stride(2),
        gate.stride(0), gate.stride(1), gate.stride(2),
        block, num_warps=4,
    )
    return y.reshape(batch, time, heads * dim)


def _attn_prefill(q, k, v, scale):
    """Match head counts so SDPA can use memory-efficient attention even on Turing."""
    heads, kv_heads = q.shape[1], k.shape[1]
    if kv_heads != heads:
        repeat = heads // kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)


def _grouped_attn_decode(q, k, v, scale):
    """Single-token grouped-query attention without expanding the KV heads."""
    batch, heads, _, dim = q.shape
    kv_heads = k.shape[1]
    groups = heads // kv_heads
    qg = q.reshape(batch, kv_heads, groups, dim) * scale
    scores = torch.matmul(qg, k.transpose(-2, -1))
    p = torch.softmax(scores, dim=-1)
    out = torch.matmul(p, v)
    return out.reshape(batch, heads, 1, dim)


def _pack_gemv(weight):
    """Build a secondary W8 copy for single-vector projections, with bounded scratch."""
    rows, width = weight.shape
    if triton is None or not weight.is_cuda or width != 1024 or rows % 16:
        return None
    group = 32
    quant = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty((rows, width // group), device=weight.device, dtype=torch.float32)
    for start in range(0, rows, 8192):
        tile = slice(start, start + 8192)
        w = weight[tile].view(-1, width // group, group).float()
        scale = w.abs().amax(-1).clamp_min_(1e-12).div_(127)
        scales[tile].copy_(scale)
        quant[tile].copy_(w.div_(scale[..., None]).round_().clamp_(-127, 127).flatten(1))
    return quant, scales


def _project(x, weight, packed):
    if packed is None or x.numel() != weight.shape[1]:
        return F.linear(x, weight)
    rows, width = weight.shape
    quant, scales = packed
    y = x.new_empty((*x.shape[:-1], rows))
    tile = 16 if rows >= 16384 else 8
    _grouped_gemv_kernel[(rows // tile,)](
        x, quant, scales, y, width, tile, width // scales.shape[1], num_warps=8
    )
    return y


class _FusedGDNProjectionModel(Qwen35):
    """Qwen pipeline with fused projections, fp16 CUDA weights and fused norm/MLP kernels."""

    def __init__(self, weights, dims, use_fp16=None):
        if use_fp16 is None:
            use_fp16 = weights["embed_tokens.weight"].is_cuda
        if use_fp16:
            weights = {name: tensor.to(torch.float16) for name, tensor in weights.items()}
        super().__init__(weights, dims)
        d = self.dims
        self.gdn_projection_sizes = (d.conv_dim, d.lin_heads * d.lin_dv, d.lin_heads, d.lin_heads)
        self.attn_q_dim = d.n_heads * 2 * d.head_dim
        self.attn_kv_dim = d.n_kv_heads * d.head_dim
        for layer in self.layers:
            if layer["type"] == "linear_attention":
                layer["gdn_projection"] = torch.cat(
                    (layer["qkv"], layer["z"], layer["b"], layer["a"]), dim=0
                ).contiguous()
                for key in ("qkv", "z", "b", "a"):
                    layer.pop(key)
            else:
                layer["attn_qkv"] = torch.cat((layer["q"], layer["k"], layer["v"]), dim=0).contiguous()
                for key in ("q", "k", "v"):
                    layer.pop(key)
            layer["gate_up"] = torch.cat((layer["gate"], layer["up"]), dim=0).contiguous()
            layer.pop("gate")
            layer.pop("up")
            layer["gate_up_w8"] = _pack_gemv(layer["gate_up"])
        self._lm_w8 = _pack_gemv(self.embed)
        self._cos = None
        self._sin = None

    def prepare_positions(self, max_len):
        if self._cos is not None and self._cos.shape[0] >= max_len:
            return
        pos = torch.arange(max_len, device=self.device, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos = emb.cos().to(self.dtype)
        self._sin = emb.sin().to(self.dtype)

    def _norm_flat(self, x, w):
        if triton is None or not x.is_cuda:
            return rmsnorm_zc(x, w, self.dims.eps)
        dim = w.numel()
        rows = x.numel() // dim
        x2 = x.reshape(rows, dim)
        y = torch.empty((rows, dim), device=x.device, dtype=x.dtype)
        block = triton.next_power_of_2(dim)
        _rmsnorm_zc_kernel[(rows,)](
            x2, w, y, 1, rows, dim, self.dims.eps, 0, x2.stride(0), 0, dim, 0, block, num_warps=4
        )
        return y.view_as(x)

    def _add_norm(self, h, update, weight):
        dim = h.shape[-1]
        if triton is None or not h.is_cuda or dim != 1024:
            h = h + update
            return h, self._norm_flat(h, weight)
        y = torch.empty_like(h)
        _add_norm_kernel[(h.numel() // dim,)](
            h, update, weight, y, dim, self.dims.eps, num_warps=4
        )
        return h, y

    def _mlp(self, x, L):
        d = self.dims
        packed = _project(x, L["gate_up"], L["gate_up_w8"])
        if triton is None or not x.is_cuda:
            gate, up = packed.split(d.intermediate, dim=-1)
            return F.silu(gate) * up
        batch, time, _ = x.shape
        rows = batch * time
        inter = d.intermediate
        gu = torch.empty((rows, inter), device=x.device, dtype=x.dtype)
        block = 1024
        _silu_mul_packed_kernel[(rows, triton.cdiv(inter, block))](
            packed, gu, inter, block, num_warps=4
        )
        return gu.view(batch, time, inter)

    def _attn(self, i, L, x, cache, cos, sin, pos0, decode):
        d = self.dims
        B, T, _ = x.shape
        packed = F.linear(x, L["attn_qkv"])
        q_dim, kv_dim = self.attn_q_dim, self.attn_kv_dim
        qg = packed[:, :, :q_dim].view(B, T, d.n_heads, 2 * d.head_dim)
        q_in, gate = qg[..., :d.head_dim], qg[..., d.head_dim:]
        k_in = packed[:, :, q_dim:q_dim + kv_dim].view(B, T, d.n_kv_heads, d.head_dim)
        k_slot = cache.k[i][:, :, pos0:pos0 + T]
        v_slot = cache.v[i][:, :, pos0:pos0 + T]
        if triton is not None and x.is_cuda:
            q = _qk_norm_rope(q_in, L["q_norm"], cos, sin, d)
            k = _qk_norm_rope(k_in, L["k_norm"], cos, sin, d, out=k_slot)
        else:
            q = rmsnorm_zc(q_in, L["q_norm"], d.eps).transpose(1, 2)
            k = rmsnorm_zc(k_in, L["k_norm"], d.eps).transpose(1, 2)
            rd = d.rotary_dim
            c, s = cos[None, None], sin[None, None]
            q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
            k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        v = packed[:, :, q_dim + kv_dim:].view(B, T, d.n_kv_heads, d.head_dim).transpose(1, 2)
        if triton is None or not x.is_cuda:
            cache.k[i][:, :, pos0:pos0 + T] = k
        v_slot.copy_(v)
        scale = d.head_dim ** -0.5
        # The persistent K/V cache is populated before use, including during graph replay.
        if x.is_cuda and not decode:
            out = _attn_prefill(q, k, v_slot, scale)
        elif triton is not None and x.is_cuda and decode:
            K, V = cache.k[i][:, :, :pos0 + T], cache.v[i][:, :, :pos0 + T]
            out = _grouped_attn_decode(q, K, V, scale)
        else:
            K, V = cache.k[i][:, :, :pos0 + T], cache.v[i][:, :, :pos0 + T]
            out = F.scaled_dot_product_attention(
                q, K, V, is_causal=not decode, enable_gqa=True, scale=scale
            )
        if triton is not None and x.is_cuda:
            out = _gate_mul_out(out, gate, d)
        else:
            out = out.transpose(1, 2).reshape(B, T, -1)
            out = out * torch.sigmoid(gate.reshape(B, T, -1))
        return F.linear(out, L["o"])

    def _gdn(self, i, L, x, cache, slots, decode):
        d = self.dims
        B, T, _ = x.shape
        packed = F.linear(x, L["gdn_projection"])
        qkv, z, b, a = packed.split(self.gdn_projection_sizes, dim=-1)
        if not decode:
            qkv, conv_new = slots.conv1d_prefill(qkv, L["conv_w"])
            o, ssm_new = slots.gdn_prefill(qkv, a, b, L["A_log"], L["dt_bias"])
            if getattr(cache, "fixed_state", False):
                cache.conv[i].copy_(conv_new)
                cache.ssm[i].copy_(ssm_new)
            else:
                cache.conv[i] = conv_new
                cache.ssm[i] = ssm_new
        else:
            q1 = slots.conv1d_decode(qkv[:, 0], cache.conv[i], L["conv_w"])
            o = slots.gdn_decode(q1, a[:, 0], b[:, 0], L["A_log"], L["dt_bias"], cache.ssm[i])
        y = _gated_rmsnorm_projected(
            o.reshape(-1, d.lin_dv), packed, d.conv_dim, d.lin_heads, L["norm_w"], d.eps
        )
        return F.linear(y.reshape(B, T, -1), L["out"])

    @torch.no_grad()
    def forward(self, ids, cache, slots, all_logits=False):
        d = self.dims
        B, T = ids.shape
        pos0 = cache.length
        decode = pos0 > 0
        assert not decode or T == 1, "decode steps take exactly one token per sequence"
        assert pos0 + T <= cache.max_len
        h = F.embedding(ids, self.embed)
        if self._cos is None or self._cos.shape[0] < pos0 + T:
            self.prepare_positions(pos0 + T)
        cos = self._cos[pos0:pos0 + T]
        sin = self._sin[pos0:pos0 + T]
        x = self._norm_flat(h, self.layers[0]["in_norm"])
        for i, L in enumerate(self.layers):
            x = self._gdn(i, L, x, cache, slots, decode) if L["type"] == "linear_attention" else \
                self._attn(i, L, x, cache, cos, sin, pos0, decode)
            h, x = self._add_norm(h, x, L["post_norm"])
            x = F.linear(self._mlp(x, L), L["down"])
            last = i + 1 == len(self.layers)
            if last and not all_logits:
                # Only the last position needs final normalization and vocabulary projection.
                x = self._norm_flat(h[:, -1:] + x[:, -1:], self.final_norm)
            else:
                norm = self.final_norm if last else self.layers[i + 1]["in_norm"]
                h, x = self._add_norm(h, x, norm)
        cache.length += T
        return _project(x, self.embed, self._lm_w8)


class Backbone(SlotBackbone):
    """Submission backbone that fuses projections and runs the whole pipeline in fp16 on CUDA."""

    _MAX_STATES = 2
    _MAX_GRAPH_KEYS = 4
    _MAX_GRAPH_STEPS = 128

    def __init__(self, weights, dims):
        self.slots = Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm)
        self.cache = None
        self.model = _FusedGDNProjectionModel(weights, dims)
        self._decode_states = {}
        self._current_key = None

    def _invalidate_graphs(self):
        for st in self._decode_states.values():
            st["graphs"] = []
            st["out"] = None
            st["pool"] = None
            st["prefills"] = 0
            st["disabled"] = False

    def _capture_graphs(self, st, cache, prompt_len, steps):
        cache.length = prompt_len
        try:
            if st["pool"] is None:
                st["pool"] = torch.cuda.graph_pool_handle()
            if st["out"] is None:
                st["out"] = torch.empty(
                    (cache.batch, 1, self.model.dims.vocab), device=self.model.device, dtype=self.model.dtype
                )
            graphs = []
            for s in range(min(steps, self._MAX_GRAPH_STEPS)):
                cache.length = prompt_len + s
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=st["pool"]):
                    out = self.model.forward(st["ids"][:, None], cache, self.slots)
                    st["out"].copy_(out)
                graphs.append(graph)
                del out
            st["graphs"] = graphs
        except Exception as exc:
            st["graphs"] = []
            st["out"] = None
            st["disabled"] = True
            st["error"] = repr(exc)
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        finally:
            cache.length = prompt_len

    def prefill(self, input_ids, max_len):
        batch, prompt_len = input_ids.shape
        steps = max_len - prompt_len
        self.cache = None
        self._current_key = None
        old_cos = self.model._cos
        self.model.prepare_positions(max_len)
        if old_cos is not None and self.model._cos is not old_cos:
            self._invalidate_graphs()
        if steps <= 0 or not input_ids.is_cuda:
            self.cache = self.model.new_cache(batch, max_len)
            return self.model.forward(input_ids, self.cache, self.slots)[:, -1]
        key = (batch, max_len, prompt_len)
        st = self._decode_states.get(key)
        if st is None:
            if len(self._decode_states) >= self._MAX_STATES:
                for old_key in list(self._decode_states):
                    if old_key != key:
                        del self._decode_states[old_key]
                        break
            cache = self.model.new_cache(batch, max_len)
            cache.fixed_state = True
            d = self.model.dims
            for i in d.gdn_layers:
                cache.conv[i] = torch.empty(
                    (batch, d.conv_dim, d.conv_k), device=self.model.device, dtype=self.model.dtype
                )
                cache.ssm[i] = torch.empty(
                    (batch, d.lin_heads, d.lin_dv, d.lin_dv), device=self.model.device, dtype=torch.float32
                )
            st = {
                "cache": cache, "graphs": [], "prefills": 0, "decodes": 0, "disabled": False,
                "ids": torch.zeros(batch, dtype=torch.int64, device=self.model.device),
                "out": None, "pool": None, "prompt_len": prompt_len,
            }
            self._decode_states[key] = st
        cache = st["cache"]
        cache.length = 0
        self.cache = cache
        self._current_key = key
        logits = self.model.forward(input_ids, cache, self.slots)[:, -1]
        st["prefills"] += 1
        if (not st["disabled"] and not st["graphs"] and st["prefills"] >= 2 and st["decodes"] > 0
                and sum(1 for s in self._decode_states.values() if s["graphs"]) < self._MAX_GRAPH_KEYS):
            self._capture_graphs(st, cache, prompt_len, steps)
        cache.length = prompt_len
        return logits

    def decode(self, input_ids):
        st = self._decode_states.get(self._current_key) if self._current_key is not None else None
        if st is not None and st["graphs"] and self.cache is st["cache"]:
            step = self.cache.length - st["prompt_len"]
            if 0 <= step < len(st["graphs"]):
                st["ids"].copy_(input_ids)
                st["graphs"][step].replay()
                self.cache.length += 1
                return st["out"][:, 0]
        if st is not None:
            st["decodes"] += 1
        return self.model.forward(input_ids[:, None], self.cache, self.slots)[:, -1]
