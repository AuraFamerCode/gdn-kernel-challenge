"""Regression tests for the submission wrappers and CUDA Triton kernels.

Run from the project root with:
    python -m unittest discover -s submission -p 'test_*.py'

CPU tests always run. GPU tests are skipped unless both CUDA and Triton are available.
"""
import unittest

import torch

from gdnbench import reference
from gdnbench.backbone import SlotBackbone
from gdnbench.config import Dims
from gdnbench.settings import TOLERANCES
from gdnbench.slots import baseline_slots
from solution import (
    Backbone as SubmissionBackbone,
    conv1d_decode,
    conv1d_prefill,
    gdn_decode,
    gdn_prefill,
    gated_rmsnorm,
    triton,
)


_HAS_TRITON_CUDA = torch.cuda.is_available() and triton is not None


def _errors(actual, expected):
    diff = actual.float() - expected.float()
    denom_l2 = expected.float().norm().clamp_min(1e-30)
    denom_max = expected.float().abs().max().clamp_min(1e-30)
    return (diff.norm() / denom_l2).item(), (diff.abs().max() / denom_max).item()


class CpuFallbackTests(unittest.TestCase):
    def test_all_slots_fall_back_to_references(self):
        torch.manual_seed(19)
        x = torch.randn(2, 5, 12, dtype=torch.bfloat16)
        weight = torch.randn(12, 4, dtype=torch.bfloat16)
        y, state = conv1d_prefill(x, weight)
        expected_y, expected_state = reference.conv1d_prefill(x, weight)
        self.assertTrue(torch.equal(y, expected_y))
        self.assertTrue(torch.equal(state, expected_state))

        x_decode = torch.randn(3, 12, dtype=torch.bfloat16)
        initial_conv = torch.randn(3, 12, 4, dtype=torch.bfloat16)
        actual_conv = initial_conv.clone()
        expected_conv = initial_conv.clone()
        y = conv1d_decode(x_decode, actual_conv, weight)
        expected_y = reference.conv1d_decode(x_decode, expected_conv, weight)
        self.assertTrue(torch.equal(y, expected_y))
        self.assertTrue(torch.equal(actual_conv, expected_conv))

        batch, time, heads, dim = 2, 37, 2, 4
        qkv = torch.randn(batch, time, 3 * heads * dim, dtype=torch.bfloat16)
        a = torch.randn(batch, time, heads, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        a_log, dt_bias = torch.randn(heads), torch.randn(heads)
        actual_o, actual_state = gdn_prefill(qkv, a, b, a_log, dt_bias)
        expected_o, expected_state = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
        self.assertTrue(torch.equal(actual_o, expected_o))
        self.assertTrue(torch.equal(actual_state, expected_state))

        qkv_decode = torch.randn(batch, 3 * heads * dim, dtype=torch.bfloat16)
        a_decode = torch.randn(batch, heads, dtype=torch.bfloat16)
        b_decode = torch.randn_like(a_decode)
        initial_ssm = torch.randn(batch, heads, dim, dim)
        actual_ssm, expected_ssm = initial_ssm.clone(), initial_ssm.clone()
        actual_o = gdn_decode(qkv_decode, a_decode, b_decode, a_log, dt_bias, actual_ssm)
        expected_o = reference.gdn_decode(qkv_decode, a_decode, b_decode, a_log, dt_bias, expected_ssm)
        self.assertTrue(torch.equal(actual_o, expected_o))
        self.assertTrue(torch.equal(actual_ssm, expected_ssm))

        x_norm = torch.randn(3, 8, dtype=torch.bfloat16)
        z_norm = torch.randn_like(x_norm)
        norm_weight = torch.randn(8)
        self.assertTrue(torch.equal(
            gated_rmsnorm(x_norm, z_norm, norm_weight, 1e-6),
            reference.gated_rmsnorm(x_norm, z_norm, norm_weight, 1e-6),
        ))

    def test_sequential_prefill_matches_chunked_reference(self):
        torch.manual_seed(23)
        batch, time, heads, dim = 2, 37, 2, 8
        qkv = torch.randn(batch, time, 3 * heads * dim, dtype=torch.bfloat16)
        a = torch.randn(batch, time, heads, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        a_log, dt_bias = torch.randn(heads), torch.randn(heads)
        chunk_o, chunk_state = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
        q, k, v, g, beta = reference.prepare(qkv, a, b, a_log, dt_bias)
        seq_o, seq_state = reference.delta_rule_sequential(q, k, v, g, beta)
        for actual, expected, limits in zip(
            (seq_o, seq_state), (chunk_o, chunk_state), TOLERANCES["gdn_prefill"]
        ):
            rel_l2, max_rel = _errors(actual, expected)
            self.assertLessEqual(rel_l2, limits[0])
            self.assertLessEqual(max_rel, limits[1])


class AttentionMathTests(unittest.TestCase):
    def test_expanded_prefill_and_grouped_decode_match_sdpa_cpu(self):
        import solution as sol

        torch.manual_seed(11)
        batch, heads, kv_heads, seq, dim = 2, 4, 2, 37, 32
        q = torch.randn(batch, heads, seq, dim) * 0.5
        k = torch.randn(batch, kv_heads, seq, dim) * 0.5
        v = torch.randn_like(k)
        actual = sol._attn_prefill(q, k, v, dim ** -0.5)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True, scale=dim ** -0.5
        )
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

        q_dec = q[:, :, :1]
        actual_dec = sol._grouped_attn_decode(q_dec, k, v, dim ** -0.5)
        expected_dec = torch.nn.functional.scaled_dot_product_attention(
            q_dec, k, v, enable_gqa=True, scale=dim ** -0.5
        )
        torch.testing.assert_close(actual_dec, expected_dec, rtol=1e-2, atol=1e-2)


class FusedProjectionBackboneTests(unittest.TestCase):
    @staticmethod
    def _weights(dims):
        torch.manual_seed(43)

        def rand(shape, dtype=torch.bfloat16):
            return (torch.randn(shape) * 0.1).to(dtype)

        weights = {
            "embed_tokens.weight": rand((dims.vocab, dims.hidden)),
            "norm.weight": rand((dims.hidden,)),
        }
        for i, layer_type in enumerate(dims.layer_types):
            prefix = f"layers.{i}."
            weights[prefix + "input_layernorm.weight"] = rand((dims.hidden,))
            weights[prefix + "post_attention_layernorm.weight"] = rand((dims.hidden,))
            weights[prefix + "mlp.gate_proj.weight"] = rand((dims.intermediate, dims.hidden))
            weights[prefix + "mlp.up_proj.weight"] = rand((dims.intermediate, dims.hidden))
            weights[prefix + "mlp.down_proj.weight"] = rand((dims.hidden, dims.intermediate))
            if layer_type == "linear_attention":
                q = prefix + "linear_attn."
                weights[q + "in_proj_qkv.weight"] = rand((dims.conv_dim, dims.hidden))
                weights[q + "in_proj_z.weight"] = rand((dims.lin_heads * dims.lin_dv, dims.hidden))
                weights[q + "in_proj_b.weight"] = rand((dims.lin_heads, dims.hidden))
                weights[q + "in_proj_a.weight"] = rand((dims.lin_heads, dims.hidden))
                weights[q + "out_proj.weight"] = rand((dims.hidden, dims.lin_heads * dims.lin_dv))
                weights[q + "conv1d.weight"] = rand((dims.conv_dim, 1, dims.conv_k))
                weights[q + "A_log"] = rand((dims.lin_heads,), torch.float32)
                weights[q + "dt_bias"] = rand((dims.lin_heads,), torch.float32)
                weights[q + "norm.weight"] = rand((dims.lin_dv,), torch.float32)
            else:
                q = prefix + "self_attn."
                weights[q + "q_proj.weight"] = rand((dims.n_heads * 2 * dims.head_dim, dims.hidden))
                weights[q + "k_proj.weight"] = rand((dims.n_kv_heads * dims.head_dim, dims.hidden))
                weights[q + "v_proj.weight"] = rand((dims.n_kv_heads * dims.head_dim, dims.hidden))
                weights[q + "o_proj.weight"] = rand((dims.hidden, dims.n_heads * dims.head_dim))
                weights[q + "q_norm.weight"] = rand((dims.head_dim,))
                weights[q + "k_norm.weight"] = rand((dims.head_dim,))
        return weights

    def test_fused_gdn_projections_match_slot_backbone_prefill_and_decode(self):
        dims = Dims(
            hidden=8, n_layers=2, layer_types=("linear_attention", "full_attention"),
            vocab=19, intermediate=12, eps=1e-6, n_heads=2, n_kv_heads=2,
            head_dim=4, rotary_dim=4, rope_theta=10000.0,
            lin_heads=2, lin_dk=2, lin_dv=2, conv_k=3,
        )
        weights = self._weights(dims)
        baseline = SlotBackbone(weights, dims, baseline_slots())
        submission = SubmissionBackbone(weights, dims)
        prompt = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

        expected = baseline.prefill(prompt, 7)
        actual = submission.prefill(prompt, 7)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
        for layer in dims.gdn_layers:
            torch.testing.assert_close(
                submission.cache.ssm[layer], baseline.cache.ssm[layer], rtol=2e-2, atol=2e-2
            )

        next_tokens = torch.tensor([9, 10])
        expected = baseline.decode(next_tokens)
        actual = submission.decode(next_tokens)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)


@unittest.skipUnless(_HAS_TRITON_CUDA, "requires CUDA and Triton")
class TritonKernelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.device = "cuda"
        self.channels, self.heads, self.dim = 6144, 16, 128

    def assert_tolerance(self, actual, expected, slot, output_index):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.isfinite(actual.float()).all().item())
        limits = TOLERANCES[slot][output_index]
        rel_l2, max_rel = _errors(actual, expected)
        self.assertLessEqual(rel_l2, limits[0], (slot, output_index, rel_l2, limits))
        self.assertLessEqual(max_rel, limits[1], (slot, output_index, max_rel, limits))

    def test_fused_projection_backbone_on_cuda(self):
        dims = Dims(
            hidden=8, n_layers=2, layer_types=("linear_attention", "full_attention"),
            vocab=19, intermediate=12, eps=1e-6, n_heads=2, n_kv_heads=2,
            head_dim=4, rotary_dim=4, rope_theta=10000.0,
            lin_heads=2, lin_dk=2, lin_dv=2, conv_k=3,
        )
        weights = {
            name: tensor.to(self.device)
            for name, tensor in FusedProjectionBackboneTests._weights(dims).items()
        }
        baseline = SlotBackbone(weights, dims, baseline_slots())
        submission = SubmissionBackbone(weights, dims)
        prompt = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device=self.device)

        expected = baseline.prefill(prompt, 6)
        actual = submission.prefill(prompt, 6)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
        next_tokens = torch.tensor([9, 10], device=self.device)
        expected = baseline.decode(next_tokens)
        actual = submission.decode(next_tokens)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)

    def test_conv1d_prefill_short_and_odd_lengths(self):
        weight = torch.randn(self.channels, 4, device=self.device, dtype=torch.bfloat16)
        for time in (1, 3, 37):
            x = torch.randn(2, time, self.channels, device=self.device, dtype=torch.bfloat16)
            actual_y, actual_state = conv1d_prefill(x, weight)
            expected_y, expected_state = reference.conv1d_prefill(x, weight)
            self.assert_tolerance(actual_y, expected_y, "conv1d_prefill", 0)
            self.assertTrue(torch.equal(actual_state, expected_state))

    def test_cuda_graph_decode_matches_eager(self):
        dims = Dims(
            hidden=8, n_layers=2, layer_types=("linear_attention", "full_attention"),
            vocab=19, intermediate=12, eps=1e-6, n_heads=2, n_kv_heads=2,
            head_dim=4, rotary_dim=4, rope_theta=10000.0,
            lin_heads=2, lin_dk=2, lin_dv=2, conv_k=3,
        )
        weights = {
            name: tensor.to(self.device)
            for name, tensor in FusedProjectionBackboneTests._weights(dims).items()
        }
        baseline = SlotBackbone(weights, dims, baseline_slots())
        submission = SubmissionBackbone(weights, dims)
        prompt = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device=self.device)
        tok0 = torch.tensor([9, 10], device=self.device)
        tok1 = torch.tensor([11, 12], device=self.device)

        expected = baseline.prefill(prompt, 6)
        actual = submission.prefill(prompt, 6)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
        expected = baseline.decode(tok0)
        actual = submission.decode(tok0)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)

        expected = baseline.prefill(prompt, 6)
        actual = submission.prefill(prompt, 6)
        graphs = [g for st in submission._decode_states.values() for g in st["graphs"]]
        self.assertEqual(len(graphs), 2, [st.get("error") for st in submission._decode_states.values()])
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
        for token in (tok0, tok1):
            expected = baseline.decode(token)
            actual = submission.decode(token)
            torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)

    def test_grouped_int8_gemv_and_batched_fallback(self):
        import solution as sol

        for rows in (128, 16400):
            weight = torch.randn(rows, 1024, device=self.device, dtype=torch.float16) * 0.02
            weight[0].zero_()
            original = weight.clone()
            quant, scales = sol._pack_gemv(weight)
            self.assertTrue(torch.equal(weight, original))
            self.assertTrue(torch.isfinite(scales).all())
            self.assertTrue(torch.equal(quant[0], torch.zeros_like(quant[0])))
            dequant = (quant.view(rows, -1, 32).float() * scales[..., None]).flatten(1)
            for batch in (1, 2):
                x = torch.randn(batch, 1, 1024, device=self.device, dtype=weight.dtype)
                y = sol._project(x, weight, (quant, scales))
                ref = torch.nn.functional.linear(x, weight)
                if batch == 1:
                    expected = torch.nn.functional.linear(x.float(), dequant).half()
                    torch.testing.assert_close(y, expected, rtol=2e-3, atol=1e-3)
                    self.assertLess(_errors(y, ref)[0], 0.01)
                else:
                    self.assertTrue(torch.equal(y, ref))

    def test_fused_residual_norm_preserves_fp16_add(self):
        import solution as sol
        from gdnbench.model import rmsnorm_zc

        for rows in (1, 37, 4096):
            h = torch.randn(rows, 1024, device=self.device, dtype=torch.float16)
            update = torch.randn_like(h)
            weight = torch.randn(1024, device=self.device, dtype=torch.float16)
            expected = h + update
            y = torch.empty_like(h)
            sol._add_norm_kernel[(rows,)](h, update, weight, y, 1024, 1e-6, num_warps=4)
            self.assertTrue(torch.equal(h, expected))
            torch.testing.assert_close(y, rmsnorm_zc(expected, weight, 1e-6), rtol=2e-3, atol=1e-3)

    def test_rope_writes_only_requested_cache_slice(self):
        import types
        import solution as sol

        dims = types.SimpleNamespace(rotary_dim=64, eps=1e-6)
        cache = torch.full((3, 2, 88, 256), -99., device=self.device, dtype=torch.float16)
        for pos, length in ((0, 71), (71, 1)):
            packed = torch.randn(3, length, 5120, device=self.device, dtype=cache.dtype)
            k = packed[..., 4096:4608].view(3, length, 2, 256)
            weight = torch.randn(256, device=self.device, dtype=cache.dtype)
            cos = torch.randn(length, 64, device=self.device, dtype=cache.dtype)
            sin = torch.randn_like(cos)
            ref = cache.clone()
            ref[:, :, pos:pos + length] = sol._qk_norm_rope(k, weight, cos, sin, dims)
            sol._qk_norm_rope(k, weight, cos, sin, dims, out=cache[:, :, pos:pos + length])
            self.assertTrue(torch.equal(cache, ref))

    def test_expanded_attn_prefill_matches_sdpa(self):
        import solution as sol

        torch.manual_seed(5)
        batch, heads, kv_heads, seq, dim = 2, 4, 2, 70, 256
        q = torch.randn(batch, heads, seq, dim, device=self.device, dtype=torch.float16)
        k = torch.randn(batch, kv_heads, seq, dim, device=self.device, dtype=torch.float16)
        v = torch.randn_like(k)
        actual = sol._attn_prefill(q, k, v, dim ** -0.5)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True, scale=dim ** -0.5
        )
        rel_l2, max_rel = _errors(actual, expected)
        self.assertLessEqual(rel_l2, 1e-2, (rel_l2, max_rel))
        self.assertLessEqual(max_rel, 2e-2, (rel_l2, max_rel))

    def test_grouped_attn_decode_matches_sdpa(self):
        import solution as sol

        torch.manual_seed(6)
        for pos0 in (37, 0):
            batch, heads, kv_heads, dim, max_len = 3, 4, 2, 64, 80
            q = torch.randn(batch, heads, 1, dim, device=self.device, dtype=torch.float16)
            cache_k = torch.randn(batch, kv_heads, max_len, dim, device=self.device, dtype=torch.float16)
            cache_v = torch.randn_like(cache_k)
            k, v = cache_k[:, :, :pos0 + 1], cache_v[:, :, :pos0 + 1]
            actual = sol._grouped_attn_decode(q, k, v, dim ** -0.5)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, enable_gqa=True, scale=dim ** -0.5
            )
            rel_l2, max_rel = _errors(actual, expected)
            self.assertLessEqual(rel_l2, 1e-2, (pos0, rel_l2, max_rel))
            self.assertLessEqual(max_rel, 2e-2, (pos0, rel_l2, max_rel))

    def test_conv1d_decode_updates_state_exactly(self):
        batch = 3
        x = torch.randn(batch, self.channels, device=self.device, dtype=torch.bfloat16)
        initial = torch.randn(batch, self.channels, 4, device=self.device, dtype=torch.bfloat16)
        weight = torch.randn(self.channels, 4, device=self.device, dtype=torch.bfloat16)
        actual_state, expected_state = initial.clone(), initial.clone()
        actual_y = conv1d_decode(x, actual_state, weight)
        expected_y = reference.conv1d_decode(x, expected_state, weight)
        self.assert_tolerance(actual_y, expected_y, "conv1d_decode", 0)
        self.assertTrue(torch.equal(actual_state, expected_state))

    def test_gdn_prefill_short_prompt_and_state(self):
        batch, time = 1, 37
        qkv = torch.randn(batch, time, self.channels, device=self.device, dtype=torch.bfloat16)
        a = torch.randn(batch, time, self.heads, device=self.device, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        a_log = torch.randn(self.heads, device=self.device) * 0.1
        dt_bias = torch.randn(self.heads, device=self.device) * 0.1
        actual_o, actual_state = gdn_prefill(qkv, a, b, a_log, dt_bias)
        expected_o, expected_state = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
        self.assert_tolerance(actual_o, expected_o, "gdn_prefill", 0)
        self.assert_tolerance(actual_state, expected_state, "gdn_prefill", 1)

    def test_gdn_prefill_chunked_matches_reference(self):
        for batch, time, dtype in ((2, 100, torch.bfloat16), (1, 128, torch.float16), (3, 64, torch.bfloat16)):
            qkv = torch.randn(batch, time, self.channels, device=self.device, dtype=dtype)
            ab_packed = torch.randn(batch, time, self.heads * 3, device=self.device, dtype=dtype)
            a = ab_packed[..., :self.heads]
            b = ab_packed[..., self.heads:2 * self.heads]
            a_log = torch.randn(self.heads, device=self.device) * 0.1
            dt_bias = torch.randn(self.heads, device=self.device) * 0.1
            actual_o, actual_state = gdn_prefill(qkv, a, b, a_log, dt_bias)
            expected_o, expected_state = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
            self.assert_tolerance(actual_o, expected_o, "gdn_prefill", 0)
            self.assert_tolerance(actual_state, expected_state, "gdn_prefill", 1)

    def test_gdn_prefill_chunked_dense_decay_matches_reference(self):
        batch, time = 1, 128
        qkv = torch.randn(batch, time, self.channels, device=self.device, dtype=torch.float16) * 2
        a = torch.full((batch, time, self.heads), -20.0, device=self.device, dtype=torch.float16)
        b = torch.full((batch, time, self.heads), 3.0, device=self.device, dtype=torch.float16)
        a_log = torch.zeros(self.heads, device=self.device)
        dt_bias = torch.zeros(self.heads, device=self.device)
        actual_o, actual_state = gdn_prefill(qkv, a, b, a_log, dt_bias)
        expected_o, expected_state = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
        self.assert_tolerance(actual_o, expected_o, "gdn_prefill", 0)
        self.assert_tolerance(actual_state, expected_state, "gdn_prefill", 1)

    def test_gdn_decode_state_and_output(self):
        batch = 3
        qkv = torch.randn(batch, self.channels, device=self.device, dtype=torch.bfloat16)
        a = torch.randn(batch, self.heads, device=self.device, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        a_log = torch.randn(self.heads, device=self.device) * 0.1
        dt_bias = torch.randn(self.heads, device=self.device) * 0.1
        initial = torch.randn(batch, self.heads, self.dim, self.dim, device=self.device) * 0.1
        actual_state, expected_state = initial.clone(), initial.clone()
        actual_o = gdn_decode(qkv, a, b, a_log, dt_bias, actual_state)
        expected_o = reference.gdn_decode(qkv, a, b, a_log, dt_bias, expected_state)
        self.assert_tolerance(actual_o, expected_o, "gdn_decode", 0)
        self.assert_tolerance(actual_state, expected_state, "gdn_decode", 1)

    def test_gated_rmsnorm_rows(self):
        x = torch.randn(17, self.dim, device=self.device, dtype=torch.bfloat16)
        z = torch.randn_like(x)
        weight = torch.randn(self.dim, device=self.device)
        actual = gated_rmsnorm(x, z, weight, 1e-6)
        expected = reference.gated_rmsnorm(x, z, weight, 1e-6)
        self.assert_tolerance(actual, expected, "gated_rmsnorm", 0)

    def test_rmsnorm_zc_kernel_handles_batched_and_decode_views(self):
        import solution as sol
        from gdnbench.model import rmsnorm_zc

        for batch, time in ((2, 1), (3, 1), (2, 5)):
            packed = torch.randn(batch, time, 5120, device=self.device, dtype=torch.float16)
            q = packed[:, :, :4096].view(batch, time, 8, 512)[..., :256]
            k = packed[:, :, 4096:4608].view(batch, time, 2, 256)
            for x, heads in ((q, 8), (k, 2)):
                weight = torch.randn(256, device=self.device, dtype=torch.float16)
                y = torch.empty(x.shape, device=self.device, dtype=x.dtype)
                sol._rmsnorm_zc_kernel[(batch * time * heads,)](
                    x, weight, y, heads, time, 256, 1e-6,
                    x.stride(0), x.stride(1), x.stride(2), heads * 256, 256, 256, num_warps=4,
                )
                expected = rmsnorm_zc(x, weight, 1e-6)
                rel_l2, max_rel = _errors(y, expected)
                self.assertLessEqual(rel_l2, 1e-2, (batch, time, heads, rel_l2))
                self.assertLessEqual(max_rel, 2e-2, (batch, time, heads, max_rel))

    def test_silu_mul_packed_kernel(self):
        import solution as sol

        packed = torch.randn(37, 7168, device=self.device, dtype=torch.float16)
        y = torch.empty(37, 3584, device=self.device, dtype=torch.float16)
        sol._silu_mul_packed_kernel[(37, 4)](packed, y, 3584, 1024, num_warps=4)
        expected = torch.nn.functional.silu(packed[:, :3584]) * packed[:, 3584:]
        rel_l2, max_rel = _errors(y, expected)
        self.assertLessEqual(rel_l2, 1e-2, rel_l2)
        self.assertLessEqual(max_rel, 2e-2, max_rel)

    def test_qk_norm_rope_and_gate_kernels(self):
        import types
        import solution as sol
        from gdnbench.model import rmsnorm_zc, rotate_half

        dims = types.SimpleNamespace(rotary_dim=64, eps=1e-6)
        for batch, time in ((2, 7), (2, 1)):
            packed = torch.randn(batch, time, 8 * 2 * 256, device=self.device, dtype=torch.float16)
            qg = packed.view(batch, time, 8, 2 * 256)
            q_in, gate = qg[..., :256], qg[..., 256:]
            weight = torch.randn(256, device=self.device, dtype=torch.float16)
            cos = torch.randn(time, 64, device=self.device, dtype=torch.float16)
            sin = torch.randn_like(cos)
            y = sol._qk_norm_rope(q_in, weight, cos, sin, dims)
            expected = rmsnorm_zc(q_in, weight, 1e-6).transpose(1, 2)
            c, s = cos[None, None], sin[None, None]
            expected = torch.cat(
                (expected[..., :64] * c + rotate_half(expected[..., :64]) * s, expected[..., 64:]),
                dim=-1,
            )
            rel_l2, max_rel = _errors(y, expected)
            self.assertLessEqual(rel_l2, 1e-2, (batch, time, rel_l2))
            self.assertLessEqual(max_rel, 2e-2, (batch, time, max_rel))

            out = torch.randn(batch, 8, time, 256, device=self.device, dtype=torch.float16)
            got = sol._gate_mul_out(out, gate, None)
            expected = out.transpose(1, 2).reshape(batch, time, -1) * torch.sigmoid(
                gate.reshape(batch, time, -1)
            )
            rel_l2, max_rel = _errors(got, expected)
            self.assertLessEqual(rel_l2, 1e-2, (batch, time, rel_l2))
            self.assertLessEqual(max_rel, 2e-2, (batch, time, max_rel))


if __name__ == "__main__":
    unittest.main()
