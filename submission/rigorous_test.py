"""Extended CUDA/Triton stress tests for the GDN Kernel Challenge submission.

Run from the project root on a CUDA machine:
    python submission/rigorous_test.py

Covers boundary shapes, dense-decay stability, strided views, kernel input
mutation checks, hidden-test-sized batches/prompts, CUDA-graph capture/extended
decode, and graph reuse across repeated prefills.
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "submission"))

import solution as sol  # noqa: E402
from gdnbench import reference  # noqa: E402
from gdnbench import load_dims, model_path  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.model import Qwen35  # noqa: E402
from gdnbench.settings import TOLERANCES  # noqa: E402
from gdnbench.slots import baseline_slots  # noqa: E402


FAILURES = []


def check(condition, message):
    if not condition:
        FAILURES.append(message)
        print("FAIL:", message, flush=True)


def errors(actual, expected):
    diff = actual.float() - expected.float()
    denom_l2 = expected.float().norm().clamp_min(1e-30)
    denom_max = expected.float().abs().max().clamp_min(1e-30)
    return (diff.norm() / denom_l2).item(), (diff.abs().max() / denom_max).item()


def check_slot(name, actual, expected, slot, index):
    rel_l2, max_rel = errors(actual, expected)
    tol_l2, tol_max = TOLERANCES[slot][index]
    ok = math.isfinite(rel_l2) and math.isfinite(max_rel) and rel_l2 <= tol_l2 and max_rel <= tol_max
    check(ok, f"{name} [{slot} #{index}] rel_l2={rel_l2:.3e} max_rel={max_rel:.3e} limits={tol_l2:.1e}/{tol_max:.1e}")


def check_tensor_unchanged(name, before, after):
    check(torch.equal(before, after), f"{name} modified its input")


def kernel_stress():
    print("\n=== Kernel boundary and stress tests ===", flush=True)
    device = "cuda"
    H, D, C, K = 16, 128, 6144, 4
    torch.manual_seed(123)

    # conv1d_prefill: boundary lengths, both dtypes, strided inputs
    weight = torch.randn(C, K, device=device, dtype=torch.bfloat16)
    for batch, time in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 7), (3, 37), (1, 63), (1, 64),
                        (1, 65), (2, 127), (4, 512), (1, 4097)]:
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(batch, time, C, device=device, dtype=dtype)
            w = weight.to(dtype)
            y, state = sol.conv1d_prefill(x, w)
            ref_y, ref_state = reference.conv1d_prefill(x, w)
            tag = f"conv1d_prefill B={batch} T={time} {dtype}"
            check_slot(tag, y, ref_y, "conv1d_prefill", 0)
            check(torch.equal(state, ref_state), f"{tag} state mismatch")
    # strided projection view
    packed = torch.randn(2, 33, 8224, device=device, dtype=torch.bfloat16)
    x_view = packed[:, :, :C]
    y, state = sol.conv1d_prefill(x_view, weight)
    ref_y, ref_state = reference.conv1d_prefill(x_view, weight)
    check_slot("conv1d_prefill strided", y, ref_y, "conv1d_prefill", 0)
    check(torch.equal(state, ref_state), "conv1d_prefill strided state mismatch")

    # conv1d_decode: batch boundaries, strided input, exact state, input protection
    for batch in (1, 2, 3, 7, 16, 17, 32, 127, 128, 129, 256):
        x = torch.randn(batch, C, device=device, dtype=torch.bfloat16)
        state0 = torch.randn(batch, C, K, device=device, dtype=torch.bfloat16)
        w = torch.randn(C, K, device=device, dtype=torch.bfloat16)
        s_act, s_ref = state0.clone(), state0.clone()
        x_copy, w_copy = x.clone(), w.clone()
        y = sol.conv1d_decode(x, s_act, w)
        ref_y = reference.conv1d_decode(x, s_ref, w)
        check_slot(f"conv1d_decode B={batch}", y, ref_y, "conv1d_decode", 0)
        check(torch.equal(s_act, s_ref), f"conv1d_decode B={batch} state mismatch")
        check_tensor_unchanged(f"conv1d_decode B={batch} x", x_copy, x)
        check_tensor_unchanged(f"conv1d_decode B={batch} w", w_copy, w)
    packed_dec = torch.randn(5, 8224, device=device, dtype=torch.bfloat16)
    x_dec = packed_dec[:, :C]
    s_act = torch.randn(5, C, K, device=device, dtype=torch.bfloat16)
    s_ref = s_act.clone()
    y = sol.conv1d_decode(x_dec, s_act, weight)
    ref_y = reference.conv1d_decode(x_dec, s_ref, weight)
    check_slot("conv1d_decode strided", y, ref_y, "conv1d_decode", 0)
    check(torch.equal(s_act, s_ref), "conv1d_decode strided state mismatch")

    # gated_rmsnorm: row thresholds, dtypes, D variants, packed path
    for rows in (1, 7, 15, 16, 17, 1023, 1024, 1025, 4096, 65537):
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(rows, D, device=device, dtype=dtype)
            z = torch.randn_like(x)
            w = torch.randn(D, device=device, dtype=torch.float32)
            y = sol.gated_rmsnorm(x, z, w, 1e-6)
            ref_y = reference.gated_rmsnorm(x, z, w, 1e-6)
            check_slot(f"gated_rmsnorm N={rows} {dtype}", y, ref_y, "gated_rmsnorm", 0)
    for rows, dim in ((1500, 64), (1500, 256), (1100, 512)):
        x = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
        z = torch.randn_like(x)
        w = torch.randn(dim, device=device, dtype=torch.float32)
        y = sol.gated_rmsnorm(x, z, w, 1e-6)
        ref_y = reference.gated_rmsnorm(x, z, w, 1e-6)
        check_slot(f"gated_rmsnorm N={rows} D={dim}", y, ref_y, "gated_rmsnorm", 0)

    # gdn_prefill: chunked boundaries, dense decay, strided gates, fp16/bf16, long T
    for batch, time, dtype, dense in [
        (1, 64, torch.bfloat16, False), (2, 64, torch.float16, False),
        (1, 65, torch.bfloat16, False), (3, 127, torch.float16, False),
        (2, 300, torch.bfloat16, False), (4, 512, torch.float16, False),
        (1, 1024, torch.bfloat16, False), (1, 4096, torch.bfloat16, False),
        (2, 129, torch.float16, True), (1, 257, torch.bfloat16, True),
    ]:
        qkv = torch.randn(batch, time, C, device=device, dtype=dtype)
        a = torch.randn(batch, time, H, device=device, dtype=dtype)
        b = torch.randn_like(a)
        if dense:
            a.fill_(-20.0)
            b.fill_(3.0)
        a_log = torch.randn(H, device=device, dtype=torch.float32) * 0.3
        dt_bias = torch.randn(H, device=device, dtype=torch.float32) * 0.3
        if dense:
            a_log.zero_()
            dt_bias.zero_()
        o, s = sol.gdn_prefill(qkv, a, b, a_log, dt_bias)
        ref_o, ref_s = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
        tag = f"gdn_prefill B={batch} T={time} {dtype} dense={dense}"
        check(torch.isfinite(o.float()).all().item() and torch.isfinite(s).all().item(), f"{tag} non-finite")
        check_slot(tag, o, ref_o, "gdn_prefill", 0)
        check_slot(tag, s, ref_s, "gdn_prefill", 1)
    # strided a/b views from a fused projection layout
    packed = torch.randn(2, 130, 8224, device=device, dtype=torch.float16)
    qkv = packed[:, :, :C].contiguous()
    a = packed[:, :, C + 2048:C + 2048 + H]
    b = packed[:, :, C + 2048 + H:C + 2048 + 2 * H]
    a_log = torch.randn(H, device=device) * 0.3
    dt_bias = torch.randn(H, device=device) * 0.3
    o, s = sol.gdn_prefill(qkv, a, b, a_log, dt_bias)
    ref_o, ref_s = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
    check_slot("gdn_prefill strided a/b", o, ref_o, "gdn_prefill", 0)
    check_slot("gdn_prefill strided a/b", s, ref_s, "gdn_prefill", 1)

    # gdn_decode: batch thresholds, zero/large states, input protection
    for batch in (1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256):
        qkv = torch.randn(batch, C, device=device, dtype=torch.bfloat16)
        a = torch.randn(batch, H, device=device, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        a_log = torch.randn(H, device=device) * 0.3
        dt_bias = torch.randn(H, device=device) * 0.3
        for scale in (0.0, 0.1, 1.0):
            state0 = torch.randn(batch, H, D, D, device=device, dtype=torch.float32) * scale
            state_act, state_ref = state0.clone(), state0.clone()
            qkv_copy, a_copy, b_copy = qkv.clone(), a.clone(), b.clone()
            o = sol.gdn_decode(qkv, a, b, a_log, dt_bias, state_act)
            ref_o = reference.gdn_decode(qkv, a, b, a_log, dt_bias, state_ref)
            tag = f"gdn_decode B={batch} scale={scale}"
            check_slot(tag, o, ref_o, "gdn_decode", 0)
            check_slot(tag, state_act, state_ref, "gdn_decode", 1)
            check_tensor_unchanged(f"{tag} qkv", qkv_copy, qkv)
            check_tensor_unchanged(f"{tag} a", a_copy, a)
            check_tensor_unchanged(f"{tag} b", b_copy, b)


def compare_logits(lb, ls):
    mine = ls.argmax(-1)
    tie = lb.gather(-1, mine[:, None])[:, 0] == lb.max(-1).values
    strict = lb.argmax(-1) == mine
    a = F.log_softmax(lb.double(), -1)
    b = F.log_softmax(ls.double(), -1)
    kl = (a.exp() * (a - b)).sum(-1)
    finite = bool(torch.isfinite(ls.float()).all().item())
    return tie, strict, kl, finite


class BackboneStress:
    def __init__(self, base, sub, dims, tokens):
        self.base = base
        self.sub = sub
        self.dims = dims
        self.tokens = tokens
        self.agree = []
        self.strict = []
        self.kls = []
        self.all_finite = True

    def add(self, lb, ls, tag):
        tie, strict, kl, finite = compare_logits(lb, ls)
        self.agree.append(tie)
        self.strict.append(strict)
        self.kls.append(kl)
        self.all_finite &= finite
        return tie, kl

    def report(self, tag, start):
        tie = torch.cat(self.agree[start:]).float()
        kl = torch.cat(self.kls[start:])
        print(f"  {tag}: positions={tie.numel()} top1={tie.mean().item():.4f} "
              f"kl_mean={kl.mean().item():.3e} kl_max={kl.max().item():.3e}", flush=True)
        min_top1 = 0.95 if tie.numel() >= 50 else 0.75
        check(bool(tie.mean().item() >= min_top1), f"{tag} top1 {tie.mean().item():.4f} < {min_top1}")
        check(bool(kl.mean().item() <= 1e-2), f"{tag} KL {kl.mean().item():.3e} > 1e-2")
        return tie, kl

    def make_batch(self, batch, prompt_len, cont_len, seed, use_text):
        if use_text and prompt_len + cont_len <= len(self.tokens):
            step = (len(self.tokens) - prompt_len - cont_len) // max(1, batch - 1) if batch > 1 else 0
            rows = []
            for i in range(batch):
                off = (i * step + seed * 17) % (len(self.tokens) - prompt_len - cont_len + 1)
                rows.append(self.tokens[off:off + prompt_len + cont_len])
            prompt = torch.tensor([r[:prompt_len] for r in rows], device="cuda")
            cont = torch.tensor([r[prompt_len:] for r in rows], device="cuda")
            return prompt, cont
        g = torch.Generator(device="cuda").manual_seed(seed)
        prompt = torch.randint(1000, 150000, (batch, prompt_len), generator=g, device="cuda")
        cont = torch.randint(1000, 150000, (batch, cont_len), generator=g, device="cuda")
        return prompt, cont

    def run_case(self, batch, prompt_len, cont_len, seed=0, use_text=True, tag=None):
        tag = tag or f"B={batch} T={prompt_len} D={cont_len}"
        prompt, cont = self.make_batch(batch, prompt_len, cont_len, seed, use_text)
        start = len(self.agree)
        lb = self.base.prefill(prompt, prompt_len + cont_len)
        ls = self.sub.prefill(prompt, prompt_len + cont_len)
        self.add(lb, ls, tag + " prefill")
        for j in range(cont_len - 1):
            lb = self.base.decode(cont[:, j])
            ls = self.sub.decode(cont[:, j])
            self.add(lb, ls, tag + f" decode{j}")
        self.report(tag, start)


def backbone_stress():
    print("\n=== Backbone hidden-range stress tests ===", flush=True)
    device = "cuda"
    dims = load_dims(model_path())
    weights = load_weights(model_path())
    base = SlotBackbone(weights, dims, baseline_slots())
    sub = sol.Backbone(weights, dims)
    tokens = json.load(open(os.path.join(ROOT, "data", "eval_tokens.json")))["token_ids"]
    stress = BackboneStress(base, sub, dims, tokens)

    # cos-table growth must invalidate old graphs; a repeated key must recapture and stay correct
    print("\n=== cos-table growth and graph invalidation ===", flush=True)
    start = len(stress.agree)
    p1, c1 = stress.make_batch(1, 40, 3, seed=301, use_text=True)
    lb = base.prefill(p1, 43); ls = sub.prefill(p1, 43); stress.add(lb, ls, "growth warm prefill")
    lb = base.decode(c1[:, 0]); ls = sub.decode(c1[:, 0]); stress.add(lb, ls, "growth warm decode")
    lb = base.prefill(p1, 43); ls = sub.prefill(p1, 43); stress.add(lb, ls, "growth small prefill2")
    check(any(st["graphs"] for st in sub._decode_states.values()), "small key did not capture graphs")
    lb = base.decode(c1[:, 0]); ls = sub.decode(c1[:, 0]); stress.add(lb, ls, "growth small decode")
    p3, c3 = stress.make_batch(1, 90, 3, seed=303, use_text=True)
    lb = base.prefill(p3, 93); ls = sub.prefill(p3, 93); stress.add(lb, ls, "growth larger prefill")
    check(all(not st["graphs"] for st in sub._decode_states.values()),
          "cos-table growth did not invalidate old graphs")
    lb = base.decode(c3[:, 0]); ls = sub.decode(c3[:, 0]); stress.add(lb, ls, "growth larger decode")
    lb = base.prefill(p3, 93); ls = sub.prefill(p3, 93); stress.add(lb, ls, "growth larger prefill2")
    check(any(st["graphs"] for st in sub._decode_states.values()), "larger key did not recapture graphs")
    for j in range(2):
        lb = base.decode(c3[:, j]); ls = sub.decode(c3[:, j]); stress.add(lb, ls, f"growth larger decode{j}")
    stress.report("cos-growth invalidation/recapture", start)

    cases = [
        (1, 1, 8, True), (1, 2, 8, True), (2, 3, 4, True), (1, 16, 8, True),
        (4, 33, 8, True), (8, 64, 8, True), (2, 129, 4, True), (1, 257, 4, True),
        (1, 512, 8, True), (4, 256, 4, True), (1, 1025, 4, True),
        (2, 2048, 2, False), (1, 4096, 2, False),
        (64, 64, 2, False), (32, 128, 2, False),
    ]
    for idx, (B, T, D, use_text) in enumerate(cases):
        stress.run_case(B, T, D, seed=idx, use_text=use_text)

    # CUDA graph capture (128 steps), replay, eager overflow steps (>128) and graph reuse
    print("\n=== CUDA graph capture/reuse/overflow stress ===", flush=True)
    B, T, D = 2, 19, 140
    max_len = T + D
    prompt, cont = stress.make_batch(B, T, D, seed=101, use_text=True)
    start = len(stress.agree)
    lb = base.prefill(prompt, max_len)
    ls = sub.prefill(prompt, max_len)
    stress.add(lb, ls, "graph warm prefill")
    for j in range(3):
        lb = base.decode(cont[:, j])
        ls = sub.decode(cont[:, j])
        stress.add(lb, ls, f"graph warm decode{j}")
    # second prefill of same key triggers capture of 128 graphs
    lb = base.prefill(prompt, max_len)
    ls = sub.prefill(prompt, max_len)
    stress.add(lb, ls, "graph prefill")
    graphs_after = [g for st in sub._decode_states.values() for g in st["graphs"]]
    check(len(graphs_after) == 128, f"expected 128 captured step graphs, got {len(graphs_after)}")
    for j in range(D - 1):
        lb = base.decode(cont[:, j])
        ls = sub.decode(cont[:, j])
        stress.add(lb, ls, f"graph decode{j}")
    stress.report("graph episode (128 graph + 11 eager steps)", start)
    prompt2, cont2 = stress.make_batch(B, T, D, seed=202, use_text=True)
    start = len(stress.agree)
    lb = base.prefill(prompt2, max_len)
    ls = sub.prefill(prompt2, max_len)
    stress.add(lb, ls, "graph reuse prefill")
    for j in range(8):
        lb = base.decode(cont2[:, j])
        ls = sub.decode(cont2[:, j])
        stress.add(lb, ls, f"graph reuse decode{j}")
    stress.report("graph reuse with new prompt tokens", start)

    # Single-vector weight-only projections: stress fresh contexts and full-length replay.
    start = len(stress.agree)
    for idx, length in enumerate((1, 17, 129, 513)):
        stress.run_case(1, length, 256, seed=400 + idx, use_text=True)
    stress.run_case(1, 513, 256, seed=500, use_text=True, tag="single-vector replay")
    single, _ = stress.report("single-vector aggregate", start)
    check(single.mean().item() >= 0.98, "single-vector top1 below challenge threshold")

    tie = torch.cat(stress.agree).float()
    kl = torch.cat(stress.kls)
    top1 = tie.mean().item()
    kl_mean = kl.mean().item()
    print(f"\nBACKBONE AGGREGATE: positions={tie.numel()} top1={top1:.6f} "
          f"strict={torch.cat(stress.strict).float().mean().item():.6f} "
          f"kl_mean={kl_mean:.3e} kl_max={kl.max().item():.3e} finite={stress.all_finite}", flush=True)
    check(stress.all_finite, "backbone produced non-finite logits")
    check(top1 >= 0.98, f"backbone aggregate top1 {top1:.4f} < 0.98")
    check(kl_mean <= 1e-2, f"backbone aggregate KL {kl_mean:.3e} > 1e-2")
    return top1, kl_mean


def main():
    if not torch.cuda.is_available():
        print("CUDA is required for rigorous_test.py")
        return 2
    print("GPU:", torch.cuda.get_device_name(0))
    kernel_stress()
    top1, kl_mean = backbone_stress()
    print(f"\nRIGOROUS TEST SUMMARY: failures={len(FAILURES)} top1={top1:.6f} kl_mean={kl_mean:.3e}", flush=True)
    if FAILURES:
        for f in FAILURES:
            print(" -", f)
        return 1
    print("ALL RIGOROUS TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
