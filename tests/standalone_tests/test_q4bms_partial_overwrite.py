#!/usr/bin/env python3
"""Kernel-level reproduction & regression suite for Wave 4 Q4-BMS 16-token
sub-block partial overwrite, recycled-page stale mean, and concurrent CTA safety.

Addresses PR #1 review comment #7486564462:
  1. Sealed 16-token BMS sub-block + 1-slot & 7-slot decode partial overwrite
     (old untouched slots MUST remain bit-for-bit identical; new slots accurate).
  2. Prefill fallback path (N > 32) partial overwrite on sealed sub-blocks +
     full re-seal on complete 16-token sub-blocks in the same launch.
  3. Recycled physical page carrying stale non-zero ms_h overwritten from
     sub_t=0 by concurrent decode CTAs (k=7 -> 8 CTAs) & prefill fallback
     (repeated 200x to catch CTA races).
  4. Concurrent multi-CTA partial overwrite (sub_t=4..11, no sub_t=0) on a
     sealed sub-block (repeated 200x).
  5. Multi-request, cross-page, non-aligned chunked prefill at production
     page_size=4032 (252 * 16).
  6. End-to-end qsa_sparse_paged_attention_decode_q4bms_sm75 parity on old
     tokens before vs after partial overwrite of later slots in the same
     16-token sub-block.
  7. Microbenchmark comparing decode encode latency (N=1, 8, 32).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import torch


Q4BMS_KV_TOK_BYTES = 288
Q4BMS_SUB_HALF_BYTES = 2304
Q4BMS_OFF_MSCL = 2240


def load_module(build_cu: str | None) -> Any:
    if not build_cu:
        import _qsa_sm75_sparse  # type: ignore

        return _qsa_sm75_sparse

    from torch.utils.cpp_extension import load

    build_dir = os.environ.get("Q4BMS_BUILD_DIR", "/tmp/q4bms_ext_build")
    os.makedirs(build_dir, exist_ok=True)
    return load(
        name="_qsa_sm75_sparse_patched",
        sources=[build_cu],
        build_directory=build_dir,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode",
            "arch=compute_75,code=sm_75",
            "-gencode",
            "arch=compute_75,code=compute_75",
        ],
        verbose=False,
    )


def make_kv_with_mean(
    n: int,
    mean_scale: float = 2.5,
    noise_scale: float = 0.6,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    k_mean = torch.randn((1, 1, 256), generator=g, device=device, dtype=torch.float32) * mean_scale
    v_mean = torch.randn((1, 1, 256), generator=g, device=device, dtype=torch.float32) * mean_scale
    k = (k_mean + torch.randn((n, 1, 256), generator=g, device=device, dtype=torch.float32) * noise_scale).to(
        torch.float16
    )
    v = (v_mean + torch.randn((n, 1, 256), generator=g, device=device, dtype=torch.float32) * noise_scale).to(
        torch.float16
    )
    return k.contiguous(), v.contiguous()


def read_ms_scales(
    kv_cache: torch.Tensor, block_id: int, sub_block_idx: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Read (K_ms0, K_ms1), (V_ms0, V_ms1) FP16 mean scales from raw kv_cache bytes."""
    raw = kv_cache[block_id].view(-1).cpu()
    sb_base = sub_block_idx * 16 * Q4BMS_KV_TOK_BYTES
    k_off = sb_base + Q4BMS_OFF_MSCL
    v_off = sb_base + Q4BMS_SUB_HALF_BYTES + Q4BMS_OFF_MSCL
    k_ms = raw[k_off : k_off + 4].view(torch.float16).tolist()
    v_ms = raw[v_off : v_off + 4].view(torch.float16).tolist()
    return (float(k_ms[0]), float(k_ms[1])), (float(v_ms[0]), float(v_ms[1]))


def unpack(
    mod: Any, kv_cache: torch.Tensor, block_table: torch.Tensor, req_id: int, seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    k_out = torch.empty((seq_len, 1, 256), device=kv_cache.device, dtype=torch.float16)
    v_out = torch.empty((seq_len, 1, 256), device=kv_cache.device, dtype=torch.float16)
    mod.qsa_q4bms_unpack_paged_sm75(kv_cache, block_table, k_out, v_out, req_id, seq_len)
    torch.cuda.synchronize()
    return k_out, v_out


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def make_kv_with_shared_bias(
    n: int,
    k_bias: torch.Tensor,
    v_bias: torch.Tensor,
    noise_scale: float = 0.6,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    k = (k_bias + torch.randn((n, 1, 256), generator=g, device=device, dtype=torch.float32) * noise_scale).to(
        torch.float16
    )
    v = (v_bias + torch.randn((n, 1, 256), generator=g, device=device, dtype=torch.float32) * noise_scale).to(
        torch.float16
    )
    return k.contiguous(), v.contiguous()


def residual_cos(recon: torch.Tensor, target: torch.Tensor, approx_mean: torch.Tensor) -> float:
    """Cosine similarity in residual space (recon - m) vs (target - m),
    measuring exact 4-bit NF4 residual fidelity independent of ||target - m|| / ||target||."""
    return cos_sim(recon.float() - approx_mean.float(), target.float() - approx_mean.float())


def test_1_decode_partial_overwrite(mod: Any) -> tuple[bool, str]:
    page_size = 64
    kv_cache = torch.zeros((2, page_size, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    block_table = torch.tensor([[0]], device="cuda", dtype=torch.int32)

    # Realistic Qwen4 layer K/V: strong shared channel bias + per-token variation
    g_bias = torch.Generator(device="cuda").manual_seed(100)
    k_bias = torch.randn((1, 1, 256), generator=g_bias, device="cuda", dtype=torch.float32) * 3.0
    v_bias = torch.randn((1, 1, 256), generator=g_bias, device="cuda", dtype=torch.float32) * 3.0
    k0, v0 = make_kv_with_shared_bias(64, k_bias, v_bias, noise_scale=0.5, seed=101)
    slots_all = torch.arange(64, device="cuda", dtype=torch.int64)
    mod.qsa_q4bms_encode_sm75(k0, v0, kv_cache, slots_all)
    torch.cuda.synchronize()

    k_before, v_before = unpack(mod, kv_cache, block_table, 0, 64)
    ms_sb0_before = read_ms_scales(kv_cache, 0, 0)
    ms_sb1_before = read_ms_scales(kv_cache, 0, 1)
    assert all(x > 0.0 for pair in ms_sb0_before for x in pair), f"Expected non-zero BMS scale, got {ms_sb0_before}"

    # Case 1a: overwrite 1 slot (slot 15 in sub-block 0) with realistic same-layer K/V
    k_new1, v_new1 = make_kv_with_shared_bias(1, k_bias, v_bias, noise_scale=0.6, seed=202)
    mod.qsa_q4bms_encode_sm75(k_new1, v_new1, kv_cache, torch.tensor([15], device="cuda", dtype=torch.int64))

    # Case 1b: overwrite 7 slots (slots 20..26 in sub-block 1) with adversarial opposite-sign mean!
    k_new7, v_new7 = make_kv_with_mean(7, mean_scale=-1.5, noise_scale=0.5, seed=303)
    mod.qsa_q4bms_encode_sm75(
        k_new7, v_new7, kv_cache, torch.arange(20, 27, device="cuda", dtype=torch.int64)
    )
    torch.cuda.synchronize()

    k_after, v_after = unpack(mod, kv_cache, block_table, 0, 64)
    ms_sb0_after = read_ms_scales(kv_cache, 0, 0)
    ms_sb1_after = read_ms_scales(kv_cache, 0, 1)

    diff_sb0_k = float((k_after[:15] - k_before[:15]).abs().max().item())
    diff_sb0_v = float((v_after[:15] - v_before[:15]).abs().max().item())
    diff_sb1_k = float((k_after[16:20] - k_before[16:20]).abs().max().item())
    diff_sb1_v = float((v_after[16:20] - v_before[16:20]).abs().max().item())
    diff_sb1_tail_k = float((k_after[27:32] - k_before[27:32]).abs().max().item())

    cos_new1_k = cos_sim(k_after[15:16], k_new1)
    cos_new1_v = cos_sim(v_after[15:16], v_new1)
    # For adversarial opposite-mean overwrite, verify exact NF4 fidelity in residual space
    rcos_new7_k = residual_cos(k_after[20:27], k_new7, k_bias)
    rcos_new7_v = residual_cos(v_after[20:27], v_new7, v_bias)

    ok = (
        diff_sb0_k == 0.0
        and diff_sb0_v == 0.0
        and diff_sb1_k == 0.0
        and diff_sb1_v == 0.0
        and diff_sb1_tail_k == 0.0
        and ms_sb0_after == ms_sb0_before
        and ms_sb1_after == ms_sb1_before
        and min(cos_new1_k, cos_new1_v) > 0.995
        and min(rcos_new7_k, rcos_new7_v) > 0.994
    )
    detail = (
        f"old_max_diff(sb0_k={diff_sb0_k:.4f}, sb0_v={diff_sb0_v:.4f}, "
        f"sb1_k={diff_sb1_k:.4f}, sb1_v={diff_sb1_v:.4f}, sb1_tail={diff_sb1_tail_k:.4f}) "
        f"ms_sb0={ms_sb0_before}->{ms_sb0_after} "
        f"same_bias_cos=({cos_new1_k:.4f},{cos_new1_v:.4f}) adv_res_cos=({rcos_new7_k:.4f},{rcos_new7_v:.4f})"
    )
    return ok, detail


def test_2_prefill_fallback_partial_overwrite(mod: Any) -> tuple[bool, str]:
    page_size = 64
    kv_cache = torch.zeros((2, page_size, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    block_table = torch.tensor([[0]], device="cuda", dtype=torch.int32)

    k0, v0 = make_kv_with_mean(64, mean_scale=3.0, noise_scale=0.5, seed=111)
    mod.qsa_q4bms_encode_sm75(k0, v0, kv_cache, torch.arange(64, device="cuda", dtype=torch.int64))
    torch.cuda.synchronize()
    k_before, v_before = unpack(mod, kv_cache, block_table, 0, 64)

    # N = 40 (> 32 -> prefill_kernel!):
    #   grp 0 (tok 0..15): slots 12..15 (sb0 partial) + slots 24..31 (sb1 partial) + slots 64..67 (page 1)
    #   grp 1 (tok 16..31): slots 32..47 (sb2 FULL re-seal!)
    #   grp 2 (tok 32..39): slots 52..59 (sb3 partial)
    slots_mixed = torch.tensor(
        list(range(12, 16))
        + list(range(24, 32))
        + [64, 65, 66, 67]
        + list(range(32, 48))
        + list(range(52, 60)),
        device="cuda",
        dtype=torch.int64,
    )
    assert slots_mixed.numel() == 40
    k_new, v_new = make_kv_with_mean(40, mean_scale=-2.5, noise_scale=0.5, seed=222)
    mod.qsa_q4bms_encode_sm75(k_new, v_new, kv_cache, slots_mixed)
    torch.cuda.synchronize()

    k_after, v_after = unpack(mod, kv_cache, block_table, 0, 64)
    diff_sb0 = float((k_after[:12] - k_before[:12]).abs().max().item())
    diff_sb1 = float((k_after[16:24] - k_before[16:24]).abs().max().item())
    diff_sb3_head = float((k_after[48:52] - k_before[48:52]).abs().max().item())
    diff_sb3_tail = float((k_after[60:64] - k_before[60:64]).abs().max().item())

    cos_sb0_new = cos_sim(k_after[12:16], k_new[0:4])
    cos_sb1_new = cos_sim(k_after[24:32], k_new[4:12])
    cos_sb2_reseal = cos_sim(k_after[32:48], k_new[16:32])
    cos_sb3_new = cos_sim(k_after[52:60], k_new[32:40])

    ok = (
        max(diff_sb0, diff_sb1, diff_sb3_head, diff_sb3_tail) == 0.0
        and min(cos_sb0_new, cos_sb1_new, cos_sb2_reseal, cos_sb3_new) > 0.985
    )
    detail = (
        f"old_diffs=({diff_sb0:.4f},{diff_sb1:.4f},{diff_sb3_head:.4f},{diff_sb3_tail:.4f}) "
        f"new_cos=({cos_sb0_new:.4f},{cos_sb1_new:.4f},{cos_sb2_reseal:.4f},{cos_sb3_new:.4f})"
    )
    return ok, detail


def test_3_recycled_page_stale_ms_concurrent_cta(mod: Any) -> tuple[bool, str]:
    """Recycled page holds huge stale ms_h (+10.0 mean). New request writes
    sub_t=0..7 concurrently (8 CTAs in decode_kernel, repeated 200x), plus
    a prefill_kernel fallback launch (N=40) starting at sub_t=0..7."""
    page_size = 64
    kv_cache = torch.zeros((2, page_size, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    block_table = torch.tensor([[0]], device="cuda", dtype=torch.int32)

    k_stale, v_stale = make_kv_with_mean(64, mean_scale=10.0, noise_scale=0.3, seed=500)
    k_fresh8, v_fresh8 = make_kv_with_mean(8, mean_scale=-3.0, noise_scale=0.5, seed=501)
    slots_all = torch.arange(64, device="cuda", dtype=torch.int64)
    slots_0_7 = torch.arange(8, device="cuda", dtype=torch.int64)

    min_cos_decode = 1.0
    max_ms_after = 0.0
    for _ in range(200):
        # Seed page with huge stale BMS mean
        mod.qsa_q4bms_encode_sm75(k_stale, v_stale, kv_cache, slots_all)
        # Recycle page: fresh request writes slots 0..7 in 8 concurrent CTAs
        mod.qsa_q4bms_encode_sm75(k_fresh8, v_fresh8, kv_cache, slots_0_7)
        torch.cuda.synchronize()
        ms = read_ms_scales(kv_cache, 0, 0)
        max_ms_after = max(max_ms_after, max(abs(x) for pair in ms for x in pair))
        k_out, v_out = unpack(mod, kv_cache, block_table, 0, 8)
        min_cos_decode = min(min_cos_decode, cos_sim(k_out, k_fresh8), cos_sim(v_out, v_fresh8))

    # Also test prefill_kernel fallback (N=40) writing slots 0..7 of a recycled page
    # where slots 0..7 are NOT aligned to grp=0 (shifted by 1 token from another req!)
    k_fresh40, v_fresh40 = make_kv_with_mean(40, mean_scale=-2.0, noise_scale=0.5, seed=502)
    # tok_idx 0 -> page 1 slot 0; tok_idx 1..39 -> page 0 slots 0..38 (shifted across grp 0,1,2!)
    slots_shifted = torch.tensor([64] + list(range(0, 39)), device="cuda", dtype=torch.int64)
    min_cos_fallback = 1.0
    for _ in range(50):
        mod.qsa_q4bms_encode_sm75(k_stale, v_stale, kv_cache, slots_all)
        mod.qsa_q4bms_encode_sm75(k_fresh40, v_fresh40, kv_cache, slots_shifted)
        torch.cuda.synchronize()
        k_out, v_out = unpack(mod, kv_cache, block_table, 0, 39)
        min_cos_fallback = min(
            min_cos_fallback, cos_sim(k_out, k_fresh40[1:40]), cos_sim(v_out, v_fresh40[1:40])
        )

    ok = max_ms_after == 0.0 and min_cos_decode > 0.985 and min_cos_fallback > 0.985
    detail = (
        f"max_ms_after_recycle={max_ms_after:.6f}, "
        f"min_cos_decode_200x={min_cos_decode:.4f}, min_cos_fallback_50x={min_cos_fallback:.4f}"
    )
    return ok, detail


def test_4_concurrent_partial_overwrite_stress(mod: Any) -> tuple[bool, str]:
    page_size = 64
    kv_cache = torch.zeros((1, page_size, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    block_table = torch.tensor([[0]], device="cuda", dtype=torch.int32)

    k0, v0 = make_kv_with_mean(64, mean_scale=4.0, noise_scale=0.5, seed=600)
    k0_mean = k0[:16].float().mean(dim=0, keepdim=True)
    v0_mean = v0[:16].float().mean(dim=0, keepdim=True)
    mod.qsa_q4bms_encode_sm75(k0, v0, kv_cache, torch.arange(64, device="cuda", dtype=torch.int64))
    torch.cuda.synchronize()
    k_before, v_before = unpack(mod, kv_cache, block_table, 0, 16)

    # Adversarial opposite-mean partial overwrite (||e|| ~= 4.15 vs ||v|| ~= 1.1)
    k_ov, v_ov = make_kv_with_mean(8, mean_scale=-1.0, noise_scale=0.5, seed=601)
    slots_ov = torch.arange(4, 12, device="cuda", dtype=torch.int64)
    max_old_diff = 0.0
    min_new_rcos = 1.0
    for _ in range(200):
        mod.qsa_q4bms_encode_sm75(k_ov, v_ov, kv_cache, slots_ov)
        torch.cuda.synchronize()
        k_after, v_after = unpack(mod, kv_cache, block_table, 0, 16)
        d = max(
            float((k_after[:4] - k_before[:4]).abs().max().item()),
            float((k_after[12:16] - k_before[12:16]).abs().max().item()),
            float((v_after[:4] - v_before[:4]).abs().max().item()),
            float((v_after[12:16] - v_before[12:16]).abs().max().item()),
        )
        max_old_diff = max(max_old_diff, d)
        min_new_rcos = min(
            min_new_rcos,
            residual_cos(k_after[4:12], k_ov, k0_mean),
            residual_cos(v_after[4:12], v_ov, v0_mean),
        )

    ok = max_old_diff == 0.0 and min_new_rcos > 0.994
    return ok, f"200x_stress old_max_diff={max_old_diff:.6f}, adv_new_res_min_cos={min_new_rcos:.4f}"


def test_5_prod_page_size_4032_cross_page(mod: Any) -> tuple[bool, str]:
    page_size = 4032  # Exact Wave 4 production block_size (252 * 16)
    kv_cache = torch.zeros((4, page_size, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    # Req 0 uses blocks [0, 1]; Req 1 uses block [2]
    block_table = torch.tensor([[0, 1], [2, 0]], device="cuda", dtype=torch.int32)

    # Req 0 prefill 4040 tokens (spans block 0 full + 8 tokens of block 1)
    k_r0, v_r0 = make_kv_with_mean(4040, mean_scale=2.5, noise_scale=0.5, seed=700)
    slots_r0 = torch.arange(4040, device="cuda", dtype=torch.int64)
    mod.qsa_q4bms_encode_sm75(k_r0, v_r0, kv_cache, slots_r0)

    # Req 1 prefill 100 tokens on block 2 (slots 8064..8163)
    k_r1, v_r1 = make_kv_with_mean(100, mean_scale=-2.0, noise_scale=0.5, seed=701)
    slots_r1 = torch.arange(2 * page_size, 2 * page_size + 100, device="cuda", dtype=torch.int64)
    mod.qsa_q4bms_encode_sm75(k_r1, v_r1, kv_cache, slots_r1)
    torch.cuda.synchronize()

    k_r0_before, v_r0_before = unpack(mod, kv_cache, block_table, 0, 4040)

    # Mixed batch: overwrite 4 slots near end of block 0 (4028..4031, sealed!),
    # append 12 decode tokens to Req 0 (4040..4051, crosses sub-block boundary 4048!),
    # and overwrite 4 slots in Req 1 sealed sub-block (8064+80..83)
    k_mix, v_mix = make_kv_with_mean(20, mean_scale=1.0, noise_scale=0.6, seed=702)
    slots_mix = torch.tensor(
        [4028, 4029, 4030, 4031]
        + list(range(4040, 4052))
        + [2 * page_size + 80, 2 * page_size + 81, 2 * page_size + 82, 2 * page_size + 83],
        device="cuda",
        dtype=torch.int64,
    )
    mod.qsa_q4bms_encode_sm75(k_mix, v_mix, kv_cache, slots_mix)
    torch.cuda.synchronize()

    k_r0_after, v_r0_after = unpack(mod, kv_cache, block_table, 0, 4052)
    k_r1_after, _ = unpack(mod, kv_cache, block_table, 1, 100)

    diff_r0_sealed = float((k_r0_after[4016:4028] - k_r0_before[4016:4028]).abs().max().item())
    diff_r0_tail = float((k_r0_after[4032:4040] - k_r0_before[4032:4040]).abs().max().item())
    r0_sb_mean = k_r0[4016:4032].float().mean(dim=0, keepdim=True)
    r1_sb_mean = k_r1[80:96].float().mean(dim=0, keepdim=True)
    rcos_r0_ov = residual_cos(k_r0_after[4028:4032], k_mix[0:4], r0_sb_mean)
    cos_r0_app = cos_sim(k_r0_after[4040:4052], k_mix[4:16])
    rcos_r1_ov = residual_cos(k_r1_after[80:84], k_mix[16:20], r1_sb_mean)

    ok = (
        diff_r0_sealed == 0.0
        and diff_r0_tail == 0.0
        and min(rcos_r0_ov, cos_r0_app, rcos_r1_ov) > 0.994
    )
    detail = (
        f"page_size=4032 old_diffs=(sealed={diff_r0_sealed:.6f}, tail={diff_r0_tail:.6f}) "
        f"new_cos=(r0_ov_res={rcos_r0_ov:.4f}, r0_app={cos_r0_app:.4f}, r1_ov_res={rcos_r1_ov:.4f})"
    )
    return ok, detail


def test_7_non_16_page_size_rejected(mod: Any) -> tuple[bool, str]:
    kv_cache = torch.zeros((1, 20, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    k, v = make_kv_with_mean(4, seed=999)
    slots = torch.arange(4, device="cuda", dtype=torch.int64)
    try:
        mod.qsa_q4bms_encode_sm75(k, v, kv_cache, slots)
        torch.cuda.synchronize()
        return False, "Expected RuntimeError for page_size=20 (not multiple of 16), but succeeded"
    except RuntimeError as exc:
        ok = "multiple of 16" in str(exc)
        return ok, f"Rejected non-16 page_size with: {exc}"


def test_6_attention_output_parity(mod: Any) -> tuple[bool, str]:
    """End-to-end QSA decode attention on slots 0..11 must be bit-identical
    before and after partial overwrite of slots 12..15 in the same sub-block."""
    page_size = 64
    kv_cache = torch.zeros((1, page_size, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    block_table = torch.tensor([[0]], device="cuda", dtype=torch.int32)

    k0, v0 = make_kv_with_mean(64, mean_scale=3.0, noise_scale=0.5, seed=800)
    mod.qsa_q4bms_encode_sm75(k0, v0, kv_cache, torch.arange(64, device="cuda", dtype=torch.int64))

    g = torch.Generator(device="cuda").manual_seed(801)
    q = torch.randn((1, 8, 256), generator=g, device="cuda", dtype=torch.float16)
    gate = torch.randn((1, 8, 256), generator=g, device="cuda", dtype=torch.float16)
    # logical_indices shape [1, 13]: cols 0..11 are token indices, col 12 is valid_count=12
    logical_indices = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], device="cuda", dtype=torch.int32)
    token_to_req = torch.tensor([0], device="cuda", dtype=torch.int32)
    out_before = torch.empty((1, 8, 256), device="cuda", dtype=torch.float16)
    out_after = torch.empty((1, 8, 256), device="cuda", dtype=torch.float16)

    scale = 1.0 / (256.0**0.5)
    mod.qsa_sparse_paged_attention_decode_q4bms_sm75(
        q, kv_cache, logical_indices, block_table, token_to_req, gate, out_before, scale
    )
    torch.cuda.synchronize()
    assert float(out_before.abs().max().item()) > 0.05, "Expected non-zero attention output"

    # Partial overwrite slots 12..15 in sub-block 0
    k_new, v_new = make_kv_with_mean(4, mean_scale=-4.0, noise_scale=0.5, seed=802)
    mod.qsa_q4bms_encode_sm75(k_new, v_new, kv_cache, torch.arange(12, 16, device="cuda", dtype=torch.int64))

    mod.qsa_sparse_paged_attention_decode_q4bms_sm75(
        q, kv_cache, logical_indices, block_table, token_to_req, gate, out_after, scale
    )
    torch.cuda.synchronize()

    max_diff = float((out_after - out_before).abs().max().item())
    ok = max_diff == 0.0
    return ok, f"attn_out_max_diff={max_diff:.6f}"


def bench_decode_encode(mod: Any) -> str:
    page_size = 4032
    kv_cache = torch.zeros((2, page_size, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8)
    parts = []
    for n in (1, 8, 32):
        k, v = make_kv_with_mean(n, seed=900 + n)
        slots = torch.arange(100, 100 + n, device="cuda", dtype=torch.int64)
        for _ in range(50):
            mod.qsa_q4bms_encode_sm75(k, v, kv_cache, slots)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 2000
        for _ in range(iters):
            mod.qsa_q4bms_encode_sm75(k, v, kv_cache, slots)
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / iters
        parts.append(f"N={n}:{us:.2f}us")
    return " ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cu", type=str, default=None, help="Path to qsa_sm75_sparse.cu to compile & test")
    args = ap.parse_args()

    mod = load_module(args.build_cu)
    mode = f"PATCHED ({args.build_cu})" if args.build_cu else "INSTALLED (unpatched image)"
    print(f"=== Q4-BMS Partial-Overwrite Test Suite [{mode}] on {torch.cuda.get_device_name(0)} ===")

    tests = [
        ("T1_decode_partial_overwrite", test_1_decode_partial_overwrite),
        ("T2_prefill_fallback_partial_overwrite", test_2_prefill_fallback_partial_overwrite),
        ("T3_recycled_page_stale_ms_concurrent", test_3_recycled_page_stale_ms_concurrent_cta),
        ("T4_concurrent_partial_overwrite_200x", test_4_concurrent_partial_overwrite_stress),
        ("T5_prod_page_size_4032_cross_page", test_5_prod_page_size_4032_cross_page),
        ("T6_attention_output_parity", test_6_attention_output_parity),
        ("T7_non_16_page_size_rejected", test_7_non_16_page_size_rejected),
    ]

    failed = 0
    for name, fn in tests:
        ok, detail = fn(mod)
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"  [{status}] {name}: {detail}")

    bench = bench_decode_encode(mod)
    print(f"  [BENCH] decode_encode latency: {bench}")
    print(f"SUMMARY: {len(tests) - failed}/{len(tests)} PASS")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
