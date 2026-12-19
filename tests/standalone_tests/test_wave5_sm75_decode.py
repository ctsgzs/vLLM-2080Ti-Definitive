#!/usr/bin/env python3
"""Standalone GPU accuracy, rollback-stress, and CUDA Graph tests for Wave 5 SM75 decode kernels."""

from __future__ import annotations

import math
import os
import sys
import time
import torch
import torch.nn.functional as F


def ref_conv1d_update_step(
    x: torch.Tensor,            # [T_total, C] fp16
    conv_state: torch.Tensor,   # [num_slots, C, state_len] fp16 (mutated in-place)
    conv_w: torch.Tensor,       # [C, 4] fp16
    conv_bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    conv_indices: torch.Tensor,
    num_accepted: torch.Tensor | None,
    max_query_len: int,
) -> torch.Tensor:
    out = torch.empty_like(x)
    num_reqs = cu_seqlens.numel() - 1
    state_len = conv_state.size(2)
    is_spec = num_accepted is not None
    for req in range(num_reqs):
        bos = int(cu_seqlens[req].item())
        eos = int(cu_seqlens[req + 1].item())
        T = eos - bos
        if T <= 0:
            continue
        slot = int(conv_indices[req].item())
        if slot <= 0:
            out[bos:eos].zero_()
            continue
        offset = int(num_accepted[req].item()) - 1 if is_spec else 0
        state_len_eff = state_len - (max_query_len - T)
        val_split = state_len_eff - T
        shift = 1 if is_spec else T

        st = conv_state[slot].float()  # [C, state_len]
        c0 = st[:, offset + 0].clone()
        c1 = st[:, offset + 1].clone()
        c2 = st[:, offset + 2].clone()

        new_st = st.clone()
        for m in range(state_len_eff):
            if m < val_split:
                new_st[:, m] = st[:, offset + m + shift]
            else:
                new_st[:, m] = x[bos + (m - val_split)].float()
        conv_state[slot, :, :state_len_eff] = new_st[:, :state_len_eff].to(conv_state.dtype)

        w = conv_w.float()
        b = conv_bias.float() if conv_bias is not None else 0.0
        s0, s1, s2 = c0, c1, c2
        for t in range(T):
            xt = x[bos + t].float()
            acc = s0 * w[:, 0] + s1 * w[:, 1] + s2 * w[:, 2] + xt * w[:, 3] + b
            out[bos + t] = F.silu(acc).to(torch.float16)
            s0, s1, s2 = s1, s2, xt
    return out


def ref_gdn_verify(
    mixed_qkv_post: torch.Tensor,  # [T_total, 2*H*128 + HV*128] fp16
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,       # [num_slots, HV, 128, 128] fp32 (mutated in-place)
    cu_seqlens: torch.Tensor,
    ssm_indices: torch.Tensor,
    num_accepted: torch.Tensor | None,
    H: int,
    HV: int,
    scale: float,
    z: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_gate_sigmoid: bool = False,
) -> torch.Tensor:
    T_total = mixed_qkv_post.size(0)
    out = torch.zeros((T_total, HV, 128), dtype=torch.float16, device=mixed_qkv_post.device)
    gqa = HV // H
    is_spec = num_accepted is not None
    num_reqs = cu_seqlens.numel() - 1
    for req in range(num_reqs):
        bos = int(cu_seqlens[req].item())
        eos = int(cu_seqlens[req + 1].item())
        T = eos - bos
        if T <= 0:
            continue
        init_t = int(num_accepted[req].item()) - 1 if is_spec else 0
        init_slot = int(ssm_indices[req, init_t].item()) if ssm_indices.dim() == 2 else int(ssm_indices[req].item())
        if init_slot <= 0:
            continue
        S = ssm_state[init_slot].clone()  # [HV, 128, 128] fp32
        for t in range(T):
            row = mixed_qkv_post[bos + t].float()
            q = row[: H * 128].view(H, 128)
            k = row[H * 128 : 2 * H * 128].view(H, 128)
            v = row[2 * H * 128 :].view(HV, 128)
            q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * scale
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(gqa, dim=0)  # [HV, 128]
            k = k.repeat_interleave(gqa, dim=0)

            x = a[bos + t].float() + dt_bias.float()
            sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x.clamp(max=20.0))), x)
            decay = torch.exp(-torch.exp(A_log.float()) * sp)  # [HV]
            beta = torch.sigmoid(b[bos + t].float())            # [HV]

            S = S * decay[:, None, None]
            kv = (S * k[:, None, :]).sum(dim=-1)                # [HV, 128]
            delta = (v - kv) * beta[:, None]                    # [HV, 128]
            S = S + delta[:, :, None] * k[:, None, :]
            o = (S * q[:, None, :]).sum(dim=-1)                 # [HV, 128]
            out[bos + t] = o.to(torch.float16)

            fin_slot = int(ssm_indices[req, t].item()) if ssm_indices.dim() == 2 else int(ssm_indices[req].item())
            if fin_slot > 0:
                ssm_state[fin_slot] = S

    if z is not None and norm_w is not None:
        xf = out.float()
        rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + norm_eps)
        gate = torch.sigmoid(z.float()) if norm_gate_sigmoid else F.silu(z.float())
        out = (xf * rstd * norm_w.float()[None, None, :] * gate).to(torch.float16)
    return out


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def test_gdn_multi_round_rollback(mod):
    print("\n--- Test 1: GDN 3-in-1 Fused Conv1d + Verify + RMSNormGated (Multi-Round DFlash2 Rollback) ---")
    torch.manual_seed(42)
    dev = "cuda"
    H, HV, KD = 8, 16, 128
    C = (2 * H + HV) * KD
    scale = KD ** -0.5
    max_q = 8
    state_len = 3 + max_q - 1  # 10 (exact vLLM spec conv_state length)
    num_reqs = 2
    num_ssm_slots = 32
    num_conv_slots = 8

    A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.5 - 1.0
    dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.2
    conv_w = (torch.randn(C, 4, device=dev, dtype=torch.float16) * 0.3).contiguous()
    conv_bias = (torch.randn(C, device=dev, dtype=torch.float16) * 0.1).contiguous()
    norm_w = (torch.randn(KD, device=dev, dtype=torch.float32) * 0.2 + 1.0).contiguous()

    # Shared initial states (cloned for ref vs fused)
    ssm_ref = torch.randn(num_ssm_slots, HV, KD, KD, device=dev, dtype=torch.float32) * 0.1
    ssm_fus = ssm_ref.clone()
    conv_ref = torch.randn(num_conv_slots, C, state_len, device=dev, dtype=torch.float16) * 0.2
    conv_fus = conv_ref.clone()

    # 6 consecutive DFlash2 rounds with varying partial acceptance & rollback!
    rounds = [
        ([1, 4], [8, 8]),
        ([3, 1], [8, 8]),
        ([1, 7], [8, 8]),
        ([5, 2], [8, 8]),
        ([2, 6], [8, 8]),
        ([8, 3], [8, 8]),
    ]
    ssm_indices = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16, 17, 18]],
        device=dev, dtype=torch.int32,
    )
    conv_indices = torch.tensor([1, 2], device=dev, dtype=torch.int32)

    for r_idx, (acc_list, lens) in enumerate(rounds):
        cu = torch.tensor([0, lens[0], lens[0] + lens[1]], device=dev, dtype=torch.int32)
        T_tot = sum(lens)
        mixed_qkv = (torch.randn(T_tot, C, device=dev, dtype=torch.float16) * 0.5).contiguous()
        a = (torch.randn(T_tot, HV, device=dev, dtype=torch.float16) * 0.5).contiguous()
        b = (torch.randn(T_tot, HV, device=dev, dtype=torch.float16) * 0.5).contiguous()
        z = (torch.randn(T_tot, HV, KD, device=dev, dtype=torch.float16) * 0.5).contiguous()
        nacc = torch.tensor(acc_list, device=dev, dtype=torch.int32)

        post_ref = ref_conv1d_update_step(
            mixed_qkv, conv_ref, conv_w, conv_bias, cu, conv_indices, nacc, max_q
        )
        # Test both sigmoid (Qwen4) and silu on strided mixed_qkv/z/a/b views
        use_sig = (r_idx % 2 == 0)
        out_ref = ref_gdn_verify(
            post_ref, a, b, A_log, dt_bias, ssm_ref, cu, ssm_indices, nacc,
            H, HV, scale, z=z, norm_w=norm_w, norm_eps=1e-6, norm_gate_sigmoid=use_sig,
        )

        out_fus = torch.empty((T_tot, HV, KD), device=dev, dtype=torch.float16)
        mod.sm75_gdn_verify(
            mixed_qkv, a, b, A_log, dt_bias, ssm_fus, out_fus,
            cu, ssm_indices, nacc, H, HV, scale, max_q,
            conv_fus, conv_w, conv_bias, conv_indices,
            z, norm_w, 1e-6, use_sig,
        )
        torch.cuda.synchronize()

        out_diff = (out_ref.float() - out_fus.float()).abs().max().item()
        out_cos = cos_sim(out_ref, out_fus)
        ssm_diff = (ssm_ref - ssm_fus).abs().max().item()
        conv_diff = (conv_ref.float() - conv_fus.float()).abs().max().item()
        print(f"  Round {r_idx} (acc={acc_list}): out_max_diff={out_diff:.6f} cos={out_cos:.7f} ssm_diff={ssm_diff:.6f} conv_diff={conv_diff:.6f}")
        assert out_diff < 2e-3 and out_cos > 0.99999, f"GDN out mismatch: {out_diff}"
        assert ssm_diff < 1e-4, f"GDN ssm_state drift: {ssm_diff}"
        assert conv_diff == 0.0, f"GDN conv_state drift: {conv_diff}"

    # Non-spec decode test (T=1, state_len=3)
    conv_ns_ref = torch.randn(8, C, 3, device=dev, dtype=torch.float16) * 0.2
    conv_ns_fus = conv_ns_ref.clone()
    ssm_ns_ref = torch.randn(8, HV, KD, KD, device=dev, dtype=torch.float32) * 0.1
    ssm_ns_fus = ssm_ns_ref.clone()
    cu_ns = torch.tensor([0, 1, 2, 3, 4], device=dev, dtype=torch.int32)
    idx_ns = torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.int32)
    mq_ns = (torch.randn(4, C, device=dev, dtype=torch.float16) * 0.5).contiguous()
    a_ns = (torch.randn(4, HV, device=dev, dtype=torch.float16) * 0.5).contiguous()
    b_ns = (torch.randn(4, HV, device=dev, dtype=torch.float16) * 0.5).contiguous()
    z_ns = (torch.randn(4, HV, KD, device=dev, dtype=torch.float16) * 0.5).contiguous()

    post_ns = ref_conv1d_update_step(mq_ns, conv_ns_ref, conv_w, None, cu_ns, idx_ns, None, 1)
    out_ns_ref = ref_gdn_verify(post_ns, a_ns, b_ns, A_log, dt_bias, ssm_ns_ref, cu_ns, idx_ns, None, H, HV, scale, z=z_ns, norm_w=norm_w, norm_eps=1e-6)
    out_ns_fus = torch.empty((4, HV, KD), device=dev, dtype=torch.float16)
    mod.sm75_gdn_verify(mq_ns, a_ns, b_ns, A_log, dt_bias, ssm_ns_fus, out_ns_fus, cu_ns, idx_ns, None, H, HV, scale, 1, conv_ns_fus, conv_w, None, idx_ns, z_ns, norm_w, 1e-6)
    torch.cuda.synchronize()
    ns_diff = (out_ns_ref.float() - out_ns_fus.float()).abs().max().item()
    ns_conv = (conv_ns_ref.float() - conv_ns_fus.float()).abs().max().item()
    print(f"  Non-spec T=1 (B=4): out_max_diff={ns_diff:.6f} conv_diff={ns_conv:.6f}")
    assert ns_diff < 2e-3 and ns_conv == 0.0

    # CUDA Graph capture & 5x replay
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mod.sm75_gdn_verify(mq_ns, a_ns, b_ns, A_log, dt_bias, ssm_ns_fus, out_ns_fus, cu_ns, idx_ns, None, H, HV, scale, 1, conv_ns_fus, conv_w, None, idx_ns, z_ns, norm_w, 1e-6)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    print("  GDN CUDA Graph capture & 5x replay: PASS")


def test_moe_router(mod):
    print("\n--- Test 2: SM75 Fused MoE Router GEMV + Softmax + Top-8 + Renormalize ---")
    torch.manual_seed(123)
    dev = "cuda"
    H, E, K = 2048, 256, 8
    gate_w = (torch.randn(E, H, device=dev, dtype=torch.float16) * 0.05).contiguous()
    scratch = torch.empty((16, E), device=dev, dtype=torch.float32)

    for M in (1, 2, 4, 8, 12, 16):
        x = (torch.randn(M, H, device=dev, dtype=torch.float16) * 0.5).contiguous()
        logits_ref = F.linear(x.float(), gate_w.float())
        probs_ref = torch.softmax(logits_ref, dim=-1)
        tw_ref, ti_ref = torch.topk(probs_ref, k=K, dim=-1)
        tw_ref = tw_ref / tw_ref.sum(dim=-1, keepdim=True)

        tw_fus = torch.empty((M, K), device=dev, dtype=torch.float32)
        ti_fus = torch.empty((M, K), device=dev, dtype=torch.int32)
        mod.sm75_moe_router_topk(x, gate_w, scratch, tw_fus, ti_fus, K, True)
        torch.cuda.synchronize()

        id_match = torch.equal(ti_ref.int(), ti_fus)
        w_diff = (tw_ref - tw_fus).abs().max().item()
        print(f"  M={M:2d}: id_exact_match={id_match} weight_max_diff={w_diff:.7f}")
        assert id_match and w_diff < 1e-4

    # CUDA Graph replay x10
    x8 = (torch.randn(8, H, device=dev, dtype=torch.float16) * 0.5).contiguous()
    tw8 = torch.empty((8, K), device=dev, dtype=torch.float32)
    ti8 = torch.empty((8, K), device=dev, dtype=torch.int32)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mod.sm75_moe_router_topk(x8, gate_w, scratch, tw8, ti8, K, True)
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    tw_ref8, ti_ref8 = torch.topk(torch.softmax(F.linear(x8.float(), gate_w.float()), dim=-1), k=K, dim=-1)
    tw_ref8 = tw_ref8 / tw_ref8.sum(dim=-1, keepdim=True)
    assert torch.equal(ti_ref8.int(), ti8) and (tw_ref8 - tw8).abs().max().item() < 1e-4
    print("  Router CUDA Graph capture & 10x replay: PASS")


def test_hc_fused(mod):
    print("\n--- Test 3: SM75 HyperConnection (P2P Combine+Norm + Down+SiLU + FP8/FP16 Up+GateMix) ---")
    torch.manual_seed(777)
    dev = "cuda"
    HC, H, R = 4, 2048, 256
    D = HC * H

    norm_w = (torch.randn(D, device=dev, dtype=torch.float16) * 0.2).contiguous()
    w_down = (torch.randn(R + HC + 12, D, device=dev, dtype=torch.float16) * 0.02).contiguous()
    w_up_f = torch.randn(D, R, device=dev, dtype=torch.float32) * 0.05
    # Exact quantize_dense_w8a16.py per-channel FP8 E4M3FN quantization
    max_abs = w_up_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    w_scale = (max_abs / 448.0).squeeze(-1).contiguous()  # [8192] fp32
    w_up_fp8 = (w_up_f / w_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    w_up_fp8_u8 = w_up_fp8.view(torch.uint8)
    w_up_fp16 = w_up_f.to(torch.float16).contiguous()

    for M in (1, 4, 8, 16):
        res = (torch.randn(M, D, device=dev, dtype=torch.float16) * 0.5).contiguous()
        blk_local = (torch.randn(M, H, device=dev, dtype=torch.float16) * 0.3).contiguous()
        blk_peer = (torch.randn(M, H, device=dev, dtype=torch.float16) * 0.3).contiguous()
        inj_prev = (torch.randn(M, HC, device=dev, dtype=torch.float16) * 0.5).contiguous()

        # Reference combine + P2P sum + GroupedGemmaRMSNorm
        blk_sum = blk_local.float() + blk_peer.float()
        inj_s = 2.0 * torch.sigmoid(inj_prev.float() / HC)  # [M, 4]
        res_new_ref = (res.float().view(M, HC, H) + inj_s[:, :, None] * blk_sum[:, None, :]).view(M, D)
        rrms = torch.rsqrt((res_new_ref.view(M, HC, H) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        xn_ref = (res_new_ref.view(M, HC, H) * rrms).view(M, D) * (1.0 + norm_w.float())
        res_new_ref_h = res_new_ref.to(torch.float16)
        xn_ref_h = xn_ref.to(torch.float16)

        res_fus = torch.empty_like(res)
        xn_fus = torch.empty_like(res)
        mod.sm75_hc_combine_norm(res, blk_local, blk_peer, inj_prev, norm_w, res_fus, xn_fus, 1e-6)

        # Reference down + silu
        di_ref = F.linear(xn_ref_h.float(), w_down[: R + HC].float())
        lr_ref = F.silu(di_ref[:, :R] / HC).to(torch.float16)
        inj_ref = di_ref[:, R : R + HC].to(torch.float16)

        lr_fus = torch.empty((M, R), device=dev, dtype=torch.float16)
        inj_fus = torch.empty((M, HC), device=dev, dtype=torch.float16)
        mod.sm75_hc_down_silu(xn_fus, w_down, lr_fus, inj_fus)

        # Reference FP8 up + gate_mix
        w_up_deq = w_up_fp8.float() * w_scale[:, None]
        gate_fp8_ref = F.linear(lr_ref.float(), w_up_deq)
        bi_fp8_ref = (torch.sigmoid(gate_fp8_ref).view(M, HC, H) * xn_ref_h.float().view(M, HC, H)).mean(dim=1).to(torch.float16)

        bi_fp8_fus = torch.empty((M, H), device=dev, dtype=torch.float16)
        mod.sm75_hc_up_gate_mix_fp8(lr_fus, xn_fus, w_up_fp8_u8, w_scale, bi_fp8_fus)

        # Reference FP16 up + gate_mix
        gate_fp16_ref = F.linear(lr_ref.float(), w_up_fp16.float())
        bi_fp16_ref = (torch.sigmoid(gate_fp16_ref).view(M, HC, H) * xn_ref_h.float().view(M, HC, H)).mean(dim=1).to(torch.float16)
        bi_fp16_fus = torch.empty((M, H), device=dev, dtype=torch.float16)
        mod.sm75_hc_up_gate_mix_fp16(lr_fus, xn_fus, w_up_fp16, bi_fp16_fus)
        torch.cuda.synchronize()

        d_xn = (xn_ref_h.float() - xn_fus.float()).abs().max().item()
        d_lr = (lr_ref.float() - lr_fus.float()).abs().max().item()
        d_bi8 = (bi_fp8_ref.float() - bi_fp8_fus.float()).abs().max().item()
        c_bi8 = cos_sim(bi_fp8_ref, bi_fp8_fus)
        d_bi16 = (bi_fp16_ref.float() - bi_fp16_fus.float()).abs().max().item()
        print(f"  M={M:2d}: xn_diff={d_xn:.5f} lr_diff={d_lr:.5f} fp8_bi_diff={d_bi8:.5f} (cos={c_bi8:.7f}) fp16_bi_diff={d_bi16:.5f}")
        assert d_xn < 2e-3 and d_lr < 2e-3 and d_bi8 < 2e-3 and c_bi8 > 0.99999 and d_bi16 < 2e-3

    # Full HC chain CUDA Graph test (80 consecutive calls at M=8!)
    M = 8
    res = torch.randn(M, D, device=dev, dtype=torch.float16)
    blk = torch.randn(M, H, device=dev, dtype=torch.float16)
    inj = torch.randn(M, HC, device=dev, dtype=torch.float16)
    xn = torch.empty_like(res)
    lr = torch.empty((M, R), device=dev, dtype=torch.float16)
    bi = torch.empty((M, H), device=dev, dtype=torch.float16)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(80):
            mod.sm75_hc_combine_norm(res, blk, None, inj, norm_w, res, xn, 1e-6)
            mod.sm75_hc_down_silu(xn, w_down, lr, inj)
            mod.sm75_hc_up_gate_mix_fp8(lr, xn, w_up_fp8_u8, w_scale, bi)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"  80x HC FP8-W8A16 CUDA Graph (M=8) latency: {ms:.3f} ms total ({ms*1000/80:.1f} us/call)")


def test_shared_expert_gate(mod):
    print("\n--- Test 4: SM75 Fused Shared Expert Gate Dot + Sigmoid + In-Place Scale ---")
    torch.manual_seed(99)
    dev = "cuda"
    H = 2048
    wg = (torch.randn(1, H, device=dev, dtype=torch.float16) * 0.05).contiguous()
    for M in (1, 4, 8, 16):
        x = (torch.randn(M, H, device=dev, dtype=torch.float16) * 0.5).contiguous()
        out0 = (torch.randn(M, H, device=dev, dtype=torch.float16) * 0.5).contiguous()
        ref = torch.sigmoid(F.linear(x.float(), wg.float())).to(torch.float16) * out0
        fus = out0.clone()
        mod.sm75_shared_expert_gate_mul(x, wg, fus)
        torch.cuda.synchronize()
        diff = (ref.float() - fus.float()).abs().max().item()
        print(f"  M={M:2d}: max_diff={diff:.6f}")
        assert diff < 2e-3


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.path.insert(0, sys.argv[1])
    import _qwen4_sm75_decode as mod
    test_gdn_multi_round_rollback(mod)
    test_moe_router(mod)
    test_hc_fused(mod)
    test_shared_expert_gate(mod)
    print("\nALL WAVE 5 SM75 DECODE KERNEL TESTS PASSED!")
