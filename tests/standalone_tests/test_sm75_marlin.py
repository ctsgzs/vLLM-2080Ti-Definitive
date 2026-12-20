# SPDX-License-Identifier: Apache-2.0
"""Run in the Wave 14 image on one SM75 GPU. No checkpoint required."""

import os
from unittest.mock import patch

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import sm75_marlin
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.scalar_type import scalar_types


def qweights(k, n):
    packed = torch.randint(
        -(1 << 31), 1 << 31, (256, k // 16, n * 2), dtype=torch.int32, device="cuda"
    )
    scales = torch.rand(256, k // 32, n, dtype=torch.float16, device="cuda")
    return packed, (scales + 0.25) * 0.004


def check(m, w1, s1, w2, s2):
    x = torch.randn(m, 2048, device="cuda", dtype=torch.float16)
    ids = torch.rand(m, 256, device="cuda").topk(8).indices.int()
    weights = torch.randn(m, 8, device="cuda").softmax(dim=-1)

    if m in (1, 8):
        for valid_rows in [m, m - 1]:
            # Same experts across rows, all eight routes distinct within each.
            padded = ids[:1].expand(m, 8).clone()
            padded[valid_rows:] = -1
            ref_ids, ref_e, ref_n = moe_align_block_size(
                padded, 8, 256, ignore_invalid_experts=True
            )
            idx, experts, count = sm75_marlin.sm75_align(padded)
            assert torch.equal(count, ref_n)
            blocks = count.item() // 8
            assert torch.equal(experts[:blocks], ref_e[:blocks])
            assert torch.equal(
                idx.view(-1, 8)[:blocks].sort().values,
                ref_ids.view(-1, 8)[:blocks].sort().values,
            )

    def reduction(inp, out, topk_ids, expert_map):
        ops.moe_sum(inp, out)
        return out

    def run(activation=MoEActivation.SILU):
        return fused_marlin_moe(
            x, w1, w2, None, None, s1, s2, weights, ids,
            scalar_types.uint4b8.id, moe_sum=reduction, activation=activation,
        )

    graphs = []
    for sort, g32 in [("0", "0"), ("1", "0"), ("0", "1")]:
        with (
            patch.dict(os.environ, SM75_MARLIN_SORT=sort, SM75_MARLIN_G32=g32),
            patch.object(sm75_marlin, "sm75_align", wraps=sm75_marlin.sm75_align) as align,
            patch.object(sm75_marlin, "sm75_gemm", wraps=sm75_marlin.sm75_gemm) as gemm,
        ):
            run()
            assert not align.called and not gemm.called
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = run()
            assert align.call_count == int(m in (1, 8) and "1" in (sort, g32))
            assert gemm.call_count == 2 * int(m in (1, 8) and g32 == "1")
            graphs.append((graph, result))

    if m == 8:
        with (
            patch.dict(os.environ, SM75_MARLIN_SORT="1", SM75_MARLIN_G32="1"),
            patch.object(sm75_marlin, "sm75_align", side_effect=AssertionError),
        ):
            # An otherwise matching gated activation must keep the original path.
            original = run(MoEActivation.GELU)
            fallback = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fallback, stream=torch.cuda.current_stream()):
                check_gelu = run(MoEActivation.GELU)
            fallback.replay()
            assert torch.equal(original, check_gelu)

    for active in ([8, 4, 2, 1, 8] if m == 8 else [m]):
        ids.copy_(torch.rand(m, 256, device="cuda").topk(8).indices)
        if active < m:
            ids[active:] = ids[0].clone()
        x.normal_()
        for graph, output in graphs:
            graph.replay()
            assert torch.isfinite(output).all()
        ref, sorted_only, direct = [v for _, v in graphs]
        assert torch.equal(ref, sorted_only)
        delta = (direct.float() - ref.float()).norm() / ref.float().norm()
        # The stock Marlin and direct MMA paths use different accumulation
        # orders. Measured L2 errors on the 2080 Ti were about 0.13–0.22%.
        assert delta.item() < 0.004, delta.item()
        print("M", m, "active", active, "relative L2", delta.item())


if __name__ == "__main__":
    torch.manual_seed(89)
    assert torch.cuda.get_device_capability() == (7, 5)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        w1, s1 = qweights(2048, 512)
        w2, s2 = qweights(256, 2048)
        for m in (1, 8, 7):
            check(m, w1, s1, w2, s2)
    print("PASS SM75 Marlin route selection and graph replay")
