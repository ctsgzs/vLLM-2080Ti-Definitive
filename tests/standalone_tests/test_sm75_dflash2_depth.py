# SPDX-License-Identifier: Apache-2.0
"""Run in the Wave 13 image on one free SM75 GPU."""

import torch
import _qwen4_sm75_decode as decode
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
from vllm.v1.worker.gpu.spec_decode.sm75_depth import choose_depth


def check():
    scores = torch.zeros(1, 7, 16, device="cuda")
    active = torch.empty(1, dtype=torch.int32, device="cuda")
    choose_depth(scores, active)
    assert active.item() == 2
    scores[:, :, 0] = 32
    choose_depth(scores, active)
    assert active.item() == 8

    x = torch.randn(8, 2048, device="cuda", dtype=torch.float16)
    w = torch.randn(256, 2048, device="cuda", dtype=torch.float16) / 32
    scratch = torch.empty(16, 256, device="cuda")
    weights = torch.empty(8, 8, device="cuda")
    ids = torch.empty_like(weights, dtype=torch.int32)
    args = x, w, scratch, weights, ids, 8, True
    decode.sm75_moe_router_topk(*args)
    original = ids.clone(), weights.clone()

    positions = torch.arange(8, device="cuda", dtype=torch.int32)
    tokens = positions + 10
    req = torch.zeros_like(tokens)
    prefill = torch.zeros_like(active)
    inputs = tokens, positions, positions, req, positions, prefill
    assert torch.equal(gather_draft_sampled(*inputs)[0], tokens)
    decode.sm75_moe_router_topk(*args, active)
    gather_draft_sampled(*inputs, active)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        decode.sm75_moe_router_topk(*args, active)
        drafts, pos = gather_draft_sampled(*inputs, active)

    # Same captured addresses, changing the depth on every replay. The row
    # before the first -1 must retain the target's unmodified expert choices.
    for m in (2, 8, 3, 7, 4, 6, 5, 8):
        active.fill_(m)
        graph.replay()
        order = torch.where(positions < m, positions, 0)
        assert torch.equal(ids, original[0][order])
        assert torch.equal(weights, original[1][order])
        assert torch.equal(drafts, torch.where(positions < m, tokens, -1))
        assert torch.equal(pos, positions)


if __name__ == "__main__":
    torch.manual_seed(13)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check()
    print("PASS SM75 depth, router and rejection mask on one captured 8-row graph")
