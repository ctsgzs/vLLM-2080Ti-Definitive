# SPDX-License-Identifier: Apache-2.0
"""Check both rank-local heads against dense W8 logits on one free SM75 GPU."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from vllm.v1.worker.gpu.spec_decode.sm75_draft_w8 import (
    W8Head,
    load_shard,
    local_vocab,
    pack_rows,
)


def reference_rows(path, ids):
    if path is None:
        for block in ids.split(4096):
            yield torch.randn((len(block), 2048), device="cuda", dtype=torch.half)
        return
    for p in sorted(path.glob("*.safetensors")):
        with safe_open(p, framework="pt", device="cpu") as f:
            if {"lm_head.weight", "lm_head.weight_scale"}.issubset(f.keys()):
                raw = f.get_tensor("lm_head.weight").view(torch.uint8)
                scale = f.get_tensor("lm_head.weight_scale")
                for block in ids.split(4096):
                    values = raw[block].view(torch.float8_e4m3fn).cuda().float()
                    yield (values * scale[block].cuda()).half()
                return
    raise AssertionError("Missing FP8 output head")


def check(path, rank):
    ids = local_vocab(rank)
    assert ids.numel() == 73728
    assert (ids[0].item(), ids[-1].item()) == ((0, 73727), (73728, 248319))[rank]
    # Integer activations give exact FP32 accumulation for the reference GEMM
    # and the fused kernel, regardless of summation order.
    x = torch.randint(-2, 3, (7, 2048), device="cuda").half()
    x[0].zero_()  # all logits tie, select the lowest IDs
    x[1].zero_()
    x[1, 123] = 1
    scores, tiles, factors = [], [], []
    for rows in reference_rows(path, ids):
        if path is None:
            tile, factor = pack_rows(rows)
            tiles.append(tile)
            factors.append(factor)
        scale = (rows.abs().float().amax(dim=1) / 127).clamp_min(1e-8)
        q = torch.round(rows.float() * scale.reciprocal()[:, None]).clamp(-127, 127)
        scores.append((x.float() @ q.T) * scale)
    if path is None:
        packed, scales = torch.cat(tiles), torch.cat(factors)
    else:
        packed, scales = load_shard(path, ids, torch.device("cuda"))
    model = SimpleNamespace(
        compute_candidates=lambda h: h, candidate_logits_processor=None
    )
    head = W8Head(model, ids, packed, scales)
    assert head(x[1:]).shape == (6, 2048)  # unsupported shapes use the original
    args = x, packed, scales, head.ids, head.values, head.positions
    head.kernel(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        values, tokens = head.kernel(*args)
    dense = torch.cat(scores, dim=1)
    for sign in (1, -1):
        if sign < 0:
            x.neg_()
        graph.replay()
        order = torch.argsort(sign * dense, descending=True, stable=True)[:, :16]
        assert torch.equal(tokens, head.ids[order])
        assert torch.equal(values, sign * dense.gather(-1, order))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    torch.manual_seed(14)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for rank in range(2):
            check(args.weights, rank)
    print("PASS SM75 W8 Top16, both shards, CUDA graph, ties, fallback")
