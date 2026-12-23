# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Check SM75 split vocabulary filtering and W8A16 drafts on one GPU."""

from types import SimpleNamespace

import torch
from vllm.v1.sample.ops import topk_topp_triton as sampler
from vllm.v1.worker.gpu.spec_decode import sm75_draft_int8 as draft
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.spec_decode.sm75_depth import _choose_v35_depth

VOCAB = 248320


def examples():
    x = torch.randn(8, VOCAB, device="cuda") * 3
    yield x
    yield x.half().float()
    yield (x * 2).round() / 2
    # A tie crossing tile boundaries and a threshold inside a group of ties.
    tied = x.clone()
    tied[:, ::4096] = 20
    tied[:, 1::8192] = 20
    tied[:, -5:] = 21
    yield tied
    masked = torch.full_like(x, -torch.inf)
    for row, n in enumerate((0, 1, 2, 19, 20, 21, 31, 8192)):
        masked[row, -n - 1 : -1] = x[row, -n - 1 : -1]
    yield masked
    # First tile has no finite values, or is unrepresentative of the rest.
    x[0, :8192] = -torch.inf
    x[1, :8192] = 100
    x[2].zero_()
    x[3, :8192] *= 1e-4
    x[3, 8192:] = x[3, 8192:].abs() + 1
    yield x


def check():
    assert torch.cuda.get_device_capability() == (7, 5)
    assert hasattr(sampler, "_sm75_gather")
    k = torch.full((9,), 20, device="cuda", dtype=torch.int32)
    p = torch.full((9,), 0.9, device="cuda")
    logits = torch.empty(9, VOCAB, device="cuda")
    trial = torch.empty_like(logits[:8])

    def split():
        sampler.apply_top_k_top_p_triton(trial, k[:8], p[:8], has_topp_only_rows=False)

    # Allocate the largest shared scratch buffer before capturing. Growing
    # it for the nine-row reference later would free the graph's workspace.
    logits.zero_()
    sampler.apply_top_k_top_p_triton(logits, k, p, has_topp_only_rows=False)
    trial.normal_()
    split()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        split()
    for mixed in (False, True):
        if mixed:
            k.copy_(k.new_tensor([1, 2, 8, 19, 20, 21, 128, VOCAB, 20]))
            p.copy_(p.new_tensor([0.1, 0.5, 0.95, 1, 0.8, 0.7, 0.99, 1, 0.9]))
        for sample in examples():
            logits[:8].copy_(sample)
            logits[8].copy_(sample[0])
            trial.copy_(sample)
            # Nine rows select the original serial sweep with the same tile size.
            sampler.apply_top_k_top_p_triton(logits, k, p, has_topp_only_rows=False)
            graph.replay()
            assert not torch.isnan(sample).any()
            assert not torch.isnan(trial).any()
            assert torch.equal(trial.view(torch.int32), logits[:8].view(torch.int32))

            # The first token uses a separate one-row Triton specialization.
            one = sampler.apply_top_k_top_p_triton(
                sample[:1].clone(), k[:1], p[:1], has_topp_only_rows=False
            )
            assert torch.equal(one.view(torch.int32), logits[:1].view(torch.int32))

    # The mixed-task sampler uses top-p without top-k. Warm its one-row
    # and eight-row graphs in the same cache as the joint sampler.
    x = torch.randn_like(trial)
    one = sampler.apply_top_k_top_p_triton(x[:1].clone(), None, p[:1])
    batch = sampler.apply_top_k_top_p_triton(x, None, p[:8])
    assert torch.equal(one.view(torch.int32), batch[:1].view(torch.int32))


def check_draft():
    def original(layer, x, bias=None):
        return torch.nn.functional.linear(x, layer.weight, bias)

    for (k, n), schedule in draft.SCHEDULES.items():
        w = torch.randn(n, k, device="cuda", dtype=torch.float16).mul_(0.02)
        w[0].zero_()
        layer = SimpleNamespace(weight=w, quant_method=SimpleNamespace(apply=original))
        bound = None
        if k == 3072:
            bound = torch.linalg.vector_norm(w.float(), dim=1).amax().item()
        op = draft.DraftApply(layer, schedule, bound)
        x = torch.empty(8, k, device="cuda", dtype=torch.float16).normal_()
        assert torch.equal(op(layer, x), original(layer, x))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = op(layer, x)
            fallback = op(layer, x[:1])
        # Small integer activations keep every INT8 product and partial sum
        # exactly representable in FP32, independent of the MMA schedule.
        scale = w.float().abs().amax(dim=1) / 127
        scale[0] = 1.0
        q = torch.round(w.float() / scale[:, None]).clamp(-127, 127)
        if bound is not None:
            assert torch.all(torch.linalg.vector_norm(q, dim=1) * op.scale <= bound)
        else:
            assert torch.equal(op.scale, scale)
        for _ in range(2):
            x.random_(-3, 4)
            graph.replay()
            expected = ((x.float() @ q.T) * op.scale).half()
            assert torch.equal(out, expected)
            assert torch.equal(fallback, original(layer, x[:1]))


def check_depth():
    scores = torch.empty(1, 7, 16, device="cuda")
    active = torch.empty(1, device="cuda", dtype=torch.int32)
    slots = torch.zeros(8, device="cuda", dtype=torch.int32)
    positions = torch.arange(8, device="cuda", dtype=torch.int32)
    cu = slots.new_tensor([0, 8])
    seed = torch.tensor([20], device="cuda", dtype=torch.int64)
    tokens = positions + 10
    for sampled in (False, True):
        temp = scores.new_tensor([0.7 if sampled else 0.0])
        for peak, expected in ((0, 2), (32, 8)):
            scores.zero_()
            scores[:, :, 0] = peak
            _choose_v35_depth[(1,)](
                scores, scores.stride(1), active, sampled, num_warps=1
            )
            assert active.item() == expected
        # Make every valid proposal certain, then put a different target token
        # at the boundary. The placeholder must take the full target path.
        for depth in range(2, 9):
            logits = scores.new_full((8, 256), -torch.inf)
            logits[positions, tokens + 1] = 0
            logits[depth - 1].fill_(-torch.inf)
            logits[depth - 1, 199] = 0
            drafts = torch.where(positions < depth, tokens, -1)
            out, n = rejection_sample(
                logits,
                None,
                drafts,
                cu,
                positions,
                slots[:1],
                slots,
                positions,
                temp,
                seed,
                7,
            )
            assert n.item() == depth
            assert torch.equal(out[0, : depth - 1], tokens[1:depth])
            assert out[0, depth - 1].item() == 199


if __name__ == "__main__":
    torch.manual_seed(20)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check()
        check_draft()
        check_depth()
    print("PASS SM75 top-k/top-p masks, draft W8A16, FP16 fallback and K7 rejection")
