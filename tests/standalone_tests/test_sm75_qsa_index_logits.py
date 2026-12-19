# SPDX-License-Identifier: Apache-2.0
"""Run in the optional Wave 9 container on one SM75 GPU.

Use real CUDA kernels on a non-default stream. Simulate rank 1 of TP2 and
compare the logit buffers passed to top-k, including negative-infinity padding.
Top-k selection and TP exchange are outside this check.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as idx


@torch.inference_mode()
def check(rows, n, enabled, budget=32):
    ld = (n + 63) // 64 * 64
    q = torch.randn((rows, 4, 128), dtype=torch.half, device="cuda")
    k = torch.randn((ld // 64, 64, 1, 128), dtype=torch.half, device="cuda")
    pages = torch.arange(ld // 64, dtype=torch.int32, device="cuda")[None]
    loc = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    vis = (
        torch.arange(n * 4 - rows + 1, n * 4 + 1, dtype=torch.int32, device="cuda") // 4
    )
    out = torch.zeros((rows, 512), dtype=torch.int32, device="cuda")
    tp = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        all_gather=lambda x, dim: torch.cat((x, x), dim=dim),
    )
    ref = torch.empty(
        (rows if n < 2048 else rows // 2, ld), dtype=torch.float32, device="cuda"
    )
    ext = idx._qwen4_sm75_index_logits
    assert ext is not None
    errors = []
    for active in (False, True):
        offset = 0

        def observe(logits, *args, active=active):
            nonlocal offset
            dest = ref[offset : offset + logits.shape[0]]
            if active:
                errors.append(
                    (dest.view(torch.int32) != logits.view(torch.int32)).count_nonzero()
                )
            else:
                dest.copy_(logits)
            offset += logits.shape[0]

        with (
            patch(
                "vllm.forward_context.get_forward_context",
                return_value=SimpleNamespace(),
            ),
            patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp),
            patch.object(idx.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", budget),
            patch.object(idx, "_qwen4_sm75_index_logits", ext if active else None),
            patch.object(ext, "index_logits", wraps=ext.index_logits) as launch,
            patch.object(idx, "_topk", observe),
        ):
            idx.qsa_select_paged_prefill(
                q, k, pages, loc, vis, 2048, 4, rows, out, n * 4, tune_sm75=True
            )
            assert launch.called == (active and enabled), (rows, n, budget)
            assert offset == ref.size(0)
    assert not torch.stack(errors).sum().item(), (rows, n, budget)
    print("EXACT", rows, n, budget, "MMA" if enabled else "fallback")


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(734)
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (3024, 8064, 28224, 64512, 248976, 262080):
            check(4032, n, True)
        check(4032, 1008, False)
        check(4032, 2016, False)
        check(4032, 28225, False)
        check(4030, 28224, False)
        check(4032, 28224, False, budget=64)
