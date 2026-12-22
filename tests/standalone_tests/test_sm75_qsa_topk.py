# SPDX-License-Identifier: Apache-2.0
"""Check SM75 prefill block selection on real CUDA in the Wave 17 image."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as idx


@torch.inference_mode()
def dispatch():
    import _qwen4_sm75_topk as ext

    n = 28224
    rows = 4032
    tp = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        all_gather=lambda ids, dim: torch.cat((ids, ids), dim=dim),
    )
    q = torch.randn((rows, 4, 128), dtype=torch.float16, device="cuda")
    k = torch.randint(
        0, 64, size=(n // 64, 64, 1, 128), dtype=torch.uint8, device="cuda"
    )
    pages = torch.arange(n // 64, device="cuda", dtype=torch.int32)[None]
    loc = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    vis = (
        torch.arange(n * 4 - rows + 1, n * 4 + 1, dtype=torch.int32, device="cuda") // 4
    )
    output = torch.empty((rows, 512), dtype=torch.int32, device="cuda")
    for enabled, backend, route in [
        (True, "auto", True),
        (False, "auto", False),
        (True, "persistent", False),
    ]:
        with (
            patch(
                "vllm.forward_context.get_forward_context",
                return_value=SimpleNamespace(),
            ),
            patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp),
            patch.object(idx.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 32),
            patch.dict(os.environ, SM75_QSA_TOPK=str(int(enabled))),
            patch.object(ext, "topk512", wraps=ext.topk512) as custom,
            patch.object(idx, "_topk", wraps=idx._topk) as standard,
        ):
            idx.qsa_select_paged_prefill(
                q,
                k,
                pages,
                loc,
                vis,
                2048,
                4,
                rows,
                output,
                n * 4,
                backend,
                tune_sm75=True,
            )
            assert custom.called == route and standard.called != route
            assert custom.call_count + standard.call_count == 7
            ids = output[rows // 2 :].sort(1).values
            assert (ids[:, 1:] > ids[:, :-1]).all()
            assert (ids >= 0).all() and (ids < vis[rows // 2 :, None]).all()
            print(
                "dispatch",
                enabled,
                backend,
                custom.call_count,
                standard.call_count,
                flush=True,
            )


def check(logits, visible):
    import _qwen4_sm75_topk as ext

    out = torch.empty((len(visible), 512), device="cuda", dtype=torch.int32)
    ext.topk512(logits, visible, out)
    mask = torch.arange(logits.size(1), device="cuda")[None, :] >= visible[:, None]
    ref = logits.masked_fill(mask, -torch.inf).topk(512, dim=1).values
    indices = out.sort(dim=1).values
    assert (indices[:, 1:] > indices[:, :-1]).all()
    assert (indices >= 0).all() and (indices < visible[:, None]).all()
    values = logits.gather(1, out.long()).sort(dim=1, descending=True).values
    assert torch.equal(values, ref)


@torch.inference_mode()
def run():
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(736)
    for keys in (3024, 8064, 28224, 64512, 131040, 262080):
        ld = (keys + 63) // 64 * 64
        chunk = min(960, (32 << 20) // (ld * 4 * 32) * 32)
        visible = keys - torch.arange(chunk, device="cuda", dtype=torch.int32)
        scores = torch.rand((chunk, ld), device="cuda") * 128
        scores[0] = 0
        scores[1] = 7
        scores[2] *= 1e6
        scores[3] *= 1e-10
        scores[4] = 65 + scores[4] * 0.0001
        scores[5] = scores[5].round()
        scores[6, :512] = torch.inf
        scores[7] = 0
        scores[7, :511] = 42
        scores[8, ::2] = -0.0
        check(scores, visible)
        print("EXACT", keys, chunk, flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
        dispatch()
