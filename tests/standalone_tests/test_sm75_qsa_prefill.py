# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Run in the Wave 18 image on one idle 2080 Ti with this script."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.models.qwen4_exp.nvidia.ops import qsa, sm75_qsa_prefill
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import expand_qsa_block_indices
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl


def test_qsa_prefill():
    torch.manual_seed(18)
    page = 4032
    fp16 = {"device": "cuda", "dtype": torch.float16}
    i32 = {"device": "cuda", "dtype": torch.int32}
    # Like the resident layer view, page storage has gaps. Share pages across
    # logical prefixes so even the 1M offset check has a modest memory footprint.
    cache = torch.empty_strided(
        (6, page, 1, 288), (12902400, 288, 288, 1), device="cuda", dtype=torch.uint8
    )
    qsa.qsa_q4bms_encode_sm75(
        torch.randn((6 * page, 1, 256), **fp16),
        torch.randn((6 * page, 1, 256), **fp16),
        cache,
        torch.arange(6 * page, device="cuda"),
    )
    query = torch.randn((page, 8, 256), **fp16)
    gate = torch.randn_like(query)
    selected = torch.empty((page, 2052), **i32)
    layer = SimpleNamespace(sm75_q4bms=True, topk_indices_buffer=selected)
    req = torch.ones(page, **i32)
    table = torch.arange(2 * 262, **i32).view(2, 262) % 6

    def check_prefix(pages):
        length = pages * page
        positions = torch.arange(length - page, length, **i32)
        visible = (positions + 1) // 4
        blocks = torch.randint((length - page) // 4, (page, 512), **i32)
        # Include the final complete group of each query and every tail length.
        blocks[:, 0] = visible - 1
        expand_qsa_block_indices(blocks, positions, visible, 4, 2048, selected)
        lengths = torch.tensor([page, length], **i32)

        def invoke(enabled, rows, expected_calls):
            out = torch.empty_like(query)
            meta = SimpleNamespace(num_actual_tokens=rows, block_table=table)
            with (
                patch.dict(os.environ, SM75_QSA_PREFILL=enabled),
                patch(
                    "vllm.forward_context.get_forward_context",
                    return_value=SimpleNamespace(),
                ),
                patch.object(
                    sm75_qsa_prefill, "attention", wraps=sm75_qsa_prefill.attention
                ) as call,
            ):
                Qwen4ExpQSAImpl.forward(
                    None,
                    layer,
                    query,
                    cache.transpose(1, 2),
                    meta,
                    out,
                    token_to_req=req,
                    use_prefill_config=True,
                    output_gate=gate,
                    block_indices=blocks,
                    positions=positions,
                    seq_lens=lengths,
                )
                assert call.call_count == expected_calls, (
                    length,
                    rows,
                    call.call_count,
                )
            return out.narrow(0, 0, rows)

        for rows in (page, page - 1) if pages == 6 else (page,):
            expected = invoke("0", rows, 0)
            actual = invoke("1", rows, int(rows == page and pages <= 260))
            assert expected.isfinite().all() and torch.equal(expected, actual), (
                length,
                rows,
            )
            print(f"length={length} rows={rows} exact output and dispatch")

    for pages in (6, 26, 260, 261):
        check_prefix(pages)
    print("PASS QSA prefill via owner and full prefill fallback")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        test_qsa_prefill()
