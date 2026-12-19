# SPDX-License-Identifier: Apache-2.0
"""Check Q4-BMS prefill bit parity on SM75. Build both extensions with the same flags."""

import argparse
import importlib.util

import torch
from test_q4bms_partial_overwrite import Q4BMS_KV_TOK_BYTES, make_kv_with_mean


def load_extension(name, path):
    spec = importlib.util.spec_from_file_location(f"{name}._qsa_sm75_sparse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--so", help="Candidate .so, defaults to installed _qsa_sm75_sparse"
    )
    parser.add_argument("--reference", help="Optional original Wave 4 .so")
    args = parser.parse_args()
    if args.so:
        mod = load_extension("candidate", args.so)
    else:
        import _qsa_sm75_sparse as mod

    torch.manual_seed(42)
    page = 4032
    cache = torch.zeros(
        (5, page, 1, Q4BMS_KV_TOK_BYTES), device="cuda", dtype=torch.uint8
    )
    slots = torch.arange(cache.size(0) * page, device="cuda")
    k, v = make_kv_with_mean(slots.numel())
    mod.qsa_q4bms_encode_sm75(k, v, cache, slots)
    # The second request has a missing middle page. Both end in partial sub-blocks.
    table = torch.tensor([[1, 3, 4], [2, -1, 0]], device="cuda", dtype=torch.int32)
    lengths = [2 * page + 7, 2 * page + 13]
    rows, topk = 33, 2048
    req = torch.arange(
        len(lengths), device="cuda", dtype=torch.int32
    ).repeat_interleave(rows)
    q = torch.randn((req.numel(), 8, 256), device="cuda", dtype=torch.float16)
    gate = torch.randn_like(q)
    idx = torch.randint(
        2 * page, (req.numel(), topk + 1), device="cuda", dtype=torch.int32
    )
    idx[:, -1] = topk
    for rid, length in enumerate(lengths):
        start = rid * rows
        # Force out-of-order repeats, both sides of a page boundary and masked entries.
        idx[start : start + rows, 0:8] = torch.tensor(
            [length - 1, 13, page, 13, page - 1, -1, 3 * page, 0], device="cuda"
        )
        idx[start : start + 6, -1] = torch.tensor(
            [0, 1, 15, 16, 17, topk - 1], device="cuda"
        )

    scale = q.size(-1) ** -0.5
    inputs = (q, cache, idx, table, req, gate)
    paged = torch.full_like(q, torch.nan)
    mod.qsa_sparse_paged_attention_q4bms_sm75(*inputs, paged, scale)
    assert (
        torch.isfinite(paged).all() and (paged[1::rows].abs().sum(dim=(1, 2)) > 0).all()
    )
    assert torch.count_nonzero(paged[0::rows]) == 0
    if args.reference:
        ref = load_extension("reference", args.reference)
        original = torch.full_like(q, torch.nan)
        ref.qsa_sparse_paged_attention_q4bms_sm75(*inputs, original, scale)
        torch.testing.assert_close(paged.view(torch.int16), original.view(torch.int16))
        print("PASS  paged vs Wave 4 reference, bitwise")

    # Match the Python prefill dispatcher, which passes one request span at a time.
    staged = torch.full_like(q, torch.nan)
    for rid, length in enumerate(lengths):
        span = slice(rid * rows, (rid + 1) * rows)
        mod.qsa_sparse_paged_attention_q4bms_staged_sm75(
            q[span],
            cache,
            idx[span],
            table,
            req[span],
            gate[span],
            staged[span],
            scale,
            rid,
            length,
        )
    torch.testing.assert_close(staged.view(torch.int16), paged.view(torch.int16))
    print("PASS  staged vs paged, bitwise")

    # In a mixed call the other request must keep reading its own paged cache.
    staged.fill_(torch.nan)
    mod.qsa_sparse_paged_attention_q4bms_staged_sm75(
        *inputs, staged, scale, 1, lengths[1]
    )
    torch.testing.assert_close(staged.view(torch.int16), paged.view(torch.int16))
    print("PASS  mixed requests vs paged, bitwise")


if __name__ == "__main__":
    main()
