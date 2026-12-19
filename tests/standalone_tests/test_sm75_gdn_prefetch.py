#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare two flash_qla_legacy_gdn.so builds with identical SM75 inputs."""

import argparse
import importlib.util
import itertools
import statistics

import torch


def load_ext(label, path):
    spec = importlib.util.spec_from_file_location(f"{label}.flash_qla_legacy_gdn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(modules, lengths, *, packed=False, q_heads=8, odd_v=False, repeats=0):
    batch = 1 if packed else len(lengths)
    tokens = sum(lengths) if packed else lengths[0]
    opts = {"device": "cuda", "dtype": torch.float32}
    qk_shape = (batch, tokens, q_heads, 128)
    q, k = [
        torch.nn.functional.normalize(torch.randn(qk_shape, **opts), dim=-1).half()
        for _ in range(2)
    ]
    v = torch.randn(batch * tokens * 16 * 128 + int(odd_v), **opts).half()
    v = v[int(odd_v) :].view(batch, tokens, 16, 128)
    gate = -0.1 * torch.rand(batch, tokens, 16, **opts)
    beta = torch.rand(batch, tokens, 16, **opts)
    initial = torch.randn(len(lengths), 16, 128, 128, **opts)
    state = initial.clone()
    args = (q, k, v, gate, beta, state, 128**-0.5)
    if packed:
        offsets = torch.tensor(
            [0, *itertools.accumulate(lengths)], device="cuda", dtype=torch.int32
        )
        args += (offsets,)
    op = "gdn_forward_varlen" if packed else "gdn_forward"
    calls = [getattr(m, op) for m in modules]
    # The kernel updates the initial state in place. Snapshot it before reusing it.
    output, final = [x.clone() for x in calls[0](*args)]
    state.copy_(initial)
    got, got_final = calls[1](*args)
    for a, b in ((output, got), (final, got_final)):
        assert torch.isfinite(a).all()
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (lengths, a.shape)
    assert got.dtype == torch.float16 and got_final.dtype == torch.float32
    print(f"lengths={lengths} packed={packed} Hq={q_heads} odd_v={odd_v} bitwise OK")
    if not repeats:
        return

    pairs = [[], []]
    for i in range(repeats):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            state.copy_(initial)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            calls[j](*args)
            end.record()
            pairs[j].append((start, end))
    torch.cuda.synchronize()
    base, new = [[a.elapsed_time(b) for a, b in seq] for seq in pairs]
    print(
        f"median ms {statistics.median(base):.5f} -> {statistics.median(new):.5f}, "
        f"paired time ratio {statistics.median(b/a for a, b in zip(base, new)):.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="Original flash_qla_legacy_gdn.so")
    parser.add_argument("candidate", help="Rebuilt flash_qla_legacy_gdn.so")
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (7, 5)
    modules = load_ext("base", args.baseline), load_ext("new", args.candidate)
    torch.manual_seed(4441)
    compare(modules, [1])
    compare(modules, [17])
    compare(modules, [4032], repeats=18)
    compare(modules, [3943], repeats=10)
    compare(modules, [124], repeats=10)
    compare(modules, [127, 127], repeats=10)
    compare(modules, [3, 7, 0, 113], packed=True)
    compare(modules, [3017, 1015], packed=True, repeats=10)
    compare(modules, [1008] * 4, packed=True, repeats=10)
    compare(modules, [29], q_heads=4)
    compare(modules, [29], odd_v=True)


if __name__ == "__main__":
    main()
