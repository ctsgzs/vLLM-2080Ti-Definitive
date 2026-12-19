#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run inside the candidate image with the same read-only NF4 file as Wave 5."""

import argparse
import mmap
import os
import random
import resource
import statistics
import struct
import time
import warnings
from types import SimpleNamespace

import numpy as np
import torch

from vllm.models.qwen4_exp.nvidia import ngram_embedding as ple


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table")
    parser.add_argument("--seed", type=int, required=True, help="Vary across runs to avoid reusing pages")
    args = parser.parse_args()
    assert ple._sm75_ple_ext is not None
    header = ple._PLE_NF4G32_HEADER_SIZE
    with open(args.table, "rb") as fp:
        magic, rows, _, _, width, _, _ = struct.unpack("<16sQIIIQ20s", fp.read(header))
    assert magic == ple._PLE_NF4G32_MAGIC and width == ple._PLE_NF4G32_ROW_BYTES
    mm = np.memmap(args.table, dtype=np.uint8, mode="r", offset=header, shape=(rows, width))
    mm._mmap.madvise(mmap.MADV_RANDOM)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        table = torch.from_numpy(mm)
    # 16 n-gram heads per position in the deployed Qwen4-35B.
    heads = 16
    fixture = SimpleNamespace(
        _nf4_mmap_enabled=True,
        _nf4_mmap=mm,
        _nf4_table=table,
        _nf4_host=torch.empty((32, heads, width), dtype=torch.uint8),
    )
    os.environ["SM75_PLE_AUX_STREAM"] = "1"
    stage = ple.Qwen4ExpPLEDiskOffloadEmbedding._stage_cpu_rows

    def run(ids, enabled):
        os.environ["SM75_PLE_READAHEAD"] = str(enabled)
        fixture._host_ids = ids
        fixture._nf4_host.fill_(165)
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        start = time.perf_counter_ns()
        stage(fixture, len(ids))
        us = (time.perf_counter_ns() - start) / 1000
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults
        assert torch.equal(fixture._nf4_host[:len(ids)], table[ids])
        return us, faults

    # First straddling row (the first page can end on a row boundary).
    edge = next(i for i in range(rows)
                if (header + i * width) % mmap.PAGESIZE + width > mmap.PAGESIZE)
    ids = torch.tensor([[edge, rows - 1, 0, edge + 1] * 4])
    for flag in (0, 1):
        run(ids, flag)
        # The native gather zero-fills out-of-range IDs.
        fixture._host_ids = torch.tensor([[-1, rows] * 8])
        fixture._nf4_host[0].fill_(165)
        stage(fixture, 1)
        assert not fixture._nf4_host[0].any()
    rng = random.Random(args.seed)
    for m in (8, 16, 32):
        times = {(flag, temp): [] for flag in (0, 1) for temp in ("first", "hot")}
        for rep in range(24):
            for flag in (rep % 2, 1 - rep % 2):
                ids = torch.tensor([
                    [h * (rows // heads) + rng.randrange(rows // heads) for h in range(heads)]
                    for _ in range(m)
                ])
                for temp in ("first", "hot"):
                    times[flag, temp].append(run(ids, flag))
        print(m, "positions, byte parity OK, median us / major faults",
              {k: tuple(round(statistics.median(col), 1) for col in zip(*t))
               for k, t in times.items()}, flush=True)


if __name__ == "__main__":
    main()
