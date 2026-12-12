#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check NF4 page hints and time the existing CPU gather inside the SM75 image."""

import argparse
import mmap
import os
import random
import resource
import statistics
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm.models.qwen4_exp.nvidia import ngram_embedding as ple


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, help="Path to the real NF4-g32 table")
    parser.add_argument("--seed", required=True, type=int, help="Change for fresh samples")
    args = parser.parse_args()
    header = ple._PLE_NF4G32_HEADER_SIZE
    with open(args.table, "rb") as fp:
        _, rows, dim, _, width, _, _ = struct.unpack("<16sQIIIQ20s", fp.read(header))

    cls = ple.Qwen4ExpPLEDiskOffloadEmbedding
    heads = 16  # Qwen4-35B-A3B
    edge = next(i for i in range(rows)
                if (header + i * width) % mmap.PAGESIZE + width > mmap.PAGESIZE)
    offset = header + edge * width
    start = offset - offset % mmap.PAGESIZE
    fixtures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for enabled in (False, True):
            obj = SimpleNamespace(org_vocab_size=rows, _read_executor=pool)
            with patch.dict(os.environ, VLLM_QWEN4_PLE_NF4_WARMUP="0"):
                os.environ.pop("SM75_PLE_READAHEAD", None)
                if enabled:
                    os.environ["SM75_PLE_READAHEAD"] = "1"
                cls._init_nf4_mmap(obj, args.table, (33, heads), dim,
                                   torch.float16, torch.device("cpu"), False)
            fixtures.append(obj)
            mapping = obj._nf4_mmap
            advise = Mock(wraps=mapping._mmap.madvise)
            obj._nf4_mmap = SimpleNamespace(_mmap=SimpleNamespace(madvise=advise))
            for n in (32, 33):  # 512 rows and the first larger 16-head batch
                obj._host_ids = torch.tensor([[edge, 0, rows - 1, edge] * 4] * n)
                advise.reset_mock()
                cls._stage_cpu_rows(obj, n)
                assert torch.equal(obj._nf4_host[:n], obj._nf4_table[obj._host_ids])
                if enabled and n == 32:
                    advise.assert_any_call(mmap.MADV_WILLNEED, start, offset - start + width)
                else:
                    advise.assert_not_called()
            if enabled:
                advise.side_effect = OSError("hint unavailable")
                obj._nf4_host[0].zero_()
                cls._stage_cpu_rows(obj, 1)
                assert torch.equal(obj._nf4_host[0], obj._nf4_table[obj._host_ids[0]])
            obj._nf4_mmap = mapping

        rng = random.Random(args.seed)
        for n in (8, 16, 32):
            samples = {(flag, kind): [] for flag in (0, 1) for kind in ("first", "replay")}
            for rep in range(24):
                for flag in (rep % 2, 1 - rep % 2):
                    obj = fixtures[flag]
                    ids = torch.tensor([
                        [h * (rows // heads) + rng.randrange(rows // heads) for h in range(heads)]
                        for _ in range(n)
                    ])
                    obj._host_ids = ids
                    for kind in ("first", "replay"):
                        faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
                        begin = time.perf_counter_ns()
                        cls._stage_cpu_rows(obj, n)
                        us = (time.perf_counter_ns() - begin) / 1000
                        faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults
                        assert torch.equal(obj._nf4_host[:n], obj._nf4_table[ids])
                        samples[flag, kind].append((us, faults))
            print(n, "positions, byte parity OK, median us / major faults",
                  {k: tuple(round(statistics.median(c), 1) for c in zip(*v))
                   for k, v in samples.items()}, flush=True)


if __name__ == "__main__":
    main()
