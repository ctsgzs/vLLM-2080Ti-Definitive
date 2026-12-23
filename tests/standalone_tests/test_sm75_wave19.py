# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Run inside the Wave 19 image with one SM75 GPU."""

import os
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from vllm.models.qwen4_exp.nvidia import ngram_embedding as ple


class FixtureIDs:
    def __init__(self, ids):
        self.ids = ids

    def compute_ngram_ids(self, input_ids, query_start_loc, ngram_context):
        return self.ids[: input_ids.shape[0]]


def check_hc():
    from _qwen4_sm75_decode import sm75_hc_down_silu

    def run(x, padded, w, out, gate):
        for i, src in enumerate((x, padded)):
            sm75_hc_down_silu(src, w, out[i], None if gate is None else gate[i])

    # A padded stride keeps the old 8-row kernel. Update the operands in
    # place to test the specialized path and scratch reuse under replay.
    args = {"device": "cuda", "dtype": torch.float16}
    for rows in (256, 260, 272):
        x = torch.empty(8, 8192, **args)
        w = torch.empty(rows, 8192, **args)
        padded = torch.empty(8, 8208, **args)[:, :8192]
        out = torch.empty(2, 8, 256, **args)
        gate = torch.empty(2, 8, 4, **args) if rows > 256 else None

        x.normal_()
        w.normal_(0, 0.02)
        padded.copy_(x)
        run(x, padded, w, out, gate)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            run(x, padded, w, out, gate)
        for _ in range(4):
            x.normal_()
            w.normal_(0, 0.02)
            padded.copy_(x)
            graph.replay()
            assert torch.equal(out[0].view(torch.int16), out[1].view(torch.int16))
            if gate is not None:
                assert torch.equal(gate[0].view(torch.int16), gate[1].view(torch.int16))


def check_ple(path: Path) -> None:
    rows = torch.randint(0, 256, (131, 72), dtype=torch.uint8)
    header = struct.pack(
        "<16sQIIIQ20s", ple._PLE_NF4G32_MAGIC, len(rows), 128, 32, 72, 0, b""
    )
    path.write_bytes(header + rows.numpy().tobytes())
    cls = ple.Qwen4ExpPLEDiskOffloadEmbedding
    embedding = cls.__new__(cls)
    torch.nn.Module.__init__(embedding)
    embedding.org_vocab_size = len(rows)
    embedding._pin_memory = True
    embedding._pending_stage_future = None
    shape = (8, 16)
    embedding._host_ids = torch.empty(shape, dtype=torch.long, pin_memory=True)
    device = torch.device("cuda", 0)

    def init():
        embedding._init_nf4_mmap(str(path), shape, 128, torch.float16, device, True)

    with patch.dict(os.environ, SM75_PLE_ASYNC="0"):
        init()
        assert embedding._sm75_enqueue is None
    with patch.dict(os.environ, SM75_PLE_READAHEAD="1"):
        init()
        assert embedding._sm75_enqueue is None
    init()
    assert embedding._sm75_enqueue is not None

    # Queue successive steps without an intervening host sync. Include the
    # old staging route as well as negative and out-of-table IDs.
    tokens = torch.zeros(8, dtype=torch.long, device=device)
    ids = torch.empty(shape, dtype=torch.long, device=device)
    module = FixtureIDs(ids)
    checks = []
    for i, n in enumerate((8, 8, 8, 1, 8, 7, 8, 8)):
        cpu = (torch.arange(128).reshape(shape) + 17 * i) % (len(rows) + 2) - 1
        ids.copy_(cpu, non_blocking=True)
        ple.stage_host_rows([(module, embedding)], tokens[:n], tokens, tokens)
        got = embedding._nf4_staging[:n].clone()
        valid = (cpu >= 0) & (cpu < len(rows))
        expected = rows[cpu.clamp(0, len(rows) - 1)]
        expected[~valid] = 0
        checks.append((got, expected[:n]))
    for got, expected in checks:
        assert torch.equal(got.cpu(), expected)


if __name__ == "__main__":
    with (
        TemporaryDirectory() as tmp,
        patch.dict(
            os.environ,
            SM75_PLE_ASYNC="1",
            SM75_PLE_AUX_STREAM="1",
            SM75_PLE_READAHEAD="0",
            VLLM_QWEN4_PLE_NF4_WARMUP="0",
        ),
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        check_hc()
        check_ple(Path(tmp) / "rows.bin")
    print("PASS M8 HC, stream-ordered PLE and fallback bytes")
