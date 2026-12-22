# SPDX-License-Identifier: Apache-2.0
"""Compare Wave 17 HC gather and split QKVZ with a full projection on two GPUs."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, url):
    torch.cuda.set_device(rank)
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.model_executor.kernels.linear.scaled_mm.sm75_prefill import prefill_mm
    from vllm.models.qwen4_exp.nvidia import model

    assert torch.cuda.get_device_capability() == (7, 5)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    comm = PyNcclCommunicator(dist.group.WORLD, device=rank)
    try:
        assert comm.available and not comm.disabled
        tp = SimpleNamespace(device_communicator=SimpleNamespace(pynccl_comm=comm))
        with patch.object(model, "get_tp_group", return_value=tp):
            torch.manual_seed(17)
            x = torch.randn(4032, 2048, dtype=torch.float16).cuda()
            weight = torch.randn(6144, 2048, device="cuda", dtype=x.dtype)
            attn = SimpleNamespace(
                tp_rank=rank,
                in_proj_qkvz=SimpleNamespace(_sm75_prefill_weight=weight),
            )
            gather = model._sm75_gdn_gather_project
            assert gather(attn, x) is None
            for batch in (x, -x):
                full, projected = gather(attn, batch.chunk(2)[rank])
                assert torch.equal(full, batch)
                assert torch.equal(projected, prefill_mm(batch, weight))
            tp.device_communicator.pynccl_comm = None
            assert gather(attn, x.chunk(2)[rank]) is None
        dist.barrier()
    finally:
        comm.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(worker, args=((Path(folder) / "ag").as_uri(),), nprocs=2)
    print("PASS TP2 PyNCCL gather, both rank orders, QKVZ and fallback")
