# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Decode-only GEMM for SM75 channel-scaled FP8 in the Marlin 16x64 layout."""

import ctypes
from pathlib import Path

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)
_lib = ctypes.CDLL(str(Path(__file__).with_name("_sm75_dense.so")))
_gemm = _lib.dense14
_gemm.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
_gemm.restype = None

# (K, N) -> (warps, split-K) from Wave 14's captured TP2 SM75 measurements.
_SCHEDULES = {
    (2048, 6144): (8, 1),
    (2048, 4608): (8, 1),
    (2048, 2048): (8, 1),
    (2048, 512): (4, 8),
    (2048, 1024): (4, 4),
    (256, 2048): (8, 1),
    (512, 2048): (8, 1),
}


def sm75_dense(x, weight, scales, n, k):
    m = x.shape[0]
    schedule = _SCHEDULES.get((k, n))
    if (
        schedule is None
        or m not in (1, 8)
        or x.shape != (m, k)
        or weight.shape != (k // 16, n * 4)
        or scales.shape != (1, n)
        or x.dtype != torch.float16
        or weight.dtype != torch.int32
        or scales.dtype != torch.float16
        or weight.device != x.device
        or scales.device != x.device
        or not (x.is_contiguous() and weight.is_contiguous() and scales.is_contiguous())
        or x.data_ptr() % 4
        or weight.data_ptr() % 16
        or scales.data_ptr() % 2
    ):
        return None

    warps, splits = (4, 1) if (m, k, n) == (8, 256, 2048) else schedule
    y = x.new_empty((m, n))
    tmp = x.new_empty((splits, m, n), dtype=torch.float32) if splits > 1 else None
    with torch.cuda.device(x.device):
        _gemm(
            x.data_ptr(),
            weight.data_ptr(),
            scales.data_ptr(),
            tmp.data_ptr() if tmp is not None else None,
            y.data_ptr(),
            m,
            n,
            k,
            warps,
            splits,
            torch.cuda.current_stream().cuda_stream,
        )
    logger.info_once("SM75 dense FP8 captured M=%d K=%d N=%d", m, k, n)
    return y
