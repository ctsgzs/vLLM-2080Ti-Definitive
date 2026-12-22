# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on vLLM.
"""One-CTA Marlin metadata for the SM75 Qwen4 Top8 router."""

import ctypes
from pathlib import Path

import torch

_lib = ctypes.CDLL(str(Path(__file__).with_name("_sm75_marlin.so")))
_align = _lib.align_m14
_align.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
_align.restype = None


def sm75_align(topk_ids: torch.Tensor):
    m = topk_ids.shape[0]
    routes = topk_ids.new_empty((m * 8 * 8,))
    experts = topk_ids.new_empty((m * 8,))
    count = topk_ids.new_empty((1,))
    with torch.cuda.device(topk_ids.device):
        _align(
            topk_ids.data_ptr(),
            routes.data_ptr(),
            experts.data_ptr(),
            count.data_ptr(),
            m,
            torch.cuda.current_stream().cuda_stream,
        )
    return routes, experts, count


_gemm = _lib.gemm_m14
_gemm.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
_gemm.restype = None


def sm75_gemm(
    x, out, packed, bias, scales, global_scale, zeros, workspace,
    routes, experts, count, weights, *, top_k, **kwargs,
):
    # Measured Turing schedules on v33 widths. For M=8 use the four-active-row
    # schedule with the same graph for every verification depth.
    down = top_k == 1
    rows = weights.numel()
    warps = (2 if down else 8) if rows == 8 else (1 if down else 4)
    with torch.cuda.device(x.device):
        _gemm(
            x.data_ptr(), packed.data_ptr(), scales.data_ptr(),
            routes.data_ptr(), experts.data_ptr(), count.data_ptr(),
            weights.data_ptr(), out.data_ptr(), rows, down, warps,
            torch.cuda.current_stream().cuda_stream,
        )
    return out
