# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Wave 18 SM75 W4A8 down projection with original Marlin routing."""

import ctypes
from pathlib import Path

import torch

_lib = ctypes.CDLL(str(Path(__file__).with_name("_sm75_moe_down.so")))
_down = _lib.down_int8
_down.argtypes = [ctypes.c_void_p] * 9
_down.restype = ctypes.c_int


def down_int8(x, weight, scales, routes, experts, count, topk_weights, out):
    status = _down(
        x.data_ptr(),
        weight.data_ptr(),
        scales.data_ptr(),
        routes.data_ptr(),
        experts.data_ptr(),
        count.data_ptr(),
        topk_weights.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"SM75 INT8 down CUDA launch failed ({status})")
