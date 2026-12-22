# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Wave 17 SM75 W4G32 gate/up with INT8 input quantization and SiLU."""

import ctypes
from pathlib import Path

import torch

_lib = ctypes.CDLL(str(Path(__file__).with_name("_sm75_moe_prefill.so")))
_gate = _lib.gate_up_silu
_gate.argtypes = [ctypes.c_void_p] * 9
_gate.restype = ctypes.c_int


def gate_up_silu(x, weight, scales, routes, experts, count, scratch, out):
    status = _gate(
        x.data_ptr(),
        weight.data_ptr(),
        scales.data_ptr(),
        routes.data_ptr(),
        experts.data_ptr(),
        count.data_ptr(),
        scratch.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"SM75 INT8 gate/up CUDA launch failed ({status})")
