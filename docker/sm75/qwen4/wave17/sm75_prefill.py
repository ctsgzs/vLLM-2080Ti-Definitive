# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Qwen4 TP2 prefill on SM75. Keep the original Marlin weights for decode."""

import ctypes
from pathlib import Path

import torch

_mm = ctypes.CDLL(str(Path(__file__).with_name("_sm75_prefill.so"))).prefill_mm
_mm.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
_mm.restype = ctypes.c_int

# Per-rank (N, K) for v35 channel-scaled FP8 projections.
_PROJECTIONS = {
    "linear_attn.in_proj_qkvz": (6144, 2048),
    "linear_attn.out_proj": (2048, 2048),
    "self_attn.qkv_proj": (5248, 2048),
    "self_attn.o_proj": (2048, 2048),
    "shared_expert.gate_up_proj": (512, 2048),
    "shared_expert.down_proj": (2048, 256),
}


def cache_weight(layer: torch.nn.Module) -> torch.Tensor | None:
    name = ".".join(getattr(layer, "prefix", "").rsplit(".", 2)[-2:])
    shape = _PROJECTIONS.get(name)
    if shape is None:
        return None
    n, k = shape
    raw = layer.weight
    scale = getattr(layer, "weight_scale", None)
    if (
        not raw.is_cuda
        or raw.dtype != torch.float8_e4m3fn
        or raw.shape != (k, n)
        or scale is None
        or scale.device != raw.device
        or scale.shape != (n, 1)
        or layer.output_size_per_partition != n
        or layer.input_size_per_partition != k
    ):
        return None
    return (raw.detach().T.half() * scale.detach().half()).contiguous()


def prefill_mm(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    if out is None:
        out = x.new_empty((m, n))
    assert x.is_cuda and x.device == w.device == out.device
    assert x.dtype == w.dtype == out.dtype == torch.float16
    assert w.shape == (n, k) and out.shape == (m, n)
    assert x.is_contiguous() and w.is_contiguous() and out.is_contiguous()
    # The caller runs on the TP worker's device. Use its current stream
    # without changing torch's process-wide accumulation policy.
    status = _mm(
        torch.cuda.current_blas_handle(),
        x.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        m,
        n,
        k,
    )
    if status:
        raise RuntimeError(f"SM75 prefill cublasGemmEx failed ({status})")
    return out
