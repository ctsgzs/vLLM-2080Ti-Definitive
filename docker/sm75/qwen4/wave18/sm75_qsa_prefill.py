# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Warp-local prefill for SM75 QSA with a packed four-token KV layout."""

import ctypes
from pathlib import Path

import torch

_lib = ctypes.CDLL(str(Path(__file__).with_name("_sm75_qsa_prefill.so")))
_attention = _lib.qsa
_attention.argtypes = [ctypes.c_void_p] * 9 + [
    ctypes.c_int64,
    ctypes.c_int,
    ctypes.c_int,
]
_attention.restype = ctypes.c_int


def attention(q, kv, indices, table, gate, out, length):
    # Each successive page needs slightly more storage. Reuse size classes
    # so a long prompt does not exhaust the allocator with smaller blocks.
    capacity = 1 << (length - 1).bit_length()
    workspace = kv.new_empty((capacity, 352))
    valid = kv.new_empty((capacity,))
    status = _attention(
        q.data_ptr(),
        kv.data_ptr(),
        indices.data_ptr(),
        table.data_ptr(),
        gate.data_ptr(),
        out.data_ptr(),
        workspace.data_ptr(),
        valid.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
        kv.stride(0),
        kv.shape[0],
        length,
    )
    if status:
        raise RuntimeError(f"SM75 QSA prefill CUDA launch failed ({status})")
