# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
# Layout adapted from Wave 14 sm75_draft_w8, originating in HHD-Qixuan/H-vLLM
# 1738137340acbbde22f33fd0d8250018a37c8781.
"""Experimental draft-only INT8 projections. Retain the original FP16 path."""

import copy
import ctypes
from pathlib import Path

import torch

# (input, output) -> (warps, 16-column tiles) on the SM75 M8 graph.
# Measured on TP2 v35. K and N are local to each tensor-parallel rank.
SCHEDULES = {
    (2048, 6144): (4, 2),
    (3072, 2048): (8, 1),
    (10240, 2048): (8, 1),
    (2048, 1280): (8, 2),
    (1024, 2048): (8, 1),
    (2048, 512): (8, 1),
}
lib = ctypes.CDLL(str(Path(__file__).with_name("_sm75_draft_int8.so").resolve()))
_mm = lib.draft_mm
_mm.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
_mm.restype = None


def pack(weight, bound=None):
    n, k = weight.shape
    w = weight.float()
    scale = w.abs().amax(dim=1) / 127
    scale.masked_fill_(scale == 0, 1.0)
    q = w.div_(scale[:, None]).round_().clamp_(-127, 127)
    # The down projection supplies the existing SM75 transport bound.
    # Its dequantized rows must also satisfy that bound.
    if bound is not None:
        qnorm = torch.linalg.vector_norm(q, dim=1)
        cap = bound / qnorm.clamp_min_(1)
        scale = torch.minimum(scale, torch.nextafter(cap, torch.zeros_like(cap)))
    packed = (
        q.add_(128)
        .byte()
        .view(n // 16, 2, 8, k // 32, 4, 4, 2)
        .permute(0, 3, 2, 5, 1, 4, 6)
        .contiguous()
        .view(n, k)
    )
    return packed, scale


def run(x, packed, scale, schedule):
    n, k = packed.shape
    y = x.new_empty((8, n))
    _mm(
        x.data_ptr(),
        packed.data_ptr(),
        scale.data_ptr(),
        y.data_ptr(),
        n,
        k,
        *schedule,
        torch.cuda.current_stream().cuda_stream,
    )
    return y


class DraftApply:
    def __init__(self, layer, schedule, bound):
        self.base = layer.quant_method.apply
        self.packed, self.scale = pack(layer.weight, bound)
        self.schedule = schedule

    def __call__(self, layer, x, bias=None):
        if (
            bias is None
            and type(x) is torch.Tensor
            and x.dtype == torch.half
            and x.device == self.packed.device
            and x.shape == (8, self.packed.shape[1])
            and x.is_contiguous()
            and x.data_ptr() % 4 == 0
            and torch.cuda.is_current_stream_capturing()
        ):
            return run(x, self.packed, self.scale, self.schedule)
        return self.base(layer, x, bias=bias)


@torch.no_grad()
def install(model, logger):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3Model

    if not isinstance(model, DFlash2Qwen3Model) or not model.use_aux_hidden_state:
        return
    # Keep the original weights for eager execution, prefill and larger batches.
    projections = [(model.fc, None)]
    for block in model.layers:
        if not block.use_sm75_transport:
            continue
        projections.extend(
            [
                (block.mlp.gate_up_proj, None),
                (block.self_attn.qkv_proj, None),
                (block.self_attn.o_proj, None),
                (block.attention_conv.kernel_projection, None),
                (block.mlp_conv.kernel_projection, None),
            ]
        )
        bound = block.mlp._down_projection_l2_bound
        if bound is not None:
            projections.append((block.mlp.down_proj, bound))

    count = 0
    for layer, bound in projections:
        if layer is None or not isinstance(layer.quant_method, UnquantizedLinearMethod):
            continue
        weight = layer.weight
        if not (weight.is_cuda and weight.dtype == torch.half and layer.bias is None):
            continue
        schedule = SCHEDULES.get((weight.shape[1], weight.shape[0]))
        if schedule is None:
            continue
        # Quantization method instances may be shared. Replace only the draft
        # layer's local projection and keep vLLM's TP collectives unchanged.
        method = copy.copy(layer.quant_method)
        method.apply = DraftApply(layer, schedule, bound)
        layer.quant_method = method
        count += 1
    logger.info("SM75 DFlash2 W8A16 staged %d local draft projections", count)
