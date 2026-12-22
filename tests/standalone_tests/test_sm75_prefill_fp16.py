# SPDX-License-Identifier: Apache-2.0
"""Exercise Wave 17 projection dispatch on one SM75 card, outside the server."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.model_executor.kernels.linear.scaled_mm import marlin, sm75_prefill


@torch.inference_mode()
def check(name, n, k):
    layer = torch.nn.Module()
    layer.prefix = f"language_model.model.layers.0.{name}"
    layer.orig_dtype = torch.float16
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    raw = (
        torch.randn((n, k), device="cuda")
        .mul_(50)
        .clamp_(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    scale = torch.rand(n, 1, device="cuda") * 0.001
    kernel = SimpleNamespace(block_quant=False, size_k_first=True)
    cls = marlin.MarlinFP8ScaledMMLinearKernel

    def load(enabled):
        # Marlin repacks into the parameter storage. Keep the reference intact.
        layer.weight = torch.nn.Parameter(raw.T.clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
        with patch.dict(os.environ, SM75_PREFILL_FP16=str(int(enabled))):
            cls.process_weights_after_loading(kernel, layer)

    load(False)
    assert getattr(layer, "_sm75_prefill_weight", None) is None
    load(True)
    packed = layer._sm75_prefill_weight
    assert torch.equal(packed, raw.half() * scale.half())
    x = torch.randn((4032, k), dtype=torch.float16, device="cuda")
    previous = torch.backends.cuda.matmul.allow_fp16_accumulation
    with patch.object(sm75_prefill, "_mm", wraps=sm75_prefill._mm) as mm:
        for m in (1, 8, 2016):
            cls.apply_weights(kernel, layer, x[:m])
        assert not mm.called
        full = cls.apply_weights(kernel, layer, x)
        assert mm.call_count == 1 and full.isfinite().all()
    assert torch.backends.cuda.matmul.allow_fp16_accumulation == previous
    try:
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        reference = torch.nn.functional.linear(x, packed)
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = previous
    # cuBLAS can pick a different tiling from torch. Compare both to FP32.
    gold = torch.nn.functional.linear(x.float(), packed.float())
    native = (reference.float() - gold).norm()
    err = (full.float() - gold).norm()
    print(name, "relative L2", (err / gold.norm()).item())
    assert err <= native
    if name == "linear_attn.in_proj_qkvz":
        y = torch.empty_like(full)
        for part, dest in zip(x.chunk(2), y.chunk(2)):
            sm75_prefill.prefill_mm(part, packed, out=dest)
        assert torch.equal(full, y)
    load(False)
    assert layer._sm75_prefill_weight is None


if __name__ == "__main__":
    torch.manual_seed(17)
    with torch.cuda.stream(torch.cuda.Stream()):
        for key, dims in sm75_prefill._PROJECTIONS.items():
            check(key, *dims)
    print("PASS prefill FP16, partial batches, split writes and Marlin fallback")
