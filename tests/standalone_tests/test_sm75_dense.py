# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Run on one free SM75 GPU with the Wave 14 image."""

import os
from unittest.mock import patch

import torch
from vllm.model_executor.layers.quantization.utils import sm75_dense
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    prepare_fp8_layer_for_marlin,
)


def check(k, n):
    layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.orig_dtype = torch.float16
    raw = (
        torch.randn(n, k, device="cuda", dtype=torch.float16)
        .mul_(64)
        .clamp_(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    scale = (torch.rand(n, 1, device="cuda") + 0.5) * 0.0001
    layer.weight = torch.nn.Parameter(raw.T.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    prepare_fp8_layer_for_marlin(layer, True)
    w, s = layer.weight, layer.weight_scale

    def run(x):
        return apply_fp8_marlin_linear(x, w, s, None, n, k, None)

    for m in (1, 8):
        x = torch.randn((m, k), device="cuda", dtype=torch.float16)
        with patch.object(sm75_dense, "_gemm", wraps=sm75_dense._gemm) as gemm:
            run(x)
            assert not gemm.called
            for enabled in ("0", "1"):
                graph = torch.cuda.CUDAGraph()
                with (
                    patch.dict(os.environ, SM75_DENSE_FP8=enabled),
                    torch.cuda.graph(graph, stream=torch.cuda.current_stream()),
                ):
                    result = run(x)
                assert gemm.call_count == int(enabled)
                x.normal_()
                graph.replay()
                stock = run(x)
                if enabled == "0":
                    torch.testing.assert_close(result, stock)
                else:
                    gold = (x.float() @ raw.float().T * scale.half().T).half().float()
                    err = (result.float() - gold).norm()
                    assert err <= (stock.float() - gold).norm()
        assert sm75_dense.sm75_dense(x, w, s.expand(2, n), n, k) is None
        assert sm75_dense.sm75_dense(x, w, s, 124160, k) is None
    assert sm75_dense.sm75_dense(x[:3], w, s, n, k) is None


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(14)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for k, n in sm75_dense._SCHEDULES:
            check(k, n)
    print("PASS SM75 dense FP8, M1/M8, Marlin and FP32 references, fallback")
