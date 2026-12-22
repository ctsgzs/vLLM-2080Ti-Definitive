# SPDX-License-Identifier: Apache-2.0
"""Exercise the SM75 expert down projection with vLLM's own Marlin packing."""

import os
from unittest.mock import patch

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig
from vllm.model_executor.layers.fused_moe.experts import (
    marlin_moe,
    sm75_moe_down,
    sm75_moe_prefill,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import pack_rows
from vllm.scalar_type import scalar_types


def fixture(x, ids, p):
    packed, scales = [], []
    expected = x.new_empty(x.shape[0], 2048)
    for e in range(4):
        codes = torch.randint(16, (256, 2048), device="cuda", dtype=torch.int32)
        scale = torch.randint(1, 3, (8, 2048), device="cuda").half() / 64
        weight = (codes - 8).float() * scale.repeat_interleave(32, dim=0)
        routes = ids.flatten() % 4 == e
        y = (x[routes].float() @ weight) * p.flatten()[routes, None]
        expected[routes] = y.half()
        packed.append(
            ops.gptq_marlin_repack(pack_rows(codes, 4, 256, 2048), 256, 2048, 4)
        )
        scales.append(marlin_permute_scales(scale, 256, 2048, 32))
    return (
        expected,
        torch.stack(packed).repeat(64, 1, 1),
        torch.stack(scales).repeat(64, 1, 1),
    )


def check():
    m = 4032
    x = torch.randint(-127, 128, (m * 8, 256), device="cuda").half() / 64
    x[:, ::32] = 127 / 64
    x[0].zero_()
    ids = torch.rand(m, 256, device="cuda").topk(8).indices.int()
    p = (2.0 ** -torch.randint(1, 6, (m, 8), device="cuda")).float()
    p[1, 3] = 0
    expected, w2, s2 = fixture(x, ids, p)
    hidden = x.new_zeros((m, 2048))
    w1 = torch.full((256, 128, 1024), -0x77777778, device="cuda", dtype=torch.int32)
    s1 = x.new_ones((256, 64, 512))
    experts = object.__new__(marlin_moe.MarlinExperts)
    experts.activation_config = ApplyMoEActivationConfig()

    def run(rows=m):
        return marlin_moe.fused_marlin_moe(
            hidden[:rows],
            w1,
            w2,
            None,
            None,
            s1,
            s2,
            p[:rows],
            ids[:rows],
            scalar_types.uint4b8.id,
            activation_func=experts.activation,
            activation_config=experts.activation_config,
        )

    original = sm75_moe_down.down_int8

    def activation(*args):
        args[-1].copy_(x)

    def validate(*args):
        original(*args)
        torch.testing.assert_close(args[-1], expected, atol=0, rtol=0)

    with (
        patch.dict(os.environ, SM75_MOE_PREFILL_INT8="1", SM75_MOE_DOWN_INT8="1"),
        patch.object(sm75_moe_prefill, "gate_up_silu", side_effect=activation),
        patch.object(sm75_moe_down, "down_int8", side_effect=validate) as fused,
    ):
        torch.testing.assert_close(
            run(), expected.view(m, 8, 2048).sum(1), atol=0, rtol=0
        )
        assert fused.call_count == 1
        run(rows=8)
        with patch.dict(os.environ, SM75_MOE_DOWN_INT8="0"):
            run()
        with patch.dict(os.environ, SM75_MOE_PREFILL_INT8="0"):
            run()
        assert fused.call_count == 1
    print("PASS SM75 W4A8 down projection, Top8 routing and fallbacks")


if __name__ == "__main__":
    torch.manual_seed(18)
    assert torch.cuda.get_device_capability() == (7, 5)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check()
