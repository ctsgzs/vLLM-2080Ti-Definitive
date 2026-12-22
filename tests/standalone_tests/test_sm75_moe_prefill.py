# SPDX-License-Identifier: Apache-2.0
"""Run in the Wave 17 image on one SM75 GPU. No checkpoint required."""

import os
from unittest.mock import patch

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.experts import marlin_moe, sm75_moe_prefill
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import pack_rows
from vllm.scalar_type import scalar_types


def fixture(x):
    # Exactly representable dot products. Use vLLM's own offline packing,
    # with different matrices and group scales to check the expert mapping.
    matrices, packed, scales = [], [], []
    for _ in range(4):
        codes = torch.randint(16, (2048, 512), device="cuda", dtype=torch.int32)
        scale = torch.randint(1, 3, (64, 512), device="cuda").half() / 512
        weight = (codes - 8).float() * scale.repeat_interleave(32, dim=0)
        matrices.append((x.float() @ weight).half())
        raw = pack_rows(codes, 4, 2048, 512)
        packed.append(ops.gptq_marlin_repack(raw, 2048, 512, 4))
        scales.append(marlin_permute_scales(scale, 2048, 512, 32))
    return (
        torch.stack(matrices, dim=1),
        torch.stack(packed).repeat(64, 1, 1),
        torch.stack(scales).repeat(64, 1, 1),
    )


def check():
    m = 4032
    x = torch.randint(-127, 128, (m, 2048), device="cuda").half() / 64
    x[:, ::32] = 127 / 64  # Exact INT8 scale 1/64 in every nonzero group.
    x[0].zero_()
    ids = torch.rand(m, 256, device="cuda").topk(8).indices.int()
    weights = torch.rand(m, 8, device="cuda").softmax(-1)
    matrices, w1, s1 = fixture(x)
    w2 = torch.full((256, 16, 4096), -0x77777778, device="cuda", dtype=torch.int32)
    s2 = torch.ones((256, 8, 2048), device="cuda", dtype=torch.float16)
    gate = matrices[torch.arange(m, device="cuda")[:, None], ids.long() % 4]
    expected = x.new_empty(m * 8, 256)
    torch.ops._C.silu_and_mul(expected, gate.view(-1, 512))
    experts = object.__new__(marlin_moe.MarlinExperts)
    experts.activation_config = ApplyMoEActivationConfig()

    def run(rows=m, **overrides):
        options = {
            "activation_func": experts.activation,
            "activation_config": experts.activation_config,
        }
        options.update(overrides)
        return marlin_moe.fused_marlin_moe(
            x[:rows],
            w1,
            w2,
            None,
            None,
            s1,
            s2,
            weights[:rows],
            ids[:rows],
            scalar_types.uint4b8.id,
            **options,
        )

    original = sm75_moe_prefill.gate_up_silu

    def validate(*args):
        original(*args)
        torch.testing.assert_close(args[-1], expected, atol=0, rtol=0)

    with (
        patch.dict(os.environ, SM75_MOE_PREFILL_INT8="1"),
        patch.object(sm75_moe_prefill, "gate_up_silu", side_effect=validate) as fused,
    ):
        assert torch.count_nonzero(run()) == 0  # Zero down projection.
        assert fused.call_count == 1
        run(rows=8)
        run(activation=MoEActivation.GELU)
        run(activation_func=None)
        run(apply_router_weight_on_input=True)
        experts.activation_config = ApplyMoEActivationConfig(clamp_limit=1.0)
        run()
        experts.activation_config = ApplyMoEActivationConfig()
        with patch.dict(os.environ, SM75_MOE_PREFILL_INT8="0"):
            run()
        assert fused.call_count == 1
    print("PASS SM75 W4A8 prefill, native SiLU and fallbacks")


if __name__ == "__main__":
    torch.manual_seed(17)
    assert torch.cuda.get_device_capability() == (7, 5)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check()
