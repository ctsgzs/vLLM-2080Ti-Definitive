# SPDX-License-Identifier: Apache-2.0
"""Run in a Wave 13 image on one free SM75 GPU with SM75_HC_FUSE=1."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationStrategy
from test_sm75_hc_prefill import weights
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a16_fp8 import (
    CompressedTensorsW8A16Fp8,
)
from vllm.models.qwen4_exp.nvidia import hyperconnection as hc


def check(fp8, scale):
    # Use the installed bypass and dispatch without initializing a TP group.
    up = object.__new__(hc.ReplicatedLinear)
    torch.nn.Module.__init__(up)
    up._sm75_hc_up_raw_fp8 = True
    scheme = SimpleNamespace(strategy=QuantizationStrategy.CHANNEL)
    model = SimpleNamespace(
        _use_hc_up_gate_mix=False,
        _use_sm75_hc_fuse=True,
        input_mix_weight_up=up,
        hc_count=4,
        hc_lowrank=256,
    )

    def load(s):
        up._sm75_hc_prepack = (
            hc._sm75_pack_hc_up if hc._sm75_hc_prepack_enabled(up, 256) else None
        )
        up.weight = torch.nn.Parameter(fp8.clone(), requires_grad=False)
        up.weight_scale = torch.nn.Parameter(s.clone(), requires_grad=False)
        CompressedTensorsW8A16Fp8.process_weights_after_loading(scheme, up)
        assert torch.equal(up._sm75_w_up_fp8_u8, fp8.view(torch.uint8))
        assert torch.equal(up._sm75_w_up_scale_f32, s)

    def linear(x):
        return torch.nn.functional.linear(x, fp8.half() * scale.half()[:, None])

    up.forward = linear
    flag = "SM75_HC_PREFILL_PREPACK"
    with patch.dict(os.environ):
        os.environ.pop(flag, None)
        load(scale)
        assert getattr(up, "_sm75_hc_prefill_packed", None) is None
        for rows in (4032, 2016, 65):
            x = torch.randn(rows, 8192, device="cuda", dtype=torch.half)
            lr = torch.randn(rows, 256, device="cuda", dtype=torch.half)
            ref = hc.GatedResidual._up_gate_mix(model, lr, x)
            os.environ[flag] = "1"
            load(scale)
            packed = up._sm75_hc_prefill_packed
            assert packed.shape == (8192, 256) and packed.dtype == torch.half
            with patch.object(hc, "_sm75_pack_hc_up", side_effect=AssertionError):
                out = hc.GatedResidual._up_gate_mix(model, lr, x)
            assert torch.isfinite(out).all()
            assert torch.equal(ref.view(torch.int16), out.view(torch.int16))

            load(torch.zeros_like(scale))
            assert torch.count_nonzero(up._sm75_hc_prefill_packed) == 0
            os.environ[flag] = "0"
            load(scale)
            assert getattr(up, "_sm75_hc_prefill_packed", None) is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    assert hc._sm75_hc_fuse_enabled() and hc._sm75_hc_prefill is not None
    torch.manual_seed(13)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for w, s in weights(args.weights):
            check(w, s)
    print("PASS bitwise FP16, prepack reuse, reload, disabled and partial paths")
