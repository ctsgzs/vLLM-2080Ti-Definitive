# SPDX-License-Identifier: Apache-2.0
"""SM75 HC up/gate equivalence test and optional benchmark for the Wave 8 image.

Run with SM75_HC_FUSE=1. Optionally pass --weights pointing at the v33
W4A16-W8Dense-FP8 directory to replace seeded synthetic test tensors.
"""

import argparse
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from vllm.models.qwen4_exp.nvidia import hyperconnection as hc


def weights(path):
    if path is None:
        fp8 = torch.randn(8192, 256, device="cuda").to(torch.float8_e4m3fn)
        yield fp8, torch.rand(8192, device="cuda") / 8
        return

    from safetensors import safe_open

    shard = next(path.glob("*dense-00001.safetensors"))
    with safe_open(shard, framework="pt", device="cpu") as file:
        for layer in (0, 1, 14):
            name = f"model.language_model.layers.{layer}.attn_hyper_connection."
            yield (
                file.get_tensor(name + "input_mix_weight_up.weight").cuda(),
                file.get_tensor(name + "input_mix_weight_up.weight_scale")
                .flatten()
                .float()
                .cuda(),
            )


def check(fp8, scale, rows, repeat):
    xn = torch.randn(rows, 8192, dtype=torch.half, device="cuda")
    lr = torch.randn(rows, 256, dtype=torch.half, device="cuda")
    calls = []

    def linear(x):
        calls.append(True)
        return F.linear(x, fp8.half() * scale.half()[:, None])

    # Exercise the model's real dispatch without initializing the distributed
    # engine. The unfused call reproduces the Wave 7 FP8 bypass in apply_weights.
    up = object.__new__(hc.ReplicatedLinear)
    torch.nn.Module.__init__(up)
    up._sm75_hc_up_bypass_marlin = True
    up._sm75_w_up_fp8_u8 = fp8.view(torch.uint8)
    up._sm75_w_up_scale_f32 = scale
    up.forward = linear
    model = SimpleNamespace(
        _use_hc_up_gate_mix=False,
        _use_sm75_hc_fuse=True,
        input_mix_weight_up=up,
        hc_count=4,
        hc_lowrank=256,
    )

    def dispatch(enabled):
        model._use_sm75_hc_fuse = enabled
        return hc.GatedResidual._up_gate_mix(model, lr, xn)

    ref = dispatch(False)
    assert calls == [True]
    out = dispatch(True)
    eligible = rows in (4032, 2016)
    assert len(calls) == (1 if eligible else 2)
    assert torch.isfinite(out).all()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    if not eligible or not repeat:
        return

    # Time the complete activation path, including FP16 unpack and permutation.
    events = {False: [], True: []}
    for i in range(repeat):
        for enabled in (bool(i % 2), not i % 2):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            dispatch(enabled)
            end.record()
            events[enabled].append((start, end))
    torch.cuda.synchronize()
    for enabled, samples in events.items():
        elapsed = statistics.median(a.elapsed_time(b) for a, b in samples)
        print(f"{rows=} {enabled=} median_ms={elapsed:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    assert hc._sm75_hc_fuse_enabled() and hc._sm75_hc_prefill is not None
    torch.manual_seed(881)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for w, s in weights(args.weights):
            for m in (4032, 2016, 65):
                check(w, s, m, args.repeat)
    print("PASS: bitwise FP16, full and TP2 chunks, disabled and partial fallback")
