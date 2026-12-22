# SPDX-License-Identifier: Apache-2.0
"""Check Wave 18 GDN output, in-place FP32 state and fallback on SM75."""

import os
from unittest.mock import patch

import torch
import vllm_sm75_flashqla as legacy


def inputs(tokens):
    opts = {"dtype": torch.float32, "device": "cuda"}
    shape = (1, tokens, 8, 128)
    q, k = [
        torch.nn.functional.normalize(torch.randn(shape, **opts), dim=-1).half()
        for _ in range(2)
    ]
    v = torch.randn(1, tokens, 16, 128, **opts).half()
    g = -0.1 * torch.rand(1, tokens, 16, **opts)
    beta = torch.rand_like(g)
    return q, k, v, g, beta


@torch.inference_mode()
def check():
    torch.manual_seed(18)
    assert torch.cuda.get_device_capability() == (7, 5)
    forward = legacy.chunk_gated_delta_rule_fwd_legacy
    init = torch.zeros(1, 16, 128, 128, dtype=torch.float32, device="cuda")
    ref, got = init.clone(), init.clone()
    with patch.object(
        legacy, "_sm75_gdn_prefill", wraps=legacy._sm75_gdn_prefill
    ) as impl:
        for step in (1, 2):
            args = inputs(4032)
            with patch.dict(os.environ, SM75_GDN_PREFILL="0"):
                y0, state0 = forward(*args, initial_state=ref)
            with patch.dict(os.environ, SM75_GDN_PREFILL="1"):
                y1, state1 = forward(*args, initial_state=got)
            assert impl.call_count == step
            assert y0.dtype == y1.dtype == torch.float16
            assert state0.dtype == state1.dtype == torch.float32
            assert state1.data_ptr() == got.data_ptr()
            for a, b in ((y0, y1), (state0, state1)):
                assert a.isfinite().all()
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        with patch.dict(os.environ, SM75_GDN_PREFILL="1"):
            forward(*inputs(8), initial_state=init)
            forward(*inputs(4031), initial_state=init)
            q, k, v, g, beta = args
            unaligned = torch.empty(v.numel() + 1, device=v.device, dtype=v.dtype)[1:]
            forward(q, k, unaligned.view_as(v).copy_(v), g, beta, initial_state=init)
            assert impl.call_count == 2
    print("PASS GDN prefill bitwise outputs, two chained states, alias and fallback")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        check()
