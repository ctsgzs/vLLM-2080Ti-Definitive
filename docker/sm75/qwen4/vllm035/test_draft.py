# SPDX-License-Identifier: Apache-2.0
"""Run inside the patched vLLM 0.35.0 image on one SM75 card."""

import torch
from vllm.v1.attention.ops.triton_unified_attention import unified_attention


def check_window(length: int) -> None:
    window, rows, heads, width, block, segments = 2048, 8, 4, 128, 16, 16
    blocks = (length + block - 1) // block
    q = torch.zeros((rows, heads, width), device="cuda", dtype=torch.float16)
    k = q.new_zeros((blocks, block, 1, width))
    v = torch.zeros_like(k)

    # Uniform attention gives each key weight 1/2048. Put an impulse in a
    # different channel at the first valid key of each successive query.
    first = length - rows - window + 1
    channels = torch.arange(rows, device=q.device)
    v.view(-1, width)[first + channels, channels] = window
    expected = torch.zeros_like(q)
    expected[:, :, :rows] = torch.triu(q.new_ones((rows, rows)))[:, None, :]

    for enabled in (False, True):
        shape = (rows, heads, segments)
        maxima = torch.full(shape, torch.nan, device=q.device, dtype=torch.float32)
        output = torch.full_like(q, torch.nan)
        unified_attention(
            q=q,
            k=k,
            v=v,
            out=output,
            cu_seqlens_q=torch.tensor([0, rows], device=q.device, dtype=torch.int32),
            max_seqlen_q=rows,
            seqused_k=torch.tensor([length], device=q.device, dtype=torch.int32),
            max_seqlen_k=length,
            softmax_scale=width**-0.5,
            causal=True,
            window_size=(window - 1, 0),
            block_table=torch.arange(blocks, device=q.device, dtype=torch.int32)[None],
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            seq_threshold_3D=segments,
            num_par_softmax_segments=segments,
            softmax_segm_output=maxima.new_empty((*shape, width)),
            softmax_segm_max=maxima,
            softmax_segm_expsum=torch.empty_like(maxima),
            window_aware_segments=enabled,
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        # A 2D fallback leaves the scratch untouched. A whole-sequence split
        # misses some segments, while every balanced segment has a valid key.
        counts = torch.isfinite(maxima).sum(-1)
        lo, hi = counts.min().item(), counts.max().item()
        assert 0 < lo <= hi <= segments
        assert (lo == segments) == enabled, (length, enabled, lo, hi)
        print(f"length={length} balanced={enabled} active={lo}..{hi} exact")


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    for length in (2055, 32768):
        check_window(length)
