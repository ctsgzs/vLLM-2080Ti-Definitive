# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Run in the Wave 16 image with one SM75 GPU."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.worker.gpu.spec_decode import sm75_depth


def check():
    # A lone request in slot 3 is the first row of the packed draft batch.
    scores = torch.zeros(4, 7, 16, device="cuda")
    scores[3, :, 0] = 32
    temperature = SimpleNamespace(np=np.array([0.7, 0, 0, 0]))
    runner = SimpleNamespace(
        device=scores.device,
        speculator=SimpleNamespace(candidate_sampler=SimpleNamespace(scores=scores)),
        sampler=SimpleNamespace(
            sampling_states=SimpleNamespace(temperature=temperature)
        ),
    )
    state = sm75_depth._Depth(runner)
    batch = dict(
        num_reqs=1, num_reqs_after_padding=1,
        num_tokens=8, num_tokens_after_padding=8,
        num_draft_tokens=7, has_prefill=False,
        has_structured_output_reqs=False, req_ids=["a"], idx_mapping_np=[3],
    )
    with patch.object(sm75_depth, "get_tp_group") as tp:
        for change in (
            dict(req_ids=["b"]),  # reused slot
            dict(idx_mapping_np=[0]),  # sampled
            dict(has_prefill=True),
            dict(has_structured_output_reqs=True),
            dict(num_reqs=2, num_reqs_after_padding=2, req_ids=["a", "b"]),
            dict(num_reqs_after_padding=2, num_tokens_after_padding=16),
            dict(num_tokens=7, num_draft_tokens=6),
        ):
            state.ready_for = "a"
            state.prepare(SimpleNamespace(**batch), True)
            assert state.active.item() == 2
            tp.return_value.broadcast.assert_called_once_with(state.active)
            tp.reset_mock()
            state.ready_for = "a"
            state.prepare(SimpleNamespace(**(batch | change)), True)
            assert state.ready_for is None
            assert state.active.item() == 8
            tp.assert_not_called()


if __name__ == "__main__":
    with torch.inference_mode():
        check()
    print("PASS SM75 K7 slot remapping and depth reset")
