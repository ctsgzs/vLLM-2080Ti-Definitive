# SPDX-License-Identifier: Apache-2.0
# Adapted from HHD-Qixuan/H-vLLM 1738137340acbbde22f33fd0d8250018a37c8781,
# docker/sm75/qwen4/hvllm/hybrid_spec.py, for vLLM 2080 Ti Definitive Edition
# (github.com/weicj), based on upstream vLLM.
"""Single-request greedy DFlash2 verification depth for Wave 9 v33."""

import os

import torch
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _choose_depth(scores, step_stride, active, a, b, p_bar):
    # Measured milliseconds on two 250 W RTX 2080 Ti cards, v33 TP2.
    # Cost index k means k proposals plus the target row. C(1) is unused.
    cost = (
        0.0,
        12.279503881931305,
        12.510255992412567,
        12.721048146486282,
        13.052664026618004,
        13.262719750404358,
        13.427087992429733,
        13.54940801858902,
    )
    offsets = tl.arange(0, 16)
    survival = tl.full((), 1.0, tl.float32)
    expected = tl.full((), 1.0, tl.float32)
    depth = tl.full((), 1, tl.int32)
    admit = tl.full((), 1, tl.int1)
    for k in tl.static_range(7):
        values = tl.load(scores + k * step_stride + offsets)
        valid = values > float("-inf")
        values = tl.where(valid, values, float("-inf"))
        peak = tl.max(values, axis=0)
        safe_peak = tl.where(peak > float("-inf"), peak, 0.0)
        other = valid & (offsets != tl.argmax(values, axis=0))
        mass = tl.sum(tl.where(other, tl.exp(values - safe_peak), 0.0), axis=0)
        log_odds = tl.minimum(tl.maximum(-tl.log(tl.maximum(mass, 1e-18)), -12.0), 12.0)
        survival *= 1.0 / (1.0 + tl.exp(-(a * log_odds + b)))

        # Always verify the first draft. Continue only if some longer horizon
        # improves expected tokens per step time. A stop is irreversible.
        if k > 0:
            better = tl.full((), 0, tl.int1)
            geom = tl.full((), 0.0, tl.float32)
            power = tl.full((), 1.0, tl.float32)
            for m in tl.static_range(k + 1, 8):
                geom += power
                better |= (expected + survival * geom) * cost[k] > expected * cost[m]
                power *= p_bar
            admit &= better
        expected = tl.where(admit, expected + survival, expected)
        depth = tl.where(admit, k + 2, depth)
    tl.store(active, depth)


def choose_depth(scores, active):
    """Write M=2..8 to int32[1] for unscaled FP32[1,7,16] scores (last stride 1)."""
    # Wave 13 calibration: 6,519 measured steps, 983 exposed conditional scores.
    # Keep the H-vLLM continuation prior p_bar at 0.80.
    _choose_depth[(1,)](
        scores, scores.stride(1), active, 0.9355357384312256, -0.5073380075053463,
        0.80, num_warps=1,
    )


class _Depth:
    """One fixed address shared by this runner's captured router and verifier."""

    def __init__(self, runner):
        self.scores = runner.speculator.candidate_sampler.scores
        self.temperature = runner.sampler.sampling_states.temperature
        self.active = torch.full((1,), 8, dtype=torch.int32, device=runner.device)
        self.ready_for = None

    def prepare(self, batch, full):
        previous = self.ready_for
        self.ready_for = None
        if (
            full
            and batch.num_tokens == 8
            and batch.num_draft_tokens == 7
            and previous == batch.req_ids[0]
            and self.temperature.np[batch.idx_mapping_np[0]] == 0
        ):
            choose_depth(self.scores, self.active)
            # Both TP ranks must agree on which expert rows may be elided.
            get_tp_group().broadcast(self.active)
            logger.info_once("SM75 DFlash2 dynamic verification active on K7 replay")
        else:
            self.active.fill_(8)


def install_depth(runner):
    """Only the measured SM75 Qwen4 single-stream greedy route is eligible."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    spec = runner.speculative_config
    if not (
        current_platform.is_cuda()
        and current_platform.get_device_capability() == (7, 5)
        # vLLM normalizes the v33 qwen4_moe checkpoint to qwen4_exp.
        and runner.model_config.hf_config.model_type == "qwen4_exp"
        and runner.model_config.dtype == torch.float16
        and runner.parallel_config.tensor_parallel_size == 2
        and not runner.use_pp
        and runner.batch_sharder is None
        and runner.max_num_reqs == 1
        and spec is not None
        and spec.num_speculative_tokens == 7
        and spec.draft_sample_method == "greedy"
        and spec.rejection_sample_method == "standard"
        and not spec.enable_adaptive_verification
        and type(runner.rejection_sampler) is RejectionSampler
        and isinstance(runner.speculator, DFlash2Speculator)
        and runner.speculator.candidate_sampler.scores.shape == (1, 7, 16)
        and os.getenv("SM75_MOE_ROUTER_FUSE") == "1"
    ):
        logger.warning("SM75 DFlash2 depth inactive on this configuration")
        return None

    layers = [m for m in runner.model.modules() if isinstance(m, MoERunner)]
    if not layers:
        logger.warning("SM75 DFlash2 depth inactive without MoE runners")
        return None
    state = _Depth(runner)
    for layer in layers:
        layer._sm75_depth = state.active
    runner.rejection_sampler._sm75_depth = state.active
    logger.info("SM75 DFlash2 depth enabled for %d MoE layers", len(layers))
    return state
