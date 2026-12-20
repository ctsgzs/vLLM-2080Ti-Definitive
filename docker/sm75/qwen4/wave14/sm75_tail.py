# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
# Active-prefix scheme inspired by HHD-Qixuan/H-vLLM 1738137340acbbde22f33fd0d8250018a37c8781.
"""Bind the Wave 13 verifier's device-side depth before capturing K7 graphs."""

from functools import partial
from importlib import import_module

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

logger = init_logger(__name__)


def install_tail(runner, active, gdn=True, qsa=True):
    parallel = runner.parallel_config
    if (
        parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
    ):
        return

    if gdn:
        from _qwen4_sm75_gdn_tail import sm75_gdn_verify

        verify = partial(sm75_gdn_verify, active=active)

    if qsa:
        # Resolve the CUDA extension before the first graph capture.
        import_module("_qwen4_sm75_qsa_tail")

    num_gdn = num_qsa = 0
    for layer in runner.model.modules():
        if isinstance(layer, QwenGatedDeltaNetAttention):
            layer._sm75_gdn_verify = verify if gdn else None
            num_gdn += int(gdn)
        elif isinstance(layer, Qwen4ExpQSAAttention):
            layer._sm75_qsa_depth = active if qsa else None
            num_qsa += int(qsa)
    logger.info("SM75 K7 depth bound to %d GDN and %d QSA layers", num_gdn, num_qsa)
