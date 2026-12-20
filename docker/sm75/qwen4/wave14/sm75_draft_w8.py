# SPDX-License-Identifier: Apache-2.0
# Adapted from HHD-Qixuan/H-vLLM 1738137340acbbde22f33fd0d8250018a37c8781,
# docker/sm75/qwen4/{dflash2_pruned_vocab.py,sm75_draft_quant.cu}.
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""SM75 DFlash2 W8 candidate head. Target verification keeps its full vocabulary."""

from pathlib import Path

import torch
from safetensors import safe_open
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import _topk
from vllm.platforms import current_platform

logger = init_logger(__name__)


def local_vocab(rank: int) -> torch.Tensor:
    # H-vLLM's 147k preset: retain the Qwen4 tail, including control IDs.
    kept = torch.cat(
        (torch.arange(147180, device="cpu"), torch.arange(248044, 248320, device="cpu"))
    )
    return kept.chunk(2)[rank]


def pack_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP16 rows into biased int8 tiles matching SM75 mma.m16n8k8."""
    w = weight.float()
    scale = (w.abs().amax(dim=1) / 127).clamp_min_(1e-8)
    q = w.mul_(scale.reciprocal()[:, None]).round_().clamp_(-127, 127)
    # Tiled index order [n/16, k/32, lane/4, lane%4, row/8, atom, pair].
    packed = (
        q.add_(128)
        .byte()
        .view(-1, 2, 8, 64, 4, 4, 2)
        .permute(0, 3, 2, 5, 1, 4, 6)
        .contiguous()
        .view(-1, 2048)
    )
    return packed, scale


def load_shard(path: Path, ids: torch.Tensor, device: torch.device):
    # v33 has no safetensors index. The shared target head has already been
    # Marlin-repacked and uses different TP shard boundaries from the draft.
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            if not {"lm_head.weight", "lm_head.weight_scale"}.issubset(f.keys()):
                continue
            w = f.get_tensor("lm_head.weight")
            scale = f.get_tensor("lm_head.weight_scale")
            if (
                w.dtype != torch.float8_e4m3fn
                or w.shape != (248320, 2048)
                or scale.dtype != torch.float32
                or scale.shape != (248320, 1)
            ):
                return None
            packed = torch.empty((ids.numel(), 2048), device=device, dtype=torch.uint8)
            scales = torch.empty(ids.numel(), device=device, dtype=torch.float32)
            # Bound transient memory using the same startup tiles as the v33 trial.
            for rows, dst, sc in zip(
                ids.split(4096), packed.split(4096), scales.split(4096)
            ):
                raw = (
                    w.view(torch.uint8).index_select(0, rows).view(torch.float8_e4m3fn)
                )
                fp16 = (
                    raw.to(device, torch.float32)
                    * scale.index_select(0, rows).to(device)
                ).half()
                tile, factor = pack_rows(fp16)
                dst.copy_(tile)
                sc.copy_(factor)
            return packed, scales
    return None


class W8Head:
    def __init__(self, model, ids, packed, scales):
        import _sm75_draft_w8

        self.kernel = _sm75_draft_w8.top16
        self.original = model.compute_candidates
        self.proc = model.candidate_logits_processor
        self.ids = ids.to(packed.device)
        self.packed = packed
        self.scales = scales
        # H-vLLM's two CTAs per SM, aligned for a four-warp final reduction.
        sm = torch.cuda.get_device_properties(packed.device).multi_processor_count
        shape = (sm * 2 // 4 * 4, 7, 16)
        self.values = torch.empty(shape, dtype=torch.float32, device=packed.device)
        self.positions = torch.empty_like(self.values, dtype=torch.int32)

    def __call__(self, h):
        if h.shape != (7, 2048) or h.dtype != torch.float16:
            return self.original(h)
        values, ids = self.kernel(
            h.contiguous(),
            self.packed,
            self.scales,
            self.ids,
            self.values,
            self.positions,
        )
        values = tensor_model_parallel_all_gather(values, dim=-1)
        ids = tensor_model_parallel_all_gather(ids, dim=-1)
        values, selected = _topk(values, 16)
        ids = ids.gather(-1, selected)
        if self.proc.scale != 1.0:
            values = values * self.proc.scale
        cap = self.proc.soft_cap
        if cap is not None:
            values = torch.tanh(values / cap) * cap
        return ids, values


def install_w8(runner) -> bool:
    """Call only when opted in, after load_model and before draft graph capture."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    s = runner.speculator
    config = runner.model_config
    spec = runner.speculative_config
    if not (
        current_platform.is_cuda()
        and current_platform.get_device_capability() == (7, 5)
        and config.hf_config.model_type == "qwen4_exp"
        and config.dtype == torch.float16
        and runner.parallel_config.tensor_parallel_size == 2
        and not runner.use_pp
        and runner.batch_sharder is None
        and runner.max_num_reqs == 1
        and spec is not None
        and spec.draft_sample_method == "greedy"
        and spec.rejection_sample_method == "standard"
        and spec.num_speculative_tokens == 7
        and isinstance(s, DFlash2Speculator)
        and s.top_k == 16
        and s.hidden_size == 2048
        and not getattr(s.model.config, "has_own_lm_head", False)
        and s.model.candidate_logits_processor.org_vocab_size == 248320
        and s.model.candidate_logits_processor.scale > 0
    ):
        logger.warning("SM75 DFlash2 W8 inactive on this configuration")
        return False

    ids = local_vocab(get_tp_group().rank_in_group)
    shard = load_shard(Path(config.model), ids, s.device)
    if shard is None:
        logger.warning("SM75 DFlash2 W8 requires a v33 FP8 head with channel scales")
        return False
    s.model.compute_candidates = W8Head(s.model, ids, *shard)
    logger.info("SM75 DFlash2 W8 candidate head enabled, %d rows per rank", ids.numel())
    return True
