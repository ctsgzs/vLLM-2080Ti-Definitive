#!/usr/bin/env python3
"""Offline CPU W8A16 dense-layer quantizer for Qwen4-35B-A3B-W4A16 checkpoints.

Creates a non-destructive symlinked model directory where untouched shards (PLE
and MoE expert-only shards) are symlinked zero-copy, and only the shards
holding target dense BF16/FP16 linear weights are rewritten into mixed-scheme
`compressed-tensors` W8A16 (`fp8_ch` or `int8_g128`) for SM75 Marlin.

Recommended preset (validated on 2x RTX 2080 Ti 22GB, min_cos=0.9996):
  python3 quantize_dense_w8a16.py \
    --src /mnt/docker/models/Qwen4-35B-A3B-W4A16-FP8PLE \
    --dst /mnt/docker/models/Qwen4-35B-A3B-W4A16-W8Dense-FP8-Full \
    --mode fp8_ch --include-hc-up --include-lm-head
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors import safe_open
from safetensors.torch import save_file

BASE_DENSE_PATTERNS = [
    re.compile(
        r"^model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$"
    ),
    re.compile(
        r"^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)\.weight$"
    ),
    re.compile(
        r"^model\.language_model\.layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"
    ),
]
HC_UP_PATTERN = re.compile(
    r"^model\.language_model\.(layers\.\d+\.(attn|mlp)_hyper_connection|hyper_connection_mixer)\.input_mix_weight_up\.weight$"
)
LM_HEAD_PATTERN = re.compile(r"^lm_head\.weight$")


def matches_target(name: str, include_hc_up: bool, include_lm_head: bool) -> bool:
    if any(p.match(name) for p in BASE_DENSE_PATTERNS):
        return True
    if include_hc_up and HC_UP_PATTERN.match(name):
        return True
    if include_lm_head and LM_HEAD_PATTERN.match(name):
        return True
    return False


def quant_int8_g128(w: torch.Tensor):
    out_f, in_f = w.shape
    if in_f % 128 != 0:
        raise ValueError(f"in_features={in_f} is not divisible by 128")
    wf = w.float()
    wg = wf.view(out_f, in_f // 128, 128)
    max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.bfloat16)
    q = torch.round(wg / scale.float()).clamp(-128, 127).to(torch.int8).view(out_f, in_f)
    recon = (q.view(out_f, in_f // 128, 128).float() * scale.float()).view(out_f, in_f)
    cos = torch.nn.functional.cosine_similarity(wf.flatten(), recon.flatten(), dim=0).item()
    packed = pack_to_int32(q, num_bits=8, packed_dim=1).contiguous()
    w_scale = scale.squeeze(-1).contiguous()
    w_shape = torch.tensor([out_f, in_f], dtype=torch.int64)
    return packed, w_scale, w_shape, cos


def quant_fp8_ch(w: torch.Tensor):
    wf = w.float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 448.0).to(torch.float32)
    q_fp8 = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    recon = q_fp8.float() * scale
    cos = torch.nn.functional.cosine_similarity(wf.flatten(), recon.flatten(), dim=0).item()
    return q_fp8.contiguous(), scale.contiguous(), cos


def build_config(
    src_cfg: dict, mode: str, include_hc_up: bool, include_lm_head: bool
) -> dict:
    cfg = json.loads(json.dumps(src_cfg))
    qc = cfg["quantization_config"]
    targets = [
        r"re:.*layers\.\d+\.linear_attn\.(in_proj_qkvz|out_proj)$",
        r"re:.*layers\.\d+\.self_attn\.(qkv_proj|o_proj)$",
        r"re:.*layers\.\d+\.self_attn\.indexer\.index_qk_proj$",
        r"re:.*layers\.\d+\.mlp\.shared_expert\.(gate_up_proj|down_proj)$",
    ]
    if include_hc_up:
        targets.append(r"re:.*hyper_connection.*\.input_mix_weight_up$")
    if include_lm_head:
        targets.append(r"re:.*lm_head$")

    if mode == "int8_g128":
        qc["config_groups"]["group_1"] = {
            "targets": targets,
            "weights": {
                "num_bits": 8,
                "type": "int",
                "symmetric": True,
                "strategy": "group",
                "group_size": 128,
                "dynamic": False,
                "actorder": None,
                "observer": "minmax",
            },
            "input_activations": None,
            "output_activations": None,
            "format": "pack-quantized",
        }
    elif mode == "fp8_ch":
        qc["config_groups"]["group_1"] = {
            "targets": targets,
            "weights": {
                "num_bits": 8,
                "type": "float",
                "symmetric": True,
                "strategy": "channel",
                "dynamic": False,
            },
            "input_activations": None,
            "output_activations": None,
            "format": "float-quantized",
        }
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    ignore = [
        "re:.*embed_tokens.*",
        "re:.*visual.*",
        r"re:.*\.linear_attn\.in_proj_ba$",
        r"re:.*\.mlp\.gate$",
        r"re:.*\.ple\..*",
        r"re:.*mtp\..*",
    ]
    if not include_lm_head:
        ignore.insert(0, "lm_head")
    if include_hc_up:
        ignore.append("re:.*hyper_connection.*input_mix_weight_down.*")
        ignore.append("re:.*hyper_connection.*block_inject_weight.*")
    else:
        ignore.append("re:.*hyper_connection.*")
    qc["ignore"] = ignore
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Source W4A16-FP8PLE model directory")
    ap.add_argument("--dst", required=True, help="Output symlinked W8-dense directory")
    ap.add_argument(
        "--mode",
        choices=["fp8_ch", "int8_g128"],
        default="fp8_ch",
        help="W8A16 quantization format (default: fp8_ch for best SM75 Marlin prefill+decode)",
    )
    ap.add_argument(
        "--include-hc-up",
        action="store_true",
        help="Also quantize HyperConnection input_mix_weight_up ([8192, 256])",
    )
    ap.add_argument(
        "--include-lm-head",
        action="store_true",
        help="Also quantize ParallelLMHead ([248320, 2048], speeds up both target & DFlash2)",
    )
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.dst, exist_ok=True)
    torch.set_num_threads(args.threads)

    for entry in sorted(os.listdir(args.src)):
        if entry == "config.json" or (
            entry.startswith("model-w4a16-") and entry.endswith(".safetensors")
        ):
            continue
        dp = os.path.join(args.dst, entry)
        if os.path.lexists(dp):
            os.remove(dp)
        os.symlink(os.path.join(args.src, entry), dp)

    src_cfg = json.load(open(os.path.join(args.src, "config.json")))
    dst_cfg = build_config(
        src_cfg, args.mode, args.include_hc_up, args.include_lm_head
    )
    with open(os.path.join(args.dst, "config.json"), "w") as f:
        json.dump(dst_cfg, f, indent=2)

    shards = sorted(glob.glob(os.path.join(args.src, "model-w4a16-*.safetensors")))
    n_quant = 0
    cos_list: list[tuple[float, str]] = []
    bytes_before = 0
    bytes_after = 0

    for shard_path in shards:
        bn = os.path.basename(shard_path)
        dst_path = os.path.join(args.dst, bn)
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            if not any(
                matches_target(k, args.include_hc_up, args.include_lm_head)
                for k in keys
            ):
                if os.path.lexists(dst_path):
                    os.remove(dst_path)
                os.symlink(shard_path, dst_path)
                continue
            out_tensors = {}
            metadata = sf.metadata() or {}
            for k in keys:
                t = sf.get_tensor(k)
                if matches_target(k, args.include_hc_up, args.include_lm_head):
                    prefix = k[: -len(".weight")]
                    bytes_before += t.numel() * t.element_size()
                    if args.mode == "int8_g128":
                        packed, w_scale, w_shape, cos = quant_int8_g128(t)
                        out_tensors[prefix + ".weight_packed"] = packed
                        out_tensors[prefix + ".weight_scale"] = w_scale
                        out_tensors[prefix + ".weight_shape"] = w_shape
                        bytes_after += packed.numel() * 4 + w_scale.numel() * 2 + 16
                    else:
                        q_fp8, w_scale, cos = quant_fp8_ch(t)
                        out_tensors[prefix + ".weight"] = q_fp8
                        out_tensors[prefix + ".weight_scale"] = w_scale
                        bytes_after += q_fp8.numel() + w_scale.numel() * 4
                    n_quant += 1
                    cos_list.append((cos, k))
                else:
                    out_tensors[k] = t
        save_file(out_tensors, dst_path, metadata=metadata)
        del out_tensors
        print(f"  wrote {bn} (quantized={n_quant})", flush=True)

    cos_list.sort()
    dt = time.perf_counter() - t0
    print(
        f"DONE [{args.mode} hc_up={args.include_hc_up} lm_head={args.include_lm_head}] "
        f"in {dt:.1f}s | tensors={n_quant} | "
        f"{bytes_before / 1024**3:.3f} -> {bytes_after / 1024**3:.3f} GiB "
        f"(saved {(bytes_before - bytes_after) / 1024**3:.3f} GiB) | "
        f"min_cos={cos_list[0][0]:.7f} ({cos_list[0][1]})"
    )


if __name__ == "__main__":
    main()
