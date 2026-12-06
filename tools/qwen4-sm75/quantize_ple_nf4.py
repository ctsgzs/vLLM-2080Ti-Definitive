#!/usr/bin/env python3
"""Convert Qwen4 FP8 PLE safetensors shards (~20 GiB) into a single flat NF4-g32 mmap table (~10.73 GiB).

Layout:
  - 64-byte header:
      magic[16]     = b"PLE_NF4G32_V1\\0\\0\\0"
      num_rows      = uint64
      dim           = uint32 (128)
      group_size    = uint32 (32)
      row_bytes     = uint32 (72: 64 bytes packed 4-bit indices + 4 x float16 scales)
      shard_size    = uint64
      reserved[24]  = zeros
  - Body: contiguous [num_rows, 72] uint8 array ordered strictly by shard_0 .. shard_{N-1}.
    For each row (128 elements):
      bytes [0..63]: packed uint8, low nibble = elem 2*j, high nibble = elem 2*j+1 (NF4 index 0..15)
      bytes [64..71]: 4 x float16 absmax scales for groups [0..31], [32..63], [64..95], [96..127]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"PLE_NF4G32_V1\x00\x00\x00"
HEADER_SIZE = 64
NF4_LEVELS = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)
# Midpoints between consecutive NF4 levels for O(log 16) bucketize quantization
NF4_BOUNDS = ((NF4_LEVELS[:-1] + NF4_LEVELS[1:]) * 0.5).contiguous()


def quantize_chunk_nf4_g32(w_fp8: torch.Tensor) -> tuple[np.ndarray, float]:
    """Quantize [R, 128] FP8 tensor to [R, 72] uint8 (NF4-g32) and return sample cosine sim."""
    r, d = w_fp8.shape
    assert d == 128, f"Expected dim=128, got {d}"
    w = w_fp8.to(torch.float32)
    wg = w.view(r, 4, 32)
    scales_f32 = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales_f16 = scales_f32.to(torch.float16)
    scales_eff = scales_f16.to(torch.float32)
    wn = (wg / scales_eff).clamp(-1.0, 1.0)
    idx = torch.bucketize(wn, NF4_BOUNDS).to(torch.uint8)  # [R, 4, 32] in 0..15

    # Compute accuracy on first 2048 rows of chunk
    sample_n = min(2048, r)
    w_hat = NF4_LEVELS[idx[:sample_n].long()] * scales_eff[:sample_n]
    cos = torch.nn.functional.cosine_similarity(
        w[:sample_n], w_hat.view(sample_n, d), dim=-1
    ).mean().item()

    idx_flat = idx.view(r, 64, 2)
    packed = idx_flat[..., 0] | (idx_flat[..., 1] << 4)  # [R, 64] uint8
    scales_u8 = scales_f16.view(r, 4).contiguous().view(torch.uint8)  # [R, 8] uint8
    out = torch.cat((packed, scales_u8), dim=1).contiguous()
    return out.numpy(), cos


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize Qwen4 FP8 PLE shards to NF4-g32 flat mmap file")
    parser.add_argument("--model-dir", required=True, help="Directory containing model-fp8-ple-*.safetensors")
    parser.add_argument("--output", required=True, help="Output .bin path (e.g. ple_nf4_g32.bin)")
    parser.add_argument("--threads", type=int, default=8, help="Torch CPU threads (keep moderate to stay gentle)")
    parser.add_argument("--chunk-rows", type=int, default=65536, help="Rows processed per chunk")
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))

    files = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))
    shard_re = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
    shard_map: dict[int, tuple[str, str]] = {}

    for path in files:
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                m = shard_re.search(key)
                if m:
                    shard_map[int(m.group(1))] = (path, key)

    if not shard_map:
        raise SystemExit(f"No ngram_embedding.shard_*.weight tensors found in {args.model_dir}")

    num_shards = len(shard_map)
    expected_indices = list(range(num_shards))
    if sorted(shard_map.keys()) != expected_indices:
        raise SystemExit(f"Non-contiguous PLE shard indices: found {len(shard_map)} shards")

    # Inspect total rows & shard_size
    shard_rows: list[int] = []
    for idx in expected_indices:
        path, key = shard_map[idx]
        with safe_open(path, framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            shape = sl.get_shape()
            assert len(shape) == 2 and shape[1] == 128, f"Unexpected shard {idx} shape {shape}"
            shard_rows.append(int(shape[0]))

    total_rows = sum(shard_rows)
    shard_size = shard_rows[0]
    row_bytes = 72
    total_gb = (HEADER_SIZE + total_rows * row_bytes) / (1024**3)
    print(
        f"Found {num_shards} PLE shards, total_rows={total_rows:,}, "
        f"shard_size={shard_size:,}, output={total_gb:.2f} GiB -> {args.output}",
        flush=True,
    )

    out_path = Path(args.output)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    header = struct.pack(
        "<16sQIIIQ20s",
        MAGIC,
        total_rows,
        128,
        32,
        row_bytes,
        shard_size,
        b"\x00" * 20,
    )
    assert len(header) == HEADER_SIZE

    t0 = time.perf_counter()
    cos_sum = 0.0
    cos_cnt = 0
    written_rows = 0

    with open(tmp_path, "wb") as fout:
        fout.write(header)
        for idx in expected_indices:
            path, key = shard_map[idx]
            with safe_open(path, framework="pt", device="cpu") as f:
                sl = f.get_slice(key)
                n_rows = shard_rows[idx]
                for start in range(0, n_rows, args.chunk_rows):
                    end = min(start + args.chunk_rows, n_rows)
                    chunk_u8, cos = quantize_chunk_nf4_g32(sl[start:end])
                    fout.write(chunk_u8.tobytes())
                    cos_sum += cos
                    cos_cnt += 1
                    written_rows += end - start
            if (idx + 1) % 16 == 0 or idx + 1 == num_shards:
                dt = time.perf_counter() - t0
                rate = (written_rows * row_bytes / (1024**2)) / max(dt, 1e-6)
                print(
                    f"  [{idx + 1:3d}/{num_shards}] rows={written_rows:,}/{total_rows:,} "
                    f"avg_cos={cos_sum / cos_cnt:.6f} elapsed={dt:.1f}s ({rate:.0f} MiB/s)",
                    flush=True,
                )
        fout.flush()
        os.fsync(fout.fileno())

    assert written_rows == total_rows
    os.replace(tmp_path, out_path)
    dt = time.perf_counter() - t0
    print(
        f"DONE: {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB) "
        f"avg_cos={cos_sum / cos_cnt:.6f} in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
