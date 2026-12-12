# Qwen4-35B-A3B Dual RTX 2080 Ti (22GB SM75) Optimization & NVMe SSD KV Cache Guide

Language: English | [简体中文](QWEN4_SM75_OPTIMIZATION.zh-CN.md)

> **Attribution**: This derivative work is built directly on top of
> [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)
> (`v0.3.4` / `0.3.x`) and upstream [`vLLM`](https://github.com/vllm-project/vllm)
> (`v0.34.0`). All upstream licenses, credit to `github.com/weicj`, and original
> SM75 runtime foundations are preserved intact.

---

## 1. What This Fork Adds

Built and validated on **2× RTX 2080 Ti 22GB (SM75 / Turing, TP=2, 250W)** running
`Qwen4-35B-A3B-W4A16-FP8PLE` + `Qwen4-35B-A3B-Dflash2`:

1. **Native CUDA C++ SM75 WMMA QSA Sparse Attention (`docker/sm75/qwen4/qsa_sm75_sparse.cu`)**
   - Compiled directly inside `docker/sm75/Dockerfile` into `_qsa_sm75_sparse.so` (`-arch=sm_75 -O3`, 0 register spills, 64 regs/thread, 30.3 KiB shared memory, 2 CTAs/SM).
   - Routes long-context QSA prefill (`req_seq_len > 4096`) to the native WMMA sparse kernel, `2049..4096` to the SM75 fast sparse path, and `<= 2048` to Dense SDPA.
2. **SM75 QSA Indexer cuBLAS GEMM Fast Path (`docker/sm75/qwen4/sm75-qsa-ple-opt.patch`)**
   - Accelerates `qsa_select_paged_prefill` on SM75 FP16 via cuBLAS `torch.matmul` + coalesced chunked writes (rebased cleanly on top of upstream `v0.3.4`'s `qsa-sm75.patch`).
3. **8-Thread Async PLE SSD Prefetch (`ngram_embedding.py` in `sm75-qsa-ple-opt.patch`)**
   - Accelerates `disk_offload=true` lookups for the ~20.5 GB FP8 Per-Layer Embedding (PLE) table off NVMe SSD.
4. **W4A16-FP8PLE (`compressed-tensors`) + DFlash2 Enablement (`config.py` in `sm75-qsa-ple-opt.patch`)**
   - Enables `Qwen4-35B-A3B-W4A16-FP8PLE` (`--quantization compressed-tensors --moe-backend marlin`) to pair with `Qwen4-35B-A3B-Dflash2` (`num_speculative_tokens=7`), delivering **`889,953` FP8 KV Cache tokens (`3.39× 256K`)** at `--gpu-memory-utilization 0.96`.
5. **Persistent NVMe SSD Disk KV Cache (`OffloadingConnector` + `TieringOffloadingSpec`)**
   - Uses vLLM 0.34.0's built-in `OffloadingConnector` (`type: "fs"`) with `PYTHONHASHSEED=0` and a thin `2 GiB` CPU staging ring (`cpu_bytes_to_use: 2147483648`) so Linux page cache continues accelerating the PLE table while KV+GDN caches persist on NVMe across full container restarts.
   - Includes a disk-cap auto-pruner ([`tools/qwen4-sm75/prune_kv_cache.sh`](../tools/qwen4-sm75/prune_kv_cache.sh), default `100 GiB` -> `85 GiB`) since `FileSystemTierManager` does not evict old `.bin` chunks on disk.

> **Negative Result (Documented So You Don't Repeat It)**:
> We also benchmarked replacing `flashqla_legacy` GDN prefill with FLA Triton `chunk_gated_delta_rule` on SM75. On 2080 Ti, FLA Triton was **slower** (`3.551 ms` vs `2.876 ms/layer` at `T=2048`; `6.994 ms` vs `5.654 ms` at `T=4096`) and used `+333.6 MB` higher peak VRAM. We therefore keep `--additional-config '{"gdn_prefill_backend":"flashqla_legacy"}'`.

---

## 2. Verified Benchmark Results (2× RTX 2080 Ti 22GB, TP=2, 250W)

### A. Long-Context Cold Prefill Scaling (`Qwen4-35B-A3B-W4A16-FP8PLE`, FP8 KV, DFlash2)

| Prompt Length | Optimized SM75 (`qsa_sm75_sparse` + cuBLAS Indexer + 8T PLE) | Pre-Opt Baseline (220W) |
| ---: | ---: | ---: |
| 4K | **4,985 tok/s** | — |
| 8K | **4,999 tok/s** | — |
| 16K | **4,978 tok/s** | 1,795 tok/s |
| 32K | **4,923 tok/s** | 2,113 tok/s |
| 64K | **4,750 tok/s** | — |

### B. 6-Task Multi-Turn Agentic NetSec & Ops Tool-Calling Harness

| Configuration | Pass Rate | Parse Errors | Total LLM Time | Mean Throughput | DFlash2 Mean Accept |
| :--- | :---: | :---: | ---: | ---: | ---: |
| **Optimized W4A16 + DFlash2 (`0.96` util)** | **6 / 6** | **0** | **80.95 s** | **150.3 tok/s** | **3.85** |
| Unoptimized Orig + DFlash2 (`0.96` util) | 6 / 6 | 0 | 99.22 s | 130.5 tok/s | 3.68 |
| Optimized W4A16, No DFlash2 (`0.94` util) | 6 / 6 | 0 | 169.90 s | 71.8 tok/s | — |
| Unoptimized Orig, No DFlash2 (`0.94` util) | 6 / 6 | 0 | 187.81 s | 61.5 tok/s | — |

> *Note on `No DFlash2` VRAM headroom*: When DFlash2 is disabled, `--gpu-memory-utilization 0.96` allocates `7.59 GiB` KV (`4.99× 256K`) leaving almost zero driver headroom for short Triton `splitk` tails. Use `0.94` if running without DFlash2; with DFlash2 enabled, `0.96` is stable.

### C. Cross-Restart NVMe SSD Disk KV Cache Verification (`32K` Prompt)

Verified with [`tools/qwen4-sm75/test_disk_kv_cache.py`](../tools/qwen4-sm75/test_disk_kv_cache.py) across a full `docker restart` (completely wiping GPU VRAM and host RAM):

| Phase | Prompt Tokens | Cached Tokens (SSD Hit) | TTFT | Total Latency | Exact Secret Recall |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Cold Request | 32,180 | 0 | `7.285 s` | `7.327 s` | — |
| **Post-`docker restart` Warm Request** | 32,197 | **29,952 (~93.0%)** | **`0.977 s` (7.5× faster)** | **`1.246 s`** | **PASS** |

---

## 3. Quickstart Reproduction

### Step 1: Build the Image
```bash
git clone https://github.com/ctsgzs/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
bash build.sh
```
The SM75 QSA CUDA kernel (`_qsa_sm75_sparse.so`) and all 5 Qwen4 patches are built automatically into the image.

### Step 2: Prepare the W4A16-FP8PLE Model Directory (Non-Destructive)
If your `Qwen4-35B-A3B-W4A16-FP8PLE` download is missing the 5 HuggingFace multimodal processor files (`preprocessor_config.json`, `processing_qwen4.py`, `processor_config.json`, `qwen4_detector.py`, `video_preprocessor_config.json`), merge them via read-only symlinks from `Qwen4-35B-A3B-NVFP4`:
```bash
bash tools/qwen4-sm75/prepare_w4a16_model_dir.sh \
  /path/to/Qwen4-35B-A3B-W4A16-FP8PLE \
  /path/to/Qwen4-35B-A3B-NVFP4 \
  ./w4a16_model
```

### Step 3: Launch with `3×256K` FP8 KV Cache + NVMe SSD Disk KV Persistence
```bash
IMAGE=vllm-2080ti:0.3.4-vllm0.34.0 \
GPU_DEVICES=0,1 \
MODELS_ROOT=/path/to/models \
W4A16_MODEL_DIR="$PWD/w4a16_model" \
DFLASH2_MODEL_DIR=/mnt/docker/models/Qwen4-35B-A3B-Dflash2 \
KV_CACHE_DIR=/mnt/docker/qwen4-kv-cache \
ENABLE_DISK_KV_CACHE=1 \
bash tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh
```
*(Set `ENABLE_DISK_KV_CACHE=0` to run in standard GPU-only KV mode.)*

### Step 4: Verify Prefill Scaling & Cross-Restart SSD KV Persistence
```bash
# 1) Prefill scaling (4K..64K)
python3 tools/qwen4-sm75/bench_prefill_scaling.py --base-url http://127.0.0.1:8000 --model qwen4-35b

# 2) Cross-restart SSD KV cache test
python3 tools/qwen4-sm75/test_disk_kv_cache.py \
  --base-url http://127.0.0.1:8000 \
  --model qwen4-35b \
  --cache-dir /mnt/docker/qwen4-kv-cache \
  --container qwen4-35b-sm75
```

### Step 5: Enable Hourly Disk-Cap Pruning (Recommended for SSD KV Cache)
```bash
# Dry-run check
sudo CACHE_DIR=/mnt/docker/qwen4-kv-cache bash tools/qwen4-sm75/prune_kv_cache.sh --dry-run

# Install hourly cron (caps disk at 100 GiB, prunes oldest chunks to 85 GiB)
echo "0 * * * * root CACHE_DIR=/mnt/docker/qwen4-kv-cache /path/to/vLLM-2080Ti-Definitive/tools/qwen4-sm75/prune_kv_cache.sh >> /var/log/qwen4-kv-cache-prune.log 2>&1" \
  | sudo tee /etc/cron.d/qwen4-kv-cache-prune
```

## 4. Experimental NF4 page read-ahead

### Small CPU gathers in the SM75 image

Rebuild the image from this branch. Set `PLE_NF4_PATH` to the **container path**
of the [NF4-g32 table](../tools/qwen4-sm75/quantize_ple_nf4.py) and add
`SM75_PLE_READAHEAD=1` to the Step 3 environment. Omit the flag to disable it
(default). The launch helper forwards it only when an NF4 path is set.
This is independent of the whole-table warmup at startup.

For the existing small branch (up to 512 rows, 32 positions at 16 heads),
the worker issues `MADV_WILLNEED` after IDs arrive on the host, covering
both pages of a split row. The same `torch.index_select` runs even if the
kernel declines the hints. Larger batches still use the original thread pool.

Use a read-only **host path** for these tests. Change the seed between runs
to reduce reuse of previously touched pages.

```bash
IMAGE=${VLLM_DOCKER_IMAGE:-vllm-2080ti:0.3.4-vllm0.34.0}
TABLE=/path/to/ple_nf4_g32.bin
docker run --rm --network none --entrypoint python3 -e OMP_NUM_THREADS=1 \
  -v "$TABLE:/table:ro" \
  -v "$PWD/tests/standalone_tests/test_ple_readahead.py:/test.py:ro" \
  "$IMAGE" /test.py --table /table --seed 75071313
```

On the Wave 4 image with this patched module, 8-position CPU gathers on
the 10.73 GiB table took **11.610 → 1.214 ms** on first access and
**0.040 → 0.189 ms** on immediate replay (24 batches per arm, median).
The test compares bytes against direct indexing and checks split rows,
the last row, hint failure and the 32/33-position boundary.

### Separate 16K prefill experiment

Run the [benchmark](../tools/qwen4-sm75/bench_ple_readahead.py) on the same
Linux host as an idle Qwen4-35B-A3B service, using the **same file** as
the workers. Leave the small-gather switch off. Enable prompt token details.
The benchmark uses the 16-head NF4-g32 mapping for this checkpoint.

```bash
python3 tools/qwen4-sm75/bench_ple_readahead.py --table "$TABLE" \
  --base-url http://127.0.0.1:8000 --model qwen4-35b --seed 400
```

The client compares ordinary requests with an extra tokenization and
asynchronous page hints overlapped with generation. It measures through
the first nonempty streamed content, including the extra tokenization.
Eight different synthetic logs use balanced first visits (A B B A B A A B).
Each is then replayed once per arm. Every measured request uses a fresh
cache salt and must report zero cached tokens. Linux page cache is retained.

| Local Wave 5 service, 16,384 input tokens | Direct | Client hints |
|---|---:|---:|
| First visit, median TTFT (4 per arm) | 3.768 s | 2.737 s |
| Input tokens / median TTFT | 4,348 tok/s | 5,986 tok/s |
| Replay, median TTFT (8 per arm) | 2.692 s | 2.711 s |

These are the original client experiment's results on a local derivative
with dual 22 GiB RTX 2080 Ti (280 W each), NVLink TP2, Potatoko Qwen4 Omni v31 35B-A3B
(W4A16 experts, W8A16 FP8 dense), NF4-g32 PLE, Q4-BMS KV, FP8 index and
DFlash2-Agent k=7. The prefill chunk limit was 4,096 and the context
limit was 1,048,576. The benchmark sends greedy requests with thinking
disabled and an 8-token output budget. The table measures client-visible
prefill. The image switch alone does not prefetch full prompts.
Concurrent and 1M gains from client hints remain unmeasured.
