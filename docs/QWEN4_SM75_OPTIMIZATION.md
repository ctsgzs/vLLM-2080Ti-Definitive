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

## SM75 Q4-BMS prefill on two 22 GiB RTX 2080 Ti cards at 280 W

We tested the [Basalt-Turing](https://github.com/hicaonmb/basalt-turing) idea of reusing KV across neighboring queries with Qwen4-35B-A3B v33 DPO, W4A16, NF4 PLE, Q4-BMS KV, FP8 indexer, DFlash2-Agent (7 draft tokens), TP2 over NVLink and SSD KV enabled. The Wave 7 server had a 1,048,576-token limit. These tests did not exercise that limit.

For each of nine rank-0 captures we sampled 32 groups of eight queries. At 96,768 tokens, separate reads divided by the size of the group union ranged from 1.99 to 2.35. Computing the entire union for every query would multiply attention work. The paged kernel keeps the original index and reduction order, shares the page address between K and V, and loads transposed V tiles with `ldmatrix`. An optional path dequantizes the request's visible KV once per layer and chunk, retaining the rotated FP16 values only for that call.

| Visible tokens | Wave 4 baseline (ms) | Updated paged (ms) | Forced staging (ms) |
| ---: | ---: | ---: | ---: |
| 8,064 | 10.82 | 9.93 | 5.98 |
| 28,224 | 10.92 | 10.01 | 7.49 |
| 96,768 | 10.94 | 9.97 | 10.87 |

Each cell is the median of three layer medians (layers 0, 4 and 9 within the QSA calls). Each measurement used 4,032 rows, two warmups and 12 rotated CUDA event timings including any staging. Both variants matched every FP16 output bit from `4ba4f25cff` rebuilt with the same flags. The older installed binary differed slightly from that rebuild.

After rebuilding, the paged improvement applies to long Q4-BMS prefill. Staging is off by default. To try the measured range, add `Q4BMS_KV=1 INDEXER_FP8=1 Q4BMS_PREFILL_STAGE_TOKENS=28224` to the environment of [the disk KV launcher](../tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh). Only 4,032-row spans with more than 4,096 visible tokens up to the selected cap stage KV. Budget 1,025 extra bytes per visible token per GPU (about 27.6 MiB at 28,224, before allocator rounding). Unset the cap or set it to zero to disable staging. The KV format, decode interface and prefix cache stay unchanged.

For a regression check, run `python3 test_qsa_sm75_prefill_reuse.py` from the mounted [standalone test directory](../tests/standalone_tests) inside the rebuilt image with an SM75 GPU. Optionally pass `--reference /path/to/original/_qsa_sm75_sparse.so` built with the same toolchain and flags.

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
