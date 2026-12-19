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

## Optional Wave 7 image for Qwen4 on SM75

Build from this branch's Wave 4 runtime. The extra Dockerfile applies the Wave 5 RC3 prerequisites and the Wave 7 NF4 read hints directly on top. It compiles the CUDA extension from source. Wave 6 and the separate Wave 4 read-ahead backport are not prerequisites. The standard build and route profiles stay unchanged.

```bash
VLLM_DOCKER_IMAGE=vllm-local:wave4 bash build.sh
docker build --network=none --build-arg BASE_IMAGE=vllm-local:wave4 \
  -t vllm-local:wave7 docker/sm75/qwen4/wave7
```

For the standalone tests set `TEST_GPU` to one free 2080 Ti device index and `PLE_NF4_PATH` to an absolute path to the model's NF4-g32 table. The first test covers GDN rollback, routing, hyper-connections and shared expert gating. The second checks the actual table with hints off and on, including a row spanning two pages. First access may already hit the OS page cache.

```bash
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -v "$PWD/tests/standalone_tests:/tests:ro" --entrypoint python3 \
  vllm-local:wave7 /tests/test_wave5_sm75_decode.py
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -e OMP_NUM_THREADS=1 -v "$PLE_NF4_PATH:/table:ro" \
  -v "$PWD/tests/standalone_tests:/tests:ro" --entrypoint python3 \
  vllm-local:wave7 /tests/test_wave7_ple.py /table --seed 750719
```

To launch, set `GPU_DEVICES` to the two comma-separated indices, `W4A16_MODEL_DIR` to the prepared checkpoint and `DFLASH2_MODEL_DIR` to the matching draft model under the mounted model root. Use the same model and cache settings as in the existing launch instructions. The script replaces the container with the selected name.

```bash
IMAGE=vllm-local:wave7 GPU_DEVICES="$GPU_DEVICES" \
  W4A16_MODEL_DIR="$W4A16_MODEL_DIR" DFLASH2_MODEL_DIR="$DFLASH2_MODEL_DIR" \
  PLE_NF4_PATH="$PLE_NF4_PATH" Q4BMS_KV=1 INDEXER_FP8=1 \
  SM75_GDN_DECODE_FUSE=1 SM75_MOE_ROUTER_FUSE=1 SM75_HC_FUSE=1 \
  SM75_DFLASH2_OPT=1 SM75_PLE_AUX_STREAM=1 SM75_PLE_READAHEAD=1 \
  bash tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh
```

The first four SM75 switches enable the GDN, MoE, hyper-connection and DFlash2 selector paths for compatible shapes. The last two enable the PLE auxiliary stream and page hints. Wave 7 requests pages after the row IDs reach the CPU, before the native gather of at most 512 NF4 row IDs. Large gathers stay on the existing path. To isolate the effect of read-ahead, keep the same image and change only `SM75_PLE_READAHEAD` to `0`. To return to the standard build select the original image and unset the six switches.
