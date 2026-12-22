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

## Experimental Wave 8 on dual SM75

Build from the repository root after the Wave 7 image described above. Wave 8 compiles the local SM75 GDN prefetch kernel and the HC decode and prefill extensions. It uses the CUTLASS headers bundled with the Wave 7 image. To reproduce the original Wave 7 decode binary for comparison, build it at commit `0c705f8794`. The current tree also optimizes the shared Wave 7 decode source when rebuilt.

```bash
docker build -f docker/sm75/qwen4/wave8/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave7 -t vllm-local:wave8 .
```

Use the Wave 7 launch command with `IMAGE=vllm-local:wave8` and add `SM75_HC_SP=1` for the optional DFlash2 split. Use a separate SSD cache directory for a cold comparison. Keep the same 1M setup, 4,096 batch limit, NF4 PLE and draft. Return to the previous image and unset `SM75_HC_SP` to roll back.

- The image enables GDN prefetch for aligned FP16 D128 inputs on SM75 with eight query and sixteen value heads per GPU. Each thread updates two columns and preloads the next token. Other shapes keep the previous dispatch.
- `SM75_HC_FUSE=1` enables the HC decode path and the FP32-accumulating fused up projection and gate for 4,032 or 2,016 rows of the raw FP8 bypass. The prefill path rearranges weights after unpacking and keeps the original FP16 rounding before the gate.
- `SM75_HC_SP=1` passes `--enable-hc-sp`. The newly supported combination is Qwen4 MoE, compressed-tensors, TP2, PP1, HC 4 × 2,048 with rank 256, DFlash2 attention-mix features, and no MoE sequence parallelism. Split HC across the two GPUs for a complete 4,032-row step, gather before PLE and draft capture, and restore all-reduce for other steps including verification. The mean feature source remains unsupported with the split.

Use a free SM75 GPU for the standalone tests. The original and candidate GDN extensions must have separate paths. The HTTP test runs against the isolated server started with the split enabled and exercises mixed lengths. Set `TEST_URL` to its root URL.

```bash
site=/usr/local/lib/python3.12/dist-packages
tmp=$(mktemp -d)
container=$(docker create vllm-local:wave7)
docker cp "$container:$site/flash_qla_legacy_gdn.so" "$tmp/"
docker rm "$container"
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -v "$tmp:/baseline:ro" -v "$PWD/tests/standalone_tests:/tests:ro" \
  --entrypoint python3 vllm-local:wave8 /tests/test_sm75_gdn_prefetch.py \
  /baseline/flash_qla_legacy_gdn.so "$site/flash_qla_legacy_gdn.so"
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -e SM75_HC_FUSE=1 -v "$PWD/tests/standalone_tests:/tests:ro" \
  --entrypoint python3 vllm-local:wave8 /tests/test_sm75_hc_prefill.py
python3 tests/standalone_tests/test_sm75_hc_sp.py --base-url "$TEST_URL"
```

### Cold comparison on v33 DPO

Two 22 GB RTX 2080 Ti GPUs over NVLink, TP2, 280 W limit per card and the same cooling setting. Qwen4-35B-A3B v33 DPO used W4A16 experts, W8A16 dense layers, NF4 PLE, Q4-BMS KV, FP8 indexer, DFlash2-Agent with seven greedy drafts, no MTP, thinking off and temperature zero. The context limit was 1,048,576. Wave 8 enabled HC splitting. The two images ran sequentially. Within each image, four synthetic log prompts per length alternated original and #5 QSA in AB/BA/BA/AB order. #5 is a separate change (`5873ac5c77`, staging enabled up to 28,224 tokens) and is not included in this image.

| Variant | 34k tok/s | TTFT (s) | Change | 113k tok/s | TTFT (s) | Change |
|---|---:|---:|---:|---:|---:|---:|
| Wave 7 | 6,265 | 5.442 | — | 5,986 | 18.926 | — |
| Wave 7 + #5 | 6,613 | 5.156 | +5.55% | 6,135 | 18.463 | +2.44% |
| Wave 8 | 7,098 | 4.803 | +13.31% | 6,780 | 16.713 | +13.26% |
| Wave 8 + #5 | 7,555 | 4.513 | +20.59% | 6,981 | 16.224 | +16.45% |

Medians from single streaming HTTP requests with distinct cache salts, zero cached tokens and complete PLE residency before and after each request. Throughput estimates divide input tokens by time to first nonempty content. Changes are medians of per-prompt throughput ratios against Wave 7. Each prompt requested three markers, plus a Python extractor at 113k. All 32 responses returned the markers in order.

Short-prompt median decode estimates were 132.3 → 132.3 tok/s for Chinese (12 requests per image) and 402.2 → 397.4 for Python (four per image), using output tokens minus one divided by the first-to-last content interval. Generated texts differed. These samples do not establish a decode gain or equivalent model quality.

### Choosing a draft length

Set `DFLASH2_DRAFT_TOKENS` to 3, 5 or 7 before starting the backend. The default remains 7. In separate Wave 8 runs with the same settings as above, original QSA and HC splitting, we used six Chinese and two Python tasks twice each, plus two cold log prompts. All numbers are medians in tok/s. These runs used the unmodified Wave 8 image without the QSA comparison harness.

| Drafts | Chinese decode | Python decode | 34k prefill |
|---|---:|---:|---:|
| 3 | 144.4 | 289.9 | 7,206 |
| 5 | 138.9 | 366.6 | 7,204 |
| 7 | 135.4 | 398.6 | 7,190 |

Three drafts favored Chinese at a cost to code generation. With three drafts, `SM75_HC_SP=1`, `Q4BMS_KV=1` and `INDEXER_FP8=1`, the launcher passes `--block-size 4032` to match the split kernel. Automatic selection chose 3,840 and missed that path (6,506 tok/s on the same two prompts). The explicit 4,032-row run also completed mixed requests and reused 32,256 cached tokens out of 35,874 on repeat. Only seven drafts were exercised with a near-million-token prompt (999,897 input tokens, zero cache hits, three markers recovered in exact JSON). Keep separate SSD cache directories when comparing configurations.

## Optional Wave 9 QSA prefill kernel

Build from the Wave 8 image above. Use the current branch throughout the build to include the #5 Q4-BMS staging path. The standalone test requires one free SM75 GPU.

```bash
docker build --network=none -f docker/sm75/qwen4/wave9/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave8 -t vllm-local:wave9 .
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -v "$PWD/tests/standalone_tests:/tests:ro" --entrypoint python3 \
  vllm-local:wave9 /tests/test_sm75_qsa_index_logits.py
```

Use the Wave 8 launch command with `IMAGE=vllm-local:wave9`. Keep `SM75_HC_SP=1`, seven proposals, a separate SSD cache and the existing 32 MiB indexer budget. Return to the original image to roll back. The default build, launcher, model and serving API stay unchanged.

The kernel fuses the index GEMM, FP16 rounding, ReLU and four-head FP32 sum. It avoids writing per-head intermediate scores to device memory. Paged reads, top-k and TP index exchange use the existing paths. Dispatch requires SM75 Qwen4, TP2, a full 4,032-row step, 4 × 128 index heads, compression ratio 4, a 32 MiB budget and aligned contiguous FP16 inputs. Each rank processes 2,016 rows starting with the third step, with 3,024 to 262,080 compressed keys in multiples of 1,008. The original cuBLAS rounding varies at some small sizes, so the first two steps, partial steps and other shapes use the existing path. The new scratch buffer holds only FP32 scores, in multiples of 32 rows up to 960 rows.

### Measurements at 250 W

Two 22 GiB RTX 2080 Ti GPUs with NVLink, TP2, 250 W per card and temperature-controlled fans. Qwen4-35B-A3B v33 DPO with W4A16 experts, W8A16 dense layers, NF4-g32 PLE, Q4-BMS KV, FP8 indexer, DFlash2-Agent with seven greedy proposals, no MTP, thinking off, temperature 0 and a 1,048,576-token limit.

Only the index scoring path changed within one Wave 8 + #5 process. Four fixed log prompts per length alternated the original and fused versions in AB, BA, BA, AB order. Each request had a unique cache salt, zero hits and fully resident PLE. TTFT ran from request start to the first nonempty content chunk. Prefill is input tokens divided by TTFT. The table uses each version's medians and the ratio of median rates.

| Input | Original tok/s | Wave 9 tok/s | Change | Original TTFT | Wave 9 TTFT |
|---|---:|---:|---:|---:|---:|
| 34K | 7,279 | 7,354 | +1.03% | 4.684 s | 4.636 s |
| 113K | 6,704 | 6,973 | +4.01% | 16.900 s | 16.252 s |

All eight pairs improved. Each GPU swept 260 full-step widths with an independent seed. FP32 scores including padding matched bit for bit. The top-k score values matched an independent sort on 24 captured inputs. Tied indices and ordering can vary even between runs of the original path. The four 34K pairs returned identical text. All four 113K pairs generated different Python text. Both paths recovered all markers. All eight snippets passed their generated tests and extracted the correct markers from the input logs.

A separate run of the built Wave 9 image without the A/B switch measured 7,345 and 6,962 tok/s at 34K and 113K. It also passed mixed-length requests, warm prefix reuse, tool calling and a strict JSON schema check. The 999,897-token cold request reached 5,216 tok/s with 191.68 s TTFT. An earlier [same-day run](../README.md) on Wave 8 + #5 used the same input and settings and reached 3,982 tok/s with 251.10 s TTFT. The observed +31.0% is a single run per image. Both recovered all three markers inside a Markdown code fence and failed the raw JSON check on this prompt. No decode gain is claimed.

## Optional host memory management for NF4 PLE

For the Qwen4 Docker launcher with host IPC and an absolute `PLE_NF4_PATH`, run
[the watcher](../tools/qwen4-sm75/ple_memory.py) on the Linux host. It needs
access to Docker, host process maps and file descriptors, and write access to
`/run` and the engine's shared files. Use one watcher per container name.
The launcher does not install this service.

With `PLE_NF4_WARMUP=1`, the watcher advises Linux to evict unused main and
draft checkpoint pages after API startup and tries to lock the NF4 table.
Budget one page-rounded table in host RAM plus the other services' working
sets. Check available RAM under load before enabling this. The watcher defers
locking when available memory minus the kernel high watermarks is too small.
Setting `PLE_NF4_WARMUP=0` on the launcher leaves only shared file cleanup.

Example for a systemd host, using the container name and table path from your
deployment. Set `QWEN4_PLE_CHECK_SECONDS` to the desired interval for checking
resident pages. The tested Wave 9 host used 5 seconds. This interval has no
effect on inference deadlines or file cleanup.

```bash
table_bytes=$(stat -Lc %s "$PLE_NF4_PATH")
page=$(getconf PAGESIZE)
limit=$(( (table_bytes + page - 1) / page * page ))
sudo systemd-run --unit="ple-$CONTAINER_NAME" --collect \
  --property=LimitMEMLOCK="$limit" \
  --setenv=QWEN4_PLE_CHECK_SECONDS="${QWEN4_PLE_CHECK_SECONDS:?set the check interval}" \
  /usr/bin/python3 -u "$PWD/tools/qwen4-sm75/ple_memory.py" "$CONTAINER_NAME"
sudo journalctl -u "ple-$CONTAINER_NAME"
```

Check the table mapping's `Rss` in the watcher's `/proc/<pid>/smaps` against
the page-rounded size. Stopping this transient unit with
`sudo systemctl stop "ple-$CONTAINER_NAME"` releases its lock.

The watcher records only offload and Python IPC files seen in the engine's
mappings at creation or startup. When the container exits, it unlinks an
old file only if the device and inode still match and no process has the
file open or mapped. Busy entries stay in `/run` for the next container
start, exit or watcher restart. An active generation keeps its files even
when the watcher restarts. Files never observed by the watcher and the
NVMe KV cache are outside this cleanup. No global cache flush is needed.

Run `python3 tests/standalone_tests/test_ple_memory.py` on Linux for the
lock and cleanup checks.

### Optional Wave 9 image with host-managed warmup

```bash
docker build -t vllm-local:wave9-host \
  --build-arg BASE_IMAGE=vllm-local:wave9 docker/sm75/qwen4/host-memory
```

Run the watcher above and keep the existing NF4 launch command with
`IMAGE=vllm-local:wave9-host PLE_NF4_WARMUP=host`. This opt-in mode skips the
worker's initial full-table read. During streaming safetensors loading,
each rank advises Linux to release the previous shard after advancing
one more shard. It skips FP8 PLE files. The glibc image also trims unused
heap pages once per process after startup garbage collection. API readiness
can precede full PLE residency. Verify the lock before measuring cold
prefill. Without the watcher, this mode skips the early read and leaves
the table demand-paged. Restore the original image and `PLE_NF4_WARMUP=1`
to revert the loading changes.

## Optional vLLM 0.35.0 port for the v35 DFlash2 route

This separate image uses the official vLLM 0.35.0 base and the SM75 work of
vLLM 2080 Ti Definitive Edition (github.com/weicj). It rebuilds five CUDA
extensions against the image's own PyTorch and Python. The patches add the
Qwen4 checkpoint, renderer and parser adapters, attention-mix feature capture,
host-staged NF4 PLE, FP8 index and Q4-BMS paths, and the SM75 DFlash2 kernels.
The draft's long sliding window distributes only the visible tiles across
segments, adapting the approach in [#291](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/291)
to 0.35.0. The original launcher defaults and shared image remain unchanged.

From the repository root, set `TEST_GPU` to one free SM75 device and
`GPU_DEVICES` to the two GPU IDs separated by a comma. Use a fresh
`CONTAINER_NAME` because the script removes an existing container with that name.
Configure the host watcher above for the same name. Set `W4A16_MODEL_DIR` to
the v35 main checkpoint on the host. Use container-visible paths under
`/mnt/docker/models` for the matching v35 draft and NF4 table.
Choose a distinct `KV_FORMAT_SUBDIR` per main/draft pair. The launcher appends
`-vllm035` to the disk KV subdirectory, separates compilation caches, preserves
the v35 image size limits and omits the removed Mamba cache mode argument.
```bash
port=docker/sm75/qwen4/vllm035
docker build --network=none -f "$port/Dockerfile" -t vllm-local:qwen4-035 .
docker run --rm -i --gpus "device=$TEST_GPU" --entrypoint python3 \
  vllm-local:qwen4-035 - < "$port/test_draft.py"

SM75_VLLM_035=1 GPU_DEVICES="${GPU_DEVICES:?}" HOST=127.0.0.1 \
  CONTAINER_NAME="${CONTAINER_NAME:?}" \
  W4A16_MODEL_DIR="${W4A16_MODEL_DIR:?}" DFLASH2_MODEL_DIR="${DFLASH2_MODEL_DIR:?}" \
  PLE_NF4_PATH="${PLE_NF4_PATH:?}" PLE_NF4_WARMUP=host \
  KV_FORMAT_SUBDIR="${KV_FORMAT_SUBDIR:?}" \
  Q4BMS_KV=1 INDEXER_FP8=1 Q4BMS_PREFILL_STAGE_TOKENS=28224 \
  SM75_HC_SP=1 SM75_HC_FUSE=1 SM75_GDN_DECODE_FUSE=1 \
  SM75_MOE_ROUTER_FUSE=1 SM75_DFLASH2_OPT=1 \
  SM75_PLE_AUX_STREAM=1 SM75_PLE_READAHEAD=1 \
  bash tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh
```
