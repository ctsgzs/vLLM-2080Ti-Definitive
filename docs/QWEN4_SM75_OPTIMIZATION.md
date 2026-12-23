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

## Experimental Wave 13 image

Build on Wave 9 and select a free SM75 GPU for the standalone tests. Both switches are independent and off by default.

```bash
docker build --network=none -f docker/sm75/qwen4/wave13/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave9 -t vllm-local:wave13 .
for test in hc_prepack dflash2_depth; do
  docker run --rm --network none --gpus "device=$TEST_GPU" \
    -e SM75_HC_FUSE=1 -v "$PWD/tests/standalone_tests:/tests:ro" \
    --entrypoint python3 vllm-local:wave13 "/tests/test_sm75_${test}.py"
done
```

Use the Wave 9 launch procedure with `IMAGE=vllm-local:wave13` and a separate SSD cache directory. In `tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh` set `MAX_NUM_SEQS=1`, `DFLASH2_DRAFT_TOKENS=7` and pass the switches below as environment variables. Unset them or switch back to Wave 9 to roll back.

* `SM75_HC_PREFILL_PREPACK=1` with `SM75_HC_FUSE=1` prepares FP16 HC up projections when the weights load. The design follows [Shale's reuse of FP16 projections](https://github.com/2954-ly/shale/tree/4794367988d74a29389d075eda0f5c6aa85a8fe5). Each eligible projection takes 4 MiB per GPU, or 320 MiB for 80 on this model. Allow for the smaller KV budget. The 4,032 and 2,016 row paths reuse the original Wave 8 layout. Decode still reads FP8.
* `SM75_DFLASH2_DEPTH=1` with `SM75_MOE_ROUTER_FUSE=1` adapts [H-vLLM HybridSpec](https://github.com/HHD-Qixuan/H-vLLM/blob/1738137340acbbde22f33fd0d8250018a37c8781/docker/sm75/qwen4/hvllm/hybrid_spec.py) to Qwen4 FP16 execution on two SM75 cards. Use greedy DFlash2 and standard rejection. On full single-request K7 replays at temperature zero, both ranks use the same depth. The graph keeps eight rows. Unused rows repeat the first row's expert routing to reduce distinct experts read. The rejection sampler masks the unused proposals and keeps the last valid target prediction. Other steps use the full depth. The target vocabulary and draft weights are unchanged.

The depth calculation uses the unscaled DFlash2 Top16 scores, with H's continuation prior of 0.80. The sigmoid parameters and step costs apply only to this experiment. They come from 6,519 instrumented verification steps on 4K Chinese technical and code prompts, including 983 conditional outcomes exposed by full-depth verification. For M=2 through 8 we took the median summed GPU stage times per prompt at fixed depth, then averaged the two medians. The range was 12.28 to 13.55 ms per step. A different drafter, quantization or GPU may change the tradeoff.

### Wave 13 measurements

The isolated host used two 22 GiB RTX 2080 Ti cards with NVLink and a 250 W limit per card. The target was the v33 DPO fine-tune of Qwen4-35B-A3B (W4A16 experts, W8 dense, FP8 head), with TP2, Q4-BMS KV, FP8 indexer, NF4-g32 PLE and DFlash2-Agent K7 in FP16. We used greedy sampling, temperature zero, thinking off, one request at a time, a fresh cache salt per request and 4,096 batched tokens. Set `SM75_HC_SP=1`, `Q4BMS_KV=1` and `INDEXER_FP8=1` to reproduce the corresponding Wave 9 options.

* In a same-process switch test, HC prepacking reduced time to first visible text in five out of five pairs. The median of three 32,790-token code prompts went from 4.476 to 4.418 s. The 34,020 and 115,818-token retrieval prompts went from 4.644 to 4.593 s and 16.679 to 16.546 s. All three tags matched in each retrieval. With prepacking, the host's original `GPU_MEM_UTIL=0.77` allowed only 1,024,128 KV tokens. We used `GPU_MEM_UTIL=0.79` for the isolated 1,048,576-token runs. Check the actual KV budget at startup.
* In a separate interleaved experiment on 47 local test groups with two windows each, the calibrated depth policy alone increased aggregate decode from 145.50 to 150.53 tok/s (+3.46%, 95% paired group bootstrap interval +1.69% to +5.25%, 5,000 resamples). Each window generated up to 64 tokens. Decode divides the sum of output counts less one per response by the sum of first-to-last token intervals. PLE residency was checked around each window. Repeating the original path matched only 17 of 94 output ID sequences exactly. These timings cannot establish answer quality or bitwise equivalence.
* On separate launches at 0.79, the diagnostic run with only prepacking active and the final build with both switches gave 143.17 and 147.43 tok/s respectively on the same 94 windows (+2.98%). Restricting to the 39 groups with full PLE residency before and after both windows on both runs gave 145.56 and 149.41 tok/s (+2.64%). Run order and system variation remain confounders.
* On fixed 512-token throughput tests (4K Chinese technical, 4K code and 32K code, three runs each), the Wave 9 repeat, prepack-only diagnostic and combined build gave 232.11, 245.96 and 242.67 tok/s. The combined build trailed the diagnostic on 32K code (302.44 vs 319.56 tok/s). Prepacking only changes prefill. Do not attribute differences in decode across restarts to prepacking. Evaluate both options separately on the intended workload.
* The combined build reported capacity for 1,149,267 KV tokens at 0.79. One cold 999,897-token archive request returned all three tags as bare JSON, with 189.49 s to first visible text (5,277 input tok/s, versus 190.76 s on Wave 9). One run per build is insufficient to establish a speedup. Tool selection and a simulated tool-result turn, strict JSON Schema, prefix reuse and switching from temperature 0.7 back to greedy passed. All 12 free-length answers stopped naturally. The Python and log extraction tests passed. One story missed the required final phrase and the unconstrained JSON task included a Markdown fence. This build remains experimental.

## Experimental Wave 14 decode kernels

Start with the Wave 13 image above. All new flags are off by default. Use the
separate `tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh` launcher and the
v33 setup described below. These experiments draw on the GPU prefix mask,
draft vocabulary and tensor-core layout in
[H-vLLM opt5](https://github.com/HHD-Qixuan/H-vLLM/tree/1738137340acbbde22f33fd0d8250018a37c8781/docker/sm75/qwen4).
The target stays on v33's W4A16 and channel-scaled FP8 weights.

```bash
docker build --network=none -f docker/sm75/qwen4/wave14/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave13 -t vllm-local:wave14 .
for test in tail draft_w8 marlin dense; do
  docker run --rm --network none --gpus "device=$TEST_GPU" \
    -v "$PWD/tests/standalone_tests:/tests:ro" \
    --entrypoint python3 vllm-local:wave14 "/tests/test_sm75_${test}.py"
done
```

* `SM75_DFLASH2_TAIL=1` shares Wave 13's device depth with 30 GDN and
  10 QSA layers on K7 replays. It needs `SM75_DFLASH2_DEPTH=1` and the
  Wave 13 router settings. The active prefix bounds recurrence and rollback
  writes, FP8 indexing and Q4-BMS split/merge. The graph keeps eight rows.
* `SM75_DFLASH2_W8=1` builds an independent draft Top16 head from the
  local v33 FP8 LM head, about 145 MiB per GPU. Draft proposals use IDs
  0–147179 and 248044–248319. Target verification uses the full vocabulary.
  The loader requires the head and its channel scales in the same safetensors
  shard. Other configurations use the original proposal path.
* `SM75_MARLIN_G32=1` packs Top8 routes and computes the two signed
  group-32 INT4 expert projections directly from v33's Marlin layout.
  Use `SM75_MARLIN_SORT=1` alone for the metadata path with stock GEMMs.
* `SM75_DENSE_FP8=1` uses specialized FP8 weight-only projections on
  measured shapes with FP32 accumulation. The full output head stays on
  its existing path. Both Marlin switches for experts and the dense path
  require matching SM75 graph captures at one or eight rows. The tested
  configuration captures decode only. Eager and prefill kernels stay unchanged.

Use the Wave 9 environment for GPU selection, a free port, an isolated
container name and disk cache, the v33 model, NF4 table and DFlash2-Agent paths.
Run the following in the repository root. Unset the last four kernel switches
and use the Wave 13 image for the control.

```bash
export IMAGE=vllm-local:wave14 GPU_MEM_UTIL=0.81 MAX_NUM_SEQS=1
export Q4BMS_KV=1 INDEXER_FP8=1 Q4BMS_PREFILL_STAGE_TOKENS=28224
export MAX_MODEL_LEN=1048576 DFLASH2_DRAFT_TOKENS=7
export SM75_GDN_DECODE_FUSE=1 SM75_MOE_ROUTER_FUSE=1 SM75_DFLASH2_OPT=1
export SM75_PLE_AUX_STREAM=1 SM75_PLE_READAHEAD=1 SM75_HC_FUSE=1 SM75_HC_SP=1
export SM75_HC_PREFILL_PREPACK=1 SM75_DFLASH2_DEPTH=1
export SM75_DFLASH2_TAIL=1 SM75_DFLASH2_W8=1 SM75_MARLIN_G32=1 SM75_DENSE_FP8=1
bash tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh
```

### Wave 14 measurements

Two 22 GiB RTX 2080 Ti cards with NVLink, 250 W each. Single-stream v33
DPO, TP2, FP16, Q4-BMS KV with FP8 indexer, CPU NF4-g32 PLE, greedy
DFlash2-Agent K7 and temperature zero. Both images use the same host-side
PLE pinning, a 4,096-token scheduling budget and a 1,048,576-token context
limit. The launcher does not install the host memory service.

A six-arm in-process diagnostic used 94 held-out windows in 47 groups
with a 64-token throughput budget per window. Relative to the instrumented
Wave 13 baseline (136.73 tok/s), the tail mask gained 2.19%, the W8 draft
head 2.39% and a local target argmax 0.15%. All three gained 4.99% together.
Only the tail mask and W8 head moved forward from this comparison. The final
image also includes the expert and dense kernels tested separately.

Fixed-length results use three prompts (4,119-token Chinese technical
writing, 4,119-token code and 32,790-token code) repeated three times.
Each produces 512 tokens with EOS ignored, for throughput only. Aggregate
decode divides the sum of generated tokens minus one per request by total
first-to-last content time. Prefill estimates are median input tokens per
second to first content. Each image ran a first set after two warmups and
a second set after the million-token test. All requests used fresh cache
salts. The 12 separate tasks ran to normal EOS without output caps.

The Wave 9 repeat and H-vLLM opt5 are previous-day results on the same
machine. H used the public RadixArk NVFP4 checkpoint, FP8 KV, K7 and a
262,144-token limit. Differences include model, quantization and proposer.
All rates are tok/s.

| Image | Fixed decode | 4K Chinese decode | 4K code decode | 32K code decode | 32K prefill | 12 tasks (s) |
|---|---:|---:|---:|---:|---:|---:|
| Wave 9 (prior) | 232.11 | 161.69 | 299.95 | 293.58 | 7498.52 | — |
| Wave 13 first | 228.66 | 153.71 | 294.61 | 310.57 | 7518.22 | 33.89 |
| Wave 14 first | 225.82 | 161.13 | 277.2 | 288.06 | 7542.2 | 31.6 |
| Wave 13 repeat | 242.57 | 165.99 | 304.32 | 327.09 | 7430.03 | 32.865 |
| Wave 14 repeat | 269.0 | 186.68 | 336.27 | 354.4 | 7434.98 | 29.374 |
| H-vLLM opt5 (prior) | 369.48 | 297.32 | 416.34 | 424.79 | 5841.64 | 34.819 |

Combining both sets of nine fixed-length runs per image gives 235.41 → 245.53 tok/s (+4.30%)
from Wave 13 to Wave 14. The first set regressed 1.24%. The 94-window
replay of the independent images gave 146.20 → 162.95 tok/s (+11.45%, 95% CI +9.06% … +14.12%). Wave 14 was faster in 84 of 94 windows. The interval resamples the
47 groups 5,000 times. It does not account for load drift between
processes. On a single cold 999,897-token request per image Wave 13
gave 190.37 s / 5252.46 tok/s and Wave 14 gave 189.77 s / 5,268.95 tok/s.
Both recovered all three markers. H-vLLM still leads on aggregate decode.

Wave 14 passed a strict JSON schema request, tool call with result
continuation, warm prefix reuse, and a switch from sampling back to
greedy. On both sets of natural completions it wrapped the unconstrained
JSON task in Markdown. Generated Python passed its own tests, but the
topological sort used lexicographic order and failed our extra input-order
tie check. The new projections change reduction order and the W8 proposal
head changes candidates. Do not assume token equivalence or enable the
experimental image just from a peak rate.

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

## Wave 16 experimental decode on v35

Build on the 0.35.0 image above from the repository root. Run the preceding
launch example with the following environment exported in the same shell.
Choose a fresh container name and a separate disk KV subdirectory for the
trial. The launcher defaults are unchanged.

```bash
docker build --network=none -f docker/sm75/qwen4/wave16/Dockerfile -t vllm-local:qwen4-w16 .
export IMAGE=vllm-local:qwen4-w16
export SM75_DFLASH2_DEPTH=1 SM75_DFLASH2_TAIL=1 SM75_DFLASH2_W8=1
export SM75_MARLIN_G32=1 SM75_DENSE_FP8=1
```

This ports the Wave 13/14 kernels to vLLM 0.35.0. The server still has four
slots. Dynamic depth requires the same single request, unpadded K7 graph
replay, a greedy sampler and no prefill or structured output. Draft scores
come from the packed batch row, temperature from the request slot. Ineligible
steps reset the depth to eight rows. Both TP ranks agree on the depth and the
target verifier rejects skipped rows. W8 uses the existing 147,456-token
candidate subset only for the 7 × 2,048 FP16 draft projection. Other shapes
use the original projection. The target keeps its full vocabulary. Greedy
runs can still diverge numerically.

For an isolated GPU test, run `tests/standalone_tests/test_sm75_multislot.py`
inside this image on one SM75 GPU. The test covers a lone request in slot 3,
slot reuse, padding, mixed batches, sampling and structured output.

### Wave 16 measurements

One paired run on two 22 GiB RTX 2080 Ti cards with NVLink, 250 W per card.
Both arms used vLLM 0.35.0, Potatoko Qwen4 v35 W4A16 with FP8 dense weights,
FP16 compute, TP2, Q4-BMS KV, FP8 index, the locked NF4-g32 PLE table,
disk KV and v35 DFlash2 K7. MTP was off. The ordinary v35 image ran first,
followed by the isolated Wave 16 image with the five switches above. Both
used a 4,096-token scheduler budget, four slots and a 1,048,576-token limit.

Each arm served the same 31 synthetic requests serially via streaming chat,
temperature zero, thinking off and a fresh cache salt per request. All reported
zero cached tokens. Exclude one warmup. Decode throughput is the sum of
completion tokens minus one per response, divided by the sum of first-to-last
content times. The first four rows stop naturally. The last three workloads
force 512 output tokens and ignore EOS only for throughput testing.

| Decode workload | Requests | Base tok/s | Wave 16 tok/s | Change |
|---|---:|---:|---:|---:|
| Chinese dialogue, explanations and stories | 12 | 139.73 | 155.92 | +11.58% |
| Python LRU cache and topological sort | 3 | 401.36 | 424.53 | +5.77% |
| JSON array | 2 | 541.90 | 588.70 | +8.64% |
| Literal Chinese copy | 1 | 557.01 | 581.32 | +4.37% |
| Chinese design review, 4,119 input | 3 | 173.29 | 182.64 | +5.39% |
| Python review, 4,119 input | 3 | 294.92 | 312.21 | +5.86% |
| Python review, 32,790 input | 3 | 294.07 | 319.23 | +8.55% |
| All fixed-length requests | 9 | 238.82 | 254.00 | +6.36% |

Eight of nine fixed-length pairs improved. Natural Chinese acceptance
(accepted / proposed) was 13.06% → 12.88%, with 1.914 → 1.901 tokens
per step including the target token. Total decode time divided by reported
speculative steps fell from 13.63 to 12.11 ms. The win came from cheaper
steps. Output lengths varied (3,032 → 3,230 Chinese tokens).

For the remaining three requests, cold prefill uses prompt tokens divided by
time to first content. The 34,020-token median of two was 7,436 → 7,405 tok/s.
The single 115,818-token run was 7,055 → 7,001 tok/s. All three tags were
correct in each response. Peak per-card usage sampled every second during
the 31 requests was 20,746 → 20,826 MiB. Reported GPU KV capacity changed
from 2,017,293 to 1,979,100 tokens shared across slots. The small sample
cannot establish a general prefill improvement or a quality guarantee.

Separate Wave 16 checks passed for four simultaneous mixed-length requests,
image input, tool call and result, strict JSON schema and sampling followed
by greedy decode. One cold 999,897-token request took 191.762 seconds to
first content (5,214 tok/s) and returned the three expected markers in valid
JSON. After resetting the isolated engine's GPU prefix cache, the repeated
34,020-token prompt hit 32,256 tokens and access events were observed on 13
disk KV files. This check used the same process. It did not test recovery
across restarts.

## Wave 17 experimental prefill on v35

Start from the Wave 16 image above. Keep all five Wave 16 exports, then
set these variables **before** running the 0.35.0 launch example. Use a
separate container and cache directory. All five prefill options default off.

```bash
docker build --network=none -f docker/sm75/qwen4/wave17/Dockerfile -t vllm-local:qwen4-w17 .
export IMAGE=vllm-local:qwen4-w17 SM75_PREFILL_FP16=1 SM75_HC_PREFILL_PREPACK=1
export SM75_GDN_AG_OVERLAP=1 SM75_MOE_PREFILL_INT8=1 SM75_QSA_TOPK=1
```

* `SM75_PREFILL_FP16` keeps FP16 copies of six kinds of channel-scaled FP8
  projections and uses cuBLAS FP16 accumulation on aligned 4,032-row inputs.
  It also selects FP16 accumulation for the combined hyperconnection (HC)
  down projection at 2,016 or 4,032 rows. The global torch setting is unchanged.
* `SM75_HC_PREFILL_PREPACK` reuses Wave 13's conversion of HC up weights at
  load time. Keep `SM75_HC_FUSE=1`.
* `SM75_GDN_AG_OVERLAP` requires the cached projection, TP2 and full-chunk
  HC sequence parallelism. Each rank projects its 2,016 local rows while
  PyNCCL gathers the other half, then writes the remaining rows in rank order.
* `SM75_MOE_PREFILL_INT8` quantizes groups of 32 activations for the 4,032-row
  Top8 expert gate/up projection. The SM75 kernel reads the existing W4
  Marlin weights and fuses SiLU. Down projection and reduction stay on the
  original path.
* `SM75_QSA_TOPK` selects 512 visible blocks on Wave 9's TP2 FP8-index
  prefill path with the 32 MiB logits budget and automatic backend selection.
  It refines the cutoff at FP32 precision. Equal scores can select different
  block IDs. Explicit backend choices keep the original selector.

The launcher appends `-pf16`, `-a8` and `-topk512` for the corresponding
numerical options. Keep those namespaces separate on custom deployments.
The target checkpoint and Wave 16 decode kernels are unchanged. Prefill
rounding, quantization and ties can change subsequent tokens. The projection,
INT8 and selection experiments drew on [Shale](https://github.com/2954-ly/shale/tree/4794367988d74a29389d075eda0f5c6aa85a8fe5).

### Wave 17 measurements

The comparison uses the isolated Wave 16 run above and a later run of the
Wave 17 image on the same two 22 GiB RTX 2080 Ti cards, NVLink, 250 W each,
GPU utilization setting 0.92. Both used vLLM 0.35.0, v35 W4A16 with FP8
dense weights, DFlash2 K7, MTP off, Q4-BMS KV, FP8 index, locked NF4-g32 PLE
and disk KV. The same 31 requests ran in order, followed separately by the
archive. Each had a fresh cache salt and zero cached tokens. The table gives
medians of prompt tokens divided by time to first nonempty content, measured
at the streaming chat client with temperature zero and thinking off. One
warmup is excluded. The archive and 115K rows are single observations.

| Prompt | Input tokens | Runs per arm | Wave 16 tok/s | Wave 17 tok/s | Change |
|---|---:|---:|---:|---:|---:|
| Chinese design review | 4,119 | 3 | 5,841.8 | 6,444.3 | +10.31% |
| Python review | 4,119 | 3 | 5,943.6 | 6,674.1 | +12.29% |
| Python review | 32,790 | 3 | 7,363.5 | 8,421.8 | +14.37% |
| Log retrieval | 34,020 | 2 | 7,405.4 | 8,421.4 | +13.72% |
| Log retrieval | 115,818 | 1 | 7,001.3 | 7,969.8 | +13.83% |
| Archive | 999,897 | 1 | 5,214.2 | 6,377.4 | +22.31% |

A separate Wave 16 repeat on the same three 32,790-token prompts gave
7,492.7 tok/s, putting the gain at 12.4% against that run. All retrieval
markers were correct in the two suites. The archive returned valid JSON.
First content took 191.762 → 156.787 s and completion took 192.046 →
156.800 s. Wave 17 returned all 60 output tokens in a single content
event here. This client metric includes any buffering and does not measure
pure GPU time.

The fixed-length prompts use [H-vLLM's generators](https://github.com/HHD-Qixuan/H-vLLM/blob/1738137340acbbde22f33fd0d8250018a37c8781/tools/bench_qwen4.py#L208-L277)
with 4,096 or 32,768 input tokens before chat wrapping, and 512 output
tokens ignoring EOS for throughput only. Decode as defined for Wave 16
was 254.0 → 258.8 tok/s over nine fixed responses and 155.9 → 157.2 tok/s
over 12 natural Chinese responses. Individual outputs differed. These small
samples do not establish a general decode speedup or equivalent quality.

Component tests guided the selection. With v35 layer inputs, QKVZ took
1.767 → 1.209 ms and the routed gate/up plus SiLU took 2.073 → 1.436 ms.
The latter had 0.51% relative L2 error against W4A16. With a 28,224-key
v35 sample, QSA scoring plus selection took 2.732 → 2.269 ms. In a separate
TP2 test, overlapping the original Marlin projection with the gather made
it slower (2.043 → 2.303 ms). The cached FP16 version improved from
1.647 to 1.325 ms. These timings overlap and cannot be added.

The extra projection copies cost about 1.65 GiB per GPU. Reported shared
GPU KV capacity fell from 1,979,100 to 1,493,005 tokens. Four mixed-length
requests and one 1,048,576-token limit are separate capabilities. Four
full-length requests do not fit together.

Wave 17 passed four simultaneous retrievals, tool call and result, image
input, strict JSON, sampling followed by greedy decoding and a 34K
log-to-Python test. After resetting GPU prefix cache, a repeated 34,020-token
prompt hit 32,256 tokens with reads on 13 disk KV files in the same process.

On idle GPUs in the Wave 17 image, run the standalone scripts
`test_sm75_prefill_fp16.py`, `test_sm75_moe_prefill.py` and
`test_sm75_qsa_topk.py` on one card, then `test_sm75_gdn_overlap.py` on both.
They live in `tests/standalone_tests`. To repeat the cold retrieval cases
against each warmed, isolated server, run the following commands from the
repository root. Omit `--million` to run only the two shorter retrievals.

```bash
t=tests/standalone_tests
python3 "$t/test_sm75_wave17_prefill.py" --base-url http://127.0.0.1:8000 --million
python3 "$t/test_sm75_hc_sp.py" --base-url http://127.0.0.1:8000
```

## Wave 18 experimental prefill on v35

Build on the Wave 17 image. Keep the Wave 16 and 17 exports, including
`SM75_MOE_PREFILL_INT8=1`. Set these before the 0.35.0 launch example
and use separate containers and cache directories for the two runs.
All three new switches default off. They target full 4,032-token prefill
chunks on SM75. Decode and partial chunks retain their existing kernels.

```bash
docker build --network=none -f docker/sm75/qwen4/wave18/Dockerfile -t vllm-local:qwen4-w18 .
export IMAGE=vllm-local:qwen4-w18 SM75_QSA_PREFILL=1
export SM75_MOE_DOWN_INT8=1 SM75_GDN_PREFILL=1
```

* `SM75_QSA_PREFILL` keeps the 512 selected groups in order. For a
  single full chunk with a page-aligned prefix of 2–260 pages, it repacks
  Q4-BMS rows into four-token groups and unpacks them in registers during
  attention. Scratch capacity rounds up to the next power of two, with
  353 bytes per slot and a maximum of 353 MiB per GPU. The persistent KV
  format stays unchanged.
* `SM75_MOE_DOWN_INT8` extends Wave 17's Top8 gate/up path. It quantizes
  the SiLU output in groups of 32 in the existing workspace, fits each
  scale to the INT8 codes and folds in the route weight. It uses the
  original W4 Marlin weights and final route sum. This changes rounding
  and can change generated tokens. With both MoE options enabled, the
  launcher uses `-a8-down8` in place of `-a8` in the disk KV path.
* `SM75_GDN_PREFILL` preloads three time steps and uses a 16-lane
  reduction for the gated delta rule. It updates the FP32 state in place
  and returns FP16 output.

### Wave 18 measurements

In one process with QSA unchanged, the same 34,020-token retrieval ran
twice per setting in forward and reverse order, each with a fresh salt.
Median tok/s were 8,452 with Wave 17, 8,694 with the new down projection,
8,563 with GDN and 8,819 with both. All eight replies had the three tags.

On captured v35 inputs, median times for gate/up, SiLU, down and route sum
together fell from 3.219 to 2.615 ms at layer 0 and 2.886 to 2.364 ms at
layer 19 (24 pairs each). Relative L2 errors against Wave 17 were 0.785%
and 0.904%. GDN took 18.6–18.8% less time across three input samples
(40 pairs each), with bitwise identical output and final state. In
nine interleaved replays per input, the packaged QSA code matched every
element. It reduced median time including repacking from 7.40 to 7.03 ms
at 24,192 keys and 13.62 to 9.17 ms at 104,832 keys. Absolute times varied
as the GPU warmed up. Reordering selected groups changed results and
was discarded.

The full comparison uses the isolated Wave 17 run above and a later
Wave 18 run on the same dual 22 GiB RTX 2080 Ti NVLink host at 250 W per
GPU. Both ran vLLM 0.35.0, v35 W4A16 with FP8 dense weights, TP2, DFlash2
K7, MTP off, Q4-BMS KV, FP8 index, locked NF4-g32 PLE and disk KV.
Both reported 1,493,005 tokens of shared GPU KV capacity. The client,
prompts and order were identical. The 31 serial streaming requests include
one excluded warmup. The archive ran separately. All had zero cached tokens.
These are medians of input tokens divided by seconds to first nonempty
content, with thinking off and temperature zero.

| Prompt | Input tokens | Runs per arm | Wave 17 tok/s | Wave 18 tok/s | Change |
|---|---:|---:|---:|---:|---:|
| Chinese design review | 4,119 | 3 | 6,444.3 | 6,874.0 | +6.67% |
| Python review | 4,119 | 3 | 6,674.1 | 6,892.8 | +3.28% |
| Python review | 32,790 | 3 | 8,421.8 | 8,852.2 | +5.11% |
| Log retrieval | 34,020 | 2 | 8,421.4 | 8,841.7 | +4.99% |
| Log retrieval | 115,818 | 1 | 7,969.8 | 8,780.2 | +10.17% |
| Archive | 999,897 | 1 | 6,377.4 | 6,987.9 | +9.57% |

All retrieval markers were correct, including the archive JSON. The
archive returned 60 tokens in one content event on Wave 17 and 18
events on Wave 18. Time to first content fell from 156.787 to 143.091 s,
and time to completion from 156.800 to 143.387 s. Both include client
buffering. The archive and 115,818-token results are single runs.

An earlier Wave 18 build allocated a different QSA scratch size for each
page count. It completed the archive in 144.981 s but logged 24 failed
allocation attempts per GPU as PyTorch reclaimed memory. With power-of-two
capacity, there were zero such warnings. The minimum free GPU memory in
one-second samples during the archive was 1,084 MiB on Wave 17, 6 MiB
on the initial build and 468 MiB on the final build on each card.

A separate Wave 17 repeat gave 8,508.7 tok/s on the three 32,790-token
prompts (+4.0% for Wave 18 against that run). On Wave 18, those three
requests measured 8,900, 8,852 and 8,834 tok/s. Shorter cases varied more.
The first Chinese prompt took 0.646 s vs 0.666 s on Wave 17.

By the Wave 16 decode metric, nine fixed-length responses went from
258.8 to 266.9 tok/s, 12 natural Chinese responses from 157.2 to 160.3
and three natural Python responses from 444.8 to 439.3. The earlier
Wave 18 allocation trial measured 257.4 tok/s on the fixed set. All nine
fixed responses differed from Wave 17. Both generated LRU caches matched
200 operations each. Topological sort passed 1,536 four-node cases and
a cycle check. These tests establish neither general quality equivalence
nor a consistent decode speedup.

A separate CUDA trace of the 115,818-token retrieval confirmed all three
paths on both ranks. Summing just the QSA attention and staging kernels
per chunk, the mean rose from 70.0 to 74.5 ms on rank 0 and 75.0 to
81.0 ms on rank 1 for chunks 2–7. At chunks 20–27 it fell from 110.8
to 76.8 ms and from 120.0 to 83.2 ms, respectively. The long-prefix
saving comes after a small early cost.

Four mixed-length retrievals ran concurrently. Tool calls and result
replay, image recognition, strict JSON and generated Python on a 34K
log passed. After resetting GPU prefix cache, the 34,020-token replay
hit 32,256 tokens and accessed 13 disk KV files. The single-request
limit remains 1,048,576 tokens. Four such requests would exceed the
shared KV capacity.

Run these three scripts from the repository in the Wave 18 image on
one idle GPU. Then repeat the Wave 17 HTTP checks above on both isolated
servers, including `--million` for the archive. Use the same v35 weights,
draft, PLE residency and cache settings.

```bash
t=tests/standalone_tests
python3 "$t/test_sm75_qsa_prefill.py"
python3 "$t/test_sm75_moe_down.py"
python3 "$t/test_sm75_gdn_prefill.py"
```

## Wave 19 experimental decode on v35

Use the Wave 18 stack and switches above. For this experiment the host
keeper locked the entire 10.73 GiB NF4-g32 PLE file before testing. Check
that residency first. The image does not lock pages or detect a cold file.
Keep the old readahead settings for a pageable table.

```bash
docker build --network=none -f docker/sm75/qwen4/wave19/Dockerfile -t vllm-local:qwen4-w19a .
export IMAGE=vllm-local:qwen4-w19a SM75_HC_FUSE=1
export SM75_PLE_AUX_STREAM=1 SM75_PLE_READAHEAD=0 SM75_PLE_ASYNC=1
```

**When reusing the 0.35.0 launch command, replace its inline
`SM75_PLE_READAHEAD=1` with `SM75_PLE_READAHEAD=0`.** Inline assignments
override exports. After the first eligible decode step, check the log
for `SM75 stream-ordered NF4 PLE gather active`.

* With `SM75_PLE_ASYNC=1`, one SM75 NF4 embedding with pinned staging
  can enqueue the eight-row ID copy, CPU gather and return copy on the
  model stream. This lets the host submit the verifier without waiting
  for the IDs. The callback only reads the table and fills the pinned
  buffer. Other row counts, graph capture, disabled auxiliary staging or
  enabled readahead retain the old path. The new switch defaults off.
* The Wave 19 image specializes the fused hyper-connection down projection
  for eight contiguous rows, width 8,192 and rank 256. It changes the
  layout of intermediate sums and keeps the order of additions. Other
  shapes retain the Wave 18 kernel. Select the Wave 18 image and its
  original switches to revert both changes.

### Measurements

With the keeper active, disabling per-row readahead reduced streamed
decode time per speculative step from 13.021 to 12.663 ms at temperature
zero and from 13.444 to 13.063 ms at 0.7. In a second paired run without
readahead, a prototype of the stream-ordered gather reduced it from
12.793 to 12.278 ms at temperature zero. These were separate forward
and reverse trials with 8, 6 and 8 requests per setting, respectively.
In 10 alternating pairs, the median CUDA time for 81 down projections
fell from 0.862 to 0.808 ms. That timing covers just the kernel.

For the full comparison, Wave 18 ran first, then Wave 19, each in a
fresh container with its own disk cache. Both used two 22 GiB RTX 2080 Ti
GPUs at 250 W each, NVLink TP2, vLLM 0.35.0, v35 W4A16 with FP8 dense
weights, v35 DFlash2 K7, MTP off, Q4-BMS KV, FP8 index, locked PLE and
four slots sharing 1,493,005 GPU KV tokens. Each served the same 38
serial streaming requests after two warmups. Thinking was off, every
request had a fresh salt and zero cached tokens. Decode divides total
completion tokens minus one per response by total time from first to
last nonempty content. Milliseconds per step use that same time divided
by the number of speculative steps. Output lengths and text varied,
including between repeated baseline calls.

The [Shale LRU + TTL example](https://github.com/2954-ly/shale/blob/4794367988d74a29389d075eda0f5c6aa85a8fe5/BENCHMARK_REPRO_GUIDE.md#L103-L123)
used one user message at temperature 0.7, top-p 0.9, top-k 20 and
presence penalty 0.4, with seeds 18, 19 and 20. This measures v35 on
the public prompt. Shale's aggregate uses a different workload.
The 12 mixed tasks cover six Chinese prompts, two Python tasks, JSON,
counting and two log tasks. The sampling run used the same settings
with top-k disabled and seed 18. Only the nine fixed-length Wave 17
throughput cases ignored EOS and forced 512 output tokens.

| Task, temperature | n | Wave 18 tok/s | Wave 19 tok/s | Change | ms/step 18 → 19 |
|---|---:|---:|---:|---:|---:|
| LRU + TTL, 0.7 | 3 | 356.56 | 370.42 | +3.89% | 14.06 → 13.52 |
| Mixed, 0 | 12 | 238.67 | 253.77 | +6.33% | 12.39 → 11.70 |
| ↳ Chinese, 0 | 6 | 164.88 | 178.26 | +8.11% | 12.03 → 11.38 |
| ↳ Python, 0 | 2 | 398.92 | 428.99 | +7.54% | 13.14 → 12.18 |
| Mixed, 0.7 | 12 | 232.01 | 242.01 | +4.31% | 13.20 → 12.54 |
| ↳ Chinese, 0.7 | 6 | 155.06 | 161.42 | +4.10% | 12.99 → 12.36 |
| ↳ Python, 0.7 | 2 | 362.20 | 399.94 | +10.42% | 13.32 → 12.68 |
| Fixed, 0 | 9 | 257.10 | 279.50 | +8.71% | 13.59 → 12.80 |

LRU decode by seed was 344.60 / 350.40 / 375.29 → 384.75 / 364.16 /
361.62 tok/s. Pooled end-to-end throughput including prefill rose from
351.57 to 364.42 tok/s. Tokens per step were 5.014 → 5.007. Sustaining
400 tok/s at that yield would require about 12.52 ms per step. No run
reached 400 on this prompt. All six implementation blocks compiled.
One generated test block per image had a syntax error in the class
name. Neither speed nor compilation establishes full answer quality.

Both host keepers reported successful page locking and later refaults.
A residency sample between two fixed cases on Wave 19 was 7.9 MiB
short of full. All nine cases are included above. Omitting the same
two cases on both sides gives 241.79 → 266.12 tok/s. Cold retrieval
returned every tag at 34,020 and 115,818 input tokens. Prompt tokens
per second to first content were 8,719 → 8,732 and 8,689 → 8,678
respectively, one observation per size and image.

In a separate repeat with full file residency at each request boundary,
the two affected cases together reached 347.61 tok/s on Wave 19 versus
339.21 on the first run. The repeat is excluded from the table.

The Wave 19 image passed four concurrent retrievals, tool calls and
result replay, image recognition and strict JSON. A separate cold
999,897-token archive returned all three markers in 146.26 s, with
first content at 145.99 s. After a GPU prefix reset the 34,020-token
request hit 32,256 cached tokens and accessed 13 disk KV files.
The limit remains 1,048,576 tokens for one request.

### Trials kept out of the image

* We swept one to seven draft tokens on 4K code and Chinese prompts
  and refit verification costs and confidence on v35. At temperature
  0.7 this cut step time from 12.924 to 12.448 ms on six paired tests
  but reduced tokens per step from 3.621 to 3.454. Decode fell from
  280.1 to 277.5 tok/s. Two LRU seeds improved from 368.4 to 377.1.
  Probabilistic proposals with rejection sampling reached 261.8 and
  361.3 tok/s on the same two sets. These separate pilot runs used
  the gather prototype. The shipped verifier, sampler and draft policy
  remain unchanged.
* With six Chinese prompts held out, the first greedy target token
  appeared among the 16 candidates at 989 of 1,253 positions using
  the W8 head and 993 using the full head on the same hidden states.
  Selection raised W8 first-choice hits from 572 to 596. Five lightweight
  rerankers fitted on six separate synthetic prompts reached 595–599
  on replay. This does not establish a decode gain.

Run `python3 tests/standalone_tests/test_sm75_wave19.py` in the image
on one idle SM75 GPU to compare the two kernel paths during graph
replay and the gathered bytes across consecutive and fallback steps.

## Wave 20 experimental verification and drafting on v35

Build on Wave 19 above. Keep its v35 weights, greedy DFlash2 K7 proposals,
standard rejection, MTP off, Q4-BMS KV, FP8 indexer, PLE lock and four slots.
Set `TEST_GPU` to a free SM75 GPU index. Run the checks **before** starting
the server. Reuse the Triton cache mount and `TRITON_CACHE_DIR` from
the launcher when warming a new installation. First-use compilation can
be visible to a client.

```bash
docker build --network=none -f docker/sm75/qwen4/wave20/Dockerfile -t vllm-local:qwen4-w20d .
export IMAGE=vllm-local:qwen4-w20d
cache="${CACHE_ROOT:-$PWD/.cache/vllm}/vllm035"
mkdir -p "$cache"
for t in tail multislot dflash2_depth dense marlin wave20; do
  docker run --rm --network none --gpus "device=$TEST_GPU" \
    -v "$cache:/vllm-cache" -e TRITON_CACHE_DIR=/vllm-cache/triton \
    -v "$PWD/tests/standalone_tests:/tests:ro" --entrypoint python3 \
    "$IMAGE" "/tests/test_sm75_${t}.py"
done
export SM75_DFLASH2_W8_PROJ=1 SM75_DFLASH2_DEPTH_V35=1
```

Use the Wave 19 launch command with this image and a fresh disk KV directory.
Replace any inline image assignment. Both new switches default off. Unset both
and select the previous image and its cache directory to roll back.

* The image updates the existing Wave 14 SM75 routes. Q4-BMS split-K
  gathers 128 addresses at a time, loads K and V together and looks up two
  NF4 values per byte. The K7 GDN kernel stages the recurrent state earlier.
  Four FP8 projection shapes use narrower tiles. Single-warp INT4 expert
  down projections write weighted outputs directly.
* Joint top-k/top-p on eight rows of 248,320 logits on SM75 can scan the
  vocabulary in parallel. The search still sees candidates in vocabulary
  order. Duplicate removal stays on the original path when a tie is cut.
  The optimization skips batches with rows requiring top-p alone.
* `SM75_DFLASH2_W8_PROJ=1` needs `SM75_DFLASH2_W8=1`. It adds per-output
  INT8 copies of 31 FP16 draft projections per rank for eight-row graph
  capture. Check for `W8A16 staged 31 local draft projections`. Other row
  counts and eager calls keep FP16. The extra 142.75 MiB per card reduced
  shared GPU KV capacity from 1,493,005 to 1,447,868 tokens. The 1,048,576
  limit is for one request. No model files are rewritten.
* `SM75_DFLASH2_DEPTH_V35=1` needs the Wave 19 depth and router switches.
  It scores all seven possible prefixes on eligible single-request K7 replays,
  including sampled requests. A logistic fit estimates conditional acceptance
  from the leading draft score's log odds, its gap to the runner-up and its
  position. Expected yield includes one target token. Cost tables use mean
  per-prompt median step times from Wave 19's 4K code and Chinese sweep.
  The prefix mask stops at a fully verified target row. Proposal changes and
  random draw order can change seeded outputs. The full target vocabulary,
  sampling parameters and standard rejection rule are preserved.

### What the individual tests showed

Captured graph comparisons on RTX 2080 Ti with synthetic inputs gave these
times in microseconds. The units of work differ. These savings cannot be
added to predict request latency.

| Operation | Reference | Candidate |
|---|---:|---:|
| QSA split and merge, 8 rows, 2,048 visible tokens | 65.34 | 49.27 |
| Same, 1,048,576 visible tokens, sparse selection | 59.72 | 41.70 |
| GDN, FP32 state, paired across depths on one card | 19.20 | 18.69 |
| INT4 expert down, paired over seven routing patterns | 22.78 | 21.68 |
| 150 FP8 projections, median | 1,643.12 | 1,611.57 |
| Joint top-k/top-p prototype, normal random logits | 334.43 | 118.78 |
| 31 draft projections, FP16 vs W8A16 | 649.42 | 346.44 |

We collected 4,919 steps with 17,176 exposed draft positions on ten synthetic
prompts for calibration. Ten different prompts supplied 8,287 validation
positions. 12 score adjustments gained at most 2.2 expected matches per
1,000 exposed positions on the fixed paths. A lookahead reranker reduced
actual LRU yield from 5.276 to 5.051 tokens/step on seeds 18 and 19. We
left the selector unchanged.

On a W8A16 pilot, alternating the new depth policy off/on in one process
raised seven mixed cases at temperature 0.7 from 235.55 to 249.13 tok/s.
LRU seeds 24–26 went from 380.41 to 366.96. Steps shortened from 13.13 to
12.95 ms but yield fell from 5.00 to 4.75. The switch is experimental.
An earlier pilot compiling a new sampler took 7.21 s to first content
and decoded at 238.01 tok/s on its first LRU request. Three warm repeats
pooled at 374.27. Neither pilot enters the comparison below.

### Wave 19 and Wave 20 on the same prompts

We ran Wave 19 again, then the Wave 20 image with both switches enabled.
Each fresh container used its own disk KV directory. We kept the Wave 19
hardware, model, precision and streaming method above, including the 250 W
limit per card. The keeper reported full PLE residency before and after each
request. After two warmups, each image ran 41 serial requests with thinking
off, a fresh salt and zero cached tokens. Decode pools completion tokens
minus one per response over first-to-last content time. Step time divides
that same interval by the number of speculative steps.

We used the public Shale LRU + TTL prompt linked above, temperature 0.7,
top-p 0.9, top-k 20, presence penalty 0.4. We reserved seeds 21–23 for the
final comparison. The mixed and fixed tasks and their settings match Wave 19.
Only fixed tasks force 512 output tokens. Indented rows are subsets.
These are v35 measurements. We did not run the Shale engine in this test.

| Task, temperature | Requests | Wave 19 tok/s | Wave 20 tok/s | Change | ms/step 19 → 20 |
|---|---:|---:|---:|---:|---:|
| LRU 18–23, 0.7 | 6 | 371.79 | 391.55 | +5.32% | 13.45 → 13.04 |
| ↳ 18–20 | 3 | 382.82 | 396.81 | +3.65% | 13.53 → 13.09 |
| ↳ 21–23 | 3 | 360.60 | 385.11 | +6.80% | 13.37 → 12.97 |
| Mixed, 0 | 12 | 244.64 | 255.78 | +4.55% | 11.73 → 11.71 |
| ↳ Chinese, 0 | 6 | 169.25 | 181.28 | +7.11% | 11.46 → 11.41 |
| ↳ Python, 0 | 2 | 402.80 | 397.83 | -1.23% | 12.29 → 12.41 |
| Mixed, 0.7 | 12 | 246.00 | 254.10 | +3.29% | 12.54 → 11.95 |
| ↳ Chinese, 0.7 | 6 | 171.44 | 172.09 | +0.38% | 12.40 → 11.68 |
| ↳ Python, 0.7 | 2 | 375.82 | 379.77 | +1.05% | 12.74 → 12.32 |
| Fixed, 0 | 9 | 281.33 | 280.22 | -0.40% | 12.70 → 12.45 |

LRU decode by seed was 392.56 / 388.42 / 367.11 / 351.66 / 369.63 /
362.14 → 399.37 / 395.90 / 395.40 / 380.47 / 391.74 / 381.66 tok/s.
All six improved. None reached 400. Tokens per step rose from 4.999
to 5.104, with first-proposal acceptance at 84.96% → 86.31% and all
seven accepted on 35.15% → 36.29% of steps. At the measured 13.036 ms
per step reaching 400 tok/s requires 5.214 tokens per step. At unchanged
yield it requires 12.760 ms. Seed 21 had the shortest steps (12.801 ms)
but the lowest yield (4.870). It would need 12.176 ms at that yield.
These are arithmetic break-even points. Generated text and lengths varied.

The first LRU request took 0.222 → 7.581 s to first content. The new
Triton sampler compiled a one-row specialization at first use. Including
that wait, total completion tokens divided by total wall time **fell**
from 366.89 to 354.79 tok/s. Seeds 21–23 alone reached 356.10 → 379.48
on that measure. The standalone check now exercises one-row sampling
as well. We have not measured first-request latency on a fresh installation
after that addition.

We kept the server warm and repeated seeds 18–20 with fresh salts.
They reached 417.97 / 399.45 / 397.07 tok/s, pooled at 404.97 for decode
and 398.48 end to end. Three new seeds (27–29) reached 385.57 / 379.00 /
410.12 tok/s, pooled at 390.99 for decode. First content took 0.174–0.201 s
across these six runs. Two of the twelve Wave 20 measurements reached
400 tok/s. The repeats had different outputs and are excluded from the table.

All code blocks in the 12 primary LRU answers compiled. The implementations
passed basic get, update, eviction and expiration checks. We did not establish
thread safety or constant-time complexity. The two-temperature mixed runs
passed JSON, counting and log extraction on both images. The generated
Python tests passed in 4/4 Wave 20 answers and 3/4
Wave 19 answers. A greedy baseline answer failed its own recency assertion.
These small checks cannot establish general quality or identical outputs.

Cold retrieval found every tag. Prompt tokens per second to first content
were 8,790.83 → 8,744.82 at 34,020 tokens and 8,740.75 → 8,702.82 at
115,818 tokens, one run per size and image. Separately, Wave 20 returned
all three markers from 999,897 uncached tokens in 144.53 s, with first
content at 144.26 s. Four concurrent retrievals, an image, a tool call with
result replay and strict JSON passed. After a GPU prefix reset the
34,020-token request hit 32,256 cached tokens and read 13 disk KV files.
