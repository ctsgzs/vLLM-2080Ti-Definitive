<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

Language: English | [简体中文](README.zh-CN.md)

## 🏆 Dual RTX 2080 Ti (2018 Turing SM75) × Qwen4-35B-A3B Headline Results (`ctsgzs` Fork)

### Wave 20 · Potatoko v35 in service

**On Shale’s public LRU + TTL prompt, pooled decode rose from 371.79 to 391.55 tok/s (+5.32%) across six seeds.** Mean time per speculative step fell from 13.45 to 13.04 ms. Output per step rose from 4.999 to 5.104 tokens. Including six additional runs, Wave 20 peaked at 417.97 tok/s and reached 400 in 2 of 12 runs.

| Task, temperature | Requests | Wave 19 tok/s | Wave 20 tok/s | Change |
|---|---:|---:|---:|---:|
| LRU 18–23, 0.7 | 6 | 371.79 | 391.55 | +5.32% |
| ↳ 18–20 | 3 | 382.82 | 396.81 | +3.65% |
| ↳ 21–23 | 3 | 360.60 | 385.11 | +6.80% |
| Mixed, 0 | 12 | 244.64 | 255.78 | +4.55% |
| ↳ Chinese, 0 | 6 | 169.25 | 181.28 | +7.11% |
| ↳ Python, 0 | 2 | 402.80 | 397.83 | -1.23% |
| Mixed, 0.7 | 12 | 246.00 | 254.10 | +3.29% |
| ↳ Chinese, 0.7 | 6 | 171.44 | 172.09 | +0.38% |
| ↳ Python, 0.7 | 2 | 375.82 | 379.77 | +1.05% |
| Fixed, 0 | 9 | 281.33 | 280.22 | -0.40% |

We retested Wave 19 and Wave 20 in isolation on two 22 GiB RTX 2080 Ti GPUs at 250 W each, NVLink TP2, vLLM 0.35.0, v35 W4A16, FP8 dense weights, locked NF4-g32 PLE, Q4-BMS KV, FP8 indexing and v35 DFlash2 K7. MTP and thinking were off. Each image served 41 serial requests with zero cache hits after two warmups. Decode divides total output tokens minus one per response by total time from first to last nonempty content. Indented rows are subsets. Only the nine fixed cases forced 512 output tokens.

The first Wave 20 LRU request waited 7.581 s for first content as Triton compiled a one-row sampler. Including the wait for first content, end-to-end throughput on the six seeds fell from 366.89 to 354.79 tok/s. A separate cold 999,897-token retrieval returned all three markers.

**Deployment check, 2026-12-23.** The fork’s v35 server enabled both `SM75_DFLASH2_W8_PROJ=1` and `SM75_DFLASH2_DEPTH_V35=1`. The extra draft weights use 142.75 MiB per GPU. Four slots share 1,447,868 GPU KV tokens with a 1,048,576-token limit per request. After kernel warmup, one uncached gateway run of the same LRU prompt (seed 18) reached first content in 0.160 s and decoded at 391.74 tok/s. This check is separate from the table. [Build, sampling settings and full results](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/blob/0d92d42cd280c338c31997cd7ebdde80331a8ed3/docs/QWEN4_SM75_OPTIMIZATION.md#wave-20-experimental-verification-and-drafting-on-v35).

### Wave 19 · Potatoko v35 single-stream decode

**The 12-task mix rose from 238.67 to 253.77 tok/s at temperature zero and from 232.01 to 242.01 at 0.7.** On Shale’s public LRU + TTL prompt, time per speculative step fell from 14.06 to 13.52 ms. The three Wave 19 runs reached 384.75, 364.16 and 361.62 tok/s. None sustained 400.

| Task, temperature | n | Wave 18 tok/s | Wave 19 tok/s | Change |
|---|---:|---:|---:|---:|
| LRU + TTL, 0.7 | 3 | 356.56 | 370.42 | +3.89% |
| Mixed, 0 | 12 | 238.67 | 253.77 | +6.33% |
| ↳ Chinese, 0 | 6 | 164.88 | 178.26 | +8.11% |
| ↳ Python, 0 | 2 | 398.92 | 428.99 | +7.54% |
| Mixed, 0.7 | 12 | 232.01 | 242.01 | +4.31% |
| ↳ Chinese, 0.7 | 6 | 155.06 | 161.42 | +4.10% |
| ↳ Python, 0.7 | 2 | 362.20 | 399.94 | +10.42% |
| Fixed, 0 | 9 | 257.10 | 279.50 | +8.71% |

The mix includes the Chinese and Python subsets. Each image served 38 serial requests with zero cache hits after two warmups. Decode uses total completion tokens minus one per response divided by total first-to-last content time. The nine fixed cases forced 512 tokens each. Both runs used two 22 GiB RTX 2080 Ti GPUs at 250 W each, NVLink TP2, vLLM 0.35.0, v35 W4A16, FP8 dense weights, locked NF4-g32 PLE, Q4-BMS KV, FP8 indexing and v35 DFlash2 K7. MTP and thinking were off.

Wave 19 combines stream-ordered PLE gathering with an eight-row hyper-connection kernel. On a cold 999,897-token archive it returned all three markers, with first content at 145.99 s. Output varied. One generated LRU test block per image had a syntax error. [Build, sampling settings and full results](docs/QWEN4_SM75_OPTIMIZATION.md#wave-19-experimental-decode-on-v35).

### Wave 18 · Potatoko v35 long-context prefill

**First visible text on a cold 999,897-token archive arrived in 143.09 s, down from 156.79 s on Wave 17.** Both runs recovered all three markers as valid JSON. Each image ran the archive once. The largest relative gain was **+10.17%** on the 115,818-token log.

| Prompt | Input tokens | Runs per arm | Wave 17 tok/s | Wave 18 tok/s | Change |
|---|---:|---:|---:|---:|---:|
| Chinese design review | 4,119 | 3 | 6,444.3 | **6,874.0** | +6.67% |
| Python review | 4,119 | 3 | 6,674.1 | **6,892.8** | +3.28% |
| Python review | 32,790 | 3 | 8,421.8 | **8,852.2** | +5.11% |
| Log retrieval | 34,020 | 2 | 8,421.4 | **8,841.7** | +4.99% |
| Log retrieval | 115,818 | 1 | 7,969.8 | **8,780.2** | +10.17% |
| Archive | 999,897 | 1 | 6,377.4 | **6,987.9** | +9.57% |

Median input tok/s through the first nonempty streamed content. Each request used a fresh cache salt and reported zero cached tokens. Both images used dual 22 GiB RTX 2080 Ti GPUs at 250 W each, NVLink TP2, vLLM 0.35.0, v35 W4A16 with FP8 dense weights, locked NF4-g32 PLE, Q4-BMS KV, FP8 indexing and v35 DFlash2 K7. MTP and thinking were off, temperature was zero.

The new sparse attention, expert down projection and GDN kernels are opt-in. The 1,048,576-token request limit and four slots share 1,493,005 GPU KV tokens. Decode across nine fixed 512-token responses went from 258.8 to **266.9 tok/s**. All nine outputs changed. These measurements do not establish a consistent decode gain or equivalent quality. [Build, memory use and reproduction](docs/QWEN4_SM75_OPTIMIZATION.md#wave-18-experimental-prefill-on-v35).

### Wave 17 · Faster cold prefill on Potatoko v35

**A cold 999,897-token archive returned its first visible text in 156.79 seconds, down from 191.76 seconds on Wave 16.** Both responses recovered all three markers as valid JSON. Each image ran this case once. Wave 17 delivered all 60 output tokens in one event.

| Workload | Input tokens | Runs per image | Wave 16 | Wave 17 | Prefill gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python review | 32,790 | 3 | 7,363.5 | **8,421.8** | +14.37% |
| Log retrieval | 34,020 | 2 | 7,405.4 | **8,421.4** | +13.72% |
| Log retrieval | 115,818 | 1 | 7,001.3 | **7,969.8** | +13.83% |
| Archive | 999,897 | 1 | 5,214.2 | **6,377.4** | +22.31% |

Median input tok/s through first nonempty streamed content, with a fresh cache salt and zero cached tokens per request. Both images used dual 22 GiB RTX 2080 Ti GPUs at 250 W each, NVLink TP2, vLLM 0.35.0, v35 W4A16 with FP8 dense weights, locked NF4-g32 PLE, Q4-BMS KV, FP8 indexing and v35 DFlash2 K7. MTP and thinking were off, temperature was zero.

Aggregate decode across nine fixed 512-token responses went from 254.0 to **258.8 tok/s**. Wave 17 keeps four slots and a 1,048,576-token request limit. Extra projection copies reduce shared GPU KV capacity from 1.98M to 1.49M tokens. The prefill options are opt-in and can change outputs. [Build, trade-offs and reproduction](docs/QWEN4_SM75_OPTIMIZATION.md#wave-17-experimental-prefill-on-v35).

### Wave 9 · Fused QSA index scoring at 250 W per GPU

**Time to first text fell from 251.10 s to 191.68 s on a cold 999,897-token request, saving 59.41 s.** In one run per image on the same day, prefill rose from 3,982 to **5,216 tok/s** (+31.0%). Both responses recovered all three markers. Both failed the raw JSON check because they included Markdown fences.

Switching only the index scoring kernel within one process improved prefill in all eight cold pairs. The table shows medians for four pairs per length.

| Input tokens | Wave 8 + #5 prefill | Wave 9 prefill | Prefill change | Time to first text (baseline → Wave 9) |
| ---: | ---: | ---: | ---: | ---: |
| 34,078–34,148 | 7,279 tok/s | **7,354 tok/s** | +1.03% | 4.684 → 4.636 s |
| 113,216–113,501 | 6,704 tok/s | **6,973 tok/s** | +4.01% | 16.900 → 16.252 s |

Two 22 GiB RTX 2080 Ti GPUs ran vLLM 0.34.0 with NVLink TP2 and Potatoko v33 DPO, W4A16 experts, W8A16 dense layers, fully resident NF4-g32 PLE, Q4-BMS KV, FP8 indexing and seven DFlash2-Agent draft tokens. MTP and thinking were off. The context limit was 1,048,576 tokens, temperature was 0 and all requests had zero cache hits. Prefill divides input tokens by time to the first nonempty text chunk.

A separate run of the [Wave 9 image](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/8) measured **7,345 and 6,962 tok/s** at 34K and 113K. Generated Python differed between versions in the 113K pairs. All eight programs passed their tests and extracted the correct markers from the input. We saw no consistent decode speedup. See the [build and benchmark guide](docs/QWEN4_SM75_OPTIMIZATION.md#optional-wave-9-qsa-prefill-kernel).

### Wave 8 with QSA prefill optimization · 250 W per GPU

**Cold prefill reached 7,228 tok/s at 34K and 6,678 tok/s at 113K.** On the 113K task, the model retrieved three tags from a log and wrote a Python extractor and a unit test. Median streaming decode was **260.1 tok/s** for this coding task.

| Input tokens | Cold requests | Prefill (tok/s) | Time to first text | Retrieval |
| ---: | ---: | ---: | ---: | :--- |
| 34,078–34,148 | 8 | **7,228** | 4.72 s | All 3 tags on every request |
| 113,216–113,501 | 8 | **6,678** | 16.96 s | All 3 tags on every request |
| 999,897 | 1 | **3,982** | 251.10 s | All 3 values correct. Markdown fences caused raw JSON parsing to fail. |

Two 22 GiB RTX 2080 Ti cards ran vLLM 0.34.0 with TP2 over NVLink. The Potatoko v33 DPO checkpoint used W4A16 experts, W8A16 dense layers, a RAM-resident NF4-g32 PLE table, Q4-BMS KV, an FP8 indexer and DFlash2-Agent (7 draft tokens, MTP off). The context limit was 1,048,576 tokens.

<details>
<summary>Method, 280 W comparison and reproduction settings</summary>

- Requests ran one at a time at temperature 0 with thinking disabled. The 34K and 113K rows report medians over four synthetic logs per length, each run twice. The near-million-token row is a single run on a separate archive prompt. Each request used a fresh `cache_salt` and recorded zero cache hits.
- Prefill divides input tokens by client time to the first nonempty text chunk, including tokenization and scheduling. Streaming decode divides output tokens minus one by elapsed time between the first and last text chunks. The 113K task produced 247–482 output tokens. The tag checks did not assess the generated code.
- At 280 W per GPU with a 100% fan target, four runs per length on the same prompts gave median prefill of 7,555 and 6,981 tok/s. The 250 W measurements were 4.33% and 4.34% lower. The earlier benchmark switched QSA implementations in process. This run loaded the combined image directly and used a temperature-based fan curve, so cooling and runtime setup also differed.
- In both the thermally stable repeat and the near-million-token run, the GPUs peaked at 63°C and 70°C respectively. The driver reported no thermal throttling in samples taken about once a second.
- The benchmark combined [Wave 8](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/6) with the [QSA optimization](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/5). To reproduce from the merged source, follow the [dual-GPU build guide](docs/QWEN4_SM75_OPTIMIZATION.md) and rebuild Waves 4, 7 and 8 in order so the base image includes the new QSA extension. Keep the six Wave 7 switches, select the Wave 8 image and set `SM75_HC_SP=1 Q4BMS_KV=1 INDEXER_FP8=1 Q4BMS_PREFILL_STAGE_TOKENS=28224`.

</details>

### Historical comparison of Wave 4 and Wave 3

> **Wave 4 Native 1M Context (`1,965,211` GPU KV @ `util=0.92`, `1.87× 1M`, `4×256K` / `2×512K` Concurrent) · `113K` Decode `216.1 tok/s` (`+9.4%` vs FP8) · `5,934 tok/s` Cold Prefill at `113K` · `0.532s` Cross-Restart NVMe SSD TTFT (`99.23%` Hit) · `17/17 × 3` Byte-Identical Long-Context Rules**

*Hardware: 2× RTX 2080 Ti 22GB (SM75, NVLink NV2, 250W) · Model: `Qwen4-35B-A3B-W4A16` + `W8Dense-FP8-Full` + `NF4-g32` PLE (`10.73 GiB` shared-`mmap` RAM-resident) + DFlash2 (`k=7`) · Wave 4 SM75 Clean-Room `Q4-BMS` KV (`288 B/tok`) + `FP8 E4M3` QSA Indexer (`32 B/tok`) · Based on [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.4` / vLLM `v0.34.0`)*

| Benchmark | **Wave 4 (`Q4-BMS` + `FP8 Indexer`, `util=0.92`)** | Wave 3 Baseline (`FP8 KV`, `util=0.92`) | Gain |
| :--- | :--- | :--- | :--- |
| **Pure GPU KV Cache Capacity (`DFlash2 k=7`)** | **`1,965,211 tok`** (**`1.87× 1M`**, `3.28× 512K`, `5.23× 256K`; `>1.0 GiB` free VRAM/GPU post-1M!) | `925,017 tok` (`3.53× 262K`; `0.88× 1M` OOM) | **`2.12×` KV capacity** |
| **Native 1M Single-Request (`999,897 tok`, `0%` hit)** | **Cold TTFT `293.54s` (`3,406 tok/s`)** · Decode `135.9 tok/s` · **3/3 exact needles** | Cannot fit at `util=0.92` | **Native 1M unlocked** |
| **Real-Load Concurrency (`4×256K` & `2×512K`)** | **`4×256K` (`980K`)**: `198.1s`, `4,946 tok/s`, **12/12 recall** · **`2×512K` (`980K`)**: `224.2s`, `4,370 tok/s`, **6/6 recall** | Max `3×262K` | **True `4×256K` / `2×512K`** |
| **Cold Prefill (`0%` cache, `56K` → `113K`)** | **`6,204` / `5,934 tok/s`** (`113K` TTFT **`18.97s`**, `-3.08%`) | `6,265` / `6,123 tok/s` (`113K` TTFT `18.38s`) | Within `<5%` budget |
| **Paired Decode (`DFlash2 k=7` ON, same prompts)** | **Python LRU `227.3 tok/s`** · **Synth `381.0 tok/s`** · **`113K` Code `216.1 tok/s`** | Python `224.7` · Synth `356.6` · `113K` `197.5 tok/s` | **`+1.1%` / `+6.8%` / `+9.4%`** |
| **Pure Target Decode (`DFlash2` OFF)** | **Python `92.85 tok/s` (`10.77 ms`)** · **`113K` `87.25 tok/s` (`11.46 ms`)** | Python `92.20` (`10.85 ms`) · `113K` `86.47` (`11.57 ms`) | **`+0.7%` – `+0.9%` faster** |
| **Quality A/B (`DFlash2` OFF, Strict Single-Var)** | **PR #1 17-Assert (`2K/50K/174K`): `17/17 × 3` (100% byte-identical!)** · Tool-Call `3/3` (`173K`) · 6-Hop `3/3` (`256K`) · Code Bugfix `2/2` (`128K`) · **TF `173K`: PPL `4.39` (`-0.038`), Top-1 `96.65%`, KL `0.0305`** | FP8 Baseline (`17/17 × 3`, Tool `3/3`, 6-Hop `3/3`, PPL `4.43`) | **Parity with FP8** |
| **32K Cross-Restart NVMe SSD KV Cache** | **Warm TTFT `0.532s`** (`99.23%` hit after `docker restart`, exact recall, format-isolated `tier0-q4bms-v1-idx8`) | `0.977s` (`93%` hit; cold `5.91s`) | **`11.1×` vs cold / `1.84×` vs W3** |

<details>
<summary><strong>🔧 Key SM75 Kernel & Systems Optimizations Included in This Fork (Wave 1–4)</strong></summary>

1. **Wave 4 Clean-Room SM75 PTX `Q4-BMS` KV Cache & `FP8 E4M3` QSA Indexer (`qsa_sm75_sparse.cu`, `wave4-q4bms-kv.patch`, 0 spill)**:
   - Main QSA K/V (`288 B/tok`, 16B aligned `BLNHC`): `RHT128 + 16-tok INT4 Block-Mean Subtraction + NF4-g128` (`OutCos=0.99924` on real Qwen4 tensors); prefill encode `26.5 µs/layer` (`0` bank conflicts), decode Split-K `55.7 µs` (`-40%` DRAM BW via `ncu`), fused inverse RHT128 merge `6.3 µs` (`0` bank conflicts).
   - Unscaled `FP8 E4M3` QSA Indexer (`32 B/tok`, bit-exact vs `torch.float8_e4m3fn`, `<0.012%` top-2048 mass delta): `111K` decode `24.2 → 15.7 µs` (`1.53×`), `1M` `186.0 → 142.7 µs` (`1.30×`) — yielding net faster end-to-end decode than FP8!
   - Opt-in via `Q4BMS_KV=1 INDEXER_FP8=1` (default `0` preserves Wave 3 FP8); automatic format-isolated NVMe SSD subdirs (`tier0-q4bms-v1-idx8` vs `tier0`).
2. **Native SM75 PTX `m16n8k8` QSA Suite (`docker/sm75/qwen4/qsa_sm75_sparse.cu`, 0 spill)**:
   - QSA Sparse Prefill: `5.105 → 2.444 ms` (**`2.09×`**, smem `30.3 → 11.1 KiB`, `cos=1.0000000`)
   - QSA Sparse Decode Split-K (`NUM_SPLITS=8`, CUDA-Graph safe): `177.2 → 50.0 µs` (**`3.54×`**, `cos=0.9999999`)
   - Persistent QSA Indexer Decode (`42` regs, coalesced row-major store): `194.5 → 29.9 µs` at 111K (**`6.51×`**, `max_err=1e-6`)
3. **Upstream Triton 3D Sliding-Window Split-K Starvation Bugfix (`sm75-qsa-ple-opt.patch`)**:
   - Fixes DFlash2 SWA 3D split-K dividing `seq_len` instead of `sliding_window=2048` + SM75 2-warp launch: `643.5 → 70.7 µs` at 32K+ (**`9.1×`**, saving `2.87 ms/step`)
4. **256-CTA `LDG.128` FlashQLA GDN Prefill Kernel (`tools/flashqla_sm75_patches/gdn_forward.cu`)**:
   - `3.619 → 1.114 ms` (**`3.25×`**, 0 spill, 54 regs, `max_diff=2e-6`)
5. **10.73 GiB NF4-g32 Shared-`mmap` RAM-Resident PLE (`tools/qwen4-sm75/quantize_ple_nf4.py`)**:
   - Shrinks 20 GiB FP8 PLE to `10.73 GiB` zero-copy across TP0/TP1 (`avg_cos=0.9962`, `0.033 ms` Triton GPU decode)
6. **Offline FP8 W8A16 Marlin Dense + `lm_head` + HyperConnection-Up Slimming (`tools/qwen4-sm75/quantize_dense_w8a16.py`)**:
   - 342 dense BF16 tensors (`3.91 → 1.96 GiB`, `min_cos=0.9996`, converts in ~47s on CPU, zero calibration GPU needed)
7. **Guide**: See **[Qwen4 SM75 Optimization & SSD KV Guide](docs/QWEN4_SM75_OPTIMIZATION.md)** ([简体中文](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md)).

</details>

---

![vLLM 2080 Ti Definitive Edition cover](docs/assets/vllm-2080ti-definitive-title.jpeg)

The definitive vLLM inference runtime for dual RTX 2080 Ti and other SM75 GPUs,
including Tesla T10/T40/T4, TITAN RTX, and Quadro RTX 6000/8000.

This hardware-focused fork maintains the SM75 patches, launcher profiles, and
validation evidence needed to reproduce these Turing inference stacks. It is
based on upstream vLLM. Retain both the upstream license and attribution to
`github.com/weicj` when redistributing a derivative.

For usage feedback, feature requests, and community discussion, join the
[Discord community](https://discord.gg/VFqVVySdMS).

![Single-request throughput demo from 0.2.x](docs/assets/vllmspeed_dflash.gif)

Current version is `v0.3.4` on branch `0.3.x`, based on the official
vLLM Docker image `vllm/vllm-openai:v0.34.0`. [Upstream release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

This repository maintains the SM75 patches, FlashQLA extension, launcher,
and hardware profiles.

Starting with 0.3.x, deployments use Docker. Native builds are available in the [0.2.x release](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3).

Release history: [CHANGELOG.md](CHANGELOG.md)

## 💡 Primary GPU Architecture

The runtime targets the full NVIDIA Turing GPU family (SM75, CUDA compute
capability 7.5). Choose a tested Profile as a starting point based on VRAM
per GPU and the number of cards.

- **16 GiB per GPU** includes Tesla T10, Tesla T4, and Quadro RTX 5000. Use the
  T10 Profile guide for your card count. [2 x T10](profiles/2xT10/README.md) · [4 x T10](profiles/4xT10/README.md) · [8 x T10](profiles/8xT10/README.md)
- **24 GiB per GPU** includes TITAN RTX, Quadro RTX 6000, and the 24 GiB Tesla T40.
  For a dual-GPU setup, start with the [2 x 2080 Ti Profile guide](profiles/2x2080Ti/README.md).

| Metric | 2 x 2080Ti 22G | 2 x T10 16G | 4 x T10 16G |
| --- | ---: | ---: | ---: |
| Tensor parallelism | TP2 | TP2 | TP4 |
| Total CUDA cores | 8,704 | 7,168 | 14,336 |
| Total Tensor Cores | 1,088 | 896 | 1,792 |
| Theoretical dense FP16 Tensor throughput | 227.7 TFLOPS | 182.4 TFLOPS | 364.7 TFLOPS |
| Total VRAM | 44 GiB | 32 GiB | 64 GiB |
| Theoretical total VRAM bandwidth | 1,232 GB/s | 806.5 GB/s | 1,613.1 GB/s |
| Theoretical aggregate Ring All-Reduce bandwidth | 100 GB/s (NVLink NV2) | 31.5 GB/s (PCIe 3.0 x16 P2P) | 63.0 GB/s (PCIe 3.0 x16 P2P) |
| Qwen3.8-27B total All-Reduce traffic per decoded token | 2.50 MiB | 2.50 MiB | 7.50 MiB |
| Link transfer time lower bound per token | 26.2 µs | 83.2 µs | 124.8 µs |
| FP16 reduction arithmetic lower bound per token | 23 ns | 29 ns | 43 ns |
| Recommended configurations | [Profile guide](profiles/2x2080Ti/README.md) | [Profile guide](profiles/2xT10/README.md) | [Profile guide](profiles/4xT10/README.md) |

## ⚡ Highlights

### Qwen4-35B-A3B

v0.3.4 focuses on improving Qwen4's long-context performance. On **4 × T10 with NVFP4**, a single request with **100K input tokens and 512 output tokens** went from **1,506 to 2,700 tok/s prefill (+79%)** and **205 to 245 tok/s decode (+20%)**. Compared with the same profile at 4K/128, the 100K run loses about **12% prefill** and **18% decode** throughput.

| Hardware | Weights | Context | Benchmark concurrency | 4K input throughput | 32K input throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 1M** | 1 | 3226 / 417 | 2454 / 328 |
| 2 x 2080Ti 22G | NVFP4 | **2 x 524K** | 2 | — / 701 | — / 579 |
| 2 x 2080Ti 22G | NVFP4 | **3 x 300K** | 3 | — / 883 | — / 731 |
| 2 x 2080Ti 22G | NVFP4 | **4 x 262K** | 4 | — / 637 | — / 539 |
| 2 x T10 16G | INT4 | **1 x 426K** | 1 | 2149 / 356 | 1744 / 319 |
| 2 x T10 16G | INT4 | **2 x 164K** | 2 | 2218 / 545 | 2029 / 515 |
| 4 x T10 16G | NVFP4 | **1 x 1M** | 1 | 3082 / 298 | 2751 / 266 |
| 4 x T10 16G | NVFP4 | **2 x 524K** | 2 | 2522 / 516 | 2586 / 464 |
| 4 x T10 16G | NVFP4 | **4 x 262K** | 4 | 3399 / 612 | 3101 / 564 |
| 4 x T10 16G | FP8 | **1 x 393K** | 1 | 3058 / 273 | 2788 / 249 |
| 4 x T10 16G | FP8 | **2 x 151K** | 2 | 2443 / 480 | 2570 / 438 |

### Qwen3.8-27B

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 4 | 1585 / 797 | 1540 / 711 |
| 4 x T10 16G | FP8 | **1 x 262K** | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | FP8 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | FP8 | **2 x 220K** | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | FP8 | **2 x 220K** | 2 | 1670 / 385 | 1487 / 355 |

### Qwen3.8-Flash-Next

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 1 | 2281 / 263 | 1744 / 242 |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 3 | 2174 / 504 | 1715 / 443 |

### Inkling 2 Mini

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | NVFP4 + MXFP8 | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | NVFP4 + MXFP8 | **2 x 176K** | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | NVFP4 + MXFP8 | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | NVFP4 + MXFP8 | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | NVFP4 + MXFP8 | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

### Experimental GGUF

#### Qwen3.8-Flash-Next

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 x T10 16G | UD-Q2_0 GGUF | **1 x 262K** | 1 | 1196 / 161 | 1007 / 150 |
| 4 x T10 16G | ISTA Coder IQ1_M GGUF | **3 x 262K** | 1 | 1233 / 146 | 1055 / 138 |
| 4 x T10 16G | ISTA Coder IQ1_M GGUF | **3 x 262K** | 3 | 1217 / 202 | 1028 / 190 |

#### DeepSeek V4.1 Flash 1017 Coder

| Hardware | Weights | Context | Decoding | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 8 x T10 16G | ISTA Coder IQ2_XXS GGUF | **2 x 1M** | AR (default) | 1 | 1,085 / 40 | 956 / 37 |
| 8 x T10 16G | ISTA Coder IQ2_XXS GGUF | **2 x 1M** | DSpark `n=7` | 1 | 579 / 69 | 472 / 63 |

[DeepSeek Profile](profiles/8xT10/deepseek-v41-flash-1017/README.md)

### Benchmark notes

Throughput is reported as prefill / decode in tok/s. Concurrent decode counts total throughput over the shared decode window.
The Qwen4 T10 rows use v0.3.4 with 4K/128 and 32K/512. The dual-2080 Ti Qwen4 results come from community testing with NVLink. The single-stream runs generated 128 tokens at both input lengths. The concurrent runs used prefix caching and report average aggregate decode. Context values are configured limits. The attempted full-length 1M run timed out. [Community benchmark](https://www.bilibili.com/opus/1278196741390204982) · [Dual-2080 Ti profiles](profiles/2x2080Ti/README.md#qwen4-35b-a3b)
Qwen and Inkling use DFlash2 (`n=7`). The project's DFlash2 and DSpark benchmarks use high-acceptance synthetic continuation inputs.
Actual decode throughput depends on draft acceptance for the task.
The experimental native vLLM DeepSeek profile passed the dual-stream 1M startup capacity check. Its benchmark prompts reached 32K.

## 🚀 Build And Launch

1. Clone the 0.3.x branch and build the Docker image.

   ```bash
   git clone --branch 0.3.x https://github.com/weicj/vLLM-2080Ti-Definitive.git
   cd vLLM-2080Ti-Definitive
   ./build.sh
   ```

   To fetch the same digest-pinned base through a Docker Hub mirror, set
   `VLLM_DOCKER_MIRROR`. GitHub and Python package downloads use their own
   sources.

   ```bash
   VLLM_DOCKER_MIRROR=docker.m.daocloud.io ./build.sh
   ```

   The Docker build takes the Torch and CUDA stack from the upstream release
   image. The
   [image lock](PROJECT_RELEASE.env) pins the official linux/amd64 image by
   digest. The build applies the SM75 patches, compiles FlashQLA, and includes
   Qwen4 35B-A3B, Inkling 2 Mini, Qwen Flash Next, and DeepSeek V4.1 Coder support.

   Building the image requires Docker with BuildKit and the Buildx plugin.
   Running it requires NVIDIA Container Toolkit and a host driver compatible
   with CUDA 13.0. The image provides the Python,
   PyTorch, and CUDA user-space dependencies.

2. Run `./update.sh` to update. Git checkouts fast-forward their tracking
   branch. Archive installs look for a stable 0.3.x release. The updater
   preserves local caches, virtual environments, logs, and `profiles/local`,
   and offers to run `build.sh` after updating.

3. Start and manage the service:

```bash
./launcher.sh
```

The interactive launcher selects target and DFlash draft checkpoints, applies a
profile, configures GPU and TP/PP topology, chooses the launch mode and network
settings, starts the service with health and smoke checks, and stops a running
service.

Choose **Profile → Edit current runtime parameters → PLE placement** to set
`auto`, `ram`, or `ssd`. Qwen4 35B-A3B defaults to `auto` and uses pinned
RAM when the Engram table leaves at least 32 GiB of available system memory.
It reads the table from SSD on demand when less memory is available. Qwen
Flash Next defaults to SSD. Use `--ple-placement` for automated launches.

![launcher.sh interactive main menu from 0.2.x](docs/assets/launcher-main-menu.png)

For automated deployment, pass the configuration non-interactively:

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-INT4 \
PROFILE=2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env \
MODE=fast GPU_DEVICES=0,1 TP_SIZE=2 \
NON_INTERACTIVE=1 ./launcher.sh
```

Use `./launcher.sh --print-config` to preview a route. See the
[non-interactive launch guide](docs/non-interactive-launch.md) for automation.

## 🧭 Profiles

The [Profile Guide](profiles/README.md) explains the layout and route fields.

Models with multiple weight variants use `profiles/<hardware>/<model>/<weight>/`.
The launcher selects the startup mode and defaults to `MODE=fast`. The launcher or profile can also set the mode explicitly.

Available modes:

- `normal`: stable daily deployment mode.
- `fast`: higher-performance mode for validated routes; this is the default mode.
- `aggressive`: highest-performance mode with increased quality risk.
- `safe`: conservative fallback for troubleshooting and compatibility.

The profile selects only route parameters. The launcher owns GPU selection,
port, target and draft model paths, chat template, and reasoning defaults.

## 🛠️ Hardware Target

- Two RTX 2080 Ti 22 GB GPUs connected by NVLink
- Two 16 GiB Tesla T10 GPUs over PCIe (TP=2 profiles)
- Four 16 GiB Tesla T10 GPUs over PCIe (TP=4 profiles)
- Eight 16 GiB Tesla T10 GPUs over PCIe (TP=8 profiles)
- NVIDIA Turing / SM75, with validated tensor parallel sizes 2, 4 and 8

Other Turing cards need independent validation for VRAM capacity, PCIe/NVLink
topology, model head dimensions, KV-cache dtype, and CUDA Graph behavior.

## ❓ Hardware Q&A

**What GPU interconnect is required?**

NVLink is recommended. PCIe P2P is the baseline requirement, but narrow PCIe
links without NVLink are not a proven substitute for the validated topology.
Confirm P2P and benchmark the actual host topology before treating it as a
deployment route.

**Does the host need a strong CPU or a lot of RAM?**

A high-end CPU is not required, but modern single-core performance and low
platform latency matter. More RAM mainly helps builds, downloads, and compile
cache. Very old CPU platforms can lower decode throughput even when the GPUs
are unchanged.

**Can 11 GB and 22 GB Turing cards be mixed?**

Not for the documented 27B/35B TP=2 routes. Tensor parallelism is effectively
limited by the smaller rank. Better alternatives are paired high-VRAM TU102
cards, such as TITAN RTX, Quadro RTX 6000, or Quadro RTX 8000, with NVLink or
confirmed PCIe P2P and a separate profile validation.

**Which CUDA and PyTorch versions apply?**

The 0.3.x image supplies CUDA 13.0 and PyTorch. The host needs a compatible
NVIDIA driver, Docker, the NVIDIA Container Toolkit, and Python 3. The
profile guides record the exact versions used for their benchmarks.

**What other hardware risks matter?**

Cooling, stable power delivery, and enough SSD capacity for weights and compile
caches. Thermal throttling can look like a software performance regression,
particularly during long prefill and repeated CUDA Graph/AOT compilation.

## 🔗 Related Project

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox): companion
  toolbox for dual-2080-Ti model routes, benchmark summaries, model notes, and
  operational guidance. This repository focuses on the patched vLLM runtime.

## 🙏 Credits And Upstream Projects

This repository is a hardware-focused fork of
vLLM, licensed under Apache-2.0. It provides SM75 runtime patches, launch
profiles, and validation notes. [Upstream vLLM](https://github.com/vllm-project/vllm)

Acceleration components used or integrated by this runtime include:

- [vLLM](https://github.com/vllm-project/vllm): base inference engine and
  serving stack.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): attention,
  sampling, and quantized kernel paths used by vLLM.
- [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA): upstream Gated
  DeltaNet / Qwen hybrid linear-attention implementation.
- [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75):
  SM70/SM75 adaptation used by the validated Qwen prefill route.
- TurboQuant, Marlin, CUTLASS, Triton, and related vLLM kernels.

Inkling 2 Mini support backports the upstream model implementation to vLLM v0.34.0
and uses the SM75 port by lvb-s. [Upstream implementation](https://github.com/vllm-project/vllm/pull/69028) ·
[Community SM75 port](https://github.com/lvb-s/vllm-inkling-sm75)

Upstream updates are re-evaluated within the SM75-specific scope of this fork.
