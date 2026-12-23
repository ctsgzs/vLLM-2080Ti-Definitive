<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

语言：[English](README.md) | 简体中文

## 🏆 双 RTX 2080 Ti（2018 图灵 SM75）× Qwen4-35B-A3B 实测成绩单（`ctsgzs` Fork）

### Wave 20 · 小土豆子 v35 正式部署

**Shale 公开 LRU + TTL 题六颗种子的合计解码从 371.79 提至 391.55 tok/s（+5.32%）。** 每轮投机解码平均耗时从 13.45 降至 13.04 毫秒，产出从 4.999 增至 5.104 个 token。计入六次追加测试，Wave 20 峰值为 417.97 tok/s，12 次中有 2 次达到 400。

| 任务、温度 | 请求数 | Wave 19 tok/s | Wave 20 tok/s | 变化 |
|---|---:|---:|---:|---:|
| LRU 18–23，0.7 | 6 | 371.79 | 391.55 | +5.32% |
| ↳ 18–20 | 3 | 382.82 | 396.81 | +3.65% |
| ↳ 21–23 | 3 | 360.60 | 385.11 | +6.80% |
| 混合，0 | 12 | 244.64 | 255.78 | +4.55% |
| ↳ 中文，0 | 6 | 169.25 | 181.28 | +7.11% |
| ↳ Python，0 | 2 | 402.80 | 397.83 | -1.23% |
| 混合，0.7 | 12 | 246.00 | 254.10 | +3.29% |
| ↳ 中文，0.7 | 6 | 171.44 | 172.09 | +0.38% |
| ↳ Python，0.7 | 2 | 375.82 | 379.77 | +1.05% |
| 定长，0 | 9 | 281.33 | 280.22 | -0.40% |

在双 22 GiB RTX 2080 Ti 上隔离重测 Wave 19 和 Wave 20。每卡 250 W、NVLink TP2、vLLM 0.35.0、v35 W4A16、FP8 稠密权重、锁页 NF4-g32 PLE、Q4-BMS KV、FP8 索引和 v35 DFlash2 K7，关闭 MTP 与思考。每版预热两次后串行测 41 个请求，缓存命中均为零。每条输出扣除首个 token 后合计，除以首末非空正文间的总时长。缩进项为子集，只有九道定长题强制输出 512 个 token。

Wave 20 首条 LRU 请求遇到 Triton 编译单行采样核，首字等待 7.581 秒。计入首字等待，六颗种子的端到端吞吐从 366.89 降至 354.79 tok/s。另测 999,897 token 冷检索，三个标记全部找回。

**2026-12-23 正式部署验证。** 本项目的 v35 服务同时开启 `SM75_DFLASH2_W8_PROJ=1` 和 `SM75_DFLASH2_DEPTH_V35=1`。草稿权重副本每卡增加 142.75 MiB，四路共享 1,447,868 个 GPU KV token，单请求上限 1,048,576。预热后从正式网关单独复测一次 LRU 题（种子 18），零缓存命中，首字等待 0.160 秒，解码 391.74 tok/s。该次结果未计入表格。 [构建、采样参数及完整结果](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/blob/0d92d42cd280c338c31997cd7ebdde80331a8ed3/docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md#wave-20-实验版--v35-验证与草稿加速)。

### Wave 19 · 小土豆子 v35 单请求解码

**12 道混合题的零温解码从 238.67 提至 253.77 tok/s，温度 0.7 时从 232.01 提至 242.01 tok/s。** Shale 公开的 LRU + TTL 题每轮验证耗时从 14.06 降至 13.52 ms。Wave 19 三次分别为 384.75、364.16 和 361.62 tok/s，尚未稳定达到 400。

| 任务与温度 | 题次 | Wave 18 tok/s | Wave 19 tok/s | 变化 |
|---|---:|---:|---:|---:|
| LRU + TTL，0.7 | 3 | 356.56 | 370.42 | +3.89% |
| 混合，0 | 12 | 238.67 | 253.77 | +6.33% |
| ↳ 中文，0 | 6 | 164.88 | 178.26 | +8.11% |
| ↳ Python，0 | 2 | 398.92 | 428.99 | +7.54% |
| 混合，0.7 | 12 | 232.01 | 242.01 | +4.31% |
| ↳ 中文，0.7 | 6 | 155.06 | 161.42 | +4.10% |
| ↳ Python，0.7 | 2 | 362.20 | 399.94 | +10.42% |
| 定长，0 | 9 | 257.10 | 279.50 | +8.71% |

中文和 Python 是混合组的子集。每版预热两次后串行测 38 个请求，缓存命中均为零。每条输出扣除首个 token 后合计，除以首末非空正文间的总时长。九道定长题各强制输出 512 个 token。两版均用双 22 GiB RTX 2080 Ti、每卡 250 W、NVLink TP2、vLLM 0.35.0、v35 W4A16、FP8 稠密权重、锁页 NF4-g32 PLE、Q4-BMS KV、FP8 索引和 v35 DFlash2 K7，关闭 MTP 与思考。

Wave 19 采用异步 PLE 取行与八行超连接专用核。999,897 token 归档冷测首段正文耗时 145.99 秒，三个标记均正确。两版输出存在差异，各有一份生成的 LRU 测试代码含语法错误。[构建、采样参数及完整结果](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md#wave-19-的-v35-实验性解码优化)。

### Wave 18 · 小土豆子 v35 长文预填

**999,897 token 归档冷测，首个可见内容从 Wave 17 的 156.79 秒提前到 143.09 秒。** 两版各测一次，均用有效 JSON 正确返回三个标记。相对提升最大的是 115,818 token 日志检索，预填加快 **10.17%**。

| 任务 | 输入 token | 每组次数 | Wave 17 tok/s | Wave 18 tok/s | 变化 |
|---|---:|---:|---:|---:|---:|
| 中文方案评审 | 4,119 | 3 | 6,444.3 | **6,874.0** | +6.67% |
| Python 代码审查 | 4,119 | 3 | 6,674.1 | **6,892.8** | +3.28% |
| Python 代码审查 | 32,790 | 3 | 8,421.8 | **8,852.2** | +5.11% |
| 日志检索 | 34,020 | 2 | 8,421.4 | **8,841.7** | +4.99% |
| 日志检索 | 115,818 | 1 | 7,969.8 | **8,780.2** | +10.17% |
| 长篇归档 | 999,897 | 1 | 6,377.4 | **6,987.9** | +9.57% |

预填以输入 token 数除以流式首个非空正文等待时间，取中位数，单位为 tok/s。逐请求换盐，缓存命中均为零。两版均用双 22 GiB RTX 2080 Ti、每卡 250 W、NVLink TP2、vLLM 0.35.0、v35 W4A16、FP8 稠密权重、锁页 NF4-g32 PLE、Q4-BMS KV、FP8 索引和 v35 DFlash2 K7，关闭 MTP 与思考，温度为零。

稀疏注意力、专家下投影和 GDN 三项优化需显式开启。保留单请求 1,048,576 token 上限，四路共享 1,493,005 个 GPU KV token。九条固定输出 512 token 的请求，综合解码从 258.8 提到 **266.9 tok/s**。九条输出均有变化，尚不足以证明解码稳定提速或质量相当。[构建、显存代价与复测方法](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md#wave-18-实验性-v35-预填)。

### Wave 17 · 小土豆子 v35 冷预填加速

**999,897 token 归档冷测，首个可见内容从 Wave 16 的 191.76 秒提前到 156.79 秒，节省约 35 秒。** 两版都用有效 JSON 正确返回了三个标记。此题每版各测一次，Wave 17 的 60 个输出 token 一次发出。

| 任务 | 输入 token | 每版次数 | Wave 16 | Wave 17 | 预填提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 评审 | 32,790 | 3 | 7,363.5 | **8,421.8** | +14.37% |
| 日志检索 | 34,020 | 2 | 7,405.4 | **8,421.4** | +13.72% |
| 日志检索 | 115,818 | 1 | 7,001.3 | **7,969.8** | +13.83% |
| 长文归档 | 999,897 | 1 | 5,214.2 | **6,377.4** | +22.31% |

预填以输入 token 数除以流式首个非空内容等待时间，取中位数，单位为 tok/s。逐请求换盐，缓存命中均为零。两版均用双 22 GiB RTX 2080 Ti、每卡 250 W、NVLink TP2、vLLM 0.35.0、v35 W4A16、FP8 稠密权重、锁页 NF4-g32 PLE、Q4-BMS KV、FP8 索引和 v35 DFlash2 K7，关闭 MTP 与思考，温度为零。

九条固定输出 512 token 的请求，综合解码从 254.0 提到 **258.8 tok/s**。Wave 17 保留四路和单请求 1,048,576 token 上限，额外的投影副本使 GPU 共享 KV 容量从 198 万降至 149 万 token。预填优化需显式开启，可能改变输出。[构建、取舍与复测方法](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md#wave-17-实验性-v35-预填)。

### Wave 9 · QSA 索引打分融合 · 每卡 250 W

**999,897 token 冷请求的首段等待从 251.10 秒降到 191.68 秒，节省 59.41 秒。** 同日每版各测一次，预填从 3,982 增至 **5,216 tok/s**（+31.0%）。两版均找回全部三个标记，也都因回复带 Markdown 围栏而未通过裸 JSON 校验。

在同一进程中只切换索引打分内核，八组配对冷请求均提速。下表列出每档四对请求的中位数。

| 输入 token | Wave 8 + #5 预填 | Wave 9 预填 | 预填变化 | 首段等待（原版 → Wave 9） |
| ---: | ---: | ---: | ---: | ---: |
| 34,078–34,148 | 7,279 tok/s | **7,354 tok/s** | +1.03% | 4.684 → 4.636 秒 |
| 113,216–113,501 | 6,704 tok/s | **6,973 tok/s** | +4.01% | 16.900 → 16.252 秒 |

双 RTX 2080 Ti 22 GiB，NVLink TP2，vLLM 0.34.0，小土豆子 v33 DPO，W4A16 专家、W8A16 稠密层、NF4-g32 PLE 全驻留、Q4-BMS KV、FP8 索引、DFlash2-Agent 七草稿，关闭 MTP 和思考。上下文上限 1,048,576，温度 0，缓存零命中。预填按输入 token 数除以收到首段非空正文前的时间计算。

单独加载 [Wave 9 镜像](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/8)复测，34K 和 113K 分别为 **7,345 和 6,962 tok/s**。113K 配对测试中两版生成的 Python 代码有差异，八份代码均通过单测并正确提取原文标记。未观察到稳定的解码提速。详见[构建与实测方法](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md#wave-9-可选-qsa-预填内核)。

### Wave 8 + QSA 预填优化 · 每卡 250 W

**34K 冷预填 7,228 tok/s，113K 冷预填 6,678 tok/s。** 在 113K 日志中找出三个标签，再生成 Python 提取函数和单测，流式解码中位数为 **260.1 tok/s**。这项解码成绩仅代表该代码任务。

| 输入 token | 冷请求数 | 预填（tok/s） | 首段正文等待 | 取回结果 |
| ---: | ---: | ---: | ---: | :--- |
| 34,078–34,148 | 8 | **7,228** | 4.72 秒 | 8 次均取回全部 3 个标签 |
| 113,216–113,501 | 8 | **6,678** | 16.96 秒 | 8 次均取回全部 3 个标签 |
| 999,897 | 1 | **3,982** | 251.10 秒 | 3 个值均正确，回复带 Markdown 围栏，裸 JSON 校验失败 |

双 RTX 2080 Ti 22 GiB，NVLink TP2，vLLM 0.34.0。小土豆子 v33 DPO 使用 W4A16 专家、W8A16 稠密层、驻留内存的 NF4-g32 PLE、Q4-BMS KV、FP8 索引和 DFlash2-Agent（7 个草稿 token，关闭 MTP）。上下文上限为 1,048,576。

<details>
<summary>测试方法、280 W 对照与复现设置</summary>

- 单请求串行，温度为 0，关闭思考。34K 和 113K 各用 4 份合成日志，每份跑两次，表中取中位数。近百万输入使用另一份归档文本，只跑一次。每次使用独立的 `cache_salt`，缓存命中均为 0。
- 预填速度按输入 token 数除以客户端收到首段非空正文前的用时计算，包含分词与调度。解码速度按输出 token 数减 1 后除以首末正文片段的时间差计算。113K 任务输出 247–482 token，标签核对不覆盖生成代码的正确性。
- 历史每卡 280 W、风扇目标 100% 时，34K 和 113K 同题各测 4 次，预填中位数分别为 7,555 和 6,981 tok/s。本次分别低 4.33% 和 4.34%。历史测试在进程内切换 QSA，本次直接加载组合镜像并按温度调速，功耗和散热条件也有变化。
- 温度稳定后的复测和近百万输入测试中，两卡峰值分别为 63°C 和 70°C。约每秒采样一次，驱动均未报告热降频。
- 实测组合为 [Wave 8](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/6) 加 [QSA 优化](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/5)。从合并后的源码复现时，按[双卡构建指南](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md)依次重建 Wave 4、7、8，确保底层镜像包含新版 QSA。保留 Wave 7 的六个开关，使用 Wave 8 镜像并设置 `SM75_HC_SP=1 Q4BMS_KV=1 INDEXER_FP8=1 Q4BMS_PREFILL_STAGE_TOKENS=28224`。

</details>

### Wave 4 与 Wave 3 历史对照

> **Wave 4 原生百万上下文（`util=0.92` 纯 GPU KV 池 `1,965,211 tok`，`1.87× 1M`，支持 `4×256K` / `2×512K` 并发）· `113K` 解码 `216.1 tok/s`（反快 FP8 `+9.4%`）· `113K` 冷预填 `5,934 tok/s` · 跨重启 NVMe 硬盘 KV 首字 `0.532s`（`99.23%` 命中）· PR #1 17 项长文规则 `100%` 逐字节一致**

*实测环境：2× RTX 2080 Ti 22GB（SM75，NVLink NV2，250W）· 模型：`Qwen4-35B-A3B-W4A16` + `W8Dense-FP8-Full` + `10.73 GiB NF4-g32` 共享 `mmap` 常驻内存 PLE + DFlash2（`k=7`）· Wave 4 图灵洁净室 `Q4-BMS` KV（`288 B/tok`）+ `FP8 E4M3` QSA 索引器（`32 B/tok`）· 基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.4` / vLLM `v0.34.0`）*

| 测试项 | **Wave 4（`Q4-BMS` + `FP8 索引器`，`util=0.92`）** | Wave 3 基线（`FP8 KV`，`util=0.92`） | 提升幅度 |
| :--- | :--- | :--- | :--- |
| **纯 GPU KV Cache 容量（`DFlash2 k=7`）** | **`1,965,211 tok`**（**`1.87× 1M`**、`3.28× 512K`、`5.23× 256K`；跑完 1M 后每卡仍剩 `>1.0 GiB` 安全显存！） | `925,017 tok`（`3.53× 262K`；`0.88× 1M` 装不下） | **容量暴涨 `2.12×`** |
| **原生 1M 单请求实测（`999,897 tok`，`0%` 命中）** | **冷启动首字 `293.54s`（`3,406 tok/s`）** · 解码 `135.9 tok/s` · **3/3 精准召回** | `util=0.92` 下无法容纳 1M | **双 2080 Ti 解锁原生 1M** |
| **真实满载并发（`4×256K` 与 `2×512K`）** | **`4×256K`（`980K`）**：`198.1s`，`4,946 tok/s`，**12/12 召回** · **`2×512K`（`980K`）**：`224.2s`，`4,370 tok/s`，**6/6 召回** | 最多 `3×262K` | **零 OOM 稳跑 `4×256K` / `2×512K`** |
| **高熵冷预填（`0%` 缓存，`56K` → `113K`）** | **`6,204` / `5,934 tok/s`**（113K 首字 **`18.97s`**，仅 `-3.08%`） | `6,265` / `6,123 tok/s`（113K 首字 `18.38s`） | 控制在 `<5%` 预算内 |
| **同机同题解码对照（`DFlash2 k=7` 开启）** | **Python LRU `227.3 tok/s`** · **合成计数 `381.0 tok/s`** · **`113K` 代码 `216.1 tok/s`** | Python `224.7` · 合成 `356.6` · `113K` `197.5 tok/s` | **`+1.1%` / `+6.8%` / `+9.4%`** |
| **纯主模型步长对照（`DFlash2` 关闭）** | **Python `92.85 tok/s`（`10.77 ms`）** · **`113K` `87.25 tok/s`（`11.46 ms`）** | Python `92.20`（`10.85 ms`）· `113K` `86.47`（`11.57 ms`） | **全线反快 `+0.7% ~ +0.9%`** |
| **严格单变量质量 A/B（`DFlash2` 关闭）** | **PR #1 17 项长文规则（`2K/50K/174K`）：`17/17 × 3`（100% 逐字节完全一致！）** · 工具调用 `3/3`（`173K`）· 6 跳推理 `3/3`（`256K`）· 代码修复 `2/2`（`128K`）· **TF `173K`：PPL `4.39`（`-0.038`），Top-1 `96.65%`，KL `0.0305`** | FP8 基线（`17/17 × 3`、工具 `3/3`、6 跳 `3/3`、PPL `4.43`） | **与 FP8 精度持平** |
| **32K 跨容器重启 NVMe 硬盘 KV 缓存** | **热首字 TTFT `0.532s`**（`docker restart` 后 SSD 命中 **`99.23%`**，精确召回，格式隔离目录 `tier0-q4bms-v1-idx8`） | `0.977s`（`93%` 命中；冷启动 `5.91s`） | **比冷启动快 `11.1×` / 比 W3 快 `1.84×`** |

<details>
<summary><strong>🔧 本 Fork 核心 SM75 算子与系统级优化清单（Wave 1–4）</strong></summary>

1. **Wave 4 洁净室 SM75 原生 PTX `Q4-BMS` KV 缓存 + `FP8 E4M3` QSA 索引器（`qsa_sm75_sparse.cu`、`wave4-q4bms-kv.patch`，全 0 溢出）**：
   - 主 QSA K/V（`288 B/tok`，16B 对齐 `BLNHC`）：`RHT128 + 16-tok INT4 块均值消除（BMS）+ NF4-g128`（真实 Qwen4 张量 `OutCos=0.99924`）；Prefill 编码仅 `26.5 µs/层`（`0` Bank Conflict），Decode Split-K `55.7 µs`（`ncu` 实测 DRAM 吞吐直降 `-40%`），逆向 RHT128 融合进 Merge 仅 `6.3 µs`（`0` Bank Conflict）。
   - 无缩放 `FP8 E4M3` QSA 索引器（`32 B/tok`，与 `torch.float8_e4m3fn` 比特级一致，Top-2048 权重差 `<0.012%`）：`111K` 解码 `24.2 → 15.7 µs`（`1.53×`），`1M` `186.0 → 142.7 µs`（`1.30×`），使端到端解码反超 FP8！
   - 默认关闭（`Q4BMS_KV=0` 零破坏兼容 Wave 3），通过 `Q4BMS_KV=1 INDEXER_FP8=1` 一键启用，并自动按格式隔离 NVMe SSD 目录（`tier0-q4bms-v1-idx8` vs `tier0`）。
2. **图灵原生 PTX `m16n8k8` QSA 三件套（`docker/sm75/qwen4/qsa_sm75_sparse.cu`，全 0 溢出）**：
   - QSA 稀疏 Prefill：`5.105 → 2.444 ms`（**`2.09×`**，共享内存 `30.3 → 11.1 KiB`，`cos=1.0000000`）
   - QSA 稀疏 Decode Split-K（`NUM_SPLITS=8`，原生支持 CUDA Graph）：`177.2 → 50.0 µs`（**`3.54×`**，`cos=0.9999999`）
   - 常驻网格 QSA Indexer Decode（42 寄存器 + 合并行写回）：111K 耗时 `194.5 → 29.9 µs`（**`6.51×`**，`max_err=1e-6`）
3. **修复 vLLM 上游 Triton 3D 滑动窗口 Split-K 饥饿 Bug（`sm75-qsa-ple-opt.patch`）**：
   - 修复 DFlash2 在长上下文按全文而非 `sliding_window=2048` 切分导致的单块串行卡死 + SM75 2-warp 调优：32K+ 单层 `643.5 → 70.7 µs`（**`9.1×`**，单步直省 `2.87 ms`）
4. **256-CTA `LDG.128` 向量化 FlashQLA GDN 预填内核（`tools/flashqla_sm75_patches/gdn_forward.cu`）**：
   - `3.619 → 1.114 ms`（**`3.25×`**，0 溢出，54 寄存器，`max_diff=2e-6`）
5. **`10.73 GiB NF4-g32` 共享 `mmap` 常驻内存 PLE（`tools/qwen4-sm75/quantize_ple_nf4.py`）**：
   - 20 GiB FP8 PLE 压缩至 `10.73 GiB` 双卡零拷贝共享内存（`avg_cos=0.9962`，Triton GPU 解码仅 `0.033 ms`）
6. **离线 CPU FP8 W8A16 Marlin 稠密层 + `lm_head` + HyperConnection-Up 瘦身（`tools/qwen4-sm75/quantize_dense_w8a16.py`）**：
   - 342 个稠密张量 `3.91 → 1.96 GiB`（`min_cos=0.9996`，本机 CPU 47 秒直出，无需校准卡）
7. **完整复现文档**：详见 **[双 2080 Ti Qwen4 优化与硬盘 KV 缓存复现指南](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md)**（[English](docs/QWEN4_SM75_OPTIMIZATION.md)）。

</details>

---

![vLLM 2080 Ti Definitive Edition 题图](docs/assets/vllm-2080ti-definitive-title.jpeg)

面向双 RTX 2080 Ti 及其他 SM75 GPU 的 vLLM 专用推理运行时，包括 Tesla
T10/T40/T4、TITAN RTX 和 Quadro RTX 6000/8000。

这个硬件定向 fork 维护复现上述 Turing 推理栈所需的 SM75 补丁、launcher
profile 和验证资料。它基于上游 vLLM。再发布派生版本时必须保留上游许可证、上游署名以及
`github.com/weicj` 的项目署名。

欢迎在 [Discord 交流群](https://discord.gg/VFqVVySdMS) 分享使用体验、提出功能请求，
以及交流部署和运行问题。

![0.2.x 单请求推理速度演示](docs/assets/vllmspeed_dflash.gif)

当前版本为 `v0.3.4`，分支为 `0.3.x`，基于官方 vLLM Docker 镜像
`vllm/vllm-openai:v0.34.0`。 [上游发行版](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

仓库维护 SM75 补丁、FlashQLA 扩展、启动脚本和硬件 profile。

0.3.x 分支起，使用 Docker 部署。需要宿主机原生构建的用户可使用 [0.2.x 发行版](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3)。

版本记录：[CHANGELOG.md](CHANGELOG.md)

## 💡 主要支持架构

本项目的运行时覆盖 NVIDIA Turing（SM75，CUDA 计算能力 7.5）全系列显卡。
可按单卡显存和卡数选用已有实测的 Profile 作为起点。

- **单卡 16 GiB** 包括 Tesla T10、Tesla T4 和 Quadro RTX 5000。按卡数参考 T10 的配置指南。[2 x T10](profiles/2xT10/README.zh-CN.md) · [4 x T10](profiles/4xT10/README.zh-CN.md) · [8 x T10](profiles/8xT10/README.zh-CN.md)
- **单卡 24 GiB** 包括 TITAN RTX、Quadro RTX 6000 和 24 GiB 版 Tesla T40。双卡可参考 [2 x 2080 Ti Profile 指南](profiles/2x2080Ti/README.zh-CN.md)。

| 指标 | 2 x 2080Ti 22G | 2 x T10 16G | 4 x T10 16G |
| --- | ---: | ---: | ---: |
| 张量并行 | TP2 | TP2 | TP4 |
| CUDA 核心总数 | 8,704 | 7,168 | 14,336 |
| Tensor Core 总数 | 1,088 | 896 | 1,792 |
| 理论稠密 FP16 Tensor 算力 | 227.7 TFLOPS | 182.4 TFLOPS | 364.7 TFLOPS |
| 总显存 | 44 GiB | 32 GiB | 64 GiB |
| 总显存带宽（理论） | 1,232 GB/s | 806.5 GB/s | 1,613.1 GB/s |
| Ring All-Reduce 理论累计带宽 | 100 GB/s（NVLink NV2） | 31.5 GB/s（PCIe 3.0 x16 P2P） | 63.0 GB/s（PCIe 3.0 x16 P2P） |
| Qwen3.8-27B 每解码 token 的总归约流量 | 2.50 MiB | 2.50 MiB | 7.50 MiB |
| 每 token 的链路传输时间下限 | 26.2 µs | 83.2 µs | 124.8 µs |
| 每 token 的 FP16 归约加法时间下限 | 23 ns | 29 ns | 43 ns |
| 推荐配置 | [Profile 指南](profiles/2x2080Ti/README.zh-CN.md) | [Profile 指南](profiles/2xT10/README.zh-CN.md) | [Profile 指南](profiles/4xT10/README.zh-CN.md) |

## ⚡ 性能亮点

### Qwen4-35B-A3B

v0.3.4 着重优化了 Qwen4 的长文推理性能。在 **4 × T10、NVFP4** 的单路测试中，输入 **100K token**、输出 **512 token**，prefill 从 **1,506 提升到 2,700 tok/s（+79%）**，decode 从 **205 提升到 245 tok/s（+20%）**。与同一 Profile 的 4K/128 吞吐相比，100K 输入下 prefill 仅下降约 **12%**，decode 下降约 **18%**。

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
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

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 4 | 1585 / 797 | 1540 / 711 |
| 4 x T10 16G | FP8 | **1 x 262K** | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | FP8 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | FP8 | **2 x 220K** | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | FP8 | **2 x 220K** | 2 | 1670 / 385 | 1487 / 355 |

### Qwen3.8-Flash-Next

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 1 | 2281 / 263 | 1744 / 242 |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 3 | 2174 / 504 | 1715 / 443 |

### Inkling 2 Mini

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | NVFP4 + MXFP8 | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | NVFP4 + MXFP8 | **2 x 176K** | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | NVFP4 + MXFP8 | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | NVFP4 + MXFP8 | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | NVFP4 + MXFP8 | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

### GGUF 实验方案

#### Qwen3.8-Flash-Next

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 x T10 16G | UD-Q2_0 GGUF | **1 x 262K** | 1 | 1196 / 161 | 1007 / 150 |
| 4 x T10 16G | ISTA Coder IQ1_M GGUF | **3 x 262K** | 1 | 1233 / 146 | 1055 / 138 |
| 4 x T10 16G | ISTA Coder IQ1_M GGUF | **3 x 262K** | 3 | 1217 / 202 | 1028 / 190 |

#### DeepSeek V4.1 Flash 1017 Coder

| 硬件 | 权重 | 上下文 | 解码 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 8 x T10 16G | ISTA Coder IQ2_XXS GGUF | **2 x 1M** | AR（默认） | 1 | 1,085 / 40 | 956 / 37 |
| 8 x T10 16G | ISTA Coder IQ2_XXS GGUF | **2 x 1M** | DSpark `n=7` | 1 | 579 / 69 | 472 / 63 |

[DeepSeek Profile](profiles/8xT10/deepseek-v41-flash-1017/README.zh-CN.md)

### 测速说明

吞吐按 prefill / decode 显示，单位为 tok/s。并发解码统计共同解码窗口内的总吞吐。
Qwen4 的 T10 数据使用 v0.3.4，测试规格为 4K/128 和 32K/512。双 2080 Ti 的 Qwen4 数据来自使用 NVLink 的社区实测。单路在两种输入长度下均生成 128 token。并发测试开启前缀缓存，表中采用聚合解码平均值。上下文为配置上限，单路 1M 满上下文测试超时。 [社区实测](https://www.bilibili.com/opus/1278196741390204982) · [双 2080 Ti Profile](profiles/2x2080Ti/README.zh-CN.md#qwen4-35b-a3b)
Qwen 和 Inkling 使用 DFlash2（`n=7`）。项目实测的 DFlash2 和 DSpark 数据采用草稿高接受率的合成续写输入。
真实任务的解码速度取决于实际接受率。DeepSeek 的原生 vLLM 实验档通过双路 1M 启动容量检查，测速最长输入为 32K。

## 🚀 构建与启动

1. 克隆 0.3.x 分支并构建 Docker 镜像。

   ```bash
   git clone --branch 0.3.x https://github.com/weicj/vLLM-2080Ti-Definitive.git
   cd vLLM-2080Ti-Definitive
   ./build.sh
   ```

   可通过国内 Docker 镜像加速拉取相同的官方底座。镜像按同一摘要锁定。
   构建中的 GitHub 和 Python 包下载仍使用各自的来源。

   ```bash
   VLLM_DOCKER_MIRROR=docker.m.daocloud.io ./build.sh
   ```

   Docker 构建使用官方镜像提供的 Torch 和 CUDA，
   [镜像配置](PROJECT_RELEASE.env) 用 digest 锁定官方 linux/amd64 镜像。
   构建时应用 SM75 补丁、编译 FlashQLA，并在同一镜像中加入 Qwen4 35B-A3B、Inkling 2 Mini、Qwen Flash Next 和 DeepSeek V4.1 Coder 支持。

   构建镜像需要启用 BuildKit 的 Docker 和 Buildx 插件。运行镜像需要
   NVIDIA Container Toolkit 和兼容 CUDA 13.0 的 NVIDIA 驱动。
   Python、PyTorch 和 CUDA 用户态依赖由镜像提供。

2. 运行 `./update.sh` 更新。Git 工作树对跟踪分支执行快进更新，归档安装查找稳定的
   0.3.x Release。脚本保留本地缓存、虚拟环境、日志和 `profiles/local`，
   更新后询问是否运行 `build.sh`。

3. 启动和管理服务：

```bash
./launcher.sh
```

交互式 launcher 可选择 target 与 DFlash draft 权重、应用 Profile、设置 GPU 和
TP/PP 拓扑、选择启动模式与网络配置，并在启动时自动完成健康检查和 smoke 测试；
也可以在菜单中停止已启动的服务。

在 **Profile → Edit current runtime parameters → PLE placement** 中可选
`auto`、`ram` 或 `ssd`。Qwen4 35B-A3B 默认自动判断，扣除 Engram 表的
大小后还剩至少 32 GiB 可用内存时使用锁页主存，否则从 SSD 按需读取。
Qwen Flash Next 默认从 SSD 读取。自动化启动可用 `--ple-placement`。

![0.2.x launcher.sh 交互式主菜单](docs/assets/launcher-main-menu.png)

自动化部署可使用非交互参数：

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-INT4 \
PROFILE=2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env \
MODE=fast GPU_DEVICES=0,1 TP_SIZE=2 \
NON_INTERACTIVE=1 ./launcher.sh
```

使用 `./launcher.sh --print-config` 预览路线。自动化部署见
[非交互启动说明](docs/non-interactive-launch.zh-CN.md)。

## 🧭 Profile 与推荐路线

目录结构和路线字段见 [Profile 指南](profiles/README.zh-CN.md)。

有多个权重版本的模型使用 `profiles/<硬件>/<模型>/<权重>/`。
启动模式默认为 `MODE=fast`，可以由 launcher 或 profile 显式设置。

可用模式：

- `normal`：稳定的日常部署模式。
- `fast`：用于已验证路线的更高性能模式，也是默认模式。
- `aggressive`：性能最高，但质量风险也最高。
- `safe`：用于排障和兼容性的保守回退模式。

Profile 只选择路线参数。GPU、端口、target 与 draft 模型路径、chat template 和
reasoning 默认值由 launcher 统一管理。

## 🛠️ 目标硬件

- 两张经 NVLink 连接的 RTX 2080 Ti 22 GB
- 两张通过 PCIe 连接的 16 GiB Tesla T10（TP=2 Profile）
- 四张通过 PCIe 连接的 16 GiB Tesla T10（TP=4 Profile）
- 八张通过 PCIe 连接的 16 GiB Tesla T10（TP=8 Profile）
- NVIDIA Turing / SM75，已验证的 tensor parallel size 为 2、4 和 8

其它 Turing 显卡仍需针对显存容量、PCIe/NVLink 拓扑、模型 head dimension、
KV cache dtype 和 CUDA Graph 行为独立验证。

## ❓ 硬件 Q&A

**需要什么样的卡间互联？**

推荐 NVLink。PCIe P2P 是底线，但没有 NVLink 时不能把窄 PCIe 链路直接视为已验证
替代方案；应先确认 P2P，再按实际主机拓扑测试。

**需要很强的 CPU 或很多内存吗？**

不需要高端 CPU，但现代单核性能和较低的平台延迟很重要。更多内存主要帮助构建、
下载和 compile cache；即使 GPU 相同，老旧 CPU 平台也可能降低 decode 吞吐。

**可以混用 11 GB 和 22 GB Turing 卡吗？**

不建议用于文档中的 27B/35B TP=2 路线。TP 会受到较小 rank 显存的限制。更好的
候选是成对的高显存 TU102 卡，例如 TITAN RTX、Quadro RTX 6000 或 Quadro RTX
8000，并且要有 NVLink 或确认可用的 PCIe P2P，之后仍需独立验证 profile。

**应该使用哪些 CUDA 和 PyTorch 版本？**

0.3.x 使用官方镜像内的 CUDA 13.0 和 PyTorch。宿主机需要兼容的 NVIDIA 驱动、Docker、NVIDIA Container Toolkit 和 Python 3。性能表记录了具体的测试版本。

**还有哪些硬件风险？**

注意散热、供电稳定性，以及模型和编译缓存所需的 SSD 空间。长 prefill 或反复
CUDA Graph/AOT 编译时降频很容易被误判为软件性能回退。

## 🔗 相关项目

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox)：双 2080 Ti
  模型路线、benchmark 汇总、模型记录和运行建议的配套工具箱。本仓库聚焦于补丁后
  的 vLLM runtime。

## 🙏 致谢 / 上游项目

本仓库是基于上游 vLLM 的硬件定向 fork，遵循 Apache-2.0 许可证，提供 SM75 运行时
补丁、启动 profile 和验证资料。[上游 vLLM](https://github.com/vllm-project/vllm)

当前使用或集成的加速组件包括：

- [vLLM](https://github.com/vllm-project/vllm)：基础推理引擎和 serving 框架。
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：attention、sampling
  和量化 kernel 路线。
- [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA)：上游 Gated DeltaNet /
  Qwen hybrid linear-attention 实现。
- [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75)：
  SM70/SM75 适配版本，用于已验证的 Qwen prefill 路线。
- TurboQuant、Marlin、CUTLASS、Triton 以及 vLLM 相关 kernel。

本项目将 Inkling 2 Mini 的上游实现移植到 vLLM v0.34.0，并采用 lvb-s 的 SM75 适配。
[上游实现](https://github.com/vllm-project/vllm/pull/69028) ·
[社区 SM75 移植](https://github.com/lvb-s/vllm-inkling-sm75)

上游更新合入后，仍会在本 fork 的 SM75 范围内重新验证。
