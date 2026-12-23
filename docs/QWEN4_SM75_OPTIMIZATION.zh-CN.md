# 双 RTX 2080 Ti (22GB SM75) Qwen4-35B-A3B 深度优化与 NVMe 硬盘 KV 缓存复现指南

语言：[English](QWEN4_SM75_OPTIMIZATION.md) | 简体中文

> **致谢与署名**：本派生优化基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)
> （`v0.3.4` / `0.3.x`）与上游 [`vLLM`](https://github.com/vllm-project/vllm)（`v0.34.0`）构建，完整保留上游许可证与 `github.com/weicj` 署名。

---

## 1. 本 Fork 新增的核心优化内容

全部改动均在 **双 RTX 2080 Ti 22GB（SM75 / Turing，TP=2，250W）** 上基于 `Qwen4-35B-A3B-W4A16-FP8PLE` + `Qwen4-35B-A3B-Dflash2` 实测验证通过：

1. **原生 CUDA C++ SM75 WMMA QSA 稀疏注意力内核（`docker/sm75/qwen4/qsa_sm75_sparse.cu`）**
   - 在 `docker/sm75/Dockerfile` 构建阶段直接编译为 `_qsa_sm75_sparse.so`（`-arch=sm_75 -O3`，0 寄存器溢出、64 regs/thread、30.3 KiB 共享内存、每 SM 2 CTAs）。
   - 长上下文分流策略：`req_seq_len > 4096` 走原生 WMMA 稀疏内核，`2049..4096` 走 SM75 稀疏快路径，`<= 2048` 走 Dense SDPA。
2. **SM75 QSA Indexer cuBLAS GEMM 快路径（`docker/sm75/qwen4/sm75-qsa-ple-opt.patch`）**
   - 在上游 `v0.3.4` `qsa-sm75.patch` 之上无缝变基，为 SM75 FP16 `qsa_select_paged_prefill` 引入 cuBLAS `torch.matmul` + 合并分块写回。
3. **8 线程异步 PLE SSD 预取（`ngram_embedding.py`）**
   - 加速 `--engram-config '{"disk_offload":true}'` 下约 20.5 GB FP8 PLE 词表的 NVMe 随机读取。
4. **打通 W4A16-FP8PLE（`compressed-tensors`）+ DFlash2 投机采样（`config.py`）**
   - 允许 `Qwen4-35B-A3B-W4A16-FP8PLE`（`--quantization compressed-tensors --moe-backend marlin`）搭配 `Qwen4-35B-A3B-Dflash2`（`num_speculative_tokens=7`），在 `--gpu-memory-utilization 0.96` 下提供 **`889,953` tokens FP8 KV 缓存（`3.39× 256K` 并发槽位）**。
5. **NVMe 硬盘 KV 缓存持久化（类 DeepSeek 硬盘缓存，跨容器重启命中）**
   - 启用 vLLM 0.34.0 内置 `OffloadingConnector` + `TieringOffloadingSpec`（`type: "fs"`），固定 `PYTHONHASHSEED=0`；主机内存仅划 **2 GiB** 作为中转环（避免挤占 Linux 页缓存对 20.5 GB PLE 词表的加速），KV+GDN 状态持久化落盘到 NVMe。
   - 配套磁盘上限自动清理脚本（[`tools/qwen4-sm75/prune_kv_cache.sh`](../tools/qwen4-sm75/prune_kv_cache.sh)，默认超过 `100 GiB` 自动按最老 `.bin` 清理降至 `85 GiB`）。

> **避坑记录（已实测放弃的路线）**：
> 我们实测对比过把 GDN 预填后端 `flashqla_legacy` 换成 FLA Triton `chunk_gated_delta_rule`，结果在 2080 Ti（SM75）上 FLA Triton **更慢**（`T=2048` 时 `3.551 ms` vs `2.876 ms/layer`；`T=4096` 时 `6.994 ms` vs `5.654 ms`）且峰值显存多占 `333.6 MB`。因此强烈建议保持 `--additional-config '{"gdn_prefill_backend":"flashqla_legacy"}'`。

---

## 2. 实测性能数据（2× RTX 2080 Ti 22GB, TP=2, 250W）

### A. 长上下文冷预填（Prefill）吞吐扩展（W4A16-FP8PLE, FP8 KV, DFlash2）

| 上下文长度 | 优化后 SM75（WMMA QSA + cuBLAS Indexer + 8T PLE） | 优化前基线（220W） |
| ---: | ---: | ---: |
| 4K | **4,985 tok/s** | — |
| 8K | **4,999 tok/s** | — |
| 16K | **4,978 tok/s** | 1,795 tok/s |
| 32K | **4,923 tok/s** | 2,113 tok/s |
| 64K | **4,750 tok/s** | — |

### B. 6 题多轮 Agent 工具调用实战压测（离线网安 & 家庭运维 Harness）

| 配置 | 通过率 | 工具解析报错 | LLM 总耗时 | 平均生成速度 | DFlash2 平均接受步长 |
| :--- | :---: | :---: | ---: | ---: | ---: |
| **优化版 W4A16 + DFlash2 (`0.96`)** | **6 / 6** | **0** | **80.95 s** | **150.3 tok/s** | **3.85** |
| 原版 + DFlash2 (`0.96`) | 6 / 6 | 0 | 99.22 s | 130.5 tok/s | 3.68 |
| 优化版 W4A16，关 DFlash2 (`0.94`) | 6 / 6 | 0 | 169.90 s | 71.8 tok/s | — |
| 原版，关 DFlash2 (`0.94`) | 6 / 6 | 0 | 187.81 s | 61.5 tok/s | — |

> *关于关闭 DFlash2 时的显存水位提醒*：不开 DFlash2 时若仍设 `--gpu-memory-utilization 0.96`，KV 池会吃满到 `7.59 GiB`（`4.99× 256K`），长对话尾段可能触发 Triton `splitk` OOM；不开 DFlash2 请用 `0.94`，开启 DFlash2 时 `0.96` 稳定无报错。

### C. NVMe 硬盘 KV 缓存跨容器重启实测（`32K` 上下文）

使用 [`tools/qwen4-sm75/test_disk_kv_cache.py`](../tools/qwen4-sm75/test_disk_kv_cache.py) 实测：冷请求落盘后直接 `docker restart` 彻底清空显存与内存，再用完全相同的 32K 前缀续问隐含口令：

| 阶段 | Prompt Tokens | 硬盘缓存命中（`cached_tokens`） | 首字延迟 TTFT | 总耗时 | 隐藏口令找回 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 首次冷请求 | 32,180 | 0 | `7.285 s` | `7.327 s` | — |
| **`docker restart` 后热续问** | 32,197 | **29,952（~93.0%）** | **`0.977 s`（提速 7.5×）** | **`1.246 s`** | **准确命中** |

---

## 双 RTX 2080 Ti 22 GiB、每卡 280 W 的 SM75 Q4-BMS 预填

本次用 [Basalt-Turing](https://github.com/hicaonmb/basalt-turing) 的相邻查询复用思路测试 Qwen4-35B-A3B v33 DPO。Wave 7 配置为 W4A16、NF4 PLE、Q4-BMS KV、FP8 索引、DFlash2-Agent（7 个草稿 token）、NVLink 双卡 TP2，开启 SSD KV。服务上限为 1,048,576 token，本次没有跑满该上限。

从 TP 第 0 卡取得 9 组真实张量，每组抽取 32 个连续 8 行的查询块。上下文长 96,768 时，各行独立读取的索引总数是组内并集大小的 1.99 到 2.35 倍。若每行都计算完整并集，注意力计算量会增加。分页内核保留原索引和归约顺序，让 K 和 V 复用页地址，并用 `ldmatrix` 转置读取 V。可选暂存路径让同一请求块内的查询共享解量化结果，每层只对可见 KV 解量化一次，旋转后的 FP16 值仅在本次调用内有效。

| 可见 token 数 | Wave 4 基线（毫秒） | 优化分页（毫秒） | 强制暂存（毫秒） |
| ---: | ---: | ---: | ---: |
| 8,064 | 10.82 | 9.93 | 5.98 |
| 28,224 | 10.92 | 10.01 | 7.49 |
| 96,768 | 10.94 | 9.97 | 10.87 |

每次处理 4,032 行，预热 2 次后轮换顺序，用 CUDA 事件计时 12 次，含暂存开销。各取第 0、4、9 个 QSA 层的中位数，再取三者中位数。两条路径的全部 FP16 输出都与同参数重编译的 `4ba4f25cff` 逐位一致。在服旧二进制与重编译基线之间存在微小差异。

重新构建后，长文 Q4-BMS 预填使用优化分页路径，默认关闭暂存。要试用已测区间，可在[硬盘 KV 启动脚本](../tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh)的环境变量中设置 `Q4BMS_KV=1 INDEXER_FP8=1 Q4BMS_PREFILL_STAGE_TOKENS=28224`。仅当单个请求连续占用 4,032 行，且可见长度大于 4,096、不超过所设上限时暂存。每卡每个可见 token 额外占用 1,025 字节，28,224 时约 27.6 MiB，未计显存分配器取整。取消上限变量或设为零即可关闭暂存。KV 格式、解码接口和前缀缓存保持不变。

回归验证时，在挂载了[独立测试目录](../tests/standalone_tests)并带 SM75 GPU 的重建镜像内进入该目录，执行 `python3 test_qsa_sm75_prefill_reuse.py`。可加 `--reference /path/to/original/_qsa_sm75_sparse.so`，与同工具链、同编译参数的原版逐位比对。

## 3. 一键复现步骤

### 第 1 步：构建镜像
```bash
git clone https://github.com/ctsgzs/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
bash build.sh
```
构建过程会自动打入全部 5 项 Qwen4 补丁并现场编译 SM75 WMMA CUDA 扩展 `_qsa_sm75_sparse.so`。

### 第 2 步：无损补齐 W4A16-FP8PLE 缺失的 5 个 HF 处理器文件
如果你下载的 `Qwen4-35B-A3B-W4A16-FP8PLE` 缺少多模态处理器文件（`preprocessor_config.json`、`processing_qwen4.py`、`processor_config.json`、`qwen4_detector.py`、`video_preprocessor_config.json`），用脚本创建只读软链目录（不改动原模型目录）：
```bash
bash tools/qwen4-sm75/prepare_w4a16_model_dir.sh \
  /你的路径/Qwen4-35B-A3B-W4A16-FP8PLE \
  /你的路径/Qwen4-35B-A3B-NVFP4 \
  ./w4a16_model
```

### 第 3 步：启动服务（`3×256K` FP8 KV + NVMe 硬盘 KV 持久化）
```bash
IMAGE=vllm-2080ti:0.3.4-vllm0.34.0 \
GPU_DEVICES=0,1 \
MODELS_ROOT=/你的模型根目录 \
W4A16_MODEL_DIR="$PWD/w4a16_model" \
DFLASH2_MODEL_DIR=/mnt/docker/models/Qwen4-35B-A3B-Dflash2 \
KV_CACHE_DIR=/mnt/docker/qwen4-kv-cache \
ENABLE_DISK_KV_CACHE=1 \
bash tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh
```
*(如不需要硬盘缓存持久化，传 `ENABLE_DISK_KV_CACHE=0` 即可。)*

### 第 4 步：跑预填测速 & 跨重启硬盘 KV 缓存验收
```bash
# 1) 4K..64K 预填速度测试
python3 tools/qwen4-sm75/bench_prefill_scaling.py --base-url http://127.0.0.1:8000 --model qwen4-35b

# 2) 跨重启 SSD KV 缓存命中与口令找回测试
python3 tools/qwen4-sm75/test_disk_kv_cache.py \
  --base-url http://127.0.0.1:8000 \
  --model qwen4-35b \
  --cache-dir /mnt/docker/qwen4-kv-cache \
  --container qwen4-35b-sm75
```

### 第 5 步：配置每小时磁盘上限自动清理（开启硬盘缓存必配）
```bash
# 先试跑检查
sudo CACHE_DIR=/mnt/docker/qwen4-kv-cache bash tools/qwen4-sm75/prune_kv_cache.sh --dry-run

# 安装每小时定时清理（超过 100 GiB 自动清理最老块降至 85 GiB）
echo "0 * * * * root CACHE_DIR=/mnt/docker/qwen4-kv-cache /你的仓库路径/tools/qwen4-sm75/prune_kv_cache.sh >> /var/log/qwen4-kv-cache-prune.log 2>&1" \
  | sudo tee /etc/cron.d/qwen4-kv-cache-prune
```

## 可选的 SM75 Qwen4 Wave 7 镜像

先构建本分支的 Wave 4 镜像，再用独立 Dockerfile 依次应用 Wave 5 RC3 依赖和 Wave 7 NF4 预读补丁，并从源码编译 CUDA 扩展。无需 Wave 6，也无需叠加单独回移到 Wave 4 的预读补丁。原有构建入口和路由配置保持不变。

```bash
VLLM_DOCKER_IMAGE=vllm-local:wave4 bash build.sh
docker build --network=none --build-arg BASE_IMAGE=vllm-local:wave4 \
  -t vllm-local:wave7 docker/sm75/qwen4/wave7
```

单项测试需要将 `TEST_GPU` 设为空闲的 2080 Ti 编号，`PLE_NF4_PATH` 设为模型 NF4-g32 表的绝对路径。第一项覆盖 GDN 回滚、路由、超连接和共享专家门控。第二项用实际表文件验证开启和关闭预读时取行结果一致，包含跨页行。首次访问也可能命中系统页缓存。

```bash
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -v "$PWD/tests/standalone_tests:/tests:ro" --entrypoint python3 \
  vllm-local:wave7 /tests/test_wave5_sm75_decode.py
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -e OMP_NUM_THREADS=1 -v "$PLE_NF4_PATH:/table:ro" \
  -v "$PWD/tests/standalone_tests:/tests:ro" --entrypoint python3 \
  vllm-local:wave7 /tests/test_wave7_ple.py /table --seed 750719
```

启动前，将 `GPU_DEVICES` 设为逗号分隔的双卡编号，`W4A16_MODEL_DIR` 指向准备好的权重，`DFLASH2_MODEL_DIR` 指向已挂载模型根目录下的配套草稿模型。其余模型和缓存设置沿用原有启动说明。启动脚本会替换指定名称的容器。

```bash
IMAGE=vllm-local:wave7 GPU_DEVICES="$GPU_DEVICES" \
  W4A16_MODEL_DIR="$W4A16_MODEL_DIR" DFLASH2_MODEL_DIR="$DFLASH2_MODEL_DIR" \
  PLE_NF4_PATH="$PLE_NF4_PATH" Q4BMS_KV=1 INDEXER_FP8=1 \
  SM75_GDN_DECODE_FUSE=1 SM75_MOE_ROUTER_FUSE=1 SM75_HC_FUSE=1 \
  SM75_DFLASH2_OPT=1 SM75_PLE_AUX_STREAM=1 SM75_PLE_READAHEAD=1 \
  bash tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh
```

前四个 SM75 开关分别在形状匹配时启用 GDN、MoE、超连接和 DFlash2 选择器优化。后两个开关启用 PLE 辅助流和页预读。Wave 7 在行号到达 CPU 后、原生取行前提示系统预读对应页面，沿用最多 512 个 NF4 行号的小批量分支。大批量取行保持原样。单测预读收益时，保持镜像不变，仅将 `SM75_PLE_READAHEAD` 改为 `0`。恢复标准版本时，改回原镜像并取消这六个开关。

## 双卡 SM75 的 Wave 8 试验镜像

按上节准备 Wave 7 镜像后，从仓库根目录构建。Wave 8 编译 GDN 预取、超连接解码和预填扩展，复用 Wave 7 镜像中已有的 CUTLASS 头文件。对照原版 Wave 7 时请使用提交 `0c705f8794` 构建。当前分支也优化了 Wave 7 共用的解码源码，重新构建该镜像会包含这项修改。

```bash
docker build -f docker/sm75/qwen4/wave8/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave7 -t vllm-local:wave8 .
```

沿用 Wave 7 的启动命令，将镜像改为 `IMAGE=vllm-local:wave8`，另加 `SM75_HC_SP=1` 可启用 DFlash2 下的双卡分摊。冷测使用独立 SSD 缓存目录，保持 1M 上限、4,096 批次上限、NF4 PLE 和草稿模型一致。回退时选择原镜像并取消 `SM75_HC_SP`。

- 在 SM75 上，每卡 8 个查询头、16 个值头的对齐 FP16 D128 输入走新的 GDN 预取。每个线程更新两列并预读下一个 token。其余形状沿用原分派。
- `SM75_HC_FUSE=1` 启用超连接解码优化。在保留原始 FP8 权重的 4,032 行或 2,016 行计算中，融合上投影与门控，使用 FP32 累加。预填解包后重排权重，在进入门控前保持原有 FP16 舍入。
- `SM75_HC_SP=1` 传递 `--enable-hc-sp`。本次新增支持的组合为 Qwen4 MoE、compressed-tensors、TP2、PP1、4 × 2,048 且秩为 256 的超连接、DFlash2 注意力混合特征，关闭 MoE 序列并行。仅在完整的 4,032 行计算中分摊超连接，PLE 和草稿特征采集前聚合。其他步骤含解码验证恢复全规约。开启分摊时继续拒绝均值特征源。

独立测试需要一张空闲 SM75 卡。原版和候选版 GDN 扩展必须使用不同路径。HTTP 测试访问启用分摊的隔离服务，覆盖长短混跑。将 `TEST_URL` 设为服务根地址。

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

### v33 DPO 冷测

两张 22 GB RTX 2080 Ti 通过 NVLink 连接，TP2，单卡功耗上限 280 W，散热设置相同。Qwen4-35B-A3B v33 DPO 使用 W4A16 专家、W8A16 稠密层、NF4 PLE、Q4-BMS KV、FP8 索引、DFlash2-Agent 每轮七个贪心草稿，未启用 MTP，关闭思考，温度为零。上下文上限 1,048,576。Wave 8 启用超连接分摊。两版镜像先后运行，每版内每种长度各四道合成日志题，按 AB/BA/BA/AB 顺序交错切换原 QSA 和 #5。#5 为单独改动（`5873ac5c77`，暂存上限 28,224 token），本镜像未包含。

| 版本 | 34k tok/s | 首字秒数 | 变化 | 113k tok/s | 首字秒数 | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| Wave 7 | 6,265 | 5.442 | — | 5,986 | 18.926 | — |
| Wave 7 + #5 | 6,613 | 5.156 | +5.55% | 6,135 | 18.463 | +2.44% |
| Wave 8 | 7,098 | 4.803 | +13.31% | 6,780 | 16.713 | +13.26% |
| Wave 8 + #5 | 7,555 | 4.513 | +20.59% | 6,981 | 16.224 | +16.45% |

表中为串行 HTTP 流式请求的中位数。每条请求使用独立缓存盐，缓存命中为零，请求前后 PLE 均完全驻留。预填以输入 token 数除以首段非空内容等待时间估算，变化取逐题相对 Wave 7 吞吐增幅的中位数。各题要求找出三个标记，113k 另要求编写 Python 提取函数。32 条回答均按序找回标记。

短题解码按输出 token 数减一除以首末段内容的时间差估算。中文中位数为 132.3 → 132.3 tok/s（每版 12 条），Python 为 402.2 → 397.4（每版四条）。生成内容有差异，这组样本不足以证明解码提速或模型质量等价。

### 选择草稿长度

启动后端前可将 `DFLASH2_DRAFT_TOKENS` 设为 3、5 或 7，默认保留 7。另用同配置 Wave 8 镜像、原 QSA 和超连接分摊独立复测，去掉了 QSA 切换脚本。每档六道中文和两道 Python 题各测两次，另测两条冷日志。表中均为 tok/s 中位数。

| 草稿数 | 中文解码 | Python 解码 | 34k 预填 |
|---|---:|---:|---:|
| 3 | 144.4 | 289.9 | 7,206 |
| 5 | 138.9 | 366.6 | 7,204 |
| 7 | 135.4 | 398.6 | 7,190 |

三草稿有利于中文，代价是代码生成变慢。三草稿且 `SM75_HC_SP=1`、`Q4BMS_KV=1`、`INDEXER_FP8=1` 时，启动脚本传递 `--block-size 4032` 来匹配分摊内核。自动选择的 3,840 行错过了该路径，同两题为 6,506 tok/s。显式 4,032 行也通过了长短混跑，重复 35,874 token 的请求命中 32,256 token。仅七草稿实测了接近百万的单条输入，实际 999,897 token，零缓存命中，三个标记均以准确 JSON 返回。对比不同配置时请分开 SSD 缓存目录。

## Wave 9 可选 QSA 预填内核

由上文的 Wave 8 镜像构建。下列命令使用当前分支的构建链，包含 #5 的 Q4-BMS 暂存路径。独立测试需一张空闲的 SM75 卡。

```bash
docker build --network=none -f docker/sm75/qwen4/wave9/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave8 -t vllm-local:wave9 .
docker run --rm --network none --gpus "device=$TEST_GPU" \
  -v "$PWD/tests/standalone_tests:/tests:ro" --entrypoint python3 \
  vllm-local:wave9 /tests/test_sm75_qsa_index_logits.py
```

沿用 Wave 8 的启动参数，改用 `IMAGE=vllm-local:wave9`。保留 `SM75_HC_SP=1`、七个草稿、独立 SSD 目录和原有 32 MiB 索引预算。换回原镜像即可回退。未改默认构建、启动器、模型或推理 API。

新内核把索引打分的矩阵乘、FP16 舍入、ReLU、四头 FP32 求和合并，跳过将四个头的中间结果写回显存的步骤。复用原有分页读取、Top-K 和跨卡索引交换。融合路径只在 SM75 Qwen4、TP2、完整 4,032 行、4 × 128 索引头、压缩比 4、32 MiB 预算及对齐的连续 FP16 输入上启用。每卡 2,016 行，从第 3 片开始，压缩键数为 1,008 的整数倍，范围 3,024 至 262,080。原版 cuBLAS 在部分小尺寸上的舍入不同，因此前两片、尾片和未覆盖的形状保留原路径。融合后暂存只需 FP32 分数，按 32 行一组分块，最大 960 行。

### 250 W 实测

同一台双 RTX 2080 Ti 22 GiB 机器，NVLink TP2，单卡 250 W，风扇按温度调节。Qwen4-35B-A3B v33 DPO，W4A16 专家、W8A16 稠密层、NF4-g32 PLE、Q4-BMS KV、FP8 索引、DFlash2-Agent 七草稿，无 MTP，关思考，温度 0，1,048,576 token 上限。

同一 Wave 8 + #5 进程内只切换索引打分。每档四个固定日志提示，按 AB、BA、BA、AB 交替原版与融合版。逐请求独立缓存盐，零命中，PLE 全驻留。TTFT 从发送到首个非空正文，预填速度为输入 token 数除以 TTFT。表中为各版本中位数，变化按两列速度中位数之比计算。

| 输入 | 原版 tok/s | Wave 9 tok/s | 变化 | 原版 TTFT | Wave 9 TTFT |
|---|---:|---:|---:|---:|---:|
| 34K | 7,279 | 7,354 | +1.03% | 4.684 s | 4.636 s |
| 113K | 6,704 | 6,973 | +4.01% | 16.900 s | 16.252 s |

八对请求全部提速。两张卡分别用独立随机种子扫描 260 个完整片宽度，含填充的 FP32 分数逐位相同。24 份实采输入的 Top-K 入选分数均与独立排序一致。同分项的索引和顺序在原版自比时也会变化。四对 34K 返回文本相同，四对 113K 生成的 Python 文本不同。两版均正确召回全部标记，八段代码均通过生成的测试并从原始日志提取正确标记。

另用不带对照开关的 Wave 9 镜像复测，34K 和 113K 分别为 7,345 和 6,962 tok/s。长短混合请求、前缀缓存复用、工具调用与严格 JSON Schema 测试通过。999,897 token 冷请求为 5,216 tok/s，TTFT 191.68 秒。此前[同日对照](../README.zh-CN.md)用相同输入和配置运行 Wave 8 + #5，得到 3,982 tok/s 和 251.10 秒。两版各跑一次，观测差异为 +31.0%。两版均正确找回三个标记，也均因 Markdown 围栏未通过该题的裸 JSON 校验。未观察到解码提速。

## Wave 13 实验镜像

从 Wave 9 构建，单卡测试需要一张空闲的 SM75 显卡。以下两个选项互相独立，默认均关闭。

```bash
docker build --network=none -f docker/sm75/qwen4/wave13/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave9 -t vllm-local:wave13 .
for test in hc_prepack dflash2_depth; do
  docker run --rm --network none --gpus "device=$TEST_GPU" \
    -e SM75_HC_FUSE=1 -v "$PWD/tests/standalone_tests:/tests:ro" \
    --entrypoint python3 vllm-local:wave13 "/tests/test_sm75_${test}.py"
done
```

按 Wave 9 的启动步骤换用 `IMAGE=vllm-local:wave13` 和独立 SSD 缓存目录。调用 `tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh` 时设置 `MAX_NUM_SEQS=1`、`DFLASH2_DRAFT_TOKENS=7`，用环境变量传入以下开关。取消设置或切回 Wave 9 即可回退。

* `SM75_HC_PREFILL_PREPACK=1` 配合 `SM75_HC_FUSE=1`，参考 [Shale 的 FP16 投影权重复用](https://github.com/2954-ly/shale/tree/4794367988d74a29389d075eda0f5c6aa85a8fe5)，在加载时打包超连接上投影权重。每个符合条件的投影每卡多占 4 MiB，该模型共 80 个，每卡合计 320 MiB，需相应预留 KV 空间。4,032 和 2,016 行路径复用原 Wave 8 布局。解码仍读取 FP8。
* `SM75_DFLASH2_DEPTH=1` 配合 `SM75_MOE_ROUTER_FUSE=1`，将 [H-vLLM HybridSpec](https://github.com/HHD-Qixuan/H-vLLM/blob/1738137340acbbde22f33fd0d8250018a37c8781/docker/sm75/qwen4/hvllm/hybrid_spec.py) 适配到双 SM75 的 Qwen4 FP16 计算路径。使用贪心 DFlash2 和标准拒绝采样。仅温度为零、单请求 K7 完整图回放时两卡采用同一动态深度。图仍计算八行，尾部无效行复用首行的专家选择，减少需要读取的不同专家数。拒绝采样屏蔽无效提议，保留最后一个有效的目标预测。其他步骤保持完整深度。主模型词表和草稿权重不变。

深度根据 DFlash2 未缩放的 Top16 分数计算，沿用 H 的后续接纳先验 0.80。逻辑函数参数和每轮成本只针对本次实验，来自 4K 中文技术和代码题的 6,519 个计时验证步骤，其中完整深度提供了 983 个可观测的条件接纳结果。对 M 从 2 到 8 的每种固定深度，在各题上取单轮 GPU 各阶段时间之和的中位数，再平均两题的中位数，得到 12.28～13.55 毫秒。更换草稿、量化或 GPU 后收益可能变化。

### Wave 13 实测

隔离实机使用两张 22 GiB RTX 2080 Ti，NVLink 互连，每卡限功耗 250 W。主模型为 Qwen4-35B-A3B 的 v33 DPO 微调版（W4A16 专家、W8 稠密层、FP8 输出头），TP2、Q4-BMS KV、FP8 索引、NF4-g32 PLE，使用 FP16 的 DFlash2-Agent K7。贪心、温度 0、关闭思考、单请求，每次更换缓存盐，批处理上限 4,096 token。对应的 Wave 9 选项为 `SM75_HC_SP=1`、`Q4BMS_KV=1`、`INDEXER_FP8=1`。

* 同进程切换预打包，五对请求的首块正文等待时间均下降。三次 32,790 token 代码题中位数从 4.476 降至 4.418 秒。34,020 和 115,818 token 检索分别从 4.644 降至 4.593 秒、从 16.679 降至 16.546 秒。各次检索均正确返回三条标记。开启预打包后，实机原来的 `GPU_MEM_UTIL=0.77` 只容纳 1,024,128 个 KV token。隔离测试用 `GPU_MEM_UTIL=0.79` 跑 1,048,576 上限。启动时应核对实际 KV 容量。
* 另一次交错实验使用 47 组本地测试题，每组两个窗口。单独启用校准动态验证，综合解码从 145.50 升至 150.53 tok/s（+3.46%，按题组配对重采样 5,000 次，95% 区间 +1.69% 至 +5.25%）。每个窗口最多生成 64 token。每条输出减一个 token 后求和，除以首尾 token 时间差之和。每个窗口前后检查 PLE 驻留。原路径重复运行仅 17/94 条输出 ID 序列完全相同，这组测速无法证明答案质量或逐位等价。
* 按 0.79 分别启动只启用预打包的诊断实例和双开最终镜像，同样的 94 个窗口分别为 143.17 和 147.43 tok/s（+2.98%）。仅保留两次运行中两个窗口前后 PLE 均完整驻留的 39 个题组，分别为 145.56 和 149.41 tok/s（+2.64%）。运行先后和系统波动仍会影响结果。
* 固定 512 输出测速（4K 中文技术、4K 代码和 32K 代码各跑三次），Wave 9 复测、只开预打包的诊断实例和双开最终镜像分别为 232.11、245.96 和 242.67 tok/s。双开在 32K 代码题上落后于诊断实例（302.44 对 319.56 tok/s）。预打包只改变预填，不能把跨进程解码差异归因于预打包。建议用实际负载分别评估两个开关。
* 双开镜像在 0.79 下报告的 KV 容量为 1,149,267 token。冷输入 999,897 token 的档案题正确返回全部三条标记，且为裸 JSON。首块正文等待 189.49 秒（输入 5,277 tok/s，Wave 9 为 190.76 秒），各跑一次不足以证明提速。自动选择工具及模拟结果回传、严格 JSON Schema、前缀复用、温度从 0.7 切回贪心均通过。12 道不限输出长度的题均自然结束，Python 与日志提取测试通过。一篇故事的末句漏了指定词，未约束格式的 JSON 题带 Markdown 围栏。本镜像保留为实验选项。

## Wave 14 实验性解码内核

以上面的 Wave 13 镜像为基础，使用独立启动脚本
`tools/qwen4-sm75/start_qwen4_w4a16_disk_kv.sh` 和下文的 v33 参数。
新增开关默认全部关闭。有效前缀掩码、草稿词表与 Tensor Core 布局参考了
[H-vLLM opt5](https://github.com/HHD-Qixuan/H-vLLM/tree/1738137340acbbde22f33fd0d8250018a37c8781/docker/sm75/qwen4)。
主模型保留 v33 的 W4A16 和按通道缩放的 FP8 权重。

```bash
docker build --network=none -f docker/sm75/qwen4/wave14/Dockerfile \
  --build-arg BASE_IMAGE=vllm-local:wave13 -t vllm-local:wave14 .
for test in tail draft_w8 marlin dense; do
  docker run --rm --network none --gpus "device=$TEST_GPU" \
    -v "$PWD/tests/standalone_tests:/tests:ro" \
    --entrypoint python3 vllm-local:wave14 "/tests/test_sm75_${test}.py"
done
```

* `SM75_DFLASH2_TAIL=1` 在 K7 图回放时把 Wave 13 的 GPU 有效深度传给
  30 层 GDN 和 10 层 QSA，依赖 `SM75_DFLASH2_DEPTH=1` 和 Wave 13 的路由开关。
  图仍有八行，有效前缀限制递推、回滚状态写入、FP8 索引以及 Q4-BMS 分片与合并。
* `SM75_DFLASH2_W8=1` 从本地 v33 的 FP8 输出头生成独立草稿 Top16 头，
  每卡约占 145 MiB。草稿只提议 ID 0–147179 和 248044–248319，主模型仍用全词表验证。
  输出头和通道缩放需在同一 safetensors 分片内，不匹配时沿用原草稿路径。
* `SM75_MARLIN_G32=1` 整理 Top8 路由，直接从 v33 的 Marlin 布局计算两次
  有符号 INT4、组长 32 的专家投影。单开 `SM75_MARLIN_SORT=1` 只替换路由整理，
  继续用原版矩阵乘。
* `SM75_DENSE_FP8=1` 为实测形状启用 FP8 权重专用投影，使用 FP32 累加。
  主模型全词表输出头保持原路径。专家整理、专家投影和稠密投影只在匹配的 SM75
  单行或八行图捕获时触发。实测配置只捕获解码图，预填和即时执行沿用原路径。

按 Wave 9 的步骤设置显卡、空闲端口、独立容器名和磁盘缓存，以及 v33 主模型、
NF4 表和 DFlash2-Agent 的路径。在仓库根目录运行下列命令。
对照组使用 Wave 13 镜像，取消最后一行的四个内核开关。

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

### Wave 14 实测

双 RTX 2080 Ti 22 GiB，NVLink，每卡 250 W。单请求 v33 DPO，TP2，FP16，
Q4-BMS KV、FP8 索引、CPU NF4-g32 PLE、贪心 DFlash2-Agent K7，温度为零。
两版用相同的主机锁页服务，调度预算 4,096 token，上下文上限 1,048,576。
启动脚本不安装主机锁页服务。

同一进程交错测试六种配置。47 组共 94 个保留窗口，每窗口用 64 token 预算测速。
带诊断开关的 Wave 13 基线为 136.73 tok/s。单独启用尾部跳算、W8 草稿头、
主模型局部取最大值分别提升 2.19%、2.39%、0.15%，三项合开提升 4.99%。
这组保留前两项。最终镜像还包含另行测试的专家和稠密内核。

定长测速为三种输入各三次，分别是 4,119 token 中文技术写作、4,119 token 代码、
32,790 token 代码。每次忽略 EOS 生成 512 token，仅用于测速。综合解码取每次输出
减去首 token 后的总和，除以首末正文块之间的总时长。预填用输入量除以首字等待，
再取中位数。两版各预热两次后跑首轮，百万输入后再跑一轮，每次都换缓存盐。
另有 12 道自然结束题，不设输出上限。

Wave 9 复测和 H-vLLM opt5 沿用前一天同机实测。H 用公开 RadixArk NVFP4 权重、
FP8 KV、K7，上限 262,144，跨栈差值包括模型、量化与草稿策略差异。
速度单位为 tok/s。

| 镜像 | 定长综合解码 | 4K 中文解码 | 4K 代码解码 | 32K 代码解码 | 32K 预填 | 12 题总秒数 |
|---|---:|---:|---:|---:|---:|---:|
| Wave 9 上轮 | 232.11 | 161.69 | 299.95 | 293.58 | 7498.52 | — |
| Wave 13 首轮 | 228.66 | 153.71 | 294.61 | 310.57 | 7518.22 | 33.89 |
| Wave 14 首轮 | 225.82 | 161.13 | 277.2 | 288.06 | 7542.2 | 31.6 |
| Wave 13 复测 | 242.57 | 165.99 | 304.32 | 327.09 | 7430.03 | 32.865 |
| Wave 14 复测 | 269.0 | 186.68 | 336.27 | 354.4 | 7434.98 | 29.374 |
| H-vLLM opt5 上轮 | 369.48 | 297.32 | 416.34 | 424.79 | 5841.64 | 34.819 |

合计每版两轮共 18 次定长请求，Wave 13 到 Wave 14 为 235.41 → 245.53 tok/s (+4.30%)，首轮回退 1.24%。
独立镜像各重放 94 个窗口，结果为 146.20 → 162.95 tok/s (+11.45%, 95% CI +9.06% … +14.12%)。其中 84 个窗口解码更快。区间按 47 个完整题组重采样 5,000 次，
无法排除不同进程之间的系统负载变化。每版各跑一次 999,897 token 冷输入，
Wave 13 为 190.37 s / 5252.46 tok/s，Wave 14 为 189.77 s / 5,268.95 tok/s。
两版都取回三个标记。综合解码速度仍然是 H-vLLM 领先。

Wave 14 通过了严格 JSON Schema、工具调用及结果回传、前缀复用和从采样切回贪心测试。
两轮自然结束题中，普通 JSON 回答都加了 Markdown 围栏。生成的 Python 通过了自带测试，
但拓扑排序采用字典序，在额外检查中未按输入顺序处理并列节点。新投影会改变累加顺序，
W8 草稿头也会改变提议，不能假定逐 token 等价，不建议仅凭峰值切换实验镜像。

## 可选的 NF4 PLE 宿主机内存管理

使用 Qwen4 Docker 启动脚本、宿主机 IPC 和绝对路径 `PLE_NF4_PATH` 时，可在 Linux 宿主机运行[观察器](../tools/qwen4-sm75/ple_memory.py)。它需要访问 Docker、宿主进程映射和文件描述符，并能写入 `/run` 和引擎的共享文件。每个容器名只运行一个观察器。启动脚本不会自动安装此服务。

启动脚本设置 `PLE_NF4_WARMUP=1` 时，观察器在 API 就绪后通知 Linux 回收无人使用的主模型和草稿模型权重页，再尝试锁定 NF4 表。请为按页向上取整的整张表和其他服务的工作集预留内存，启用前先在负载下核实余量。可用内存扣除内核高水位后不足时，观察器会推迟锁页。启动脚本设为 `PLE_NF4_WARMUP=0` 时只保留共享文件清理。

下面是 systemd 宿主机的示例。请使用实际部署的容器名和表文件路径，并用 `QWEN4_PLE_CHECK_SECONDS` 指定复查驻留页的间隔。实测 Wave 9 主机采用 5 秒。该间隔不影响推理时限或文件清理。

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

在观察器的 `/proc/<pid>/smaps` 里检查表映射的 `Rss` 是否达到按页取整后的大小。执行 `sudo systemctl stop "ple-$CONTAINER_NAME"` 停止临时单元即可释放它持有的锁。

观察器只记录在创建中转文件或启动就绪时从引擎映射中看到的卸载文件和 Python IPC 文件。容器退出后，只有设备号和 inode 仍匹配、且全机没有进程打开或映射该文件时才删除。占用中的记录暂存于 `/run`，下次容器启动、退出或观察器重启时重试。观察器重启不会清理当前在服实例的文件。未观察到的文件和 NVMe KV 缓存都不在清理范围内。无需全局清缓存。

在 Linux 上运行 `python3 tests/standalone_tests/test_ple_memory.py` 检查锁页和清理行为。

### 可选的 Wave 9 宿主机预热镜像

```bash
docker build -t vllm-local:wave9-host \
  --build-arg BASE_IMAGE=vllm-local:wave9 docker/sm75/qwen4/host-memory
```

运行上述观察器，在原 NF4 启动命令前设置 `IMAGE=vllm-local:wave9-host PLE_NF4_WARMUP=host`。启用后，Worker 会跳过启动时的整表读取。流式加载 safetensors 时，每个进程读完下一片后才通知 Linux 回收上一片，跳过 FP8 PLE 文件。该 glibc 镜像还会在每个进程完成启动垃圾回收后归还一次闲置堆页。API 就绪时 PLE 可能尚未完全驻留，测冷预填前请核实锁页。若没有运行观察器，该模式会跳过提前读取，按需调入表页。恢复原镜像和 `PLE_NF4_WARMUP=1` 即可撤销加载改动。

## v35 DFlash2 路线可选的 vLLM 0.35.0 移植

独立镜像以官方 vLLM 0.35.0 为底，沿用 vLLM 2080 Ti Definitive Edition（github.com/weicj）的 SM75 工作，使用新镜像内的 PyTorch 和 Python 重编译五个 CUDA 扩展。补丁适配 Qwen4 权重、消息渲染、解析器、注意力混合输入采集、宿主机 NF4 PLE 取行、FP8 索引、Q4-BMS 和 SM75 DFlash2 内核。长文草稿按可见窗口分配计算块，参考 [#291](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/291) 适配 0.35.0。保留原启动器默认值和公共镜像。

在仓库根目录运行。给 `TEST_GPU` 指定一张空闲 SM75 卡，给 `GPU_DEVICES` 指定两个逗号分隔的卡号。脚本会移除同名容器，请使用新的 `CONTAINER_NAME`，并按上节为同名容器启用锁页观察器。`W4A16_MODEL_DIR` 是宿主机的 v35 主模型目录。配套 v35 草稿和 NF4 表使用容器内 `/mnt/docker/models` 下的路径。每组主模型和草稿都要使用单独的 `KV_FORMAT_SUBDIR`。启动器会为磁盘 KV 子目录追加 `-vllm035`，隔离编译缓存，保留 v35 在服图片尺寸限制，并移除新版已取消的 Mamba 缓存模式参数。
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

## Wave 16 实验性 v35 解码优化

在仓库根目录用上节的 0.35.0 镜像构建。导出下列环境变量后，在同一终端运行上节的启动示例。
测试时请使用新容器名和独立的磁盘 KV 子目录。启动器默认值不变。

```bash
docker build --network=none -f docker/sm75/qwen4/wave16/Dockerfile -t vllm-local:qwen4-w16 .
export IMAGE=vllm-local:qwen4-w16
export SM75_DFLASH2_DEPTH=1 SM75_DFLASH2_TAIL=1 SM75_DFLASH2_W8=1
export SM75_MARLIN_G32=1 SM75_DENSE_FP8=1
```

这组开关把 Wave 13/14 的内核移植到 vLLM 0.35.0，保留四个请求槽位。
动态深度仅用于同一条单请求、无填充的 K7 图回放，要求贪心采样且不含预填或结构化输出。
草稿分数按批次行读取，温度按请求槽位读取。其余步骤恢复完整八行。
两张卡同步有效深度，主模型验证器会拒绝跳算行。
W8 仅在草稿投影为 7 × 2,048 的 FP16 矩阵时使用已有的 147,456 个候选词，
其他形状沿用原投影。主模型保留完整词表。数值差异仍可能让贪心生成的文本发生变化。

在镜像内用一张空闲 SM75 卡运行 `tests/standalone_tests/test_sm75_multislot.py`，
可检查单请求落在槽位 3、槽位复用、填充、混合批次、采样和结构化输出的深度切换。

### Wave 16 实测

双 RTX 2080 Ti 22 GiB，NVLink，每卡 250 W。两版都用 vLLM 0.35.0、
小土豆子 Qwen4 v35 W4A16 和 FP8 稠密权重、FP16 计算、TP2、Q4-BMS KV、
FP8 索引、锁页的 NF4-g32 PLE 表、磁盘 KV 和 v35 DFlash2 K7，关闭 MTP。
本轮先跑原版 v35，再用隔离的 Wave 16 镜像启用以上五个开关。两边调度预算均为
4,096 token，四个槽位，上下文上限 1,048,576。

每版串行发送相同的 31 条合成流式对话请求，温度为零，关闭思考，逐条更换缓存盐。
全部请求的缓存命中 token 数都是零。剔除一次预热。解码速度按每条生成数减一后求和，
除以各条首末非空内容之间的耗时总和。前四组自然结束，后三组仅为测速忽略 EOS，
固定生成 512 个 token。

| 解码任务 | 请求数 | 原版 tok/s | Wave 16 tok/s | 变化 |
|---|---:|---:|---:|---:|
| 中文对话、解释和续写 | 12 | 139.73 | 155.92 | +11.58% |
| Python LRU 缓存及拓扑排序 | 3 | 401.36 | 424.53 | +5.77% |
| JSON 数组 | 2 | 541.90 | 588.70 | +8.64% |
| 中文原文复述 | 1 | 557.01 | 581.32 | +4.37% |
| 中文设计评审，输入 4,119 | 3 | 173.29 | 182.64 | +5.39% |
| Python 评审，输入 4,119 | 3 | 294.92 | 312.21 | +5.86% |
| Python 评审，输入 32,790 | 3 | 294.07 | 319.23 | +8.55% |
| 定长合计 | 9 | 238.82 | 254.00 | +6.36% |

九组定长对照中八组提速。自然中文草稿接受率（接受数 / 提案数）为 13.06% → 12.88%，
计入主模型 token 后每步产出 1.914 → 1.901。用解码总耗时除以投机步数，
每步从 13.63 降至 12.11 毫秒。提速主要来自每步耗时下降。自然中文输出长度有变化，
共生成 3,032 → 3,230 个 token。

其余三次请求按输入 token 数除以首个非空内容的等待时间计算冷预填。
34,020 token 两次中位数为 7,436 → 7,405 tok/s，115,818 token 单次为
7,055 → 7,001 tok/s。每次均正确找回三个标记。31 条请求期间每秒采样，
单卡显存峰值为 20,746 → 20,826 MiB。引擎报告各槽共享的 GPU KV 容量为
2,017,293 → 1,979,100 token。样本有限，无法据此断言预填提速或整体质量不变。

Wave 16 另测通过四条不同长度请求并发、图片输入、工具调用及结果回传、
严格 JSON Schema 和采样切回贪心。一次 999,897 token 冷请求的首个非空内容
耗时 191.762 秒（5,214 tok/s），三个标记均正确，JSON 有效。
清空隔离实例的 GPU 前缀缓存后，重复的 34,020 token 请求命中 32,256 个 token，
同时观察到 13 个磁盘 KV 文件的读取事件。本次只在同一进程内验证，未复测跨重启恢复。

## Wave 17 实验性 v35 预填

基于上文的 Wave 16 镜像构建。保留 Wave 16 的五个开关，先设置下列环境变量，
再运行上文 0.35.0 的启动示例。实验使用独立容器和缓存目录，五项预填优化默认关闭。

```bash
docker build --network=none -f docker/sm75/qwen4/wave17/Dockerfile -t vllm-local:qwen4-w17 .
export IMAGE=vllm-local:qwen4-w17 SM75_PREFILL_FP16=1 SM75_HC_PREFILL_PREPACK=1
export SM75_GDN_AG_OVERLAP=1 SM75_MOE_PREFILL_INT8=1 SM75_QSA_TOPK=1
```

* `SM75_PREFILL_FP16` 为六类逐通道缩放的 FP8 投影保留 FP16 副本，
  对齐的 4,032 行输入使用 cuBLAS FP16 累加。超连接（HC）合并下投影在
  2,016 或 4,032 行时也用 FP16 累加，全局 torch 设置保持不变。
* `SM75_HC_PREFILL_PREPACK` 复用 Wave 13 在加载时完成 HC 上投影权重转换的实现，
  需保留 `SM75_HC_FUSE=1`。
* `SM75_GDN_AG_OVERLAP` 依赖已缓存的投影、TP2 和仅整块启用的 HC 序列并行。
  每卡先算本地 2,016 行投影，同时用 PyNCCL 收集另半块，再按卡的顺序写回剩余行。
* `SM75_MOE_PREFILL_INT8` 只在 4,032 行 Top8 专家的门控和上投影中，
  每 32 个激活值量化为一组。SM75 内核直接读取已有 W4 Marlin 权重并融合 SiLU，
  下投影和归约维持原路径。
* `SM75_QSA_TOPK` 在 Wave 9 的 TP2、FP8 索引、32 MiB 评分缓冲和自动选择后端的
  预填路径上选出 512 个可见块。临界分数按 FP32 精度细分，同分时可能选出不同块。
  显式指定后端时沿用原选择器。

启动脚本根据数值选项追加 `-pf16`、`-a8`、`-topk512`。自定义部署也请分开存放这些磁盘 KV。
主模型权重和 Wave 16 解码内核保持不变。预填舍入、量化和同分选择可能改变后续输出。
投影、INT8 与筛选实验参考了 [Shale](https://github.com/2954-ly/shale/tree/4794367988d74a29389d075eda0f5c6aa85a8fe5)。

### Wave 17 实测

对照组为上文的 Wave 16 隔离测试，之后在同一台双 22 GiB RTX 2080 Ti、NVLink、
每卡 250 W 的机器上实测 Wave 17 镜像，显存利用率参数均为 0.92。两组均为
vLLM 0.35.0、v35 W4A16、FP8 稠密权重、DFlash2 K7、关闭 MTP、Q4-BMS KV、
FP8 索引、锁页 NF4-g32 PLE 和磁盘 KV。按相同顺序串行发送 31 条请求，另测归档长文。
每次更换缓存盐，命中均为零。温度为零、关闭思考，在流式聊天客户端用输入 token 数除以
首个非空内容的等待时间，再取中位数。排除一次预热。归档和 115K 各只测一次。

| 输入类型 | 输入 token | 每组次数 | Wave 16 tok/s | Wave 17 tok/s | 提升 |
|---|---:|---:|---:|---:|---:|
| 中文设计评审 | 4,119 | 3 | 5,841.8 | 6,444.3 | +10.31% |
| Python 评审 | 4,119 | 3 | 5,943.6 | 6,674.1 | +12.29% |
| Python 评审 | 32,790 | 3 | 7,363.5 | 8,421.8 | +14.37% |
| 日志检索 | 34,020 | 2 | 7,405.4 | 8,421.4 | +13.72% |
| 日志检索 | 115,818 | 1 | 7,001.3 | 7,969.8 | +13.83% |
| 长文归档 | 999,897 | 1 | 5,214.2 | 6,377.4 | +22.31% |

另外单独复跑三条 32,790 token 的 Wave 16 代码题，中位数为 7,492.7 tok/s。
按这组对照计算，提升为 12.4%。两组全套测试的检索标记都正确，归档答复为有效 JSON。
归档首个可见内容耗时 191.762 → 156.787 秒，整次请求耗时 192.046 → 156.800 秒。
本次 Wave 17 的 60 个输出 token 一次发出，客户端计时包含可能的缓冲耗时，无法单独反映 GPU 计算时间。

固定长度题来自 [H-vLLM 的生成器](https://github.com/HHD-Qixuan/H-vLLM/blob/1738137340acbbde22f33fd0d8250018a37c8781/tools/bench_qwen4.py#L208-L277)。
套用聊天模板前为 4,096 或 32,768 个输入 token，仅在测吞吐时忽略 EOS 并固定输出 512 个 token。
沿用 Wave 16 的解码统计方法，九条定长输出合计 254.0 → 258.8 tok/s，12 条自然停止的中文回答
为 155.9 → 157.2 tok/s。具体输出有差异，样本量不足以证明普遍解码提速或质量等价。

各项取舍来自分项测试。使用 v35 实采输入，QKVZ 投影耗时 1.767 → 1.209 ms，
路由专家门控和上投影加 SiLU 为 2.073 → 1.436 ms，后者与 W4A16 的相对 L2 误差为 0.51%。
v35 的 28,224 键样本中，QSA 评分加筛选为 2.732 → 2.269 ms。另测双卡通信与投影重叠，
原始 Marlin 从 2.043 增至 2.303 ms，缓存 FP16 权重时从 1.647 降至 1.325 ms。
各项计时有重叠，不能直接相加。

额外投影副本每卡约占 1.65 GiB。GPU 共享 KV 容量从 1,979,100 降至 1,493,005 个 token。
四条不同长度请求可并发，单条请求上限仍为 1,048,576 个 token。四条同时跑满上限无法常驻显存。

Wave 17 通过四路并发检索、工具调用及结果回传、图片、严格 JSON、采样切回贪心和
34K 日志生成 Python 的测试。清空 GPU 前缀缓存后，在同一进程重放 34,020 token 请求，
命中 32,256 个 token，观察到 13 个磁盘 KV 文件被读取。

在空闲的 Wave 17 镜像环境中，单卡运行 `tests/standalone_tests` 下的
`test_sm75_prefill_fp16.py`、`test_sm75_moe_prefill.py`、`test_sm75_qsa_topk.py`，
再双卡运行 `test_sm75_gdn_overlap.py`。要复测冷检索，先分别预热两组隔离服务，
在仓库根目录对每组执行下列命令。去掉 `--million` 可跳过近百万 token 归档。

```bash
t=tests/standalone_tests
python3 "$t/test_sm75_wave17_prefill.py" --base-url http://127.0.0.1:8000 --million
python3 "$t/test_sm75_hc_sp.py" --base-url http://127.0.0.1:8000
```

## Wave 18 实验性 v35 预填

以 Wave 17 镜像为基础，保留 Wave 16、17 的环境变量，包括
`SM75_MOE_PREFILL_INT8=1`。执行 0.35.0 启动示例前先运行下列命令。
两组使用独立容器和缓存目录。三个新开关默认关闭，只优化 SM75 上
4,032 token 的完整预填块，解码和不满一块的请求沿用原有内核。

```bash
docker build --network=none -f docker/sm75/qwen4/wave18/Dockerfile -t vllm-local:qwen4-w18 .
export IMAGE=vllm-local:qwen4-w18 SM75_QSA_PREFILL=1
export SM75_MOE_DOWN_INT8=1 SM75_GDN_PREFILL=1
```

* `SM75_QSA_PREFILL` 保留选出的 512 组索引及原有顺序。单请求完整块的前缀
  正好占满 2 至 260 页时，按每组 4 个 token 重排 Q4-BMS 数据，在注意力
  计算中用寄存器解包。临时区按前缀长度向上取整到 2 的幂，每个位置占
  353 字节，每卡最多 353 MiB，持久化 KV 格式不变。
* `SM75_MOE_DOWN_INT8` 接在 Wave 17 的 Top8 门控和上投影后，在原工作区
  按每组 32 个值量化 SiLU 输出，按 INT8 编码拟合缩放系数并计入路由权重。
  沿用原 W4 Marlin 权重和最后的路由求和。舍入变化可能影响生成的 token。
  两项 MoE 开关同时启用时，启动脚本把磁盘 KV 路径中的 `-a8` 换成 `-a8-down8`。
* `SM75_GDN_PREFILL` 为门控增量规则预读三个时间步，用 16 个线程做归约，
  原地更新 FP32 状态并输出 FP16。

### Wave 18 实测

保持 QSA 不变，在同一进程里按正序、逆序各跑一次相同的 34,020 token 检索题。
每次使用独立的缓存盐。Wave 17、单开新下投影、单开 GDN、两者同时开启的
中位吞吐依次为 8,452、8,694、8,563、8,819 tok/s，八次都答对三处标记。

用 v35 实采输入，门控和上投影、SiLU、下投影、路由求和的合计耗时中位数
在第 0 层从 3.219 降至 2.615 ms，第 19 层从 2.886 降至 2.364 ms，
各测 24 对。相对 Wave 17 的 L2 误差分别为 0.785% 和 0.904%。
GDN 三组输入各测 40 对，耗时降低 18.6% 至 18.8%，输出与最终状态逐位一致。
QSA 最终内核每组交错回放 9 次，输出逐元素一致。计入重排后，24,192 个键的
耗时中位数从 7.40 降至 7.03 ms，104,832 个键从 13.62 降至 9.17 ms。
热机期间绝对耗时有波动。另试过调整所选组的次序，因改变输出而放弃。

完整对照复用上节的 Wave 17 隔离测试，再在同一台双 22 GiB RTX 2080 Ti
NVLink 主机上测 Wave 18，每卡 250 W。两组均为 vLLM 0.35.0、v35 W4A16
配 FP8 稠密权重、TP2、DFlash2 K7、关闭 MTP、Q4-BMS KV、FP8 索引、
锁页的 NF4-g32 PLE 和磁盘 KV。GPU 共享 KV 容量均为 1,493,005 个 token。
两组客户端、题目和顺序完全相同。31 条串行流式请求中去掉一次预热，另外
单测归档。所有请求命中缓存均为零。关闭思考、温度为零，逐条计算输入 token
数除以首个非空正文等待秒数，再取中位数。

| 任务 | 输入 token | 每组次数 | Wave 17 tok/s | Wave 18 tok/s | 变化 |
|---|---:|---:|---:|---:|---:|
| 中文方案评审 | 4,119 | 3 | 6,444.3 | 6,874.0 | +6.67% |
| Python 代码审查 | 4,119 | 3 | 6,674.1 | 6,892.8 | +3.28% |
| Python 代码审查 | 32,790 | 3 | 8,421.8 | 8,852.2 | +5.11% |
| 日志检索 | 34,020 | 2 | 8,421.4 | 8,841.7 | +4.99% |
| 日志检索 | 115,818 | 1 | 7,969.8 | 8,780.2 | +10.17% |
| 长篇归档 | 999,897 | 1 | 6,377.4 | 6,987.9 | +9.57% |

检索标记全部正确，含归档 JSON。归档题输出 60 个 token，Wave 17 用一次正文
事件返回，Wave 18 分 18 次返回。首个正文从 156.787 秒提前到 143.091 秒，
请求总耗时从 156.800 秒降至 143.387 秒。两项都包含客户端缓冲时间。
归档和 115,818 token 的结果均为单次观测。

Wave 18 首版随页数逐次增加 QSA 临时区大小，归档题在 144.981 秒内完成，
但 PyTorch 回收显存期间每卡记录了 24 次分配失败。按 2 的幂分档后，
此类告警为零。归档期间每秒采样，两张卡各自的最低可用显存均为
Wave 17 的 1,084 MiB、首版的 6 MiB、最终版的 468 MiB。

额外复测的 Wave 17 在三道 32,790 token 题上中位数为 8,508.7 tok/s，
以此计算 Wave 18 提升 4.0%。Wave 18 三次分别为 8,900、8,852 和
8,834 tok/s。短输入波动更大，首道中文题用时 0.646 秒，Wave 17 为 0.666 秒。

按 Wave 16 解码口径，九条定长响应从 258.8 变为 266.9 tok/s，
十二条自然中文从 157.2 变为 160.3 tok/s，三条自然 Python 回答从 444.8
变为 439.3 tok/s。调整临时区分配前，Wave 18 同组定长解码为 257.4 tok/s。
九条定长输出均与 Wave 17 有差异。生成的两份 LRU 缓存代码各通过 200 步对照，
拓扑排序通过 1,536 个四节点用例和一个环检测。这些测试不足以证明整体质量相当
或解码稳定提速。

另对 115,818 token 检索采集 CUDA 记录，两张卡均命中三项优化。只合计
QSA 注意力与数据重排内核的耗时，按块取平均。第 2 至 7 块，卡 0 从
70.0 增至 74.5 ms，卡 1 从 75.0 增至 81.0 ms。第 20 至 27 块则分别从
110.8 降至 76.8 ms、从 120.0 降至 83.2 ms。前几块略有开销，长前缀受益更多。

四条不同长度的检索请求可并发完成。工具调用与结果回传、图片识别、严格 JSON
和基于 34K 日志生成的 Python 代码均通过测试。清空 GPU 前缀缓存后重放
34,020 token 请求，命中 32,256 个 token，观察到读取 13 个磁盘 KV 文件。
单条请求上限仍是 1,048,576 个 token，四条同时跑满会超过共享 KV 容量。

在 Wave 18 镜像内，从仓库根目录用一张空闲 GPU 运行下列脚本。再分别
对两套隔离服务执行上节 Wave 17 的 HTTP 测试，加上 `--million` 复测归档。
保持 v35 权重、草稿、PLE 驻留和缓存设置一致。

```bash
t=tests/standalone_tests
python3 "$t/test_sm75_qsa_prefill.py"
python3 "$t/test_sm75_moe_down.py"
python3 "$t/test_sm75_gdn_prefill.py"
```

## Wave 19 的 v35 实验性解码优化

沿用上面的 Wave 18 配置和开关。此次实验先由主机上的锁页服务锁定整个
10.73 GiB NF4-g32 PLE 文件。请先核对驻留情况，镜像本身不会锁页或检测
冷文件。表仍可能被系统换出时，建议保留原预读设置。

```bash
docker build --network=none -f docker/sm75/qwen4/wave19/Dockerfile -t vllm-local:qwen4-w19a .
export IMAGE=vllm-local:qwen4-w19a SM75_HC_FUSE=1
export SM75_PLE_AUX_STREAM=1 SM75_PLE_READAHEAD=0 SM75_PLE_ASYNC=1
```

**复用 0.35.0 启动命令时，务必把命令行内的 `SM75_PLE_READAHEAD=1`
改为 `SM75_PLE_READAHEAD=0`。** 命令行内的赋值会覆盖已导出的环境变量。
首次符合条件的解码后，核对日志中是否出现
`SM75 stream-ordered NF4 PLE gather active`。

* 启用 `SM75_PLE_ASYNC=1` 后，单个 SM75 NF4 嵌入模块使用锁页中转区时，
  可在模型流上依次安排八行 ID 回传、CPU 取行和数据回拷。主机无须等待 ID
  到达就能提交后续验证。回调只读表并填充中转区。其他行数、捕获 CUDA 图、
  关闭辅助流或启用预读时沿用原路径。新开关默认关闭。
* Wave 19 镜像中的融合超连接下投影对连续八行、宽度 8,192、秩 256 的输入
  使用专用核。调整中间和的存储布局，保持加法顺序。其他形状沿用 Wave 18
  内核。切回 Wave 18 镜像和原开关可恢复这两处行为。

### 实测结果

开启锁页服务后关闭逐行预读，温度为零时每轮投机验证的流式解码耗时从 13.021 降到
12.663 ms，温度为 0.7 时从 13.444 降到 13.063 ms。单独关闭预读后再加入
异步取行原型，零温下从 12.793 降到 12.278 ms。三组分别做正反顺序对照，
每种设置各有 8、6、8 个请求。超连接下投影做了 10 对交错计时，81 次调用
的 CUDA 耗时中位数从 0.862 降到 0.808 ms。这项只计内核时间。

整机对照先测 Wave 18，再测 Wave 19。两次都新建容器，磁盘缓存相互独立。
两张 22 GiB RTX 2080 Ti 每张 250 W，NVLink TP2，vLLM 0.35.0，v35 W4A16
配 FP8 稠密权重，v35 DFlash2 K7，关闭 MTP，Q4-BMS KV、FP8 索引、PLE
锁页，四个槽位共享 1,493,005 个 GPU KV token。每版预热两次后串行发送
同样的 38 个流式请求。关闭思考，每次使用独立的缓存盐，缓存命中均为零。
解码速度按每条输出扣除一个 token 后的总数除以首末非空内容间的总时长。
同一时长除以投机总轮数得到每轮毫秒数。输出长度和文本会变化，重复运行
基线也有差异。

[Shale 的 LRU + TTL 示例](https://github.com/2954-ly/shale/blob/4794367988d74a29389d075eda0f5c6aa85a8fe5/BENCHMARK_REPRO_GUIDE.md#L103-L123)
使用一条用户消息，温度 0.7、top-p 0.9、top-k 20、存在惩罚 0.4，种子依次为
18、19、20。这里测的是 v35 在公开单题上的速度，Shale 综合分使用的题集
不同。12 道混合题包含六道中文、两道 Python、JSON、计数和两道日志题。
采样组沿用上述设置，关闭 top-k，种子为 18。只有沿用 Wave 17 的九道定长
吞吐题忽略 EOS，强制输出 512 个 token。

| 任务与温度 | 题次 | Wave 18 tok/s | Wave 19 tok/s | 变化 | 每轮 ms 18 → 19 |
|---|---:|---:|---:|---:|---:|
| LRU + TTL，0.7 | 3 | 356.56 | 370.42 | +3.89% | 14.06 → 13.52 |
| 混合，0 | 12 | 238.67 | 253.77 | +6.33% | 12.39 → 11.70 |
| ↳ 中文，0 | 6 | 164.88 | 178.26 | +8.11% | 12.03 → 11.38 |
| ↳ Python，0 | 2 | 398.92 | 428.99 | +7.54% | 13.14 → 12.18 |
| 混合，0.7 | 12 | 232.01 | 242.01 | +4.31% | 13.20 → 12.54 |
| ↳ 中文，0.7 | 6 | 155.06 | 161.42 | +4.10% | 12.99 → 12.36 |
| ↳ Python，0.7 | 2 | 362.20 | 399.94 | +10.42% | 13.32 → 12.68 |
| 定长，0 | 9 | 257.10 | 279.50 | +8.71% | 13.59 → 12.80 |

LRU 按种子的解码速度依次为 344.60 / 350.40 / 375.29 → 384.75 / 364.16 /
361.62 tok/s。包含预填的合计端到端吞吐从 351.57 升到 364.42 tok/s。
每轮产出从 5.014 变为 5.007 个 token。按此产出，稳定达到 400 tok/s 需将
每轮耗时压到约 12.52 ms。该题三次均未到 400。六份实现代码都能编译，
两版各有一份生成的测试代码因类名包含空格而语法出错。速度与编译结果
无法证明整体回答质量。

两版的主机服务均记录了锁页成功和后续重新调页。Wave 19 有两道定长题
交界处的驻留读数距全量差 7.9 MiB。表中保留全部九题，双方同时去掉这两
题后为 241.79 → 266.12 tok/s。34,020 和 115,818 个输入 token 的冷检索
都返回了正确的全部标记。按输入 token 数除以首段非空内容前的等待时间，
分别为 8,719 → 8,732 和 8,689 → 8,678 tok/s，两个长度各测一次。

单独复测上述两道定长题，请求前后文件均全量驻留。Wave 19 两题合计解码从
首次的 339.21 变为复测的 347.61 tok/s，表格未计入复测。

Wave 19 镜像通过四路并发检索、工具调用及结果回填、图片识别和严格 JSON
测试。另测 999,897 个 token 的冷归档，三个标记全部正确，146.26 秒完成，
首段内容耗时 145.99 秒。重置 GPU 前缀缓存后，34,020 个 token 的请求命中
32,256 个缓存 token，并读取了 13 个磁盘 KV 文件。单请求上限仍为
1,048,576 个 token。

### 未纳入镜像的实验

* 用 4K 代码和中文题逐档验证一到七个草稿 token，按 v35 重拟合验证成本和
  置信度。温度 0.7 的六题配对实验中，每轮耗时从 12.924 降到 12.448 ms，
  每轮产出也从 3.621 降到 3.454 个 token，解码从 280.1 降到 277.5 tok/s。
  两个种子的 LRU 题从 368.4 升到 377.1。换用概率草稿加拒绝采样后，同两组
  分别为 261.8 和 361.3 tok/s。这批独立实验使用异步取行原型。最终镜像
  保留原验证、采样和草稿策略。
* 六道留出中文题共 1,253 个位置。在相同隐藏状态下，主模型贪心首选落入
  草稿前 16 名的次数，W8 输出头为 989，全量输出头为 993。现有选择器将
  W8 首选命中从 572 提到 596。另用六道合成题拟合的五版轻量重排在留出题
  上回放命中 595–599 次，尚无证据表明可以加速解码。

在一张空闲 SM75 卡上进入镜像，运行 `python3 tests/standalone_tests/test_sm75_wave19.py`，
比较 CUDA 图回放时两条内核路径的输出，以及连续取行和回退时的字节结果。

## Wave 20 实验版 · v35 验证与草稿加速

沿用上面的 Wave 19 栈和开关，保留 v35 权重、DFlash2 贪心草稿 7 步、
标准拒绝采样、MTP 关闭、Q4-BMS KV、FP8 索引器、PLE 锁页和四路并发。
将 `TEST_GPU` 设为空闲 SM75 卡的编号，在启动服务前跑完检查。新装环境要复用启动器的
Triton 缓存目录，避免首次编译拖慢用户请求。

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

用上面的 Wave 19 命令启动，替换行内镜像名，另开空的磁盘 KV 目录。
两个新增开关默认关闭。回滚时取消这两个开关，换回旧镜像和原缓存目录。

* 镜像更新 Wave 14 已有的 SM75 路径。Q4-BMS split-K 每次收集 128 个
  地址，同时读取 K 和 V，按字节查表得到两个 NF4 值。K7 GDN 提前读取
  递归状态。四种 FP8 投影缩小每个线程块的列宽，单 warp INT4 专家
  下投影直接写出加权结果。
* SM75 上八行、词表大小 248,320 的 top-k 和 top-p 联合采样可以并行扫描词表。
  阈值搜索仍按原词表顺序读取候选。需要在同分项中截断时，沿用原有去重路径。
  批内存在只需 top-p 的行时跳过新路径。
* `SM75_DFLASH2_W8_PROJ=1` 依赖 `SM75_DFLASH2_W8=1`。每卡为草稿侧
  31 个 FP16 投影增加逐输出通道 INT8 副本，供八行 CUDA 图捕获使用。
  日志应出现 `W8A16 staged 31 local draft projections`。其他行数及
  eager 执行仍用 FP16。每卡额外占用 142.75 MiB，双卡共享 GPU KV 容量
  从 1,493,005 降至 1,447,868 token。单请求上限仍为 1,048,576。
  不改写模型文件。
* `SM75_DFLASH2_DEPTH_V35=1` 依赖 Wave 19 的动态深度和路由开关。
  单请求 K7 满图回放时，包括随机采样在内，比较七种草稿前缀的预期吞吐。
  用首选草稿分数的对数几率、与第二名的分差以及当前位置，逻辑回归拟合
  条件接受率。预计产出包含一个目标模型补词。成本表取自 Wave 19 的 4K 代码和
  中文逐深度扫描，按题取每步中位耗时再平均。前缀截止处始终使用完整验证的
  目标行。提议与随机数消耗顺序可能改变同一种子的输出，目标词表、采样参数
  和标准拒绝规则保持不变。

### 分项实测

在 RTX 2080 Ti 上以合成输入回放 CUDA 图。单位为微秒，各行工作量不同，
不能把节省时间直接相加推算整机收益。

| 操作 | 对照 | 候选 |
|---|---:|---:|
| QSA 切分与合并，8 行，可见 2,048 token | 65.34 | 49.27 |
| 同上，可见 1,048,576 token，稀疏选择 | 59.72 | 41.70 |
| GDN，FP32 状态，单卡各深度等权配对 | 19.20 | 18.69 |
| INT4 专家下投影，七种路由等权配对 | 22.78 | 21.68 |
| 150 次 FP8 投影，中位数 | 1,643.12 | 1,611.57 |
| 联合采样原型，正态随机分数 | 334.43 | 118.78 |
| 31 次草稿投影，FP16 对比 W8A16 | 649.42 | 346.44 |

用十道合成题的 4,919 步、17,176 个实际到达的草稿位置做校准，另十道题
有 8,287 个验证位置。在固定轨迹上，12 种重排每 1,000 个位置最多增加 2.2 次
预期命中。种子 18、19 的真实 LRU 生成中，前瞻重排将每步产出从 5.276
降到 5.051，因而保留原选择器。

在同一 W8A16 试验进程内交替关闭、开启新深度策略，七道混合题在温度 0.7
时从 235.55 提到 249.13 tok/s。LRU 种子 24–26 从 380.41 降到 366.96。
每步从 13.13 缩短到 12.95 毫秒，但产出从 5.00 降到 4.75。该开关仍属实验。
更早的一轮原型首次编译新采样核时，首个 LRU 请求首字等待 7.21 秒、解码
238.01 tok/s，预热后三次复跑合计 374.27。这两轮试验均与下表分开。

### 同题对照 Wave 19 和 Wave 20

先重测 Wave 19，再测打开两个新开关的 Wave 20。两次用独立容器和各自的磁盘 KV
目录。硬件、模型、精度和流式测法沿用上面的 Wave 19，每卡限 250 W。每个请求
前后采样时 PLE 文件都完整驻留。每版预热两次后串行测 41 个请求，关闭思考，
逐请求使用新盐，缓存命中均为零。解码速度用各条输出 token 数减一后合计，除以
首末非空内容之间的总时间。每步耗时用同一段时间除以投机步数。

LRU + TTL 使用上方链接中的 Shale 公开题，温度 0.7、top-p 0.9、top-k 20、
存在惩罚 0.4。种子 21–23 留到最终对照。混合题和定长题沿用 Wave 19 的题目
和设置，只有定长题强制输出 512 token。缩进项是子集。本轮测的是 v35，
没有在这两张卡上运行 Shale 引擎。

| 任务、温度 | 请求数 | Wave 19 tok/s | Wave 20 tok/s | 变化 | 毫秒/步 19 → 20 |
|---|---:|---:|---:|---:|---:|
| LRU 18–23，0.7 | 6 | 371.79 | 391.55 | +5.32% | 13.45 → 13.04 |
| ↳ 18–20 | 3 | 382.82 | 396.81 | +3.65% | 13.53 → 13.09 |
| ↳ 21–23 | 3 | 360.60 | 385.11 | +6.80% | 13.37 → 12.97 |
| 混合，0 | 12 | 244.64 | 255.78 | +4.55% | 11.73 → 11.71 |
| ↳ 中文，0 | 6 | 169.25 | 181.28 | +7.11% | 11.46 → 11.41 |
| ↳ Python，0 | 2 | 402.80 | 397.83 | -1.23% | 12.29 → 12.41 |
| 混合，0.7 | 12 | 246.00 | 254.10 | +3.29% | 12.54 → 11.95 |
| ↳ 中文，0.7 | 6 | 171.44 | 172.09 | +0.38% | 12.40 → 11.68 |
| ↳ Python，0.7 | 2 | 375.82 | 379.77 | +1.05% | 12.74 → 12.32 |
| 定长，0 | 9 | 281.33 | 280.22 | -0.40% | 12.70 → 12.45 |

按种子顺序，LRU 解码从 392.56 / 388.42 / 367.11 / 351.66 / 369.63 /
362.14 提高到 399.37 / 395.90 / 395.40 / 380.47 / 391.74 / 381.66 tok/s。
六次都更快，均未达到 400。每步产出从 4.999 提到 5.104，首个草稿接受率从
84.96% 提到 86.31%，连续接受七个的步数占比从 35.15% 提到 36.29%。
以实测 13.036 毫秒/步计算，合计达到 400 需要每步产出 5.214 个 token。
产出不变则要降至 12.760 毫秒。种子 21 每步最短（12.801 毫秒），产出也最少
（4.870），按该产出要降至 12.176 毫秒。以上为等速换算，生成内容和长度有变化。

首条 LRU 请求等待首字的时间从 0.222 秒升至 7.581 秒。新 Triton 采样核首次
使用时编译了单行版本。计入该等待，总输出 token 数除以总墙钟时间从 366.89
**降到** 354.79 tok/s。仅看种子 21–23，同一指标从 356.10 升至 379.48。
独立检查已增加单行预热，尚未在新安装环境重新测量加入预热后的首条请求延迟。

保持服务运行，换新盐复跑种子 18–20，分别为 417.97 / 399.45 / 397.07 tok/s，
合计解码 404.97，端到端 398.48。另加种子 27–29，分别为 385.57 / 379.00 /
410.12 tok/s，合计解码 390.99。六条追加请求首字等待 0.174–0.201 秒。
Wave 20 十二次实测中有两次达到 400 tok/s。复跑输出有变化，追加结果未计入表格。

主对照 12 份 LRU 答案里的 Python 代码块均编译通过，实际运行各份实现的基础
读取、更新、淘汰、过期检查均通过。未证明线程安全和常数时间复杂度。两种温度的
混合题中，两版均通过 JSON、计数和日志提取检查。运行答案自带的 Python 测试，
Wave 20 通过 4/4，Wave 19 通过 3/4，基线有一份贪心答案没通过自己的访问顺序
断言。这些小样本无法证明整体质量或逐字一致。

两档冷检索均找回全部标记。按输入 token 数除以首字时间，34,020 token 从
8,790.83 降至 8,744.82 tok/s，115,818 token 从 8,740.75 降至 8,702.82 tok/s，
每档每版各一次。另测 Wave 20，999,897 token 零命中，首字用时 144.26 秒，
144.53 秒找回全部三个标记。四路并发检索、图片、工具调用和结果回填、严格 JSON
均通过。清空 GPU 前缀后，34,020 token 的请求命中 32,256 token，读到 13 个
磁盘 KV 文件。
