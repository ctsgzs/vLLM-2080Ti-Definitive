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
