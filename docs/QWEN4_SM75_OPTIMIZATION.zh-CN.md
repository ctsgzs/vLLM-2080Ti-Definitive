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
