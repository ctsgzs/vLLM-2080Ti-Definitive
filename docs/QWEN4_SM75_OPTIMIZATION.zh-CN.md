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
