<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

语言：[English](README.md) | 简体中文

## 🏆 双 RTX 2080 Ti（2018 图灵 SM75）× Qwen4-35B-A3B 实测成绩单（`ctsgzs` Fork）

> **113K 冷预填 `6,109 tok/s` · 单步解码 `14.1 ms`（113K 峰值 `467 tok/s`，跨越 113K 仅增 `1.2 ms`！）· 最高 `104 万` 纯 GPU KV Cache · `10.73 GiB` 常驻内存 NF4 PLE · 跨重启 NVMe 硬盘 KV 持久化**

*实测环境：2× RTX 2080 Ti 22GB（SM75，NVLink NV2，250W）· 模型：`Qwen4-35B-A3B-W4A16` + `W8Dense-FP8-Full` + `10.73 GiB NF4-g32` 共享 `mmap` 常驻内存 PLE + DFlash2（`k=7`）· 基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.4` / vLLM `v0.34.0`）*

| 测试项 | 本 Fork 优化后（Wave 3 `v0.3.4-qwen4-wave3`） | 优化前基线 | 提升幅度 |
| :--- | :--- | :--- | :--- |
| **高熵冷预填（0% 缓存，4K → 56K → 113K）** | **`6,049` / `6,265` / `6,109 tok/s`**（113K 首字仅 **`18.51s`**） | `1,795`（16K）/ `3,580 tok/s`（111K FP8 读盘） | **+71% – 3.4×** |
| **短上下文解码（`41–49 tok`）** | **`14.1–14.4 ms/步`** · 写 Python 代码 **`252.2 tok/s`** · 峰值 **`427.3 tok/s`** | `18.5 ms/步`（`~169 tok/s`） | **单步延迟 -23.8%** |
| **113K 超长上下文解码（`113,101 tok`）** | **`15.3–15.6 ms/步`** · 峰值 **`467.3 tok/s`**（较 41 tok 仅 **`+1.2 ms`**！） | `~30+ ms/步`（`~110 tok/s`） | **提速 ~2.0×** |
| **248K 极限长文解码（`247,652 tok`）** | 写 Python LRU Cache **`175.2 tok/s`** | — | 贴近 262K 依旧丝滑 |
| **纯 GPU FP8 KV Cache 容量** | 稳定档 **`925,017 tok`**（`3.53× 262K` @ `util=0.92`，**每卡预留 `1.7 GiB` 安全显存**；极限档 @ `0.96` 达 **`1,040,227 tok`** / `3.97× 262K`） | `888K tok`（`3.39× 262K` @ `0.96`） | **显存多抠 1.1 GiB/卡** |
| **10 题综合质检与工具调用** | **10/10 全过**（多步算术、应用题、中文逻辑、严格 JSON、可执行 Python、二分查错、16K 大海捞针、天气工具调用） | 6/6 网安工具调用全过 | **精度零跌落** |
| **32K 跨容器重启 NVMe 硬盘 KV 缓存** | **首字延迟 TTFT `0.977s`**（`docker restart` 后 SSD 命中 **93%**，精确召回） | 冷启动 TTFT `7.285s` | **首字提速 7.5×** |

<details>
<summary><strong>🔧 本 Fork 核心 SM75 算子与系统级优化清单</strong></summary>

1. **图灵原生 PTX `m16n8k8` QSA 三件套（`docker/sm75/qwen4/qsa_sm75_sparse.cu`，全 0 溢出）**：
   - QSA 稀疏 Prefill：`5.105 → 2.444 ms`（**`2.09×`**，共享内存 `30.3 → 11.1 KiB`，`cos=1.0000000`）
   - QSA 稀疏 Decode Split-K（`NUM_SPLITS=8`，原生支持 CUDA Graph）：`177.2 → 50.0 µs`（**`3.54×`**，`cos=0.9999999`）
   - 常驻网格 QSA Indexer Decode（42 寄存器 + 合并行写回）：111K 耗时 `194.5 → 29.9 µs`（**`6.51×`**，`max_err=1e-6`）
2. **修复 vLLM 上游 Triton 3D 滑动窗口 Split-K 饥饿 Bug（`sm75-qsa-ple-opt.patch`）**：
   - 修复 DFlash2 在长上下文按全文而非 `sliding_window=2048` 切分导致的单块串行卡死 + SM75 2-warp 调优：32K+ 单层 `643.5 → 70.7 µs`（**`9.1×`**，单步直省 `2.87 ms`）
3. **256-CTA `LDG.128` 向量化 FlashQLA GDN 预填内核（`tools/flashqla_sm75_patches/gdn_forward.cu`）**：
   - `3.619 → 1.114 ms`（**`3.25×`**，0 溢出，54 寄存器，`max_diff=2e-6`）
4. **`10.73 GiB NF4-g32` 共享 `mmap` 常驻内存 PLE（`tools/qwen4-sm75/quantize_ple_nf4.py`）**：
   - 20 GiB FP8 PLE 压缩至 `10.73 GiB` 双卡零拷贝共享内存（`avg_cos=0.9962`，Triton GPU 解码仅 `0.033 ms`）
5. **离线 CPU FP8 W8A16 Marlin 稠密层 + `lm_head` + HyperConnection-Up 瘦身（`tools/qwen4-sm75/quantize_dense_w8a16.py`）**：
   - 342 个稠密张量 `3.91 → 1.96 GiB`（`min_cos=0.9996`，本机 CPU 47 秒直出，无需校准卡）
6. **完整复现文档**：详见 **[双 2080 Ti Qwen4 优化与硬盘 KV 缓存复现指南](docs/QWEN4_SM75_OPTIMIZATION.zh-CN.md)**（[English](docs/QWEN4_SM75_OPTIMIZATION.md)）。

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
