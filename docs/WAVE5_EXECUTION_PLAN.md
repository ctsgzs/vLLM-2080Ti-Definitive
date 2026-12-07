# Wave 5（5.0–5.4）落盘实施计划 & 小土豆子专用模型演进路线图

> **定位**：本文档承接 [PR #2 `docs/WAVE5_ADAPTIVE_RECURRENT_DEPTH.md`](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/2) 与 [PR #1 Q4-BMS 修复提交 `4ba4f25c`](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/commit/4ba4f25cff7e749febdcb298fce45aab23c32585)，把 **Wave 5.0（已收口）→ 5.1（进行中）→ 5.2 / 5.3 / 5.4（按门槛触发）** 的真实工程落点、止损红线与**小土豆子（Potatoko）专用模型**后续改造分支一次落盘。
>
> **现行纪律**：不修改或重启现役生产容器 `qwen4-opt3-w4a16`（双 RTX 2080 Ti 正在跑小土豆子 SRE）；所有 Wave 5 实验坚持独立分支、独立缓存目录、默认关闭 feature flag，**等当前定制 `T=2` 三方盲测出分后再拍板是否继续往 5.2–5.4 或专用模型微调推进**。

---

## 0. 全局演进决策树（测完 `T=2` 怎么走）

```mermaid
flowchart TD
    S50["Wave 5.0 前置审计与排雷 (已完成)<br/>9篇论文+5仓库核验 · Q4-BMS局部覆写修复 4ba4f25c (7/7 PASS)"]
    S51["Wave 5.1 固定深度 T=2 定制微调 (抢卡进行中)<br/>323条 SRE/二次元妹系RP/困难逻辑 · 双2080Ti三方盲测"]
    G1{"门槛 G1：定制 T=2 相对 Stock T=1 与 MIT v2.2<br/>在质量/思考收敛/RP语感上是否明显占优？"}

    STOP1["止损收口：保留 Wave 4 Stock T=1 为主力<br/>按需挂 MIT v2.2 作为可选深度模式"]
    P_REQ["路线 A (低风险高性价比，优先推荐)<br/>5.1b 请求级双轨路由 (T=1 极速 / T=2 深度)<br/>+ 5.3a Recurrent KV Replay 夺回原生 1M KV 容量"]
    P_POTATO["小土豆子专用模型深化分支<br/>扩充真实脱敏 SRE+妹系RP 语料 / 轻量 LoRA vs UpLoop 局部循环"]
    G2{"门槛 G2：长上下文 1M 容量或单步延迟<br/>仍是日常硬瓶颈？"}

    S52["Wave 5.2 Token-level Halting Gate / UpLoop<br/>固定 prefill + 自适应 decode 或 FFN/MoE-only 局部循环"]
    G3{"门槛 G3：真实跳过计算后 wall-clock 下降 >=15%<br/>且中文 Judge/SRE/代码质量无退化？"}
    S53["Wave 5.3 Ragged / Best-Available KV + GDN 跳过语义<br/>隔离 namespace + FP8 参考基准 -> Q4-BMS 回归"]
    S54["Wave 5.4 Continuous Depth Batching (CDB) + DFlash2<br/>仅在多租户高并发(batch>=8)时触发；单用户双2080Ti默认不硬上"]

    S50 --> S51 --> G1
    G1 -- "否 / 收益不抵 1.3x 耗时" --> STOP1
    G1 -- "是 (质量/语感/收敛显著胜出)" --> P_REQ
    G1 -- "是 (想进一步强化小土豆子人格与SRE)" --> P_POTATO
    P_REQ --> G2
    G2 -- "已足够好用" --> P_POTATO
    G2 -- "仍需逐 token 省算力" --> S52 --> G3
    G3 -- "否 (停留在请求级 T=1/T=2)" --> P_REQ
    G3 -- "是" --> S53 --> S54
```

---

## 1. Wave 5.0 核验结论（已落袋，全部基于一手查证）

### 1.1 前置正确性排雷（PR #1 `#7486564462`）
- **已修复并推送 `0.3.x`**：提交 `4ba4f25cff`（[qsa_sm75_sparse.cu](../docker/sm75/qwen4/qsa_sm75_sparse.cu) + [test_q4bms_partial_overwrite.py](../tests/standalone_tests/test_q4bms_partial_overwrite.py)）。
- **核心成果**：在隔离 GPU 3（RTX 3080，SM75 PTX JIT）上复现原版 `1/7 PASS`（老 K/V 最大漂移 `12.89`、注意力输出漂移 `7.03`），修复后 **`7/7 PASS`**（老 token `0.0000` 逐位一致、注意力偏差 `0.000000`、复用页 200× 并发零脏均值、`decode_encode` 仅 `+0.05–0.07 µs`），且 **100% 兼容现有 `tier0-q4bms-v1-idx8` 磁盘缓存**。
- **待办（等生产窗口空闲）**：重建线上 Wave 4 镜像、滚推 `qwen4-opt3-w4a16` 并在双 2080 Ti 上补一轮端到端多并发 + DFlash2 + SSD 恢复回归。

### 1.2 论文与社区仓库一手核验台账（全部 9 篇 arXiv + 5 个 HF 仓库已核实）

| 类别 | 标识 / 仓库 | 核验状态与核心发现 | 对双 2080 Ti + Qwen4 的真实工程启发 |
|---|---|---|---|
| 固定/局部循环 | `arXiv:2410.20672v3` (Relaxed Recursive Transformers) | 实存，参数共享 + 逐层 LoRA | 对应 `lora_rank > 0` 路线，小土豆子专用化可作对照 |
| 固定/局部循环 | `arXiv:2605.23872v1` (Training-Free Looped Transformers) | 实存 (2026-05)，把预归一化块视为 ODE 阻尼子步 | 零训练免费基线，适合 5.1 做对照（不需训练成本） |
| 局部循环 | **`arXiv:2610.25004v2` (UpLoop)** | **实存 (2026-10)**，**逐层局部门控循环** + 残差门控，打破 `R=2` 饱和（Qwen3-4B `R=3` `+6.17%`，MoE Ling-3.0 Tiny `+4.54%`），支持 KV/状态共享与自投机 | **重要备选路线**：局部循环 FFN/MoE 或共享 KV 不会翻倍 QSA KV 显存，且避免 16 层跨段特征空间错位 |
| 混合架构 KV 共享 | **`arXiv:2611.19446v1` (Architectures and KV Replay for Depth-Recurrent LMs)** | **实存 (2026-11)**，**直接研究 GDN + Attention 混合循环**，提出 **Recurrent KV Replay（跨轮共享 QSA KV）** | **Wave 5.3 最大杀手锏**：Qwen4 `3 GDN + 1 QSA` 刚好吻合！让 Pass 2 复用 Pass 1 的 QSA KV（只保留独立低开销 GDN 状态），有望让 `T=2` **重新拿回近 `1.9M`（原生 1M）GPU KV 容量** |
| 逐 token 动态 | `arXiv:1603.08983v6` (ACT) / `2507.10524v3` (MoR) | 实存，经典动态深度与递归路由 | Gate 损失与防塌缩参考 |
| 逐 token 动态 | `arXiv:2609.15160v3` (T-LoopFormer) | 实存 (2026-09)，token-choice 动态路由 + recursion-wise 稀疏 KV | 仅在进入 Pass 2 的 token 间构建稀疏注意力，但改变注意力语义且需重训 |
| 逐 token 动态 | `arXiv:2610.09013v1` (Enabling Dynamic Computation in Looped LMs) | 实存 (2026-10)，**"best-available" KV 策略** + 修正早退先验，实测省 30% FLOPs/KV（Ouro） | 纯 Attention 可直接套用；但 Qwen4 核心 12/16 层是 GDN，仍须单补 GDN 跳过语义 |
| 服务端调度 | **`arXiv:2608.09444v2` (Continuous Depth Batching / CDB)** | **实存 (2026-08)**，明确指出：**非循环层比例过高会严重拖慢并复杂化 CDB 调度** | **直接给 Wave 5.4 画红线**：Qwen4 非循环层（12L Prelude + PLE + 12L Coda）占 **60%**，且双 2080 Ti 生产并发仅 `max_num_seqs=4`，CDB 在单机单用户场景 ROI 很低 |
| 社区 Adapter | `sliderforthewin/Looped-Qwen4-35B-A3B` (`MIT`, `bdabe89eb9e7`) | 实存，`24.4 MB`、`lora_rank=0`、`L12..27`、`alesha_v3` | **已在双 2080 Ti 跑通实测**：`T=2` 6/6 全过、思考 `-16.9%`、DFlash2 `4.80`、KV `981K` |
| 社区 Adapter | `alesha-pro/Looped-Qwen3.8-Flash-Next` (`MIT`, `6dd1db3e9e66`) | 实存，上游格式与配方源 | 已核对权重键名差异（`ckpt_best` vs `ckpt_best_alesha_v3`） |
| 社区对照 | `halofx/Qwen4-35B-A3B-Looping-Adapter` (`afcbb4f12a61`, 无显式许可)、`SargeDev/Qwen4-35B-A3B-Looped-2X-adapter` (`Apache-2.0`, `5d8b88b4e582`)、`klcharizardqwq/Qwen4-35B-A5.4B-FP8-GGUF` (`ccb8fb4e2433`) | 均实存，可作后续 5.1 横向对照线索 | `halofx` 与 `klcharizardqwq` 缺显式许可证声明，仅作只读研究对照，不直接并入发布代码 |

---

## 2. Wave 5.1 收口计划（正在抢 Colab 算力）

### 2.1 当前进度
- 323 条原生 Qwen4 分词验证语料（SRE + 二次元活泼妹系 RP + 困难逻辑 + 保持集）与自主训练脚本已就绪，后台每 15 分钟自动抢 `H100 -> G4 -> A100`，训完即下载并立刻 `colab stop` 止损计费。

### 2.2 训完后的双 2080 Ti 统一验收矩阵（三方盲测）
> **严格控制变量**：同一测试镜像（基于 `4ba4f25c` 修复后的 Q4-BMS 内核）、同一 `W4A16 + NF4 PLE` 权重、同一 `DFlash2 k=7`、同一采样参数与温度、独立 SSD 缓存目录（绝不碰 `tier0-q4bms-v1-idx8`）。

1. **回归组（对齐已有基线）**：重跑 `bench_loop_ab.py` 6 题，直接与已保存的 `Stock T=1`、`MIT v2.2 T=2`、`MIT v2.2 T=3` 对比。
2. **未见保留集盲测（防过拟合与“偷懒变笨”）**：
   - **中文/双语 SRE 排障（10 题，未见真实故障场景）**：判分维度 = 根因定位准确率 + 可执行命令正确率 + 真实完成耗时（wall-clock）+ 思考 token 数；
   - **二次元活泼妹系 RP（10 组多轮场景）**：判分维度 = 人设贴合度 / 无 AI 客服腔 / 思考简洁度 / 响应首字与整句耗时；
   - **困难逻辑与代码修复（10 题，自动化单测判分）**：判分维度 = 首轮一次性单测通过率 + 思考长度 + 耗时；
   - **长上下文保持（32K / 113K 规则与检索）**：确认定制微调未破坏长文注意力、未拉垮 DFlash2 `k=7` 接受率（红线：平均接受率不低于 `4.3`）。
3. **门槛 G1（决定后续走向）**：
   - 若定制 `T=2` 在 **SRE / 妹系 RP / 困难逻辑** 三类核心场景中至少两类显著胜出（准确率持平或更高 + 思考明显收敛或 RP 语感肉眼提升），且长文与 DFlash2 零崩坏 → **通过 G1**，进入下方可选演进路线；
   - 若综合表现不如 `MIT v2.2` 或 `Stock T=1` → 诊断数据集配比（如 `rp/sre/logic` 比例、学习率、是否需补轻量 `lora_rank=8`），不盲目推进 5.2–5.4。

---

## 3. Wave 5.2 — 深度路由规划（从请求级走向逐 Token，严格分步）

### 3.1 阶段 5.2a（优先落地、低复杂度）：请求级 / 场景级双轨深度路由（`T=1` / `T=2`）
- **为什么先做这个**：
  - 你的实际负载（小土豆子日常）天然分两类：**简单闲聊/常规工具调用（适合 `T=1`，极速 + 1M 满容量）** vs **复杂 SRE 排障 / 难逻辑 / 精细妹系 RP（适合 `T=2`，深思考 + 短 CoT）**；
  - 请求级路由不需要改 GDN 逐 token 跳过语义，也不破坏 CUDA Graph 和 DFlash2 投机验证等价性，**能用 10% 的工程复杂度吃掉 70% 的真实体验红利**！
- **工程落点**：
  - 在推理入口暴露显式参数（默认关闭，保持 `T=1` 与原版逐位一致），支持按请求指定 `loop_passes=1|2` 或由轻量分类器/规则路由；
  - 缓存命名空间按 `(model_rev, adapter_rev, loop_passes, cache_fmt)` 强制隔离，绝不混用 `T=1` 和 `T=2` 的前缀 KV。

### 3.2 阶段 5.2b（仅在通过门槛后启动）：Token-level Halting Gate vs UpLoop 局部循环
若 5.1 实测表明 `T=2` 质量大涨但**单步延迟或显存代价仍偏高**，给出两条互为备选的技术路线（二选一先做小规模原型验证，绝不同时铺开）：

| 维度 | 路线 B1：Block-level Halting Gate（基于 `2610.09013` + `2507.10524`） | 路线 B2：UpLoop 局部门控循环（基于 `2610.25004`） |
|---|---|---|
| **核心做法** | 保持 `L12..27` 16 层核心；在 Pass 1 出口加轻量 MLP Halting Head（因果，仅看当前 token hidden state + depth embedding），决定是否进 Pass 2 | 改为局部层内循环（优先 **仅循环 FFN/MoE 残差支路** 或 **QSA 共享 KV + 局部循环**），加 hidden-wise gate |
| **prefill 策略** | **先固定 prefill（全 `T=1` 或全 `T=2`）+ 仅 decode 自适应**，避免 prefill 侧 ragged 灾难 | prefill 与 decode 语义天然一致 |
| **对 GDN / KV 冲击** | **高**：必须解决 5.3 的 GDN 跳过状态语义与 Best-Available KV | **极低（FFN-only 时为零 KV 增量、零 GDN 改动）** |
| **验证门槛（G3）** | 在验证集先跑 Oracle 上界 + 扫描计算惩罚系数 $\lambda$ 画 Pareto 曲线；必须满足**真实跳过计算后 wall-clock 下降 ≥15%** 且质量不低于事先约定底线 | 先在 Colab 做 4/8 层小原型，验证同计算量下质量不弱于 16 层块循环 `T=2` |

> **防踩坑硬约束**：
> - 严禁只做「masked dense 假跳过」（底层仍算满 `T_max` 却按理论 FLOPs 报提速）；
> - 严禁在线路由偷看未来 token、batch 内非因果统计或测试集标签选阈值。

---

## 4. Wave 5.3 — KV 容量夺回（Recurrent KV Replay）与 Ragged/GDN 缓存语义

### 4.1 阶段 5.3a（高价值、推荐紧跟 5.1 评估）：Recurrent KV Replay 夺回双 2080 Ti 原生 1M 上下文
- **痛点**：目前固定 `T=2` 因为要为 Pass 2 的 4 个 QSA 层额外分配一份 KV 缓存，双 2080 Ti 的 GPU KV 容量从 **`1,965,211`（`1.87× 1M`）腰斩到 `981,515`（`1.87× 512K`）**。
- **方案（直接吸收 `arXiv:2611.19446v1`）**：
  - 在 `L12..27` 中，12 个 GDN 层是固定大小状态（不随上下文长度增长，几乎不吃 1M KV 显存），真正吃光 1M 显存的是 **4 个 QSA 层**；
  - 改造训练与推理拓扑：**Pass 1 写入 4 个 QSA 层的 Q4-BMS KV + FP8 Indexer，Pass 2 只读复用 Pass 1 的 QSA KV（Recurrent KV Replay），仅 GDN 保持独立 Pass 2 递归状态**；
  - **预期收益**：在 Colab 上用同一批数据做 KV-Replay 感知微调（`~200 steps`），若质量保住 `95%+` 的完整 `T=2` 收益，则双 2080 Ti 在 `T=2` 模式下可直接**从 `512K` 恢复到接近原生 `1M`（`~1.7M–1.85M` KV）**，且 Q4-BMS / SSD 持久化几乎无需改底层格式！

### 4.2 阶段 5.3b（仅当 5.2b 选中 Block-level 逐 token 自适应时触发）：Ragged KV + GDN 跳过语义
在动手改 vLLM 缓存管理器之前，必须先在 PyTorch eager reference 上跑通并通过严格因果回归：
1. **QSA 历史可见性**：优先采用 `2610.09013` 的 **Best-Available KV**（若历史 token `i` 在 Pass 1 退出，Pass 2 查询直接读取 token `i` 的 Pass 1 K/V 与 Indexer Key，保证 Top-K 索引永不指向空洞或错位槽位）。
2. **GDN 跳过语义（最核心难点）**：对比三种严格因果定义并实测质量退化：
   - 方案 1（**Hold / Zero-Update**）：跳过的 token 不更新 Pass 2 的 GDN 矩阵状态（卷积窗仅推进实际进入 Pass 2 的子序列）；
   - 方案 2（**Lightweight Decay-Only**）：跳过 token 时仅对 Pass 2 状态乘一步标量/通道衰减，不执行完整 GDN 写入；
   - 方案 3（**FFN-Only 降级**）：如果方案 1/2 导致长文质量明显跌落，立刻止损回退到 5.2b 路线 B2（FFN/MoE 局部循环）或 5.2a 请求级固定深度，**绝不强行魔改有隐患的状态机**。
3. **低比特与回归顺序**：
   - 先在 **`DFlash2 OFF + FP8 KV reference`** 下完成逐 token vs chunked prefill vs 交错多请求 vs 取消/回滚/SSD 重启正确性验收；
   - 再启用 **已修好的 Q4-BMS（`4ba4f25c`）**，核查动态 compaction/scatter 是否保持 `sub_t == 0` 边界不变量。

---

## 5. Wave 5.4 — Continuous Depth Batching (CDB) 与 DFlash2 协同边界

### 5.1 为什么 5.4 是「条件触发项」而非默认必做项
- 根据 `arXiv:2608.09444v2` 的一手结论：当非循环层占比高（Qwen4 达 60%）且在线并发低（你本机 `max_num_seqs = 4`，小土豆子日常并发 1–2 路）时，CDB 拆步重组 batch 带来的 Python 调度开销、TP2 NVLink 同步（必须保证 TP0/TP1 路由决策 100% 确定性一致防死锁）以及小 batch CUDA Graph 退化，很容易吃光理论 FLOPs 节省。
- **触发条件**：仅当 5.2b + 5.3b 已在真卡证明逐 token 动态深度能带来 `≥15%` 真实吞吐/延迟净收益，且有 `batch ≥ 8` 并发需求时，再按以下顺序推进：
  1. 先做固定深度 CUDA Graph bucket（如按 `T=1` / `T=2` 分桶）；
  2. 再做 eager CDB reference 调度器验证公平性、防饿死与 TP2 collective 顺序一致性。

### 5.2 DFlash2 投机解码在动态深度下的硬红线
- **固定深度 `T=2`（当前 5.1）**：已真机验证 DFlash2 `k=7` 接受率 **`4.80`**（与 `Stock T=1` 的 `4.78` 持平，几乎无损！），因为所有 token 深度一致、隐状态 tap 固定挂在最终循环轮次（物理层 `20, 24` + Coda `28, 32, 36`）。
- **逐 token 动态深度（未来 5.4）**：
  - 必须证明目标模型批量验证 `k+1` 个候选 token 时的 halting 决策与逐 token 自回归**严格因果等价**（禁止未接受的未来草稿影响前面 token 的停机判断）；
  - 拒绝回滚时必须原子回滚 **QSA KV + Indexer + GDN 矩阵状态 + 卷积状态 + Bridge 状态**；
  - 若动态路由导致 DFlash2 接受率跌破阈值或无法证明验证等价 → **动态深度模式下显式关闭 DFlash2 或回退固定深度 `T=2` + DFlash2**，实测端到端耗时谁快留谁。

---

## 6. 小土豆子（Potatoko）专用模型后续改造路线（等本次 `T=2` 测完再拍板）

等当前 Colab 定制 `T=2` 跑完双 2080 Ti 三方盲测后，你可以按下面 4 档梯度按需选配（从轻到重，完全可逆）：

| 档位 | 改造内容 | 预期收益 | 成本与风险 | 何时选这一档 |
|---|---|---|---|---|
| **L1：纯 `T=2` Bridge 精炼**（当前路线的迭代） | 冻结 35B 底座（`lora_rank=0`，仍仅 `24.4 MB`），把小土豆子**脱敏后的真实日常 SRE 工单 + 你最满意的妹系 RP 对话**扩充到 1,000–2,000 条重训 | 保持 100% 原底座通用能力零遗忘、DFlash2 零损耗，进一步打磨思考精简度与妹系语气 | 极低（1 次 H100 ~30–45 min），零部署改造成本 | **首选**：当本次 323 条小样本 `T=2` 已经看出明显正向趋势时 |
| **L2：`T=2` + Recurrent KV Replay（5.3a）** | 同上，但训练 Pass 2 复用 Pass 1 的 QSA KV（只留独立 GDN 状态） | **同时拥有 `T=2` 智商/语感 + 接近原生 `1M` 长上下文容量**（适合小土豆子读整仓大日志/超长记忆） | 中低（微调脚本小改 + vLLM 共享 QSA KV 指针），需重测 113K–512K 质量 | 当小土豆子需要 `>512K` 超长上下文且不愿退回 `T=1` 时 |
| **L3：轻量人设/领域 LoRA + `T=2` Bridge** | 在 Bridge 之外开启轻量 `lora_rank=8/16`（仅挂 Coda 或核心 MLP），专精小土豆子固定口癖、工具调用规范与 SRE 诊断模板 | 妹系人格稳定度与固定 SRE 格式遵循拉满（彻底告别偶发“播音腔/客服腔”） | 中（需防通用编码退化 + 合并权重或改推理加载 + 复测 DFlash2 接受率） | 当纯 `24.4 MB` Bridge 的“性格塑造上限”不够过瘾时 |
| **L4：任务级 RLVR / 偏好微调（DPO/GRPO）** | 仅在 L1/L3 稳定后，用可自动验证的 SRE 排障脚本 + 逻辑单测 + 你打分的 RP 偏好对做小规模强化学习 | 解决“SFT 学不会的复杂多步排障自我纠错”与极致长度控制 | 高（需多轮 rollout 与防奖励劫持，须严格脱敏，禁传私人凭据上云） | 仅作为远期天花板探索，前几档满足日常就不必折腾 |

---

## 7. 当前阶段清零表（小土豆子干活期间）

- [x] **Wave 5.0**：9 篇 arXiv 论文 + 5 个 HF 仓库一手核验完成；PR #1 Q4-BMS 局部覆写修复 `4ba4f25c` 隔离验证 `7/7 PASS` 并回评交账。
- [x] **Wave 5.2–5.4 & 专用模型演进计划**：已落盘本方案（含 Go/No-Go 门槛与小土豆子 4 档升级梯度）。
- [ ] **Wave 5.1（进行中）**：后台继续定时抢 Colab `H100/G4/A100` → 训完 323 条定制 `T=2` → 立即停机止费 → 双 2080 Ti 三方盲测（等小土豆子空闲窗口切换测试并恢复生产）→ 依据 **门槛 G1** 拍板下一步！
- [ ] **Wave 4 生产热更（待用户指令）**：等你发话后再把 `4ba4f25c` 打进线上容器并补双 2080 Ti 端到端回归。
