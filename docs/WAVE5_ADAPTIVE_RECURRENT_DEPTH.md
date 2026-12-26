# Wave 5: Adaptive Recurrent Depth — Antigravity 研究与实现任务

## 0. 任务与边界

目标：基于当前 Qwen4-35B-A3B 的预训练权重与 Wave 4 SM75 fork，实现可训练的循环深度（Loop Transformer），最终研究 token-level adaptive recurrence：简单位置执行一轮，复杂位置执行更多轮。追求中文 Judge、Agent 规划、复杂工具调用及代码任务的质量/计算成本 Pareto 改善，而非无条件增加逻辑层数或追求合成 tok/s 峰值。

本 PR 初始仅包含研究计划，由本地 Antigravity 分阶段实现。不要在未验收前合并到 0.3.x 或修改、重启生产服务；使用隔离实验环境、独立 checkpoint/cache namespace 和可回滚 feature flag。优先研究、最小可验证实现，然后根据实际结果决定是否继续；不要求为了完成计划而实现无收益或不正确的架构。记录失败路径、资源预算、版本及原始日志。

### 前置条件

- 硬件：双 RTX 2080 Ti 22 GiB / SM75 / NVLink NV2 / TP2 / 单卡 250W。RTX 3080 20GB、A3000M 12GB（SM86）为次要实验目标，不假设与双 2080 Ti 高速互联。
- 先读取最新 README、代码、提交与 PR；以下 Wave 4 数据仅为 2026-12-07 的历史基线，所有对照使用实际当前 commit 与原始日志。
- Wave 4：Qwen4-35B-A3B W4A16 + W8Dense-FP8-Full + RAM 驻留 NF4-g32 PLE 10.73 GiB + Q4-BMS K/V + FP8 E4M3 QSA Indexer + DFlash2 k=7；util=0.92 GPU KV capacity 1,965,211 tokens。56K/113K 冷 prefill 6,204/5,934 tok/s，113K TTFT 18.97s；配对 Python LRU 227.3 tok/s，113K Code 216.1 tok/s；关闭 DFlash2 113K 为 87.25 tok/s。实际百万级输入 999,897 token：293.54s TTFT、135.9 tok/s、3/3 needle；4×约245K、2×约490K 并发已测，不能等同于两路完整原生 1,048,576。
- 前置正确性风险：[PR #1 BMS 子块部分覆盖审查](https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/1#issuecomment-7486564462)。在启用动态循环或投机解码前，复现或证明已封口 16-token BMS block 不会被部分覆写清零共享 mean scale；覆盖 rollback、prefix reuse、chunked prefill、SSD restore。未解决时以可信 FP8 路径作为正确性参考，禁止在有疑问的状态机上叠加动态深度。另检查跨 token BMS 共享统计是否导致依赖未来 token/分块方式，特别是 teacher-forced、因果校验和不同 chunk 切分；明确允许的近似与误差，不默认等价。
- 验证模型官方配置、remote code、PLE 注入位置与四路残差流、实际 GDN/QSA 层序、position/RoPE、共享专家与 router。不要直接假定 PLE 全部在 Prelude 或所有原始层在任意逻辑深度可复用。

## 1. 资料与调研要求

下列为此前讨论得到的研究线索，并非已验证适配或收益承诺。首先核实链接是否有效、实际论文标题/版本、源码许可证、模型 revision、训练配方及完整评测条件，记录 SHA 与关键文件/函数。如果名称或链接错误，查找作者的一手发布并更正，不得凭空构造结果。论文涉及 PDF 时阅读原文与关键图表。

### 固定循环 / 预训练模型改造
- Relaxed Recursive Transformers: https://arxiv.org/abs/2410.20672
- Training-Free Looped Transformers（待核实）: https://arxiv.org/abs/2605.23872
- UpLoop（待核实）: https://arxiv.org/abs/2610.25004
- 社区 adapter: https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B
- 对照路线: https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter
- https://huggingface.co/SargeDev/Qwen4-35B-A3B-Looped-2X-adapter
- https://huggingface.co/klcharizardqwq/Qwen4-35B-A5.4B-FP8-GGUF
- 递归训练/蒸馏/RL 参考: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next

### Token-level adaptive recurrence / 缓存 / 调度
- Adaptive Computation Time (ACT): https://arxiv.org/abs/1603.08983
- Mixture of Recursions (MoR): https://arxiv.org/abs/2507.10524
- T-LoopFormer（待核实）: https://arxiv.org/abs/2609.15160
- Enabling Dynamic Computation in Looped LMs / Ragged KV（待核实）: https://arxiv.org/abs/2610.09013
- Continuous Depth Batching (CDB)（待核实）: https://arxiv.org/abs/2608.09444
- Architectures and KV Replay for Depth-Recurrent Language Models（待核实，重点 GDN/混合架构）: https://arxiv.org/abs/2611.19446
- 主动检索 Ouro / LoopLM、Huginn、Universal Transformer、自适应退出与递归缓存的官方实现；区分从零训练方法与冻结既有模型的 retrofit。

### 现有推理框架
- https://huggingface.co/Qwen/Qwen4-35B-A3B
- https://github.com/QwenLM/Qwen4
- https://github.com/QwenLM/FlashQLA
- https://github.com/vllm-project/vllm
- https://github.com/weicj/vLLM-2080Ti-Definitive
- https://github.com/ctsgzs/vLLM-2080Ti-Definitive/pull/1

## 2. Wave 5.1 — 固定深度 Bridge / Colab 训练

### 2.1 先构建正确的参考实现

- 先在独立 Transformers/PyTorch reference 中复现已有 adapter，审计其循环边界、权重、训练和评测脚本。不要直接信任远程可执行代码；固定版本、人工审查、隔离运行。
- 建立 Prelude → Recurrent Core → Coda。若确认模型每 4 层是 3 GDN + 1 QSA，则先比较对齐的 4/8/16 层 core（如 L12–27 仅为候选），T=1/2/3；局部单层循环及 FFN-only 循环可作为低缓存成本替代路线。
- 同一物理层权重共享；每轮逻辑层 ID、cache prefix、GDN state、卷积状态、QSA raw/compressed index cache 和 K/V 分开管理。物理 layer id/PLE 查表与逻辑 cache id 分离，位置编码保持 token position 而非循环编号。完整处理 HyperConnection 多残差流和跨轮状态分布。
- T=1 必须走原版路径，bridge 在该模式不得改变模型计算。对相同权重、精度、输入、cache、随机种子和采样条件验证 logits、输出、cache 状态与基线一致（按算子精度设置事前阈值；能逐位相等时要求逐位相等）。
- 对照：原版 T=1、直接重复层、训练 free 阻尼残差、已有社区 bridge、自己的 bridge（identity/小残差 gate 初始化）。使用无循环的参数量匹配 LoRA/adapter 作为对照，隔离额外参数与额外计算的作用。
- 区分循环次数、实际执行层数、物理参数、每 token 激活参数与真实 FLOPs；权重共享不意味着计算/KV 免费。

### 2.2 Colab 最小训练实验

- 冻结底座，仅训练跨轮 bridge（低秩/状态混合/RMS 对齐/gate 等）。优先复用已有 adapter 或进行 4/8 层小实验，先验证梯度和小数据过拟合。
- GPU 分配、VRAM、主机 RAM、磁盘与 session quota 未保证；启动时实测设备。A100/H100 等大显存设备优先；T4/L4 仅在可测的短序列、量化/卸载条件下尝试。不要假定 Colab 必然提供指定 GPU。
- W4A16 Marlin/现有 SM75 内核为推理路径，不默认支持 autograd。训练选择确实支持 Qwen4 MoE/GDN/QSA/PLE 及输入梯度的实现。冻结权重仍需跨层反传到 bridge，不能把整个 frozen core 无条件放入 no_grad/detach。使用可验证的训练量化、gradient checkpointing、microbatch=1、累积梯度；按真实峰值 VRAM 和 tokens/s 决定序列长度与训练步数。若需截断 BPTT，单独评估其影响。
- 从小规模、可中断恢复的训练开始：记录随机种子、原始/量化底座 revision、optimizer、LR、每阶段 token budget、训练时长、Colab 计算单位成本、checkpoint 文件与哈希。分开保存 bridge、router 和配置，不复制完整模型 checkpoint。若预算不足，先采用已有 adapter 或在小模型/局部模块验证。
- 损失可比较 next-token CE、teacher KL、hidden-state alignment 与任务级蒸馏；混合 T=1/2/3、共享/分轮 bridge；优先中文 Judge、结构化输出、工具规划、长规则和代码修复。避免测试集污染、只对训练样本过拟合、只学会缩短显式 CoT。
- RLVR/GRPO/GSPO 为进阶：仅在固定循环与 SFT 有实测收益后尝试，小规模任务奖励（正确性/工具执行/规则遵循）+ 计算成本，rollout 必须使用真实循环深度。校验奖励劫持、预算和教师数据许可/隐私。不得将用户私人业务样本、凭据或非公开数据上传 Colab/云教师，除非另获授权并完成脱敏。
- 输出复现脚本/Notebook 或环境说明、训练/验证曲线、adapter checkpoint 和模型卡。用配对 bootstrap/置信区间和任务级准确率，而非只比较跨 benchmark 的简单均值。

### 2.3 阶段门槛

T=1 与基线一致；T=2/3 至少在预先登记的某个业务任务上获得可复现质量-时间/计算 Pareto 收益，或在相当质量下明显降低完成任务所需计算。若无收益，停在固定循环实验，不急于引入 token-level 动态系统复杂度。保留固定深度 baseline。

## 3. Wave 5.2 — Token-level Halting Gate / Router

目标：每个 token 位置根据已获得的隐藏状态决定是否继续循环。注意自回归时尚未生成的 token 身份不可用；必须只使用当前可见的因果信息/hidden state/logits 等，不可依据未来 gold token、后续文本或非因果 batch statistics 决定在线路由。

- 首先建立固定深度 T=1/2/3 的 oracle 对照；对 teacher-forced 序列比较增加一轮的 CE/KL/任务相关收益（真实 token 标签仅用于训练监督、不能泄漏到在线 gate）。对于下一轮收益非单调、不同任务推理步之间的依赖，记录局限，不把局部 loss 改善等同任务正确率。
- 对照随机预算、固定深度、置信度/entropy、跨轮 logits KL/hidden-state 收敛、可训练 gate（ACT / MoR / halting head）。可使用小 MLP 或共享 gate 加 depth embedding。训练策略包括监督 oracle、蒸馏、期望深度惩罚；RL 后置。
- 示例目标：L = L_task + λ E[额外循环计算] + β L_gate + 可选 distill/稳定性约束。惩罚按实际计算成本标定，不只计 loop 次数；扫描 λ/threshold，报告质量-计算 Pareto front，避免 router collapse（全部 exit 或全部 max depth）。
- 分别研究 prefill 与 decode：固定 prefill + adaptive decode 作为可实现的起点（仍需定义深层状态），再研究 adaptive prefill。限制 T_max，必要时保守策略只对复杂度高的任务开启。不要根据测试标签选阈值，固定验证集。
- 正确性参考可先用 eager dense masked 版本验证路由语义，但必须注明实际执行的 FLOPs：若底层仍计算全部 T_max，则不算加速。真正加速需要跳过停机 token 的核心计算并处理 cache/state。
- 记录 token depth 分布、每序列平均/分位深度、不同任务与上下文的停机率、router 耗时、实际执行层数/FLOPs、状态与缓存额外字节。比较同等时间/总 FLOPs/任务成功率，禁止只用固定思考 token budget 得出不公平结论。

## 4. Wave 5.3 — Ragged KV、GDN 状态语义及低比特缓存

这是关键正确性阶段；在设计清楚前禁止把缺失逻辑层缓存默认为零、错误复用浅层状态或直接宣称支持 adaptive recurrence。

### 4.1 先建立数学/状态定义

- 历史 token i 在循环 r<最大深度处退出后，后续 token j 进入更深循环时，明确它在各 QSA 逻辑层能够看到哪些历史 K/V、indexer key 与 position。评估：
  1. 完整深度缓存（参考/正确性上界，计算可能无节省）；
  2. ragged/last-available KV（需定义回退映射、不同层 hidden 的投影/分布与位置一致性）；
  3. 跨轮共享 KV（需要训练匹配，不能直接视作数值等价）；
  4. recursion-wise sparse history（只访问进入该轮的 token，改变注意力语义）；
  5. KV replay/backfill（计算复杂度、前缀依赖、重放成本及状态污染）。
- QSA indexer 与主体 KV 必须使用一致的逻辑位置/可见性映射、mask 和选中历史集合，不能让 Top-K 指向缺失或错位的 K/V。处理空历史、短序列、raw indexer cache、压缩索引分组及 DFlash2 SWA。
- GDN 与普通 attention 不同：每轮有递归/卷积状态；跳过位置会改变 decay、时间步、卷积窗口与后续 token。推导明确的 skip 语义（不更新、仅 decay/轻量状态推进、共享/投影、稀疏序列重定义或 replay），对照原生 recurrence，不能未经证明直接沿用前一状态。涉及 replay 必须考虑从最早缺失状态开始的后续依赖，避免错误认为只补一个 K/V 即可。
- 若混合 GDN/QSA 自适应无法保证质量或成本，优先选择 FFN-only/局部循环、请求级固定深度或 decode 小范围自适应作为降级路线。

### 4.2 vLLM 接入

- 分离物理权重 ID 与逻辑 layer/pass ID；为每个逻辑状态建立正确 cache spec、prefix、block mapping 与 KV group。审计 Hybrid KV Cache Manager、GDN state、TP rank layout、padding/对齐、CUDA Graph、paged cache、CPU/NVMe offload。
- 先实现可读 reference/cache correctness harness，再优化 CUDA/Triton。Wave 4 Q4-BMS 为16-token共享元数据，动态 token compaction、scatter、rollback、prefix reuse 可能破坏 BMS 块不变量；不支持 partial overwrite 时必须明确保护或采用单 token 量化/FP8 reference。保留原生 m16n8k8 SM75 内核；不依赖不支持的 BF16/FP8/FP4 Tensor Core。
- 缓存 namespace 至少隔离底座权重/量化、adapter/router revision、循环策略/深度及 cache format/版本；若路由由运行时状态或预算决定，明确前缀复用是否要求相同策略和路由历史。跨重启 SSD 持久化包含足够的状态及映射，不能仅存 K/V。
- 审计 cache allocator 实际容量：按 QSA/GDN/indexer/draft/metadata/临时 workspace/每序列固定状态计算，并与 GPU 实测峰值交叉验证。40 层模型 16 层 core T=3 对应72个逻辑层仅是粗略计算量估计，1.965M/1.8 ≈1.09M 仅为等比例容量假设；不能作为实际可用 1M 的保证。逐步验证 32K/113K/256K/512K/接近1M，记录实际输入+输出、显存余量、并发及 cache reuse。

### 4.3 正确性回归

- 逐 token reference 对比 vs chunked prefill vs batch compaction、不同深度历史、交错多请求、位置/掩码边界、TP2、prefix hit、cache eviction/reuse、取消/恢复、重启与 cache 格式版本。对照固定 T_max 的结果应明确哪些是精确等价目标、哪些是有意改变模型语义后需要训练及质量评估。
- 先在 DFlash2 OFF + FP8 reference 下验收，随后逐项启用 Q4-BMS、FP8 indexer、CUDA Graph、NVMe persistence。不要把多个变量同时改变后归因给单项优化。

## 5. Wave 5.4 — Continuous Depth Batching (CDB) + DFlash2

### 5.1 深度调度

- 研究将调度单位从完整 token step 拆为 core iteration；同一物理核心、相同逻辑执行条件的 active token 重新组 batch，处理不同 request/token 深度。先实现 eager reference scheduler，再评估固定深度 CUDA Graph buckets、masked/padded 与真正 compact batching 的吞吐差异。
- 保护因果顺序、每序列 token 顺序、TP rank 一致路由与 collective 顺序（避免 NVLink TP2 deadlock）、位置/cache 更新原子性、请求取消/抢占、chunked prefill、fairness 和防 starvation。可使用 deterministic gate 或 rank 同步；计入通信及小 batch/GPU launch 开销。
- 记录平均循环深度、有效 batch size、实际跳过算子、队列长度、GPU 利用率、P50/P95/P99 TTFT/TPOT/端到端延迟、goodput 与公平性；不能仅用理论 FLOPs 节省推断服务吞吐。
- 提供简单/普通/复杂任务 T=1/T=2/T=3 固定策略作稳定对照。请求级选择深度先落地，真正逐 token 动态调度作为后续实验。

### 5.2 DFlash2

- 先关闭投机解码验证目标模型与 cache/state 更新，再重启 DFlash2 评估 hidden tap 的物理/逻辑 layer id、draft 输入分布偏移、draft acceptance 与循环 gate 的关系。
- 同一已接受前缀下，目标模型用于验证的路由应与逐 token 自回归路径保持一致；禁止利用未接受的未来 draft token 影响之前位置的 halting 决策。候选位置产生的所有 QSA/Indexer/GDN/conv/bridge 状态必须随拒绝、回滚、取消正确提交或丢弃，不能只回滚普通 KV。若不能证明 spec verification 等价，则关闭 spec 或限制适用模式。
- 对照无 spec、现有 DFlash2 k=7、动态 k、必要时 frozen draft 的 hidden-state bridge 或重新蒸馏。只有实测 acceptance 和端到端改善才推荐；新增 draft training 放在目标循环稳定后。
- 对比 greedy 逐 token 与 speculative verify 的输出及状态（采样模式按分布正确性验证），覆盖连续拒绝、全接受、混合深度、边界跨页、BMS subblock、SSD/prefix 恢复。
- 单独报告 target ms/step、accepted tokens/step、draft/target latency、真实生成 tok/s 与任务完成时间。合成高接受率峰值不得替代真实 Agent。

## 6. 统一测试与验收

### 6.1 控制变量

固定 commit、权重 revision、量化、PLE、KV/indexer 配置、功耗/拓扑、TP、GPU 温度、chunk size、batch、max_tokens、思考预算、采样/seed 和输入 token IDs；逐项 A/B。每轮显式记录 cache 命中、预热、实际输入输出 token、截断、失败/OOM，报告重复样本、中位数和波动。冷 prefill 必须零缓存；跨重启缓存测试区分 Linux page cache 与真正 NVMe 冷读。用相同上下文、真实任务、生成长度、草稿接受率比较。

### 6.2 质量

- 高频中文 Judge（细粒度语义与边界）、JSON Schema、工具调用/多轮 Agent、长规则与检索、多跳推理、真实代码修复及复杂算法。复用 PR #1 受控测试，并添加未见的保留集。
- 比较原版 Wave 4（T=1）、固定 T=2/T=3、无循环参数量匹配 adapter、自适应、必要时不同显式推理预算；同时报告准确率、解析/工具成功率、截断、思考/输出 token、实际计算及任务延迟。
- 质量测试应包含长上下文和不同历史深度分布；明确哪些测试仅为冒烟，小样本不能证明普遍无损。尽量报告置信区间，使用独立保留集；Teacher-forced logits/PPL 与实际生成质量分开。

### 6.3 性能与容量

- 以实际 Wave 4 为基线，测 4K/32K/113K/256K/512K/接近1M 冷 TTFT 与 prefill、真实 Agent/中文/代码 decode、连续多请求混合负载、并发 1/2/4/8（按资源可行性）。
- 记录每卡峰值、KV 容量、实际填充及稳定生成、GPU/CPU/PCIe/NVLink 开销、功耗、每任务能耗、cache 命中；保留 nsys/ncu 或等效 profiling 证据。
- T=1 fast path 应维持现有性能（建议同条件回退不超过 5%，由实测修订）；T>1 不要求原始 tok/s 不变，须比较同质量下完成任务的时间、计算与能耗。自适应相比固定深度应实现实际计算/时间节省且不显著损害事先约定的质量；若不达标，保留更优固定路线。
- 百万上下文只在真正完成对应实际输入+输出时标记通过；不把 allocator 估算当实际长文本质量或并发承诺。

## 7. 交付与推进顺序

- [ ] 5.0 调研报告：原论文/源码、许可证、适配成本、Wave 4 最新对照及 BMS 前置风险结论。
- [ ] 5.1 固定循环 reference + 可恢复 Colab 训练脚本/adapter + T=1 正确性 + 固定深度质量/成本 A/B。
- [ ] 5.2 Gate 训练/推理 reference + 固定预算/置信度对照 + 深度统计与验证集 Pareto 曲线。
- [ ] 5.3 Ragged KV/GDN 语义说明 + 因果 reference + vLLM 缓存适配、压力/回滚测试、Q4-BMS 与 FP8 独立 A/B。
- [ ] 5.4 CDB 调度与 DFlash2 正确性/性能实验 + 动态并发与回滚验证。
- [ ] 发布候选：feature flags（默认关闭）、启动配置、缓存版本隔离、模型卡、复现命令、benchmark 原始数据、已知风险/失败路径、README/CHANGELOG、回滚说明。

每阶段提交独立 commit 并在本 PR 更新结果。先完成能验证的最低风险路线，不要求一次性完成所有进阶目标；阶段门槛不通过时记录结论并停止后续高成本工作。最终由用户决定是否合并及部署。
