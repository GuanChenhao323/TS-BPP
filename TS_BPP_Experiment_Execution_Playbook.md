# TS-BPP：数据、训练与实验执行手册

## MCR-20261006-REFSCALE-01：参考双视图修复与 Verifier 尺度候选

**授权与状态。** 用户已批准实现，并要求在需要服务器验证时交接。本修订基于 `ac98053f79cc81c6652fe67214c30e4e66a5745a`。源码补丁已实现；本地直接模块回归使用真实 PyTorch、锁定 BPP decoder 与小型显式观测替身。完整 native BPP/LIBERO、CUDA、NCCL、真实训练和闭环结论仍须单列服务器回执。此处不回填旧实验的成功状态，不宣称旧模型已恢复。GitHub 权限不足时交付 hash-pinned patch；只有实际应用并提交的版本才是服务器运行源码。

这次必须分开记账：

- **REF-VIEW：既有表示契约修复。** W 的参考进度视图来自 native 单帧 CLS / native 本体投影；enriched history 仍用于执行证据。旧 W 目标会因此变化，不能要求修复前后目标/BCE相等，也不能把最大目标差0.992解释为99.2%的标签错误。
- **SCALE：获准测试的网络候选。** Verifier memory 入口和 pooled score 输入增加各自 LayerNorm；它改变网络函数，不是等价数值补丁。不是 LayerNorm 已被证明修复真实学习，亦不声称输出永远有界。

### 不变项

PERF15 retained-activation 视觉路径、无重复视觉编码、单query/native current2、8低维历史、A/B/C独立提示、三向cycle及第二动作预测、原actor/lookup、CRPA拓扑/公式/软目标/置信权重/detach、loss系数、校准规则、epoch、optimizer与最终EMA协议全部保留。没有增加教师、人工阶段、P训练标签、世界模型或失败标记输入。没有修 noisy-OR 或降低boundary阈值。

### 两条核心职责

一次真实过去观测编码产生 `HistoryFeatureViews`：`tokens/offsets/valid` 是原enriched执行接口；`native_observations/native_valid` 是同源原生观测接口，不含历史MLP、历史模态嵌入或动作token。`encode_history()`仍返回原三元组，online runner不换语义；`encode_history_views()`供明确需要双视图的训练生产者调用。`ObservedTrainingReference`保存同一份identities与两份显式载荷/掩码；rows切片必须同时、同序发生。两种mask完全一致，身份缺失但有token、身份存在却全空、只给一半native字段都拒绝。合法无reference行不编码参考、不参与有向effect loss/校准，当前定位及动作按自身mask继续。零宽layout占位永远不能进入神经progress encoder。

Verifier候选为 `e_hat=LN_memory(e)`、`d=compare(g,e_hat)`、`h_hat=LN_score(mean_K(d))`、`z=原score_MLP(h_hat)`。沿最后特征维归一化，affine=True，eps=1e-5；padding在memory norm前后均清零，mask不变，不给无效行制造载荷。不归一化/裁剪logit，不删除第89通道，不改变GELU。d768时新增3072个可训练量，由原generic optimizer组与全模型EMA覆盖。`score.0/score.2`名字保留。none模式用于显式对照，正式v2 recipe选择layer_norm；载入旧checkpoint到新norm模型时不允许通用strict=False吞掉缺失字段。

### 正式与诊断版本

`configs/ts_bpp_crpa_v1.yaml`保留历史不修改；新增 `configs/ts_bpp_crpa_refscale_v2.yaml`。正式W preparer只接受v2显式native+layer_norm recipe；新config记录reference semantics和normalization。旧run源目录、config、完整state、raw/EMA/optimizer/RNG均不热改，不用旧optimizer继续并冒充纠正后的完整七轮。生产worker不自动启动；修订是否进入正式新run须通过服务器验收。

有界2x2对照单列：A=旧enriched reference/no norm，B=native/no norm，C=旧reference/norm，D=native/norm。A/C必须显式 `allow_legacy_reference_diagnostic=True`，仅用于短归因；不存在找不到native就回退旧view的路径。所有arm仍产生双视图以验证真实源绑定。相同seed与模型共有参数初始化必须一致，norm初始化不消费RNG；数据plan/增强/噪声/目标公式不变，优化器和EMA均从新初始化。对照不是修改正式训练budget或选择最佳epoch的许可。

### 仍未被修复或证明的事项

当前scope不把progress crossing升级为物理真值；没有自动补恢复失败前缀或添加负例。`refscale_diagnostics.py`只读捕获实际loss z/y/w/valid与activation，检查解析导数和通道集中；仅诊断时启用，不放入每步热路径。

边界读取矛盾只做记录：20个p=1-0.5**(1/20)的帧可准确拟合区间p_any=.5，却无单帧p>=.5。应记录真实target、p_any、max frame p与现有提取结果，不强制阶段数或改阈值。低匹配/一致性loss仍不证明必要信息；未来必须分别验证合法路径替换不敏感、不同要求的适当敏感，以及实际失败后重新定位/纠正。


### REFSCALE服务器有限验收顺序

1. 在独立干净worktree应用同包代码和两份根文档；应用器对基线/每文件blob/替换计数/完整Python语法先预检，失败不写文件。不修改旧运行冻结目录，不重命名旧run结果。
2. 清除本地提取/替身环境路径；以原BPP环境运行 `test_refscale_contract.py`、`test_refscale_baseline.py`、`test_refscale_native_integration.py` 与已有reference/history/weak-aux/training/runner回归。服务器独立baseline从固定Git commit读取，不用伪造期望张量；CUDA必须真的运行，不能用CPU通过替代。
3. 从现有已核对的真实TRAIN batch100来源导出 `tsbpp-refscale-source-plan-1`；包含1..4个batch的A/B/C uid与真实QueryStart列表，无stage或success字段。normalizer须TRAIN-only且hash固定。
4. `tools/prepare_refscale_matrix.py`只写A/B/C/D模型recipe；`tools/run_refscale_zero_update.py`走生产adapter+retained视觉+logical backward，捕获实际W loss输入，不重建一套伪标签。4个独立进程相同seed/plan/normalizer，每个均0 optimizer更新。脚本不加载训练checkpoint、不改现场进程、不执行TEST。
5. 真实数据先证实native reference与同观测native current一致、enriched evidence保持不变、backbone调用不增加。B/D目标允许改变；比较实际差异和权重，不要求变小。检查新norm参数进optimizer/EMA、mask和非法reference拒绝、FP32 logits/BCE边界、参数梯度有限；none arm匹配旧网络执行。
6. 上述通过后，在独立诊断目录用既有已验证的短训框架做同初始化A/B/C/D有界对照。不得把raw/EMA旧权重或旧Adam矩当成fresh arm。先20步接口/更新检查，再固定100步趋势；100步不能证明消除首轮晚期退化，需单列更长训练确认，不能看loss下降便宣布方法成立。
7. 记录四个arm共有参数初始hash、更新次数、额外norm参数、每batch来源、损失/分母、真实effect soft target统计、activation尺度/有效通道、全局裁剪系数、noisy-OR与峰值读取关系。A/C是旧语义诊断，不做W主表；D也只有验证后才能登记正式候选。
8. 真实batch/GPU/DDP验证完成后汇报，再决定从干净初始化做修订正式run；当前包不启动/终止/迁移运行。正式仍Chain7/Combination13、最后全模型EMA，无TEST/VAL recovery选epoch。不得在结果不佳时私自加入P/teacher/阈值补丁。

来源：`log/2026-10-06/effect_gradient_audit/REAL_BATCH_GRADIENT_CAUSE_AUDIT.md`。三个旧权重batch确认的是接口错位与单通道幅值放大；不是修订后训练结果。外层0更新脚本不能保证完整native依赖配置已适配，实际失败保存 traceback 和文件版本后按接口问题排查，不重写方法。


## ENG-20261006-PERF15：保留视觉激活与等价执行优化

本次用户明确要求关闭视觉重计算，不能再仅把 retained activations 视为未来可选项，也不能以未达到旧 15% 采用门槛为由继续选择重计算。推理与训练的视觉前向不调用 activation-checkpoint 包装；骨干内部的 `grad_checkpointing` / `gradient_checkpointing` 必须关闭。历史字段 `checkpoint_frames` 只表示视觉分块大小，不再表示是否重计算。显存不足时先报告实际批次、峰值和源身份，不得静默重新开启重计算、缩小科学 batch、删除提示或丢弃样本。

当前代码在 `9676e942` 已移除外层视觉重计算；PERF15 新增内部开关防护，以及两项执行优化：

1. `visual_feature_store.py` 保留整个 camera/view 特征表，用整数源映射进行批量 `index_select` / `index_copy`；不再逐帧建立特征切片图。重复物理帧的全部梯度贡献、缺失掩码、增强组、读出形状保持。`features[branch][position]` 保留为只读诊断接口；生产路径不遍历这些单帧张量。
2. `crpa_index_cache.py` 在最多 32 项 / 32MiB 的进程本地缓存中复用形状、具体设备、CUDA stream 对应的 long/bool 拓扑索引。只缓存索引，不缓存任何图像、可训练特征、参数、对齐分数、后验或标签。FP32 动态规划和精确联合后验的公式、加法顺序及梯度保留；三次提示对齐和第二条件动作预测没有删除。此优化不改变联合后验的立方存储规模。

数据 materializer、随机采样、增强顺序、监督/损失/分母、AMP、global batch、optimizer、EMA、固定最后 epoch checkpoint、P/W 隔离均未改变。本轮没有声称解决增强算子融合、全部诊断小归约或 DDP 通信重叠。

### 运行切换与验收

不能把 GitHub 改动等同于正在运行的冻结进程已生效。当前任务需由 SSH 代理在可恢复边界保存 raw model、optimizer、scheduler、完整 EMA、各 rank RNG、epoch/global step 和数据位置，再按显式执行版本迁移恢复。`epoch_resume.py` 当前严格绑定源码和配置，并仅支持 epoch/pending-evaluation 边界；不得声称现有工具支持无损任意步切换，也不得修改旧 `complete.json` 或跳过来源检查。若没有已验证迁移工具，先实现并验证完整状态保持的迁移，不能仅从 `latest.ckpt` 的 EMA 模型冒充续训。旧 run 与状态保持不变。

先运行 `PYTHONPATH=implementation python -m unittest discover -s implementation/tests -p test_perf15_execution.py -v`，再在 BPP 原环境执行现有 temporal visual、CRPA、共享梯度回归。CPU通过数不能代替CUDA测试。使用同一个真实 batch100 逐项对照 retained128 参照的输入、增强、loss/分母、梯度、AdamW/EMA、随机状态和模块调用数；检查 forward+backward 期间视觉模型没有额外重算。检查最长提示和最多唯一帧批次，不以单一batch显存成功代表全数据安全。

通过后分别记录无profiler连续计时与少量CPU/CUDA trace；逐rank对齐更新区间，报告median/mean/P90、allocated/reserved/peak及kernel间隙，不把主机前后向时间等同于GPU持续计算。正常六卡保留模型、输入和损失。是否达到三倍BPP预算按同基线全程训练时间核算，不能把历史3.5秒门槛自动改称三倍预算。不得承诺已经降到2秒或GPU达到90%。


> 版本：**TSBPP-EXPERIMENTS-20261006-CRPA-REFSCALE-3.0**。配套规范：[`TS_BPP_Method_Theory_Implementation.md`](TS_BPP_Method_Theory_Implementation.md)。
> 与方法文档共同变更 ID：**MCR-20261005-CRPA-02**。用户已批准 W-CRPA、固定最后一个 EMA checkpoint、扩展主要 Chain primitives 的 recovery data collection。
> 基线源码：`48cf6bef40ec2e1ba297b2be14f402b6726f4b7b`，review 分支 `review/effect-progress-contract-20261005`。本版是执行规范，不是已完成训练/采集报告。
> 当前仅执行 LIBERO / LIBERO-Gen；DrawAnything 为停止执行的历史设计。旧完整主文档按原 blob 保存至 [`research/archive/20261005_before_crpa_contract_sync/TS_BPP_Experiment_Execution_Playbook.md`](research/archive/20261005_before_crpa_contract_sync/TS_BPP_Experiment_Execution_Playbook.md)。归档保留全部细节，但与本版冲突的旧指令不再生效。

## E0. 首先遵守的边界

### E0.1 目标和已批准变更

我们不是要让辅助loss非零，而是提高两个能力：**任务要求与示范实现路径的功能性分离**，以及**实际失败后的要求重新定位和闭环恢复**。保持 BPP 感知基础、FiLM-CNN decoder、原动作表示与正式训练预算；完整 TS 模块保留。

W-CRPA从同exact-task独立成功示范学习内容对应，并产生弱定位、共享变化边界和端点crossing目标。W-static保留为旧诊断；P-I/P-S为单列特权训练诊断；不能自动替代W目标。所有新增对齐/进度分数首先是模型量，不是已知物理真值。

方法、监督、输入、对齐拓扑、推理控制、数据或预算变更必须同步两份根文档。遇到严重不确定项，停止受影响操作并报告，不得自行删除模块、补unknown=1、改变成功标准或用oracle让机器人动起来。允许继续独立的只读检查和不受影响测试。

### E0.2 证据与结果用语

`implemented`、`unit_passed`、`real_batch_passed`、`trained`、`rollout_evaluated`、`scientific_claim_supported`分开。旧分支测试不能自动继承到新commit。合成样例不是物理数据；未执行不得填0%作为实测结果；单个非零梯度不是学会。

不得修改官方数据、删除失败trial、force push、在运行冻结目录热改代码、开付费外部计算或真实机器人实验。采集/发布/训练使用新版本目录，保留command、stderr/stdout、exit code、hash。当前可用卡与进程需在SSH端实际检查；本手册不声称能读服务器即时状态。

### E0.3 本轮已知实现问题

| ID | 已有证据 | 下一步与禁止事项 |
|---|---|---|
| NUM-01 | 原函数提取复现masked CE NaN；补丁消除0×(-inf)并排除无保留target质量行 | CPU函数级回归通过；完整源模块/GPU待验；不能关闭所有mask |
| NUM-02 | effect_weight可选路径为[B,1]而consumer要求[B,J] | 补丁显式广播并回归；reference不适用仍为零权重 |
| NUM-03 | W辅助损失只有prompt节点mask，缺少真实query/evidence eligibility | 补丁与既有P路径对齐；无效query不进入loss、分母或校准 |
| NUM-04 | .float()未阻止外层autocast把投影/DP矩阵乘法降到BF16 | 显式FP32 scope，CPU autocast及tiny枚举回归；CUDA待验 |
| DOC-01 | 旧方法的centroid NCE、边缘乘积boundary公式与当前代码不一致 | 本版已按实际soft CE/exact joints同步；不宣称所有代码已验证 |
| EVAL-01 | 校准raw rows未落盘，部分来源/logits不可追溯 | 补丁保存flattened rows、source reports与SHA；新增详细数组仅eval生成 |
| EVAL-02 | 不可部署时未rollout却返回零成功分数 | 补丁保留拒绝部署，但返回not_run、0 evaluated trials与null成绩 |
| DATA-01 | correction-only BC不保证含失败尝试前的因果reference | 检查source映射与历史前缀；缺失如实mask，不能复制父示范标签 |
| SCI-01 | 端点crossing是因子化弱近似；低entropy不证明真实匹配 | 用独立负控、P-only审计和闭环验证，不把学生吻合自己当真实性 |

### E0.4 本轮补丁交接：ENG-20261005-CONTRACT-03

源基线固定为 `451175016b217e818f50153977c03fcb274fe006`。本轮会话未提供远端提交工具；使用配套 `TSBPP_contract_fixes_20261005.zip` 的 `apply_review_fixes.py` 对锁定文件做精确替换，不在训练冻结目录热改。它同时更新本文件与方法主文档，不只新增旁路笔记。

实际本地证据：39项CPU回归通过（27项CRPA数学/损失，6项实际新日志辅助函数，6项实际辅助方法配合synthetic doubles）；旧代码只有函数/类提取，不是完整repository或native policy。源码片段、变更before/after、测试stdout、环境与scope随包保存。不要将此数目改写为服务器测试通过数。

SSH代理有限执行顺序：

1. 在干净独立worktree中检出基线；先运行补丁 `--check`。版本、blob或锚点不匹配直接停，禁止模糊套用或覆盖本地工作。
2. `--apply` 完成全部文件预检、语法检查后应用；保存application receipt和diff。它不提交Git、不推送、不启动训练。
3. **清除所有 `TSBPP_REVIEW_*_SOURCE` 环境变量**，在真实仓库/原BPP依赖下运行新增测试和原CRPA、structured training、calibration/evaluation回归。不得在服务器继续用function-extraction fixture冒充完整模块。
4. 真实W batch先做一次零更新forward/backward：保留原target/reference，检查各loss有限、denominator与实际eligible rows一致、invalid rows无梯度、正常分支梯度可达。没有合法支持就报告，不造标签使loss非零。
5. 固定模型的VAL校准检查两个JSON均存在、raw receipt hash可复验、W/P来源明确。校准不通过时验证未执行score=null；不要切到任意阈值让机器人执行。
6. 以上工程项通过后进入原计划的短健康训练和step-time测量，不追加“先胜过SOTA”等开训前置条件。不因本轮测试通过就直接宣布最终方法交付或恢复成功。

本轮不改：final-EMA、Chain7/Combination13、单query与稀疏视觉、完整模块、loss系数、CRPA对齐拓扑、P/W分离、控制状态机。失败前缀DATA-01和weak crossing的科学有效性SCI-01仍待真实数据/实验核验，不能用数值修复替代。

### E0.5 ENG-20261005-PERF-08：性能修复与有限验收

源基线 `c80a695b56f442ea430044f89ce2856e3defe6ad`，补丁包 `TSBPP_perf_exact_c80a695_20261005.zip`。优化单微批联合反传、三对齐复用、反对角线 DP/精确 joint 分块、progress pooling/content target batching、梯度诊断合并回传；保持三提示/全部损失/现有分母与 rank-mean 语义。不要把本包当作新的方法消融或已测服务器速度。

**本地已执行与未执行分开：** 本包提供精确 posterior 新内核的独立路径枚举、scalar 参照及梯度检查；原 logical/triplet 路径采用锁定源函数摘录配合显式小模型/数据替身；新的诊断模块直接执行。另有真实两进程 CPU/Gloo、不同 rank 效果支持及两次 optimizer 更新对照。它们不是完整 BPP/LIBERO 训练。CUDA 专项在本地无设备，明确 skip；完整 native 小模型测试已提供，但本地缺原 BPP 依赖，未运行。精确数量以包内 JSON/stdout 为准，不把旧133项或服务器结果累加为本轮通过数。

执行顺序：

1. 保存当前完整可恢复状态，在独立干净 worktree 检出锁定基线；不要热改后台训练冻结目录。本包默认 `--check` 只读；全部 blob 与锚点通过才 `--apply`。
2. 清除 `TSBPP_PERF_LOGICAL_EXCERPT`、`TSBPP_PERF_POOL_EXCERPT`、`TSBPP_PERF_TRIPLET_ORIGINAL`、`TSBPP_PERF_TRIPLET_PATCHED`。在已建立 BPP 环境中执行 `implementation/tests/*performance*review.py` 及交接文档中的精确测试命令；服务器不使用本地摘录模式冒充真实源模块。
3. Fixed real A/B/C + query batch: compare fast execution against independent full-graph weighted joint backward using identical inputs, augmentation, noise and initialization. Keep the original gradient/update tolerances. Check complete losses, effective denominators, gradient support, raw/clipped gradients, optimizer and production EMA. Preserve the old fast-off comparison as recorded numerical drift; it is not a requirement to reproduce that finite-precision trajectory. Confirm one query forward, zero dynamic VJPs/injections and exactly three triplet alignments. Keep all source, valid/unknown and causal checks.
4. 实际 CUDA BF16+DDP 小规模等价测试，随后有限长度的无 profiler 稳态计时（例如10步预热后30步，记录每步及 p50/p90，prompt 长度分布必须相同）。再只抓少量 CPU/CUDA profiler trace 定位，不把 profiler 开销加成正式步速。
5. 对照原BPP时匹配硬件、实际world size/global batch、数据、epoch、最后EMA，以及是否包含初始化/验证/最终rollout。新增recovery数据同时给予所有same-data对照。相对原normal BPP及same-data BPP两种时间都报告。

**不是全部瓶颈已经修完：**

- `num_workers=0` 的数据读取仍未重构。本代码的 `__getitem__` 使用 torch RNG 选择 prompt/query；直接加 workers 会改变随机序列，HDF5句柄生命周期和epoch重建也必须审查。应先固定同一批source计划比较 workers0与workers>0 materialization，原采样分布和来源不变。正式采用前明确worker种子/epoch/rank策略；不能声称任意worker调度下与旧全局RNG逐位相同。当前workspace拒绝persistent workers，不能仅为了速度把该保护删除。
- DDP 仍保留已测的完整反向后rank-mean。新单微批路径减少图遍历，但没有自动恢复通信与反向重叠。直接打开native同步而保留手工all-reduce会重复归约；共享frontier外部VJP也会影响unused参数判断。后续应独立比较原归约与经验证的全图/分桶重叠方式，不能只开 `async_op=True` 就称为问题已解决。
- 六卡更慢不等于纯通信慢。记录各rank的数据等待、prompt长度、对齐耗时、backward结束时刻、通信开始/结束；同步等待可能来自最慢rank的数据或较长示范。
- 本补丁没有承诺15.54秒降为2秒。用户的完整训练≤BPP3倍仍是预算约束；未实测达标不能开一轮数天的“正式训练”。若等价优化后算法本身仍超预算，再提出改变C/辅助频率等方法级方案。

### ENG-20261006-PERF08-JOINT-REF-01: approved numerical acceptance reference

The user approved ordinary weighted joint backward as the reference for the
single-full-local-microbatch fast path on 2026-10-06. Gradient and update tolerances
are unchanged. Old-general-versus-fast drift is retained as measured execution
drift, not claimed to preserve the old finite-precision update trajectory.
The original BF16 comparison failed at 52 parameter coordinates; the independent
small native direct-joint comparison passed with max parameter difference 1.86e-9.
The two imported native CPU/CUDA BF16 acceptance tests now pass against the direct
reference. A real LIBERO TRAIN batch100 also passed loss/support, raw and clipped
gradient, AdamW parameter and production EMA checks with the same tolerances.
Maximum parameter/EMA difference was 5.89109e-5; no coordinates failed.
Six NCCL ranks on GPUs 0-5 each completed 40 optimizer/scheduler/EMA updates.
After ten warmup updates, thirty measured maximum-rank update intervals had
median 7.96424 s, mean 8.36849 s and P90 9.90890 s. This misses the user's
2-3.5 s/update requirement; formal long training remains stopped.
A separate single-GPU phase profile measured serial CPU data assembly at
3.05-3.34 s and logical forward/backward at 4.15-5.11 s for three post-warmup
updates. Inclusive module CUDA event spans contain host-induced idle gaps and
must not be summed or called GPU kernel busy time. Progress encoder parent
forward hooks do not cover its directly called methods; absent events do not
mean zero work. Single-GPU profiling does not measure distributed communication.
Receipts: log/2026-10-06/perf08/real_batch100_acceptance.json and
log/2026-10-06/perf08/six_gpu_benchmark_summary.json. These are engineering
acceptance results, not evidence of learned weak targets or rollout success.

### ENG-20261006-PERF13-FUTURE-01: user-approved future execution default

The user approved retained visual activations for subsequent new training on
2026-10-06. Main-source StepVisualBatch.encode now directly executes the same
frame chunks without visual activation checkpoint recomputation. Preparation
freezes this main implementation into each new run and binds its source hashes.
The adopted file is exactly the tested PERF13 candidate, SHA256
e8d18de8d6d98f6b6f2efa7b6281cc3dbd3f98def13f2d48a778cc4aed4ebb1c.
No input, augmentation, module, loss, supervision, training budget or final-EMA
rule changes. The historical chunk-size setting still controls visual batching.

The earlier 15-percent adoption criterion no longer determines the default for
future new runs: this is an explicit user decision after the measured 8.72-percent
median reduction and 68.80-GiB peak allocation were reported. These are two-rank
measurements; six-rank retained-activation throughput is not yet measured.

The ongoing PERF12 six-rank run remains on its original frozen checkpointed
visual source (SHA256
4b172129d5bd9e9566a7d9705878142c849727725fad6237f21121442cd7b2c5).
Do not change that frozen source or migrate its recovery identity. The previous
PERF13 rejection below is preserved as historical evidence.

At 2026-10-06 16:46:55 Asia/Shanghai, all six ranks had completed 2,296 of
4,354 first-epoch updates. The latest 100 aligned maximum-rank intervals averaged
3.19394 seconds (median 3.17441, P90 3.46112). Remaining optimizer time was
estimated at 6,573 seconds, with completion near 18:36 Asia/Shanghai.
Validation and state/checkpoint saving follow; their first-epoch durations have
not yet been measured and are not included in that optimizer-only ETA.

### ENG-20261006-PERF13: retained-activation candidate not deployed

On spare GPUs6/7, visual activation retention passed the unchanged real TRAIN
batch100 numerical, source, augmentation and end-RNG checks against the frozen
PERF12 checkpoint implementation. Each version completed 100 actual updates
on two NCCL ranks; after 60 warmup updates, median time decreased from
3.29748 to 3.00978 seconds (8.72 percent), mean from 3.31411 to 3.00941
(9.19 percent), and P90 from 3.89731 to 3.56716 seconds. Peak allocated
memory increased from 26.96 to 68.80 GiB. All 200 aligned rank updates used
identical prompt/query sources, target counts and visual augmentation/frame counts.

This misses the predeclared 15 percent median/mean reduction criterion, so
the candidate is not deployed. The running six-GPU PERF12 training was not
interrupted and had 1,867 updates per rank at the decision snapshot. The main
visual source retains checkpointing; the tested candidate is isolated as
evidence. Two-rank global batch200 timing is not six-rank production speed.
No scientific module, supervision, threshold, coefficient or epoch changed.

The expanded regression invocation had 90 passes and two errors in the same
legacy two-prompt fixture. Both errors reproduce on the frozen original;
the entire repository is not claimed test-clean. Full results and failed
setup receipts are retained. Details:
log/2026-10-06/perf08/PERF13_visual_activation_storage.md and
perf13_visual_storage_comparison.png.

### ENG-20261006-PERF12-SOURCE-02: bounded CPU materialization concurrency

The canonical one-worker/visual-chunks128 benchmark completed 100 updates per
rank, with 60 warmup and 40 measured intervals: median 3.21629 s, mean 3.30109 s,
P90 3.57532 s and range 2.81894-4.56177 s. Nine measured intervals exceeded
3.5 s. This historical execution candidate missed the P90 budget.

The selected main-module execution uses two spawned CPU workers per rank and
epoch to serve only the existing prepared-loader lookahead. Parent source
selection, RNG sequence, iterator advancement and future-result order remain
unchanged. Each worker has an independent source snapshot/HDF5 pool; CPU context,
pinning/H2D, CPU-only guards and shutdown are retained. A six-rank canonical
fixture passed exact GPU payload and CPU/CUDA RNG, pinning, padded end flags,
two refreshed native epochs and explicit partial-iterator closure. The validated
numerical comparison uses original chunks64 and selected chunks128, preserving
loss/support/gradient/AdamW/EMA tolerances, physical evidence, augmentation and
end RNG. Host timestamp partitions add no CUDA fences and are not isolated
GPU stages.

The complete selected six-rank benchmark performed 100 optimizer, scheduler and
EMA updates per rank. Excluding 60 warmup updates, maximum-rank update median was
3.1987613 s, mean 3.2062273 s, P90 3.4369531 s and range 2.7564096-3.6766808 s.
Three of forty measured intervals exceeded 3.5 s. P90 is within the requested
budget; this is not a guarantee that every update is below 3.5 s.

Fresh formal W-CRPA Chain training started in the background on physical GPUs
0--5 at 2026-10-06T06:40:25Z, using frozen source de35cf5, per-rank batch100,
seven native epochs and the fixed final full-model EMA protocol. At
2026-10-06T06:44:25Z, all six ranks had completed 16 actual optimizer updates
with finite losses, in epoch zero. Benchmark parameters were not resumed.
The successful benchmark and frozen formal implementation package hashes
match. Model, optimizer, training and selection configurations match the prior
formal configuration; execution chunks, source version and run paths are
recorded separately. No scientific input, objective, supervision, threshold,
loss coefficient or epoch changed. Formal steady-state speed, convergence,
calibration and closed-loop success are not established by this startup receipt.

Evidence: log/2026-10-06/perf08/PERF12_two_source_execution.md,
six_gpu_two_source_visual128_benchmark100_v1_summary.json,
perf12_formal_config_diff.json, perf12_formal_start_receipt.json and
perf12_timing100.png. Run:
 /data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu.

### Formal run: first 100 actual updates

All six production ranks completed at least 100 actual optimizer updates;
training continues in the background. Using the native runner's existing
wall-clock timing and excluding updates 1--60, the maximum rank across
updates 61--100 had median 3.1595410 s, mean 3.1863174 s, nearest-rank P90
3.4261456 s and range 2.8029397--3.6604190 s. Two of forty updates exceeded
3.5 s. This independent production observation agrees with the bounded
benchmark's scale; neither result guarantees every update below 3.5 s.

The native timer measures previous optimizer/EMA end to current optimizer/EMA
end, including the previous callback/logging and current data, forward and
backward work. It introduces no diagnostic fences. It is distinguished from
the synchronized bounded benchmark timer. At update100 all six ranks had
finite model-group gradients and finite losses, from 0.7536221 to 0.8100024.
No epoch was complete; decreasing training loss is not closed-loop success.

Receipts: log/2026-10-06/perf08/perf12_formal_100_update_observation.json and
perf12_formal_100_update_observation.png.

### ENG-20261006-PERF11-SOURCE-01: separate CPU source execution

The main source now uses one spawned CPU source worker per rank and epoch.
Native prompt/query planning and RNG draws remain in the parent, using the
existing Accelerate lookahead; pinning and H2D remain on the parent. The child
receives the immutable source snapshot once, inherits the actual parent CPU
thread count, and materializes fixed plans without CUDA/NCCL. Two real batch100
CPU payload comparisons passed exact equality and unchanged parent RNG checks.
A six-rank fixture passed two refreshed native epochs, full GPU payload and
CPU/CUDA RNG equality with zero tolerance, 67 pinned leaves, padded end flags
and worker closure. Its earlier mismatched-CPU-thread failure is preserved.

The complete 100-update six-rank process probe (60 warmup, 40 measured) had
median 3.25345 s, mean 3.32128 s, P90 3.76123 s and range 2.77040-3.89744 s.
Ten measured intervals exceeded 3.5 s; the P90 budget remains unmet. A fresh
canonical-module fixture additionally proved explicit partial-iterator closure
and joined exitcode-zero workers on every rank. Four existing focused source
tests passed. Visual execution chunks128 are undergoing a separate numerical
comparison against original chunks64, with physical-evidence/augmentation/RNG
assertions and unchanged loss, gradient, AdamW and EMA bounds. No scientific
module, supervision, threshold, coefficient or training epoch is changed.
Formal long training remains stopped until the execution budget is verified.

### ENG-20261006-PERF10-INDEPENDENT-POOL-01: equal-support evidence readouts

State and transition windows retain the original predicted boundaries, causal
source masks, selected token order, positional keys, gated local values and
log-gate attention bias. Only windows with equal selected token counts share
the independent batch axis. Attention does not mix evidence between windows.
Positions are gathered before grouping to avoid retaining full window/token
position arrays. Empty windows preserve the original zero readout and zero
query/local/gate contribution; no learned-query substitute is introduced.

Twenty focused regressions passed on the server: the original seventeen prompt
structure contracts and three grouped-pooling cases. The reference uses the
original serial MHA expression. CPU double and actual CUDA BF16 checks cover
one-layer state and two-layer transition outputs, losses, input/layer gradients,
AdamW and entirely empty support. The original log-gate formula casts to FP32,
so only the CPU double gate-gradient check uses an explicitly declared finite
precision bound (8*FP32 epsilon, scaled by reference gradient magnitude).
Other double checks remain at 1e-10 and native CUDA/update tolerances are unchanged.
The initial test-assumption failure is preserved separately.

A real TRAIN batch100 passed ordinary weighted joint-backward checks: no raw or
clipped gradient, parameter or production-EMA coordinates failed. Maximum
parameter/EMA difference was 5.95326e-5. This verifies the complete model update,
including selector parameters omitted from the local pooling optimizer fixture.
A fresh six-rank benchmark completed 100 optimizer/scheduler/EMA updates per rank.
After 60 warmup updates, 40 measured maximum-rank intervals had median 4.40575 s,
mean 4.45163 s and P90 4.73013 s (range 4.02284-4.91953 s). The previous 4.54479 s
median belongs to PERF09. This candidate still misses the 3.5 s/update limit.
A separate 75-update six-rank phase diagnostic uses CUDA fences and is not a
normal-throughput benchmark. Its reduction interval includes packing and rank
waiting; its batch interval includes callback tail, loading, pinning and H2D.
This diagnostic completed 75 updates. In updates 61-75, selecting the maximum
whole-step rank and retaining that same rank's timeline gives mean phase times
of 0.13819 s batch-ready/H2D, 3.87344 s forward/backward, 0.31166 s gradient mean
and rank waiting, 0.16502 s diagnostics and 0.07038 s optimizer/scheduler/EMA.
The forward/backward span includes host dispatch and waits. A one-update rank-zero
CPU/CUDA trace after 60 warmup updates completed, with 65 updates on all ranks.
The profiled update has 75,681 kernels and CUDA activity union 1.23794 s within
a 5.24164 s first-to-last GPU span. This is profiler-affected diagnostic evidence,
not normal GPU utilization or a replacement speed measurement. A separate band
fusion prototype compares original lattice outputs and score/drop gradients;
it is not production code. The raw 205 MB trace stays on the server.
Formal training remains stopped pending the remaining execution bottleneck.
No method, supervision, target, threshold, loss coefficient or epoch is changed.

### ENG-20261006-PERF09-SOURCE-EXECUTION-01: bounded loading and chunk execution

Grouped comparison-reference reads use the existing native grouped reader,
preserving source identities, row order, masks and causal reference plans.
Equal-length prompt chunks are stacked only along the independent batch axis;
local attention still operates within each chunk and global attention retains
the original joined topology. No chunk, layer, history, prompt or loss is removed.

Training source selection remains on the prepared-loader thread in the original
RNG order. An immutable source plan is materialized by one CPU reader thread.
The resolver uses the Accelerate loader's existing lookahead without advancing
extra indices. It pins the resolved tensor tree using the configured native
CUDA pinning rule before device transfer. Worker count for planning remains zero;
augmentation and model execution remain on the training thread. Pending work is
closed on iterator completion; exact mid-epoch resume is not claimed.

Seven focused CPU/CUDA regressions passed, including checkpointed chunk loss,
input/parameter gradients and optimizer updates, grouped dense/sparse references,
RNG-free materialization and prepared-loader source/RNG/end flags. A real TRAIN
batch100 passed the independent ordinary joint-backward reference at unchanged
tolerances: zero mismatching raw/clipped gradient, parameter and production EMA
coordinates; maximum parameter/EMA difference 5.90575e-5. Actual CUDA transfer
checks found all 67 tensor leaves pinned in each of two resolved batches.

Six NCCL ranks on GPUs 0-5 each completed forty full optimizer/scheduler/EMA
updates. After ten warmup updates, thirty maximum-rank intervals had median
5.10721 s, mean 5.46701 s and P90 6.81604 s; range 4.11058-7.92827 s.
Intervals decreased during the run, so this is not claimed settled throughput.
The requested 2-3.5 s/update budget remains unmet and formal training is stopped.
A fresh bounded 100-update measurement completed on all six ranks. After sixty
warmup updates, forty maximum-rank intervals had median 4.54479 s, mean 4.56483 s,
P90 4.93464 s and range 4.05943-5.09812 s. Each optimizer and EMA reached step100.
This later window is more settled, but remains above the requested speed budget.
No epoch completed and no formal training restart or task-success claim is made.
Six-rank uneven-loader regression also passed on synthetic native source data:
thirteen outer batches padded to eighteen across six ranks, two full epochs,
exact source/input and CPU/CUDA RNG comparison with intervening training draws,
real pinned tensor leaves, original last-batch flags and executor close/recreate.
This fixture does not itself validate real A/B/C supervision or model backward.
Existing broader fixture failures are retained; the repository is not claimed
globally test-clean. No method, target, loss coefficient, threshold, epoch,
three-prompt rule or final-EMA protocol changes are part of this revision.

### E0.6 科研验收：不让辅助机制替代核心问题

核心结果必须回答两个问题：A/B是同要求不同合法实现时，替换提示是否不再强迫原路径；当前动作没有产生预期结果时，是否正确重新读取未满足要求并完成纠正。

固定最小研究对照表，不把它们全变成首次更新前置条件：

| 对照 | 隔离什么 |
|---|---|
| 原BPP，同正常数据 | 新机制相对原输入组织的价值 |
| BPP+同recovery数据/同额外监督 | 排除新增数据或普通完成头的收益 |
| TS pair对应 + A/B行为一致性 | 核心跨实现约束 |
| 上项再加第三提示cycle | 测C的独立贡献与计算代价；需要批准后才执行消融配置 |
| 相同要求换路径；相同场景换真实不同要求 | 排除actor忽略prompt使L_inv虚假下降 |
| 同类动作成功/失败；未见幅度与自然失败 | 排除“动作做了=效果发生”及collector模板捷径 |

不要把“BPP一定按示范时间推进”写成基线缺陷；原BPP已经是当前观测驱动cross-attention，而且同任务跨示范BC本身有泛化压力。我们的可证伪增量应是失败与路径变式下的读取/执行准确率，而非首次发明跨示范学习。

本次数学风险附注：20个零boundary logits的noisy-OR在原clamp下可出现全部零梯度，CPU合成记录在包内 `tests/cpu_kernel_measurements.json`。仅在既定真实batch检查实际截断率，不改公式，不把该合成例当作旧训练失败根因。若实际存在大面积饱和，另行提出保持区间事件目标的数值修订，不采用固定阈值补丁。

## E1. 源码、环境和开工记录

### E1.1 固定版本与不破坏现有代码

原生BPP锁：`ec29e62dde999ac3423df7d99a773c1dd28b480e`。VGGT锁：`a288dd0f14786c93483e45524328726ab7b1b4ce`。实际TS运行使用验收后的新commit，而不是盲目追main。保存：

```bash
# 在实际 TS-BPP 仓库根目录执行；不执行 reset --hard / clean -fd
git rev-parse HEAD
git status --short
git submodule status --recursive
python --version
```

完整阅读两份根文档；核对触及的BPP tokenizer、visual encoder、normalizer、UNet、workspace、runner和collector调用链。记录已读范围与未读范围，不伪造全仓read_complete。

### E1.2 SSH环境前检

核实BPP环境与LIBERO、robosuite、PyTorch、torchvision、timm、diffusers、accelerate、h5py、NumPy、Hydra实际版本；保持项目已有可工作环境，不自行升级至最新版。确认CUDA/驱动、GPU空闲/显存、CPU/RAM、磁盘余量、存储带宽、renderer。只读记录 `nvidia-smi` 和进程归属，不杀未知任务。

`LIBERO_CONFIG_PATH`指向本run独立配置；验证datasets、BDDL、assets、init_states路径，不改用户全局配置。EGL/OSMesa可否工作以真实reset+step+两相机图像为准。正常环境step失败与policy失败分开。

### E1.3 源文件依赖表

CRPA：`progress_alignment.py`、`prompt_tokenizer.py`、`structured_obs_encoder.py`、`prompt_structure.py`、`structured_training.py`。

训练：`joint_configuration.py`、`joint_task_batching.py`、`canonical_joint_batch.py`、`logical_batch_gradients.py`、`joint_workspace.py`、`native_training_workspace.py`、resume/checkpoint模块。

推理：`belief.py`、`structured_runtime.py`、`structured_inference.py`、`stage_lookup.py`、`libero_joint_runner.py`、`libero_epoch_evaluation.py`、`runtime_calibration.py`。

先查实际路径及签名再调用，不能凭文档中一个NEW名称幻想存在API。

## E2. 数据是否够用：分别回答每一项

用户已有BPP发布数据与LIBERO仿真。项目历史Chain配置为311个训练任务、每任务20 TRAIN/5 VAL，共6220/1555 normal demos；这是**预期快照规格**，实际任务数、UID、源fingerprint与损坏率仍以此次manifest审计为准，不声称已重新扫描全部服务器数据。

| 要验证的内容 | 已有数据可以启动什么 | 尚缺什么 |
|---|---|---|
| 原BPP BC复现 | 正常示范与原动作目标 | 正确版本/时间/normalizer/环境验收 |
| CRPA数学/训练启动 | 同任务多条成功候选；可先pair，再triplet | 真实来源独立性、同任务过程可交换、实际匹配质量 |
| 必要/冗余分离 | 有实际路径差异的同exact-task示范 | 排除复制/重渲染，直接prompt swap及要求差异反例 |
| Verifier普通进度比较 | 因果reference/current成功过程 | 各primitive可辨别效果、负例、未知支持和实际梯度 |
| 失败恢复actor | 正常数据可能有局部泛化 | 真实失败状态到有效纠正的BC，不能由成功轨迹尾部假造 |
| 已完成效果丢失后重新定位 | 正常success序列不足以覆盖 | 真正回退/掉落/部分执行数据及同预算闭环测试 |
| 障碍下路径替换 | 原waypoint多样性仅部分支持 | 真碰撞体、可行替代路径和同数据baseline |

**结论是分任务的：可用原数据开始CRPA实现与学习验证，不需要先采齐全部恢复数据；但不能据此宣布恢复和因果必要性已经有充分监督。**

每个episode建立：task UID、原始parent/source family、role、demo key、frames/actions长度、相机/本体字段、action rep、真实时钟资格、成功来源等级、是否error_correction。跨目录相同原始轨迹必须同source family；TRAIN/VAL/TEST按family隔离。

## E3. 时间与真实因果证据

### E3.1 不凭文件名猜before/after

原source转换、post-action存档与实际控制顺序可能不同。复用已审计R1 causal contract，不重新猜统一+1。存档obs[k]是否对应action[k]之前/之后，应由已有源码与真实状态回放证据支撑。

新恢复轨迹完整保存T个实际actions、T+1个observations、action前/后时钟、controller状态来源、native reward/done、audit state。注册到R1 canonical时明确predecessor与logical action target的映射。

### E3.2 reference规则

reference来自同episode已经发生的实际观测，不按正确阶段挑选，不从另一条成功demo伪造过去。若adapter只保留suffix，reference不能越过可读历史边界。训练抽样覆盖短长间隔；推理模型attempt reference与随机训练reference的差异须单列评估。

`r<t`不等于“g_i前提一定成立”。同帧重复、同一证据被多次消费、future query窗口、跨reset拼接均拒绝。prompt可读完整演示，query只读已经发生部分；两种时间权限不能混。

### E3.3 终帧与载荷支持

末帧RGB存在但后继sim state缺失时，W可使用实际RGB；P条件未知，不提前把标签移动过去或用前帧补齐。节点多帧上下文横跨条件翻转，不等于该节点锚点同时必须满足两个冲突条件；P-I/P-S保持独立明确语义。

检查有效完成观测是否真正进入某state/transition载荷、端点附近峰值是否被提取规则丢弃、source masks是否重复/丢帧。源索引无错不代表节点语义正确。

## E4. Split、fixed-final EMA与公平协议

### E4.1 R0与R1

R0保留原BPP配置/选模规则用于忠实复现，标明test-side selection。R1所有方法完整训练后固定最后一个全模型EMA：Chain7 epochs、Combination13 epochs。**没有epoch selection，也不根据VAL loss选择。**

R1训练内关闭task rollout选模；validation可记录健康度。`checkpoint.topk.k=0`，不保存/挑选best epoch。最终 `latest.ckpt`须通过epoch与EMA发布证据验证，名字叫latest本身不证明是final或EMA。raw fullstate用于resume，finalEMA用于评估，禁止混用optimizer状态。

准备回执应明确：

```text
checkpoint_policy: fixed_final_epoch_ema
epoch_selection_metric: null
test_used_for_epoch_selection: false
validation_recovery_used_for_epoch_selection: false
full_budget_completed: 按实际更新/epoch核验
```

### E4.2 固定模型后的校准

只对已固定final模型做允许的VAL校准，不回退到其他epoch。W与P分别使用各自目标来源。W自己生成的fractional targets只能校准weak-target agreement；不能把该阈值标为有独立物理认证。P用于选择阈值/超参时必须标P-assisted calibration/tuning，即使没有进入推理特征。

校准失败保留final checkpoint，记录 `not_deployable` 与实际未执行trials。不能用固定0.5恢复动作，再将结果作为完整正式TS。绕过门控的运行只作明确diagnostic。

### E4.3 数据与训练公平性

normal prompt pool保持固定20/5角色。额外recovery只进入TRAIN query，不进prompt、VAL或TEST。所有对照使用同一hash-pinned新增数据。总epoch相同不等于总step相同；新增数据后的steps、样本数、GPU数、effective batch、LR缩放和总时间都列出。

TEST prompt作为测试时任务描述是允许输入，不等于可在训练中使用其动作/状态。TEST上的物理触发器只作预注册评估干预，不给policy阶段信息，也不得在比较各policy前后按OURS成绩挑case。

## D0. 新增数据的统一要求

每次采集保存：task/BDDL/source demo与hash、collector commit、各随机seed、动作命令/实际执行、pre/post观测和时钟、RGB/本体、完整audit state、native reward/done、intervention与retry时间、reset记录、valid imitation mask、最终status、所有失败原因。

仅有改动作而没有真实env.step的新观测不合法。物理state允许用于离线专家与审计，但使用范围单列。所有同parent分支同split。采集yield按尝试总数计算，不只统计保留成功数据。

主训练预算不能因为collector循环无限增长：先每family smoke，再按固定task/seed清单做yield测试；扩大前按实际新增动作数估算训练成本。已有数据能满足pair差异就优先复用，不为“必须新增”重复采相同轨迹。

## D1. DrawAnything成功变式：历史归档

当前不执行。旧生成器、pen-up/pen-down过程要求与Draw预算完整保留于归档，不转用为LIBERO标签，也不把Draw案例写入当前主结果。

## D2. DrawAnything恢复：历史归档

当前不执行。不能借Draw可恢复canvas的设定假设LIBERO可任意回滚世界，也不能据此设计sim teleport恢复。

## D3. 同任务成功路径变式与pair资格

### D3.1 先审原有20条示范

exact-task不变，选不同parent/source fingerprints的正常成功示范，量化EEF路径、停顿、绕行/中间位姿差异。native tasks中明确要求的对象角色、顺序、接触模式不能被当作自由style。不同初始布局不等于同场景反事实；同时报告这些变化，不把全部轨迹差都归因于冗余路径。

pair manifest供sampler使用，不能把task UID输入CRPA。每primary记录可用独立候选数；triplet需要两条额外不同源组，不能同一轨迹两个视角充数。当前正式triplet配置使用 `pairs_per_prompt=2`，但逐batch实际是否有三条来源必须审计。pair-only和triplet覆盖分别报告。

### D3.2 必须补采时

复用BPP `TaskDemonstrationGenerator` 的实际 `move_from_to`、`move_and_grasp_object`、`move_and_place_grasped_object`、relative grasp/waypoint接口。先查固定源码，不编造 `generate_equivalent_prompt()`。

改变可替换的中间waypoint/速度，保持exact task目标和必要过程；每step真实仿真并渲染，独立最终goal审计。不要对旧图像配新动作，不要让终点成功掩盖要求顺序变化。Open/TurnOn/Touch不是原 `complete_stage` 的通用current-state专家，不能直接把grasp/place调用泛化过去。

### D3.3 对比实验的正反两面

固定query+history+diffusion随机数，换同任务可替换prompts，测动作分布敏感性与成功；换真正不同目标/要求的prompt，模型应保持敏感。仅同任务输出更相似不能排除policy忽略prompt。必要顺序不同但同终点的场景需要独立证据，不能随意作为正pair。

## D4. Chain主要primitive恢复数据

### D4.1 实际支持范围

原生生成器对grasp/place有current-state scripted controller。Open、TurnOn、Touch→Place（push）主要依赖成功action replay。当前扩展以**first requirement**为采集切入点；metadata显示任务包含某primitive不等于能在任意阶段/失败状态恢复。

| family | 现有/拟验证执行途径 | 合法记录 |
|---|---|---|
| grasp/place | missed grasp、transport drop后原生专家重试 | 真实失败→纠正→最终task成功 |
| Open | 原successful segment的under-act→未缩放segment重试 | 未打开/部分打开的真实状态，不reset |
| TurnOn | under-act→原segment重试 | 原生状态实际未实现，再真实实现 |
| Push | Touch→Place定义下under-act→原segment重试 | 真实未到目标，再恢复到合法目标 |

这不是万能恢复专家。under-act replay只能支持这一failure分布内的采集假设；retry实际成功率待仿真验证，不保证脚本生成成功。

### D4.2 每family的连续采集

pick/place复用 `tools/collect_libero_recovery.py`：原生接近/抓取，真实偏移或抓持丢失；contact、相对物体运动与goal审计确认failure；不reset从当前状态重抓/放置。只看gripperclose不能标成功，注入偏移后仍成功不标失败。

其他三类复用/验证 `tools/collect_libero_chain_primitive_recovery.py`：选择明确TRAIN源demo，在独立audit环境规划源first-effect附近窗口；live env真实replay前缀；固定窗口将运动维缩弱、夹爪命令保留；必须由live谓词确认attempt结束仍未实现；不reset实际执行原未缩放segment，只有真实effect出现才接受retry；继续source suffix，最后native task goal持续通过。源state仅用于规划，不把存档index当实时已成功。

首版collector内的参数如窗口20steps、motion_scale=.25、最多2次retry pass、tail10、稳定goal10steps、总2200steps，都是**离线采集默认**，不是评测预算、物理完成标签定义或已经最优的配置。执行前读取实际dataclass/--help确认；不得在每个失败trial后自行调到成功为止而隐藏失败yield。

### D4.3 重要资格限制

若first effect原source也不持续、prefix已意外成功、弱动作直接完成、retry失败或最终task失败，均保留原始artifact，不注册为成功纠正。不能借更强goal检查改写benchmark reward。collector的稳定检查与benchmark原生成功率分列。

没有reset必须由执行wrapper与事件/state检查支持，不只信manifest里 `reset_during_episode=false`。postflight若只读日志不能独立证明全部物理事实，应写明“记录一致性验收”；需要时再独立重放而非伪称已重放。

### D4.4 注册与前缀

已存在工具名称（实际签名先--help）：

```text
tools/validate_libero_recovery_trial.py
tools/validate_libero_chain_primitive_recovery.py
tools/register_libero_recovery_training.py
tools/merge_causal_time_bundles.py
tools/augment_selection_with_recovery.py
implementation/tsbpp/recovery_selection.py
```

postflight通过后只把有效correction动作注册为BC；failure/intervention前缀原始数据仍完整保存。前缀若作为Verifier历史读取，需显式UID/时间映射，输入仍仅RGB/proprio/已执行action。predicate、retry trigger、source action index不能做W标签。

**两个独立验收：** correction BC已接入；failed-attempt reference/history已接入。前者不能冒充后者。现有suffix内抽参考不足以说明模型见过“动作发生但无效果”的完整比较；初始reference缺失必须unknown。

### D4.5 采集yield与评测资格

每family先固定1条真实smoke，再按3–5任务×若干固定seeds做yield统计。报告 attempts、valid failure、recovered effect、stable full success、registered episodes、correction长度分位数与错误分类。unsupported不自动删出主任务表。

扩大到主要Chain primitives得到的是family覆盖，不是任意任务位置/任意失败覆盖。后续测试应区分first requirement、第二交互、多步继续，以及见过/未见过failure幅度。若原生replay系统性无法纠正，提交具体证据和新离线controller提案，不teleport、不伪造专家、不默默换任务。

## D5. 路径替换与障碍实验

此实验检验query场景变化时能否重新生成实现，而非照抄prompt路径。先选有至少两条真实可行路径的TRAIN场景，由已批准仿真collision asset产生阻挡；原目标/必要过程不变；两种路线均实际执行和验证。禁止在RGB上贴矩形当物理障碍。

新障碍布局/尺寸与expert可行性必须独立预注册，所有policy同输入、动作预算和训练变式。没有替代路径训练或专家支持，不承诺policy仅凭丢弃提示路径自动会避障。新增controller/asset属于额外范围，超出既有批准必须讨论；不能把未实施的障碍实验填为完成。

## E5. W-CRPA的学习、数值和语义验收

### E5.1 主训练数据流

TRAIN成功Da/Db/可用Dc → 共用native视觉计算 → position-free native单帧state tokens → ProgressStateEncoder → soft match/drop → L_prog、shared-change boundary、L_req。actor只以Da与真实query条件化；Db/Dc不进入部署。

CRPA内容成本中禁止action、source时间、chunk ordinal、normalized duration、task/phase ID。默认native CLS/本体投影，与current latest-frame/reference相同空间；不是结构4×4tokens混进来。原actor两帧current不变。

### E5.2 数学验收

小矩阵显式枚举所有合法match/drop路径，比较logZ、match/drop边缘与相邻端点joint posterior；两轴每item mass+drop=1。检查不同长度、单元素、重复内容、全drop、相反顺序及无内容差异。DP内部fp32，tiny oracle可float64；容差按实际精度预先写明，不用粗阈值掩盖系统错误。

默认dual-softmax与raw_cosine单列；任何一对一匹配在较长轴mass上限为min(N,M)/max(N,M)。统计相对min_match_mass=.4不可行的pair数；不能把loss不下降误判为学习率不够。

cycle保留DROP：A→B几乎drop、B→C identity不能被归一化伪装成A→C高置信。CE与分布差不同，报告每项定义。boundary用exact joint×两实现内容位移；相同内容重复应低salience，匹配存在不等于阶段变化。

### E5.3 数值/梯度接口回归

NUM-01：部分invalid locator状态必须有限CE和梯度；invalid target/logp不能发生0×-inf；target全部落invalid时整行denominator=0；全无效行返回明确unknown。NUM-02：reference缺失、J>1、无transition权重时effect_weight形状正确，unknown不升级。

分开计算L_prog、L_loc、L_match、L_boundary、L_req、L_inv的梯度，检查每个模块是None、精确零、有限非零、还是仅共享分支梯度。记录损失实际支持，不用总loss掩盖effect全部权重0。模型参数在optimizer内、梯度裁剪/AMP未跳步、EMA实际更新均验证。

对于constant embeddings，记录NCE/mass/content项loss与梯度；即使content anchor在某synthetic例有梯度也不能宣称所有参数点不塌缩。真实训练记录feature方差/effective rank、pairwise cosine和content-target漂移。

### E5.4 anti-shortcut与泄漏测试

| 测试 | 应观察/检查的内容 | 不能推出什么 |
|---|---|---|
| 同内容换action/time/ordinal/UID | CRPA content embedding应不变 | 不能证明已排除所有时间线索 |
| prompt/current同帧native parity | token数量/排序/数值、latest-frame行为 | 同维度不是同表示 |
| query future或P字段注入 | 输入白名单拒绝/forward不变，P-only只影响自己的loss | 不能用改变标签后的gate当W |
| 非匀速/停顿/重复源帧 | 对齐不应仅等于t/T；重复证据不累计commit | 单一顺序loss变坏不是语义正确证明 |
| wrong-task等长度 | 对齐质量与content敏感性相较same-task报告 | 不能预先给错误匹配固定真值 |
| task-preserving prompt swap | 同query/noise下成功与动作分布稳定 | 输出都一样可能是忽略prompt |
| requirement-changing swap | 目标/必要顺序差异仍影响行为 | 不能把合法多模态动作MSE当失败 |
| failure内容+正常动作外观 | effect/进度不应只由运动/时间推进 | 不以人为failure marker替代观测 |

### E5.5 独立质量审计

在TRAIN/VAL开发域预先固定约30个Chain任务，分层pick/place、Open、TurnOn、Push和多步继续；每task尽可能3条真正独立成功来源。不新增人工阶段标签；自动离线P/物理条件可作独立reference，未覆盖的中间要求保持未评价。

记录match/drop质量、entropy、cycle差、embedding统计、boundary真实载荷支持、定位对条件支持集合的CE/coverage、weak crossing对实际有向effect的ROC-AUC/PR-AUC/Brier和失败类型分层。P仅能评价其真实表达的条件，不能把所有latent s_i强制对齐成grasp/pull真值。

若使用P指标选择训练超参、伪标签阈值或部署阈值，需在结果中明确P-assisted development/calibration；W训练无P梯度不等于全过程未受P辅助。纯W主表与P辅助设置分开。TEST不用于这些选择。

### E5.6 Recovery对W提供了什么

correction动作教actor纠正；actual RGB/proprio/history为progress比较提供数据。若r/t的CRPA posterior产生低crossing，它只是弱负目标，不因为collector叫failure就一定正确；retry后高crossing同理。保留原始P审计作独立评价，但不注入W目标。

不要对整条失败—回退历史强制单调进度。当前CRPA单调对齐用于成功示范之间，失败query由当前/参考内容projection处理。旧suffix-only注册若未接失败前缀，应将“效果反事实训练覆盖”记录为不足，而非宣称已经包含所有negative。

### E5.7 训练准入分两级，避免无限诊断

**可以开始工程短训的条件：** 数学/shape/finite/causal/P隔离测试通过；one real batch可前后向；actor和CRPA自身学习路径有真实梯度；支持统计如实，不要求随机初始化已经优于time baseline或会恢复。

**可以投入完整正式run的条件：** 短训后没有持续NaN、明显全drop/constant、全部核心监督永远被屏蔽等实现性故障；数据/pair/recovery口径冻结；真实step profile满足预算；独立质量样本与负控报告可供判断。30-task审计用于发现系统缺陷和记录科学风险，不能不断新增“一定先超过SOTA”的门槛。

若short run的辅助支持为0，先输出原始可用数→每层拒绝原因→最终权重，不自动填标签。若理论上监督不足，报告需讨论的方法/数据缺口，不用一个更长训练盲赌。

## E6. 原BPP与同数据对照

至少保留以下角色，不能混成一条baseline：

| 名称 | 数据/输入 | 回答的问题 |
|---|---|---|
| BPP-R0 | 原生数据和原协议 | 忠实复现，不进入严格R1选模声明 |
| BPP-R1 | 相同normal split、fixed-final EMA | 正常能力参照 |
| BPP-R1+recovery | 与OURS完全相同的纠正queries | 恢复提升是否只是数据更多 |
| BPP+普通progress/effect辅助头 | 相同history/数据及声明的目标来源 | 完整结构机制是否超过普通辅助任务；该control需真实实现 |
| BPP+input/compute control | 相同额外终帧/稀疏reference等可见输入 | 排除新增输入或容量本身的收益 |
| TS完整与对应ablation | 主方法相同数据、预算、finalEMA | 识别机制来源 |

额外终帧、history或更多prompt训练曝光均需要公平说明。不同方法decoder、初始权重、增强、action budget、normalizer变更要单列。不能用坏baseline或少给baseline输入/数据制造优势。

正式BPP训练入口 `tools/train_bpp_formal.py`、P诊断入口 `tools/train_ts_joint_fullscale.py`、final评估入口在当前仓库已存在；最终W入口及参数必须从实际源码与--help确认，不能把P入口仅改run_name当W。

## E7. 逐步执行与命令契约

### E7.1 工作目录与入口发现

从确认过的TS-BPP根目录操作。下列是路径/测试发现命令，不运行训练或仿真：

```bash
find implementation/tests -maxdepth 1 -type f -name '*progress*' -print
find tools -maxdepth 1 -type f -name '*train*' -print
find tools -maxdepth 1 -type f -name '*final_ema*' -print
python tools/train_bpp_formal.py --help
python tools/train_ts_joint_fullscale.py --help
python tools/collect_libero_chain_primitive_recovery.py --help
python tools/register_libero_recovery_training.py --help
```

必须在已有正确依赖环境运行；--help若因import失败，保存错误并修实际依赖，不捏造输出。新增W launcher必须明确模式/配置，并在训练前断言P provider为空。运行命令应由已核对的CLI生成，不能把本手册的SPEC伪代码当作现成命令。

### E7.2 纯CPU数学与接口测试

确认实际测试文件存在后，可使用真实unittest discovery语法：

```bash
PYTHONPATH="$PWD/implementation:$PWD/tools" \
  python -m unittest discover -s implementation/tests -p 'test_progress_alignment.py' -v
PYTHONPATH="$PWD/implementation:$PWD/tools" \
  python -m unittest discover -s implementation/tests -p 'test_prompt_tokenizer.py' -v
```

然后执行与修改相关的mask、pair、batch、W/P隔离、runtime、checkpoint测试。明确当前测试是否依赖nativeBPP/完整数据，不把import成功当完整验证。本轮CPU算式复现不替代这些测试。

### E7.3 一次真实batch和有限短训

固定TRAIN task与独立prompts/query/ref，输出所有UID/hash/shape/selected frames。先零更新forward/backward，检查progress_tokens parity、DP后验、each-loss支持与梯度归属；再20–100次真实optimizer updates，仍使用完整网络，不删模块，也不假装是正式7epochs。

短训输出至少：每项raw/weighted loss、actual denominator、match/drop/entropy、boundary候选和载荷覆盖、Locator/Verifier raw logits分布、参数组grad、clip/AMP、EMA、实际更新次数和耗时。无需先证明恢复成功才能开始这一步。

### E7.4 扩展审计与数据试采

在预登记30task子集运行E5负控/质量审计；与collector各family smoke可独立推进，不能把一个困难stove case变成所有代码工作的无限前置条件。恢复postflight失败保留，未通过不注册。同一augmented selection分别给BPP/TS验证query与prompt池。

### E7.5 真实速度验收

同硬件、同卡数、同batch、同precision、同样本规模，预热后至少50个真实optimizer steps；同时测BPP。报告p50/p90、总wall、dataloader wait、CPU组装/H2D、视觉/CRPA/actor/反向/通信、显存与有效frames；重叠项不能相加。

正式目标≤3倍。计算完整epoch更新数与预计训练总时间，而不只乘某个快batch；评估/collector单独列，不隐藏进主时间。超标先等价优化并回归，不重新展开U4H8或冻结骨干。

### E7.6 正式训练

冻结源码、selection、pair/recovery manifests、normalizer、所有loss/config与seed。Chain7、Combination13，完整epochs，EMA所有模块。seed0用于验证完整链路无实现错误；真实正式对比至少3独立training seeds（在已有资源授权内依次执行）。发现实现错误修复后相关方法重新公平训练，不能把旧bug版baseline对新OURS。

不根据训练中看到的TEST或recovery峰值停训/选epoch。OOM、NaN、数据损坏算工程失败，修复后在新run/resume契约中记录；不得称“最后可用checkpoint”就是规定final。

### E7.7 final-EMA验收与评估

核对完整epochs/updates、checkpoint的保存epoch、EMA-copy时序、hash、config/source/data一致。评估前hash固定，模型参数在评估前后逐值/哈希不变。VAL校准只调整允许运行阈值，不更新模型；最终TEST一次，任何重跑必须有同seed同口径的工程理由并保留原结果。

final评估脚本错误不应导致重训；训练/目标已改变才需要重新训练。断网/renderer失败与模型失败分别保存，同时全部计划trial分母可追溯。

## E8. 实验矩阵：每个结论如何被检验

### E8.1 主表

同一正式R1协议：正常Chain和Combination native成功；标准recovery干预下成功；相同恢复数据下BPP与fullTS差异。分primitive、seen/unseen任务、正常/失败场景，报告总量与confidence interval。

### E8.2 核心机制实验

**要求—路径分离：** 同query状态、同noise，swap同exact-task不同可替换路径提示；同时swap真正不同目标/顺序提示。报告动作/条件敏感性、任务success、g/s一致性和selector保留模式。只有“对自由实现更不敏感且对要求差异仍敏感”才能支持结论。

**效果而非动作外观：** 成功与抓空/部分执行的相似动作窗口；不同合法路径的相同效果窗口；明确可核查不同g的同e窗口。比较Verifier与time-only/current-only/普通辅助头；未知条件不造负例。

**恢复三层拆解：** re-localization是否指向仍未满足要求；在独立oracle diagnostic中给定正确要求测actor纠正上限；完整model实际闭环成功。Oracle结果只用于瓶颈分析，不能代替主结果。

### E8.3 对照/消融

W-static、W-CRPA、P-I/P-S分别记录；P不是必然更高的数学上界。消融no-CRPA、no-L_inv、no-selector/相同容量、no-effect-grounding、ordinaryprogresscontrol、same-datarecovery对照，均完整重训并用固定finalEMA。架构删项只发生在预登记ablation，不改full主方法冒充提速。

研究drop topology、content anchor、dual-softmax、cycle等内部项时先小型开发实验，不做全部超参笛卡尔积。每项记录是否改变有效计算、训练视图或标签来源。没有实现/训练的格子明确not_run。

### E8.4 故障分布与同预算

预注册初态、prompt、触发方式、action index/物理条件、幅度、duration与seed。物理条件触发器只在评估器，不给policy。若policy未到触发点，记not_triggered，不传送到正确状态；同时报告计划总数、触发数和条件触发后的恢复率。

各方法同样action预算、settling/warm-up、exec horizon、相机频率与终止规则。离线collector2200steps不能成为OURS独享评测预算。自然失败、受控under-act、drop、rollback分别报告；不要把under-act训练后同幅度测试概括成任意失败恢复。

## E9. 指标、分母与统计

### E9.1 主要指标

native task success按原benchmark定义。end-to-end成功率包含未成功的计划policy trials；另列sensor/runtime/infrastructure errors并说明处理。Recovery同时报告：计划trial数、实际触发、有效failure、模型恢复、native final success、超时/blocked/unknown。

re-localization若只有粗物理条件reference，报告合法state支持集合概率/条件兼容，不报告虚构精确微阶段accuracy。effect的ROC/PR/Brier只在真实已知标签support上，必须给覆盖、正负量、task/family分层，PR基线随prevalence变化。

模型生成的softtarget与预测一致性另命名，例如 `weak_target_agreement`；不能将其AUC作为独立物理验证。单trial图片与attention热图为解释示例，不是统计结论。

### E9.2 统计与配对

至少3training seeds，任务/initial-state/扰动尽可能配对。报告各seed值、均值与不确定区间；bootstrap按task或parent family聚类，不把同轨迹几十帧当独立样本。frame-level标签比例不是rollout成功率。数据yield、模型coverage、closed-loop三种分母分开。

相同noise的prompt-swap度量需固定所有随机源和augmentation模式；不同合法mode不以逐轨迹MSE判失败。将native成功与预测敏感性一起看，避免以塌缩输出获得低差异。

## E10. 日志与artifact合同

每个run至少保存：

```text
source_lock / source_read_manifest
resolved_config + SHA / environment
selection + normal/recovery/pair manifests + SHA
fullstate(raw/optimizer/scheduler/EMA/RNG)
final_EMA_checkpoint + completed_epochs/updates receipt
per-step losses + each denominator + gradient summaries
CRPA match/drop/joint summaries + selected source indices
VAL raw logits/soft-or-physical labels/weights/provenance
calibration settings + admissibility + limitations
per-trial decisions/actions/observations/native reward/done
all planned/attempted/skipped/error/failed trials
elapsed-time profile + actual unique frame counts
```

校准每行保存task/query/prompt/reference身份、模型权重版本、raw score、target、weight、admission/rejection原因；私有路径可以保留在项目内部，不在论文泄漏凭据。无需每step逐参数同步GPU到CPU；详细grad每固定诊断间隔抓取，普通训练仅汇总并记录采样频率。

## E11. 资源与严格等价优化

RGB原始解码、resize、H2D都应在重复展开前按实际 `(episode,camera,source_frame,augmentation_view)` 联合索引；不只在最后骨干调用去重。prompt同logical batch共享前向，微批贡献累计后一次回传；禁止丢失共享branch梯度。

增强按现有 `episode-camera-view-temporally-consistent-v1`。比较新规则的重复编码参照与去重实现，不声称和旧独立增强逐元素等价。可训练特征不跨更新cache。

历史Transformer/小readout批量执行，避免逐query400次小网络与 `.item()/.cpu()` 同步。CRPA basic DP为O(NM)，exact joint为O(NM(N+M))；两者分别计时，尤其长prompt/triplet不要用O(T²)一句掩盖。可vectorize或流式统计但需tiny枚举与gradient equivalence回归；不能静默换成边缘乘积近似以提速。

训练wall≤3×同设置BPP。表格同时给params、uniqueimages、forward/recompute、steps、GPU-hours、wall、data preparation和evaluation。不存在保证“增加几个头必然只慢多少倍”的理论，实际profile说话。

## E12. 失败时如何决策

### E12.1 分层排查

数值层：NaN/AMP/optimizer/梯度/掩码；数据层：clock、source、真实reference、role与dup；结构层：有效读取、端点、重复节点、全drop；学习层：CRPA塌缩、伪对应、弱目标支持与可辨别性；控制层：动作允许、progress commit、重复证据、预算；研究层：same-data普通头是否同样好、无法观察的效果、替代过程是否单链可表达。

前层未排除不宣判方法无效；后层确有反证时也不掩盖。修改输入/目标/对齐拓扑/恢复控制需用户讨论。修数值bug必须先回归；修reporting/日志不需要重训但需要重评相应artifact；改变学习目标则旧checkpoint不能冒充新版本。

### E12.2 必填汇报

```text
问题ID / 运行commit / config-data-model SHA
方法预期与实际行为
具体文件函数、shape、来源和复现命令
已证明事实 / 尚未验证假设
作用范围：输入、训练目标、梯度、推理、评测或仅报告
可保持大方法的修复 / 需方法确认的替代
需重跑哪些tests、是否重训/重评
原始artifact与退出码
```

禁止只写“阈值太严，已调到0.5”；禁止把所有unknown质量设1或删除hardcase提高coverage；禁止新方法失败后悄悄用P目标训练再称W。

## E13. 论文证据组织

主表1正常任务、主表2同预算恢复、主表3prompt-swap与要求差异、主表4资源/监督/数据公平。关键图使用真实完整失败→重新定位→纠正→成功时间线；保留失败等待，不剪掉budget。另示same-task不同路径提示与实际query执行，说明自由度和约束如何不同。

“cross-realization共现”不是必要性证明；“loss非零”不是有效比较；“gate稀疏”不是冗余分离；“all模块已接入”不是CVPR创新完成。用强同数据control及直接反事实结果支持有限范围claim，不提前宣称超过SOTA。

## E14. SSH代理下一次应该交什么

第一份包：准确commit/config、CPU相关测试结果、NUM-01/02修复证据、one real batch输入/target/梯度和零更新说明。第二份包：20–100step健康训练、固定子集质量负控、50step匹配BPP速度、每primitivecollector实际yield与postflight。第三份包：冻结正式数据/配置、完整epoch更新与finalEMA、最终一次评测全trial。

这三份是阶段产物，不需要每个常规默认再询问开训授权；严重方法变更仍讨论。不会SSH的审查代理只修改/审阅代码与规范；真实GPU/仿真产物由执行代理返回，不能用静态估计代替。

## E15. 最终验收清单

```text
[ ] 两份主文档同一change ID、所有method变动已记录
[ ] 原生BPP/TS代码、数据与动作时间来源可复现
[ ] full模型保留结构、选择、CRPA、定位、核验、lookup和FiLM-CNN
[ ] W-static/W-CRPA/P/O清楚隔离；P辅助调参/校准如实声明
[ ] 没有人工阶段、queryfuture、P、retry marker进入policy
[ ] 每个loss真实支持、数值稳定、目标梯度隔离得到验证
[ ] recovery BC与失败前缀history分别验收，不冒充覆盖
[ ] Open/TurnOn/Push及pick/place有真实采集/失败yield记录
[ ] BPP与TS使用同新增数据、输入对照及同预算
[ ] 完整7/13epochs与fixed最后全模型EMA，无epoch选择
[ ] actual profile满足≤3×；无删模块/少训/隐瞒成本
[ ] 正常能力、要求差异、路径替换、effect比较、闭环恢复分别评估
[ ] 未运行/不可部署与真实失败分开，无虚构0/300
[ ] 全seed、全trial、unknown、错误和负结果保留
```

本清单规定可审计过程，不保证模型效果或论文录用。当前状态仍是代码/文档准备；未完成服务器运行不能勾选运行项。

## E16. 本版来源和变更追踪

当前方法公式、架构与缺口对应配套文档M1–M22，主要源码依据为 `48cf6bef40ec2e1ba297b2be14f402b6726f4b7b` 的 `progress_alignment.py`、`prompt_tokenizer.py`、`joint_configuration.py`、`libero_epoch_evaluation.py` 与本轮读取的两份主文档。

上游BPP固定版本与VGGT组件见方法M1；TCC、XIRL、CVPR2024活动进度工作只支持相关研究背景，不能作为本项目实验成绩或必要性证明。

本轮同步：校正native token parity、soft-target CE、exact joint/shared displacement boundary、crossing近似与校准含义；明确masked-loss数值修复、恢复前缀支持、真实复杂度与分级开训计划。**不在本轮报告未运行的源码测试或采集成功。**

归档原实验文档blob：`4c1c7d25fa460b1fe241af186c2b5dc87a4b2298`。旧版本完整保留；root文档是当前活动执行入口，research日志不能替代这两份规范。

## ENG-20261005-ENTROPY-04: locator calibration candidate domain

This is an approved numerical interface repair, not a method or supervision change.
`fit_locator_thresholds` retains the existing floating-point input tolerance and
all admitted raw entropy values, targets and weights. Only observed threshold
candidates outside the inclusive deployment domain [0, 1] are excluded. The
fixed grid, Youden objective, tie handling, effect fitting and deployment checks
are unchanged. A tolerated out-of-range sample remains in calibration statistics
and is evaluated by the original comparison against each legal threshold.

Actual server source-module regression: 115 tests passed, including nine new
boundary/producer-consumer regressions and complete pinned-baseline result
comparisons on legal inputs. This is CPU integration evidence; it is not GPU,
closed-loop, statistical-calibration or physical-effect validation. Real W batch
zero-update forward/backward and the previously planned short validation continue
separately. No new training prerequisite is introduced by this repair.

Receipt: `/home/guanchenhao/TSBPP_contract_fixes_20261005/server_application_receipts/real_module_regression_report.json`.


### Actual real-batch outcome after ENG-20261005-ENTROPY-04

The real W-CRPA TRAIN backward probe through the production logical-batch and
sparse visual entry failed before loss evaluation at third-prompt source binding.
`JointStructuredDiffusionPolicy.compute_loss` passes the (primary, third) pair to
`_equivalent_pair_weights`, which still checks the second-prompt UID and source
SHA. This is a separate uncorrected implementation defect. Optimizer updates: 0.
VAL raw-record verification and short training have not passed or started.
The 115 CPU regression result and entropy interface acceptance remain valid.
Execution and proposed correction scope are documented in
`log/2026-10-05/real_W_triplet_source_binding_issue.md`; model changes for this
new issue are paused pending the user's requested implementation approval.


## ENG-20261005-TRIPLET-05: explicit alternate prompt source binding

The user approved this implementation correction. Equivalent-pair validation
now requires the caller to identify the second (`paired`) or third (`third`)
prompt role. Expected identities and source hashes are read from the actual
batch and adapter source records, never from the pair under validation. A/B
and A/C use their respective loaded encodings and source hashes. All existing
query, task, split, clock, manifest authorization and independent-source checks
remain in force; a third prompt equal to the second is explicitly rejected.
No batch identity rewriting, pair-only fallback, network, supervision, loss,
alignment/cycle, threshold, epoch or final-EMA protocol change is included.

Actual server regression: 133 tests passed using the complete source modules,
including seven new full small-policy triplet regressions and the existing
prompt-pair suite. The valid triplet traversed the native forward/backward and
cycle loss, with gradients on all three progress encodings. Tampered identities,
hashes and actual source records were rejected by the complete policy call.
These are CPU synthetic-source integration checks, not LIBERO success evidence.
The real TRAIN backward and VAL raw-receipt checks are running separately.

Regression receipt: `/home/guanchenhao/TSBPP_contract_fixes_20261005/server_application_receipts/triplet_fix_regression_report.json`.

### Real GPU result after the triplet binding correction

The deterministically selected real TRAIN triplet passed both source checks.
It then failed at `progress_alignment.py::progress_boundary_loss` because CUDA
BF16 autocast rejects probability-domain `binary_cross_entropy`. The full loss
and backward were not produced; optimizer updates remain zero. VAL raw-receipt
validation and short training are pending. The 133 CPU regressions remain valid
within their stated scope. A proposed FP32 numerical scope preserving the
existing probability formula, target, masks, weights and denominator is recorded
in `log/2026-10-05/real_W_boundary_autocast_issue.md`; it was subsequently approved and applied in ENG-20261005-BOUNDARY-FP32-06.


## ENG-20261005-BOUNDARY-FP32-06: interval objective precision

The user approved a local numerical repair of `progress_boundary_loss`.
The original interval noisy-OR aggregation, eps/clamp, probability BCE,
weighted reduction and normalization now run with autocast disabled. Boundary
logits are converted to FP32 before aggregation, preserving their gradient.
Targets and weights retain the existing detach and validity rules. Empty or
zero-weight support returns a differentiable FP32 zero with zero denominator.
The loss remains FP32; the rest of training retains BF16. No per-frame labels,
BCEWithLogits replacement, threshold, topology or training protocol change.

Actual server CUDA BF16 regression: four tests executed, zero skipped, passed.
They verify aggregation/BCE FP32 types, disabled local autocast and outer scope
restoration, compare loss and logits gradients to the original FP32 formula
on identical input values, and cover mixed/empty intervals, zero weights,
soft targets, weight clipping and saturated logits with original clamp gradients.
The existing 13 progress-alignment tests also passed using full source imports.
These results establish numerical execution only, not weak-target validity or
learned boundary/recovery capability. The previous production failure is retained.

The same real TRAIN three-prompt source selection is being rechecked through
the frozen production source, followed by VAL raw calibration receipts and
bounded short validation. Its results are recorded separately below.


### Actual real TRAIN and VAL execution

The frozen repaired source completed the same real TRAIN selection as the
previous failed probe: A=demo_0, B=demo_31, C=demo_34, Q=demo_18, query_start=72,
for `open_the_middle_drawer_of_the_cabinet_demo.hdf5` (firststep view).
Production TRAIN forward/backward: 6.202 seconds, peak allocation 8,665,933,312
bytes, joint loss 3.006988. All trainable gradient groups were finite and
received nonzero gradients, including progress encoder, locator, verifier,
lookup and actor. This does not isolate the contribution of boundary loss
from other losses; saturated interval clamps may legitimately yield zero
boundary gradients. The focused CUDA tests separately verify that an
unsaturated supervised interval preserves its expected gradient.

VAL execution: 1.236 seconds. Stored raw rows and complete source reports
matched their producers. The initialized single-batch calibration remains
`not_deployable`: locator has 0 compatible/1 incompatible rows, effect has
0 positive/19 negative rows. No thresholds or rollout success are claimed.
This is an expected undefined-class result, not a failed recording contract.
Optimizer updates in this check: zero.

The existing bounded profile is now running two complete batch100 updates
with EMA on physical GPU 0. It retains its declared engineering optimizer
world-size4 LR scaling on one physical device; it is not formal six-GPU
DDP timing, final training, or a matched BPP performance comparison.


### Bounded short validation stopped on a separate reference-row contract

The existing engineering profile completed one batch100 optimizer/EMA update
on GPU 0: 13.099 seconds including warmup/data assembly, 9.027 seconds logical
forward/backward, peak allocated 19.108 GB. Update 2 failed before its optimizer
step because reference progress encoding received an all-padding row. There
is no steady-state timing or completed two-update acceptance. No final
checkpoint, DDP or task-success claim. The legitimately absent-reference mask
is currently applied only after an encoder requiring nonempty rows. Specific
failed-row identity/mask provenance was not saved and remains to be checked.
No reference-validity or method change has been made. Scope and a proposed
valid-row-only correction are recorded in
`log/2026-10-05/real_W_reference_empty_row_issue.md`; the bounded correction was subsequently approved; see ENG-20261005-REFERENCE-07.
The completed FP32 numerical and real zero-update TRAIN/VAL checks remain valid.


## ENG-20261005-REFERENCE-07: optional observed-reference row interface

The user approved a bounded engineering interface correction. Reference
identity presence must agree exactly with real observation-token mask support.
Both contradiction directions raise an error containing row, source index,
clock, identity and mask. Tokens are not classified by numerical values;
padding/action/query tokens are not admitted as observed reference support.
The context's existing strictly-past checks and the progress encoder's
all-padding rejection remain unchanged.

The weak auxiliary caller keeps current-state locator targets for every
eligible query, encodes only legal reference rows, and computes the original
CRPA crossing targets on that subset. Detached results are mapped back to
original row indices; missing rows occupy shape-only storage with zero effect
weight. They are excluded from effect means and calibration. An all-missing
batch (or absent reference object) never calls the reference encoder and
has zero directed-effect support. Current locator/action/evidence training
retains its own masks and gradient paths. No fake history, supervision
change, query sampling change, CRPA formula, coefficient, triplet or final-EMA
protocol change is included.

### Original failure provenance

The original frozen source was rerun from initialization with diagnostic
receipt collection only; this is a separate reproduction, not a resumed run.
Update 1 completed. Update 2 reproduced the same all-padding reference error.
Its row 29 was an eligible query at source index 0, time 0.30000000000000016,
UID `austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_secondstep_view/put_the_wine_bottle_on_the_plate_6_demo.hdf5::demo_1`.
Reference identity was None and all five actual observation token masks
were false. In the second batch 99 references were present, one legitimately
missing, and zero identity/token contradictions were found.
Actual source receipts: `/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/optional_reference_old_reproduction/reference_rows.update1.json`.

Initial focused optional-reference regression: seven tests passed, including
actual CUDA BF16 complete small native triplet forward/backward (not a LIBERO
rollout). The all-valid loss, denominators and locator/effect logit gradients
match the original legal formula exactly. Mixed shuffled row targets match
the unchanged per-valid-row formula; absent rows are excluded from statistics,
calibration and reference gradients. Existing regression results and actual
batch100 rerun are recorded separately; no learned-effect or success claim.


### Final regression and real batch100 results

The final strict-interface source passed 49 focused regressions with zero
skips: 10 optional-reference tests, 6 existing weak auxiliary contracts,
29 structured training integration tests and 4 actual CUDA boundary tests.
Five tests exercised actual CUDA, including the complete small native mixed
reference policy under BF16. Target-side detach and execution-branch gradients
were preserved. Four controlled raw-entry contradictions are rejected before
metadata can mask the actual observed payload.

Expanded reference regression also exposed two pre-existing expectation
failures: `test_absent_or_padded_reference_cannot_supervise_directed_effect`
expects a padded query's retained identity to become None, while the existing
context retains it and masks its validity;
`test_existing_reference_is_replaced_without_duplicate_tokens` expects no
extra storage slot, while the existing context appends a fully masked empty
slot even when the reference matches. Both fail identically on the original
653e658 frozen source, with the same assertions. Those assertions and source
behaviors were not changed by this repair. Therefore the focused suite passes,
but the entire repository is NOT claimed test-clean. Actual baseline and
expanded failure logs are retained separately.

The final frozen source completed five fresh full batch100 optimizer/EMA
engineering updates. Optimizer state counters confirm step 5. All actual
second-batch source rows match the original failing reproduction exactly.
500 queries: 498 present references, 2 legitimate missing references, zero
identity/token contradictions. Per-update counts: 100/0, 99/1, 100/0, 99/1,
100/0 (present/missing). These updates are fresh initialization, not resume
from the discarded diagnostic parameters, and do not produce a final model.

Total update seconds: 13.231 (warmup), 8.946, 11.764, 8.891, 8.381.
Non-warmup mean: 9.495 seconds; range: 8.381--11.764 seconds. This includes
actual data assembly, source receipt synchronization/I/O and profiling hooks.
The existing profile has physical world1 and optimizer-world4 LR scaling,
so these are bounded engineering measurements, not six-GPU throughput,
matched BPP timing, convergence, effect truth or task-success evidence.

Receipt: `log/2026-10-05/optional_reference_validation_receipt.json`.
Visualization: `log/2026-10-05/optional_reference_short_validation_diagnostics.png`.
Full remote output: `/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/optional_reference_v2_short_validation/`.

### Continuation under existing background training authorization

Normal-data W-CRPA Chain7 was dispatched as a new six-process background run
on physical GPUs 0--5. No diagnostic model parameters were resumed; no
recovery queries or P labels were added. Complete native per-process batch100,
BF16, seed0 and fixed final full EMA remain configured. Loader workers0 and
query microbatch100 are execution choices; the existing native learning-rate
world-size scaling is used by the actual workspace, unlike the diagnostic
profile's world4 scaling. Startup/update status is recorded separately and
must be verified before claiming optimizer training has started.

Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261005_contract07_6gpu`.
Frozen source: `/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261005_contract07_6gpu`.
Launcher PID at dispatch: 1024241. This normal-data run does not establish
recovery-training coverage or publication-ready comparative results.


### Verified six-rank training startup

Actual receipt: `log/2026-10-05/optional_reference_full_training_start_receipt.json`.
All six ranks on physical GPUs 0--5 reached `optimizer_training` and each
completed seven optimizer updates at the recorded snapshot. Epoch remains
zero (the first of seven); losses are finite. This establishes actual DDP
optimizer execution, not only launcher/model initialization. The latest
reported iteration rates were 0.0465--0.0468 per second (about 21.4--21.5
seconds per early distributed update), distinct from the single-device
bounded profile and including native pipeline/DDP overhead. No completed
epoch, final checkpoint, calibration reliability or closed-loop success
is claimed at this stage. Training remains in the background.


### ENG-20261006-PERF15-SERVER: measured execution acceptance

The CUDA and real epoch-one batch100 execution checks passed; see `log/2026-10-06/perf15/SERVER_VALIDATION.md` and its raw receipts. Two-rank steady mean/median were 3.008/2.960 seconds; this does not certify six-rank continuation. Retained visual activation, batched feature routing and static CRPA index caching are approved for subsequent runs. The current frozen PERF12 process was not switched or rewound; gradient diagnosis now has priority. No W semantic correction, loss coefficient or final-EMA rule was changed by this engineering acceptance.


### ENG-20261006-EFFECT-GRADIENT-REAL3: diagnosis, no production method change

Three real TRAIN batch100 zero-update calls at preserved epoch-one raw weights show dominant `verifier.score.2.weight[0,89]` gradients (48.25, 1208, 2576). Weighted BCE logit derivatives, bias bounds and direct loss routes pass; local production/direct Verifier gradients match exactly. Captured hidden channel89 is about 74,000 RMS and remains large in same-input FP32 Verifier replay. The other 255 hidden channels are zero for these sampled calls. The reference native/history representation contract is incorrect and native-reference counterfactuals change W targets substantially, but do not guarantee restoration of the existing network. See `log/2026-10-06/effect_gradient_audit/REAL_BATCH_GRADIENT_CAUSE_AUDIT.md` and readable actual tensor receipts. The aggregate receipt is explicitly recovered after a post-state-equality metadata error; the original command did not exit successfully. Native-view repair, normalization and corrected experiment restart remain distinct pending decisions. No model, supervision, coefficient, threshold, LR, clipping, or current frozen process changed. Accepted PERF15 execution remains the configuration for subsequent runs.


### SSH-20261007-REFSCALE-VALIDATION: actual native and CUDA execution

MCR-20261006-REFSCALE-01 was applied at ac98053f79cc81c6652fe67214c30e4e66a5745a in independent local/server worktrees. The existing six-rank frozen run remains unchanged. Application prechecks, backups, diff and receipts are retained. After explicit dual-view fixture synchronization, the focused actual BPP environment suite completed 124 tests with zero failures and zero skips, including both CUDA BF16 tests and all three native integration tests. This is a focused suite, not a claim that every repository test passes.

Two older reference assertions already disagreed with the baseline's unchanged training_reference_context: a fully masked extra storage slot was confused with a duplicate observation, and retained source identity was confused with valid effect support. Their failures are preserved; tests now assert no duplicate valid support and no support for invalid queries. No production reference-context behavior changed. Optional-reference fixtures explicitly supply independent native tensors and equal source masks; strict missing-native and identity/payload refusal remain.

Real zero-update B and D calls completed three source-bound TRAIN batches of 100 queries each, including 299 present and one legitimately missing reference. All parameter gradients were finite, and the complete parameter/buffer digest remained unchanged. B/D actual loss-side W targets, weights and validity matched exactly. D memory and score-input normalization produced RMS near one at fresh initialization; this is not evidence of restored old weights, training stability or physical effect truth.

Read-only records now include both normalization inputs/outputs and actual extracted boundary indices. The first diagnostic attempt failed in the boundary recording hook because PromptGradientFrontier creates detached Tensor objects sharing storage; the record binding now uses the shared storage address. The loss and extraction formulas are unchanged. Original failure and successful rerun logs are retained.

The bounded A/B/C/D update runner reuses profile_ts_joint_step.py's existing native optimizer, Accelerator, scheduler and full-model EMA convention, fixed audited source plans, and retained visual activations. The common parameter digest excludes only the four additional LayerNorm tensors and is checked before optimizer creation. This is a single-device batch100 diagnostic with the existing optimizer-world6 scaling and original unsharded scheduler horizon, not a six-rank batch600 continuation or scheduler equivalence result. No learning-rate, threshold, loss coefficient, formal epoch count or final-EMA protocol was changed. Twenty-update comparisons are followed by separately identified fresh 100-update comparisons; neither is an epoch-boundary resume. Instrumented diagnostic times are not production throughput.

Evidence root on server: /data/guanchenhao/ts_bpp/audit/refscale_20261007/. Bounded-update launch and results must be read from their actual receipts; launch does not establish completed updates. Closed-loop success and physical accuracy remain unmeasured. No new seven-epoch training is authorized by this validation.

#### SSH-20261007-REFSCALE-100: completed bounded evidence

The separately initialized A/B/C/D matrix completed100 optimizer and100 full-model EMA updates per arm, with all four exit codes0 and no NaN or infinite record. Common parameters, source configuration, normalizer,100-entry TRAIN plan, random actor inputs and complete executed TS package were bound by receipts. No short20 weights were resumed. All400 updates still reached the global clipping threshold; last-five total gradient means are7.12--7.18. Therefore the reference/norm repair removes the old Verifier-dominated scale failure under this bounded path, but does not resolve global clipping suppression.

Native-reference B/D have update100 weighted weak-target correlations0.7585/0.7803, versus0.0728/0.0561 for legacy A/C. D's maximum Verifier effect gradient is0.3986 and last-five mean is0.0623; its memory and score-input RMS remain near one, with111--112 active hidden channels and maximum channel energy fraction0.1403. D's predicted probability standard deviation is only0.00743, so the learned signal remains narrow. These are CRPA weak-target diagnostics, not physical effect truth, calibration, recovery or task success. Formal seven-epoch training remains a separate decision.

Server evidence is `/data/guanchenhao/ts_bpp/audit/refscale_20261007/`; the mirrored evidence and visualizations are under `log/2026-10-07/refscale/remote_short100/`. The evidence manifest covers62 files and12,684,146 bytes.

## MCR-20261007-REFSCALE-D-FORMAL: Chain seven-epoch run

The contract-affected six-rank run was safely stopped after preserving its newest
complete `epoch_000006` state and a supersession receipt. The partial seventh
epoch is discarded. No old checkpoint, optimizer, scheduler, EMA, or RNG state
is loaded by the replacement run.

The replacement run is
`/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu`.
It uses reviewed source `4eb3547461e5f52117c707c5d7a1a21dd0d58780`, candidate
D, six physical GPUs 0--5, per-rank batch 100, Chain seven epochs, retained
visual activations, disabled visual activation checkpointing, and the final
full-model EMA protocol. The first 81 updates on all ranks passed finite-loss,
finite-gradient, DDP synchronization, supervision-support, parameter-gradient,
and visual-execution checks. After excluding the first 20 updates, the recorded
formal-path median was 2.953 seconds per update and P90 was 3.387 seconds.

Training continues in the same background run. Do not restart it after the
startup check and do not modify learning rate, loss weights, clipping threshold,
prompt pairing, weak targets, boundary rules, or runtime control. Record
pre-clipping total and major-module gradients, support denominators, effect-score
distribution, Verifier activation concentration, and step timing. These health
records do not select an early checkpoint. The endpoint remains epoch seven full
EMA, followed by frozen calibration and closed-loop evaluation.
