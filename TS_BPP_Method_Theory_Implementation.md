# TS-BPP：研究动机、理论建模与完整算法实现规范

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


## ENG-20261006-PERF15：保留视觉激活与等价执行优化

本次用户明确要求关闭视觉重计算，不能再仅把 retained activations 视为未来可选项，也不能以未达到旧 15% 采用门槛为由继续选择重计算。推理与训练的视觉前向不调用 activation-checkpoint 包装；骨干内部的 `grad_checkpointing` / `gradient_checkpointing` 必须关闭。历史字段 `checkpoint_frames` 只表示视觉分块大小，不再表示是否重计算。显存不足时先报告实际批次、峰值和源身份，不得静默重新开启重计算、缩小科学 batch、删除提示或丢弃样本。

当前代码在 `9676e942` 已移除外层视觉重计算；PERF15 新增内部开关防护，以及两项执行优化：

1. `visual_feature_store.py` 保留整个 camera/view 特征表，用整数源映射进行批量 `index_select` / `index_copy`；不再逐帧建立特征切片图。重复物理帧的全部梯度贡献、缺失掩码、增强组、读出形状保持。`features[branch][position]` 保留为只读诊断接口；生产路径不遍历这些单帧张量。
2. `crpa_index_cache.py` 在最多 32 项 / 32MiB 的进程本地缓存中复用形状、具体设备、CUDA stream 对应的 long/bool 拓扑索引。只缓存索引，不缓存任何图像、可训练特征、参数、对齐分数、后验或标签。FP32 动态规划和精确联合后验的公式、加法顺序及梯度保留；三次提示对齐和第二条件动作预测没有删除。此优化不改变联合后验的立方存储规模。

数据 materializer、随机采样、增强顺序、监督/损失/分母、AMP、global batch、optimizer、EMA、固定最后 epoch checkpoint、P/W 隔离均未改变。本轮没有声称解决增强算子融合、全部诊断小归约或 DDP 通信重叠。

### 方法与计算语义

视觉激活可以活到本步反向完成，但不能跨 optimizer step 缓存可训练视觉特征。拓扑缓存不含学习量，因而不是停止学习/冻结模型。局部测试证明执行关系，不能证明 W crossing 是物理真值、必要信息分离或失败恢复已经成立。

本地实际测试：18 项，17 通过，1 项 CUDA 测试因本环境无 CUDA 明确跳过。实际修改的完整视觉/CRPA模块用真实 PyTorch/torchvision 与小型显式视觉替身运行；独立参照为 `9676e942` 的原 Git blob。不是完整 native BPP、真实 LIBERO、NCCL 或六卡吞吐验收。GPU 接口、真实完整 batch 的梯度/更新/EMA 和最坏形状显存仍须由 SSH 代理复验。


> 版本：**TSBPP-METHOD-20261006-CRPA-REFSCALE-3.0**。配套主文档：[`TS_BPP_Experiment_Execution_Playbook.md`](TS_BPP_Experiment_Execution_Playbook.md)。
> 方法变更记录：**MCR-20261005-CRPA-02**。用户已批准 Learned Cross-Realization Progress Alignment（CRPA）作为最终 W 研究路线，并要求方法级修改直接同步这两份主文档。
> 本次核对基线：`48cf6bef40ec2e1ba297b2be14f402b6726f4b7b`，分支 `review/effect-progress-contract-20261005`。这是**研究规范与实现审查**，不是训练成功或恢复能力报告。
> 范围：LIBERO / LIBERO-Gen；Chain 优先，Combination 保留。DrawAnything 已停止执行。旧主文档的全部内容按原 blob 无损保存在 [`research/archive/20261005_before_crpa_contract_sync/TS_BPP_Method_Theory_Implementation.md`](research/archive/20261005_before_crpa_contract_sync/TS_BPP_Method_Theory_Implementation.md)。旧内容不是第二套并行生效规范。

## M0. 授权、变更与证据边界

### M0.1 本轮方法定义

| 项目 | 当前生效定义 | 不允许的替代 |
|---|---|---|
| 科研目标 | 必要要求与实现路径分离；实际效果驱动的定位、重新锚定与恢复 | 只做动作模仿、时间百分比或普通完成二分类便声称完成 TS-BPP |
| 最终 W | `W-CRPA`：学习跨成功实现的内容对应，并生成不确定性加权的弱目标 | 固定 CLIP/DTW 对应改名为新 W；用 P 自动补空缺 |
| 旧 W | `W-static`：冻结描述子、离线对应的诊断/对照 | 把对应候选直接当物理完成真值 |
| P/O | P-I/P-S 为单列特权训练诊断；O 为显式 oracle 推理诊断 | 混入 W 成绩；宣称 P 必然构成数值上界 |
| 推理 | 一条行为提示、RGB、本体、真实已执行历史、模型自身记录 | 第二/第三条训练提示、正确阶段、sim predicate、未来 query 帧 |
| 结构 | 模型预测边界与 `S_D=[s_0,g_0,...,g_{J-1},s_J]` | 人工 approach/grasp/pull 标签或按 P 事件直接插节点 |
| 控制 | soft progress guidance + discrete commit | learned heads 分歧即禁止所有 actor 动作 |
| 正式 checkpoint | 完整规定 epoch 后的最后一个全模型 EMA | TEST、VAL recovery、VAL loss 选择 epoch |
| 计算 | BPP-style 单 query；current horizon=2；稀疏真实参考；8 个低维历史条目 | 恢复 U=4、H=8 的全面 RGB 展开；通过删模块/少训达成预算 |

### M0.2 本次具体改了什么

**后续实现修订 ENG-20261005-CONTRACT-03：** 基于 `451175016b217e818f50153977c03fcb274fe006` 制作精确源补丁，同步本文件与实验主文档。仅修复已定义目标的数值/有效支持与评估记录：masked CE、effect weight shape、真实 query/evidence 掩码、CRPA FP32 执行、原始校准行落盘、未执行结果标记。没有增加新的方法损失、教师、标签、阶段或控制规则；不改变 CRPA 对齐拓扑、crossing 公式、训练 epoch 或 final-EMA。当前已执行的是 CPU 函数提取回归及新记录辅助函数测试，**不是完整仓库/GPU/DDP/LIBERO 验证**。GitHub 当前连接只提供读取，交付物是待应用补丁；不得编造远端提交。

本版统一了原主文档中与已有 CRPA 代码不一致的定义：progress 输入使用 **native 单帧 CLS/本体投影**；默认匹配分数为 **dual-softmax log score**；对比项是 **soft-target cross entropy**；边界使用**同一路径的端点联合后验及内容位移**；效果目标是**端点分布因子化近似**，不是物理事件真值。同步写明计算复杂度、恢复前缀缺口、校准用途和测试边界。

本版没有悄悄增加新的冻结教师、EMA 标签教师、仿真标签、世界模型、控制器或对齐拓扑。下面的 `CODE` 表示基线源码实际存在；`SPEC` 表示应满足的接口；`FIX` 表示已发现而仍需代码修复/回归的事项；`HYPOTHESIS` 不是已验证结论。**说明一个问题不等于已经修复，文件存在也不等于已运行。**

### M0.3 执行规则

不明白、缺来源、代码与规范冲突时，先报告受影响文件、实际输入输出和备选处理；不得自己换方法。结果不好先审查数据、实现、优化、评测，不删模块、难任务、失败样本或改变成功判据。新数据写新目录，保留所有失败回执，不覆盖官方数据或运行冻结源码。禁止编造命令、API、测试通过数、成功率和训练 ETA。任何新增标签/输入、损失定义、对齐拓扑、容量、数据或预算变化须在两份主文档同步记录，再按授权执行。

主研究不人工添加操作阶段标签。离线物理审计可以使用已批准的 P 证据，但必须与 W 的特征、目标、阈值拟合和推理隔离；仅仅“没有送到推理输入”不足以证明没有使用特权监督。

### M0.4 ENG-20261005-PERF-08：等价计算优化，不改研究目标

本轮源码锁：`c80a695b56f442ea430044f89ce2856e3defe6ad`。交付是可核对原 blob 的源补丁，不是已推送 commit 或已测 GPU 吞吐。改动直接进入本方法文档与实验文档；旧工程回执保留历史，不回填成功状态。

**已经写入本补丁的执行修改：**

1. `logical_batch_gradients.py`：单个微批已覆盖整卡 logical batch 时，全部真实分母已经获得，将 locator/match/invariance 与其他损失联合反传；不再逐项 `autograd.grad(retain_graph=True)`、保存全参数梯度、再逐项注入。共享 prompt/visual frontier 的 VJP、AMP loss scaling、rank-mean 同步保留。多微批仍走旧通用路径，`single_microbatch_fast_path=False` 可作同方法旧执行参照，不是消融 loss。
2. `structured_training.py`：A–B、A–C、B–C 每个 alignment 计算一次，在 pair/boundary/requirement/cycle 间共享可微结果。保持原三组 pair 平均及全部 cycle 方向，不做跨 update 缓存。
3. `progress_alignment.py` 与新 `crpa_execution.py`：前向/后向 lattice 按反对角线批量执行；匹配与 drop 后验向量化；精确端点联合后验按源行分块计算。它仍是原 match/drop pair-HMM、同 log-sum-exp 与 FP32 契约，绝非用边缘概率乘积近似 joints。联合输出的总大小依旧是 `O(N*M*(N+M))`，优化不消除这个方法成本。
4. prompt progress pooling 与 detached content targets 按 chunk batch 计算，保留独立 readout、真实 token mask、token-order、native 内容与 target detach。没有减少结构区域、动作或历史输入。
5. `joint_workspace.py` 与新 `gradient_diagnostics.py`：每个参数仍逐项检查有限性和是否有梯度，但把标量留在设备端汇成表，再按设备一次回传。效果梯度的统计和 detailed 输出字段保留；不靠取消检查提高利用率。

**本轮刻意未改：** DataLoader worker/RNG 协议、DDP reducer/归约顺序、逐 rank mean 目标定义、loss 系数/软目标/阈值、三提示数量、第二次动作条件预测、正式 epoch/final EMA，以及数据/推理输入。非零更新、真实 GPU/NCCL 吞吐和成功率必须由 SSH 执行后单列回执。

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

### M0.5 核心问题与辅助训练机制的再审查

核心仍是：从单条行为提示中保留任务要求、允许可替换的执行方式；失败后根据当前世界与本次执行证据重新选择尚未满足的要求。**三提示、pair-HMM 或第二次去噪预测本身不是核心贡献。**

| 机制 | 实际作用 | 能支持的结论与限制 |
|---|---|---|
| A–B 跨实现对应 | 给没有人工阶段标签的 W 提供内容对应/弱进度训练信号 | 是当前 W 的一个实现选择；对应不是真实效果，更不是因果必要性 |
| 同 query/同噪声的 A/B 去噪预测一致性 | 对“换成同要求另一合法示范”施加行为层面的不变性约束 | 比单纯 sparse gate 更贴近 replaceability；但 actor 忽略 prompt 也能降低此损失，必须有 wrong-requirement 对照 |
| C 与三向 cycle | 检查跨示范对应的传递一致性 | 额外正则，不是单示范部署的必要条件；三方一致也可能一致地错误 |
| 历史比较起点 r 与当前 t | 为“本次实际前后变化”提供因果时间内的观测证据 | 不等于证明机器人动作是变化的唯一原因；缺 r 不妨碍当前定位/动作训练 |
| recovery correction BC | 教 actor 从实际失败状态采取可执行纠正 | 正确定位不自动等于会恢复；只截 correction suffix 还需确认保留失败前缀的观测可读性 |

BPP 原论文 §3.3 已利用同任务其他示范的 query 做训练，没有显式跨示范对应标签，并非没有任何跨实现泛化压力。其 prompt lookup 是当前观测驱动的注意力，不是强制按时钟单向推进的程序；不得把“原 BPP 必然按动作时间推进、不能重新定位”当作已证明前提。它还指出 task grouping 决定策略能否保留示范指定的抓取方式；因此不能把所有路径差异都标成冗余。

**独立方法判断：** 单提示部署没有因多提示训练而改变，但把 C、全三组 alignment、两次 actor 预测都视为不可撤回的理论必需，会造成设计膨胀。当前保留已批准配置，先消除等价冗余；后续若在配套实验中 C 不能产生独立收益，应提出“pair 核心、triplet 辅助消融”的方法修订，不能凭性能预算静默删掉它。第二次动作预测则需以真实 prompt 敏感性而非仅 L_inv 下降证明价值。

**关键可辨识性风险：** 当前 W effect target 是两个状态后验的 crossing 近似。若参考与当前实际相同、两边后验均为 `[0.5,0.5]`，该式仍给 crossing=0.25；confidence 可能将其屏蔽，但这不能使 crossing 在一般情况下成为物理真值。与 teacher 一致的 Verifier 可能只是复制同一 progress 空间的偏差。三提示 cycle 不能自动解决这一点。必须分别验证内容对应、真实效果辨别、失败后动作，而非把三者称作一个已验证概率。

**新增数值风险（只登记，未改 loss）：** 对20个 logit=0的区间，noisy-OR 给 `1-2^-20`，现有 eps=1e-6 clamp 可使区间概率处于上限，从而全部边界梯度为0。CPU 合成复现不证明实际训练已发生同样饱和。SSH 在既定真实 batch 上记录未截断概率及截断比例即可核实；本补丁不修改 clamp、初始化或目标。若真实出现大面积饱和，应单列数值/目标审查，不能提高/降低标签来制造梯度。

外部依据（已阅读，不是本方法有效性证明）：BPP §3.3/§4.1（https://arxiv.org/html/2606.30457v1）；TCC（https://arxiv.org/abs/1904.07846，经典两视频往返不要求三个独立提示）；XIRL（https://proceedings.mlr.press/v164/zakka22a.html）；GTCC（https://openaccess.thecvf.com/content/CVPR2024/html/Donahue_Learning_to_Predict_Activity_Progress_by_Self-Supervised_Video_Alignment_CVPR_2024_paper.html）。这些工作说明跨视频表征/进度研究已有基础，因此创新必须由提示替代性与真实失败下的重新读取带来的控制收益支撑。

## M1. 固定来源与原代码复用

### M1.1 源码锁

BPP：`real-stanford/behavior_prompting`，原生锁 `ec29e62dde999ac3423df7d99a773c1dd28b480e`。VGGT：`facebookresearch/vggt`，锁 `a288dd0f14786c93483e45524328726ab7b1b4ce`。这些是项目固定版本，不是声称当前上游 HEAD。TS-BPP 审查快照见页首；实际开训必须固定新的实施 commit，并保存完整 resolved config、依赖、子模块和数据 hash。

下文 `TN/` 仅表示 `behavior_prompting/train_network/`，不是现成 shell 变量。

| 原生文件 | 保留职责 |
|---|---|
| `TN/model/prompt/prompt_obs_encoder.py` | BPP prompt/current 键组织、缓存与条件输出概念；不能把 TS 当未修改 BPP |
| `TN/model/vision/transformer_obs_encoder.py` | timm 视觉骨干、相机投影、native 本体投影、图像增强/归一化 |
| `TN/model/common/transformer_decoder_with_attention.py` | cross-attention decoder 与 `memory_mask`；阶段偏置走此通路 |
| `TN/model/diffusion/conditional_unet1d.py` | 原 FiLM-CNN 动作去噪器 |
| `TN/policy/diffusion_unet_policy.py` | 原动作表示、噪声目标、scheduler、normalizer 与优化器约束 |
| `TN/utils/prompt_util.py`、`TN/common/sampler.py` | 原 chunk/padding 语义；TS 的因果源索引独立审计 |
| `TN/dataset/libero_replay_image_dataset.py` | 原图像翻转、resize、旋转表示与读取接口 |
| `TN/workspace/train_policy_workspace.py` | 原训练预算、学习率缩放、EMA；TS 使用显式 adapter |
| VGGT `layers/block.py`、`attention.py`、`mlp.py`、`layer_scale.py` | Transformer 层组件，不加载完整几何网络或其预测头 |

原 BPP 的条件不是一个任意 768 维向量。LIBERO 默认当前 10 个 tokens 与 lookup 10 个 tokens 拼接后 flatten，通常为 `2×10×768=15360`。以实际 shape 检查为准。保留 native sink tokens（该配置为4）和 padding 约定。

### M1.2 当前 TS 实现定位

核心包为 `implementation/tsbpp/`。本次已核对 `progress_alignment.py`、`prompt_tokenizer.py` 的 CRPA 核心路径、`joint_configuration.py`、`libero_epoch_evaluation.py` 相关路径和主文档；**没有据此声称整个仓库及所有依赖逐行审查完成**。执行代理仍需完成触及的完整调用链审阅并记录，不可重复无目的全仓检查来拖延测试。

## M2. 动机、任务与创新主张

行为示范同时包含任务要求和一次具体实现。模型可能因为手臂已经走到示范后半段而读取下一个交互，即使物体没有被抓起、抽屉仍未打开；也可能把示范中的绕行当成任务要求。我们要学习的不是按时钟推进，而是**从观测到的结果重新解释提示中现在仍然需要的交互**。

两个目标采用共同表示：跨成功实现约束提示中值得保留的状态/交互内容；同一内容同时参与动作条件化与 reference→current 效果比较。恢复不等于总回到起点，也不等于给 policy 一个外部 retry 指令。

**可识别性限制。** 某特征在全部示范出现，仍可能只是共享采集习惯；某动作在不同示范缺失，也可能属于合法替代技能。没有合适的路径变化、任务差异和失败证据，无法仅靠统计对齐证明“必要”。论文最多在明确的数据支持和干预范围内证明功能性分离，不宣称发现所有因果必要条件。

TCC 的时序循环一致性、XIRL 的跨实现进度表征，以及 CVPR 2024 的自监督活动进度/可丢弃对齐是相关基础 [R1–R3]。它们不直接证明我们的节点是必要要求、生成的弱标签是真实效果或 BPP 会恢复。CRPA 的名字、模块数量、使用 Transformer/DP 本身不是创新证明；必须用配套实验区分“额外进度头/数据”与“提示要求和实际效果的共同建模”。

## M3. 变量、概率与三种不同语义

令示范 `D={(o_j,p_j,a_j)}`，其中 `o` 为图像，`p` 为本体，`a` 为动作；为避免与定位概率混淆，代码中本体采用具体 key。`H_t` 是当前及真实已发生历史；`A_t` 为接下来一个动作 chunk。模型为：

\[
A_t\sim\pi_\omega\big(A_t\mid H_t,\operatorname{Lookup}(\mathcal S_D,\beta_t)\big).
\]

`S_D=[s_0,g_0,...,g_{J-1},s_J]`。`s_i` 是提示局部任务状态证据，`g_i` 是从该状态向后续要求推进的交互内容，可含8个有序 tokens。它们都是多维表示，不是箭头、人工技能名或单一仿真布尔条件。

必须分开：

- **当前状态支持**：现在看起来符合哪些 `s_i`，由 Locator 输出 `p_t(i)`。
- **本次有向效果支持**：从真实参考 `r` 到当前 `t`，是否出现指定 `g_i` 的实现证据，由 Verifier 输出 `u_{r:t,i}`。
- **运行进度承诺**：是否更新已确认进度、尝试参考与读取分布，由 runtime 维护。

历史上曾成功、现在仍满足、这次参考之后新实现，不是同一目标。CRPA 的匹配后验、soft crossing、Verifier sigmoid、runtime committed state 也不是同一个概率，日志不得统一叫 `success_probability`。

`b_t` 是运行状态/分布，不是额外 encoder：保存 belief、committed state、attempt reference、最后消费的证据身份、确认计数和预算。`beta_t` 是 `J` 个交互的读取优先级。它不能直接用 `u_t` 归一化替代，因为已完成交互通常不应获得最高执行优先级。

## M4. 数据与张量契约

### M4.1 原生当前与动作

LIBERO 当前输入保留两相机 RGB、EEF position/orientation、gripper 状态；键与排序由 shape_meta/native encoder 决定。典型动作 raw7 为3平移+3旋转+1夹爪，模型采用10维旋转6D表示；horizon16，执行前12。不得重复旋转转换、重复归一化或在 policy/runner 双重截断。

示范按原生20动作一 chunk（数据20Hz，约1Hz参考观测）。读取独立真实终帧，不把补零动作当终态。存档末帧有图像但无后继物理 state 时，图像仍可用；**不存在的物理标签保持未知**。

### M4.2 提示输入

以下是实际 tokenizer 关键参数名；`N` 是普通 chunks 数，不是语义阶段数：

```text
chunk_obs[key]       [N,*native_shape]
actions             [N,20,Da]
action_valid        bool[N,20]
chunk_valid         bool[N]
obs_times[key]      [N]
action_times        [N,20]
terminal_obs[key]   [*native_shape]
terminal_time       scalar
```

输出 `PromptTokens` 同时携带结构 `chunks`、`progress_chunks`、模态、真实源时刻、action/source/chunk 映射。有效性筛选后，两种 chunk 列表数量相同，包含真实终态 chunk；一个源 chunk 不能重复 append 成两条进度行。

### M4.3 训练组织

每个逻辑 task batch 有一个 actor prompt `D_a`，附加一个独立成功 prompt `D_b`；需要三向 cycle 时再取 `D_c`。它们 exact-task 相同、来源独立、role 同属当前 TRAIN 或独立 VAL，均不同于 query episode；recovery 不进 prompt pool。

主 actor 采用 `unroll_steps=1`。每个 query 额外有真实 `comparison_reference` 和最多8个低维因果历史条目，包含已执行 action/proprio、相对 offsets、validity。时钟只作因果读取与证据身份，不输入 CRPA 的 episode 进度坐标。

辅助完整成功提示可离线读取全部过程；query 分支不能读取当前之后的图像或动作。任何 metadata、任务 UID、P 标签、retry marker 不进入普通 observation key 遍历。W target 只进入 loss，不替换 forward 中模型自己的结构或 beta。

## M5. a′：结构 token 与 CRPA 内容视图

### M5.1 结构路径

同一可训练 BPP 视觉骨干输出 CLS 与 patches。结构路径默认每相机4×4不重叠区域均值加CLS，即17 tokens；两相机34，三个本体key各1，20动作各1，普通 chunk 通常57 tokens。区域采用 floor 分界，避免14→4 adaptive pooling 重叠。原 `forward_head` 和归一化必须保留。

新增动作 MLP `Da→256→768`，每步单独 token；新增结构本体 MLP `d_key→256→768`。结构 tokens 加模态、相机、chunk 序号、chunk 内动作序号。容量4×4/7×7/原patch grid 的比较是实验，不得因成本私自削减当前规格。

两层 local blocks 得到局部 payload；另以3组 Chunk→Global 交替块解释上下文，输出 gate/boundary。默认 d768、8heads、FFN3072、GELU、pre-LN、VGGT LayerScale初始化0.01。保留 license，不用 VGGT camera/register/geometry head，不装载完整 VGGT 几何权重。

**上下文通路只决定选择和边界；被选的值来自局部 payload。** 不新增未受选择约束的全局内容旁路交给 actor，否则稀疏门可能只是在表面删 token。单帧 ViT 已含全局空间信息，gate 模式也可能编码信息，因此这个结构本身仍不证明信息论解耦。

### M5.2 CRPA 输入：以当前代码的 native parity 为准

`progress_chunks` 不使用上述57 tokens直接去掉位置后的版本。当前 `prompt_tokenizer.py` 实际使用：

```text
每个真实观测帧：
  每台相机的 native 已投影 CLS（不含16个区域tokens）
  + 每个本体key的 native key_projection_map 输出
  不使用 TS 结构专用本体 MLP
  不加 TS modality/camera/chunk/action-order embedding
  不含 action、time、task ID、terminal flag
  → 通常 [5,768]
```

CRPA 的 current 输入取 native horizon=2 内**最新真实帧**的相同模态 tokens；reference 使用其实际一帧。原 actor 仍使用完整两帧；没有删除 actor 观测。三类输入必须做同帧数值对照，不能仅因为最后维度都是768就声称同空间。

native per-key projection 已带来的模态差异保留；这里不额外设计语义 camera ID。progress 内容在任何结构 temporal/global mixing 之前获取，不能从已经混入 chunk 序号的 embedding 中事后减一个位置向量冒充 position-free。

### M5.3 ProgressStateEncoder（CODE）

输入 `[B,Nm,768]`：token LayerNorm → 一个 learned query 的4-head MHA（dropout0）→ query residual/out LayerNorm → MLP `768→768→256` GELU → LN256 → fp32 L2 normalization。得到 `z∈R^256`。同一 encoder 用于 prompt/current/reference。

额外 `content_decoder:256→768→768` 仅用于辅助内容重构。target 是输入 state tokens 经无可学习仿射的 functional LayerNorm、token均值、L2 normalize 后 detach。该 decoder 不进入推理动作路径。

这里的 target 仍来自共享可训练 backbone，**不是独立冻结教师**；detach 只切断当前 target 侧梯度，不防止跨更新漂移。当前没有新增 EMA target teacher。重构约束可以缓解一些塌缩，但也可能保留路径/本体姿态等 nuisance，须实验核查，不能声称从理论上排除全部塌缩。

## M6. 有序结构、证据读取与边界

### M6.1 选择门

ContextEvidenceSelector：LN768→Linear768,256→GELU→Linear256,1 得到 log-alpha。hard-concrete 默认温度2/3、gamma=-0.1、zeta=1.1：

\[
v=\sigma((\operatorname{logit}(u)+\log\alpha)/\tau_z),\quad
z=\operatorname{clip}_{[0,1]}(v(\zeta-\gamma)+\gamma).
\]

推理用确定性 relaxed gate；训练用重参数化随机门。预算项为分模态 expected-nonzero 率与各合法状态/交互最低证据覆盖，默认最低期望计数1。覆盖仅要求“有值可读”，不是指定必要动作，不能把 gate 小当作冗余真值。

### M6.2 边界与实际载荷

模型在真实动作轴预测 boundary logits，提取内部 peaks；离散提取/NMS 索引停止梯度。actor loss 不会直接穿过离散边界。内部边界最小间隔与真实起止端点约束分开；不能用0.2s内部间隔抹去距终点0.1s的合法事件。不能由 W/P 标签直接插入边界或移动标签时刻。

状态读取保留有限前后真实观测，pre/post与source camera/proprio区分，不能让中点归属产生永久无人读取的有效观测。真实终态单独记录；早一帧的 P 条件不能搬到末帧时间。同一观测被多个节点复用时保留显式来源，报告重复率，不把重复节点当成多个必要条件。

### M6.3 s/g 聚合

`s_i`：learned state query 对选择后的局部 vision/proprio 证据 cross-attend，再LN/FFN，输出 `[J+1,768]`。

`g_i`：8个有序 learned queries，在两预测边界间选择后的 action/vision/proprio 上做2层 cross-attention+FFN，输出 `[J,8,768]`。不能均值所有动作替代其内部顺序；不能重建全部rawaction来反向要求g必须保留示范精确路径。

memory 为交错 s/g、sinks、padding。`token_transition_id` 仅 g 对应 i，state/sink 为-1。输出 `state_valid/transition_valid`、实际 `state_source_masks/transition_source_masks` 和 source times。

### M6.4 结构与 CRPA 连接

由实际读取源 chunks 构造 `R_s[J+1,N]`、`R_g[J,N]`。这些是模型窗口/选择支持，不是标签。保存其计数或归一化约定，不能在不同 consumer 中默默换含义。

\[
C_s=R_s^a M^{ab}(R_s^b)^T,\qquad C_g=R_g^a M^{ab}(R_g^b)^T.
\]

当前 `requirement_consistency_loss` 对这些 affinity detach，约束 s 的加权余弦相似；g 当前先对8个subtokens取均值再做一致性。因此**此项loss尚未监督g内部完整顺序对齐**，不能写成逐subtoken一致。actor充分性、任务差异和过程保持实验仍不可缺。

## M7. b′：Change / Execution Evidence Encoder

**REFSCALE-v2接口：** W参考的progress编码只消费同次前向得到的native view；以下enriched history仍专供执行证据，不能再次拿它冒充native reference。API、mask和旧消费者兼容约束见页首。

保留 native current 两帧和一份真实过去 reference；长历史主要为8个以内的低维 action/proprio 条目，按实际时间有效性组合，绝不全面展开8份历史RGB。训练时可训练视觉图不可跨 optimizer step 缓存；同一步去重的梯度需累计所有使用方。

Evidence encoder 默认 d768、2层TransformerEncoder、8heads、FFN3072、pre-LN；全部输入已经发生，因此窗口内可双向attention。4个learned queries读出 `[B,4,768]` effect evidence；独立state query读出 `[B,768]` 供Locator。它不是高斯地图，也不必等于简单 after-before 差。

参考 `r<t` 同episode，采样不依赖正确阶段。训练覆盖长/短间隔，推理参考来自模型实际attempt记录。两种采样有分布差异，必须评估而非假定等价。没有参考/历史缺失时效果权重0，不伪造旧图像。

**恢复前缀契约：** correction-only BC 数据能教 actor 从失败状态行动，但不自动包含失败尝试开始前的reference。原连续轨迹须保留；需要用前缀时，通过明确 source mapping 只读因果 RGB/proprio/已执行动作作为历史，失败/干预动作的 BC mask 仍为0。采集器的 failure/attempt/predicate字段只作审计，不作模型特征或W完成标签。若现有训练adapter只见纠正suffix，必须报告“前缀未接入”，不得声称训练了完整失败—效果反事实。

## M8. State Locator 与弱定位目标

### M8.1 学习网络

`z_t^state[B,768]` 与 `s[B,J+1,768]`：
\[
r_{t,i}=\operatorname{MLP}([z_t^{state},s_i,z_t^{state}\odot s_i]),\quad p_t=\operatorname{softmax}(r_t+mask).
\]

MLP `2304→768→256→1`，中间GELU，各节点/任务共享权重。状态有效mask与不确定性另存。无效节点不参与归一化；没有任何有效节点不能送全-inf至softmax后继续动作。

### M8.2 W teacher-like target（不是独立教师）

`project_current_to_states` 当前实现：
\[
q_t(j)=\operatorname{softmax}_j(\langle z_t^{cur},z_j^D\rangle/\tau_q),\quad
\bar p_t=\operatorname{Normalize}(q_tR_s^T).
\]

弱定位loss为 `CE(stopgrad(bar_p_t),p_t)`，权重为当前代码的有效支持、状态匹配支持和 `1-normalized_entropy(bar_p_t)` 的乘积。**这些权重是模型支持启发式，不是已审核的可见性概率。**

该softmax总会寻找最近prompt内容。陌生状态也能产生低熵错误分布；低熵不是已知/OOD判据。多个节点共享一个帧、重复出现相似场景时，定位可以不可辨识。不能强制唯一GTstage，也不能用低定位loss证明微阶段准确。弱目标和forward节点支持相关，detach不消除所有自我强化。

当前 projection 无额外unknown类；新增 open-set head、历史条件化teacher或滞后teacher属于需记录的方法变更，不在本版暗中实现。

## M9. Effect Verifier：什么被预测，什么没有被证明

### M9.1 网络

对每个 `g_i[8,768]` 与 `e_{r:t}[4,768]`，REFSCALE-v2先做 `e_hat=LN_memory(e)`，再由原2层cross-attention（g为queries，e_hat为memory）比较；池化后先做 `LN_score(mean_K(decoded))`，再由原 MLP `768→256→1` 输出 `[B,J]` logit。两个norm沿特征维、affine=True、eps=1e-5；有效性mask原样，memory padding在norm前后清零。原none模式仅作显式诊断；新增规范见页首MCR-20261006-REFSCALE-01。此为网络候选而非与旧网数值等价；sigmoid仍只是支持分数，不保证物理校准。与Locator共享必要底层特征，但不能用Locator概率直接充当Verifier输出。

### M9.2 当前 W crossing 定义

\[
\tilde y_{r,t,i}=\Big(\sum_{k\le i}\bar p_r(k)\Big)
                    \Big(\sum_{k\ge i+1}\bar p_t(k)\Big).
\]

这对应**以两个端点边缘分布的乘积近似跨越事件**；只有附加独立性和进度语义成立时才可解释为相应概率。它不是从同一有向轨迹联合后验精确积分出的事件，也不证明物理效果发生、持续或必要。

训练用 `BCEWithLogits(u_logit,stopgrad(tilde_y))`，当前权重包括reference/current支持、两端 `1-Hnorm` 和transition支持。当前validreference只是因果/载荷资格，不是“恰好处在该g的必要前提”的真值。

端点均在之后不等于本次新完成；端点前后相同不能排除中间开—关；回到早期状态不证明这一段完全没有发生过效果。因此本版目标称 **weak directed progress-crossing target**，而不是通用事件计数或“当前满足”classifier。P-I必须使用自己的参考到当前物理语义，不能混作同一标签。

### M9.3 恢复与反例

允许的证据应该覆盖：固定g，动作相似但结果不同；固定g，路径不同但合法效果相同；固定e，要求不同而不都应满足。不能将所有其他g当负例，因为同一执行可能满足多个兼容要求。

完整失败/回退在线历史不应被强制单调匹配，否则可把失败变成时间推进。CRPA的单调约束用于成功实现间的对应；query当前/参考保持内容定位，runtime允许re-anchor。目前端点内容可能仍误认抓空为成功，此点必须由真实失败测试证伪，不能由公式名称担保。

## M10. Runtime、belief 与阶段感知 lookup

### M10.1 职责分离

`p_t`负责当前状态证据；`u_{r:t}`负责有向效果；`b_t`负责记录；`beta_t`负责读取。actor训练使用模型自己的soft beta，并按当前方案detach其梯度。推理时定位/核验分歧不自动终止，不自动推进，继续围绕仍未确认的要求读取并生成动作。

前向commit需要合格的新证据、经过批准校准的效果支持、下一状态支持和固定确认次数（当前工程默认2）。反向re-anchor使用新的允许观测持续支持更早状态及预算规则，不使用未训练的特权rollback标记。具体阈值从冻结规则/VAL校准取得，不能用0、0.5、1补丁恢复动作率。

传感器/历史损坏、没有任何合法交互载荷、episode完成、真实预算耗尽等可hard stop；“不可恢复”必须有允许证据，不能从未知标签假装知道。状态机不创造纠正能力，actor还需要失败附近的有效纠正数据。

每个证据使用 `(episode,prompt_version,reference_observation_id,current_observation_id)` 身份去重。相同frame反复调用不能累计完成次数。改变prompt/episode清理缓存和belief；普通决策不重编码完整prompt。已消费的历史完成事件不可当作新attempt效果反复提交。

### M10.2 原BPP transformer如何改变

当前 native tokens `C_t[B,Nc,768]`作为queries，结构memory作为keys/values。g tokens增加：
\[
\ell^{new}_{t,k}=\ell^{content}_{t,k}
+\lambda\log(\beta_t(i(k))+\epsilon).
\]

state/sink无g偏置，padding为-inf。调用原BPP decoder的 `memory_mask[B*heads,Nc,Nmemory]`；不能只修改一个返回attention可视化而没改变实际计算。保留current positional embedding和原decoder层数/参数化。返回lookup `[B,Nc,768]`，再与原current在token轴拼接flatten交给FiLM-CNN。

全无效行必须跳过decoder并显式返回valid=false；零向量条件不是合法动作计划。不确定但仍有有效belief和载荷的行，与全无效行分开。

### M10.3 校准不等于证明

W-CRPA VAL软标签拟合出的operating point仅表示对**该弱目标**的判别/一致性，不证明物理成功校准。P条件若用于选择部署阈值，则应声明P-calibrated设置，不能称纯W。最后EMA固定后做校准，不以校准好坏选择早期epoch。

未达到声明的可部署条件时，不生成任意fallback阈值。若未实际rollout，报告 `not_run_non_deployable`、实际trials=0、measured_success_rate=null；不得伪装成真实0/300。旧实现返回的行政零分必须与实测成功率分列。此为报告契约修正，不是绕过完整模型门控做主结果。

## M11. CRPA 概率模型与完整损失

### M11.1 默认对齐拓扑与分数（CODE）

输入 `Z_a[N,256]`、`Z_b[M,256]`，fp32单位向量。定义：
\[
S_{ij}=z_i^Tz_j/\tau_p,\quad
s_{ij}=\log\operatorname{softmax}_{j}S_{ij}+\log\operatorname{softmax}_{i}S_{ij}.
\]

默认 `score_mode=dual_softmax`；`raw_cosine`仅显式消融。固定drop score `d_drop=-1`。格点路径有match `(i,j)→(i+1,j+1)`、drop-left、drop-right三个移动。每条路径match是一对一；软后验可以在多个位置分散，**这不等于一对多/多对一DTW**。

它是全局归一化的单调路径权重模型；采用pair-HMM式forward/backward并不代表局部转移已校准为物理概率。不同速度可以通过drop部分观测，但严格一对一对长短悬殊/停顿有固有限制。更改拓扑需另记方法修订。

### M11.2 Forward / backward / marginals

\[
\alpha_{i,j}=\operatorname{LSE}(\alpha_{i-1,j}+d_{drop},
\alpha_{i,j-1}+d_{drop},\alpha_{i-1,j-1}+s_{i-1,j-1}).
\]

起点alpha00=0，边界为连续drop得分；反向beta为对应suffix log partition。`logZ=alpha[N,M]`：
\[
M_{ij}=\exp(\alpha_{i,j}+s_{ij}+\beta_{i+1,j+1}-\log Z).
\]

drop posterior对对应skip edges求和；必须满足每个left/right item的match mass+drop=1。不能丢掉drop再把极小match质量归一化成“高置信”。长度/顺序本身仍是先验：即使没有time输入也可能生成偏对角路径，必须做constant、wrong-task、非匀速和停顿反例。

### M11.3 对比项：修正旧centroid公式

令 `Q_ab=row_normalize(stopgrad(M_ab))`，`m_a=M_ab.sum(-1)`；对比logits `L=normalize(Z_a)normalize(Z_b)^T/tau_c`。当前代码是：
\[
L_{nce}^{a\to b}=
\frac{\sum_i\operatorname{sg}(m_i)\big[-\sum_j Q_{ij}\log\operatorname{softmax}_j L_{ij}\big]}
{\sum_i\operatorname{sg}(m_i)}.
\]

两方向取平均。**不是**把soft匹配的centroid放入一个独立exponential分子。软目标和表示来源相关；NCE高loss并不保证常量表示获得非零纠正梯度，必须检查实际梯度与多seed结果。

### M11.4 Cycle、质量与内容项

显式DROP分布为 `[M,d]`，组合 `M_ac_via_b=M_ab M_bc`，`d_ac_via_b=d_ab+M_ab d_bc`。当前cycle为direct与composed的symmetric stop-target cross entropy，平均三条方向。相同但弥散分布CE不为0；报告KL/分布差等诊断时必须另命名。all-drop也能循环一致，不能据此当正确对应。

质量项：两轴平均match mass低于 `min_match_mass=.4` 的平方hinge均值。严格一对一要求较长轴平均mass上限为 `min(N,M)/max(N,M)`；小于.4时当前双轴floor不可同时达到。启动前统计此情况，不能靠调高权重让不可能约束成立，也不能偷删长demo。

terminal项：同exact-task独立成功示范的真实末帧progress余弦一致；不强制起点相同。内容项见M5.3。二者是归纳偏置，不代表整个末端画面必须逐像素一致或所有初始阶段均可对应。

### M11.5 边界：exact joint + shared change

对相邻left chunks i,i+1分别匹配到j<k，同一路径联合后验：
\[
J^a_{i,j,k}=\exp(\alpha_{i,j}+s_{i,j}+(k-j-1)d_{drop}
+s_{i+1,k}+\beta_{i+2,k+1}-\log Z).
\]

这允许另一实现中间drop，不使用不相关的 `M[i,j]*M[i+1,k]` 替代联合后验。令 `delta(x,y)=||normalize(x)-normalize(y)||/2`，当前salience：
\[
a_i=\sum_{j<k}J^a_{i,j,k}\sqrt{\delta(z_i,z_{i+1})\delta(z'_j,z'_k)},\quad
w_i=\sum_{j<k}J^a_{i,j,k}.
\]

左右轴对称。连续可对应但无内容变化时salience应低；大的共同ego-motion仍可能salience高。`a_i`是有界共享变化分数，**不是已校准的物理boundary发生率**。`w_i`是匹配支持，不是语义visibility。当前a已含J质量，loss还用w加权，必须如实记录，不声称质量完全独立。

对应真实chunk action interval `I_i`，模型 `p_any=1-prod_{v∈I_i}(1-sigmoid(l_v))`，用log-space稳定计算，对detach(a_i)做weighted BCE。这只给“间隔内存在变化”的弱信号，不制造精确20Hz事件时刻。没有合法载荷权重0；小变化/遮挡不能自动解释为内部没有必要阶段。过分段与短边界仍需诊断。

### M11.6 总目标、默认值与梯度

\[
L=L_{act}+\lambda_p L_{prog}+\lambda_m L_{match}^W
+\lambda_b L_{boundary}^W+\lambda_q L_{loc}^W
+\lambda_z L_{select}+\lambda_i L_{inv}+\lambda_r L_{req}.
\]

`L_prog`包括NCE、mass、terminal、cycle、content anchor。`L_req`见M6.4。`L_inv`使用同query、同动作target、同扩散noise/time/input perturbation，对合法可交换prompts比较去噪预测；不要求任意两个合法执行轨迹逐点一致。

当前ProgressAlignmentConfig默认：temperature=.1、drop_score=-1、contrastive_temperature=.1、min_match_mass=.4、nce=1、mass=1、terminal=.25、cycle=1、target_temperature=.1、content_anchor=.1、dual_softmax。动作/辅助联合默认沿原配置：match=.1、boundary=.1、locator=.1、selection=.001、invariance=.05；新增progress/requirement外部权重必须从当前实际JointLossWeights/resolved config读取并记录，不能把本表当未核实的完整config。所有默认是工程起点，不是优化结果。

| 路径 | 允许梯度 | 禁止的直接梯度 |
|---|---|---|
| L_act | native actor/lookup、s/g、选择、共享感知 | 不穿过离散峰值；按当前方案不经beta训练locator/verifier |
| L_prog | progress encoder、共享感知；内容decoder仅content项 | target分支detach；无P/UID/time特征 |
| L_loc / L_match | 对应head、s/g、evidence、共享主干 | 不通过弱目标回传CRPA/目标support |
| L_boundary | boundary logits及其前向特征 | 不把target后验当forward边界 |
| L_req | s/g输出 | affinity与对应权重detach |
| L_inv | 两prompt条件与actor/共享路径 | 不用不同noise比较；不借GTstage对齐 |
| 数据与时钟 | 无 | 标签、UID、split、sim state没有梯度 |

共享主干使各支路间接影响下一步target，这与当步detach不同。这里没有宣称完全独立教师。逻辑batch全局有效denominator归一化，DDP/微批不得把每微批平均的平均当全batch平均。

### M11.7 数值与有效监督支持修订（ENG-20261005-CONTRACT-03）

`weak_locator_effect_loss` 保留 masked soft-target CE/BCE 的数学目标，但必须按下面次序计算：

1. target 与 confidence 在消费侧 detach；正权重的真实 target/logit 必须有限，错误输入显式报错。
2. locator target 先按预测的有效状态掩码裁掉不可用槽位；target 总质量为0的 query 是 unknown，同时不计入 loss 和 denominator。
3. 在有效状态集合内做 log-softmax；之后把 invalid log-probability 槽位设0，再与 target 相乘。**不取消 attention/状态mask、不给无效节点概率，也不把NaN事后替换成零。**
4. effect 只在 effect_valid 且正权重的条目做 BCE。FP16/BF16 loss reduction 使用FP32，FP64数值参考保留FP64；无监督分支返回保持计算图连接的零。
5. `weak_progress_targets` 总是返回 `[B,J]` 的 effect_weight；可选 transition_support_weight 不传时显式 expand，而不是改变任何 unknown/reference 资格。
6. `_weak_progress_auxiliary` 的实际监督再乘 `query_valid & evidence.usable`，与既有 P 路径的真实 query 支持一致。Prompt 的 state_valid 只证明提示节点可读，不能使 padding query 成为已知状态。校准只纳入与 loss 一样有保留 target 质量的行。
7. `SoftMonotoneAligner.forward` 与 current→prompt 投影显式关闭外层 autocast 后执行已规定的FP32几何。`.float()` 本身不能保证其矩阵乘法避开BF16。没有更改DP转移、drop分数或crossing公式。

本轮 CPU 测试覆盖：混合mask、全无效、mask后零target质量、无reference/可选权重、target detach、有效logit梯度、双精度gradcheck、分母加权微批梯度/一步更新一致、BF16下FP32后验、tiny path枚举。一个合成5×6对齐例中旧autocast实现的posterior行守恒误差为0.0390625，补丁后为约3.58e-7；**这只是该算例的数值证据，不是实际LIBERO性能。**

测试使用从锁定blob提取的原函数与补丁函数，以及实际新增的记录辅助函数；未冒充完整包运行。完整源模块、原既有测试、真实batch/GPU/DDP仍须由SSH代理执行。必须继续分开报告 loss 非零、有效梯度、真实辨别力和恢复成功。

## M12. 保留原动作扩散模型

`ConditionalUnet1D`保留down_dims `[256,512,1024]`、kernel5、groups8、timestep embedding128、cond_predict_scale。FiLM按原实现 `scale*out+bias`，不默默换为 `(1+scale)*out+bias`。动作训练一次随机噪声时间步；推理16个去噪steps与训练前向次数分开统计。

native当前与lookup tokens拼接，原noise scheduler、normalizer、rotation transformer、action horizon16/execute12保留。EMA覆盖所有学习模块，不只actor。visual LR缩放、AdamW、梯度裁剪、mixed precision按固定BPP配置继承；world_size只按原规则缩放一次LR。

每次完整训练state保存raw模型、optimizer、scheduler、EMA、随机状态、normalizer、epoch/update计数及来源。final-EMA是评估权重，不应被当作含匹配optimizer状态的无条件resume权重。

## M13. W/P数据流、pair资格与监督来源

W运行名必须区分 `weak_progress`（CRPA）、`weak_obs`（旧固定W消费者）、`privileged_diagnostic`。实际枚举以源码验证；禁止用不存在的W CLI配一个P provider后自称W。CRPA读取pair/triplet的来源资格，不读取固定stage/effect标签。

exact-task相同是必要采样约束，不是充分可交换证明。需保留任务目标/必要顺序、episode UID、source fingerprint、作者成功来源声明或独立已批准资格。不同文件名、同一次replay不同camera、同轨迹复制都不能算第三独立realization。两条有用时可以训练pair loss；没有第三条则cycle资格0并报告，而不是克隆一条。

作者整体成功声明不等于逐UID物理验证；terminal observation存在不等于生成了新物理标签。P诊断只覆盖final condition时不能拿它监督完整中间技能。P用于收集成功筛选、P用于训练标签、P用于调超参/阈值、P用于独立审计要四栏记录，不能统称“只在loss”。

## M14. 一次训练与推理顺序

下面是**SPEC伪代码，不是现成上游API**：

```python
# 每个逻辑task batch；actor U=1
D_a, D_b, D_c, query = sample_independent_same_task_sources()
visual_pool = encode_unique_actual_frames_with_approved_views()
S_a, Z_a = encode_structure_and_native_progress_view(D_a, visual_pool)
S_b, Z_b = encode_structure_and_native_progress_view(D_b, visual_pool)
M_ab = differentiable_match_drop_alignment(Z_a, Z_b)
L_prog = pair_losses_and_content_anchor(Z_a, Z_b, M_ab)
if D_c is not None:
    S_c, Z_c = encode_structure_and_native_progress_view(D_c, visual_pool)
    L_prog += drop_aware_three_way_cycle(Z_a, Z_b, Z_c)
L_boundary = interval_shared_change_loss(predicted_logits, M_ab, Z_a, Z_b)
L_req = detached_affinity_requirement_consistency(S_a, S_b, M_ab)
current, reference, history = allowed_causal_query_inputs(query)
p, u, beta = model_predicted_locate_verify_and_read(current, reference, history, S_a)
weak_targets = stop_gradient(content_progress_projection_and_crossing(...))
L_loc, L_match = masked_losses_with_true_support_denominators(p, u, weak_targets)
L_act = native_diffusion_loss(current, S_a, beta.detach(), query.action)
L_inv = same_query_same_noise_compatible_prompt_consistency(...)
backward_full_logical_objective_once_with_shared_graph_accumulation()
step_native_optimizer_scheduler_and_full_model_ema()
```

部署只有D_a，prompt/structure缓存一次；每次获得新的真实观测、更新低维history/reference，计算Locator/Verifier与soft beta，读取g并生成新动作。效果没有确认不提交forward progress；观测支持更早状态可re-anchor。全部模型不能读取训练时Db/Dc、physical audit或source标签。不能因为模型不动就把oraclebeta塞入主结果。

## M15. 文件与接口执行清单

| 文件 | 具体责任与本轮状态 |
|---|---|
| `implementation/tsbpp/prompt_tokenizer.py` | CODE：结构tokens及native-parity progress view；做同帧parity回归 |
| `selection.py`、`prompt_structure.py`、`state_evidence_windows.py` | CODE：局部/上下文、gate、预测边界、真实载荷与R_s/R_g；拒绝伪支持 |
| `progress_alignment.py` | PATCH+CPU-CONTRACT：pooling、DP、exact joints、loss/targets；M11.7补丁已测，完整模块/GPU待验 |
| `evidence.py`、`history_features.py` | CODE：证据、定位、核验及native history投影；按loss分别审梯度 |
| `stage_lookup.py`、`structured_obs_encoder.py` | CODE：原decoder偏置、条件shape、共享特征接口 |
| `belief.py`、`structured_runtime.py`、`structured_inference.py` | CODE：soft guidance/commit、因果证据身份；需真实闭环回归 |
| `structured_training.py`、`logical_batch_gradients.py`、`joint_workspace.py` | CODE：W/P互斥、全局loss支持、共享prompt/视觉梯度 |
| `canonical_joint_batch.py`、`canonical_libero_dataset.py`、`causal_replay.py` | CODE：真实时间、单query、pair/reference；恢复前缀支持需实际确认 |
| `prompt_pair_supervision.py`、`joint_configuration.py` | CODE：来源资格、配置组合；不能以存在manifest推断全triplet覆盖 |
| `libero_epoch_evaluation.py`、`runtime_calibration.py` | PATCH：固定模型VAL原始校准行落盘；未执行score=null；不改变部署资格与控制规则 |
| `tools/*final_ema.py`、训练launchers | 以仓库实际文件/--help为准；P训练入口不自动等于W入口 |

“CODE”只说明读到实现，不保证连通/运行通过。未列出的辅助工具仍保留；禁止自动删除原功能来简化主链。

## M16. 必须有的实现回归

首先做纯CPU tiny contracts，再一个真实逻辑batch，不把一大串效果优于SOTA诊断设为第一次更新前提。

核心回归：prompt/current同帧native token相等；改变动作/源time/ordinal不改变CRPA内容；queryfuture/P/UID无输入路径；枚举tiny DP的logZ/M/drop/joint；显式drop cycle；内容不变边界salience低；masked CE不NaN且target无支持行不计分母；reference在未来/跨episode拒绝；sameframe重复不能累计commit；全无效memory不能softmax；微批/shared graph梯度与串行参照相符；checkpoint finalEMA与rawresume各自正确。

合成“失败”“阶段”只用于数学fixture，必须标 synthetic，不作为实际恢复标签证据。测试输出必须带命令、返回码、版本、测试总数与失败项；之前会话的测试数不自动继承到本commit。

## M17. 失败模式与可证伪假设

| 风险 | 需要的反例/证据 |
|---|---|
| 顺序/时间捷径 | 不匀速、停顿、重复帧、相同内容不同index、wrong-task同长度；只去位置编码不充分 |
| 全drop/常量embedding | match/drop、feature有效秩、方差、内容decoder误差、真实梯度；非零loss不能证明学会 |
| 对齐自己的错误反复自证 | 独立任务/时间负控、P-only审计与闭环效果，不用student吻合teacher当真实性 |
| 起终点代替全部过程 | 相同粗条件的不同阶段、必要顺序、近尾事件、微小接触单列 |
| actor忽略prompt使L_inv低 | wrong requirement/目标物体/合法不同顺序的prompt敏感性，正常成功一起报告 |
| 当前状态强行归入最近节点 | 扰动/新姿态/OOD、entropy与错误率联合统计；不以低熵证明已知 |
| 必要过程被压缩丢失 | same-task可替换路径保持，task-defining信息变化必须改变行为 |
| 恢复只学到采集器模板 | 未见failure幅度/类型、自然失败、不同primitive阶段位置；按覆盖范围写claim |
| 计算再次失控 | DP含exact joints的三次规模、小调用/CPU同步、RGB复制、triplet额外actor成本 |

这些是当前方法需实验回答的问题，不意味着放弃路线；但不能把全部风险写成“soft alignment自然解决”。若核心假设失败，先定位后提方法级修订，不擅自加新系统。

## M18. 算力、缓存与训练准入

在1Hz chunk轴做DP，不在每条query的20Hz整段RGB上重建。基本forward/backward是O(NM)，**当前exact endpoint-joint张量与计算是O(NM(N+M))**，还存 `[N-1,M,M]` 和 `[M-1,N,N]`。不得在文中统称整个CRPA为二次复杂度。

先批量pool chunks、按长度分桶、vectorize DP/joint或在不改变数值语义下计算所需统计；优化必须与tiny枚举和梯度参照一致。checkpoint重计算意味着物理帧反向可能再次过骨干，“去重一次前向”不是整个step只调用一次。

采用实际配置 `episode-camera-view-temporally-consistent-v1` 的增强共享范围；prompt与query视图保持批准的独立关系。不同随机增强后的同帧不能合并并声称等价。比较新共享增强参照与去重实现的输入、loss、梯度和参数更新。

完整主训练目标≤同硬件/数据/epoch BPP时间3倍。新增恢复数据同时影响两者步数；分别报告相对原normal数据BPP与same-data BPP的时间。超过预算只做等价工程优化，不删CRPA/历史/数据/epoch。具体执行顺序与两级go/no-go见实验文档。

## M19. 阅读与变更记录

ENG-20261005-CONTRACT-03 同步的评估契约：`VAL_runtime_calibration_rows.json` 保存拟合所用的原始arrays和source reports，并由aggregate记录SHA256。新W报告在eval模式保存实际logits、soft targets、权重、query/transition索引；顶层保留prompt/query UID以join真实reference/time。历史缺失logit不从sigmoid反推，缺失UID不猜。新增大数组仅在eval生成，避免逐训练步增加B×J CPU传输。

若校准不可部署且没有执行rollout，返回 `evaluation_status=not_run`、`evaluated_trial_count=0`、成功数/成功率=null。这不是0/300，更不能与实测失败平均。既有拒绝部署的规则不变，没有绕过门控、插入hold或改阈值。W的自生成target拟合质量仍不等于物理效果已验证。

每次修改保存 `repo,commit,path,blob/read_range,callers,callees,reason,tests,status`。不把全文件fetch但未读内容记成逐行审查。本轮源依据为页首commit；本地SSH必须复核运行冻结副本hash，不在线改已启动run。

方法级记录至少包括：批准原话/时间、旧定义、新定义、为何修改、变动的inputs/targets/loss/gradients/inference/compute、需重跑对照、旧checkpoint兼容性、未决事项。**两份根文档同一change ID**；研究笔记只补充，不能替代主规范。

## M20. 文字版 overview

```text
训练：同exact-task独立成功示范 Da / Db / Dc
             │ 共享native视觉与本体投影
             ├─ 结构视图：local payload + Chunk/Global selector
             │             → 预测边界 → s0,g0,...,sJ
             └─ native单帧内容视图 → ProgressStateEncoder
                           → soft match/drop + exact interval joints
                           → L_prog / shared-change boundary / L_req

真实current + causal reference + executed lowdim history
             → state/effect evidence → Locator / Verifier
             → 模型soft progress beta → stage-aware原BPP lookup
             → 原FiLM-CNN diffusion actor → 真实动作

CRPA内容projection与端点crossing：只给detach的弱loss目标
P物理证据：独立诊断/审计，不进入W目标或推理
部署：只有一条prompt；没有跨三示范推理，也没有oracle阶段
```

## M21. 当前完成与未完成

已批准：CRPA方向、fixed-final EMA、主要primitive recovery扩展、soft guidance/commit。基线中已有CRPA代码与数据/训练集成骨架。本轮完成的是**两份主规范的校正同步**及一个masked-CE算式CPU合成复现；不是完成全代码回归或SSH训练。

仍需完成并如实登记：M11.7源实现修复、对应测试；真实W全链loss/gradients；恢复前缀因果输入覆盖；保存原始calibration rows；未rollout报告修正；实际step-time；collector各primitive物理验证；最终W的真实定位/核验/闭环证据。不得把“所有模块都有文件”报告成最终创新已经成立。

## M22. 来源与阅读范围

[R1] Dwibedi et al., Temporal Cycle-Consistency Learning, CVPR 2019：https://openaccess.thecvf.com/content_CVPR_2019/html/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.html 。支持自监督时序对应的研究动机，不作为TS-BPP的必要性/恢复证明。

[R2] Zakka et al., XIRL: Cross-embodiment Inverse Reinforcement Learning, CoRL proceedings, PMLR 164, 2022：https://proceedings.mlr.press/v164/zakka22a.html 。跨实现任务进度学习的相关工作；不是本项目代码依赖。

[R3] Donahue and Elhamifar, Learning to Predict Activity Progress by Self-Supervised Video Alignment, CVPR 2024：https://openaccess.thecvf.com/content/CVPR2024/html/Donahue_Learning_to_Predict_Activity_Progress_by_Self-Supervised_Video_Alignment_CVPR_2024_paper.html 。可丢弃对应与进度学习的相关基础；不得称当前match/drop模型完整复现其算法或使用其GMM。

[R4] BPP固定源码：https://github.com/real-stanford/behavior_prompting/tree/ec29e62dde999ac3423df7d99a773c1dd28b480e 。精确复用路径见M1。

[R5] VGGT固定源码：https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce 。只复用经许可审查的层组件与交替组织，不引入完整几何网络。

[R6] 本轮实现审查来源：TS-BPP `48cf6bef40ec2e1ba297b2be14f402b6726f4b7b` 的 `progress_alignment.py`、`prompt_tokenizer.py`、`joint_configuration.py`、`libero_epoch_evaluation.py` 和两份主规范。旧方法完整blob：`68898b2f212b8ce54e97f2a0071c4ec9b8051b3d`。归档不改其字节，不重写历史实验结果。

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

## MCR-20261007-REFSCALE-D-FORMAL: fresh Chain candidate execution

The approved formal candidate is D: the corrected native observation reference
feeds CRPA, while the Verifier uses the reviewed memory-input and score-input
LayerNorm interfaces. The prior contract-affected run is archived at its newest
complete `epoch_000006` boundary and is not resumed. Its partial seventh epoch,
raw/EMA weights, optimizer, scheduler, and RNG states do not initialize D.

A fresh six-rank Chain run was launched from reviewed source
`4eb3547461e5f52117c707c5d7a1a21dd0d58780`, with per-rank batch 100, the
BPP-aligned optimizer configuration, seven complete epochs, retained visual
activations, and the fixed final full-model EMA endpoint. At the startup
acceptance snapshot all ranks had completed 81 optimizer updates with finite
losses and gradients. The post-warmup formal-path timing median was 2.953 seconds
per update and P90 was 3.387 seconds.

All observed startup updates reached the configured global clipping value. The
Verifier gradient remained bounded in this window (maximum L2 0.387), so the old
Verifier-dominated failure did not recur, but global clipping remains monitored.
This launch evidence is not convergence, calibration, physical-effect, recovery,
or task-success evidence. Full details and machine-readable receipts are under
`log/2026-10-07/refscale/formal_chain_D/`.
