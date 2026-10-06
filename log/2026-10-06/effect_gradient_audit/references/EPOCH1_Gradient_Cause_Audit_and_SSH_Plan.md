# TS-BPP 首轮效果损失与梯度异常：源码归因和有限验证计划

日期：2026-10-06。性质：只读审查与诊断计划，不是已经应用的训练修复。

## 0. 本次使用的真实基线

- 证据发布 commit：`608c2e4b63be86b16bf1ebdf9fb998c65463bd6e`。
- 实际 PERF12 冻结训练源：`de35cf56231335b002f02528ad1ea51213f65504`。
- 运行：`ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu`。
- 已读：`EPOCH1_EFFECT_GRADIENT_REPORT.md`、`epoch1_gradient_evidence.json`、`epoch1_status_20261006.json`、原始窗口 manifest，以及对应冻结源码。
- 未读取并重新统计：`epoch1_gradient_windows.jsonl.gz` 的 1200 条压缩原始行。当前工具无法取得二进制文件；窗口数值来自上述报告，不冒充本次重新聚合。
- 没有读取实际模型权重、连接 SSH、执行 GPU 测试、修改生产配置或停止运行。

## 1. 先纠正损失名称

`joint/match` 是效果验证器针对 W crossing 软目标的加权 BCE，不是 A/B/C 对齐目标。
`joint/progress` 才是跨示范进度对齐相关目标。

- action：0.867465 → 0.025658。
- locator：1.198328 → 0.691555。
- match/effect BCE：0.674382 → 3.659668。
- progress/CRPA：1.585873 → 1.196892。
- 全模型裁剪前梯度范数：5.689505 → 1354.530807。
- Verifier 梯度范数：0.239434 → 946.936829。

VAL 总损失 0.584859；VAL effect BCE 3.444838。该次验证使用 EMA 交换前的 raw weights，不能称为 EMA 验证结果或闭环成绩。

## 2. 新发现：历史比较起点的 CRPA 输入空间与 prompt/current 不一致

### 2.1 冻结源码调用链

1. `prompt_tokenizer.py::LocalPromptTokenizer.forward` 构造 progress_chunks：相机只取 native CLS，本体取共享 native `key_projection_map`。没有加入结构分支的模态、相机或 chunk 位置嵌入。
2. `structured_obs_encoder.py::encode_current_progress` 从 native current horizon 取末帧模态 tokens，直接送 `progress_encoder`。
3. `structured_training.py::prepare_training_batch` 为 comparison_reference 调用 `encode_history`，再将 `tokens[:,0]` 保存到 `ObservedTrainingReference.tokens`。
4. `history_features.py::NativeHistoryFeatures.forward` 在 native features 上对本体再调用 `proprio_projection`，并对观测 token 加入 `modality_embedding`。
5. `_weak_progress_auxiliary` 直接把这个 history-decorated `reference.tokens` 送入 `encode_current_progress`，后者不会撤销额外投影/模态嵌入。

因此虽然时间和身份可能合法，reference/current 的进度投影并没有使用同一种观测编码接口。源码注释声称 reference 已是单帧 native token，但实际不是。

用 E 表示 native 观测编码、H 表示历史本体 MLP、m 表示历史模态嵌入：

- current/prompt：`phi([E_rgb, E_prop])`；
- reference：`phi([E_rgb + m_rgb, H(E_prop) + m_prop])`。

这证明输入契约不一致；不能单凭这点宣布它已经解释了所有大梯度。网络可能学出部分不变性，但当前代码没有保证这一点；并且 W targets/weights stop-gradient，不能把当前辅助损失误当成 reference-space 的直接对齐监督。

### 2.2 有限修复原则（尚未实施）

保留给 ExecutionEvidenceEncoder/Verifier 使用的 enriched history tokens。另行暴露同一次 native 编码的 raw single-observation view 和对应真实 mask，只供 CRPA reference target 路径使用。复用已算出的 native features，不再跑一遍视觉骨干。

不可直接将所有 history tokens 替换成 raw tokens，因为那会改变实际效果证据网络的输入。不可尝试用减去嵌入来“逆转”非线性本体 MLP。不可改变 r<t、reset、来源哈希、合法缺失与矛盾掩码规则。

这是恢复既有“同一 native progress input space”定义的实现修复，不是新的教师或标签来源；但它会改变旧错误路径产生的 W 目标值，必须单列修订，不能要求新旧 W loss 逐元素一致。

## 3. 大梯度已经可以进一步缩小到什么范围

第4354步：全模型范数2533.644043，Verifier范数2528.007867，最大Verifier梯度坐标2528。

按报告数值推导：
- Verifier约占全模型平方范数99.56%；
- 单个最大坐标约占Verifier平方范数99.9994%；
- 其余Verifier坐标合计L2约6.31（取决于报告舍入）。

首要诊断不是再列“40个张量非零”，而是找出这个最大坐标的完整参数名称和索引。

第4339步全模型45127.71875而Verifier4808.034247；该步Verifier仅占平方范数约1.14%。必须另查共享骨干/结构/其他目标的贡献，不能将最大尖峰全归给Verifier。

六卡汇总后的相同梯度不是六次独立异常证据。参数级对比要分别记录本地梯度和归约后的梯度。

## 4. 两个可证伪的解析检查

当前有效效果损失：

`Lmatch = sum(w * BCEWithLogits(z,y)) / max(sum(w), eps)`，其中y和w已detach，w>=0，y在[0,1]。

因此：

`d(lambda_match*Lmatch)/dz = lambda_match*w/max(sum(w),eps)*(sigmoid(z)-y)`。

### 4.1 Logit-gradient L1 bound

其L1总量不大于lambda_match。小分母本身不是必然放大器；同乘正常比例的权重在归一化中相消。取冻结配置的真实lambda，不能写死假值。

### 4.2 最后标量bias的梯度界

当前Verifier `score = Linear -> GELU -> Linear(...,1)`。
最后标量bias `obs_encoder.verifier.score.2.bias` 对有效logit的导数为1，因此若只有match目标直接使用它：

`abs(dLtotal/dbias) <= lambda_match`。

当前默认及总损失组合对应lambda_match=0.1；正式诊断从实际配置读取。检查需在明确的unscale状态、裁剪前进行。DDP做rank mean后仍保持此界。

若数千级坐标就是这个bias，不能解释成“隐藏特征很大”：必须查额外loss消费、重复求导/同步、梯度缩放或统计错误。
若bias在界内、logit梯度公式正确，而最后weight或attention/normalization参数很大，则重点查激活/Jacobian。

### 4.3 源码预期的直接梯度路线

实际U=1/native-current路径中，actor用locator产生的soft beta；Verifier数值只进入效果损失和日志，未进入actor condition。A/B动作一致性也没有直接使用Verifier分数。

诊断应检查：

- `grad(Laction, verifier.parameters())` 是None或零；
- `grad(Linvariance, verifier.parameters())` 是None或零；
- `grad(Lprogress, verifier.parameters())` 是None或零；
- `grad(Ltotal, verifier.parameters())` 与 `grad(lambda_match*Lmatch, verifier.parameters())` 一致。

共同训练会改变g/e等共享表示，这是跨更新的间接相互影响；不能和“actor loss直接反传到Verifier”混淆。

## 5. 激活/Jacobian为何值得优先查

`evidence.py::make_decoder` 使用pre-LN decoder，但没有传入最终输出norm。BPP原decoder的cross-attention对query作norm，memory的K/V直接进入；残差路径也保留原输入幅度。Verifier对decoded做mean后直接送MLP score。

这说明激活尺度没有由最后一个norm直接控制，不证明它已实际爆炸。请记录：g/e、每层decoder输出、score首层输入、GELU输出、最终logit的RMS/std/max，归一化层输入std与weight/bias范数，并定位最大梯度坐标的上下游。

比较相同保存输入的BF16与局部FP32（保持同一模型权重、target、mask、归一化）。两者都大则不能靠换精度宣布解决；仅BF16异常才优先查数值内核。

## 6. 不要被较小的总loss误导

对任意合法soft label，恒定p=0.5的BCE都是ln2≈0.693147。VAL effect BCE3.444838在当前有效支持上远差于这个常量预测器；它不能仅用“soft label很难”解释。

这仍不是AUROC、校准能力或真实物理effect准确率的结论。必须导出实际有效z/y/w，并与相同支持的常量和标签熵基线比较，检查错误高置信样本的加权贡献。

固定eval batch用于区分模型变化与batch组成；分别记录prompt状态/transition数量、target熵、权重/有效样本数。不要只看全局平均分母；归约前后也要区分。

## 7. SSH端下一步：有限、零更新、分支式执行

### A. 保留状态、避免混入其他变更

保存既有首轮完整raw/optimizer/scheduler/EMA/RNG状态，不覆盖，不从EMA推断raw，不声称能精确重放缺少前步权重/RNG的4339尖峰。取已保存的raw状态，在空闲资源上做新的、明确标注的诊断。不要同步推进另一个改变loss/teacher/恢复数据的实验来混淆因果。

### B. 一个来源一致性检查

取同一真实已保存观测和同一增强，分别走native single-frame和comparison-reference现有编码路径，逐模态比较输入到progress_encoder的tokens和后验。此处“同一时刻双路径”只用于编码单元契约检查，绝不作为生产r<t效果监督样本。

确认上述不一致后按2.2提供修复diff；同时证明EvidenceEncoder仍收到原enriched tokens，backbone调用没有增加，缺失参考保持unknown。

### C. 2--4个真实TRAIN诊断batch，不做optimizer更新

通过实际生产准备入口建立frame_pool/编码/上下文，避免直接给raw batch调用policy而绕过必要预编码。以诊断回调捕获真正使用的JointObjective和weak_locator_effect_loss参数；不要额外嵌套已有禁止重入的capture上下文。

记录真实z/y/w/valid/source，验证4中的解析式和直接路由。找出所有模块top参数梯度，尤其Verifier最大坐标。对每项loss分别求导时使用同一次graph/随机样本，并保持retain_graph范围明确；这仅是零更新诊断，不移入正常每步热路径。

### D. 根据实际失败分支处理

- 若解析式/bias界失败：先修实现、缩放、重复归约或统计，不调阈值和lambda掩盖。
- 若界通过但Jacobian异常：保存g/e/decoded/hidden，检查幅度来源。提出归一化、受约束logit或优化器调整时，它们是需记录讨论的训练/结构修改，不能当作纯数值等价修复。
- 若features正常但目标矛盾：先修reference同空间契约，并对固定支持比较修复前后的弱目标；再查crossing近似、伪目标漂移和可观测性，不直接换P标签。
- 若max4339属于别的模块：对该模块/目标单独归因，不能拿4354的Verifier结论代替。

### E. 修复后的短对照

在固定输入/种子和已批准预算下观察解析约束、梯度分布、有效效果BCE相对常量基线、动作目标与共享梯度健康。不得仅用总loss下降和梯度finite宣布成功。

关闭视觉重计算和其他性能优化保持已批准方向，但不要与本轮训练目标修复合并成不可分辨的变更。源码/运行state迁移采用已有受支持协议，不热改冻结运行，不丢失中间进度。

## 8. 授权与未完成事项

本次没有修改模型、lambda、阈值、LR、global clip、CRPA公式、数据采样、任务数或final-EMA规则。没有执行真实W训练或闭环。

不要等七轮全部跑完才查上述问题；但也不要凭这一报告自动杀进程或破坏可恢复状态。先做有限零更新归因，再按可验证的缺陷提交修复和状态迁移方案。

`verify_effect_gradient_math.py` 的本地结果仅证明公式和一个高激活反例，不是实际网络的异常复现。
