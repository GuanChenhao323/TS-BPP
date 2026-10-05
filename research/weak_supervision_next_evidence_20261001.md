# W 弱监督的实际缺口与下一项真实证据

2026-10-01；范围为本地代码、既有小型特征和审计记录。没有运行新视觉模型、GPU、仿真、下载或训练；没有产生/批准真实成功标签。以下将工程可运行与语义监督是否成立分开。

## 1. 当前实际到了哪一步

本次逐项读取 `implementation/tsbpp/weak_alignment.py`、`tools/extract_weak_window_features.py`、`structured_supervision.py`，以及方法 M9/M11/M13、实验 E5。独立重读已有特征包 metadata SHA、NPZ SHA、所有通道数组并调用真实 loader，均通过。

- [真实包](../audit/weak_window_frontend_smoke_20261001/manifest.json)只有一个 TRAIN UID：`austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_firststep_view/turn_on_the_stove_demo.hdf5::demo_33`，79 帧。radii 2/4/8 分别 38/36/32 个滑窗，合计 106；这是同一条轨迹的三个尺度，不是三个 realization。
- 两路相机是 generic CLIP 的每帧 CLS，分别 L2 归一化后计算 before/change/after；不是物体局部跟踪。四路本体保留原坐标/axis-angle，未做语义尺度校准。全部六通道有限，但这不证明它们能区分任务角色或微小效果。
- 三包的 `visibility` 全零、`visibility_status=unreviewed`、`success_evidence=null`。不能当已判遮挡，也不能填 1 让 matcher 通过。三个尺度具有不同 `feature_source_id`，当前 align_pair 只能比较相同特征协议/尺度；跨尺度的同一 UID 本来也不得充第三来源。
- `window_descriptors()` 只产生固定滑窗并保存 change norm，**没有事件提议筛选、持续性判别或真实边界检测**。`align_pair()` 输出单调一对一对应候选，`bootstrap_group()` 检查第三来源支持，但两者均明确不产生 completion 标签。
- `load_window_sequence()` 明确拒绝直接修改过的可见性标记；目前还没有把可见性/成功资格的独立审核回执绑定到不可变特征包的接口。这是需实现的数据接口，不能靠改 JSON 绕过。

## 2. 从候选到三类 loss 还缺什么

| 目标 | 现有内容 | 必须补足，不能替代的事实 |
|---|---|---|
| `L_boundary` | 固定滑窗、跨示范候选匹配、loss 时间映射 | 可信变化/效果发生区间、持续性及独立误差评估。每个滑窗中心不是事件；未匹配区域不是已知负边界。只对有依据的正/负窗口给权重，其他为零。 |
| `L_loc` | before/after 描述与单调配对 | 哪些持续状态确实对应同一 prompt 要求、对象角色和过程资格；重复外观需历史消歧。最后转换为 soft correspondence，而非统一 stage 编号。 |
| `L_match` | 观测变化相似度、第三来源过滤 | “当前已观察窗口满足这个要求/明确尚未满足”的依据，以及 M9 两方向反事实。相似的运动、夹爪闭合、成功轨迹的时间比例和 DP drop 都不能给完成 0/1。 |

特别地，整体成功示范也不保证任意局部变化就是必要效果。当前 `success_evidence` 是来源资格门，不是自动的每窗口完成标注器；若资格来自人工观察，应记录人工成本与用途，不能把独立 `human_review_eval` 事件标注改名为 `weak_obs` 训练。

`TrustedWindowSupervision` 只消费审核过的 W sidecar，并检查 query evidence window。候选 `[start,start+2r-1]` 的 after 特征在窗口结束前不可用：若形成 query 监督，最早 query 时刻必须不早于该结束时刻；不能把滑窗中心当 query 时刻，却使用后半段的未来观测。prompt 的离线描述可以读完整 prompt，query 因果约束仍必须保留。

当前 W 离线描述使用存档 20Hz 观测，主模型 prompt 仍为 1Hz；M13 允许离线逐步描述，但这不增加模型可见观测。必须报告标签事件是否被实际稀疏 prompt 支持，不能强迫无支持的预测节点获得有效监督。相同数据/标签额外成本应在公平基线协议中披露。

## 3. 已复现的一处代码错误

修复前，`AlignmentConfig` 允许 `min_visibility=0`，而 `_cost_matrix()` 使用 `visibility >= min_visibility`。前端的 unknown eligibility 值恰为 0，因此这个合法配置会让未知窗口进入 DP。`align_pair()` 随后返回 confidence=0 的候选，并把对应窗口从 unknown 表移走。

本次纯 CPU 合成反例：两个已知对应的单位向量窗口、双方 visibility 全零；`drop_cost=.5,max_cost=.1,min_margin=.1`。阈值 0 时得到 4 个有限 cost、2 个 confidence=0 候选、空 unknown；阈值 .1 时全部 unknown。这里的 UID 和特征均为显式 synthetic fixture，没有伪造真实来源或标签。

获得后续明确授权后，已在 eligibility 中**独立排除 visibility=0**，不改默认阈值；同时避免数值下溢的零 confidence 成为已匹配候选。正的低可见性/低置信仍按调用者阈值处理，不提高为高置信。真实包尚无 success evidence，也没有进入训练，没有证据表明这个问题已污染训练。

## 4. 推荐下一项：固定三个已有 TRAIN demo 的小型语义可行性审计

先做这一项，不新增轨迹、不改变原 BPP 输入频率、不启动正式 TS 训练。

**固定对象。** 沿用 `turn_on_the_stove_demo.hdf5`，episode UID 分别为上文任务 UID 加 `::demo_33`、`::demo_14`、`::demo_35`，长度 79/89/86。三者是 [既有 TRAIN 时间协议快照](../audit/source_protocol_snapshot_20261001_v1_metadata/manifest.json)中该任务 20 条 TRAIN 按 SHA256(episode UID) 排序的前三条，没有按结果挑选。`demo_33/14` 另有原始逐 UID RGB 回放；`demo_35` 目前只有来源层推广协议，不能谎称已逐 UID 核验 RGB。

**固定输入。**

- 远端 canonical：`/data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_firststep_view/turn_on_the_stove_demo.hdf5`；记录 SHA `1c8bc2dcadcf2cccf9dd57a2d0c6c74e3f4386d08d284ee313704d83e98be6d1`，发布 manifest SHA `11b900202997ce3967473c009f9c83b1179fda6a349ff41cecd91e3e25fa8ff7`。开工时验证固定选择、文件 stat 和实际读取数组 SHA；不把本次读取 metadata 称为重新 hash 了整份 HDF5。
- 时间包：`/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json`，本地镜像 SHA `c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd`；只选这三个 TRAIN UID，不读取同包中的 val。
- 固定 generic `vit_base_patch16_clip_224.openai`，权重 SHA `53b401837e5baa82115d3b6db60c6fff43cfd1a6412e48ed0193d54a69d2f993`，原 BPP deterministic 预处理。已有 `demo_33` 能否直接复用，必须核对完整 `feature_source_id`；它包含 device/software/预处理来源，不能改 CPU/GPU 或协议后篡改 ID 强行配对。
- 原型主尺度先登记 r=4、stride=2；三个 demo 共 36+41+40=117 个候选，三组无向 DP cost 总 4556 cells，足够小。r=2/8 只作预先登记的尺度敏感性比较，不能挑最高分当独立支持。

**执行与输出。** 先读取三条已有 RGB/本体生成有真实源索引的短审阅材料，核对任务要求是否在两相机中可观察。然后只为缺失 demo 提取固定描述；不保存重复 RGB 缓存。新建一次性目录 `audit/weak_stove_three_demo_pilot_20261001/`，保存 selection/来源哈希、特征引用、完整 cost/path、unknown 原因、窗口对与参数，不覆盖当前 smoke。

审核材料放 `labels_eval_reference/`，独立记录可见/遮挡/不可判断、对象角色、持续状态对应、已完成/尚未完成的证据区间；审核者先不看匹配分数，防止循环自证。W 候选只按预登记的观测规则生成，参考标注仅用于评价。若使用仿真 contact/predicate 作参考，其用途只能是独立质量参照；未经批准不得转成 P 训练。

**判断标准。** 本轮回答“现有观测描述是否能支持这个细微效果的对应/拒识”，不是宣称通过 E5：

1. 输入 provenance/源分组和时间契约完整；三个 UID 不自动等于三个独立来源，仍核查 motion fingerprint 与采集来源。不能找到第三合格来源时停止 bootstrap 资格，不造支持票。
2. 全量列出候选、接受、拒绝和 unknown；配对数不可重复计算同一方向/同一尺度。同一相似外观但不同满足状态的窗口必须作为反事实检查，而不是只看全局平均距离。
3. 同时报告配对 precision/coverage、边界区间误差、状态对应、正/负完成错误和未知比例。单任务三个 demo 不具有 30-task 的覆盖证据。
4. 若视觉无法辨别 stove 状态，明确记录这个任务 W 不可辨识，不靠关节/夹爪阈值制造正例。保留任务和失败结果；随后用同样预登记规则扩展已审计 plate、cream-cheese、Combination 任务，不能删掉难任务以提高 precision。
5. 至少 30 个 LIBERO 训练任务、每类至少 100 个有向窗口对的独立审查仍未完成；E5 的 95% precision / 50% coverage 是候选门槛，不是本轮已达到的结果。不能把这三个 demo 用作正式训练规模的替代。

## 5. 已有失败轨迹可以做什么

[recovery trial_003](../audit/recovery_first_trial_20261001T055447Z_protocol_v2/summary.json)已有 260 动作/261 观测：实际稳定抓取后运输中失去保持，最终放置失败；`missed_grasp_observed=false,recovery_attempted=false`，不是成功恢复示范。父 UID 是 TRAIN `put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5::demo_44`，新采集 UID 后缀为 `::recovery::0d731c8b56900829`。

它可用于检验“完成过抓取≠现在仍抓住”的独立反事实。contact/物体位姿提供的是特权参考，不是 W 标签；需先用观测单独判断哪些窗口可见、哪些未知。它也不是父 demo 的独立成功第三票。当前 frontend 只接受已发布 canonical plan 和 post-action 时间包，该试采集有 pre-obs 时间合同，不能直接伪装成原 canonical 送入。先做参考质量审查，再考虑独立 adapter；本轮不扩写。

## 本轮执行回执

- 只读回读了三份已有 NPZ/metadata 并核验哈希，6 通道有限、visibility 全零、成功证据为空；没有重新提取或赋予审核资格。
- 上述零可见性问题由纯 NumPy 合成反例实际复现。新增回归在修复前确实失败（错误接受 `(0,0)`）；修复后通过。回归同时检查 pair/group 均保留 unknown、`1e-6` 的有效低置信照常接受，以及正输入乘积数值下溢至零时仍不能计为已匹配。
- 获准后只修改 `implementation/tsbpp/weak_alignment.py`、现有 `implementation/tests/test_weak_alignment.py`，另新增本报告；没有改变 extractor 或任何真实包/成功资格。
- 修复后实际命令如下，**28 项 CPU 检查通过，0 失败，3.147 秒，exit 0**；包括固定前端的原生小型随机模型一致性与真实 loader 合同检查，不是新的真实模型提取或性能实验。

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=TS_BPP/implementation:TS_BPP/implementation/tests:TS_BPP/tools \
.conda/envs/bpp-cu128/bin/python -m unittest \
test_weak_alignment test_extract_weak_window_features -v
```

- 未复查新论文：现有缺口由本地明确合同与实际代码即可判定，不需要额外文献替代真实标签证据。
