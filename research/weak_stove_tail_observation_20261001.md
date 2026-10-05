# Stove 尾段可见变化与审核回执边界

2026-10-01。此记录整理 root 对三张尾段图的**模型辅助视觉审阅**，不是人工 GT、物理任务成功判定或 P/W 标签。本轮仅读取已有材料和 E1–E5/弱匹配代码，并新增本文；没有运行网络、仿真、GPU、修改 extractor、特征或标签。

## 实际观察及范围

固定 TRAIN 任务 UID 为 `austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_firststep_view/turn_on_the_stove_demo.hdf5`，三个 episode 分别追加 `::demo_33`、`::demo_14`、`::demo_35`。材料按每条最后 16 个原始观测逐帧展示，没有根据网络分数或仿真谓词选帧。

root 的观察是外部相机灶盘从未见红色变为可见红色，其后至存档末帧持续可见：

| Episode | 前一帧未见红色：raw index / 派生秒 | 首次可见红色：raw index / 派生秒 | 最后一帧：raw index / 派生秒 |
|---|---|---|---|
| demo_33 | 67 / 3.650 | 68 / 3.700 | 78 / 4.200 |
| demo_14 | 77 / 4.150 | 78 / 4.200 | 88 / 4.700 |
| demo_35 | 74 / 4.000 | 75 / 4.050 | 85 / 4.550 |

时间为 **derived macro-control time**，不是传感器原生 timestamp：`obs[i<T-1] → states[i+1,0]`，末帧为 `states[T-1,0]+0.05`。表中四舍五入到毫秒；报告保留原浮点值。只读取 `states` 的时间列作时间证据。demo_33/14 有来源层协议及先前逐 UID RGB 回放；demo_35 **只有来源层协议，未逐 UID 回放 RGB**。

这些相邻帧只约束视觉出现的区间，不给出精确物理事件时刻；“未见红色”不自动等于“任务未完成”。腕部相机末段主体被裁切，不能把外部相机观察推广为两相机同样可见。存档内持续也不证明末帧之后持续，更不能证明规定过程、目标对象角色或完整任务已满足。

来源为 [tail report](../audit/weak_stove_three_demo_pilot_20261001/tail_review/report.json)，SHA256 `0a85b7cf3ccd2a482b054b1f4c02d948c0703025cd0c8aa5ad7e5dc13f883ed3`。本轮重新核对报告与三张 PNG 的 SHA256：

| 图像 | SHA256 |
|---|---|
| [demo_33 外部相机](../audit/weak_stove_three_demo_pilot_20261001/tail_review/demo_33_agentview_last16.png) | `d90ee000b812c35d1a814ac96a9928e9257a584926f0b8f5887ed9f1c23ffc02` |
| [demo_14 外部相机](../audit/weak_stove_three_demo_pilot_20261001/tail_review/demo_14_agentview_last16.png) | `1443b706a2b6e41b76988aa33ecd732d3df55ddde17a10eed2296fc4e85ddea3` |
| [demo_35 外部相机](../audit/weak_stove_three_demo_pilot_20261001/tail_review/demo_35_agentview_last16.png) | `ddec1f7680d1a1d893ee9abc75286c19fe3cdc648b966317605d7c4834f07df9` |

报告含实际读取的完整 RGB 数组哈希、各帧像素哈希、源 stat、发布 manifest 哈希和时间绑定。没有在本轮重新读取远端原数据或重新计算整份 canonical HDF5 哈希。原报告仍为 `visibility_status=unreviewed, success_evidence=null`；本文不改变它，也不构成训练审核授权。

## 与已有候选窗口的关系

`window_descriptors(radius=4,stride=2)` 的 raw 区间两端均包含，before/after 各 4 帧。

| Episode | 窗口数 / 最后窗口 | 是否含末帧 | 已覆盖上述变化的窗口 |
|---|---|---|---|
| demo_33 | 36 / [70,77] | 否，缺 78 | [64,71]：before 64–67、after 68–71 |
| demo_14 | 41 / [80,87] | 否，缺 88 | [74,81]：before 74–77、after 78–81 |
| demo_35 | 40 / [78,85] | 是 | [70,77] 与 [72,79]；变化不恰好落在四帧均值分界 |

demo_33 的已有 r4 NPZ 已回读；demo_14/35 是实际函数基于真实长度计算的索引几何，**尚未提取相应网络特征**。三个变化均被现有 grid 覆盖，所以不能把任何性能问题归因于漏末帧；均值描述能否保留细微变化仍需实测。本文不要求尾窗修复，也不把这些窗口升格为可信 boundary/effect 标签。

## 最小 review receipt 建议（尚未实现）

依据 [实验文档](../TS_BPP_Experiment_Execution_Playbook.md) E1.4/E2.5/E3/E4/E5：末步 reward/done 不是成功证据；时间正确不等于语义正确；同名任务和不同 UID 不保证来源独立；W 与独立参考标签必须分开。沿用已冻结的实际 split，不重新执行文档 E4.3 中早期的推荐划分。

建议新增独立、不可变的 JSON 回执，并由单独校验器生成内存中的 eligibility overlay；不改原 NPZ，也不把回执直接作为训练标签。最少包含以下字段组：

| 字段组 | 必须记录 / 核验 |
|---|---|
| 身份与绑定 | `schema_version, receipt_id, created_utc, receipt_sha256`（外部索引或约定的去自身字段摘要）；task/episode UID、实际 role、任务定义/过程版本、源 manifest/数组、feature metadata/NPZ SHA、`feature_source_id`、时间包 SHA 与支持范围。绑定确切窗口 raw 区间和相机键，不能只存窗口序号。 |
| 审核来源与权限 | `review_kind` 区分 `model_assisted_visual_observation / human_reference_review / sim_reference_audit / approved_observation_rule`；实际 reviewer/model/version/run、规则及代码版本、可访问字段、是否看过 matcher 分数、材料 SHA。`allowed_uses` 和批准记录单独核验，不能以自填 `reviewed=true` 替代。未知身份/权限就保持无资格。 |
| 观测内容 | 分相机/区间记录 `visibility_status=unreviewed/visible/not_visible/ambiguous`、可见现象和时间括区、遮挡/角色不确定性及置信来源。当前观察只能写“红色外观出现”；可见性未知与已判不可见分开，不能把任意相机可见广播为全部通道可靠。 |
| 成功证据 | 独立 `success_evidence` 对象：任务/必要过程判据来源、验证方法、实际读取字段、覆盖区间、证据 SHA、`known/unknown`、允许用途。当前必须为空/unknown；任务名、示范文件名、末步 done、一次模型视觉判断、匹配高分均不能单独填 known。若来源只有参考人工/仿真标签，其用途仍是质量评估，不自动成为 W 训练资格。 |
| 来源独立性 | 实际 `source_group_id`、父轨迹/采集来源、motion fingerprint、证据记录 SHA 和审计范围。重复视角、重复裁剪、同轨迹不同尺度或多次模型调用不能增加支持票；不同精确 fingerprint 只是排除完全相同运动，不证明采集/语义独立。 |
| 导出决定 | 分开 `inspection_only / quality_eval_reference / weak_train_eligibility`，绑定具体批准版本及原因，unknown 不导出正/负语义标签。导出清单记录所有未通过项；TRAIN 才能导出训练资格，validation 只按既定开发协议使用，TEST 拒绝。 |

当前 [weak_alignment.py](../implementation/tsbpp/weak_alignment.py) 已强制排除 `visibility=0`，并要求三条不同来源的成功资格；但 `success_evidence` 和 `independence_evidence_id` **只校验非空字符串，不读取证据内容**。它是数学核心的调用方合同，不是已完成的审核系统。`load_window_sequence()` 目前拒绝直接修改过的可见性标记，故必须有上述受校验的单独入口；不要绕过 loader 或随意赋值让 bootstrap 通过。

还需注意当前 matcher 只有逐窗口 scalar visibility，却对配置中所有通道计算代价。回执能保存逐相机差异，但现接口不能表达“仅这一路有可靠效果证据”。后续应事先明确采用哪些已审核通道及其固定代价协议，或另行设计通道可靠性处理；不能用外部相机的可见观察替腕部相机背书。本文只提出限制，不修改代价或特征。

防止自证的关键是**证据来源和用途隔离，而不是回执字段数量**。此次模型判断最多用于定位待查材料，既不能充独立成功证据，也不能充 E5 precision 的独立真值。若后续制定“观测到何种变化才算候选”的规则，需要固定规则并用未看匹配分数的独立人工/仿真参考评估；参考标签保留在 `labels_eval_reference`，不能复制到 W。若使用人逐窗口判定作为训练监督，就应如实称人工辅助，另行批准；若使用仿真谓词训练，则是 P。单次授权文字本身也不能补足缺失的科学证据。

**当前结论：W 仍为 unknown。** 三 demo 只证明存在值得进一步核验的可见变化；没有完成多来源成功资格核验、自动对应/完成标签生成、反事实负例验证，或 E5 要求的至少 30 个 LIBERO 训练任务质量评估。本轮不产生新的标签或正式训练资格。
