# LIBERO-Gen TEST 参考观测的宏观时间协议审阅

日期：2026-10-01。审阅者：本研究会话 root，结合独立源码／数值复核；不是人工标注、历史生成 commit 证明或逐 UID RGB timestamp 验证。用途仅为固定官方 TEST prompt 的 R1 评估输入，不用于训练、拟合 normalizer、选模或产生完成标签。

**结论：允许在这 7 个精确保存来源内采用宏观 post-action 索引协议，作为有明确限制的来源层推广前提。** `obs[i]` 表示转换器执行 `action[i]` 后返回并保存的观测；它可用于下一动作 `action[i+1]` 的参考配对。没有存储的首动作前观测不补造，真实末观测不配假动作。该结论不声称图像曝光与低维状态在同一物理瞬间，更不声称每个 HDF5 的历史代码版本已恢复。

## 实际依据

1. 固定 TEST 完整池为 20 任务／1,000 UID；低维检查 256,840／256,840 个相邻 joint 对精确支持 `obs.joint[i] == states[i+1].joint`，全部保存时钟为 20Hz，没有拒收项。冻结 snapshot SHA `3c15877a1a24f5255d97fc19ee74df6f1971b5eb0dfebedc0d4d3af39b231465`，原始 evidence SHA `bfc7e704d88b7a7d62875412267e9f64df0c6d15656d27b4df1a48e99f66a731`。
2. 原 BPP `create_dataset.py:174–225` 先 `env.step(action)` 再追加 obs；235–237 对 states/actions 同步裁剪。上游 LIBERO 转换器同序。原 generator 的 finalize 实际调用 gather→create；gather 删除最后一条 state，保留 actions。当前源代码说明这条路径的语义，保存目录只提供兼容性线索，不能反证历史 commit。另一 `regenerate_libero_dataset.py` 路径先存 obs 后 step，确实不同；本次没有把所有 LIBERO 文件一概归类。
3. 每组预先按 episode UID 的 SHA 选两条，共 14 条；未按结果替换。每条固定 6 个 anchor、每处至多两步，零 settling，原 BDDL／XML／源 stat 固定，14 条全部完成；suite SHA `e600952832613aef652684c8bc1815051b5f659f886ae5f925444323e07c6f2f`，plan SHA `070c12228eb79149710dfc4cf7d9f1ad55b2b6e310072b16e7071dfc80b896ef`。

下表的 before 只计每个独立恢复 anchor 的首步，排除没有 `obs[-1]` 的 anchor 0；after 同样只计首步。数值是原始 RGB 像素 MAE 在 `−1/0/+1` 可用候选中的唯一最近项，**不是统计验收阈值或物理时间真值**。全部 raw 对应无并列（数值并列容差 `1e-12`）。

| 来源组 | UID 数／保存特征 | before 最近 `obs[k−1]`：外部／腕部 | after 最近 `obs[k]`：外部／腕部 |
|---|---|---|---|
| 0 | Chain 490，0.50s，有 seed／abs | 10/10；10/10 | 11/12；10/12 |
| 1 | Chain 10，0.50s，无 seed／有 abs | 10/10；10/10 | 11/12；9/12 |
| 2 | Combination 98，0.50s，有 seed／abs | 10/10；10/10 | 12/12；10/12 |
| 3 | Combination 2，0.50s，无 seed／有 abs | 10/10；10/10 | 11/12；10/12 |
| 4 | Combination 50，0.25s，无 seed／abs，历史 chiliocosm 资产路径 | 10/10；10/10 | 12/12；12/12 |
| 5 | Combination 343，0.25s，有 seed／abs | 10/10；10/10 | 12/12；10/12 |
| 6 | Combination 7，0.25s，无 seed／有 abs | 10/10；10/10 | 12/12；10/12 |

七组独立恢复后的 before 两相机合计 140/140 最近前一存档观测，与全 UID 关节关系和原转换顺序一致。纳入连续第二步后，before 为 279/280、after 为 290/308，19 个不符合期望最近偏移的条目全部保留，没有删去或重采。

具体偏差不能隐去：`replay_02` 的 anchor 200 第二步（action 201）腕部 after 对 `+1` 的 MAE 为 1.42891，而 `0` 为 3.77161；同处 joint after 仍以 `0` 最接近，重放状态也并非逐元素一致。序列第二步会受未保存的 controller history／恢复动态影响，近静止末帧还可能只差极小 MAE。现有材料不足以唯一归因每次偏移，所以不逐例改索引，不据最近像素帧捏造精确 timestamp。

## 适用范围与保留限制

- 审阅覆盖完整 7 组的 metadata／低维证据，物理回放仅覆盖固定 14 UID；其余 UID 是来源协议推广，不写 `per_uid_rgb_verified=true`。保留每组原 `source_directory`、BDDL 父目录、资产前缀、clock 和 seed／abs 特征，不借 TRAIN 分组名规避 TEST 的独立审阅。
- .50s 与从已有 cap 后轨迹再转换兼容，.25s 与 reset 后 cap5 兼容；这只是当前代码可解释的路径，不宣称历史生成调用已经被证明。
- 接受的是返回观测容器的宏观索引关系。图像曝光滞后、相机差异、完整 simulator replay 误差仍须披露；需要精确事件时间时另做质量审计，不能借此给 W 的细粒度标签背书。
- BPP／LIBERO 转换器会重写末 reward/done 为 1；本审阅没有读取它们作为成功证据，也不输出成功、阶段或完成标签。
- 只有新 eval-only consumer 可读取本合同；原 TRAIN consumer 仍拒绝 TEST。正式评估仍保留各任务完整 50 条源 prompt 和原始 50 初态，以验证集选择的 EMA 为唯一待测 checkpoint。

原报告与全部偏移：[回放结果](../audit/eval_time_replay_20261001_v1/suite.json)、[root 描述统计](../audit/eval_time_replay_20261001_v1/root_descriptive_statistics.json)、[独立复核](../audit/eval_time_replay_20261001_v1/independent_review_summary.json)。源码依据：[固定 BPP 转换器](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/create_dataset.py)。
