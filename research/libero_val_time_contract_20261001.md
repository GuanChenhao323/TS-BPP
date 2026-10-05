# 原 5 task 的 25 val 时间核验与 35 UID 索引包

2026-10-01 05:34 UTC 完成原 5 个任务全部固定 25 val 演示的 RGB/action 回放。结合实际保存源码、完整 joint/state 顺序与恢复前图像，支持这些 UID 的宏观合同：`obs[k−1]` 在 `action[k]` 前已可见，`k≥1`。**不表示像素精确重放、所有传感器物理子步同步或终态成功。** 没有使用 test，val 没有用于 normalizer/标签拟合。

训练可用的独立包已生成并实际通过 R1 loader：

```text
/data/guanchenhao/ts_bpp/audit/causal_train10_val25_20261001/manifest.json
SHA256 4963b972d422b6c8d738320c3c079915a4f95f0ed13693339a8b4cf1b151261b
```

包只含原来已审阅的 **10 train + 本次 25 val**，共 **6,886 query/action 对**（train 1,916；val 4,970）。没有扩大至其他 task 或修改原 canonical、R0、数据配额。原 10 UID 包保持原样。

## 输入与实测

[固定计划](../audit/alignment_val_plan_20261001.json) SHA256 `3be9e540614358f4647be176bf1c83f9875750f67d66216d91cd6631d478e188`。全部来自原五个 TRAIN task 的已发布 `role=val` 分区，各取完整五个，没有按效果筛选。

| 任务简称（完整 UID 见计划） | 固定 val demo |
|---|---|
| turn_on_the_stove | 38, 24, 26, 30, 48 |
| push_the_plate_to_the_front_of_the_stove | 31, 6, 22, 25, 21 |
| put_the_cream_cheese_on_top_of_the_cabinet_10 | 21, 49, 5, 16, 48 |
| push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_top_of_the_cabinet | 3, 33, 2, 21, 12 |
| pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_wooden_cabinet | 3, 19, 29, 10, 44 |

实际时间 **05:20:02–05:34:12 UTC**，物理 GPU 1/EGL；25/25 子进程 exit 0。每 demo 的 `0,1,5,6,mid,last` 恢复窗口执行至多两步：150 个恢复窗口、275 控制步。统计只计每个独立恢复窗口的第一步，原重叠步骤保留在报告。

| 原分辨率 RGB 最近邻比较 | agentview | eye-in-hand |
|---|---:|---:|
| before 最近 `obs[k−1]`，全部非首 anchor | 125/125 | 125/125 |
| 其中运动 anchor | 110/110 | 110/110 |
| after 最近 `obs[k]`，运动 anchor | 133/135 | 130/135 |
| after，包含静止末端的全部 anchor | 137/150 | 133/150 |
| after，仅末端 anchor | 14/25 | 13/25 |

运动阈值仍为既定 `1e−4 rad RMS`，没有为通过核验改阈值。**五个运动 anchor 的七个相机比较不支持预期 after 最近邻**，全部保存在 [summary.json](../audit/alignment_val_20261001/summary.json)；既有静止末端歧义也全部保留。运动偏差包括 stove demo_38/mid、demo_26/mid、demo_48/1，plate demo_21/mid，以及 combination demo_3/1。不能将这些项强制转成 completion 正负标签。

125 项 before joint 与 `obs_joint[k−1]` 的 L2 全部精确为 0。after joint L2 median `0.0007797103`、max `0.0136255625 rad`；after RGB MAE median 为 `1.572886 / 255`、`2.997569 / 255`。重放下一 state 的非 time 混合单位 L2 median `0.138920`、max `0.647091`，不能解释成统一物理距离。短段恢复未序列化控制器内部状态与 observable 相位；这些限制与偏差相容，**不构成已经定位每个偏差原因的证明**。

另对本次 25 个 val 完整低维数组进行同用途检查：[joint_time_complement.json](../audit/alignment_val_20261001/joint_time_complement.json)。共 4,995 帧、4,970 相邻对，`obs_joint[t] == states[t+1,1:8]` 全部精确，state 时间间隔符合 20 Hz；没有布局、字段或时钟异常。它补充而不替代 RGB/action 回放。所有来源 size/mtime 未变。

本次没有发现 pre-action 保存分支、系统性 before 非 −1 偏移或动作索引错位。结合 [已有源码与 10 train 回放](libero_rgb_action_time_contract_20261001.md) 的 post-step 保存链，允许本次明确 UID 使用纯宏观索引合同。其余任务、regenerator 的先存 obs 分支仍不能直接套用。

## 索引包与验证

合同仍为 `obs_source_index=k−1`、`act_source_index=k`、`history_end_index=k−1`，历史上界是原 action 的闭区间；action[0] 缺少存档 pre-obs。末项单独读取真实 `obs[T−1]`，`terminal_action_source_index=null`、`terminal_success=null`；不把未来末项喂给当前 query，也没有 effect/imitation-quality 标签。

新包显式区分 episode 的 `split/role=train|val` 与 `canonical_source_split=train`。顶层 `evidence_suite_sha256s` 包含原 train suite 和本次 val suite；每 episode 的 `evidence_suite_sha256` 指向自己的证据。val suite SHA 为 `07ef72c5bd61ecb4e81f558ae341ee4bb0d78196fa75894c9b1d639f60bcd4fe`。CLI 仅允许这两个已审阅 SHA；test 和未知 suite 仍拒绝。

```bash
CUDA_VISIBLE_DEVICES='' /data/guanchenhao/envs/bpp-cu128/bin/python -B \
  /home/guanchenhao/TS_BPP/tools/causal_time_sidecar.py \
  --evidence-suite /data/guanchenhao/ts_bpp/audit/alignment_extension_20261001/suite.json \
  --evidence-suite /data/guanchenhao/ts_bpp/audit/alignment_val_20261001/suite.json \
  --out-dir /data/guanchenhao/ts_bpp/audit/NEW_TRAIN_VAL_BUNDLE
```

05:35:46 UTC 独立调用实际 `tsbpp.causal_replay.CausalReplayContract` 和逐 UID `validate_episode`，完整核验 35 UID 集合、角色、长度、NPZ/JSONL SHA、来源 manifest SHA 与 size/mtime；全部通过，未读取 HDF5 payload、未使用 GPU。见 [validation.json](../audit/causal_train10_val25_20261001/validation.json)、[manifest](../audit/causal_train10_val25_20261001/manifest.json)、[episodes.jsonl](../audit/causal_train10_val25_20261001/episodes.jsonl)。

修改限于工具：runner 增加明确 val=5 配额，保留 train=2 和 test 拒绝；GPU 检查允许实测无 C/G 进程时的 4 MiB 驱动基线，上限 8 MiB，仍要求 util=0 与双进程检查。summary 按显式角色核验；sidecar 保留旧 schema/数组并增加多 suite 来源与角色。11 项 sidecar 测试、2 项 runner 测试通过。未安装软件、未更改全局配置或原始数据。
