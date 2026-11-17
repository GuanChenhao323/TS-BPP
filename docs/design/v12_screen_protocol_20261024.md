# v12 动态 R：2 epoch 效果筛选协议

状态：用户已明确选择“空间优先”通过标准。两组均已启动 8 个工作进程；最后核查时处于模型／数据初始化阶段，尚无效果结果。

## 同条件对照

| 项目 | B0 对照 | B3 候选 |
|---|---|---|
| 配置 | `ksp11_chain_aux_v112` | `ksp12_chain_dynamic` |
| 节点 | 1010 | 0414 |
| GPU | 8×A100，0–7 | 8×A100，0–7 |
| 初始化 | 同一 Chain Stage 0 checkpoint | 同左 |
| 数据与标签 | 原 311-task R1 选择、对应标签、相机文件 | 同左 |
| batch / seed | 每卡 100 / seed 0 | 同左 |
| 调度 | 完整 7 epoch 调度，`--stop-after-epoch 2` | 同左 |

不使用工程冒烟权重续训，不使用 `--epochs 2` 或 `--smoke-steps`，不将旧 B 的历史数字直接作为本轮通过判据。两个 run 各自冻结源码与配置。

## 固定评测

- 固定第 2 epoch EMA，不在 epoch 1 与 epoch 2 之间根据结果挑选。
- clean、5 cm independent relocation 各 10 task × 50 次，共 1,000 次／模型。
- seed 2、`r1_post_action`、同样的任务／初始状态／prompt 槽位分配。
- 256 图像源、`agentview_world_256`，与 B 的本轮配置一致。
- 使用完整任务 horizon，10 个并行环境；保留逐调用 attention 与动态 R trace。
- 每个评测 cell 必须完整覆盖 500 个有效样本，否则不得判为通过。

## 已固定的通过标准

**空间优先（用户选择）：**clean 成功数不低于 B0，5 cm 挪位成功数至少比 B0 多 15 次。两项同时满足才通过。

15/500 对应成功率增加 3 个百分点。门槛按成功数点估计执行，原评测器的置信区间一并报告；不把此筛选门槛解释为已证明统计显著。运行后不更换门槛。

## 执行与结束条件

[screen_dynamic_r.py](../../tools/ksp11/screen_dynamic_r.py) 要求明确传入 `--criterion spatial|overall`。先准备并检查 7 epoch 调度，再训练至第 2 epoch，然后自动执行两个评测条件。后完成的一方写入两模型比较结果。

输出包括训练配置／源码哈希、checkpoint SHA256、逐次评测、每模型 `screen_result.json` 和共同 `comparison.json`。`comparison.json` 仅记录筛选结论，**不启动正式训练**。

共享输出根目录：`/mnt/data/gch/data_guanchenhao/ts_bpp/runs/v12_screen_20261024`。B0 使用 `baseline/`，B3 使用 `dynamic/`；根目录下的 `baseline.phase.json`、`dynamic.phase.json` 记录训练／评测阶段，两个 `.launcher.log` 保留启动与训练输出。

启动核查：两组 `screen_protocol.json` 完全一致，包含相同的数据选择、因果对齐、初始化 checkpoint 与冻结 Python 源码哈希。动态 R 控制进程 PID 为 1717798（0414），B0 控制进程 PID 为 2330294（1010）；运行由服务器端脱离终端的进程执行。
