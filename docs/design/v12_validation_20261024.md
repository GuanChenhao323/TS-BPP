# v12 动态 R：实现验证与工程冒烟

日期：2026-10-24。范围：R 动态选择；Z 保持原有计算路径与训练方式。

## 自动检查

0414 独立源码目录：`/mnt/data/gch/home_guanchenhao/BPP_cvpr_v12_dynamic_20261024`。

运行新增 `test_dynamic_gate.py`、配置测试 `test_config.py` / `test_configs.py`、原有 `test_ksp11_server.py`：

**151 passed，2 skipped，退出码 0，193.33 秒。** 两个跳过项为需要真实骨干权重环境的 224／448 输入测试；本配置的真实 224 骨干与数据加载由下面的冒烟检查，448 配置未在本轮单独验证。测试输出含已有小模型、历史配置兼容性等警告。

确认内容：

- 新开关关闭时保留原默认行为；动态配置只改变 R 设置。
- 同权重输入下，Z 逐值一致；新模块初始化与 forward 不改变原随机数流。
- random 槽位保留原浮点归约顺序及 κ 梯度。
- 初始软权重等于 κ 归一化；R 损失能到达动态 MLP，不能沿此路径到达旧静态 gate。
- 完整 prompt 编译与扩散损失测试通过；新参数在 optimizer 中恰好出现一次。
- 相对进度每次重算；评分输入按选定协议 detach；候选特征与索引映射有效。
- 单候选、空组、非有限匹配、缺失类型可得到有限输出。
- CPU／CUDA bf16 autocast 下，新评分仍按 float32 计算。

远端原始日志：`/mnt/data/gch/data_guanchenhao/ts_bpp/tmp/v12_dynamic_checks.log`。

## 工程冒烟

通过上述检查后启动；源代码与配置由原训练准备器冻结并记录哈希。

- 节点：0414；GPU：0、1，启动前已检查空闲。
- 初始化：现有 Chain Stage 0 checkpoint；不从 B 的 EMA 续训。
- 数据：原 311-task R1 训练选择、原对应标签与相机文件。
- 配置：`ksp12_chain_dynamic`，每卡 batch 8，`log_every=1`。
- 预算：1 个压缩 epoch，最多 20 step；用途为双卡数据流、梯度及保存检查。
- 输出：`/mnt/data/gch/data_guanchenhao/ts_bpp/runs/v12_engineering/ksp12_dynamic_smoke_20261024`。
- 启动日志：`/mnt/data/gch/data_guanchenhao/ts_bpp/tmp/v12_dynamic_smoke.log`。
- 退出码文件：`/mnt/data/gch/data_guanchenhao/ts_bpp/tmp/v12_dynamic_smoke.exit`。

状态：**双卡均完成 20 个训练 step，正常退出，退出码 0。**

| 真实数据检查 | rank 0 | rank 1 |
|---|---:|---:|
| 训练日志条数（step 1–20） | 20 | 20 |
| 所有记录的总损失有限 | 是 | 是 |
| 新评分末层局部梯度最大绝对值的峰值 | 1.06038e-6 | 3.60465e-6 |
| 记录到非零上一步评分梯度的行数 | 6 | 6 |
| 含多个同类主视角候选的训练行数 | 6 | 9 |
| 含多个同类腕部候选的训练行数 | 3 | 9 |
| 最后一步总损失 | 3.63193 | 6.18009 |

梯度字段为 `ksp12_score_local_grad_max_prev`，记录前一次反向传播的局部、裁剪前值，不能把它与当前行的候选竞争组数直接配对。单候选／缺失事件组允许零选择梯度。记录表明真实 batch 中确实出现了新评分器的非零梯度；该数值不构成模型效果结论。

已保存：

- `checkpoints/latest.ckpt`。
- `checkpoints/epoch_0001_ema.ckpt`。
- `training_state/epoch_000001`，包含完整训练状态。

EMA 严格重载检查：**通过**，missing／unexpected keys 均为空，恢复的 `r_selection=dynamic`。新评分器参数全部有限；零初始化的末层权重在 EMA 中范数为 **0.000626230**、最大绝对值为 **0.000224687**，确认参数实际发生更新。

两 rank 的最终 `status=complete`、`gradient_steps=20`。`progress.rank*.json` 的 `global_step`、`observed_loss` 是定时观察时留下的采样值；本次完整步数和最终损失以逐步训练日志及 `gradient_steps` 为准。

准备后的配置 SHA256：`cd1c259aa1576ee15a3eb511c0d85912ccd0676ef610448036b5289faf5d25f7`。具体冻结源码哈希在 run 的 `resolved_config.yaml` 中，运行参数在 `preparation.json` 中。

本次工程冒烟不提供任务成功率结论，也不构成 2 epoch 效果筛选通过的证据。后续用户已另行选定空间优先门槛，效果筛选见 [独立协议与启动记录](v12_screen_protocol_20261024.md)。
