---
title: 短历史 R 读取器的两 epoch 筛选协议
date: 2026-11-07
status: protocol_defined_training_not_started
reference_run: k112_screen_B_rep1
candidate: ksp12_chain_short_history
criterion: clean_noninferior_and_relocation_plus_3pp
---

# 短历史 R 读取器的两 epoch 筛选协议

用户已明确选择：clean 不退步，5 cm 挪位至少提升 3 个百分点。本文在效果训练与评测前固定条件；工程冒烟结果只证明执行正确性。

## 配置与预算

| 项目 | 固定值 |
|---|---|
| 对照 | k112_screen_B_rep1，第 2 epoch EMA |
| 对照 checkpoint SHA256 | 655e67c5570d386ff98bb8078583afe21d7c8cc8ebcfdcf0f109b967ad6eaecd |
| 候选 | ksp12_chain_short_history；详见 [算法说明](short_history_r_attention.md) |
| 新读取器 | 4 个历史时刻、1.0 秒窗口、0.05 秒控制周期；Q/K 256 维，V 768 维 |
| 数据 | 原 R1 Chain 311 task／6220 episode，沿用锁定 selection 与 sidecar |
| GPU／batch | 8 GPU，每卡 100，gradient accumulation=1 |
| 初始化 | 锁定的 Stage 0 checkpoint；不从工程冒烟权重续训 |
| 优化与调度 | 原 LR、optimizer、EMA、bf16 和完整 7 epoch 调度 |
| 停止 | --stop-after-epoch 2；不设置 --epochs 2 或 --smoke-steps |
| 方法范围 | 新 R 读取器；原 b 候选／帧源、Z、random 汇总槽与其他路径保留 |

新增模块初始化、历史编码随机流与共享数据／模型 RNG 隔离。真实 batch 检查已确认增加历史读取不改变该 batch 的 prompt、query、action 与共享 RNG。对应的输入回执位于 [验证记录](../../log/2026-11-07/short_history_r/input_equivalence.json)。

共用 normalizer 的 72 个张量已与对照逐值核对；新 pickle 若字节不同，以已记录的张量等价回执说明，不静默接受变化。当前 6220 个训练标签的内容摘要为：

~~~text
55caebf16ff6f55b9e5778ce82db3aa41e76fadf54c0822f66b7919e12ce8ce9
~~~

## 评测条件与通过标准

| 条件 | 样本数 | 通过要求 |
|---|---:|---|
| clean | 10 task × 50 init = 500 | 候选成功数至少 243，即不低于锁定对照的 48.6% |
| 5 cm independent relocation | 同样的 500 个 task/init/prompt 配对 | 候选成功数至少为该对照同条件成功数加 15 |

3 个百分点在 500 次评测上等于 15 次成功。两项同时达到才通过；这是预先规定的点估计筛选标准，不宣称统计显著。

截至本协议建立时，已确认对照 clean 为 243/500；服务器既有 rep_v112 目录只发现 clean 结果。5 cm 对照须用上述同一个 checkpoint、同一配对与下面的条件补评测，不能引用其他 B0／动态 R／其他 GPU 数量训练出的历史数字。其数值即使尚未生成，“对照成功数 +15”的判据也已固定，不随候选结果调整。

两组统一采用：

- 固定 epoch_0002_ema.ckpt，保留 checkpoint 与源码哈希。
- 原 10 个 held-out Chain task；seed=2、prompt slots=10、n_inits=50、n_envs=25、by-prompt batching。
- r1_post_action、identity prompt、原完整 550 控制步 horizon、exec_action_horizon=12。
- canonical_256 图像源、agentview_world_256、vertical mask flip、同一 held-out labels 路径。
- 5 cm 条件启用 --relocation --relocation-param distance_m=0.05，沿用原 independent 对象集合与碰撞处理；其他参数采用锁定评估代码的原默认值。
- 保存逐 trial 结果、对应信息、attention 和候选／历史 trace。每个条件必须完成 500 个有效配对，实际 task/init/prompt 配对摘要与锁定记录一致。

clean 复用锁定评测；新 relocation 条件在配置锁中对 baseline 与候选统一登记。评测读取原冻结对照源码和候选各自的冻结源码，避免混用 checkout。

## 提交与结束

训练入口继续使用现有 tools/ksp11/train_ksp11.py。完整配置、源码、输入、GPU 数量和评测配对由独立工具核对，不把新的协议门控接入训练入口。

本轮工程试跑为两卡、每卡 batch 8、3 个 step，在第一个工程 epoch 结束；它使用压缩工程调度，不计入上述筛选预算，也不提供效果结论。

效果筛选命令只运行至第 2 epoch。筛选训练完成后评估两个条件、写入通过／失败记录；正式训练需要先通过上述标准。当前尚未启动效果筛选或正式训练。
