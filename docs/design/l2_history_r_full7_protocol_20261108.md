---
title: 0414 串行提交：L2 + 短历史 R，7 epoch + clean/5cm 评测
status: queued_waiting_predecessor
method_commit: f2717ce
date: 2026-11-08
---

# L2 + 短历史 R：7 epoch 执行协议

用户于 2026-11-08 明确要求将新实验排在 0414 当前实验之后，训练满 7 个 epoch，并接上 clean 与 5 cm 挪位评测。此前“7 小时”已澄清为“7 个 epoch”。本次按明确指示登记直接完整训练的例外，不等待该新候选的两 epoch 筛选达标；工程冒烟不作为效果证据。

## 训练和前置条件

- 方法：`ksp12_chain_l2_history_r`，实现依据 [R-only 设计](v10_short_history_r_only_20261108.md)，工程回执见 [summary](../../log/2026-11-08/l2_history_r/summary.json)。
- 前驱：`runs/short_history_20261107/screen8_v2`，固定准备配置哈希 `bc31c73c156d6380374db0e07ef2bf93b99663665a94cbea8f46dc4fc8604350`。等待 8 个 rank 成功完成既定两 epoch、训练进程退出、8 卡连续两次空闲（间隔 60 秒）。前驱失败则队列报错停下。
- 新实验使用独立提交对应的代码目录、独立冻结 `run_sources` 和独立输出目录。从原锁定 Stage 0 初始化，不从前驱或工程冒烟权重续训。
- 0414 GPU 0–7；每卡 batch 100；gradient accumulation=1；seed=0；原学习率、优化器、EMA、bf16 和完整 7 epoch 调度；无 `--stop-after-epoch 2`、无压缩 smoke 参数、无 7 小时墙钟停止条件。
- 数据：原 R1 Chain 311 task／6220 episode；原 selection、sidecar、canonical_256、训练标签与固定相机；无新增挪位训练数据。方法变化仅采用已实现的 R-only 配置。
- 新候选在独立配置锁中完整登记，与历史 B 的配置差异全部显式保留；该 B 只作为配置来源，不能解释成同条件七 epoch 的性能对照。
- 启动前验证源码、配置、GPU 数量、环境、输入资产、共用 normalizer、6220 个标签内容指纹及共享初始化／采样。准备和校验不得改写前驱源码或配置。数据密集检查排在前驱完成之后。

## 权重保留与空间

完整续训状态 `training_state` 在新状态成功发布后只保留最近一轮。每轮 `epoch_XXXX_ema.ckpt` 各自保留，`latest.ckpt` 由原训练入口更新；EMA 文件不会逐轮互相覆盖。

保持原生存储保护：同一实验组目录 400 GB 上限、保存前 16 GB 预留。队列另在新训练前确认该组目录至少有 160 GB 预算余量，文件系统也至少有 160 GB 可用，覆盖前驱与新模型的累计文件、保存时并存状态及评测输出的保守规划。这个数值是空间预检要求，不表示实际会写入 160 GB。空间变化导致校验不通过时停止，不自动删除其他实验。

## 训练后的两项评测

固定评测 `epoch_0007_ema.ckpt`，不按测试集成绩另选 epoch。训练必须由全部 8 个 rank 报告完成 7 epoch，随后核验 checkpoint 文件哈希。

| 条件 | 样本 | 参数 |
|---|---:|---|
| clean | 10 held-out task × 50 init = 500 | 原 identity prompt，关闭 relocation 和执行中扰动 |
| 5 cm independent relocation | 同样的 500 个 task/init/prompt 配对 | `--relocation --relocation-param distance_m=0.05`，沿用 independent 的对象集合与碰撞处理 |

两项统一：seed=2、prompt slots=10、n_envs=25、by-prompt batching、r1_post_action、550 控制步、exec_action_horizon=12、canonical_256、agentview_world_256、vertical mask flip、原 held-out labels、记录 attention/history trace。评测使用新实验自身冻结的代码和 native BPP，严格加载 EMA。

训练结束且 GPU 空闲后，clean 与 5 cm 分别使用 GPU 0 和 1；每项独立保存日志、逐 trial JSON/NPZ 和统计。完成后使用配置锁核对实际 500 个 task/init/prompt 配对摘要，不能只比较 seed。任一训练或评测进程失败均记录阶段和退出码，不把缺失 trial 计为完整结果。

这是本轮完整训练与结果采集协议，未预设与历史 L2 或 B 数字比较的通过阈值，不声称本次工程验证已证明方法有效。

## 部署隔离

代码通过已提交 Git bundle 导入 NAS 仓库，再放到新的独立 checkout；不在旧 checkout 执行 pull/reset。训练入口继续生成并验证冻结源码。现有运行的配置和源码哈希在部署前后复核。数据、权重、Python 环境只读复用。

队列通过服务器端独立会话运行，日志与原子状态文件存放在新实验目录。关闭本地终端或当前聊天不影响排队。该队列只负责前驱等待、新训练和两项评测，不修改前驱的停止条件或评测安排。

提交回执：[submission.json](../../log/2026-11-08/l2_history_r_full7/submission.json)。部署提交 `712303e`，队列 PID `603891`；提交时处于 `waiting_predecessor`。
