# Combination 全周期 BPP 对照训练

2026-10-01 14:47:20 北京时间启动，launcher PID `638714`，六个 worker PID `638725–638730`。[启动记录](../audit/bpp_r1_combination164_13epochs_seed0_20261001/launch.json)。启动不代表完成 epoch；实际完成数以远端 `progress.rank*.json` 和完整 epoch 断点为准。

**14:51:57 真实快照：六个 rank 均在第 1/13 个 epoch 训练，已记录 189–192 个梯度更新，完成 epoch 数仍为 0。** 各 rank 进度每 30 秒记录，因此快照步数略有差异。完整 loader 为每 rank 1,476 batch/epoch，未截断。PyTorch 峰值 allocated 为 41.74–42.04 GB，reserved 为 42.57–43.14 GB；NVML 实占约 41,751–42,290 MiB。当前配置不按每卡双进程安排。[真实快照](../audit/bpp_r1_combination164_13epochs_seed0_20261001/live_snapshot_20261001_0652.json)。采集进度 475/495，仍 running；项目文件总量约 142.20 GB，含当时暂存。

## 固定协议

- 全部 **164 个 Combination TRAIN 任务**，每任务固定 20 train / 5 val，共 **3,280 / 820** 条示范，训练 R1 查询时序对 592,030。任务 UID、来源和源 manifest SHA 已冻结。
- **13 个完整 epoch，`max_train_steps=null`**，无 debug 或训练步数截断。Chain 后续固定 **7 epochs**，全部 311 个 TRAIN 任务就绪后准备。
- 原始 `libero_policy_dunetp` + Combination task/modifier，源 Git `ec29e62dde999ac3423df7d99a773c1dd28b480e`；配置 YAML 与 Git 字节一致。[官方配置审计](../audit/original_bpp_training_protocol_20261001/manifest.json)。
- 每卡 batch 100，6 卡有效 batch 600；原优化器 LR 参数 5e-5，原 workspace 按进程数缩放为 **3e-4**。保留 AdamW、cosine、5% warmup、bf16、EMA、clip 0.3、梯度累积 1、任务平衡采样。验证 batch 16、最多 64 batches、原 `val_every=3` 保留。
- 通用视觉预训练初始化，不使用作者 LIBERO-Gen 策略初始化。发布模型 78.4% / 86.8% 是另行完成的参考评测。

这是**共同数据预算和 R1 协议下的 BPP 对照**，不是作者完整示范池复现。适配包括固定 20/5 划分、无 RGB replay cache、不同 episode 的 prompt/query 配对、[来源层 R1 时间协议](source_stratum_time_protocol_20261001.md)、验证 loss 选模；保持原模型及优化循环。未见测试不用于训练期选模，训练期 rollout 和动作 MSE 诊断关闭。原生 prompt 尚未接入独立终端观测；TS 使用额外历史／终端时，需要输入匹配的 BPP 对照。

## 运行和存储

远端输出：`/data/guanchenhao/ts_bpp/runs/bpp_r1_combination164_13epochs_seed0_20261001`。冻结源码：`/home/guanchenhao/TS_BPP/run_sources/bpp_r1_combination164_13epochs_seed0_20261001`。配置、代码 SHA、数据清单、命令、环境均已记录；后续开发不修改本轮冻结副本。

启动前物理 GPU **1–6** 均无 C/G 进程、利用率为 0、仅 4 MiB 驱动显存；每卡一个 worker。GPU 0 有他人进程，未使用。**此作业已占用允许的六张物理卡；续作不能在 GPU 7 开第七张卡的工作。**

每 epoch 保存 raw model、optimizer、scheduler、EMA、计数器、各 rank RNG。只保留最新完整 state：先逐文件验证、发布新 state，再清理本 run 的旧完整 state；部分写入和无关目录不删。写入前按项目 200 GB 总上限预留 16 GB。原循环恢复／保留的 7 项 CPU 测试通过，[测试日志](../audit/epoch_resume_retention_20261001.log)；完整模型 CUDA/NCCL 恢复仍未实测。

推理检查点保留验证最优和最终模型，不重复保存 optimizer。作者 Chain 下载 wrapper 的全部模型／cfg／pickle 元数据与 inference-only 副本逐项验证，再重新核对双方 SHA 后，删除重复原 wrapper；[清理凭据](../audit/author_chain_source_cleanup_20261001.json)。唯一策略权重在 `models/author_libero_gen/liberogen_goal_chain_behavior_prompting.inference_only.ckpt`，旧评测记录不改写。

采集器仍按原 165/5/30 GB 分类额度检查；训练使用总量上限。第二份完整 state 发布时会暂时共存旧 state，采集结束后应按实际数据体积重新分配内部分类额度，总峰值不超过 200 GB；持续监控，不永久保留所有 epoch state。

## 本轮改动和核验

- `tools/train_bpp_formal.py`：完整任务覆盖、官方配置适配、冻结代码、真实 worker 入口、逐 rank 进度，无短训练参数。
- `implementation/tsbpp/formal_training_protocol.py` 与测试：拒绝 epoch、步数、batch、优化器、模型、scheduler 等静默改变；7 项 CPU 测试通过。
- `implementation/tsbpp/epoch_resume.py` 与测试：可选完整 state 保留策略和写入预算检查；原默认保留行为不变。
- 正式接入已验收的 `causal_replay.py` / `source_stratum_contract.py`，数据不复制、不改写；已有 31 项合同测试通过。

下一步确认真实梯度更新、显存峰值及完整 epoch，不以初始 loss 或短时间运行判断方法有效。
