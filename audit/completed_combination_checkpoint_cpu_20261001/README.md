# 正式 Combination checkpoint CPU 验收

2026-10-01 10:42:05–10:43:03 UTC，第二次审计通过。仅使用 CPU 4 线程，峰值 RSS 9,187,201,024 bytes，耗时 58.02 秒；没有拟合、rollout、TEST 数组读取或 GPU 初始化。两次审计进程均已退出。

- 完成依据固定为 `eval_time_replay_20261001_v1.guard.json`，SHA `a534e609c2a666602834604fc8e2726aea463d70a465237d0204443c57731401`。复用严格 inspector 缓存，重新核对当前进程退出及全部终态文件 stat/config/complete 指纹；没有重新读取 optimizer。实际加载的 progress/raw model/EMA/selected/latest 均另外核 SHA。
- 最终 `custom_checkpoint_0.pkl` 的 top-k 选中 **epoch 12（第 13 个 epoch）**，完整精度 **val loss = `0.014685858972370625`**。选择规则是原始训练模型的最小验证 loss，再使用该 epoch 保存的 EMA 权重。
- `checkpoints/epoch=0012-val_loss=0.014686.ckpt` 与 `checkpoints/latest.ckpt` 在本次运行中**文件字节完全相同**：各 2,078,991,579 bytes，SHA 均为 `768fd2702d68bde9365d7afc33801c2c66b97296599a67891071f3ac0953b540`。前者来自保存的验证选择器，后者是最终 epoch；这次二者恰好选择同一份权重。
- 选中 checkpoint 的 cfg 与冻结正式配置身份相同；原计划绑定通过。原模型 `strict=True` 恢复无 missing/unexpected keys，**967 个导出 tensor 逐项精确一致**。normalizer 共 72 个 tensor，其中 prompt normalizer 36 个；没有重新拟合。normalizer SHA `01ff7ed7bafec33f4024e6a9cb2f15be7cee544b361327423b5b9e402a7ec669`。
- final fullstate 原始模型直接对比 latest 有 **890 个 tensor 不同**。按原 workspace 的模型/normalizer 与 `model.parameters()` 顺序构造 `cfg.ema`，加载 `custom_checkpoint_1.pkl`，核 658 个 EMA shadow 的数量、形状、dtype 和 `optimization_step=19188`，执行原 `EMAModel.copy_to` 后，**967/967 tensor 与 latest 精确相同**。state_dict 包含共享模块别名；967 不是独立 Parameter 对象数。
- 重建 EMA 与 latest 的模型 tensor SHA 均为 `1a9ca83017b47b73fd18be6a0c47f42fc8365fbd01490aa0cb62ee4e3e08179f`。训练划分元数据也独立等值核验（4,100 条），没有将非 tensor 数据忽略为权重。

首次审计的失败保留于 [result.json](result.json)。原因是审计实现错误：原 BPP `BasePolicy.load_state_dict` 会原地 `pop('_extra_training_split_info')`，而 `state_dict` 又返回该元数据；首次额外比较错误地使用了已被消费的输入字典。第二次仅修改隔离审计：浅拷贝传入 native loader，保留加载前字典，单独验证该唯一明确的非 tensor 字段；没有修改 BPP、模型、checkpoint 或严格加载规则。

- [成功结果及输入 SHA、完整软件/环境](attempt2/result.json)
- [每个导出 tensor 的精确比较](attempt2/tensor_comparison.json)
- [冻结 workspace/epoch-resume 来源核对](attempt2/source_validation.json)
- [实际命令](attempt2/command.sh)、[日志](attempt2/stdout.log)、[退出记录](attempt2/local_run.json)、[进程释放](postflight.json)

远端同目录为 `/data/guanchenhao/ts_bpp/audit/completed_combination_checkpoint_cpu_20261001`。仅新增审计记录；原正式训练输出保持只读。此验收证明恢复与 EMA 序列化一致性，不产生仿真成功率。
