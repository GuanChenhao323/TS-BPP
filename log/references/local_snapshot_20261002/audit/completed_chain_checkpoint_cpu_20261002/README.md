# Chain 完整断点与 EMA 的 CPU 验收

2026-10-02，本次审计已通过，CPU 进程 749358 已退出。审计耗时 62.89 秒，峰值 RSS 9,190,993,920 bytes，4 CPU 线程；CUDA 未初始化。未拟合、未读取 TEST 数组、未做 rollout，未改训练源码或检查点。

- 7/7 epoch、六个 rank 全部完成且 worker 退出。固定既有监控器完整哈希回执后，`inspect_one` 重新核对所有终态文件 stat、config/complete 指纹和实际进程身份；缓存匹配。实际加载的 progress、原始模型、EMA、选中 checkpoint 和 latest 均重新核 SHA，结束时核对文件未改。
- 验证选择器固定选择第 **6 个 epoch**（zero-based 5），最小原始模型 val loss 为 `0.013543513603508472`；评测使用该 epoch 的 EMA。选中 checkpoint SHA：`70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e`。
- `strict=True` 重载选中模型，全部 **967 个导出 tensor** 和训练划分元数据精确一致；无缺失/多余 key，normalizer 未重拟合。选中模型与最终 epoch 的 latest **不同**，不以最终 epoch 替代固定验证选模。
- 按冻结原生 workspace 的模型参数顺序构造 EMA，载入 final fullstate 的 EMA，逐项核参数数量、形状、dtype 和优化步数。原始模型与 latest 有 890 个 tensor 不同；执行官方 `EMAModel.copy_to` 后，**967/967 个 tensor 与 latest 精确一致**。
- final latest 文件 SHA：`3dbc17d0b86b9b496ddb981a125ee21281c1e66b0b8b34f482ea80362cad31b7`。normalizer SHA：`5469f2e58e674fec4c911f3a2ac833ad850935d206f188f8bbcdadff48bfe5f7`，选中与最终模型相同。冻结 native workspace / epoch-resume 源码 SHA 均通过。
- 此项证明序列化和重载一致性，不是任务成功率。正式 Chain 评测由已存在的主会话作业执行；本审计不另开评测或训练。

证据：[命令/环境](command.sh)、[完整结果与输入/源码 SHA](result.json)、[逐 tensor 对照](tensor_comparison.json)、[日志](stdout.log)、[退出记录](local_run.json)、[进程复核](postflight.json)、[下载回执](download_receipt.json)。远端同名目录为 `/data/guanchenhao/ts_bpp/audit/completed_chain_checkpoint_cpu_20261002`。

仅进程退出复核的首次辅助命令因默认 `python` 不在远端非交互 PATH 而返回 127；保留于 [复核失败记录](postflight_path_attempt.json)。使用已有 `/data/guanchenhao/envs/bpp-cu128/bin/python` 后通过；未更改 PATH、环境或审计结论。
