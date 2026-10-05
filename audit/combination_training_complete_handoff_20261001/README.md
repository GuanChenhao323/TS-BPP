# Combination 13 epoch 完成事件：并发工作交接

2026-10-01 18:31:20（UTC+8）只读复核通过。事件：`training:bpp_r1_combination164_13epochs_seed0_20261001:complete`。

- 六个 rank 均完整完成 13/13 epoch、各 19,188 gradient steps，`max_train_steps=null`；launcher 和 workers 均已退出。
- `epoch_000013/complete.json` 的 frozen identity、18 个完整 state 成员（模型、optimizer、scheduler、EMA、逐 rank RNG 等）的大小及 SHA 全部重验通过；`latest.ckpt` SHA 为 `768fd2702d68bde9365d7afc33801c2c66b97296599a67891071f3ac0953b540`。这项完整性核验不是选模或策略重载。
- 最新远端采集 JSON 为 `acquire_gen25_resume3_20261001.json`，495/495 完成。全部 manifest hash 和 canonical 大小/mtime 与采集完成审计一致；475 个训练任务各 20 train + 5 val，另 20 个 TEST 任务，共 9,500/2,375/1,000 UID。原完整数组指纹隔离记录及 5 个真实 CPU reader 结果在绑定证据不变后复用，本次未重读全部 canonical payload。
- 当前项目总占用 160,629,302,961 B，低于 200 GB；这是时点实测，不代表重新测量历史峰值。

原研究工作在本事件触发后仍推进同一阶段：10:29 UTC 首次回放因远端缺少 `inspect_formal_training.py` 失败，随后已有执行路径同步依赖，10:30:14 UTC 启动 retry1。远端实查父进程 **1430870**、探针子进程 **1431097** 存活，使用物理 GPU 1。README 的工作所有权说明、持续新增的本地记录和远端进程相互支持；沙箱内无法独立认证宿主研究会话 ID。

按用户“同阶段已有工作则保留记录并等待”的指令，本续作不另起回放、评测或 Chain，也不改监控状态，不给原会话排消息。Chain 保持 prepared。现有回放是时间诊断，尚非正式策略成功率。

后续由现有工作完成 14 份固定 TEST 时间回放、逐来源书面审阅及 eval-only 合同；从最终 fullstate top-k manager 按最小原始模型 val_loss 固定选择 epoch，严格重载该 epoch EMA/normalizer，再执行原生 10 任务 × 50 初态评估。之后继续 Chain 全 7 epoch 和 TS-BPP 实现／公平完整训练。TEST 不选模。TS-BPP 的可信弱监督与完整可训练策略尚未据此验收。

原检测器继续保留。其正常 exit/handled 仅表示本训练完成事件已交接，不表示以上评估或 TS-BPP 工作完成。

## 文件与验证

本次只新增本目录审计文件：`inspect_remote.sh` 为复用既有只读审计并增加 preparation/launch 记录的命令；`launch.json` 记录环境、输入输出及首次只读导入失败；`remote_snapshot.json` 是远端结果；`local_evidence_before.json`、`local_evidence_after.json` 固定并发工作证据；`inspection.stderr.log` 记录 stderr；`result.json` 汇总断言与 SHA；本文件说明交接。

验证命令（只读；返回 0）：

```bash
python3 TS_BPP/tools/remote_exec.py < TS_BPP/audit/combination_training_complete_handoff_20261001/inspect_remote.sh
```

环境：本机已有 Python/Paramiko；远端 `/data/guanchenhao/envs/bpp-cu128/bin/python`，`CUDA_VISIBLE_DEVICES=''`、`PYTHONDONTWRITEBYTECODE=1`。本次未改生产源码；验证为实际远端审计断言及本地证据一致性检查，无需另加单元测试。
