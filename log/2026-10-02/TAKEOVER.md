# TS-BPP 接手指南

**用户决定：本次收尾后暂停，由用户安排另一位 AI 接手。不要自动启动训练、恢复检测器或扩大实验。** 本文与同目录的最终收尾记录优先于旧 README 中的运行状态；旧文件保留用于追溯。

## 先读什么

1. [最终收尾记录](1327_final_handoff.md)：Chain380/500，Combination303/500；作业与检测器均已退出。
2. `../references/TS_BPP_Method_Theory_Implementation.md` 和 `../references/TS_BPP_Experiment_Execution_Playbook.md`：原方案，不要凭摘要重建方法。
3. `1317_handoff_progress.md`：本次真实GPU测试、bf16修复、监督/梯度缺口和暂停凭证；`handoff.md` 是12:47历史快照，其中“Chain尚未评测”已过时。
4. 远端 `/home/guanchenhao/TS_BPP/research/structured_modules_20261001.md` 与 `vggt_source_alignment_20261001.md`：模块实现边界。`../references/local_snapshot_20261002/index.json` 提供此前远端缺失或版本不一致的关键文档快照及SHA；快照内旧相对链接仍指原本地目录，须按索引解析。

## 现在到底实现到哪里

- a′：prompt tokenizer、VGGT官方Block/attention/MLP/LayerScale组件构成的local/global结构编码、状态/交互表示；按方案使用其神经网络组件，不是声称加载完整预训练VGGT几何网络。不要把“借用组件”和“完整VGGT预训练模型”混为一谈。
- b′：短历史证据、Locator/Verifier、belief/runtime、stage lookup已有实现；unknown质量与监督不能绕过。真实批次中这些受资格限制的分支还没有有效学习梯度。
- `canonical_joint_batch.py` 和 `structured_training.py` 已打通真实批次、完整尺寸模型前向/反向；**正式joint workspace、全部监督和在线LIBERO闭环验收未完成，TS-BPP尚无正式训练/评测成绩**。
- 目前真实批次工程检查只有B2/U4/history8，不能证明原始训练batch或最长prompt能运行。`L_inv`缺已审核兼容prompt对；连续恢复数据中保留的重抓试验仍失败。不得把这些缺口标为完成。
- 最新代码改动只有 `tools/check_joint_real_batch.py`（新增）、`implementation/tsbpp/evidence.py`（dtype修复）、`implementation/tests/test_evidence.py`（两个回归测试），另有交接文档及首页暂停提示。54项相关CPU测试通过；真实GPU失败与修复后成功的报告均保留。

## 存储和运行约束

| 内容 | 位置/约束 |
|---|---|
| GPU服务器代码 | `/home/guanchenhao/TS_BPP`；原BPP `/home/guanchenhao/BPP` |
| 交接日志 | `/home/guanchenhao/log/`；本地镜像 `TS_BPP/log/` |
| 唯一数据与实验输出 | `/data/guanchenhao/ts_bpp`，总上限200GB |
| Python | `/data/guanchenhao/envs/bpp-cu128/bin/python`；CUDA12.8已可用 |
| 数据 | 475训练任务，20 train＋5 val/任务；20未见TEST任务，合计495文件；不得重下整个536GB仓库 |
| 正式训练 | Combination13 / Chain7完整epochs，不降epoch试效果 |
| 采样 | 遵循原BPP：参考观测1Hz、动作20Hz；TS增加真实终帧需匹配公平对照 |
| GPU | 最多6张物理卡，用前查C/G进程、显存和利用率；当前快照不能代替下次检查 |
| 原检查点与来源 | `runs/`下保存；冻结源码在 `run_sources/<run_id>`，不能用开发版覆盖 |
| 密码 | 仅使用已有 `TS_BPP/password.txt` 的SSH入口；不输出或复制到文档 |

原10分钟watcher已通过既有stop文件机制自行退出。停止凭证 `1317_pause_receipt.json`；本地 `TS_BPP/audit/libero_acquisition_watch.stop` 保持存在。没有新定时器，也没有需要接续的TS训练。

## 用户重新授权接手后的顺序

1. 读最终结果和实际进程，确认基线评测已收尾，不重复启动。成绩只代表当前共同数据预算的seed0结果；作者seed2仅单独参考。
2. 先完成训练域W质量/覆盖与独立参照验收，再补全部loss的真实梯度；不要填quality=1或借TEST调阈值。
3. 完成joint workspace/在线runner、EMA与重载、最长prompt/batch资源验收。U4与原BPP每次更新目标数/有效batch/学习率必须明确匹配，不能仅凭相同epoch声称预算公平。
4. 补真实连续纠正数据、兼容prompt对、`L_inv`及对应公平基线；再跑完整TS训练、多seed、消融与任务多样性实验。具体未完成项见 `1317_handoff_progress.md`，不应重新调研已确认的CUDA和数据字段。

这是一份工程与证据交接，不代表论文方法已经证实有效，也不授权接手者在用户暂停期间自行开新任务。
