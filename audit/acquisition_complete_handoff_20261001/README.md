# 采集完成事件复核与并发交接

事件：`acquire_gen25_resume3_20261001:complete`。本次自动续作于北京时间 2026-10-01 17:42:59 完成远端只读复核。处理结果：**数据完成已复核；同一研究阶段已有当前用户工作负责，保留记录并等待该工作，不启动第二份。**

## 已核实

- 最新远端 acquisition JSON 为 `acquire_gen25_resume3_20261001.json`，状态 `completed_this_invocation`，495/495，error=null，采集锁已释放。
- Combination 164 train / 10 test；Chain 311 train / 10 test。475 个训练任务均显式 20 train + 5 val，合计 9,500 train / 2,375 val / 1,000 test；12,875 个 episode UID 唯一。
- 495 份 manifest SHA、canonical 记录 SHA、大小、mtime 和角色配额全部与 17:27 完成验收相同。全量已验证数组指纹审计的五层跨角色重复组均为 0。没有重哈希约 131 GB 的数据 payload；不能排除局部、重采样或语义重复。训练域已有的两对相同机器人运动序列仍保留。
- 复核上述输入身份后，复用 17:27:55 的五任务 CPU RGB/action 读取证据：各任务 20 train / 5 val，action `[2,16,10]`、RGB `[2,2,3,224,224]`，含 prompt，无新增 cache。这是原始时间关系下的读取验收，不是全量物理时间核验。
- 总文件占用 158,482,589,670 B：数据及必要缓存 131,297,326,365 B，暂存 1,258,628 B，检查点/日志/诊断 27,184,004,677 B；均在 150/5/45 GB 分类及 200 GB 总预算内。此为实时占用，非历史峰值证明。
- Combination 冻结配置 SHA 仍为 `b608ff46f56582e369c11152e8ec0b20ce897a3e90c8edd2b82643d688fd7abb`。launcher `638714` 和六 rank `638725–638730` 实际存活，全部完成 10/13 个 epoch，`max_train_steps=null`；相对 17:38 快照各增加 435–437 梯度步。
- 最近完整 state 为 `training_state/epoch_000010/complete.json`，18 个成员、8,307,090,279 B。核对了冻结配置身份、完成边界、成员集合与大小；没有再次哈希运行中的大 state，也没有将 10 个 epoch 宣告为正式完成。
- GPU 1–6 各有一个本项目训练 worker；GPU 0 有其他用户进程。没有使用 GPU 7，也没有启动新的 GPU 任务。

## 同阶段工作与交接

17:42:59 远端可见 `check_sparse_prompt_structure.py` PID `1219378`，正在现有命令指定的 CPU 检查中。来源会话有 17:26:51 的 `task_started`，之后未见完成/中止事件，活动记录持续更新。17:43:52 最新工作记录称十条真实 TRAIN 完整 prompt 前向已完成，但未训练的边界头均无内部边界，故无法据此判断内部状态窗口有效性；该会话继续处理可信边界与状态监督。本次只读取来源记录，没有向原会话排队或发送消息。

因此不重复运行 sparse 检查，不抢改正在开发的 tokenizer/structure/supervision，不启动 TS 正式训练或 Chain 作业。现有检测器记录 PID `863379`、600 秒周期；本次未修改其状态、代码或定时设置。本续作沙箱无法直接看到宿主机 PID 命名空间，未将本地 `/proc` 中不可见的记录 PID 判为死亡。

后续保持 Combination 13、Chain 7 个完整 epoch。现有训练须全部 rank 达到原预算并验证最终 state/模型，再按冻结验证规则选模、严格重载和原生仿真成功率评测。Chain 等现有六卡作业释放资源后推进。TS 仍需可信弱监督、时间契约范围验收、完整 workspace/runner 与实际闭环验证；**尚不能称为验收通过的可训练 TS-BPP 策略**。保留原 BPP 20Hz 动作/1Hz prompt 观测及每个 N 的 train UID 隔离，测试不得选模。

## 本次新增文件与验证

仅新增此隔离目录下六个文件；未更改研究实现、冻结训练配置、canonical 数据或任何检查点：

- `inspect_remote.sh`：只读数据、进程、预算及完整 state 元数据核查逻辑。
- `run_inspection.py`：将现有训练检查器以内存源码发送至远端，避免安装或部署文件。
- `execution.json`：可重现命令、环境入口、执行源码 SHA 和 exit code 0。第一次直接 import 失败，因为检查器仅在本地，已按原检测器方式内存注入后执行成功。
- `remote_snapshot.json`：上述完整远端证据，包括逐 rank 进度、GPU 查询和数据覆盖。
- `handoff.json`：当前用户工作的来源、处理决定、六 rank 进度增量与后续验收条件。
- `README.md`：本交接记录。

实际命令：

```bash
python TS_BPP/audit/acquisition_complete_handoff_20261001/run_inspection.py
```

该命令已成功执行；回执采用独占创建，避免覆盖本次结果，不能原地重跑。没有改动生产代码，故未另跑训练或单元测试；执行中的断言、JSON/源码哈希核对及 shell 语法检查用于验证本次审计文件。
