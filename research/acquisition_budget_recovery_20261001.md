# 采集与正式训练并发时的预算故障恢复

2026-10-01 独立自动续作，来源事件 `acquire_gen25_resume1_20260930:error`。新采集运行 **`acquire_gen25_resume2_20261001`** 已启动，重新校验并复用已提交文件。此记录不表示 495 文件已经完成。

## 根因与实际状态

原采集在 07:22:17 UTC 停于 482/495，阶段 `committing_verified_canonical`，报 `checkpoints_logs_diagnostics 35480212563 > 30000000000`。六个正式训练 worker 仍存活、均完成 2/13 epoch，配置 SHA `b608ff46f56582e369c11152e8ec0b20ce897a3e90c8edd2b82643d688fd7abb`，`max_train_steps=null`。没有启动第二份训练或使用额外 GPU。

一份完整训练 state 为 **8,307,090,279 bytes**。训练为保证可恢复，先写入并验证新 state，再清理旧完整 state；07:22:48 UTC 的 retention 收据确认新 epoch 2 发布后清理 epoch 1。此过程使检查点分类短时达到 35.48 GB，随后回落至 27.17 GB。训练只检查 200 GB 总量，采集额外检查原 30 GB 分类上限，导致采集停止。不是数据损坏，也不是需要删除锁的情况。

故障检查时锁不存在，远端没有采集转换进程；最新正式采集 JSON 仍为上述失败运行，没有另一份恢复记录。原监控器的独立续作记录对应本次事件，未向来源研究会话发送消息。启动使用采集器自身的原子锁防止重叠。

证据：

- [原失败状态完整副本](../audit/acquire_gen25_resume1_20260930.failure_status_20261001.json)
- [恢复前实际占用、剩余任务、六 rank 进度与 state/retention 收据](../audit/acquisition_budget_recovery_20261001.before.json)

## 最小修复

依据用户授权的 **200 GB 总峰值**，将原数据/暂存/检查点内部额度 **165/5/30 GB** 显式重分配为 **150/5/45 GB**，总额仍为 200 GB。没有删除、转换或覆盖唯一检查点，也没有修改存活训练的冻结配置/源码。

修复前数据及必要缓存 127,025,751,283 bytes，剩余 13 个 Chain train 文件的原始源大小合计 19,014,381,568 bytes，规划合计约 146.04 GB。该估计不保证重编码文件一定小于原文件；实际每类硬预算检查、转换输出 RLIMIT、SHA 和逐数组核验仍保留。两个既有写入方没有原子共享配额预留，本次依据实测峰值和现有训练 16 GB 写入预留保留余量，不宣称已实现跨作业原子预算管理。

`tools/acquire_libero.py` 新增可选 `--storage-allocation`，读取 [独立额度记录](../audit/storage_allocation_acquisition_20261001.json)，必须绑定原计划 SHA。校验预算键、正整数、分类合计、原总额及 200 GB 绝对上限，并禁止增大暂存额度。默认行为不变，新状态同时记录原/实际额度、allocation 内容与 SHA。

原数据计划 JSON 与 SHA `6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712` 保持不变：仍为 495 任务、475 train 任务各 20 train＋5 val、20 个测试任务保留完整发布示范池。测试隔离和所有 UID 不变。原监控器仍以该计划 SHA 识别最新 `acquire_gen25_` 记录。

同时修复 `usage()` 的文件消失竞态：一次 stat 取类型和大小，仅跳过扫描期间已被训练 retention 删除的文件；权限等其他异常仍报错。

故障任务已有 **321,128,400 bytes** 的 compact HDF5 及成功 manifest。续作按原恢复逻辑重验 SHA 后提交，避免重下该源；已提交的 482 文件也逐个校验复用，保留唯一 canonical。

## 验证与运行

```bash
python -B -m unittest discover -s TS_BPP/tools -p test_acquire_libero.py -v
python -B -m unittest discover -s TS_BPP/tools -p test_download_probe_files.py -v
```

**23 项采集/额度/竞态测试、9 项下载故障测试全部通过**，见 [测试日志](../audit/acquisition_budget_recovery_20261001.tests.log)。没有运行 GPU 测试；修复仅影响本机采集及远端只读占用统计。

实际命令（已在运行，不要重复执行）：

```bash
python -u -B TS_BPP/tools/acquire_libero.py \
  --plan TS_BPP/audit/libero_formal_data_plan_200gb_20260930.json \
  --run-id acquire_gen25_resume2_20261001 \
  --probe-plan TS_BPP/audit/libero_probe_download_plan_20260930.json \
  --storage-allocation TS_BPP/audit/storage_allocation_acquisition_20261001.json
```

环境：现有本机 Python/HTTPS/SSH，远端现有 `/data/guanchenhao/envs/bpp-cu128/bin/python` 执行 CPU 转换；未安装包、改全局配置或启动 GPU 任务。输入为固定官方 revision 的 495 文件计划，数据输出 `/data/guanchenhao/ts_bpp/data/canonical`，进度 `/data/guanchenhao/ts_bpp/audit/acquire_gen25_resume2_20261001.json`。

[启动记录](../audit/acquire_gen25_resume2_20261001.launch.json) 包含命令、代码 SHA、额度与启动方式；[运行日志](../audit/acquire_gen25_resume2_20261001.log)。首次 transient shell 内 detached 子进程未形成远端状态或锁；核实后使用持续 exec session 62540 启动，远端 running/lock 和复核计数增长已确认。仅一次采集进入运行。

使用原监控器的只读检查代码验证，它已能选中本次新运行、识别原计划 SHA 和 running 状态，见 [兼容性快照](../audit/acquisition_budget_recovery_20261001.monitor_compatibility.json)。未修改监控器状态文件、未新建监控器。现有每 10 分钟检测继续负责采集与正式训练事件。

**07:37:39 UTC，原监控器 PID 863379 的正常定时检查已确认新 run-id、`acquisition_process_alive=true`、无错误，45 个原有文件已重新校验复用。** [实际接管快照](../audit/acquisition_budget_recovery_20261001.watcher_handoff.json)。六个训练 worker 仍存活，均完成 2/13 epoch。此前 07:37:10 的 [恢复后完整快照](../audit/acquisition_budget_recovery_20261001.after.json) 记录总量 **155,898,740,814 bytes**，训练约 4,310 步。此时采集仍在复核原有 482 文件，尚未提交剩余 13 文件；本次故障处理到此结束，由原检测器继续检查。

修改文件：`tools/acquire_libero.py`、`tools/test_acquire_libero.py`、`README.md`、`research/data_plan_200gb_20260930.md` 与本记录；新增证据/额度/启动/运行日志仅在 `audit/` 下。远端仅新增本次额度和运行审计记录以及采集恢复的既定产物。训练继续原 13 完整 epoch；Chain 后续仍为 7 完整 epoch，不因本次恢复改变协议。
