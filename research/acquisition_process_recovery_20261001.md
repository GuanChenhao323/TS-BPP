# 采集进程随续作退出失联

事件：`acquire_gen25_resume2_20261001:process_missing`。本次恢复 run-id：`acquire_gen25_resume3_20261001`。**09:26:41 UTC 已完成 495/495，进程 exit 0，锁已正常释放；09:27:55 最终 CPU 验证通过。**

## 根因和限制

旧采集最后写入时间是 2026-10-01 07:38:35.536658 UTC，旧续作于 07:38:36.490025 开始 shutdown、07:38:39.713954 退出。旧运行使用前台工具 session 62540；它的状态仍为 `running`，复核数为 57，空锁残留，未执行采集器的异常记录和 finally 清理。最可能原因是工具子进程随续作结束被回收；没有直接证据确定信号种类。复用 canonical 分支本来不输出日志，零字节日志不是未启动的证据。

本次工具的本机进程视图受沙箱隔离，不能用视图内查不到进程代替宿主检查。宿主原检测器在 07:47:43 明确记录旧采集不存活；远端重复读取确认状态持续不变，未出现更新的采集运行或采集／转换进程。前台采集不具备跨会话存活保证；远端对固定源的 HEAD 检查返回网络不可达。本次不修改沙箱、全局配置或检测器，不尝试将任务交给沙箱外执行，而是保持当前会话至采集进程完成并释放锁。

## 恢复动作

07:52:49 UTC 核实 482 份 canonical manifest 仍在，数据及缓存 127,025,751,283 B；暂存 1,699,323,595 B，含待提交的 321,128,400 B compact 和成功 manifest。项目总占用 155,899,299,666 B。六个正式训练 rank 仍为 `training`，全部完成 3/13 epoch，`max_train_steps=null`，冻结配置 SHA 未变。

07:53:50 对旧状态 SHA、锁 mtime 和空内容再次核实，并扫描是否有新采集或远端转换进程；全部满足后，将空锁原子重命名保存在远端 `audit/acquisition_process_recovery_20261001/acquire_gen25_resume2_20261001.stale-lock`。没有删除锁证据、canonical、原始独有数据或 checkpoint。

07:53:51 新采集开始。命令（已有实例运行，不要重复执行）：

```bash
python -u -B TS_BPP/tools/acquire_libero.py \
  --plan TS_BPP/audit/libero_formal_data_plan_200gb_20260930.json \
  --run-id acquire_gen25_resume3_20261001 \
  --probe-plan TS_BPP/audit/libero_probe_download_plan_20260930.json \
  --storage-allocation TS_BPP/audit/storage_allocation_acquisition_20261001.json
```

使用现有本机 Python HTTPS/SSH 和远端现有 CUDA 12.8 环境中的 CPU 转换器，无新包、GPU 或训练作业。输入、计划 SHA、495 个任务、20 train＋5 val、测试完整池和 150/5/45 GB 内部额度均不变。输出仍在 `/data/guanchenhao/ts_bpp/data/canonical`。复用路径逐份核验身份、episode 划分、大小和实际 SHA，再处理剩余 13 文件；已有成功 compact 按原恢复逻辑验证提交。

证据目录：[本次审计](../audit/acquisition_process_recovery_20261001/)，含原检测记录、旧失败状态完整副本、恢复前占用和进程、锁归档收据。[启动记录](../audit/acquire_gen25_resume3_20261001.launch.json) 记录工具 session 10678 和源码 SHA；[运行日志](../audit/acquire_gen25_resume3_20261001.log)。未改采集或训练源码，因此验证聚焦实际进程、数据复用、监控接管及最终数据契约。

## 完成与验证

本次保持前台会话直到采集正常退出，共 1 小时 32 分 51 秒。482 个原有 canonical 全部重新计算 SHA 后复用；1 个已验证 compact 恢复提交；12 个剩余源文件下载、源 SHA、无损转换、逐数组核验和提交全部完成。最终汇总与恢复前清单逐项比较，原 482 文件的 canonical SHA 和大小均未改变。没有重下这些文件，也没有覆盖独有原始数据或检查点。

一个源文件在 71,303,168 B 处遇到 `TimeoutError`，现有逻辑用第 2 次 HTTP 请求从该偏移续传，最终整文件 SHA 和转换验证通过。没有因此重启采集或新增 run-id。详见 [结果及续传收据](../audit/acquisition_process_recovery_20261001/result.json)。

最终 CPU 检查命令：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
/data/guanchenhao/envs/bpp-cu128/bin/python -B \
  /home/guanchenhao/TS_BPP/run_sources/acquire_gen25_resume3_20261001/validate_completed.py
```

一次性脚本：[validate_completed.py](../audit/acquisition_process_recovery_20261001/validate_completed.py)。它顺序调用已有的 manifest 汇总、重复审计和真实 CPU minibatch 工具，完整命令、环境、输入、输出和观察结果保存在 [验证结果](../audit/acquisition_process_recovery_20261001/completion/result.json)。它不是检测器或定时器，拒绝覆盖已有输出。

- 覆盖恰为 495 个不同任务 UID：Combination 164 train／10 test、Chain 311 train／10 test，完成记录与计划集合一致。
- 每个训练任务显式 20 train＋5 val，共 9,500 train／2,375 val；20 个测试任务保留实际完整发布池共 1,000 demo，三类 UID 互斥。
- 所有任务的来源、manifest、当前文件大小和配额校验通过；495 份 BDDL 固定来源指纹全部通过。全部 12,875 episode 在五类数组指纹中均可比较、无缺失，跨角色完整重复组均为 0。该审计不排除部分轨迹或近似重复，且未读测试数组用于拟合。
- 四个训练来源层各固定抽一个任务，再加一个本次新提交任务，共 5 个独立 CPU 读取检查；每次 20 train／5 val，action `[2,16,10]`、RGB `[2,2,3,224,224]`，prompt 存在，未创建 replay cache。normalizer 只使用当前检查设置的 train UID。
- 09:28:39 UTC 实测数据及必要缓存 131,297,326,365 B，暂存及必要 tmp 1,258,628 B，检查点／日志／诊断 27,183,539,661 B，总计 **158,482,124,654 B**，未调整 150/5/45 GB 配额或 200 GB 总限额。此数是实测时点，不冒充逐字节连续峰值记录。

这些结果证明本次采集完整及抽样原生读取有效；读取使用 `native_unchanged` 时间关系，不能作为全任务物理时间契约、可信弱监督、完整 TS-BPP 策略或成功率的验收。

## 原监控器交接

09:28:12 UTC，原 PID 863379 的正常定时检查确认 `completion_validated=true`、`lock_present=false`，并将 `acquire_gen25_resume3_20261001:complete` 列为 pending event。当前故障续作仍运行，因此检测器没有启动第二份工作；本次结束后按原逻辑继续完成事件。未改检测器状态、重启检测器或新建定时器。见 [实际交接快照](../audit/acquisition_process_recovery_20261001/watcher_final.json)。

同期六个正式训练 worker 全部存活、完成 9/13 epoch，`max_train_steps=null`，冻结配置 SHA 保持 `b608ff46f56582e369c11152e8ec0b20ce897a3e90c8edd2b82643d688fd7abb`。本次未用 GPU、未启动第二份训练或第七张卡。Chain 全任务数据已齐，但不因数据完成而占用第七张卡。后续正式训练／选模／原生仿真评测和 TS-BPP 实现仍按既定完整预算与测试隔离执行。

## 文件改动

本机仅修改 `README.md`、`research/data_plan_200gb_20260930.md`，新增本记录、`audit/acquire_gen25_resume3_20261001.launch.json`、对应 `.log` 和 `audit/acquisition_process_recovery_20261001/` 中的证据、一次性验证脚本及结果；完整路径清单见 [changed_files.json](../audit/acquisition_process_recovery_20261001/changed_files.json)。采集器、下载器、监控器、模型和训练实现未修改。

远端在 `/home/guanchenhao/TS_BPP/tools/` 新增此前缺失的 `summarize_libero_canonical.py`（与本机已有文件一致），在独立 `run_sources/acquire_gen25_resume3_20261001/` 放置一次性验证脚本；原有另外两个验证工具的 SHA 与本机一致，未覆盖。其余新增仅为既定采集产物及本次审计输出。
