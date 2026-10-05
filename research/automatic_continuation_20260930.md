# 采集、正式训练的自动检测与续作

用户已明确授权定时检测，并在数据采集完成后自行继续。采用本机后台进程，不修改 cron、systemd、全局 Codex 配置，不安装软件。

**2026-10-01 15:17 更新：已把正式训练接入同一个检测器。** 原 PID `252423` 正常退出后才启动新 PID `863379`，实查只存在一个检测进程；间隔仍为 **600 秒**。当次立即检查确认 Combination 六 rank 存活，已完成 1 个 epoch，正在第 2/13 个 epoch；后续进度会每次自动更新本地 `audit/<run_name>/progress.rank*.json`。[交接记录](../audit/project_watch_handover_20261001.json)、[实时状态](../audit/libero_acquisition_watch.json)。

## 行为

- 每 600 秒通过只读 SSH 检查同一计划下最新的完整 495 文件采集记录，兼容 `acquire_gen25_` 前缀的新续传 run-id。
- 只有全部计划 task UID 恰好覆盖、各 canonical manifest 已验证发布、train/val/test 角色配额正确且当前文件大小一致，才认定采集完成。每文件完整哈希由采集器强制核验；检测器不每十分钟重读全库计算哈希。
- 异常退出、进程消失、连续 30 分钟无进度，或连续三次无法读取状态，会触发故障续作。故障处理后继续检测。它不自行删除数据或解除远端锁。
- 完成时启动独立的 `codex exec` 会话，读取项目 README、正式数据计划与监控记录，继续数据核验、时间契约、完整策略接入及后续公平实验；不能仅凭下载完成跳过实现和验证直接宣称训练成功。
- 自动发现远端 `runs/*/preparation.json` 中的正式 Combination/Chain 运行。要求配置 SHA 一致、原 **13/7 epochs**、无训练步数／epoch 截断；逐 rank 检查真实 `/proc` 命令、PID 启动标识及进度。只跑完部分 rank、进程退出或 loss 下降都不算完成。
- 正式训练完成必须所有 rank 报完整 epoch、进程退出、最终 epoch state 的 raw model/optimizer/scheduler/EMA/RNG/配置完整，最终推理权重存在。首次完成逐文件 SHA 校验；后续按配置、complete.json 和文件 size/mtime 指纹复用校验结果，变化即重新验证。检查不加载 pickle、不占用 GPU。
- 训练完成后触发重载、固定协议仿真评测及既定后续实验；故障、进程消失或 30 分钟无实质进展触发排查，恢复必须保留原总 epoch 和冻结配置。新的正式运行沿用同一记录协议，会自动纳入监控。
- 同一时刻最多一个续作进程，成功完成的事件去重，失败尝试按记录重试；文件锁防止重复检测器；异常中断留下未确认的工作进程时拒绝盲目重启。续作的 prompt、JSONL 输出和最终答复分别留存，进程返回零也不自动等于研究目标已经完成。
- **续作期间仍每 10 分钟巡检**，事件等待当前续作结束后串行处理；采集完成不再关闭检测器。`continuation_supervisor.py` 为每次续作留下独立退出回执，支持识别监控器重启前仍存活的任务。CLI 非零退出不会停止巡检：记录失败，事件仍存在时 1 小时后重试；若退出状态无法核实，继续巡检但不冒险重复启动。
- 续作使用现有 Codex 登录，使用工作区写权限和网络访问、无交互审批，不修改模型或全局配置。200 GB 峰值、最多 6 张空闲 GPU、现有 CUDA 12.8、仅 LIBERO、不暴露凭据等约束均写入续作指令。

本机需保持开机、联网，Codex 登录及安装路径可用。后台进程不具备重启电脑后的自动启动保证。发生 CLI/登录失败会留下明确状态，不称为已续作。

## 文件与控制

- 实现：`tools/watch_libero_acquisition.py`、`tools/inspect_formal_training.py`、`tools/continuation_supervisor.py`。8 项监控／supervisor 测试及 11 项训练检查器测试通过，覆盖持续巡检、活动续作串行、失败重试、重复防护、13/7 周期、完整断点、坏 SHA、PID 复用和校验缓存变化。
- 当前状态：`audit/libero_acquisition_watch.json`；包含检测器 PID、最近检查、下次检查时间、当前采集记录及后续执行日志路径。
- 检测日志：`audit/libero_acquisition_watch.log`。
- 后续任务：`audit/automatic_continuation_<UTC时间>.prompt.txt`、`.jsonl`、`.result.md`。
- 停止未来检查：在项目根运行 `touch TS_BPP/audit/libero_acquisition_watch.stop`。这不终止已经开始的训练或续作进程；其 PID 会记录在状态文件中。

## 能力依据和验证边界

当前 IDE 没有可调用的原生 Scheduled 管理工具。官方文档允许用 `codex exec` 构建计划执行脚本，本机 `codex exec --help` 与现有 ChatGPT 登录均已核验：[OpenAI 非交互模式](https://learn.chatgpt.com/docs/non-interactive-mode)、[计划任务的产品边界](https://learn.chatgpt.com/docs/automations?surface=app)。

`codex queue` 自检仅证明消息入队；本机没有对应的共享 daemon control socket，不能据此保证空闲后执行，因此实际续作使用独立的非交互会话，不把队列回执当作启动成功。来源会话 ID 仅作为追溯信息。

实测验证：四项检测器测试通过；真实 SSH 检查识别到续传进程和 6/495 个已完成文件；独立 `codex exec` 自检返回 `TS_BPP_AUTOMATION_READY` 且 exit code 为 0，见 `audit/automatic_continuation_smoke_v2_20260930.run.json`。首次自检未脱离调用者进程组，未产生完成回执；后续测试和正式后台进程均用独立会话启动，以 v2 为有效验证。

10 月 1 日新增真实续作自检：supervisor 启动现有 Codex，返回 **`TS_BPP_TRAINING_AUTOMATION_READY`，exit code 0**，[退出回执](../audit/training_continuation_selfcheck_20261001/exit.json)。自检未调用工具、未启动训练或定时器。正式启用前的[真实只读检查](../audit/project_watch_readonly_check_20261001.json)识别采集 481/495 与当前六卡正式训练。实际 epoch1 的配置身份计算也与保存值一致；终态校验目前以合成完整小文件测试，正式训练尚未跑完 13 epochs，不能声称已实际触发“训练完成”的评测续作。
