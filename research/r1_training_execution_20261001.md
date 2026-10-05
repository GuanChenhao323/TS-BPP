# 原 BPP 共同数据协议：真实训练、保存重载与执行

2026-10-01 已完成一次端到端工程运行：完整原 BPP 模型、20 次优化更新、2 个验证批次、EMA 模型保存与严格重载、重载后一次训练任务短仿真。**这不是正式训练成绩，也不是 TS-BPP 训练。**

## 实际输入与执行

- 原 BPP 模型／训练器直接复用；随机初始化策略和原配置的通用视觉预训练，不使用作者 LIBERO-Gen 策略检查点初始化。
- 固定 5 个工程任务，每任务 2 个 train UID＋原固定 5 个 val UID：10 train、25 val。训练有 1,916 对、验证有 4,970 对观测／动作。正式范围仍是 475 个训练任务，这五个任务不代替正式数据池。
- 时间合同 `causal_train10_val25_20261001/manifest.json` SHA256：`4963b972d422b6c8d738320c3c079915a4f95f0ed13693339a8b4cf1b151261b`。仅明确审阅的 UID 可使用；其他 UID 不自动移位。
- R1 虚拟索引 v：读 `obs[v]` 与 `action[v+1]`，物理 T 不改、训练长度 T−1；真实 `obs[T−1]` 独立可读，无伪造动作或成功标签。当前原生 prompt chunking 没有额外加入这个末观测，新方法输入匹配对照仍须统一处理。
- train/query 与 prompt 属于同任务的不同 episode UID；共享完整 prompt 的 batch 维为 1。归一化只拟合选定 train。没有复制 RGB 或建立额外 replay cache。
- 使用前 GPU 0 为无 C/G 进程、0% 利用率、4 MiB 驱动基线。单卡、batch 8、bf16、原完整 768 维编码器／attention sinks／FiLM UNet、原 AdamW 和 EMA。为短工程运行显式使用常数 LR `5e-5`，不冒充正式 cosine 调度。

输入、实际命令、环境和源文件摘要见 [启动记录](../audit/r1_native_training_smoke_v1_20261001.launch.json)、[选择记录](../audit/r1_native_training_smoke_v1_20261001.selection.json)、[完整配置](../audit/r1_native_training_smoke_v1_20261001.resolved_config.yaml)。

远端 Python：`/data/guanchenhao/envs/bpp-cu128/bin/python`；代码 `/home/guanchenhao/TS_BPP` 和 `/home/guanchenhao/BPP`。数据／输出根目录 `/data/guanchenhao/ts_bpp`。新运行目录：`runs/r1_native_training_smoke_v1_20261001`。

## 观察结果

| 检查 | 实测 |
|---|---|
| 优化更新 | 20 次；已建立状态的 optimizer 参数步数均为 20 |
| 权重变化 | 582 个可训练参数张量的完整 SHA256 改变，前后摘要逐项保存 |
| train loss 首／末 batch | 1.114564 / 0.994415；不同 batch 的短运行诊断，不是收敛或成功率证据 |
| validation | 2 batch，平均扩散 loss 0.979772 |
| 原生训练、验证、保存流程 | 42.951 秒，含训练器设置及等待检查点写完，不是纯 GPU 吞吐时间 |
| PyTorch 训练显存峰值 allocated | 14,821,990,400 B；只适用于本次 batch 8，不据此批准两个完整训练进程同卡 |
| checkpoint | 6,913,800,526 B；SHA256 `2d13e65d00e1a9d7753a5c1aea3e49588520b33edc075e62809abaa9052c5e68` |
| 模型重载 | strict=True，missing/unexpected 均空；保留 native EMA 推理权重与训练划分 |
| 重载后仿真 | 训练任务 `turn_on_the_stove`、1 个官方初态、48 控制步＋12 原生开夹爪 settling；正常结束、原生 success=0 |
| 进程 | PID 396408 已退出，随后检查 GPU 0 无训练占用 |

[完整结果](../audit/r1_native_training_smoke_v1_20261001.json)、[逐 batch loss](../audit/r1_native_training_smoke_v1_20261001.losses.jsonl)、[原始日志](../audit/r1_native_training_smoke_v1_20261001.stdout.log)。0/1 的短仿真没有省略；只验证训练后模型能进入原生执行流程，不作为任务性能估计。

**完整断点续训尚未实现。** 原生保存的是模型与 optimizer 等属性，但其训练循环没有恢复 scheduler、EMA 训练态及 RNG 的完整路径；配置中的 `logging.resume` 属于日志设置。这里的严格模型重载不等于训练轨迹可连续恢复。正式长训练前需补齐方法文档 M11.8/M16 的恢复契约，并比较保存前后固定输入输出／续训状态。[Accelerate 官方状态保存说明](https://huggingface.co/docs/accelerate/en/usage_guides/checkpoint)

## 改动与验证

- `implementation/tsbpp/causal_replay.py`、`hdf5_replay.py`、`canonical_libero_dataset.py`：显式 R0/R1、固定 bundle 摘要、角色隔离、虚拟索引与独立末观测。
- `implementation/tsbpp/canonical_libero_runner.py`：向原生 runner 传入同一 R1 prompt 视图，默认 R0 保持原约定；未实现的 R1 goal-image 路径明确拒绝。
- `tools/train_bpp_shared.py` 与测试：复用原训练循环，核查真实权重变化、checkpoint、模型重载和短执行。
- [源码同步记录](../audit/r1_training_source_sync_20261001.json) 包含实际上传哈希；没有改动上游 BPP 模型或训练器。
- 当次整体检查 **125 项 implementation、97 项 tools 通过**：[实现日志](../audit/implementation_r1_training_ready_20261001.log)、[工具日志](../audit/tools_r1_training_ready_20261001.log)。这包括数学／合成检查；真实 GPU 证据以以上运行报告为准。

弱标签候选匹配已另行实现并做数学检验，见 [说明](weak_alignment_core_20261001.md)。它没有产生经过验收的 completion 标签；真实 30-task 质量评估、纠正数据、TS-BPP 联合训练与在线恢复仍是后续工作，不能用本次 BPP 工程结果替代。
