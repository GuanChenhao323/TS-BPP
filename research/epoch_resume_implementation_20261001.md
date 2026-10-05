# 原 BPP 的完整 epoch 边界续训

2026-10-01：已给原训练循环增加可选状态扩展接口，并以真实原生循环验证单进程及双进程 CPU 的保存／续训一致性。用户随后明确正式 epoch 不得减少；尚未启动的 2 epoch GPU 比较已取消，入口已移除并作为未执行源码归档。后续 GPU 状态检查应随原完整训练计划执行，不能以短程训练评价效果。

## 改动

- `BPP/behavior_prompting/train_network/workspace/train_policy_workspace.py`：20 行新增、1 行修改。增加资源就绪和 epoch 结束的默认空扩展接口；循环从实际恢复的 epoch 开始。原数据、前向、优化更新、验证及 rollout 逻辑保持。
- `implementation/tsbpp/epoch_resume.py`：复用 Accelerate 保存 raw model、AdamW、scheduler、GradScaler；注册 EMA 和训练计数／top-k 选择状态。额外显式保存各 rank 的 Python、NumPy、CPU/CUDA RNG 及累积步数，恢复错误不被静默忽略。
- `implementation/tsbpp/resumable_workspace.py`：把上述接口与既有跨示范配对 workspace 组合，不复制原 600 多行训练循环。
- `implementation/tests/test_epoch_resume.py`：使用随机数据、dropout、AdamW、cosine、EMA、validation 和 top-k 的真实原循环比较连续与重启训练。
- 原 `tools/check_native_epoch_resume.py`：未执行 GPU 训练，已撤销；源码仅存 `audit/retired_unlaunched_native_epoch_resume_probe_20261001.py`，不作为后续可启动训练入口。[取消记录](../audit/full_epoch_requirement_20261001.json)

推理检查点保持原 `cfg/state_dicts.model/pickles` 格式及 EMA 权重，不重复保存 optimizer。续训 bundle 保存的是已恢复为 raw 参数的模型，附完整训练状态；两者不可混用。

目录以新临时 attempt 写入，完整 SHA／大小核验后才发布成 `epoch_NNNNNN`。失败的 `.incomplete-*` 不能恢复、不能冒充成功；下一次保存使用独立 attempt，旧失败目录保留。恢复前先验证配置、数据证据标识、世界大小及全部文件，错误请求不会改写 normalizer/checkpoint；禁止从已有更新完整状态之前的旧 epoch 续作覆盖历史。

## 已有实际证据

- 单进程原生循环：连续 3 epoch 对比 epoch 1 后重建 workspace／续训，12 次 optimizer 更新；训练与验证 loss、raw 参数、optimizer、scheduler、EMA **逐位一致**。
- 另用两个 DataLoader worker 重复上述对照，loss、raw 参数与 optimizer 逐位一致。
- 5 项聚焦检查通过，包含坏 checkpoint、未发布目录、保存中断遗留目录、错误 stop epoch 与文件保护。[日志](../audit/epoch_resume_cpu_workers_20261001.log)
- 两个独立 CPU Gloo rank，由三个分别启动的 `torchrun` 作业执行连续／中断／续训。两 rank 的参数、optimizer、loss、计数及后续 RNG 取样全部一致；scheduler、EMA 也一致。[完整比较](../audit/epoch_resume_ddp_v3_20261001/comparison.json)、[实际命令](../audit/epoch_resume_ddp_v3_20261001/execution.json)
- 双进程首次恢复暴露 `map_location='on_device'` 生成 CPU `cpu:0` storage tag 的真实错误，现改为 CPU 加载，optimizer 根据参数设备恢复状态。当前 Accelerate 实际注册原模型，能够处理原 BPP 的额外训练划分字段；没有加入不必要的模型加载 hook。

上游原文件 SHA `a307d5796c5912760dd1f1c42b3f55a1d6142a2c19e16abf4201ccc8d704de50`；扩展后 SHA `a876d9074a218a37408f5d9812ab2abd53aad4d50747c2f763c2af7ee0ecddf9`。源码同步记录见 [receipt](../audit/epoch_resume_source_sync_20261001.json)。BPP 中原先的 environment.yml、Draw 源码等工作区改动没有触碰。

## 范围

恢复点是完整 epoch 结束，包括验证与 EMA 恢复之后；epoch 中途终止会从上个完整点重训该 epoch。当前要求 accumulation=1、每 epoch 重建 worker，以及普通单进程／DDP；FSDP 和 epoch 内采样器恢复尚未实现。R1 实际数据的身份由明确选择／manifest／时间证据 SHA 及 loader 的 stat 校验约束，不能只用自由文本 protocol 宣称任意数据源都已验证。

完整 CUDA 模型、正式训练配置以及未来 TS-BPP 新模块仍需分别验收。单进程 CPU 与双进程 CPU 检查不能代替 CUDA/NCCL 或科研性能结果。

实现依据为已安装 Accelerate 的 `accelerator.py` / `checkpointing.py` 与[官方状态恢复说明](https://huggingface.co/docs/accelerate/en/usage_guides/checkpoint)，不是把日志参数 `logging.resume` 当成训练恢复。
