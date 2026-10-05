# 基线训练期间：TS-BPP 联合模块实现

## 本次代码范围

按照两份方法／实验文档的 M7–M11、M14 补齐可调用的模型和数据接口。代码位于 `implementation/tsbpp`；没有修改正在运行的冻结基线、训练 epoch、原数据或检查点。

| 文件 | 实现内容 |
|---|---|
| `causal_history.py`（新增） | 显式观测／执行完成时钟、R1/T+1 原始索引、同 episode 连续 U=4、真实 reset 截断；复用原 BPP HDF5 图像与旋转／动作预处理。 |
| `structured_batching.py`（新增） | 将逐 episode 历史组装为真实连续批次；独立接收完整原生 action chunks 及其来源索引，核查时钟、UID、padding 和 reset 边界。 |
| `history_features.py`（新增） | 复用同一个 current visual encoder；历史相机／本体／已执行动作的模态标识；动作与观测各自保留真实时间；无效数据不进入视觉／投影。 |
| `structured_supervision.py`（新增） | 可信观察弱标签按时间窗口单调一对一映射至预测节点；不按 GT stage 下标取值；未匹配／歧义为 unknown；标签与实际 query 时间窗口严格绑定。 |
| `structured_runtime.py`（新增） | 复用既有 BeliefUpdater 的逐环境状态、attempt、证据去重、两次确认和回定位；保留训练可微 prior，actor beta 默认 detach。 |
| `structured_obs_encoder.py`（修改） | 将 history scoring 与原生 current/lookup conditioning 分开；运行时更新 belief 后只做一次 lookup，不重复 fusion。原 forward 接口保留；新增只读 encoding 解析。 |
| `structured_training.py`（新增） | 原生 UNet/scheduler 下的 U=4 联合损失、完整 action mask、按实际有效监督权重跨步汇总、真实 attempt 参考帧、原生参数分组与 EMA/state_dict 接入。 |
| `structured_factory.py`（新增） | 从已实例化的原 BPP encoder 构造新模块，保留同一个视觉网络、decoder、位置参数和 attention sinks。 |
| `structured_inference.py`（新增） | 原生 diffusion 在线调用入口，复用相同 scoring/runtime/lookup；只为 active rows 采样动作，停止行通过状态和行索引明确返回。 |

新增对应的 `test_causal_history.py`、`test_structured_batching.py`、`test_structured_supervision.py`、`test_structured_runtime.py`、`test_structured_training.py`、`test_structured_inference.py`。具体 SHA、命令、环境及检查结果见 [validation 审计](../audit/structured_modules_validation_20261001.json)；源码位置和远端校验见 [同步审计](../audit/code_sync_structured_modules_20261001.json)。

## 接入约定

1. 原 BPP 的当前两帧观测、动作表示、normalizer、UNet、scheduler、optimizer 和 EMA 语义保留。数据 reader 负责原始图像预处理和 7→10 维动作旋转表示转换；policy 只做一次数值归一化。当前冻结基线 action rep 为 `delta`。
2. `build_causal_unroll` 接受经过核验的源时钟与映射；`read_native_history` 只读允许的 train/val episode。`query_action` 可选输出仅有单步，禁止重复成完整监督 chunk。
3. `collate_causal_unroll` 独立接收完整原生 query action chunks、逐动作源索引和有效性；不推测质量、成功或 stage。
4. 原始批次补入明确的 `prompt`、`prompt_uid`、`model_version`、`observation_quality[U,B]`、`history_sufficient[U,B]`。`JointStructuredDiffusionPolicy.compute_loss` 在模型 forward 内编码一次共享 prompt，逐决策点编码真实历史，再执行 U=4 模型自身状态更新。quality/sufficiency 来自在线观察检查，不能用 simulator success 或真实 stage 代替。
5. `TrustedWindowSupervision` 只进 loss。必须提供获准 sidecar/source/time-audit 标识及实际 query 时间窗口；没有可信监督时相应权重为零，并记录有效覆盖率。改变标签不能改变预测边界或 actor beta。
6. 扩散保持原实现：输入噪声为 `epsilon + input_pertub * epsilon_prime`，epsilon prediction 的监督仍为原 epsilon；默认扰动没有删去。动作 loss 跳过空有效集，并报告 declared、runtime-blocked 和实际参与的 action 数。
7. 可选 `invariance_loss` 复用同 query、噪声和 timestep，零权重行在 UNet 前过滤；主批次接口尚不自动构造兼容 prompt 配对，报告 `no_reviewed_pair_supplied`，不伪称该项已启用。
8. 运行时参考帧来自预测 attempt 的真实当前观测。超出近期窗口时仍以真实负时间偏移输入 evidence encoder，不伪造重新执行或 GT 完成事件。

## 验证范围与尚待完成项

本次检查使用既有本地 `.conda/envs/bpp-cu128/bin/python`，CPU 上真实 native timm/decoder/UNet/scheduler 小尺寸随机模型，以及临时合成 HDF5。测试覆盖原生扩散数值对照、CPU bf16、padding NaN 梯度、未来输入隔离、标签不进入 forward、跨步梯度、原生 optimizer 参数唯一性及 EMA/strict checkpoint 往返。没有安装包、下载模型、使用 GPU 或运行缩短 epoch 训练。

最终运行新模块及相邻原实现 **147 项相关检查，147 通过、0 失败、0 跳过**，耗时 5.15 秒；Python 3.10、PyTorch 2.8.0+cu128，实际测试 device=CPU、2 线程。在线采样在相同条件和随机数下与原生实现逐位一致；训练与在线的 U=4 离散状态／belief／actor beta 一致，conditioning 使用 `rtol=1e-5, atol=1e-7` 检查。完整命令可直接从 validation 审计复制，详细输出见 [测试日志](../audit/structured_modules_validation_20261001.log)。

在线调用方必须在 prompt 编码内容、normalizer 或 token budget 变化时 reset 对应运行状态。当前 UID／模型版本／mask 检查不等于内容指纹校验；正式评测应在同一 episode 内保持这些输入不变。

这完成的是可调用、经过工程测试的联合模块，不是新方法成绩。正式 TS-BPP 仍需：将全任务采样接至当前正式 workspace；生成并审核有覆盖率证据的真实 W 弱监督；在允许的开发数据上校准质量／拒识阈值；接入实际 LIBERO runner 并核验恢复闭环。现有负面恢复记录不会被改写成成功。

正式 Combination 13 epoch、Chain 7 epoch、`max_train_steps=null` 的要求保持。当前基线继续从独立冻结源运行；后续 TS 正式实验也必须遵守相同完整训练轮数。
