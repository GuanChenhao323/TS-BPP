# 正式评估入口与弱监督进展（2026-10-01）

本记录截至 10:15:51 UTC 的运行快照；后续以新运行回执为准。沿用两份方法／实验文档，主协议仍为原 BPP 的 20Hz 动作、每 20 步参考观测，即 1Hz；Combination 13、Chain 7 个完整 epoch，不设 `max_train_steps` 截断。没有将 5Hz 或 ±0.1 秒窗口写进冻结训练配置。

## 已完成的实际工作

- Combination 六个 rank 均完成 12/13 epoch，原进程仍在运行，最终 epoch 13 尚未发布。Chain 311 的独立时间合同覆盖 7,775 个 UID（6,220 train／1,555 val），1,804,291 个相邻 joint 对精确支持 +1；正式 7 epoch 配置仅 prepared。见 [最新运行检查](../audit/runtime_status_eval_prepare_20261001.json)、[Chain 准备](chain311_time_contract_preparation_20261001.md)。总存储快照为 158,548,066,052／200,000,000,000 字节。
- TEST 20 个任务的完整 1,000 条源 prompt 已冻结并完成只读低维时序检查：256,840 个相邻 joint 对全部精确 +1，时钟为 20Hz，无拒收 UID。分为 7 个实际保存来源；该检查没有读取 RGB/action 内容，不自动批准时间协议。见 [完整摘要](../audit/eval_prompt_time_20261001_v1_metadata/summary.json)。
- 新的独立 TEST consumer 保留训练 parser 对 TEST 的拒绝；只接受明确审阅、SHA 绑定的评估时间合同和完整源 prompt 池。正式入口按原始模型验证 loss 选 epoch，再加载该 epoch 保存的 EMA，严格核对 cfg／数据计划／normalizer，沿用原生 runner 的 10 个任务 × 50 初态。没有使用 TEST 指标选 checkpoint，也尚未产生本次 R1 成功率。
- 已固定 7 个 TEST 来源各 2 个 UID 的代表性回放计划：按 UID 的 SHA 排序取前二，不按回放结果替换；每条预定 6 个 anchor、每个至多 2 个真实动作。新工具只准备／执行诊断，不自动批准合同、不产出成功标签。[固定计划](../audit/eval_time_replay_plan_20261001.json) SHA 为 `070c12228eb79149710dfc4cf7d9f1ad55b2b6e310072b16e7071dfc80b896ef`；当时尚未执行 GPU 回放。
- 三条固定 TRAIN 炉灶示范已有两相机审阅图及连续尾段图，原始 RGB／本体数组的读取哈希与 canonical 回执一致。外部相机可见红色灶盘转变，腕部相机后段裁切；不能由此将所有模态设为可见或给任务成功标签。[尾段材料](../audit/weak_stove_three_demo_pilot_20261001/tail_review/report.json)。当前 r4／stride2 虽在两条示范漏掉最后一帧，但已有窗口覆盖可见转变，因此没有据此修改 extractor 或归因模型性能。
- 修复真实代码问题：`min_visibility=0` 原先会让未知的零可见性窗口进入配对，产生 confidence=0 的对应并移出 unknown。现在零可见性独立排除，数值下溢的零置信也保持 unknown；不改变默认阈值，不授予任何真实特征包新的审核资格。

## 文件与验证

主要新增：`implementation/tsbpp/causal_eval_replay.py`、`tools/evaluate_formal_bpp.py`、`tools/audit_eval_prompt_time.py`、`tools/run_eval_time_replay.py` 及各自测试。局部修改：`implementation/tsbpp/canonical_libero_runner.py` 增加互斥的 eval-only 合同参数；`implementation/tsbpp/weak_alignment.py` 修复 unknown 资格。原生 BPP、冻结训练 source/config、已有数据与 checkpoint 未因这些改动而改变。

[85 项 CPU 联合检查](../audit/eval_and_weak_protocol_validation_20261001.json)全部通过：包含 TEST／TRAIN 隔离、HDF5 合同、runner 接口、正式选模完整性、弱对齐与特征前端；命令、环境、输入范围、源码 SHA 和日志均已记录。这是合成／CPU 接口验证，不是实际 TEST rollout 或监督质量结果。相关 17 个源文件／测试／回执已 [校验同步](../audit/code_sync_eval_weak_protocol_20261001.json)到远端主开发目录，未改正在运行的 `run_sources`。

## 下一执行顺序与仍未完成的科学证据

确认 Combination 全 rank 完成 13 epoch、进程退出和最终 fullstate 哈希后，由单一会话安排 TEST 代表性回放。先审阅所有来源结果和原转换代码，明确宏观 post-action 前提及 RGB／控制器恢复限制，再发布 eval-only 合同；随后严格加载验证选模 checkpoint，完成原生评估。Chain 六卡训练须与评估排程协调，任何时刻最多六张物理卡；原检测器保留，自动续作不得重复启动。

原 BPP 转换器的实际顺序是 `env.step(action)` 后追加 obs，而 states/actions 使用相同 `valid_index`；上游 LIBERO 转换器也采用该顺序。原 BPP 配置直接标注 `prompt_chunk_n_actions: 20`。这些代码支持协议解释，但不能从保存路径推断所有历史文件都由当前 commit 生成，也不能据 joint +1 就宣称逐帧 RGB 精确。

W 的真实特征当前仍无可用的 visibility／success 审阅回执；三个尺度不是三个独立 realization。需建立有来源的审核接口、观测候选、独立质量参照，并完成文档 E5 的至少 30 任务／每类 100 个有向窗口对质量检查。模型辅助观察不能冒充人工 GT，也不能将独立仿真参照偷换为 W 训练标签。完整 TS workspace／在线 runner、可靠恢复轨迹与正式 TS 训练效果仍待验证，不能用上述通过项代替。

官方源码依据：[BPP 采样配置](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/libero_defaults.yaml)、[BPP 转换器](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/create_dataset.py)。

## 10:30 UTC 后的新增实际证据

Combination 已通过全 13 epoch、全部进程退出和最终 fullstate／latest 哈希检查，见 [启动前只读验收](../audit/eval_time_replay_20261001_v1.guard.json)。固定 14 UID 回放随后在确认空闲的物理 GPU 1 启动；它是时间诊断，没有策略训练或成功率评估。第一次 guard 在使用 GPU 前因远端缺少 `inspect_formal_training.py` 失败，补同步准确版本后重试；[依赖核对](../audit/eval_time_replay_20261001_v1.dependency_sync.json)与原失败回执均保留。

新增 `tools/publish_eval_time_contract.py` 及测试，要求完整原始审计、全部固定回放和显式书面来源审阅，不能由诊断退出码自动批准。生成纯时间数组后，consumer 必须验收全部 1,000 UID 和 20 个 canonical 的完整 SHA 才发布；[45 项 CPU 测试](../audit/publish_eval_time_contract_tests_20261001T102846Z.log)通过。此处尚未记录真实合同发布成功。

三条炉灶示范的同一 CPU 特征协议现已真实完成，36／41／40 个窗口，共 117 个；125.07 秒、RSS 1.99 GB、4 CPU 线程，CUDA 未初始化。18 个读取数组及输出 SHA 均核对；[验收](../audit/weak_stove_three_demo_features_cpu_20261001/verification.json)。没有匹配或赋予训练标签，success 仍为空、visibility 仍 unknown。

另修复 `structured_supervision.py` 的稀疏状态配对：1s 与 2s 所选观测的时间包围区间，原先会让没有真实观测的 `[1.4,1.6]` 状态得到 locator 权重。现在在单调匹配前加入必要条件——对应 W 状态窗必须包含至少一个 gate-positive 的实际所选观测；失败保持整行 unknown，不改前向节点、阈值或边界 logits。只改该文件及测试，58 项相关 CPU 检查通过，见 [准确命令／SHA／验证边界](../audit/nearest_observation_mapping_fix_20261001.json)。无内部预测边界时，实际 boundary head 仍可由完整 action 轴的 BCE 获得梯度，不能把随机初始化零内部边界误称为梯度死路。

公平性仍须单独落实：原生 1Hz chunker 不保证读取真实末帧，而 TS 独立终态会增加一帧。后续归因模块收益时需共同 endpoint 输入对照；不能仅因两者都叫 1Hz 就宣称可见输入相同。本轮没有改变已完成的原生 prompt 基线或正式实验协议。

## 11:23 UTC：真实数据批次与两项未改善结果

采样仍遵循原 BPP 的 `libero_defaults.yaml:14`：20Hz 动作，20 步一组参考观测，即 1Hz。原 ±0.1 秒是工程窗口选择，并非方案硬约束；不能为配合该窗口擅自扩大模型输入。正式 Combination 13 / Chain 7 epochs 不变。

本轮新增／修改的主要文件与实际检查如下；各组测试包含重叠依赖，不相加为独立测试总数。

| 改动 | 目的与实际验证 |
|---|---|
| `implementation/tsbpp/canonical_joint_batch.py`；新增 `implementation/tests/test_canonical_joint_batch.py` | 真实 canonical → 同任务不同示范、共享完整 prompt、连续 U=4、因果历史及 H=16 动作目标。[51 项相关 CPU 测试](../audit/canonical_joint_batch_tests_20261001T110834Z.json)通过，含 10 项新增；[真实 batch](../audit/canonical_joint_batch_cpu_20261001_v1/report.json)用 demo_33 作 prompt、14/35 作 query，128 个有效 BC target，24.04 秒、RSS 1.51GB、无 CUDA／模型／训练。质量与 W 均保持 unknown，`formal_ready=false`。 |
| `tools/extract_weak_window_features.py` 及其测试 | 保留默认 CLS，增加真实 pretrained patch 的 4×4 区域描述；15 项 CPU 测试及三条固定 TRAIN 的 117 窗口实提取通过。[同口径比较](weak_stove_patchgrid_descriptor_diagnostic_20261001.md)没有一致改善，不能宣称局部特征已提高对应质量，更不生成 W 标签。 |
| `tools/collect_libero_recovery.py` 及其测试 | 保留旧协议；新增显式掉落后一次重抓协议、原生调用参数／返回日志，并避免原生 place 已返回 False 后额外开爪。28 项 CPU 测试通过。[固定 trial004](../audit/recovery_transport_drop_trial_20261001T110620Z/launch_result.json)实际记录初始抓稳、运输掉落、一次重抓返回失败；48.44 秒、新增 18.91MB、GPU2 已释放。不是成功恢复数据；没有重置、重试选择或注册训练标签。 |
| `tools/evaluate_formal_bpp.py` | 修复私有 LIBERO 配置的 datasets 层级及其初始化顺序；6 项已有单测、真实 CPU 入口通过，固定验证选模权重的正式 500 次评测正在结束。未改原生 runner、冻结模型或 normalizer。 |

TEST 时间合同已真实发布，14/14 回放与 1,000 UID 验证完成，见[合同](../audit/eval_time_contract_20261001_v1/manifest.json)和[书面来源审阅](libero_test_macro_time_review_20261001.md)。几何图像时间关系的限制仍保留。

当前 a′ 的 `prompt_tokenizer → selection → prompt_structure` 实际调用了固定官方 VGGT Block、Attention、MLP、LayerScale；M5.4 明确不实例化完整几何网络或加载其权重。离线 patch 描述诊断不属于这个 a′ 神经网络，不能混称。b′ 的历史编码、Locator／Verifier、belief 与 stage lookup 已有实现；可信监督、正式 joint workspace／在线 LIBERO runner、实际全模型反传及最长 prompt 显存仍需完成，当前 `L_inv=0`。见[逐来源说明](vggt_source_alignment_20261001.md)及[联合模块](structured_modules_20261001.md)。

弱监督下一步应实现有来源的候选资格和独立 E5 质量核查，而不是继续堆叠描述子并从训练 loss 猜标签正确。官方论文确有作者对成功示范生成的声明；这支持明确注明的来源前提，不等于逐 UID 成功验证或局部完成标签，见[证据范围](weak_release_success_evidence_20261001.md)。
