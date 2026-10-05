# TS-BPP 数据与时间契约源码审计

审阅日期：2026-09-30。范围：E2–E5、M13，以及本地 BPP 的数据生成、转换、采样和 prompt 分块执行链。

2026-10-01 补正：本次初稿遗漏了 Gen generator 实际导入的 `behavior_prompting/train_network/scripts/libero/create_dataset.py`，它与下面 deps/LIBERO 的同名脚本是不同文件。BPP 版本同样 step 后保存观测，但另外保存 seed/abs_actions、有不同的 playback 断言与可绕过的末步检查。后续真实 **5 个 train 任务 × 2 demo** 的 RGB/action 回放、来源差异和保守索引契约见 [新增核验报告](libero_rgb_action_time_contract_20261001.md)；不要将本初稿的“尚未实测”状态当作后续结果。

**当前实验主线仅 LIBERO 机械臂。** 用户已说明原 `bpp_datasets` 被删除，并要求停止 Draw 数据工作。本文件保留 Draw 的源码对照，供解释既有资产；不要求下载、恢复、生成或训练 Draw。通用审计工具仍支持 Zarr，因 LIBERO 的 replay cache 也使用这种格式。

这是源码审计和合成 fixture 验证，**不是对现存 LIBERO 发布数据的完成审计**。没有运行真实数据回放，没有验证远端数据内容，没有建立新训练 split，没有生成效果标签。历史运行记录不能代替当前文件存在性。

## 1. 证据范围与版本

- 本地 BPP HEAD：`ec29e62dde999ac3423df7d99a773c1dd28b480e`。
- 审阅时已有本地修改：`environment.yml` 切换 CUDA/PyTorch 版本；Draw procedural generator 删除不受支持的两个 speed kwargs。本文涉及的 LIBERO converter、dataset、sampler、chunker 未由本次工作修改。
- 契约依据：[实验执行文档](../TS_BPP_Experiment_Execution_Playbook.md) E2、E3、E4、E5；[方法文档](../TS_BPP_Method_Theory_Implementation.md) M13。
- 文件存在、shape、抽样有限值只能证实结构事实；不能证实动作语义、图像真实时间、成功或弱标签质量。

## 2. LIBERO：两条真实保存路径必须分别核验

### 原始转换器

源码：[deps/LIBERO/scripts/create_dataset.py](../../BPP/deps/LIBERO/scripts/create_dataset.py)。

| 源码位置 | 可以证实的行为 | 对 TS-BPP 的含义 |
|---|---|---|
| 123、144–155 行 | `cap_index=5`；从原始 `states[0]` 恢复仿真 | 不能把发布数组第 0 项直接当原采集第 0 tick |
| 175–195 行 | 先 `env.step(action)`，再跳过前五项，记录 `valid_index` | 保存的观测来自该次 action 执行之后 |
| 197–221 行 | 本体、RGB、可选 depth 从 step 返回的 `obs` 收集 | RGB 与 proprio 在此路径均为 post-action 来源 |
| 225–231 行 | `states/actions` 按同一 `valid_index` 取；rewards/dones 重建为仅末步 1 | state、action、obs 的同数组索引不自动代表同物理时刻；末步 1 不是效果完成真值 |
| 252–267 行 | depth 仅在启用选项时保存；另存 model XML、init_state 等 attrs | 字段是否存在必须查实际文件；这些不自动成为部署输入 |

若原 `states[j]` 是执行 `actions[j]` 前的状态、且重放一致，则该路径保存的第 `k` 项可能满足：`action[k]=原 action[k+5]`、`state[k]=原 state[k+5]`、`obs[k]=执行该 action 后的观测`。这是**有前提的源码推导**，不是对所有发布 HDF5 的实测结论。converter 自己只打印 state playback deviation，并没有强制回放完全一致（179–187 行）。

### BPP 提供的再生成器

源码：[regenerate_libero_dataset.py](../../BPP/behavior_prompting/train_network/scripts/libero/regenerate_libero_dataset.py)。

- 137–144 行：恢复初态后执行 10 个 dummy actions，让环境稳定。
- 156–190 行：先记录 action、当前 proprio/RGB，再执行该 action。因此这一保存路径的观测顺序与上面的 converter 不同。
- 159–166 行：第一项 state 特意复制原始 `orig_states[0]`；第一项 obs 来自稳定阶段之后。第一帧的 state/obs 对齐还需单独验证，不能仅凭“pre-action”就宣告全部对齐。
- 192–224 行：默认仅保存最终 `done` 的回放，也能 `--retain-failed`；保存的 rewards/dones 仍总是末步 1。真正的 `success=bool(done)` 在独立 `metainfo_episodes` 中，不能只读 HDF5 的末端 1。
- 93–95 行会以 `w` 打开输出 HDF5。本轮审计不会调用该脚本。

**执行决定：**先为具体数据记录原始发布 revision、转换/再生成路径及缓存来源。未经该数据的回放证据，不统一移一帧，也不只修正 ours 的数据来比较原生 BPP。

## 3. LIBERO loader → sampler → prompt 的时间含义

源码：[libero_replay_image_dataset.py](../../BPP/behavior_prompting/train_network/dataset/libero_replay_image_dataset.py)、[sampler.py](../../BPP/behavior_prompting/train_network/common/sampler.py)、[prompt_util.py](../../BPP/behavior_prompting/train_network/utils/prompt_util.py)。

1. HDF5 转 replay 的 `_convert_robomimic_to_replay` 在 dataset 407–445 行按文件/demo 拼接，使用 action 长度建立 episode 边界；517–534 行拼接同索引低维量，将 action 和 `ee_ori` 的 axis-angle 转为 rotation-6D，**没有修正 pre/post-action 偏移**。原 raw action 通常 7 维，网络 action 为位置 3 + 旋转 6 + gripper 1 = 10 维，实际 shape 必须由审计确认。
2. dataset 39–50、283–287 行把存档 RGB 从 THWC 转 TCHW、除 255、垂直翻转，再双线性 resize 到 224。动作/状态回放图像比较必须复用相同图像约定。没有证据支持给 Draw 套用同一个翻转规则。
3. sampler 640–715 行取观测截至 `current_data_idx`，动作从相同 `current_data_idx` 开始；短观测历史在 703–706 行重复首帧。**索引不超过 current 不等于物理因果正确**：若这个观测来自 action 后，则新 Verifier 仍可能看到了当前待监督 action 的后果。
4. sampler 859–898、926–976 行读完整 prompt 的动作，按 `prompt_chunk_n_actions` 抽取各 chunk 起点观测，再调用 `PromptActionChunker`。LIBERO 默认每块 20 个原动作（配置 `task/libero_defaults.yaml:14`），但“20 步=1 秒”必须与真实采样/控制频率吻合；不是数组天生携带的 timestamp。
5. chunker 66–110 行按配置裁切或补尾部 action；不足一个 chunk 有补零分支。`pad_end_prompt_actions=zeros` 是格式处理，补零 action 不是成功完成证据。新增 sidecar 必须保存真实 source index 和有效 mask。
6. sampler 523–541 行在同 task 的允许 segment 中选择 prompt，排除 error-correction segment，**未排除 query 自己所属 episode**。E4 所要求的 query/prompt 不同源 UID，需在研究 R1 的配对逻辑中显式保证；不能声称原生 R0 已满足。保留 R0 口径，另记录 R1 改动。
7. 原生 sampler 输出 task/episode 等 metadata，不是 M13 的完整时间 sidecar。新增 `obs_source_index`、`act_source_index`、`history_end_index` 仍需实现和验证。

ReplayBuffer 中 `task_names` 的长度是 **task segment 条目数**，不是去重任务数，也不一定等于 demo 数。`add_episode` 会对每个 task segment 追加一条（[replay_buffer.py](../../BPP/behavior_prompting/common/replay_buffer.py) 815–833 行）。审计工具分别报告唯一名称、segment 数与映射到不同 episode 的 demo 数。

## 4. 中间监督与恢复经验缺口

| 所需能力/标签 | 源码或结构能提供什么 | 尚缺的事实 |
|---|---|---|
| Boundary / Locator | 同 task 的多条示范、图像、本体、动作和 episode 边界 | 哪些可见状态对应同一要求、可信边界窗口、歧义及 visibility mask |
| Verifier 正负标签 | 成功示范中的前后可见变化；若存在独立重试记录，可定位候选窗口 | 不能用时间百分比、gripper close、动作相似或末步 done=1 直接标完成 |
| 恢复动作学习 | 原生代码支持 `is_episode_error_correction` / `is_task_error_correction` | 标志存在不证明这些 LIBERO 数据含失败→纠正→成功连续过程；需实际 counts 和回放 |
| 多 realization / 路径替代 | 多 demo 可以比较速度、路径、本体变化 | demo 数量不等于策略多样性；更不证明少任务下能够生成有效替代路径 |
| RGB-D | converter 支持可选 depth | 实際发布文件是否有 depth、物理单位/相机标定、输入公平性仍待核验；本轮不生成 depth |
| 单示范新任务泛化 | 原 LIBERO 已有历史原生基线 | 原 LIBERO 全 130 任务训练后的测试初态成绩不能当未见任务泛化证据 |

M13 的 `boundary_target/weight`、`state_alignment`、`completion_target/weight`、`attempt_id`、`retry_marker`、`valid_imitation_action`、`manual_reset_mask`、`visible_evidence_mask` 等是 **NEW-SPEC**。审计工具列其是否出现在所检查文件，缺失不等于其他目录不存在 sidecar；存在也不等于可信。

W 主线应先在训练域内部构建有限的 before/change/after 候选与允许跳过的单调配对，保留配对置信度与 unknown，再用独立参考集评价 precision/coverage。P 标签与 O 推理仅按会话确认的独立口径记录，不用 privileged state 悄悄填 W 标签缺口。不能把“未找到字段”改写为模型已经解决对应问题。

减少对任务多样性依赖是待检验的科研主张。后续应固定总示范数/训练预算、任务数量及同任务 realization 数，分开控制这些变量；三个文件的只读审计只服务工程接口，不能据此证明低任务多样性优势，也不据此自动扩充任务或下载数据。

## 5. 有界审计工具与验证

工具：[dataset_audit.py](../tools/dataset_audit.py)。接受明确的 `.h5/.hdf5` 文件或已解压 `.zarr` v2 目录，不递归猜测数据根目录，不下载/安装/解压。源以只读模式打开。Zarr 扫描到 `.zarray` 目录即停止，跳过 RGB/depth payload，避免枚举整棵图像 chunk 树或要求图像 codec。

输出一个 `tsbpp-dataset-audit-1` JSON，独占创建，拒绝覆盖已有报告或写入输入 Zarr。内容包括绝对路径、开始/结束 UTC、源 mtime、环境版本、脚本 hash、数组 shape/dtype/chunks、有限属性预览、episode/task 统计、少量低维 first/middle/last 抽样、reward/done 末值、depth/时间/sidecar 字段。`metadata_inventory_sha256` **不是数据内容 hash**，不应用于去重删除。

默认每个低维数组最多抽 3 行、每行最多 4,096 元素；超过 16 MiB 的 storage chunk 跳过抽样；小型 episode/task 元数据最多 200,000 项且固定宽度估计不超过 32 MiB。对字符串/对象元数据，这个字节估计不包括变长内容和压缩解码开销。大图、高 rank 数组和完整数值统计不读取；缺失依赖/路径和结构错误写入报告，退出码为 2。退出 0 仅表示这些有界结构检查通过。

命令模板（路径必须先确定，输出用新的独立审计目录）：

```bash
/data/guanchenhao/envs/bpp-cu128/bin/python \
  /home/guanchenhao/TS_BPP/tools/dataset_audit.py \
  /data/guanchenhao/EXISTING_DATA/actual_task_demo.hdf5 \
  --out /data/guanchenhao/ts_bpp_audits/NEW_RUN/dataset_audit.json
```

本地测试命令：

```bash
cd /home/suat_wxb/Desktop/umi
PYTHONDONTWRITEBYTECODE=1 .conda/envs/bpp-cu128/bin/python \
  -m unittest discover -s TS_BPP/tools -p 'test_dataset_audit.py' -v
```

已观察结果：6 项测试通过，环境 Python 路径如上，NumPy 1.26.4、h5py 3.16.0、Zarr 2.16.0。输入仅为临时 `tsbpp_audit_test_*` 合成 fixture；报告也仅在对应临时目录，测试结束自动清理。这些测试覆盖未知图像 codec 不被访问、非有限值、非法 episode 边界、segment/demo 区分、HDF5 前后内容 hash 不变、末标记警示、拒绝覆盖/源目录写入、缺失路径的错误报告。没有在本分工中运行真实数据集审计。

## 6. 下一步 LIBERO 轻量索引与回放验收

1. 先只读列出已存在的 LIBERO HDF5、Zarr replay cache、checkpoint config 与采集 provenance；记录真实路径、文件大小、mtime、来源角色。不存在的历史路径标 `missing`，不重建空目录来假装存在。
2. 优先复用已存在、来源可解释的 LIBERO 文件做结构审计。若只有 replay cache，可审计网络输入形状与 episode 索引，但它通常不保留原 simulator `states`/完整 attrs，不能替代原 HDF5 的时间回放证据。
3. 在训练域内按任务/原语选择小批回放样本。E3 的计划验收为至少 5 任务 × 2 demo；若只找到更少文件，先报告实际覆盖，不声称达到该验收。索引可先做，不据此下载更多文件。
4. 对 raw 索引 0、1、5、6、中部、末端恢复 state 并渲染；从 state 执行对应 action，分别比较存档 obs 的 `t-1/t/t+1`，记录图像误差与低维误差、真实控制器/action 表示、必要的 reset/settle 状态。
5. 分开原 converter、再生成器和缓存来源，输出实际 `obs_source_index / act_source_index / history_end_index` 以及特殊首尾项；不能仅按相关性最大就忽略重放偏差。
6. 在时间证据和 W 标签质量检查以前，不用同索引动作后果构建正式在线历史，不把末端 1 或 native correction flag 当 recovery ground truth。

## 附：历史 Draw 源码对照（不开展 Draw 实验）

[procedural_generate_drawings.py](../../BPP/behavior_prompting/train_network/scripts/draw/procedural_generate_drawings.py) 897–919 行先记录当前 image、agent_pos、pen_down、action 及 drawing_image/boundary_angle，再 step；[demo_draw.py](../../BPP/behavior_prompting/train_network/scripts/draw/demo_draw.py) 446–458 行也是先记录再执行。

procedural generator 989–1033 行没有为最后一个动作另外追加终止观测，1040–1042 行只在内存保留完整画面用于后续 demo 目标。[draw_util.py](../../BPP/behavior_prompting/train_network/utils/draw_util.py) 110–114 行取最后存档 label 作为 target。因此不能无条件把最后存档帧当作最后动作执行后的状态。内部 `part_final_action_indices` 也不等于发布数据已经保存逐笔画标签。

这与 LIBERO 的两条转换路径形成三个不同的源码契约，正说明不能对所有域全局套用一个索引偏移。
