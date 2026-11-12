---
title: v10 L2 + 短历史 R：独立空间支路设计
date: 2026-11-08
status: engineering_validated
implementation_status: implemented
experiment_status: engineering_passed_formal_not_started
template: docs/template.md
base_code_commit: 4eb3e38
implementation_record: ../../log/2026-11-08/l2_history_r/summary.json
---

# v10 L2 + 短历史 R：独立空间支路设计

> 2026-11-11：用户要求将新配置改为每视角一个 R 槽，见[单槽变更](l2_history_r_single_slot_20261111.md)。下文四槽设计及已完成实验记录保留历史含义；已有四槽权重继续按其嵌入配置加载。

> 用户已于 2026-11-08 授权按本文实现，并确认训练配置为完整 7 个 epoch。R-only 独立模式已实现，保留对应辅助监督与末端偏移；两个子代理已完成审查；A100 跳板机真实 batch 工程冒烟已通过，见 [验证回执](../../log/2026-11-08/l2_history_r/summary.json)。本次生成的训练权重已删除，日志与哈希保留。完整训练耗时尚未实测，7 小时不作为停止条件。
> 0414 已提交的 `screen8_v2` 属于旧的 B 底座短历史实验，配置包含 Z、random 和主相机特征 dropout，见[启动记录](../../log/2026-11-08/short_history_screen8/launch.json)。本文定义一个新候选，不修改该运行的源码、配置或原筛选判据。

## insight

**目标：完整保留 v10 L2 的示范读取与观测能力，只新增一条由短历史控制的空间证据支路 R。**

L2 根据场景变化估计任务进度，读取示范中相关的动作片段。新 R 补充当前画面里的操作位置，并用最近的观测判断这些位置何时有用。例如，抓取阶段关注被操作物体，确认抓起后逐步关注放置目标。

本方案需要检验两件事：加入 R 能否优于同条件 L2；在相同 R 结构下，真实短历史能否优于只看当前观测。匹配更尖锐、注意力发生变化或训练 loss 降低，都不能代替任务成功率。

### 取舍一览

| 机制 | 本文方案 | 理由与边界 |
|---|---|---|
| v10 L2 快通路 | 完整保留 | 任务进度定位、任务坐标 RoPE、重复归一、世界与坐标 query token、原两帧观测和扩散动作网络继续使用 |
| 短历史读取器 | 保留 | 1 秒窗口、4 个真实观测时刻；图像和本体信息生成 query，动态读取候选空间向量 |
| 原有结构事件与帧源 | 保留 | 抓取、释放、过渡起点、过渡终点；沿用事件规则和对应帧配对 |
| 冻结 DINOv3、footprint、显式对应、空间 MLP | 保留 | 这些模块负责生成 R 可读取的空间证据 |
| 对应适配器及辅助监督 | 首版保留 | 沿用 `corr: learned_aux`；它是可单独消融的训练机制，需披露训练期位置标签 |
| 末端相对偏移 | 首版保留 | 沿用当前 R 的内容；目标相对末端的位置可能有助于控制，现有结果未单独证明它有害 |
| Z 与 Perceiver | 删除 | 动作网络只接收 L2 和新 R 两条路径 |
| Z 专属 tokenizer / Transformer matcher / matcher RoPE | 删除 | 当前显式对应独立于这条计算链；L2 的 RoPE 保留 |
| 静态候选门 `g`、`log(g)` | 删除 | 新 R 的选择权重来自历史条件注意力，`readout_gate_input` 保持关闭 |
| 按事件类型硬选一个候选 | 删除 | 四个动态槽均可读取该视角的全部有效结构事件 |
| random 候选、其特征与汇总槽 | **完全删除，用户已明确** | `kf_random=0`；不生成、不编码、不计算对应，也不向动作网络预留 random 槽 |
| 主相机特征 dropout | 关闭，`obs_dropout=0` | 保留 L2 的完整输入；原有图像增强和网络内部常规 dropout 按各自基准设置执行 |
| 新增条件列的零权重初始化 | 保留 | 初始 R 对动作输出无贡献，随后由动作损失学习；不增加零值 tanh 输出门 |

“以 v10 为底座”在本文中指结构和同条件训练基准。首轮建议从与 L2 相同的 Stage 0 初始化；从已训练的 v10 策略 checkpoint 继续微调属于后续独立变量。

## 形式化表达

### 1. 数据流与模块边界

```text
完整示范 + 原两帧当前观测
    └─ v10 L2 快通路 ───────────────────────────────┐
                                                   │
示范结构事件 + 当前图像                             │
    └─ 冻结 DINOv3 → 对应适配器 → 区域加权对应       │
         └─ 候选空间向量 r                          ├─ 扩散动作网络
                        ↑                          │
最近 1 秒的观测 → 历史编码 → 跨候选注意力 → 8 槽 R ─┘
```

v10 的进度坐标描述任务进行到哪一步；R 的对应位置描述图像里的空间位置。两者沿用各自含义。新读取器首版不额外使用进度坐标去限制候选，也不增加阶段标签。

### 2. 候选、帧源与 random 删除的精确定义

- R 只读取 `grasp / release / transit_start / transit_end` 四类结构事件。主相机保留四类，腕部沿用原抓取／释放子集，不合成缺失视角。
- 事件的语义 chunk、原生时间锚点和定位用 key 帧分别记录。沿用 `kf_event_rule=v11_1`、`footprint_rule=v11_1c`、`corr_dst_frame=run_start`、`corr_dst_target=next_rest`。
- 抓放事件的原生锚点保留；release／transit_end 的主相机定位图像沿用现有目的地配对规则，读取物体到达前的画面。不能统一替换成事件发生时的图像或任意 chunk 图像。腕部沿用自身的帧源与有效性规则。
- **random 全部删除**：候选、DINO 特征、对应结果、汇总输出和条件权重列均不保留；不采用“生成 random 后 mask 掉”或“留一个全零 random 槽”的实现。
- `first / last` 原本不进入 R。新支路不为这两种标签编码特征；示范首尾内容仍完整保留在 L2 的记忆中。同一帧若也是有效结构事件，继续按事件身份使用。
- 删除候选后，事件 ID、语义 chunk、定位 key 帧和各视角对应行必须显式映射。不得沿用旧数组下标猜测身份。
- R 沿用 `corr_input=224` 对应的 14×14 patch 网格和现有裁剪／坐标换算。Z 使用的 2048 patch 预算、7×7 池化及 matcher 网格选择不再参与 R 计算；删除 random 不应改变结构事件的 R 分辨率。
- 新候选支路不消耗 random 候选抽样随机数。其初始化与随机操作继续与共享采样流隔离，确保 prompt/query/action 采样不受新增模块或删减模块影响。

这项新设计明确改变了旧配置锁中的 `kf_random=2` 与 random 汇总槽约定。未来实现需登记新候选及精确差异，旧 B 对照和运行中的历史实验继续保留原记录。

### 3. 短历史、Query、Key 和 Value

**历史输入。** 每次策略调用，从本 episode 最近 1 秒内采样 4 个真实观测时刻，包含当前时刻。每个时刻包含主相机、腕部相机、末端位置、末端姿态和夹爪状态。历史按 20 Hz 控制时间采集，不能只记录每 12 步一次的策略调用。

沿用当前实现的因果采样、实际时间差、有效 mask 与 reset 清空规则。早期历史不足时使用无效槽 mask；不复制当前帧填充历史。原 L2 两帧接口保持原定义。

**Query。** 复用观测编码器得到历史模态特征，停止梯度后送入两层、256 维、4 heads 的历史 Transformer，得到状态摘要。四个可学习槽 query 读取该摘要，各自学习不同的选择偏好。

**Key。** 每个候选结合三类信息：L2 示范 chunk 的语义特征、footprint 加权的冻结 DINO 区域特征、事件类型／视角／事件顺序。经一层候选 Transformer 编码后，再结合该候选在当前画面中的空间向量，生成 256 维 key。语义 chunk 和区域特征均沿用现有停止梯度边界；动态空间向量进入 key 前也停止梯度。

**Value。** 使用当前图像生成的单候选 768 维空间向量，内容包括对应位置、峰值位置、对应强度、分布熵、7×7 热图摘要、事件类型及首版保留的末端偏移。腕部沿用现有偏移无效标记。物体对应目标标签只用于辅助损失，不进入历史、key 或 value。末端像素位置由已有本体观测和固定相机投影获得；若复用现有训练侧缓存的末端像素字段，必须验证它与同一观测投影等价，避免训练／推理输入口径不同。

历史帮助决定读谁，value 始终来自最新观测。具体特征构造沿用[既有短历史设计](short_history_r_attention.md)的 Query、静态描述和动态 K/V；该文中的 Z、random 和十槽输出不适用于本方案。

### 4. 注意力与输出形状

每个视角使用四个 query，对全部有效事件及一个空候选进行读取：

\[
\alpha_{t,s,i}^{v}=\operatorname{softmax}_{i}
\left(\frac{(q_{t,s}^{v})^{\top}k_{t,i}^{v}}{\sqrt{256}}\right),
\qquad
R_{t,s}^{v}=\sum_i\alpha_{t,s,i}^{v}r_{t,i}^{v}.
\]

这个式子由“相关性打分 → 归一化 → 加权求和”组成：`t` 是当前执行时刻，`v` 是视角，`s` 是四个输出槽之一，`i` 遍历有效事件和空候选；`q` 是历史 query，`k` 是候选 key，`r` 是空间 value。点积衡量适用程度，除以 256 的平方根控制分数尺度，softmax 得到总和为 1 的权重，最后按权重汇总空间向量。

空候选的 value 固定为零，允许拒绝读取；它没有图像来源，也没有额外输出槽。每个视角仍输出四槽。所有事件无效时输出零；低置信度正对应不额外按经验阈值删除。注意力计算使用 float32，无效 value 在累加前清零。

**删除 random 后，两个视角合计 8 个 R 槽，每槽 768 维。** 四个槽可以跨事件类型读取，不预先指定“第一个槽只能读 grasp”。

\[
\mathrm{cond}_t=\operatorname{concat}\bigl(F_t^{\rm L2},\operatorname{vec}(R_t)\bigr).
\]

`F` 是完整 L2 条件，`vec` 表示将 R 槽展平，`concat` 表示沿特征维拼接。L2 为 22 个 768 维槽，新 R 为 8 个，因此新条件共 30 槽、23040 维；这里不计扩散网络自身的去噪时间嵌入。旧 B 底座短历史配置为 36 槽，差额来自 4 个 Z 槽及 2 个 random 槽。

### 5. 训练、初始化与局限

首版保持当前空间监督：

\[
\mathcal L=\mathcal L_{\rm diff}+\lambda_{\rm corr}\mathcal L_{\rm corr},
\qquad \lambda_{\rm corr}=1.
\]

`L_diff` 是原动作扩散损失，训练动作预测和空间证据选择；`L_corr` 是已有对应辅助损失，用训练期位置标签监督目标 patch 概率；`λ` 控制其相对权重，首版沿用现值。纯 L2 对照只有动作损失，因此“整个 R 包的净收益”包括额外监督的作用。单帧 R 和短历史 R 的辅助监督必须一致，才能检验历史的增益。

- 冻结世界分支、Stage 0 和 DINO；L2 原有可训练模块正常训练。历史特征与 prompt 语义到新读取器的直接梯度被截断，空间 value 路径仍可训练对应适配器和空间 MLP。
- 保留 L2 共享参数的初始化与随机流，仅将新增 R 条件列置零。共享参数复制／初始化必须逐项验证，不能仅依赖相同 seed；扩大 Linear 输入维度可能改变默认初始化与随机消耗。
- 初始输出和损失需与同条件 L2 对齐；新增 R 条件列先获得梯度，后续梯度进入读取器。这里的初始等价不保证训练后性能不退步。
- 旧 36 槽 checkpoint 无法直接当作新 30 槽模型严格续训。首轮不混入旧 B 或已训练 L2 权重的迁移变量。
- 首轮不增加挪位训练数据。原数据协议中的 prompt 节奏增强等设置按 L2 基准统一保留；挪位增广放在后续两组共同加入的实验中。
- 如果对应位置错误、目标语义缺失或二维证据不足，历史读取不能补齐这些信息。首版保留对应监督和末端偏移，尚无本方案的效果证据。Key 的适用状态线索来自混合 chunk 语义与区域外观；尚未额外加入操作前后世界状态对或阶段监督。

### 6. 验证方案与待确认边界

| 拟比较的模型 | 目的 |
|---|---|
| 同条件 L2 | 测量基座能力 |
| L2 + 单帧 R | 与短历史版使用相同模块、空间监督、8 槽输出和无 random 设置，历史采样仅保留当前帧 |
| L2 + 短历史 R | 检验最近 1 秒的观测是否提供额外收益 |

建议三组统一使用 8 卡、每卡 batch 100、同一 Stage 0、normalizer、训练样本与采样规则、学习率、完整 7 epoch 调度，并用 `--stop-after-epoch 2` 完成筛选。评测建议沿用 clean 与 5 cm independent relocation，每条件 500 个相同 task/init/prompt 配对。

**通过标准仍待确认。** 可讨论“短历史版 clean 不低于同条件 L2，5 cm 挪位至少提高 3 个百分点”；单帧对照用于检验历史贡献，具体通过要求也需事先明确。历史的 61.2% 和 B 的 48.6% 均不直接作为本轮 L2 阈值。未确定新协议并完成配置锁登记、预检前，不启动这三组实验。

当前运行的 B 底座短历史实验仍按自身协议评估。新方案同时删除 Z、random 和观测 dropout，其结果只能解释为整个组合的效果；不能归因为其中一个删除动作。

## 伪代码

以下为数据流伪代码；具体实现由 `KSP11ObsEncoder`、`ROnlyPathway` 与 `ShortHistoryRReader` 承担。`compile_events` 在此概括事件／帧源／footprint 的现有规则。

```python
def compile_prompt(prompt):
    base = l2.compile_prompt(prompt)  # 完整示范与 L2 记忆
    events = compile_events(prompt, random_count=0)
    # 只保留结构事件；first/last 的原始内容仍在 base 中。
    events = events.select_kinds("grasp", "release", "transit_start", "transit_end")
    memory = {}
    for view in ("agentview", "wrist"):
        candidates = events.for_view(view)  # 腕部沿用抓取/释放子集
        key_images, footprint = correspondence_inputs(candidates, prompt)
        phi = frozen_dino(key_images)
        keys = correspondence.compile_keys(phi, footprint, candidates.kind)
        static = reader.compile_memory(
            chunk_features=base.chunk_tokens[candidates.semantic_chunk].detach(),
            region_features=weighted_region(phi, footprint).detach(),
            kinds=candidates.kind, order=candidates.order,
            candidate_ids=candidates.ids, view=view,
        )
        memory[view] = (keys, static, candidates)
    return base, memory


def forward(current_obs, history, compiled):
    base, memory = compiled
    fast = l2.read(current_obs, base)  # 原两帧接口，obs_dropout=0
    features = encode_valid_history_no_grad(history)
    state = reader.encode_history(features, history.offsets, history.valid)
    per_view, correspondence_outputs = [], []
    for view in ("agentview", "wrist"):
        keys, static, candidates = memory[view]
        phi_now = frozen_dino(current_obs.latest(view))
        corr = correspondence(phi_now, keys, ee_offset=current_offset(view))
        # corr.value 为当前空间向量；训练标签不作为此函数的输入。
        slots = reader.read_events_with_null(
            state, static, corr.value, corr.valid, view=view, slots=4,
        )
        per_view.append(slots)  # 每视角恰好四槽，无 random 汇总
        correspondence_outputs.append(corr)
    r = concat_slots(per_view)  # [batch, 8, 768]
    cond = concat_features(fast, flatten_slots(r))
    return cond, correspondence_outputs


# 训练时：动作损失 + 独立使用标签计算的对应辅助损失。
# 推理时：cond 输入原扩散动作网络，沿用原动作执行时序。
# 无 Z/Perceiver/matcher 前向，无静态 g，无按事件类型 argmax 选择。
```

## 改动的文件

新配置为 `ksp12_chain_l2_history_r`（四帧）与 `ksp12_chain_l2_current_r`（当前帧），均显式设置 `training.num_epochs=7`。本轮已注册 A100 单卡、真实 batch、3 次优化更新的工程冒烟；完整效果实验仍需单独明确协议。实现范围如下。

```text
TS-BPP/
├── docs/design/
│   ├── v10_short_history_r_only_20261108.md   # 本文：新方案对齐
│   ├── short_history_r_attention.md         # 旧 B 底座设计，保留并链接新方案
│   └── experiment_lock_20261030.json         # 旧对照锁；本轮工程登记另存 log
├── implementation/ksp11/
│   ├── config.py                           # 独立 R 模式、8 槽输出及有效配置校验
│   ├── configs/                            # 新增 L2+单帧R、L2+短历史R 配置
│   ├── policy.py                           # R-only 编译/前向、条件布局和初始化
│   ├── matcher.py                          # 复用 Correspondence；R-only 跳过 Z 整链
│   ├── history_r_reader.py                 # 显式四槽模式，不以 explicit_max-1 推导
│   ├── keyframes.py                        # 复用原规则；policy 过滤仅保留结构事件
│   ├── history.py / data.py / eval.py       # 复用因果历史，接入新配置
│   ├── trace.py / warmstart.py              # 新 trace 标识；复用严格 warmstart 规则
│   └── tests/                              # 兼容旧模式，验证新模式
└── log/2026-11-08/l2_history_r/              # 审查、工程登记、冒烟脚本及验证回执
```

关键工程验收：旧 B 模式可复现；新模式无 random 候选或条件列、无 Z 整链执行；主相机有效输入完整保留；两个视角总计 8 槽；共享初始化和采样一致；缺失候选／历史起点安全；真实 batch 有限损失和有效梯度；训练与 rollout 历史输入一致；新 checkpoint 可严格重载。工程验收后再按已确认协议进行效果筛选。
