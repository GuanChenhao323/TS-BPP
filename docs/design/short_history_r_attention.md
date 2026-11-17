---
title: 短历史条件下的关键帧空间证据读取
date: 2026-11-07
status: engineering_validated_screen_launched
branch: cvpr-v12
code_reference_commit: 4eb3e38
template: docs/template.md
template_source_branch: codex/v113-paired-relation
template_source_commit: 4dcbcd3039f889b955c03c3e99b95bf6a71f6f1a
template_import_commit: b688628
reference_run: k112_screen_B_rep1
implementation_status: implemented
experiment_status: screen8_v2_launched_20261108
validation_date: 2026-11-08
validation_record: ../../log/2026-11-08/short_history_a100/summary.json
---

# 短历史条件下的关键帧空间证据读取

> 按 [实施模板](../template.md) 编写。本文描述 B 底座、保留 Z 与 random 的已实现版本。代码审查、0414 两卡工程试跑及 A100-server 真实 rollout 验证已通过，见 [验证回执](../../log/2026-11-08/short_history_a100/summary.json)。八卡两 epoch 筛选已于 2026-11-08 在 0414 提交，见 [启动记录](../../log/2026-11-08/short_history_screen8/launch.json)，沿用原 [筛选协议](short_history_screen_protocol_20261107.md)。本条仅记录已发生的启动，不代表筛选完成或通过。训练入口沿用 tools/ksp11/train_ksp11.py，独立预检不接入训练入口。
>
> 2026-11-08 新提案：以 v10 L2 为底座，仅加短历史 R，删除 Z、random 与主相机特征 dropout，详见 [新方案对齐文档](v10_short_history_r_only_20261108.md)。新提案待审阅，本文保留原配置语义以便复核旧实验。

## insight

机器人需要根据执行结果改变对示范空间信息的使用。接近苹果时，苹果的位置有用；抓起苹果后，放置目标的位置变得重要；搬运过程中，两者可能同时有用。因此，需要保留每个候选的空间证据，再依据当前状态和近期变化决定读取权重。

现有静态候选分数 \(g_i\) 只读取示范侧信息，在一次 rollout 中保持不变。现有 R 路径依据当前对应强度与静态分数的乘积，在每种事件类型内硬选一个候选。它会随对应结果变化，但选择分数不通过 argmax 接收连续梯度，也没有直接读取近期执行历史。

本方案增加一个可微的空间证据读取器：

- **Query：**用短历史中的图像、末端位置与姿态、夹爪状态，表达近期发生了什么。
- **Key：**结合候选的示范语义、事件类型、顺序，以及当前空间对应结果，表达这份证据何时适用。
- **Value：**保留该候选在最新 observation 中的空间向量 \(r_{t,i}\)。
- **输出：**每个视角产生四个动态空间槽，允许跨事件类型读取；另保留现有 random 汇总槽，继续交给 diffusion policy。

例如，夹爪闭合且苹果随后与末端一起移动，为“已经抓取成功”提供证据。历史编码器有机会利用这种变化，让读取权重转向放置候选。夹爪闭合命令本身无法证明抓取成功，因此第一版 query 使用观测历史，已执行动作作为后续独立变量。

放置候选必须提供目的地的空间证据。若对应分支持续匹配到夹爪里的苹果，改进读取权重也无法凭空获得空着的放置位置。沿用现有 release／transit_end 的对应帧与 footprint 配对，使目的地区域可在物体到达前的图像中被读取。

本设计的主要假设是：候选中已经存在有用的空间信息，短历史能帮助选择这些信息，动作损失能训练这份选择。这三点均需实验验证。注意力发生变化、出现非零梯度或训练 loss 降低，都不能单独证明闭环操作改善。

## 形式化表达

### 2.1 作用范围与符号

算法沿用现有候选生成、帧来源、DINO、footprint、对应辅助监督和空间读出。b 增加候选语义与顺序描述，d-R 增加历史条件读取。a、c 和 d-Z 的前向结构保持原定义；旧 \(g_i\) 在 Z 路径中的用途继续保留，新 R 读取器使用自己的分数。

候选配置及源码哈希已进入实验配置锁，当前修复后的筛选变体为 short_history_screen8_clean_v2／short_history_screen8_reloc05_v2。它不自动包含“让 random 对 Z 不可见”或“移除 Z 的 log(g)”等其他方法变量。

| 符号 | 含义／形状，省略 batch 时另行说明 |
|---|---|
| \(B\) | batch 中当前查询状态的数量 |
| \(t\) | 当前执行时刻；与 diffusion 去噪步分开 |
| \(\tau_\ell\) | 第 \(\ell\) 个历史观测的实际可用时间，满足 \(\tau_\ell\le t\) |
| \(L,T_{\rm win}\) | 历史采样时刻数、最大回看时长；包含当前时刻 |
| \(m\) | 五种观测模态：主相机、腕部相机、末端位置、末端姿态、夹爪状态 |
| \(i,c(i)\) | 共享候选 ID、候选所属的增强后 prompt chunk 编号 |
| \(v\) | 相机视角：agentview 或 wrist |
| \(n_i\) | 结构事件在示范中的顺序编号，与相机无关 |
| \(d=256,D=768\) | 新读取器的 Q/K 维度、现有空间向量的维度 |
| \(S=4\) | 每视角的动态读取槽数 |
| \(z_t,s_i^v\) | 历史状态摘要、候选的静态上下文描述，均为 256 维 |
| \(r_{t,i}^v\) | 当前对应模块生成的单候选空间向量，768 维 |
| \(\mathcal E_v,\mathcal U_v\) | 该视角的结构事件候选集合、random 候选集合 |
| \(\operatorname{sg}\) | stop-gradient：数值不变，阻断这条路径的反向梯度 |

结构事件集合包含 grasp、release、transit_start、transit_end。这里“保留全部 \(r\)”指保留 Correspondence 已产生的全部单候选结果，直到最终读出：结构事件进入新 attention，random 进入原汇总槽。first／last 当前只参与 Z，本版不为它们新增 R 对应。

主相机与腕部保留各自的候选范围。当前腕部通常只有抓取／释放候选，其余候选缺失不生成伪观测。两视角独立读取，避免直接平均不同相机坐标系的空间条件。

### 2.2 Query：短历史的多模态状态摘要

**历史来源。**历史来自当前执行轨迹，与 behavior prompt 的示范轨迹分开。只读取同一 episode、最近一次 reset 之后、截至 \(t\) 已经可用的观测。当前策略原有的两帧输入仍按原接口提供；新增历史从单独的数据字段／推理缓存进入读取器，不能直接扩大原两帧接口后改变 c 的输入宽度。

**采样。**在 \([t-T_{\rm win},t]\) 内设置 \(L\) 个按时间均匀分布的目标锚点，并包含最新观测。对每个锚点取不晚于它的最近真实观测；超出窗口或重复指向已选观测的槽位标为无效，并优先保留最新槽。模型接收实际观测时间差，不能把目标锚点时间冒充采集时间。工程默认是四个时刻、回看一秒，按 LIBERO 20 Hz 控制周期计时；一帧配置只取当前观测，可用作 current-only 对照。

**特征。**复用现有 receding_obs_encoder，得到每个时刻、每个模态的 768 维特征 \(f_{\ell,m}\)。两路 RGB 使用已有视觉编码器，三种本体信息使用已有低维投影。本版对窗口内全部真实帧做一次独立的整批编码，以保持窗口内增强一致；其随机流独立于原快／慢通路。

\[
x_{\ell,m}
=P_m\operatorname{LN}_m(\operatorname{sg}(f_{\ell,m}))
 +e_m+A_{\rm time}\operatorname{PE}((\tau_\ell-t)/t_0).
\]

这个式子将三类信息相加：观测内容、模态身份、时间位置。\(P_m\) 是 768→256 的模态投影；\(\operatorname{LN}_m\) 为新分支的 LayerNorm；\(e_m\) 是可学习模态编码；\(A_{\rm time}\) 是 256→256 的时间投影；\(t_0=1\) 秒仅用于消除时间单位。历史特征在进入新分支前停止梯度，共享编码器继续接受原快通路的训练。

位置编码采用已有 time_encoding 的正弦／余弦形式：

\[
\operatorname{PE}(a)_{2j}=\sin\!\left(a/10000^{2j/d}\right),\qquad
\operatorname{PE}(a)_{2j+1}=\cos\!\left(a/10000^{2j/d}\right),
\quad j=0,\ldots,d/2-1.
\]

\(a\) 是待编码标量，\(j\) 遍历不同频率，\(d=256\)。这把一个时间差或序号展开为多频率向量，便于网络区分顺序与间隔，不引入固定最大长度的查表位置编码。

将所有有效的 \(x_{\ell,m}\) 与一个可学习的 STATE token 输入历史 Transformer：

\[
z_t=\operatorname{HistEnc}
\bigl([\mathrm{STATE},x_{1,1},\ldots,x_{L,5}];M_{\rm hist}\bigr)_{\mathrm{STATE}},
\qquad
q_{t,s}^v=W_qz_t+u_s^v.
\]

HistEnc 为两层、256 维、4 heads 的 Transformer encoder；输出取 STATE 所在位置。\(M_{\rm hist}\) 屏蔽无效历史，STATE 始终有效。\(W_q\) 是 256→256 投影，\(u_s^v\) 是视角 \(v\) 的第 \(s\) 个槽 query 编码。四个槽共享状态信息，并拥有不同的可学习偏好。

一个调用中的窗口只含已经发生的观测，允许窗口内部双向 self-attention。若训练同时计算多个查询时刻，每个查询必须构造自己的可用窗口，不能让较早查询看到较晚观测。

历史沿用原 normalizer；同一视角的窗口帧使用一致的几何增强，减少裁剪抖动造成的伪运动。现有 observation dropout 的同一行级主相机 mask 应同步作用于新增历史特征，防止旁路补回被遮蔽的视觉内容。新增初始化与随机操作使用隔离 RNG，不改变原通路的随机消耗。

### 2.3 静态 Key 描述：操作语义、区域外观与顺序

**操作语义。**令 \(h_{c(i)}\in\mathbb R^{768}\) 为 a 模块的 chunk token。当前 pooled 配置已经将该 chunk 的两路图像、三种本体状态和示范动作经 prompt_attention_pool 汇总，因此可以复用计算结果。它提供操作上下文，不能解释为可靠的离散物体／阶段标签。

提取时应根据 memory 的 CHUNK 类型和 chunk 索引定位，或在生成 pooled token 时显式导出；不能把包含 attention sink 的 memory 下标直接当作 chunk 编号。候选与 chunk 的关联必须使用增强后的 \(c(i)\)，沿用已有 src_map 对齐。

**区域外观。**令 \(\Phi_{i,j}^v\) 为该候选在对应分支实际使用的 key 图像的冻结 DINO patch 特征：

\[
f_i^v=\sum_{j=1}^{N_i^v}\omega_{i,j}^v\Phi_{i,j}^v,\qquad
\sum_j\omega_{i,j}^v=1.
\]

\(j\) 是 patch 编号，\(N_i^v\) 是 patch 数；\(\omega_{i,j}^v\) 复用现有 footprint 权重。该式按区域先验汇总视觉外观，不新增一次 DINO 前向。应在现有对应帧编码处导出冻结 patch 摘要，不能误取经过类型／位置编码的 Matcher token。腕部沿用现有均匀 footprint 约定。

release／transit_end 需要保留两种身份：语义 \(h_{c(i)}\) 来自事件所属 chunk；定位外观来自 corr_key_chunk 指定的图像，可能是搬运开始前的帧。footprint 必须与这张对应图像配对。更换定位图像不会改变候选的事件语义、顺序或共享 ID。

**顺序。**对共享候选中的结构事件，按增强后 prompt 的实际锚点建立顺序：

- 原生事件使用“增强后 chunk 编号、原生帧在 chunk 内的偏移”。
- 过渡端点使用已有候选的 chunk 锚点；同一锚点的候选共享序号，再由事件类型区分。
- 对不同锚点排序后编号 \(0,\ldots,J-1\)，得到 \(n_i\)。编号先在共享候选上生成，再映射到各视角。
- random、first、last 不参与该编号。这里生成的是额外元数据，不改变原候选集合、帧来源或 RNG。

现有候选列表在同一 chunk 内还按类型优先级排序，因此其数组下标不能直接充当事件时间。序号描述示范内部的前后关系，不代表当前执行进度；事件提取本身变化时，序号也可能变化。

将这些信息组合为：

\[
e_i^v
=P_h\operatorname{LN}_h(\operatorname{sg}(h_{c(i)}))
 +P_f\operatorname{LN}_f(f_i^v)
 +E_{\rm kind}(\mathrm{kind}_i)
 +A_{\rm ord}\operatorname{PE}(n_i)
 +E_{\rm view}(v),
\qquad
s_i^v=\operatorname{CandEnc}(\{e_j^v:j\in\mathcal E_v\})_i.
\]

\(P_h,P_f\) 将语义和外观投影到 256 维；两个 LayerNorm 分别归一化输入；\(E_{\rm kind}\) 与 \(E_{\rm view}\) 为可学习类型／视角编码；\(A_{\rm ord}\) 为独立的顺序投影；CandEnc 是一层、256 维、4 heads 的候选 Transformer。各项相加使一个候选同时携带内容与身份，候选间 self-attention 再补充操作上下文。

完整示范在推理前已知，CandEnc 可以读取其全部有效候选。时间投影 \(A_{\rm time}\) 与顺序投影 \(A_{\rm ord}\) 参数独立：历史的“过去几秒”和示范的“第几个事件”不直接相减，也不直接共用需要同坐标含义的 RoPE。第一版新读取器不依赖估计的 \(p_t\)；原 c／Z 对世界进度的使用按原定义保留。

### 2.4 当前空间向量与动态 K/V

对每个实际存在的视角，沿用 Correspondence 的双向匹配、footprint 汇总和空间读出。当前侧只输入最新图像，得到：

\[
r_{t,i}^v=
\operatorname{MLP}_r
\bigl[
 \operatorname{Fourier}(m_{\rm soft}),
 \operatorname{Fourier}(m_{\rm hard}),
 \kappa,H,\mathrm{heat49},\mathrm{kind},
 \mathrm{offset}
\bigr]_{t,i}^v.
\]

这是现有 768 维读出的简写：\(m_{\rm soft}\) 为对应分布的期望位置，\(m_{\rm hard}\) 为峰值位置，\(\kappa\) 为对应强度，\(H\) 为熵，heat49 为 7×7 汇总分布，offset 包含已有末端相对位置与有效性信息。具体 Fourier 频率、坐标裁剪与各视角的有效性规则沿用现有实现。

历史决定读谁，\(r_{t,i}^v\) 持续表达最新画面的空间证据。它仍是特征向量，不能直接等同于三维抓取点或机器人控制命令。

\[
k_{t,i}^v=
\operatorname{LN}_K\!\left(
 \operatorname{MLP}_K
 \left[s_i^v;\operatorname{LN}_r(\operatorname{sg}(r_{t,i}^v))\right]
\right),
\qquad
v_{t,i}^v=r_{t,i}^v.
\]

分号表示拼接：256 维静态描述与 768 维空间描述合成 1024 维输入。MLP_K 采用 1024→256→256、GELU，末尾归一化得到 key。Value 采用恒等映射，保持 768 维。Q/K 的相同维度用于点积，V 的维度由输出条件决定。

停止 K 路径对 \(r\) 的梯度，是首版的梯度边界；V 路径仍可训练 MLP_r 和已有可训练对应适配器。它不保证对应模块在训练后完全不变，也不保证注意力一定学出正确阶段。

### 2.5 多槽 attention、空候选与最终 R

每个视角的四个 query 都能访问 \(\mathcal E_v\) 中全部有效结构事件，不再按 grasp／release 等类型分组竞争。增加一个可学习的空 key \(k_\varnothing^v\)，其 value 恒为零。

\[
\ell_{t,s,i}^v
=\frac{(q_{t,s}^v)^\top k_{t,i}^v}{\sqrt d},\qquad
\alpha_{t,s,i}^v
=\frac{\exp(\ell_{t,s,i}^v)}
 {\sum_{j\in\mathcal E_{t,v}^{\rm valid}\cup\{\varnothing\}}
       \exp(\ell_{t,s,j}^v)},\qquad
\widetilde R_{t,s}^v
=\sum_{i\in\mathcal E_{t,v}^{\rm valid}\cup\{\varnothing\}}
  \alpha_{t,s,i}^v v_{t,i}^v.
\]

点积学习当前状态与候选的适用程度，\(\sqrt d\) 控制分数尺度；softmax 将同一槽的有效候选权重归一化；最后对空间 value 加权。读取阶段使用这一组缩放点积，四个槽代表四份 query；前述 Transformer 内部的 4 heads 与这四个输出槽是不同概念。

有效集合由候选存在性、视角、padding、对应是否存在、数值有限性决定。对应总量为零时没有可用定位，不能用坐标零值伪装成有效结果。正的低置信度匹配不额外按经验阈值删除，质量信息由 key 读取。空候选始终有效，防止全 mask 的 softmax；没有事件证据时四个动态槽输出零。空槽提供拒绝读取的表达能力，其使用是否合理仍需验证。

点积、softmax 和加权累加采用 float32，再转换到原条件 dtype。无效 value 在累加前显式清零，避免零权重乘 NaN。新 logits 不叠加旧 \(g_i\) 或 \(\log\kappa\)：对应强度作为输入信息，阶段相关性由新网络学习。

输出直接来自加权空间 value，不向 \(\widetilde R\) 添加 history／chunk token 的残差旁路。权重仍受语义与历史影响，因此不能把输出宣称为“只包含位置”。

random 槽沿用原定义：

\[
R_{t,\mathrm{random}}^v
=\frac{\sum_{i\in\mathcal U_v}\kappa_{t,i}^v r_{t,i}^v}
       {\sum_{i\in\mathcal U_v}\kappa_{t,i}^v+\epsilon}.
\]

\(\mathcal U_v\) 为该视角的 random 候选集合，\(\epsilon\) 复用现有防零除常数；集合为空时输出零。此槽保留现有梯度与有效性处理，不读取旧 \(g_i\)。

每个视角按“动态槽 1–4、random 槽”排列，再按 agentview、wrist 拼接：

\[
R_t\in\mathbb R^{B\times10\times768},\qquad
\mathrm{cond}_t=
\operatorname{concat}\!\left(
 F_t^{\rm fast},\operatorname{vec}(Z_t),\operatorname{vec}(R_t)
\right).
\]

vec 将槽位展平，concat 沿条件维拼接。保留十槽使 diffusion 条件宽度保持兼容，但前四槽已改变语义；同尺寸不能证明旧 R 条件列的权重适合直接续训。任何 checkpoint 热启动方案需要明确这些列的初始化策略。

### 2.6 张量与候选身份契约

| 张量 | 形状 | 更新时间 |
|---|---|---|
| 历史共享特征 | \(B\times L\times5\times768\) | 每次调用 |
| 历史 token／有效 mask | \(B\times L\times5\times256\)／\(B\times L\times5\) | 每次调用 |
| STATE 输出 \(z_t\) | \(B\times256\) | 每次调用 |
| 视角静态描述 \(s^v\) | \(C_v\times256\) | prompt 编译时 |
| Query \(Q^v\) | \(B\times4\times256\) | 每次调用 |
| 含空候选的 \(K^v,V^v\) | \(B\times(C_v+1)\times256\)、\(B\times(C_v+1)\times768\) | 每次调用 |
| Attention | \(B\times4\times(C_v+1)\) | 每次调用 |
| 新动态槽 | \(B\times4\times768\) | 每次调用 |
| 合并后的 R | \(B\times10\times768\) | 每次调用 |

\(C_v=|\mathcal E_v|\)。变长 prompt 批处理须同时维护 padding mask；当前一个 batch 共用 prompt 的接口可以避免这部分 padding。

统一以共享候选 ID 关联 h、类型、顺序、footprint、对应图像和 r。现有 cv['cand_t']／corr_order 提供对应列到共享候选的映射；腕部另有子集映射。新读取器必须按 ID join，不能按两个数组当前位置直接 zip。语义 chunk ID 与用于匹配的 corr_key_chunk 分别保存、分别记录。

### 2.7 梯度、损失与初始化

| 路径 | 首版梯度规则 |
|---|---|
| 历史共享特征 → 新 Q 分支 | 输入 detach；新 LayerNorm、投影、时间编码投影和 HistEnc 可训练 |
| prompt chunk token → 静态描述 | 输入 detach；新描述层与 CandEnc 可训练 |
| 冻结 DINO → 区域摘要 | 继续冻结 DINO；摘要后的新投影可训练 |
| \(r\) → 新 K 分支 | 输入 detach；MLP_K 与其归一化可训练 |
| \(r\) → V → R → diffusion | 保持可微 |
| 原快通路、Z 与已有对应辅助损失 | 继续通过各自原有路径训练 |

目标函数沿用基线：

\[
\mathcal L=\mathcal L_{\rm diff}+\lambda_{\rm corr}\mathcal L_{\rm corr}.
\]

\(\mathcal L_{\rm diff}\) 为动作扩散损失，训练读取器怎样选择对动作有用的证据；\(\mathcal L_{\rm corr}\) 为已有位置对应辅助损失，\(\lambda_{\rm corr}\) 保持锁定配置值。首版不新增阶段标签、attention 监督或槽位多样性损失。训练期的对应位置标签沿用既有辅助监督，不进入 Q/K/V 输入。

新增 Linear 使用隔离 RNG 下的常规 Xavier 初始化，偏置为零；LayerNorm 的 scale=1、bias=0；STATE、类型／视角／槽编码与空 key 用小幅独立随机初始化，建议标准差 0.02。不能同时把所有 Q 与 K 投影置零。原 diffusion 条件新增列的初始化遵守已有 zero_weight 约定；动作损失到新读取器的梯度可能在初期延后，须实际记录，不能只检查 requires_grad。

这些 detach 限制新路径对共享模块的直接梯度；共享模块仍会被原通路更新。实现应分别检验“新增路径没有额外梯度”和“共享参数整体是否在训练”，避免混淆。

### 2.8 缓存与推理时序

推理开始时，沿原规则编译候选与对应 key，导出 h、区域摘要和顺序，再计算、缓存 \(s_i^v\)。每次策略调用读取短历史生成 Q，使用最新图像计算全部 r，再生成动态 K/V 和十槽 R。动态 K 含当前 r，不能按 prompt 缓存。

推理的历史缓存只接收已经观测到的帧；episode reset、手动 reset、策略权重／normalizer 更换时清空。评测模式和模型参数固定时可以缓存历史帧的共享特征，避免反复做图像编码。

当前评估每 12 个控制步才调用一次策略，所以历史在环境的每个控制步采集；settling 阶段结束后清空并从首个策略观测开始计时。环境 ring 保存原始观测，新评估接线用原生图像与 quaternion→rot6d 转换，再交给策略 normalizer。直接调用新策略时，调用者通过 ksp11_history 显式提供观测、valid 和 offsets，缺失历史不回退为伪造的重复帧。当前实现缓存原始帧，共享特征缓存留作性能优化。

训练每个 forward 重建新模块参与的 prompt 描述，保留本次计算图；不能跨 optimizer step 缓存带梯度的 \(s_i^v\)。训练历史来自查询 episode 的真实过去，与推理使用同一时间语义，遵守现有 r1_post_action 的观测／动作对齐。

独立的慢通路和历史 RNG 状态通过现有 workspace_metadata 写入每个 rank 的完整训练状态。恢复时加载对应 rank 的两个随机流；模型权重文件单独保存不代表具备精确续训所需的随机状态。

### 2.9 验证什么、不能据此声称什么

工程验证应覆盖：候选 ID 对齐；原生事件与替换对应帧的身份区分；跨视角顺序一致；随机候选不改变事件编号；历史无未来泄漏；全空／部分缺失候选；无效 NaN 不传播；梯度边界；输出宽度与 EMA 重载。

机制比较优先使用同一读取器的两组：

| 组别 | 新读取器的 query 输入 | 回答的问题 |
|---|---|---|
| Current-only | 只保留最新时刻，历史位置用相同 mask 机制屏蔽 | 新语义／顺序／软读取结构本身的表现 |
| Short-history | 当前与短历史观测 | 短历史的增量作用 |

两组的新模块、输出槽数和初始化口径相同；原 c 已有的两帧历史在两组中保持一致。需要单独比较旧基线，才能评估整体结构变更；这次改动包含候选语义、上下文和跨类型读取，整体提升无法自动归因于其中一项。

记录每槽候选权重、空槽质量、候选 ID／事件类型／顺序、对应热图及置信度，并在相似当前观测、不同有效执行经历的样本上检查选择。定位随物体／目的地挪动是否正确、R 干预是否影响动作、闭环成功率是否改善，应分别验证。

短历史没有包含较早事件时，序号无法自动推断已经完成几步；相同短历史仍可能对应不同任务阶段。多个 query 也可能学到重复读取，静态语义可能偏向背景或示范轨迹，对应错误仍会限制读取器。这些都是待测边界。

### 2.10 拟议参数与实施前待定项

| 参数 | 本文取值／状态 |
|---|---|
| 读取维度／value 维度 | 256／768 |
| 历史模态 | 两路图像、末端位置、末端姿态、夹爪状态 |
| 历史时刻数 \(L\) | 工程默认 4，包含当前，可配置 |
| 最大回看时长 \(T_{\rm win}\) | 工程默认 1.0 秒；控制周期 0.05 秒，可配置 |
| HistEnc／CandEnc | 2 层／1 层；各 4 heads，FFN 1024，GELU，pre-norm，新增 dropout=0 |
| MLP_K | 1024→256→256；GELU，末尾 LayerNorm |
| 动态槽／random 槽 | 每视角 4／1，random 规则沿用基线 |
| 评分方式 | 缩放点积；空候选可读；无旧 g 或额外 κ 先验项 |
| 已执行动作／额外 \(p_t\) | 首版新读取器不接入；后续独立变量 |
| 筛选条件、样本配对、通过阈值 | 已由 [本轮协议](short_history_screen_protocol_20261107.md) 固定：500 配对，clean 至少 243 次成功，5 cm 挪位比同条件对照至少多 15 次成功 |

本次没有实验数据或效果结论。实施后仍须遵守 [AGENTS.md](../../AGENTS.md) 和 [配置锁](experiment_lock_20261030.json)：以 k112_screen_B_rep1 为对照锚点，登记精确配置差异和源码哈希，完成相应预检；保留正式调度并用 --stop-after-epoch 2 筛选，评测达到事先定义的标准后才能启动正式训练。

## 伪代码

以下采用 PyTorch 风格，省略原 a/c/Z 与 Correspondence 内部计算。它描述算法合同；实际接口以 history_r_reader.py、history.py 与 policy.py 的实现为准。所有 gather 均按共享候选 ID；padding mask 中 True 表示不可读。

~~~python
EVENT_KINDS = {"grasp", "release", "transit_start", "transit_end"}
D_SELECT, D_VALUE, N_SLOTS = 256, 768, 4


def compile_reader_memory(base_comp, exports, reader):
    # base_comp 已由原 prompt 编译器生成。
    # exports 提供本次已有计算的 h、冻结对应 patch、omega 和 candidate_ids。
    # 推理时可缓存返回值；训练时每次 forward 重建。
    cands = base_comp["kf"]["cands"]
    order = structural_order_from_prompt_anchors(cands, EVENT_KINDS)
    chunks = exports.chunk_tokens_by_chunk_id  # 排除 memory 的 sink
    result = {}

    for view in ("agentview", "wrist"):
        corr = exports.corr_views[view]
        ids = [cid for cid in corr.candidate_ids
               if cands[cid]["kind"] in EVENT_KINDS]
        if len(ids) == 0:
            result[view] = empty_memory(D_SELECT)  # ids=[], static_s=[0,256]
            continue

        rows = index_by_id(corr.candidate_ids, ids)
        h = stack([chunks[cands[cid]["chunk"]] for cid in ids]).detach()
        patches = corr.frozen_patch_tokens[rows]       # [C,N,d_phi]
        omega = corr.omega[rows]                       # [C,N]
        region = (patches * omega[..., None]).sum(dim=1)
        ordinal = tensor([order[cid] for cid in ids])
        kinds = tensor([kind_id(cands[cid]["kind"]) for cid in ids])

        e = (reader.h_proj(reader.h_norm(h))
             + reader.region_proj(reader.region_norm(region))
             + reader.kind_embedding(kinds)
             + reader.order_proj(sinusoidal(ordinal, D_SELECT))
             + reader.view_embedding(view))
        static_s = reader.candidate_encoder(e[None])[0]
        result[view] = Memory(candidate_ids=ids, static_s=static_s)
    return result


def history_summary(history, reader):
    # features: [B,L,5,768]，复用原编码器；已使用共同 normalizer/增强/dropout。
    # offsets: [B,L]，实际观测时间减当前时间，单位秒。
    # valid: [B,L,5]；至少包含真实的当前观测。
    features = history.features.detach()
    valid = history.valid
    assert (history.offsets[valid.any(dim=-1)] <= 0).all()
    assert finite_on_valid(features, valid)
    clean = features.masked_fill(~valid[..., None], 0)
    offsets = history.offsets.masked_fill(~valid.any(dim=-1), 0)

    x = reader.project_modalities(clean)                # 各模态 LN + 768→256
    x = x + reader.modality_embedding[None, None]
    x = x + reader.time_proj(
        sinusoidal(offsets, D_SELECT))[:, :, None]
    x = x.masked_fill(~valid[..., None], 0).flatten(1, 2)
    state = reader.state_token.expand(x.shape[0], 1, -1)
    tokens = cat([state, x], dim=1)
    padding = cat([false_mask(x.shape[0], 1),
                   ~valid.flatten(1, 2)], dim=1)
    encoded = reader.history_encoder(tokens, key_padding_mask=padding)
    return encoded[:, 0]                               # [B,256]


def read_view(z, memory, corr, view, reader):
    # corr 包含该视角全部原始 r、κ、有效性和共享候选 ID；r 仍然带梯度。
    B = z.shape[0]
    rows = index_by_id(corr.candidate_ids, memory.candidate_ids)
    valid = correspondence_available_and_finite(corr, rows)  # [B,C]，κ>0
    r = corr.r[:, rows].masked_fill(~valid[..., None], 0)     # [B,C,768]
    s = memory.static_s[None].expand(B, -1, -1)               # [B,C,256]

    key_input = cat([s, reader.r_key_norm(r.detach())], dim=-1)
    keys = reader.key_norm(reader.key_mlp(key_input))
    null_k = reader.key_norm(reader.null_key(view)).expand(B, 1, -1)
    keys = cat([keys, null_k], dim=1)
    values = cat([r, r.new_zeros(B, 1, D_VALUE)], dim=1)
    valid = cat([valid, true_mask(B, 1)], dim=1)
    queries = reader.q_proj(z)[:, None] + reader.slot_queries(view)[None]

    logits = einsum("bsd,bcd->bsc", queries.float(), keys.float())
    logits = logits / sqrt(D_SELECT)
    logits = logits.masked_fill(~valid[:, None], -inf)
    alpha = softmax(logits, dim=-1)
    slots = einsum("bsc,bcd->bsd", alpha, values.float()).to(r.dtype)

    # 沿用现有 random 权重、epsilon、有效性与梯度，不经过新 key 网络。
    random_slot = original_random_summary(corr)         # [B,768]
    return cat([slots, random_slot[:, None]], dim=1), alpha


def policy_condition(current_obs, history, base_comp, memory, modules):
    fast, Z = modules.original_fast_and_Z(current_obs, base_comp)
    z = history_summary(history, modules.reader)
    all_slots, trace = [], {}
    for view in ("agentview", "wrist"):
        # 最新图像；保持原对应帧、footprint、适配器、MLP_r 与坐标处理。
        # 缺失视角提供 C=0 的明确空结果，read_view 通过空候选返回零动态槽。
        corr = modules.correspond_all_candidates(current_obs, base_comp, view)
        slots, alpha = read_view(z, memory[view], corr, view, modules.reader)
        all_slots.append(slots)
        trace[view] = {
            "candidate_ids": memory[view].candidate_ids,
            "weights_including_null": alpha,
        }
    R = cat(all_slots, dim=1)                           # [B,10,768]
    cond = cat([fast, Z.flatten(1), R.flatten(1)], dim=-1)
    return cond, trace
~~~

伪代码使用可返回空张量的共享辅助函数；真实实现还需按既有 DDP 约定处理“某视角／候选集合为空”的参数图连接。诊断必须区分空候选、缺失候选与低置信度候选，不能只保存最终 argmax。

## 改动的文件

文档与模板：

~~~text
TS-BPP/
└── docs/
    ├── template.md                       [从 v113 模板提交合入，内容原样保留]
    ├── Experiment_log_template.md        [同一模板提交合入，内容原样保留]
    └── design/
        └── short_history_r_attention.md  [本次新增：算法设计]
~~~

算法实现与接线：

~~~text
TS-BPP/
├── implementation/
│   ├── ksp10/
│   │   └── policy.py               [已接线：按开关导出已有 chunk token]
│   ├── ksp11/
│   │   ├── history_r_reader.py     [新增：历史 Q、静态描述、动态 K、多槽读取]
│   │   ├── history.py              [新增：训练／推理共用时间采样与环境 ring]
│   │   ├── keyframes.py            [新增元数据 helper：事件锚点与顺序；保留候选生成]
│   │   ├── policy.py               [接线：语义／对应帧映射、prompt 缓存、历史入口]
│   │   ├── matcher.py              [接线：导出全部 r，接入读出器；复用 Correspondence]
│   │   ├── config.py               [新增：读取器开关、尺寸和窗口配置]
│   │   ├── data.py                 [扩展：查询轨迹历史与有效性／时间字段]
│   │   ├── eval.py                 [扩展：原生评估历史输入]
│   │   ├── trace.py                [扩展：逐槽权重、候选身份、历史时间落盘]
│   │   ├── workspace.py            [扩展：per-rank 独立 RNG 保存／恢复]
│   │   └── tests/                  [验证：ID、时间、空集合、梯度与条件宽度]
│   ├── tsbpp/
│   │   ├── causal_history.py       [参考／适配：真实时间、episode 与可用性约束]
│   │   ├── history_features.py     [参考／适配：原观测编码器与历史有效性处理]
│   │   └── evidence.py             [复用数学定义：time_encoding]
│   └── bpp_controls/
│       └── history_encoder.py     [参考：历史 attention；其完整接口不直接移植]
└── docs/design/
    └── experiment_lock_20261030.json  [已登记候选配置及源码哈希]
~~~

复用依据可在 [chunk 编译与当前 token 入口](../../implementation/ksp10/policy.py)、[候选与对应帧编译](../../implementation/ksp11/policy.py)、[Correspondence 与旧 R 筛选](../../implementation/ksp11/matcher.py) 中核对。既有历史模块采用另一套显式时钟／动作字段接口，适配时只接入本方案规定的观测字段，不因复用 helper 自动引入已执行动作。

模板来源为 codex/v113-paired-relation 的 4dcbcd3；本次通过 cherry-pick 合入 cvpr-v12，生成 b688628。新文档描述的是本次讨论的短历史方案，未合入该来源分支上的方法实现或实验结果。

控制步采集另外接入 implementation/ksp/eval/libero_rollout.py。现有训练入口未修改；新配置为 implementation/ksp11/configs/ksp12_chain_short_history.yaml。
