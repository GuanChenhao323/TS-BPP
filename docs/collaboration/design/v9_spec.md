# v9 规格：Task-Coordinate Behavior Prompting（TC-BPP）

作者：Fable（方法）｜日期：2026-10-15｜状态：PI 批准结构，进入实现（Opus）与数据准备（SSH）
取代：v8 / v8.2（EKP）。本文件是 v9 的唯一权威规格；CORE.md 只保留摘要。

---

## 0. 一句话与变更摘要

**Insight（论文核心句）：** 关键状态就是跨示范不变的世界变化。
BPP 给每个 prompt chunk 的坐标是"示范里的第几秒"，并靠绝对位姿当锚点，所以它记住的是身体什么时候在哪里。
v9 把坐标换成**任务坐标** τ = (k, ρ)：这个 chunk 处在第 k 个事件、该事件的世界变化完成了 ρ 成。
事件由模型从示范里自己发现，数量 K 不固定（≥2）。当前观测被**无状态地**映射进同一坐标系，注意力变成任务坐标上的邻近度。

一句话对 PACE：PACE aligns by remembering what the robot did; we align by observing what the world is.

相对 v8.2 的变更：
| 项 | v8.2 | v9 |
|---|---|---|
| key 定义 | 规则 / 模拟器标签判定的"持久变化" | 跨示范匹配 + 重建的平衡点，自监督 |
| key 数量 | 规则，上限 8 | 边界门控学出，K ≥ 2，无上限 |
| key 的用途 | 替代 prompt（窗口只看 key） | 索引：所有 chunk 保留，key 只改坐标与注意力偏置 |
| 进度 | j = Σ Π g，训练标签来自模拟器 | τ_t 由"哪些事件效果成立"无状态算出，自监督 |
| 位置编码 | BPP 50 绝对槽 | PE(τ_i)，替换绝对槽 |
| 本体 | prompt 含绝对位姿 | prompt 不含绝对位姿（只留 delta 动作 + 图像） |
| 夹爪 / 手臂外观 | 不处理（g 学到捷径） | 世界支路遮手臂；动作支路保留原图 |
| 模拟器标签 | 训练用 | 只做验证指标 |
| 回退 | HMM 式 | 无状态重算，天然回退 |

---

## 1. 定义

- **世界图像** Ĩ：agentview 图像把机械臂（所有连杆 + 夹爪 + 手指）的分割掩码区域（膨胀 7 px @256）填成该图均值颜色后的图像。
  LIBERO：掩码由 `states` 回放的分割渲染给出（离线数据 + 评测时在线渲染，见 SSH 任务 data256）。UMI：固定机位 + SAM2，人手 / 机械臂同样处理。
- **世界描述** w_i ∈ R^{P×d}：Ĩ_i 经 ViT 的 patch token（BPP 配置：ViT-B/16 @224，P = 196，d = 768）。
  chunk 级向量 w̄_i ∈ R^{d_w}（d_w = 256）：`Linear(LayerNorm(mean-pool patch))` 拼 `Conv(14×14 grid → d_w/2)`，即内容 + 粗空间布局。
- **事件** k：示范中一段连续 chunk 区间 [s_k, e_k]，带描述子 e_k = (pre_k, post_k, reg_k)：
  pre_k = 段首世界向量，post_k = 段尾世界向量，reg_k ∈ [0,1]² = ‖post − pre‖ 在 patch 网格上的质心（粗位置，区分 Combination 里两个相同的碗）。
- **任务坐标** τ_i = (k(i), ρ_i)：
  k(i) = chunk i 前面打开的边界门数（见 §3），
  ρ_i = clip(⟨w̄_i − pre_k, post_k − pre_k⟩ / ‖post_k − pre_k‖², 0, 1)。
  停顿：w̄ 不动 → ρ 不动。慢放：同样的 ρ 摊到更多 chunk。重试：世界退回 → ρ 退回。
- **当前任务坐标** τ_t = (k*, ρ_t)：由 §4 的效果比较器从 w̄_t 无状态算出。

一切定义只用世界图像；绝对位姿、夹爪宽度、时间索引、执行历史都不进事件定义与定位。

---

## 2. 架构（对照 BPP 图 a/b/c）

### a) Prompt chunk embedding（A′，大改）
输入：N ≤ 50 个 chunk（20 步，1 Hz），每个 chunk：agentview、eye_in_hand 图像各 1 帧，20×10 delta 动作，**不含本体位姿**（配置 `prompt_proprio: none`，默认）。
1. **内容 token** p_i：BPP 原样——两路 ViT（CLIP ViT-B/16，可训练，LR ×0.1，每相机一份）+ 动作 MLP → AttentionPoolLatent → 768。
2. **世界向量** w̄_i：世界图像 Ĩ_i 过 agentview 的同一个 ViT（共享权重，输入不同）→ patch → w̄_i（§1）。
3. **事件提取器**（§3）：{w̄_i} → 边界门 b_i → 事件 {e_k}、成员度 m_k(i)、ρ_i → τ_i。
4. **位置编码**：PE(τ_i) = E_k[k(i)]（事件序号的正弦编码，按 K 归一化为 k/K）+ Fourier(ρ_i, 8 频)→ Linear → 768。替换 BPP 的 `nn.Parameter(1,50,768)`。
5. prompt token = p_i + PE(τ_i)，所有 N 个 token 保留；4 个 attention sink 照旧。

### b) Prompt encoder（B′，无状态定位）
1. 当前观测 token：BPP 原样（两路图像 + 本体 ee_pos/ee_ori/gripper，obs horizon 2）。
2. 当前世界向量 w̄_t：agentview 当前帧 + 在线掩码 → 同一 ViT → w̄_t。
3. **效果比较器** f(w̄_t, e_k) → s_k ∈ [0,1]：MLP([w̄_t, pre_k, post_k, reg_k, w̄_t − post_k, w̄_t − pre_k]) → sigmoid。对 K 个事件并行。
4. **定位**：π_t(k) ∝ Π_{j<k} s_j · (1 − s_k)（第一个效果不成立的事件），k* = argmax；ρ_t = 对 e_{k*} 的投影（§1 公式用 w̄_t）。测试时对 s_k 做 3 步 EMA 防抖，不用别的记忆。
5. **注意力偏置**：cross-attention logit_i += −β · d(τ_i, τ_t)，
   d = a·|k(i) − k*| + b·|ρ_i − ρ_t|·𝟙[k(i)=k*]，a = 1，b = 0.5；β ≥ 0 可学习标量（softplus 参数化），初始 0。β = 0 时模型 = BPP（去掉绝对位姿与绝对槽之外）。
6. 6 层 8 头 decoder、dropout 0.1、输出 prompt embedding：BPP 原样。

### c) Action decoder（C，不变）
FiLM 条件 CNN U-Net 扩散（DDIM 50/16，horizon 16，执行 12）。条件 = prompt embedding + 当前观测 token + 当前本体。

---

## 3. 事件提取器

### 3.1 边界门
- 对每个相邻 chunk 对 (i, i+1)，门 logit ℓ_i = MLP([w̄_i, w̄_{i+1}, w̄_{i+1} − w̄_i, ‖w̄_{i+1} − w̄_i‖, 局部变化图的 top-k 幅值])。
  不输入时间索引、动作、本体。
- b_i = hard_concrete(ℓ_i)（复用 `ksp.model.key_state_encoder.hard_concrete`，β=2/3, γ=−0.1, ζ=1.1）；训练随机，推理 b_i = 𝟙[σ(ℓ_i) > 0.5]。
- 首尾强制：b_0 = 1（示范开始）、b_{N−1} = 1（结束）由构造保证，所以 K = 1 + Σ_{0<i<N−1} b_i ≥ 2，上限 N。
- 软序号 c_i = Σ_{j<i} b_j（chunk i 前面的门数，实数）。

### 3.2 软成员度与描述子
- 成员度 m_k(i) = softmax_k( −(c_i − (k−1))² / σ_m² )，σ_m = 0.5（推理时退化为硬分配）。
- 段首 / 段尾权重：u_k(i) = m_k(i)·softmax_i(−i/τ_s)，v_k(i) = m_k(i)·softmax_i(+i/τ_s)，τ_s = 2（在 k 的成员内偏向最早 / 最晚的 chunk）。
  pre_k = Σ_i u_k(i) w̄_i / Σ_i u_k(i)，post_k 同理用 v。reg_k 由 post − pre 的 patch 幅值图质心给出（用 patch 级 w 的均值差）。
- ρ_{ik} 按 §1 公式；ρ_i = Σ_k m_k(i) ρ_{ik}。

### 3.3 事件损失（自监督）
- **重建** L_rec = (1/N) Σ_i ‖ w̄_i − Σ_k m_k(i)[(1−ρ_{ik}) pre_k + ρ_{ik} post_k] ‖²。
  一段里发生两件事时，一条 pre→post 的直线还原不了中间状态 → 推门打开 → K 增。
- **跨示范匹配** L_inv：同任务两条示范 D, D′（BPP 的 batch 已按任务分组）。
  代价 c(k,k′) = ‖(post_k − pre_k) − (post′_{k′} − pre′_{k′})‖₂ + λ_pos ‖reg_k − reg′_{k′}‖₂，λ_pos = 1。
  用 Hungarian（scipy，detached 代价，K×K′ 加 dummy，dummy 代价 μ = 1.0）求配对；
  L_inv = Σ_{匹配} c(k,k′) + μ·(#未匹配，按软门质量加权) + λ_ord·(匹配对中的逆序对数)。
  未匹配的段被罚 → 推门关闭 → K 减；重试、绕路在另一条示范里没有对应，被挤出去。
- **稀疏** L_gate = λ_g Σ_i expected_l0(ℓ_i)，λ_g = 0.01（防碎片，不是主力）。
- 平衡点就是学出来的 K。初始权重：λ_rec = 1，λ_inv = 1，λ_ord = 0.1。

### 3.4 验证指标（模拟器标签只在这里出现）
用 `ksp7/world.py` 的 WorldTrack / world_labels 得到真实物体状态事件边界（教师），计算：
边界召回/精度（±1 chunk）、K 直方图（Combination vs Chain）、增强前后边界 Jaccard（把增强的 warp 映射回原时间）。
这些数字进论文的分析图，不进训练。

---

## 4. 定位损失

- 自监督目标：对同任务示范 D′ 的 chunk j（已知它在 D′ 自己事件里的 k′(j) 与 ρ′_j），经 Hungarian 匹配到 D 的事件 k̂；
  目标 s_k^tgt = 1 (k < k̂)，ρ′_j (k = k̂)，0 (k > k̂)。
  L_loc = BCE(f(w̄′_j, e_k^D), s_k^tgt) 对所有 (j, k)；再加 D 对 D 自身的同样项（简单样本）。
- 训练时 D 经过节奏增强（§5.2），D′ 不增强（或反之），迫使事件与定位对冗余不变。
- f 看不到时间、历史、本体 → 不可能学到"越往后越完成"的时间捷径；输入是遮臂的世界向量 → 不可能学到手臂外观捷径。
- 诊断（v8 的 D1）：无完成时 k* 的均值、超前率、训练集与测试集分别报。

---

## 5. 训练

### 5.1 数据
- 低数据协议（CORE 决定）：每任务 20+5 条，seed 0，从头训练；BPP R1 同协议。全量 50 条在主结果成立后跑。
- 数据版本：`canonical_256`（SSH 任务 data256）：agentview/eye_in_hand 256×256 + 机械臂掩码。策略输入仍 resize 224 + RandomCrop 0.95 + ColorJitter（BPP 原样）；世界图像同样 resize/crop，但 ColorJitter 的参数与原图**相同**（同一随机数），掩码膨胀 7 px 后填均值色。
- 评测：环境渲染 256（由数据属性决定），每步在线返回掩码（env_wrapper 开关）。

### 5.2 Prompt 增强（只动 prompt，不动目标轨迹）
每条 prompt 以 p = 0.5 应用一种：
- pause：随机位置插入 1–4 个停顿 chunk（≤ 4 s；评测 pause_long 为 2×U(5,8) s，严格更长）；
- speed：`ksp.data.timewarp.sample_warp_spec`（0.6×–1.8×，2–5 段；评测 speed_0.5 严格落在训练范围之外）；
- retry：复用 E0 的 retry 变换；
- mixed：以上组合。
评测的节奏条件沿用 E0（pause_long / speed_0.5 / mixed / retry），训练增强的参数范围**不得**与评测完全相同（避免"自己造的冗余自己解"的质疑：评测用更长的停顿与更慢的速度）。
基线行必须有 **BPP R1 + 同样增强（M0_tempo）**。

### 5.3 课程（PI 批准：前期事件损失权重大、扩散权重小，端到端）
- **Stage 0 热身（1–2 GPU·h，可单独跑）**：只训世界支路投影、事件提取器、比较器；损失 L_rec + L_inv + L_gate + L_loc；ViT 冻结；β 固定 0；扩散头不前向。
  产出 §3.4 的离线指标 → 闸门 G-a。
- **Stage 1 联合（端到端）**：全部参数；总损失 L = w_diff(t)·L_diff + L_rec + L_inv + L_gate + L_loc；
  w_diff 从 0.1 线性升到 1.0（前 20% 步）；β 在前 10% 步固定 0，之后放开（softplus，可学习）。
  BPP 其他训练设置不变：lr 5e-5×nGPU、batch 100/进程按任务分组、EMA、bf16、cosine 5% warmup、Chain 7 ep / Combination 13 ep。
- checkpoint 选择：与 BPP / PACE 一致，按 `unseen_test_mean_score`，论文注明。

### 5.4 可退化为 BPP 的保险
配置开关：`prompt_pe: absolute|task`、`prompt_proprio: none|absolute`、`bias: on|off`、`world_mask: on|off`。
`absolute + absolute + off + off` = BPP R1 代码路径（用于回归测试，数值须与 R1 一致）。

---

## 6. 推理
prompt 处理一次：{p_i}, {e_k}, {τ_i}。每个控制周期：掩码 → w̄_t → s_k（EMA 3）→ τ_t → 偏置 → cross-attn → 扩散（16 步，执行 12）。
相比 BPP 多一次 ViT 前向（遮臂图）和 K 次小 MLP；目标步时 ≤ 1.25× BPP。
扰动后：效果从画面重算，s_k 归零 → k* 退回 → 偏置退回，无记忆、无阈值、无转移矩阵。

---

## 7. UMI 真机映射
- 相机：固定 agentview + 腕部鱼眼，与仿真同构。人示范与机器人执行同一机位。
- 掩码：SAM2 对 agentview 分割人手 / 手臂（示范）与机械臂（执行），膨胀后填均值色。
- 夹爪宽度：来自手指标记（UMI 协议），只进当前观测的本体通道，不进事件与定位。
- 待处理（真机阶段）：动作支路的 prompt 内容里会出现人手；若影响，启用 `content_mask: arm`（内容支路也遮）作为变体。
- 不可执行片段（30%）：在任务坐标里属于"示范之间不共享的段"，被 L_inv 挤出事件集合；执行时策略只在当前事件内读运动内容。

---

## 8. 验收：三张图 + 闸门
三张只有本机制才能预测的图（任何一张画不出来 = 机制没起作用，比成功率更早报警）：
1. 落在插入冗余 chunk 上的注意力质量：BPP ≈ 40% → v9 ≈ 0。
2. 扰动后恢复率 vs 扰动前已走进度：v9 平坦（进度不依赖历史），BPP 随进度下降。
3. K 的分布：Combination 集中在 2–3，Chain 右移到 4–6；与模拟器教师边界的召回 ≥ 0.8。

闸门：
- **G-a（Stage 0 离线，W1）**：Chain 的 K 中位数 > Combination；pause/speed 增强前后边界 Jaccard ≥ 0.8；教师边界召回 ≥ 0.8（±1 chunk）；比较器在 D′ 上的 k* 准确率 ≥ 0.8 且超前率 < 15%。
  不过：先调 λ_rec/λ_inv（塌成 2 → 升 λ_rec；碎成 >10 → 升 λ_inv/λ_g），再查掩码与世界向量的信噪比。
- **G-b（联合 2 ep 冒烟，Chain）**：干净成功率 ≥ BPP@2ep − 2；β > 0.1；插入 chunk 注意力质量 < 10%；k* 超前率 < 20%（留出任务的 D′ 上测）；**推理**步时 ≤ 1.25× BPP（训练步时只报告，预计 1.3–1.5×）。
  β 停在 0 附近 = 任务坐标没有提供比绝对位姿更好的锚点 → 方法层面失败，停下诊断（先查 PE 是否被 p_i 淹没：试 PE 缩放）。
- **G-c（主结果）**：干净 ≥ max(BPP R1, BPP R1@256)（256 分辨率基线消除分辨率混淆）；pause_long/speed_0.5 掉点 ≤ 5；P2–P4 恢复 ≥ 50%；物体重定位（新增一档，物体在区域外 ±5 cm）≥ BPP + 10。

---

## 9. 实验计划（低数据协议，单 seed，≈ 4 周）
| 周 | 内容 | GPU·h |
|---|---|---|
| W1 | SSH：data256；Opus：ksp9 代码 + 测试；Stage 0 热身（Chain、Combination 各 1–2 h）→ G-a；BPP R1 + M0_tempo 基线开训 | ≈ 15 + 60 |
| W2 | Stage 1 Chain 2 ep 冒烟 → G-b；Chain 7 ep、Combination 13 ep 主训练；评测矩阵（clean 1000 配对、4 节奏、P1–P4、重定位） | ≈ 120 + 20 |
| W3 | 消融（Chain）：no-mask、β=0（= BPP+增强+任务 PE）、固定 K=4、保留绝对槽、prompt 含绝对位姿；全量数据 v9 两套件 | ≈ 150 |
| W4 | UMI 离线：人示范上的事件、K、定位可视化；写作 | — |

---

## 10. 刻意不做（v9.0）与风险
不做：HMM、Drop-DTW、TCC、反事实负样本、腕部相机世界支路、夹爪宽度进定位、任何模拟器标签进训练、更大的视觉 backbone（Wan2.2 / TRELLIS 方向错误：BPP 的问题是读错位置不是看不清；换 backbone 还会混淆增益来源）。DINOv2 作世界支路 backbone 是 W3 的消融。

风险与应对：
- 门控塌 / 碎 → G-a 可见，调两股力权重。
- 动作头无视偏置（β≈0）→ G-b 可见，方法层面问题，先试 PE 缩放与 w_diff 课程更慢。
- 世界向量被阴影 / 光照噪声主导 → 掩码多膨胀 + ColorJitter 同步 + top-k 变化幅值。
- 相同物体（两个碗）→ reg_k 粗位置；真机要求机位一致。
- 大幅物体重定位：只解决定位一半 + 去绝对位姿止血；动作头在分布外位置的泛化不保证，论文措辞克制。

---

## 11. 定位与相关工作（一句话各）
- BPP：按时间索引、按身体锚定；我们按世界变化索引与锚定。
- PACE（arXiv:2610.07917，同期，只引用）：阶段边界来自动作 / 本体启发式，进度来自执行历史记忆；我们事件自监督、K 学出、进度无状态可回退。
- Donahue & Elhamifar CVPR 2024（自监督对齐估进度，含可丢弃帧）、Bansal et al. ECCV 2022（多视频 key-step 发现）：离线视频分析，无策略闭环，K 固定或阈值；我们把事件放进策略的坐标系。
- UVD / AWE：阈值式子目标 / waypoint；我们 K 是两股力的平衡点。
- AdaSlot：门控选数量的机制来源；我们把门装在序列边界上以保证连续与有序。
- EgoMimic / Shadow / Phantom：遮具身外观用于跨具身；我们只在进度支路遮，目的是切断捷径。
- GVL：打乱时间先验训进度；我们的比较器从构造上没有时间输入。

---

## 12. 对实现（Opus）的要求
见 `docs/collaboration/experiments/KSP9_IMPLEMENTATION_BRIEF.md`。要点：新包 `implementation/ksp9/`，不改 ksp7；复用 `ksp.model.key_state_encoder.hard_concrete / expected_l0`、`ksp.data.timewarp`、E0 的节奏变换、`ksp7/world.py` 的教师标签（仅指标）、`bpp_controls` 的评测 runner；
退化开关必须能复现 BPP R1；CPU 小 ViT 单测覆盖门控 / 成员度 / ρ / Hungarian / 定位 / 偏置 / 课程；不在本地跑训练。

---

## 13. 实现阶段采纳的偏差（Fable 复核 2026-10-15，Opus worklog `2026-10-15_opus_ksp9.md` 全部 24 条采纳，以下为改动方法语义的）
1. K ≥ 2 的实现：强制最后一个相邻门打开，末 chunk 单独成为终止事件（pre = post = 终态，ρ ≡ 0，π 中吸收态）。语义 = "任务完成"事件，比较器对它即完成检测器。
2. §3.2 段首 / 段尾权重改为"事件内秩"版本（`descriptor_mode: rank`）：原式的绝对索引项会把权重泄漏到相邻事件（Opus 单测量到 62–100% 泄漏）。`spec` 模式保留作消融。
3. β 用 softplus 时初始 0.05（冻结期精确 0），学习率 ×10；β=0 的 BPP 等价性由 `bias: off` 开关保证。
4. L_rec 按 prompt 方差归一（1 − R²）、L_inv 代价按 RMS 归一、w̄ L2 归一：使 λ 权重与尺度无关。
5. 训练节奏增强范围严格不含评测值：speed 0.6–1.8（评测 0.5）、pause ≤ 4 s（评测 10–16 s）、retry 0.5–1.25 s。
6. 新增基线 `bpp_r1_256`（BPP R1 在 256 数据上重训），G-c 与两者中较高者比。
7. 事件槽数 = round(c_{N−1}) + 1；教师边界 = key 的 post 帧之后的 chunk；重定位评测 = 每个任务物体从初始位置平移 5 cm。

---

## 14. v9.1 — Stage 0 修正（Fable 2026-10-15，依据 `results/K9_P1_gate_a.md`；PI 批准）

### 14.1 诊断（G-a 失败：两套件全部塌到 K = 2）
- 不是 λ_rec 太小。`l_inv` 稳定在 2.0 = 2μ，`inv_unmatched` ≈ 2：塌到 K=2 后两条示范各自的事件 0 仍互相**匹配不上**（终止事件 pre=post 代价 0，匹配上了）。
  事件 0 的 (post−pre) 是整条示范首尾之差，按 RMS 归一后长度约 2–3，两条示范之差常 > 2μ=2，Hungarian 选择"两边都丢弃"。
- 正反馈：未匹配事件没有任何把描述子拉近的梯度（匹配代价梯度只流过匹配对），只有"μ × 门质量"这一项，它直接把开门推关。
  L_rec 在反抗（0.46 → 2.4–3.3）但对门的梯度要经过软成员度，弱且不单调；λ_g 只是跟着归零，不是主因。
- 局部极小：K=2 时总损失 ≈ 2（未匹配）+ 2.4–3.3（L_rec）≈ 5；K≈5 且匹配正确时 ≈ 匹配代价 2 + L_rec 0.4 ≈ 2.4，更低。梯度跨不过离散的匹配决策。
- 另两个漏洞（本次未必发作，但必须堵）：L_inv 对可训练投影头有平凡解（把所有变化向量压成一样）；L_rec 的目标是可训练的 W 自己，可被自身重塑。

### 14.2 对"两股力"表述的修正（写进论文）
干净数据里同任务示范事件结构几乎相同，"未匹配"这股力很少触发；惩罚多余边界的主要是**匹配代价**：切在无世界变化处的边界，其两侧事件的描述子在不同示范里落点不一致，代价高。
"未匹配"主要在节奏增强（停顿、重试）与真机绕路上起作用。K 的决定因素写成三项：重建（推多）、跨示范一致（推少：匹配代价 + 未匹配）、很小的描述长度先验（tie-breaker）。insight 句不变。

### 14.3 改动（Stage 0；Stage 1 沿用）
1. **匹配启动**：Stage 0 前 30% 步**强制单调匹配**（不允许丢弃：按序号比例 k/K ↔ k′/K′ 的单调 DP/序对齐，K≠K′ 时多出的事件按 μ_high 计，μ_high = 10×当前匹配代价中位数）；之后开放丢弃，**μ 自适应** = 2 × 当前 batch 匹配代价的中位数（detached；Drop-DTW 分位数思想，只借这一点）。丢弃永远比正常匹配贵，只在事件真对不上时发生。
2. **Stage 0 的 W 固定**：冻结 ViT 特征 + 固定池化（mean-pool 768 ⊕ 固定随机投影的布局分支，或 PCA；由 K9_P1b 诊断决定用 pooled 还是 patch 级），不训练投影头。Stage 0 只学门 MLP 与比较器。投影头在 Stage 1 与 ViT 一起放开；L_rec 的目标自 Stage 1 起用 **detached** 的 W（目标不可被自身重塑）。
3. **门初始化偏开**：`gate_bias_init = +1.0`（σ(1)=0.73，K 从约 N/2 开始），由损失剪枝而不是从塌缩处往外长。
4. **λ_g = 0** 先跑；K 合理再决定是否加回 0.01 作 tie-breaker。
5. 未匹配惩罚的门质量加权保留（丢弃开放后它是剪掉重试/绕路的通道）。

### 14.4 重训前的两个检查（`results/K9_P1b_feature_diag.md`，SSH）
- 检查 1：固定特征上 ‖Δw̄‖（pooled 与 patch 级）对教师边界的 recall@K_teacher ≥ 0.6 且边界处/其他处中位数比 ≥ 2。不过 → 先换特征（patch 级变化、DINOv2），不训。
- 检查 2：固定特征上 L_rec(教师分段) 比 L_rec(K=2) 低 ≥ 30% 且低于均匀/随机同 K 分段。不过 → 改重建形式（例如段内用二次路径或 patch 级重建），不训。
- 两个都过 → 按 14.3 重跑 Stage 0 → G-a。

### 14.5 Stage 1 之前必须解决
query 帧 ±1 不一致（Phase 0）：改用数据集自身的帧索引做确定性检查（obs horizon = 2，当前帧应为第二帧），不用缩略图 MSE。

---

## 15. v9.2 — 平台模型（Fable 2026-10-15，依据 `results/K9_P1b_feature_diag.md`；PI 批准）

### 15.1 证据与根因
- P1b：教师边界处的 ‖Δw‖ 与其他位置之比 0.85–1.08；用最小变化反而召回 0.61–0.78；遮臂 / 不遮 / 腕部一致。
  → 边界落在**平台边缘**：接近阶段世界静止（平台），搬运阶段世界沿一条弯曲路径连续变化（曲线），教师边界在平台与曲线的交接处。
- P1b：弦重建下均匀 / 随机切分优于教师切分。→ 弦重建奖励"把曲线切碎"，K 衡量的是特征空间里路径的弯曲程度，不是世界事件数。§3 的 L_rec 归纳偏置错误，不可调参修复。
- 遮臂 ≈ 不遮臂的可能原因：均值色填充的"洞"随手臂移动，本身是画面里移动的大块；世界特征仍跟着手臂变。

### 15.2 模型（insight 句收紧）
**关键状态是世界停驻的状态——两次变化之间世界静止的平台；平台序列在示范之间不变，而平台之间的搬运路径与平台上的停留时长各不相同。**
世界轨迹 = P_1, T_1, P_2, …, T_{K−1}, P_K：P = 平台（静止相），T = 过渡（变化相）。首尾 chunk 按定义属于平台 → K ≥ 2 自然成立。
推论：停顿 / 慢放只改变停留时长与过渡速度；接近阶段的重试不产生平台；搬运中掉落产生别的示范没有的平台 → 跨示范匹配剪掉；重定位 = 当前世界在哪个平台上或在哪两个平台之间走了几成。

### 15.3 提取器（替换 §3 的边界门 + 弦重建）
1. **世界图像**：仿真用 **robot-invisible 渲染**（data256 回放路径隐藏全部 robot geom，`obs/agentview_world_256`）；真机用背景底图 + SAM 掩码补全。mask+fill 保留作消融。
2. **两相半马尔可夫链**：状态交替 P_1,T_1,P_2,…；时长 ≥ 1 chunk；首尾在 P。
   发射：e_i^P, e_i^T 由小 MLP 给出，输入 [‖Δw_{i−1}‖, ‖Δw_i‖, ‖Δw_{i+1}‖]/σ₀ 与 patch 级变化 top-k（无时间、动作、本体）；初始化为高斯似然比（静止方差 σ_s² < 过渡方差 σ_c²，均可学）。
   σ₀ = 每条示范首尾各 2 chunk 的 ‖Δw‖ 中位数（按定义静止，无标签校准）；停顿增强插入的 chunk 为已知静止 → 对 e^P 的监督锚点。
   转移 logit 可学（切换先验由数据决定，不是人设阈值）。前向算法给边际似然，前向-后向给每个 chunk 的相后验 q_i(P/T) 与平台序号后验。
3. **输出**：平台 k 的状态 S_k = 后验加权的 chunk 均值（可微）；reg_k = S_{k+1} − S_k 的 patch 幅值质心；K = 平台数（后验期望，推理时 Viterbi）。
4. **任务坐标**：平台 k 的 chunk → τ = (k, 0)；过渡 k→k+1 的 chunk → τ = (k, ρ)，**ρ = 过渡段内累计弧长 / 该过渡总弧长**（沿实际路径，不投影；只在过渡段内使用，停顿不累积、慢放不改变）。p = k + ρ 单调。PE(τ) 同 §2a.4。
5. **损失**（Stage 0 只学发射 MLP、σ_s/σ_c、转移）：
   - L_seq = −log p(w_{1:N})（边际似然，替代 L_rec）；
   - L_static = BCE(q_i(P), 1) 对停顿增强 chunk（免费标签）；
   - L_inv：同 §14.3.1（强制单调 → 自适应 μ），对象改为平台描述子 (S_k, reg_k) 与过渡差 S_{k+1} − S_k；未匹配惩罚按平台存在后验加权（梯度流向发射与转移）。
   - 不再有 L_rec、L_gate。
6. **定位（Stage 0 无参数，Stage 1 加 MLP 精修）**：几何定位器：若 min_k ‖w_t − S_k‖ 在静止带内（≤ c·σ_s，c=2）→ 在平台 k，τ_t=(k,0)；否则取最近的过渡折线 k→k+1 上的最近点，ρ_t 按该点的弧长比例。无状态。Stage 1 的比较器 MLP 以几何定位的距离与 ρ 为输入做精修（L_loc 同 §4）。

### 15.4 闸门 G-a（v9.2）
K_detected 中位数 = K_teacher 中位数（Chain ≈ 4，Combination ≈ 3）；平台边缘对教师边界召回 ≥ 0.8（±1）；pause / speed 增强前后平台边缘 Jaccard ≥ 0.8（speed_0.5 单独报）；几何定位 k* 准确率 ≥ 0.8、超前率 < 15%。
风险：慢放使每 chunk 变化量减半，可能被判为静止 → 用转移先验与窗口特征缓解；G-a 的 speed 列是专门的检查。

### 15.5 建前检查（`results/K9_P1c_plateau_diag.md`，SSH）
三种世界图像（mask+fill / 不遮 / robot-invisible）上：静止相 vs 变化相 ‖Δw‖ 比、阈值平台检测的 K 与边缘召回、平台重建下教师 vs 均匀 / 随机。
通过：robot-invisible 下 K_detected 中位数 = K_teacher、边缘召回 ≥ 0.8、平台重建教师优于均匀 / 随机 ≥ 30%。不过 → 换 patch 级物体区域特征，不改损失。
