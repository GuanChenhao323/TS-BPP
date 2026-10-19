# v11 规格：关键状态双锚点行为提示（Key-State Dual-Anchor Behavior Prompting）— Fable 5.1，2026-10-18

> 状态：**§0–§2 待 PI 审**（2026-10-18 05:10 PDT）。§3 训练、§4 评测与消融、§5 实现映射、§6 时间表 在 §0–§2 定稿后写。
> 继承：Stage 0（v9 §15.6–§15.13，冻结）与 **L2**（v10 §5 的 B：世界坐标 RoPE、dup-norm、c_t / ψ_t，`prompt_pe: none`，A 为 BPP 池化 token）原样保留，是本规格的"快通路"。本文件只定义新增的"慢通路"及其接入。
> PI 决定（2026-10-18 02:16–04:38）：主张必须在仿真上有证据；η / v10.2 降级；非特权世界视图为主口径；训练集暂不加冗余示范；候选由物理给、权重由模型学；腕部 patch 要加；引入 DINOv2/v3；贡献句（见 §0.1）通过；关系条件与 Combination 提前。

---

## 0. 定位

### 0.1 一句话（贡献句，PI 已通过）
**关键状态是行为 prompt 的双重锚点：世界坐标给"何时"，显式对应给"何处"；冗余两样都不给。**
策略读示范时，按世界进度（而非时间）找到该读的段（L2，已有），并在那一段的关键帧上做 patch 级对应，把"示范者抓的是哪个物体、放到了哪里"落到当前画面的具体位置；停顿、绕路、再抓取、变速既不改变世界坐标，也不产生关键帧。

### 0.2 它针对的失分（E0 taxonomy）
Combination 干净 179 个失败里 place_inaccuracy ≈ 70–100、wrong_object ≈ 52（两只一样的碗）；Chain 干净 step_transition 36；P2 / 物体位移全是空间失败；时间类失败在增强后只剩 −1.4。BPP 的 prompt 侧每 chunk 一个 CLS 级池化 token、当前侧 10 个 CLS token，没有任何 patch 级信息（PACE 未改这一点）。

### 0.3 文献位置（2026-10-18 三路检索 + 深度研究；报告在 scratchpad `lit_*.md`，摘要进 CORE §7）
- **已有、不能当贡献**："关键帧 + DINO patch 交叉注意力"：SynthICL（2606.08154：当前 patch query → 冻结 DINOv3 关键帧 patch，启发式关键帧，无动作、短视距、抠背景，无布局偏移与不完美 prompt 评测，承认同几何异色物体失败）；Instant-Fold（2606.04269）。显式稠密对应抗布局偏移（冻结匹配器）：MatchingPolicy（2608.16715）、MemCorr-DP（2609.06615）。进度对齐 prompt：PACE（2610.07917）、HOST（2607.20033）。
- **要引、要对照的证据**："More Structure, Not More Capacity"（2607.09825）：16× patch 网格 ≈ 全局 token（32.6%），slot 55.0，slot + 显式 2D 空间目标 68.7 → 增益来自结构；Patch Policy（2607.18236）：LIBERO-Goal 上 CLS ≈ patch（0.99 vs 0.98）；IMOP（2405.13178）：对应 + 求解器 41.3 vs 直接回归 29.4；KEMO（2606.23589）：关键帧交叉注意力不加门 0/12、加负偏置 sigmoid 门 51.4 vs 27.8；Slow-Fast Architecture（2504.01328）：tanh 动态门 × 零初始化静态门。
- **检索确认为空的**：prompt 内的绕路 / 再抓取 / 犹豫（C2）；端到端上下文方法的 prompt–执行布局距离曲线（C3）；带动作的长视距行为 prompt 里的关键帧空间对应（C1 的剩余部分）。
- 因此 v11 的新颖性不在 patch，而在：(i) 带动作 prompt + 两步任务；(ii) 同一组关键状态同时做时间索引与空间锚点；(iii) 显式 dual-softmax 对应 + 世界层变化足迹先验（同款物体靠"prompt 里哪只动了"与上下文区分）；(iv) C2、C3 两个评测轴。

### 0.4 设计原则（继承 v10 P1–P6，新增）
- P7 **第 0 步 = L2**：慢通路的所有输出经零初始化的门进入，训练开始时策略在数值上等于 L2；新 token 不得全强度注入（L3 / L4 塌缩与 KEMO 的 0/12 都是这么来的）。
- P8 **候选由物理给、权重由模型学**：关键帧候选来自可观测事件（夹爪、世界变化、首末），候选里混入随机对照；哪些候选重要、关键帧里哪些 patch 重要、要不要用慢通路，全部由动作损失学。
- P9 **结构优先于容量**：对应用显式 dual-softmax 读出，不靠"多给 patch 让模型自己找"。
- P10 只有 L_diff（延续 v10 P5）；仿真的物体位置标签只作后备（训练标签，需披露），默认不用。

---

## 1. 记号与输入

### 1.1 继承（不改）
- 示范 chunk i = 1..n（1 Hz，每 chunk 20 步 @20 Hz，n ≤ 50）：I_i = {agentview, wrist}（训练 RandomCrop 0.95 + ColorJitter，评测 CenterCrop 0.95），q_i（11 维）、a_i ∈ R^{20×10}。
- 当前观测：2 帧历史 × {agentview, wrist, ee_pos, ee_ori, gripper} → BPP 的 10 个 CLS 级 token。
- 世界支路（v9 §15.13）：**主口径 = 非特权世界视图**（在线机器人 mask + 填充 `masked_plate`；仿真隐藏渲染 `invisible` 只作上界对照）→ 冻结 CLIP ViT-B/16 副本 → 14×14 patch 图 Ep_i（196 × 768）、池化 w_i、固定投影 16 维。
- Stage 0：两态 HSMM → 平台 / 过渡相位 φ_i ∈ {static, transit}，平台序号 k_i，过渡弧长比 ρ_i，世界坐标 p_i = k_i（静止）或 k_i + ρ_i（过渡）；`edges_from_path` 给出每个过渡的起 / 止 chunk。
- 定位器（无参数、无状态）：当前世界帧 → static_t、p_t、ρ_t。
- **快通路 = L2**：每 chunk 一个 BPP 池化 token（键 = 值）、世界坐标 RoPE（周期 [0.5, 16]）、dup-norm、query 侧 c_t / ψ_t；6 层解码器 → 12 个编码 token；拼 10 个原始 token → U-Net global cond。参数、调度、增强（p_aug 0.5）全部不变。

### 1.2 新增输入
- **原始帧率访问**：关键帧图像按 20 Hz 步索引从 HDF5 取（事件发生的那一步，不是所在 chunk 的首帧；`MaskReader.read(uid, logical_frames)` 已支持按逻辑帧读）。
- **空间骨干 Φ**：冻结 **DINOv3 ViT-B/16**（`facebook/dinov3-vitb16-pretrain-lvd1689m`，224 → **14×14 = 196** patch，与 CLIP ViT-B/16 及世界层的 14×14 格逐格对齐）。门控权重需 PI 在 HF 接受许可后经中继送到服务器（凭据不进仓库 / 日志）。**后备**：DINOv2 ViT-B/14（`facebook/dinov2-base`，不门控）以 **196×196** 输入 → 同样 14×14 = 196 patch（位置嵌入插值）。两者都不微调，不反传。
- **夹爪事件**：prompt 的夹爪宽度（本体，UMI 同样有）→ `oracle_events.gripper_events_from_width`（滞回 Δ = 0.01，onset 回溯）→ {close, open} 事件步；无宽度时用指令通道的符号变化（`gripper_events_from_command`）。只用 prompt 自己的本体 / 动作，合法。
- **世界层变化足迹** F_i ∈ [0,1]^{14×14}：对每个过渡 (s, e)，F = 归一化的 Σ_{i∈(s,e)} |Ep_{i+1} − Ep_i|（patch 范数，`locate.patch_change_weights` 同配方，floor 0.1）；过渡起帧和止帧共用该过渡的 F。首末帧与无过渡的事件帧 F ≡ 1/196（均匀）。

### 1.3 维度
D = 768（解码器 / U-Net 侧），D_m = 384（匹配器内部，Φ 的 768 经 Linear 投影），H_m = 8 头，N_p = 196 patch / 帧（可按预算池化到 7×7 = 49，§2.6）。

---

## 2. 慢通路（新 A）与对应模块（新 B 的第二读取路径）

### 2.1 关键帧候选 C（每条示范一次，确定性）
按优先级收集，**候选数不设上限**，同一 20 Hz 步只保留一次（优先级高者）：
1. **夹爪事件帧**（类型 `grasp` / `release`）：每个 close / open 事件的 onset 步。
2. **过渡起帧 / 止帧**（`transit_start` / `transit_end`）：Stage 0 每个过渡 (s, e) 的 chunk s 首步与 chunk e+1 首步（世界层是 1 Hz 的，不再细化）。
3. **首帧 / 末帧**（`first` / `last`）。
4. **随机对照**（`random`，训练与评测都保留，PI 决定）：R = 2 个均匀随机 chunk 的首步（评测时用确定性种子 `sha256(prompt_uid)`），不与 1–3 重合。
典型规模：Chain 两步任务 8–10 个事件候选 + 2 随机；Combination 单步 5–6 + 2。推盘子 / 开抽屉类只有过渡起止和首末也成立。
每个候选 c 记录：步 t_c、所在 chunk i_c、世界坐标 p_c（= p_{i_c}；过渡止帧取下一平台的整数坐标）、事件类型 e_c ∈ {grasp, release, transit_start, transit_end, first, last, random}、足迹 F_c、夹爪状态 g^{grip}_c。

### 2.2 关键帧 token
对每个候选 c：
- agentview 帧 → Φ → X^{A}_c ∈ R^{196×768}（**全部候选**）；
- wrist 帧 → Φ → X^{W}_c（**仅 grasp / release 候选**，PI 决定；过渡起止 / 首末 / 随机不取腕部）。
token 构造（两路相同，视角嵌入区分）：
```
K_{c,j} = W_in · X_{c,j}                      # 768 → D_m
        + PE2D(j)                              # 14×14 正弦 2D 位置嵌入，D_m
        + E_type[e_c] + E_view[A|W]            # 可学嵌入
        + MLP_fp(F_c[j])                       # 足迹先验：标量 → D_m（agentview 路；wrist 路 F ≡ 均匀）
```
世界坐标 p_c 不加性进 token，只进 RoPE（§2.3）。
每个候选一个**候选门** g_c = σ(MLP_g([one-hot(e_c); g^{grip}_c; ‖ΔEp‖_{i_c}; mean_j X_{c,j}; frac(p_c)]) + b_g)，**b_g 初值 −2**（KEMO 负偏置）；用法：交叉注意力 logit 对该候选的所有 patch 加 log g_c。随机对照的门权重是论文图 1 的数据。

### 2.3 当前帧 token 与匹配器
当前帧（历史最后一帧）agentview 与 wrist → Φ → X^{A}_t、X^{W}_t；token Q_{t,j} 同 §2.2 构造（无足迹项，E_type = `query`）。
**匹配器** M：2 个块（消融 3），每块 = [各自图内自注意力（当前帧 token 之间；关键帧 token 之间按候选分组）→ 当前 → 关键帧交叉注意力 → FFN]，D_m = 384、8 头、norm_first、dropout 0.1。
交叉注意力带 **世界坐标 RoPE**：query 按 p_t 旋转、key 按 p_c 旋转（前 1/3 维，周期 [0.5, 16]，与 L2 同一实现 `TaskCoordRoPE`），使当前 patch 优先与"当前 / 下一个关键帧"对应；sink 不设（慢通路可被门整体关闭，见 §2.5）。
视角配对：当前 agentview token 只与关键帧 agentview token 交叉；当前 wrist token 只与关键帧 wrist token 交叉（跨视角对应留作消融）。

### 2.4 显式对应读出（dual-softmax，可微）
对匹配器输出的当前 token Q' 与关键帧 token K'（同视角）：
- 相似度 S_{c}[u, v] = ⟨Q'_u, K'_{c,v}⟩ / τ（τ = 0.1，可学 log τ），u 为当前 patch、v 为候选 c 的 patch；
- dual-softmax：P_c[u, v] = softmax_u(S_c[·, v]) · softmax_v(S_c[u, ·])（LoFTR / IMOP）；
- **目标区域权重** ω_{c,v} = softmax_v(α · F_c[v] + β · a_{c,v})，a_{c,v} = 候选门加权后匹配器最后一层对 patch v 的平均注意力（学出来的"示范里哪块是对象"），α、β 可学，初值 α = 2、β = 0；
- 每个候选 c 的**期望当前位置** m_c = Σ_u Σ_v P_c[u,v] ω_{c,v} x_u / Σ_u Σ_v P_c[u,v] ω_{c,v}（x_u ∈ [0,1]² 为 patch 中心），**置信度** κ_c = Σ_u Σ_v P_c[u,v] ω_{c,v}（∈ [0, 1]）；
- 读出向量 r_c = [Fourier_8(m_c); κ_c; one-hot(e_c); g_c] → MLP_r → D（每候选一个），按候选类型分组最多保留 grasp / release / transit_start / transit_end 各 1 个（取 κ·g 最大者）+ 1 个 `random` 组汇总 → **R ≤ 5 个显式对应 token**。
wrist 路同样读出（m 在腕部图像坐标系中，意义是"对准程度"）。

### 2.5 Perceiver 读出与零初始化接入
- K_s = 4 个可学 query 对匹配器输出的当前 token（agentview + wrist 拼接）做 2 层交叉注意力（Perceiver Resampler / Q-Former 式）→ Z ∈ R^{4×D}。
- **接入**（P7）：U-Net global cond = [L2 的 22 个 token（12 编码 + 10 原始）; γ_1 ⊙ Z; γ_2 ⊙ MLP_r(r_1..R)]，γ_1 = tanh(a_1)、γ_2 = tanh(a_2)，**a_1 = a_2 = 0 初值**（Slow-Fast Arch 的零初始化静态门）；慢通路不进 L2 的解码器，不改它的 12 个 query。第 0 步 cond 的新增维度全为 0 → 策略 = L2（U-Net 第一层对新增输入维度的权重随机初始化但输入为零，数值上等价）。
- 缓存：关键帧 token、F_c、g_c 每个 rollout 算一次；每步新增 = 当前两帧的冻结 Φ 前向 + 匹配器 2 块 + 读出。目标步时 ≤ 1.35× BPP（在空卡上测）。

### 2.6 预算与形状
- 候选上限不设，**patch 预算**设：N_tok = Σ_c N_p(c) ≤ 2,048（agentview + wrist 合计）。超出时按候选数把每帧 196 池化到 49（2×2 平均池化到 7×7，PE2D 相应取 7×7）；不足时保持 196。Chain 两步任务：10 候选 × 196 + 4 wrist × 196 ≈ 2.7k → 自动降到 49 → 686；Combination：6 × 196 + 2 × 196 ≈ 1.6k → 保持 196。
- 匹配器交叉注意力规模：当前 392 token × ≤ 2,048 key，批 100 → 可承受（Vid2Robot 把 0.3M 注意力项称为便宜；我们每样本 ≤ 0.8M，D_m = 384）。

### 2.7 可学 / 冻结
- 冻结：Φ（DINOv3 / DINOv2）、世界 ViT 副本、HSMM、定位器、固定投影。
- 可学（新增）：W_in、PE2D 不学（正弦）、E_type、E_view、MLP_fp、MLP_g（+ b_g）、匹配器 2 块、log τ、α、β、MLP_r、Perceiver query 与其 2 层、a_1、a_2、U-Net 第一层新增输入列。新增参数 ≈ 匹配器 2 × (4·384² + 2·384·1536) ≈ 7M + 读出 ≈ 3M，合计 ≈ 10M（L2 之外）。
- 可学（继承 L2）：内容 ViT、池化、解码器、U-Net、c_t / ψ_t 的 MLP、sink。

### 2.7b 实现决定（Opus A 的 FABLE-REVIEW，Fable 2026-10-18 17:20 PDT 确认；代码 `implementation/ksp11/`，细节在 worklog）
- 匹配器 RoPE 旋转前 16 维（48 维头的 1/3；`matcher_d_rope: 16`），频率表与 L2 相同。
- 过渡足迹：run s..e 取闭区间 i = s−1..e 的 |Ep_{i+1} − Ep_i|，floor 0.1 × max 后归一化；无变化的过渡 → 均匀。
- PE2D = MAE 式 2-D 正弦（14 × 14 参考格的物理坐标；7 × 7 池化格取 2 × 2 块中心）。`ksp11_kf` 块固定 8 个事件槽（超出截断，`n_events` 记总数）。
- ω 的 logit 用最大值归一化的 F̂ 与 â（sum-归一化的足迹每 patch ≈ 1/196，α = 2 否则无作用）；â = 最后一块交叉注意力在头与当前 patch 上的平均，**无梯度**（先验）；α、β 可学。
- 候选门：mean_feat 先 LayerNorm 再投影 64；**末层权重零初始化** → g_c ≡ σ(−2) 起步；grip 输入 = prompt 自己的夹爪指令在该帧；‖ΔEp‖ = 该 chunk 的前向世界 patch 变化均值（prompt 内最大值归一化）；一个候选一个门（agentview / wrist 共用）。
- MLP_fp 权重与偏置都零初始化；E_type / E_view ~ N(0, 0.02)；可学温度 τ = exp(log τ) ≥ 0.01；dual-softmax 在 float32 下算。
- 显式槽：每视角固定 5 槽（4 类事件 + random 汇总），缺失的类为 0 向量（cond 里 0 槽 ≡ 类缺失，r_c 含 one-hot 与 κ 故非零槽不可能为 0）；κ 截到 [0, 1]。
- Perceiver 上下文 = 匹配器输出的当前 token（两视角拼接，D_m → D），不含关键帧 token。
- 慢通路随机流独立（种子 = initial_seed + 常数 + 7919·rank），训练增强（RandomCrop 0.95 + ColorJitter）是慢通路自己的一次抽样（P7）；当前帧 = `receding[key][:, −1]`。
- 关键帧图像：夹爪事件帧 = 源示范在事件步的原生帧（B 读取，`ksp11_kf` 块随 prompt 传递；训练与评测同一构造器 `ksp11.eval.keyframe_block`）；其余候选 = prompt 已有的 1 Hz 帧。增强后找不到源 chunk 的事件跳过（speed 2.0 会丢事件 chunk；第二批再定）。
- 消融语义：`gate_init: one` = tanh 门与候选门都固定 1；`footprint_prior: off` = α 固定 0 且不建 MLP_fp；`kf_wrist: none` = 慢通路完全无腕部（含当前腕部 token）。
- 权重文件缺失时 Φ 无权重构建并由 checkpoint 填充（评测机不需要权重文件；训练第一次前向报错）。

### 2.8 和 SynthICL / KEMO / Vid2Robot 的逐项差异（写进论文的对照表）
| | SynthICL | KEMO | Vid2Robot | v11 |
|---|---|---|---|---|
| prompt 带动作 | 否 | （历史记忆，非 prompt） | 否（视频） | 是（BPP 20 步 chunk） |
| 关键帧 | 启发式（夹爪 / 低速 / 首帧） | 关节速度极小 + DINO 去重 | 均匀 16 帧 | 事件候选 + 随机对照 + 学的门 |
| 空间读取 | patch 交叉注意力 + 子目标图辅助损失 | 门控 patch 交叉注意力 | Perceiver 64 latent 融合 | LoFTR 式匹配器 + dual-softmax 显式坐标 + 世界足迹先验 |
| 时间索引 | 无 | 无 | 无 | 世界坐标 RoPE（L2） |
| 同款物体 | 承认失败 | — | — | 足迹 + 上下文（§2.4 ω） |
| 第 0 步等于基线 | 否 | 门（负偏置） | 否 | 是（tanh 零初始化 + 负偏置门） |

---

### 2.9 v11.1 — 显式对应：冻结特征 + 正确的足迹 + 对应监督（Fable 2026-10-19 10:00 PDT，PI 已批方向与辅助损失后备）
**诊断。** (1) `K11_P1_screen(_zw).md`：显式对应从未形成，κ = 均匀下限（7 × 7 池化下 1/49）；原因 = 冻结 DINO 特征先过随机 W_in + 2 块随机 Transformer（各向异性，
τ = 0.1 的 dual-softmax 近乎均匀），且唯一训练信号是扩散损失，反传到 196 × 196 的匹配矩阵太弱；显式槽于是是噪声，网络经 g 唯一的"绝对值"通路（MLP_r 的输入）把它关掉。
(2) `K11_D3_correspondence.md`：冻结 DINOv3 的 dual-softmax 在 agentview 上也不定位物体——但该测试并未测到设计意图：**grasp / release 候选的足迹 ω 恒为均匀**（§2.1 的
足迹只给 transit 类，且 floor 0.1 × max 后 196 块背景把物体淹没），所以测的是"整图对整图"，质量自然落在背景 / 显眼物体上；另外 224 px 下 16 px 的 patch 对
LIBERO 里 10–30 px 的物体太粗，关键帧里夹爪又遮住物体。

**修正后的显式通路（替换 §2.1 足迹、§2.3 匹配器 → §2.4 的输入）。**
- **足迹（修正）**：过渡 run s..e 的逐步变化 D_i = |Ep_{i+1} − Ep_i|（i = s−1..e，世界层 14 × 14）。F_early = D_{s−1} + D_s（物体离开原位的区域），F_late = D_{e−1} + D_e
  （物体到达的区域）。分配：grasp（原生步 g）→ g 之后开始的第一个过渡 run 的 F_early；release → 结束于 release 之前的最后一个 run 的 F_late；transit_start →
  本 run 的 F_early；transit_end → F_late；其余均匀。**无 floor**；F̂ = F / max F；ω = softmax(α F̂)，α = `corr_alpha` = **8**（D3′ 在 {4, 8, 硬掩码 F̂ ≥ 0.25} 里定）。
  腕部关键帧：ω 均匀（DINOBot 式整图最佳伙伴，物体在腕部视角里占主导）。
- **关键帧图像**：agentview 关键帧用与世界层同口径的**无机器人视图**（`corr_key_view: world`；训练 `ds._world.read(uid, steps)`，评测 HDF5 世界键按原生步读；
  1 Hz 候选用 `ksp9_world` 的该 chunk 图），夹爪不再遮物体；腕部关键帧只有原生帧。当前帧 = 原始观测（含机器人）。
- **分辨率**：显式类（grasp / release / transit_start / transit_end，≤ 8 帧 × 2 视角）在 `corr_input` = **448**（28 × 28，8 px patch）下过冻结 Φ，不池化；14 × 14 的足迹最近邻上采样到
  28 × 28。Perceiver 通路仍用 224 + 预算池化。
- **特征**：冻结 Φ 的 patch token，L2 归一化，**不过 W_in / 匹配器 / PE / 类型项**；S = X_cur · X_keyᵀ / τ，τ = `corr_tau` 固定（D3′ 定，预设 0.05）；P = softmax_u ⊙ softmax_v；
  q_u = Σ_v P_uv ω_v；κ = Σ_u q_u；m_soft、m_hard（argmax）、H = 熵(q/κ)、heat = q 池化到 7 × 7（49 维，按 κ 归一）。
- **可训练的对应（替代"冻结"的后备，PI 已批）**：`corr: learned_aux` = 在冻结 token 上加一个残差适配器 A（1 块 Transformer 或 2 层 MLP，输出投影零初始化 → 初始 = 冻结对应），
  由**辅助对应损失**训练：训练时用仿真物体位置（sidecar）投影到当前 agentview 的 patch u*（`tools/ksp11/labels`），L_corr = −log(q_{u*} / κ)，对每个显式候选 × 当前
  行求平均，λ_corr = 1（`train.corr_weight`）；腕部视角不监督。推理不用标签，论文披露。`corr: frozen` = A 关闭（D3′ 决定是否够用）。
- r_c = MLP_r([Fourier₈(m_soft) ; Fourier₈(m_hard) ; κ ; H ; heat₄₉ ; one-hot(kind)])——**g 不再是输入**；槽选择仍按 κ·g，random 汇总按 κ 加权。
- Perceiver 通路不变，但匹配器各块残差分支的输出投影零初始化（`matcher_init: zero_residual`）。接入与 P7 不变（`gate_init: zero_weight`）。
- 开关：`corr: frozen | learned_aux | learned`（learned = v11.0 路径，消融 / SynthICL 对照）、`corr_input`、`corr_key_view`、`corr_tau`、`corr_alpha`、`corr_omega: soft | hard`、
  `matcher_init`、`train.corr_weight`。

**文献位置。** DINOBot（Di Palo & Johns 2024）：DINO-ViT patch 描述子 + Best-Buddies 互最近邻在 224 px 腕部图上对齐当前帧与示范瓶颈帧，再回放——冻结对应给"何处"的直接
先例；MatchingPolicy / MemCorr-DP：冻结匹配器显式对应抗布局偏移；"More Structure, Not More Capacity"：显式 2D 目标；Semantic Correspondence Unified Benchmarking
（2505.18060）：冻结 DINOv2 余弦最近邻即可，分辨率越高越好（224 是最弱档）；SynthICL：子目标图辅助损失 = 训练时空间监督的先例；LoFTR / IMOP：对应需要直接监督。
**论文叙事。** 贡献句不变。"何处"= 关键状态上、由世界变化足迹选定区域的稠密对应（冻结基础模型 + 轻量适配器，训练时用仿真位置监督，推理只看图像）→ 显式坐标 / 热力图
进扩散头。对照：SynthICL 式、`corr: learned`（v11.0）、无足迹、`corr_key_view: raw`、无辅助损失。

### 2.9b v11.1b — 稳健的夹爪事件 + release / transit_end 的"目的地"语义（Fable 2026-10-19 12:05 PDT，依据 D3′ 附录）
**诊断。** (1) D3′ 的 6 条 held-out 示范里有 2 条的第一个 `release` 出现在抓取后 1–2 个 chunk（搬运 run 的开头）：zig-zag
滞回（close_delta = open_delta = 1 cm）把"再抓一次"或"物体在指间打滑 / 转动使宽度上升 ≥ 1 cm"当成了 release；若宽度随后不再回落，
状态已是 open，**真正的 release 反而漏检**。(2) 更大的语义缺口：release / transit_end 候选的关键帧取在 release 时刻（物体已在目的地），
辅助目标 u* = 该物体在**当前帧的像素**——搬运途中这只是在训练"跟着夹爪里的物体走"（本体感知已知），而策略此时需要的是**目的地在哪**。
冻结对应也同理：关键帧足迹里是"目的地上的物体"，与当前帧里（还空着的）目的地外观不一致，只能和夹爪里的物体匹配。

**修正。**
- **事件规则 `kf_event_rule: v11_1`**：close 检测不变（相对上一个 open 平台 `hi` 下降 ≥ δ，onset 回溯）；open 检测改为相对"闭合前的平台"：
  w ≥ lo + max(δ, `kf_grip_open_frac`·(w_open − lo))，`kf_grip_open_frac` = 0.5（张开至少回到平台一半；3 cm 物体打滑 1–2 cm 不算）；
  再按 onset 做**成对去抖**：相邻异类事件 onset 间隔 < `kf_grip_min_dwell`（10 步 = 0.5 s）的一对（re-grip = (release, grasp)，
  失败 / 弹跳抓取 = (grasp, release)）整对删除，反复扫描。`v11_0` = 原规则（可复现旧数值）。默认值待执行者给出 D3′ 6 条示范的宽度轨迹后确认。
- **足迹改按持有区间（`footprint_rule: v11_1b`，修订 12:35 PDT）**：执行者的宽度轨迹证明 D3′ trial 4/5 的早 release 是真的（"turn on the stove" 抓旋钮—拧—松手，无搬运），
  但它暴露了 HSMM 过渡 run 与夹爪事件**不总是一一对应**：旋钮的 grasp/release（chunk 2/3）按"最近的 run"规则被配给了碗的 run。改为：把原生事件按时间配成"抓—放"持有区间
  [c_g, c_r]（`hold_pairs`；未闭合的抓取到 prompt 末尾，无抓取的放开回看 3 chunk），grasp 足迹 = Σ_{i=c_g−1..c_r} e^{−max(i−c_g,0)/τ_h} D_i，release 足迹 =
  Σ_{i=c_g..c_r} e^{−max(c_r−1−i,0)/τ_h} D_i，τ_h = `footprint_tau_hold` = 2 chunk（区间内早的变化归 grasp、晚的归 release；只有一处变化时权重不起作用）；
  transit 类仍用本 run 的 F_early / F_late；`v11_1`（最近 run 规则）/ `v11_0` 可复现。
- **目的地关键帧 `corr_dst_frame: run_start`**：release 的对应关键帧 = 其持有区间**起点 c_g（抓取 chunk）的 1 Hz 世界帧**，transit_end = 本 run 起始 chunk s 的世界帧
  （目的地在物体到达前的样子 = 策略搬运时看到的样子；足迹不变）。Perceiver 通路、腕部关键帧、ksp11_kf 块不变。grasp / transit_start 不变（起点帧 + 当前像素）。
- **目的地监督 `corr_dst_target: next_rest`**：release / transit_end 的 u* = 该物体在当前步之后**下一次静止**时的像素
  （`DemoLabels.next_rest_step`：从当前步起找到下一段运动，再找其后连续 `corr_rest_window` = 20 步位移 < `corr_rest_eps` = 2 mm/步
  的静止起点；之后不再运动 → 末帧）。搬运前 / 搬运中 → 目的地；放下后 → 当前位置（= 目的地）。新增 batch 行 `ksp11_corr_px_dst / _vis_dst`。
- 由此显式槽的 κ 自带"进度"：子任务 1 完成后，grasp₁ 的起点区域已空、release₁ 的目的地已被占，κ 下降；grasp₂ / release₂ 的区域仍与当前帧
  一致，κ 高 → 槽选择（κ·g）自然推进到下一子任务，与 HSMM 的 p 互补。
- 开关：`kf_event_rule`、`kf_grip_open_frac`、`kf_grip_min_dwell`、`footprint_rule: v11_1b | v11_1 | v11_0`、`footprint_tau_hold`、`corr_dst_frame: run_start | event`、
  `corr_dst_target: next_rest | current`、`corr_rest_window`、`corr_rest_eps`；`corr: learned` 强制 `v11_0` / `event` / `current`。实现：Opus M2，分支 `cvpr27-v11-m2`（CPU 154 passed）。验证：D3″（离线：run_start 关键帧 + 目的地像素的
  p_hit，对比 v11.1）与 Screen A（learned_aux，224，ws8 2 ep）。

### 2.10 v11.2（预案，Fable 2026-10-19 12:30 PDT；是否启用看 Screen A 的 knockout / relocation 读数）——让策略头**必须**用显式"何处"
**问题。** 训练时 prompt 示范与当前示范的布局只差 1–4 cm，显式槽 R 给的"物体 / 目的地在当前帧哪里"与 BPP 观测编码器从当前图看到的东西**冗余**：
扩散头没有理由经 R 取信息（F224 早读：g 从 0.119 漂向 0.110，与 V11zw 的 g → 0 同源；冻结对应只有 ≈ 40 % 正确又加重了这点）。即使 Screen A 把对应练准，
头也可能继续忽略 R——测试时物体挪位，观测编码器的特征是分布外的，R 是分布内的（只是坐标），但头没学过走 R 这条路。两项结构性修正：
- **(a) 相对偏移读出**：显式槽输入加 Fourier₈(m − ee_px)（当前帧里匹配位置与末端执行器像素的差；ee_px 由固定 agentview 相机标定投影本体感知得到，
  训练用标签 `ee_px`，评测用同一常数相机矩阵——不是逐 episode 的特权信息）。偏移是图像平面的伺服量：物体挪 Δ，偏移改 −Δ，头可学到跨任务共享的近线性
  伺服律，外推到训练没见过的布局；只给 m 的话头只能记 m → 动作的查表。
- **(b) 当前视图特征 dropout（modality dropout）**：训练时以概率 `obs_dropout` = 0.3 把 BPP 观测编码器的 agentview 特征置零（腕部 + 本体感知保留，
  prompt 通路保留），迫使头在这些样本上经 R（+ prompt）定位；测试时不丢。VIMA / 多模态策略的常规做法，不改评测协议。同时天然给出 knockout 基线。
- 开关：`readout_offset: on|off`、`train.obs_dropout: 0.0`；默认 off / 0（= v11.1b），Screen B = A + 两者。预期：clean 不降（dropout 0.3 对 7 ep 的代价待看），
  relocation 3 / 5 cm 明显高于 V11 tanh ws8 参照，knockout R 时 clean 明显下降（= 头在用）。
- 不做的：把观测编码器整个换成以 m 为中心的 foveated patch 特征（物体中心策略）——改动太大、clean 风险高，留作后备。
- 实现（Opus M3，13:58 PDT 合入，默认关）：偏移特征 = [Fourier₈(m_soft − e); Fourier₈(m_hard − e); m_soft − e; e_valid]（67 维，接在 v11.1b 读出输入之后；关时模块与 v11.1b
  完全一致，检查点可互载）；e 训练取标签 `ee_px`（新 batch 行 `ksp11_ee_px / _vis`），评测用 `predict_action` 传入的原始 `ee_pos` × `corr_camera`（npz，4×4，`labels.py camera`
  校验全集恒定后写出）；dropout 以 forward hook 在 BPP tokenizer 输出上把 agentview token（每个观测步的位置 0 / 5）置零，掩码取自慢通路自己的随机流，
  世界层定位、prompt 侧、对应的当前帧不受影响；日志 `obs_dropout_frac`、`ksp11_e_valid_frac`、`ksp11_e_cam_err_px`。**M3 指出**：dropout 只去掉 BPP 的 agentview token，
  L2 的查询世界 token c_t 与 Perceiver Z（也读当前帧 Φ token）仍看得到当前图——头可能经 Z 而非 R 定位；knockout R / Z / both 三格分辨；若需要，再加同掩码遮 Z 的当前帧输入（默认关）。

### 2.9c v11.1c（Fable 2026-10-19 13:50 PDT，依据 D3″）
D3″：transit_end 改用 run 起点关键帧 + 目的地目标后 p_hit 0.39 → 0.67；release 却 0.28 → 0.06。差别不在关键帧而在足迹：transit_end 用 run 的两行到达变化（F_late，尖锐），
v11_1b 的 release 用持有区间的指数加权和（搬运路径上的中间行与放下后的安静行各占 0.2–0.6 的权重），目的地被稀释。**v11_1c**：grasp / release 若其持有区间内含有过渡 run 的
起点（∈ [c_g, c_r−1]）/ 终点（∈ [c_g+1, c_r]），取该 run 的 F_early / F_late（与 transit 类同），release 的对应关键帧取该 run 起点；区间内无 run（旋钮、推）才退回持有加权和。
开区间端点排除"恰在 release chunk 开始的 run"（D3′ trial 4 的旋钮）。待 D3‴ 确认（release ≥ 0.25）后重启 Screen A。


## 3. 训练

### 3.1 数据与采样（BPP / L2 原样）
BPP 采样：每步一条 prompt（同任务一条示范）+ 同任务其它示范的 (观测, 动作) 对，batch 100 / 卡按任务分组；prompt 节奏增强 p_aug 0.5（pause / speed / retry / mixed，ksp9 `augment` 原样）；世界支路永不增强。低数据协议（每任务 20+5），seed 0，ws6 × 100。

### 3.2 关键帧在增强后的 prompt 里怎么定位
- 夹爪事件在**源示范**的 20 Hz 时间轴上检测（`gripper_events_from_width`）；事件步 → 源 chunk 序号 → 增强后第一个来自该源 chunk 的 chunk（`ksp9_src_chunk`）→ 该 chunk 的世界坐标 p_c。关键帧图像仍取源示范在事件步的原始帧（增强不改变图像内容，只复制 / 跳过 chunk）。
- 过渡起止：Stage 0 在增强后的 prompt 上重新分段（已有），起止 chunk 的首帧直接取自 prompt 的 1 Hz 帧（不另读）。首末、随机对照同样取 prompt 的 1 Hz 帧。
- **只有夹爪事件候选需要额外读原始帧**（每条 prompt ≤ 4–6 帧 × 2 相机，`MaskReader.read(uid, logical_frames)` 路径；评测侧 `libero_rollout` 的 accessor 同样按帧读）。数据集把它们放进 `prompt['metadata']['ksp11_kf']`：`steps`（源步）、`src_chunk`、`kind`（grasp / release）、`agentview`、`wrist`（已按 BPP 的 train / eval 变换处理、CHW float）。

### 3.3 图像变换与特征
关键帧与当前帧进 Φ 前：BPP 该相机的 train 变换（RandomCrop 0.95 + ColorJitter）/ eval 变换（CenterCrop 0.95）→ 缩放到 Φ 的输入尺寸（DINOv3 224；DINOv2 196）→ ImageNet 归一化 → Φ（bf16，no_grad）→ 196 × 768 patch token（去 CLS / register）。不缓存（增强每步不同；每步 100 × 2 帧的冻结前向约 3.5 TFLOPs，可承受）。

### 3.4 损失与优化
- 只有 L_diff（BPP 的 ε-预测 MSE，input_pertub 0.1）。**无对应监督、无门监督、无熵 / 预算正则**（P8：先看门和对应能不能靠动作损失学出来；仿真物体位置标签是披露后的后备，不进第一轮）。
- 优化：BPP 调度原样（AdamW lr 5e-5、wd 1e-6、betas (0.95, 0.999)、cosine、5% warmup、EMA、bf16、clip 0.3）；新增参数进同一优化器组（lr 同解码器；门标量 a_1、a_2、b_g、log τ、α、β 无权重衰减）。
- Chain 7 ep / Combination 13 ep；checkpoint 按 `unseen_test_mean_score`（BPP 协议）；冒烟 `--stop-after-epoch 2`。
- 训练日志每步新增：a_1、a_2（tanh 前）、候选门均值（按类型：grasp / release / transit_start / transit_end / first / last / random）、κ 均值（按类型）、匹配器交叉注意力对各候选类型的质量、patch 预算触发比例、步时分解（Φ 前向 / 匹配器 / 读出）。

### 3.5 回归（P7 的机器检查）
`ksp11_l2_regression`：`slow: on` 的 v11 在初始化状态（a_1 = a_2 = 0）下，固定 batch 的 global cond 的 L2 部分与 `ksp10_L2_B_pooled` 逐元素相同、新增维度全零、损失相同（bf16 容差 2e-2，fp32 1e-6）。`ksp11_bpp_regression` 继承 ksp10 的（全部开关关 + 绝对槽 = BPP R1）。两者必须过才开训练。

## 4. 评测与消融

### 4.1 主表（三模型：v11、L2、BPP R1@256；+ M0_tempo 作增强基线）
Chain 7 ep 与 **Combination 13 ep** 的干净分（held-out 500，`--seed 2 --n-inits 50`）。**基线已跑满（2026-10-18，`results/K10_P1d_spatial.md`、`K11_P0_comb_baseline.md`）**：Chain 7 ep BPP@256 81.8 / M0_tempo 79.4 / L2 81.6；Combination 13 ep BPP@256 61.4 / **M0_tempo 73.0** / L2 66.4（L2 − M0 −6.6 [−10.4, −2.8]）。论文的线 = 三者最高：Chain 81.8、**Combination 73.0**。L2 在 2 ep 的领先跑满后消失（Chain 持平、Combination 落到 M0 之下）→ 快通路基座问题（L2 vs M0_tempo 式）在 v11 的 2 ep 筛选后决定（CORE §7）。

### 4.2 空间轴（C3）
- D2a / D2b / D2c（runbook Phase 1d 定义）。**基线结果（10-18）**：自然 prompt-rollout 布局距离只有 1–4 cm，D2b 对 BPP / M0 / L2 全平（−1.0 / −2.6 / +1.8，CI 含 0），D2a 弱趋势；D2c 整体挪 3 / 5 / 8 cm 三模型一起崩（BPP 69.0 / 44.0 / 11.2，M0 63.4 / 41.6 / 11.2，L2 63.6 / 36.4 / 9.0）。→ D2b 不再是主图；**主图 = relocation 曲线（D2c，v11 加一列）与 Combination 关系条件**；D2a/b 只在 v11 主 checkpoint 上各报一次。
- 偏移档位按文献惯例报告：平移 0 / ≤ 2 / 2–5 / 5–10 / > 10 cm，朝向 0° / ±30° / ±45°（Chain 的自然分布里能覆盖几档就报几档，不够的用 relocation 补）；Near / Far 相对训练支撑。
- P2（中途位移 8 cm）与 relocation 曲线。
- **Combination 关系条件（§5 实现，Phase 2 后）**：地标（盘子 / 目标容器）和它上面的碗一起移 d ∈ {3, 5, 8} cm，干扰碗留在示范里的抓取位置附近。抄轨迹的策略会抓干扰碗。注：两只完全相同的碗互换是无操作（画面不变），不是有效条件。
- 对照（必答）：SynthICL 式（v11 去掉 dual-softmax 读出、足迹先验、候选门、匹配器 RoPE，保留 patch 交叉注意力 + Perceiver 读出）；BPP + 当前侧 patch（无 prompt patch）；BPP + 全部 chunk 的 patch（无关键帧选择，预算同 v11）；Instant Policy 只引用其在布局偏移论文中的数字作参照（不复现）。

### 4.3 冗余轴（C2）
D1 的生成器 prompt。**基线结果（10-18，`results/K10_P1d_redundancy.md`）：M0_tempo 对所有类型都在 ±5 内（gate FAIL）；只有原版 BPP@256 被静止帧打伤（pause −13.0、mixed −20.0；detour / hesitate / speed 无影响）；regrasp 未生成。** → 冗余不作为主张；论文里只报 pause / mixed 两列（v11、L2、BPP@256、M0_tempo），作为"节奏增广已解决的问题"的诚实陈述；E0 的 pause_long / speed_0.5 作桥接行。读出：成功、首步 / 条件第二步、taxonomy、慢通路候选门在注入 chunk 上的权重（随机对照 vs 事件）。

### 4.4 消融（2 ep 筛选，Chain，参照 L2 = 61.2；入选 7 ep 看预算）
| 名 | 改动 | 回答 |
|---|---|---|
| v11 | 全开 | — |
| gate_one | tanh 门固定 1、候选门固定 1 | P7 是否必要（预期：早期不稳或塌缩） |
| no_explicit | a_2 冻结 0 | 显式坐标值不值 |
| no_footprint | α 冻结 0 | 世界足迹先验 |
| no_rope_m | 匹配器无 RoPE | "何时"是否帮"何处" |
| no_wrist | wrist patch 关 | 腕部路 |
| synthicl | §4.2 对照 | patch 交叉注意力本身 |
| strided | 候选 = 全部 chunk 首帧，可微 top-k（预算 = 事件候选数 + 2，Gumbel-ST，τ 2.0→0.5，熵 + 冗余项） | 全学候选 vs 事件候选（第二批实现） |
| m3 | 匹配器 3 层 | 深度 |
每行：干净 + P2 + D2b farthest（500 each）+ 门 / κ 统计。

### 4.5 图
图 1：候选门权重按类型（事件 vs 随机）随训练 / 在评测 prompt 上的分布；图 2：dual-softmax 对应热图（关键帧目标区域 → 当前画面）在一次 Combination 试次与一次 P2 试次上；图 3：D2b 远 / 近 prompt 的成功率曲线（v11 / L2 / BPP）；图 4（继承）：注意力随世界进度而非时间。

## 5. 实现映射（给 Opus；逐文件见 `experiments/KSP11_IMPLEMENTATION_BRIEF.md`）
- 新包 `implementation/ksp11/`，**导入** ksp10 / ksp9 不改：`config.py`（L2 开关固定 + v11 开关）、`keyframes.py`（纯 numpy：候选选择、去重、预算、增强映射、足迹）、`spatial.py`（冻结 Φ 加载与前向、变换）、`matcher.py`（token 构造、2 块匹配器、RoPE、dual-softmax 读出、Perceiver 读出、门）、`policy.py`（`KSP11ObsEncoder(KSP10ObsEncoder)`：`compile_prompt` 加关键帧 token 缓存、`read` 加慢通路并拼 cond；`KSP11Policy(KSP10Policy)`：把 `ksp11_kf` 元数据送进 prompt）、`data.py`（数据集子类：夹爪事件检测与原始帧读取）、`eval.py`（trace：a_1 / a_2、候选门、κ、m、类型质量）、`configs/`、`tests/`；`tools/ksp11/train_ksp11.py`、`tools/ksp11/checks/k11_regression.py`、`tools/ksp/eval_run.py` 注册 `--policy-kind ksp11`。
- 开关：`slow: on|off`、`kf_random: 2`、`kf_wrist: grasp_release|none|all`、`spatial_backbone: dinov3_b16|dinov2_b14`、`spatial_weights: <local path>`、`patch_budget: 2048`、`matcher_layers: 2`、`matcher_dim: 384`、`matcher_rope: on|off`、`footprint_prior: on|off`（α 冻结 0 = off）、`explicit_readout: on|off`（a_2 冻结 0 = off）、`perceiver_queries: 4`、`gate_init: zero|one`、`cand_gate: on|off`、`dual_softmax_tau: 0.1`、`kf_candidates: events`（`strided` 第二批）。
- 全部 v11 开关关 + L2 开关 = `ksp10_L2_B_pooled`（回归 §3.5）。

## 6. 时间表（到 11-15；GPU：0414、1012、1010、A100）
| 日期 | 事项 |
|---|---|
| 10-18 | §0–§2 定稿；Opus 写 ksp11（分支 `cvpr27-v11`）；执行器跑 Phase 1d（D1 / D2）|
| 10-19 | Fable 审 diff → 合入 `cvpr27-v10`；执行器 Phase 0（测试 + 两个回归 + 5 步冒烟）；Combination Stage 0 + BPP@256 Comb 13 ep 基线开（6 卡）|
| 10-19–20 | v11 2 ep 筛选（Chain，clean + P2 + D2b farthest）+ gate_one / no_explicit（6 卡 × 3 h 各）；D1 / D2 读数 |
| 10-20–21 | v11 Chain 7 ep（ws6）；v11 Combination 13 ep（另一台 6 卡）|
| 10-22–26 | 评测矩阵（§4.1–§4.3）三模型 × 两套件；7 ep 消融按预算；关系条件实现 + 评测 |
| 10-27–11-05 | 真机（PI）；仿真补齐 |
| 11-05–11-14 | 写作 |
