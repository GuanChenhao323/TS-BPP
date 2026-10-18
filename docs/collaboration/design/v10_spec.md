# v10 规格：世界坐标行为记忆（World-Indexed Behavior Memory，WIBM）— Fable 2026-10-17

> 取代 v9.6 的 A/B 两部分；Stage 0（世界坐标 + 无参数定位器）原样保留。v9 规格 `v9_spec.md` 仍是 Stage 0 与定位器的权威（§15.6–§15.13）。本文件是策略结构（A、B）、训练、评测与时间表的权威。
> 用户授权（2026-10-17 03:51）：全部可改，但 A/B 必须大改、不能像 BPP；无红线但不走捷径；仿真为主、真机小演示；主结果低数据协议先验证，好则主结果也用低数据；截稿 11-15；GPU：1012、0414、A100 有空即用。

---

## 0. 审核结论（博导视角，先说结论）

**一句话。** 方法把示范从"按时间读的序列"改成"按世界进度寻址的记忆"：键是示范者看到的状态，值是示范者做的运动，地址是世界坐标。地址由当前画面无状态地算出来，所以停顿、变速、重试不改变任何地址；扰动把世界退回去，地址也退回去，策略自然重读该读的那段。

**五个判断。**
1. **可行**：Stage 0 整条链已验证（平台召回 ≥0.86、提取器 Jaccard 0.85–0.95、定位 0.877、oracle = 几何 → 定位不是瓶颈、pause_long 不掉点）。剩下的问题被 P2d 收窄到"策略怎么用坐标"，这是结构问题，可修。
2. **合理**：v9 的 A/B 没改（A 是 BPP 原样的池化 token，B 只加了一个全局标量偏置 −β|Δp|，6 层 8 头共用，对称压制前瞻，β 自由长到 2.4–3.8）。这正是 −10 点的来源：第二子任务（放置）需要读"下一个平台的目标构型"，被偏置压掉；平台内所有静止 chunk 的 PE 相同，顺序没了。v10 用**相对坐标注意力**（每层每头学自己的 Δp 几何，含前瞻）替代硬编码偏置，用**段内序号**补回顺序，用**状态键 / 运动值**与**事件 token** 把 A 从"一个池化向量"改成有结构的记忆。
3. **有 insight**：BPP 的注意力图（其 Fig. 5）已经说明策略在做"查找当前位置 + 读下一个里程碑"；但它的位置是时间槽、锚点是绝对位姿。我们把这个隐式查找变成显式结构：**地址 = 世界进度，键 = 状态，值 = 运动**。这是一句能写进摘要的话，也是三张只有本机制才能预测的图的来源（见 §9.4）。
4. **符合直觉**：人看示范也是"东西到了哪一步"（世界）决定"该做哪段"，怎么做看"他从哪个姿态做了什么"（身体）。
5. **SOTA / CVPR 概率**（诚实）：2 ep 阶梯冒烟达 ≥58%（M0_tempo@2ep − 2）的概率约 55%；达标后 7 ep 干净 ≥ BPP R1@256（81.8）约 60%；恢复率（P2–P4）显著优于 BPP 与 M0_tempo 约 70%（这是结构直接针对的量，BPP 只有 10–22% RSR）。综合：**可投稿且主结果成立约 35–40%；highlight 级（干净持平 + 节奏不变 + 恢复大幅领先 + 真机演示）约 20–25%**。比昨晚略高，因为原因已经定位且修法有结构依据。

**不变的东西**：Stage 0（无机器人世界视图、平台 HSMM、p = k + ρ、几何定位器、EMA(3)）、扩散 U-Net、BPP 的训练协议与评测协议、内容 token 含绝对位姿（§15.16）。

---

## 1. 对 v9.6 的诊断（P2d，2026-10-17）

| 事实 | 数字 | 含义 |
|---|---|---|
| 干净 2 ep | 50.0 vs M0_tempo 60.0 / BPP@256 57.6 | −10 点，策略层面 |
| oracle p_t | 49.6 | 定位不是瓶颈 |
| 第一子任务 | 91.2 vs 92.6 / 91.4 | 位姿回填已修 |
| 第二子任务条件成功 | 0.55 vs 0.65–0.69 | 差在"放置"：读下一平台的目标 |
| 按任务 | bowl_on_plate 0.24 vs 0.46/0.50；cream_cheese_on_plate 0.52 vs 0.72/0.68；wine_on_rack 0.22 vs 0.38 | 全是 put X on Y 的第二步 |
| pause_long | 52.2（干净 50.0） | 结构不变性成立 |
| β | 2.41（v9.5 3.81） | 一个平台外 −2.4 logit，两个外 −4.8：前瞻被压 |
| 插入 chunk 注意力 | 0.157 | 共享坐标下重复 chunk 的 softmax 质量随个数涨，不是故障 |

两个结构原因（都在 B，A 未动）：
- **偏置过强且方向对称**：放置目标在下一平台（Δp ≈ +1），被 e^{−2.4} ≈ 0.09× 压制；BPP 可以自由前瞻。
- **平台内盲区**：平台内 p ≡ k，所有静止 chunk PE 相同；接近/对准/抓取的顺序只能靠位姿内容猜。第一平台从固定初始位姿出发所以没事（91%），第二平台起点与物体位置都变，顺序缺失显出来。

结论：不是坐标错，是策略读坐标的方式错。

---

## 2. v10 设计原则

- P1 世界坐标是宏观地址（Stage 0 不变）；策略对地址的使用必须**可学、相对、允许前瞻**。
- P2 策略在"内容查找已经够用"的常见情形下不能比 BPP 弱：所有新增结构要么是**附加信息**，要么是**可学的相对几何**；不再有硬编码的注意力限制。
- P3 平台内的顺序必须存在：段内序号 u（停顿塌缩）。
- P4 A 和 B 有可命名的结构：**状态键 / 运动值 / 事件 token**（A）；**任务坐标 RoPE + 键值配对读取 + 重复质量归一**（B）。
- P5 Stage 1 只有 L_diff（v9.5 的教训），不加辅助损失；结构承担全部工作。
- P6 每个改动一个开关；消融阶梯从"BPP 等价"到"完整 v10"逐级验证（§8）。

---

## 3. 记号与输入（BPP 原样）

- 示范 chunk i = 1..n（n ≤ 50，1 Hz，每 chunk 20 步 @20 Hz）：图像 I_i = {agentview, wrist}（224²，训练时 RandomCrop 0.95 + ColorJitter，评测 CenterCrop 0.95）；本体 q_i = [ee_pos 3, ee_ori rot6d 6, gripper 2] = 11 维；动作 a_i ∈ R^{20×10}（delta：pos 3、rot6d 6、gripper 1；末 chunk 零填充）。
- 当前观测：2 帧历史 × {agentview, wrist, ee_pos, ee_ori, gripper} → BPP 的 10 个 token（每模态一个 token，CLIP ViT-B/16 CLS，低维各自 Linear 投影）。
- 世界支路（v9 §15.13 原样）：无机器人 agentview（仿真隐藏渲染；非特权线 `masked_plate`；真机 SAM2 + 背景板）→ **冻结** CLIP ViT 副本 → 池化 768 维 w_i（L2 归一）+ 14×14 patch 图 → 固定随机投影 16 维（定位度量）。
- Stage 0（v9 §15.6–§15.12 原样）：两态 HSMM → 每条示范 K 个平台（K ≥ 2，不设上限），chunk 的宏观坐标 p_i = k（平台 k 内静止）或 k + ρ_i（平台 k→k+1 的过渡，ρ 为世界弧长比例），p ∈ [0, K−1]。
- 定位器（v9 §15.12 原样，无参数）：当前帧 w_t → 相位 static_t ∈ {0,1}（1-chunk 变化过 HSMM 发射）→ p_t（静止 → 最近平台顶点；变化 → prompt 路径最近点），EMA(3)。训练时对每个 query 在线计算（G-a′ ≥ 0.75）。

D = 768，H = 8，d_h = 96。

---

## 4. A：行为记忆的构造（替换 BPP 的"一个池化 token"）

每个 chunk 产生一个**记忆条目**（键、值），每个平台边界产生一个**事件条目**，外加 4 个 sink。

### 4.1 状态 token s_i（示范者看到什么、身体在哪）
- 输入 5 个模态 token：CLS(agentview_i)、CLS(wrist_i)、Lin(ee_pos_i)、Lin(ee_ori_i)、Lin(gripper_i)（全部复用 BPP `TransformerObsEncoder` 的 key_model_map / key_projection_map，内容 ViT 可训练，lr 同 BPP）。
- `state_pool = AttentionPoolLatent(768, heads 8, mlp_ratio 4, pool_type token)`（新实例，不含动作）→ s_i ∈ R^D。
- 对照 BPP：BPP 把动作也池进同一个 token；我们把动作拿出来做值。

### 4.2 运动 token m_i（示范者从那个状态做了什么）
- 输入：[a_i 展平 200 维（归一化动作）; Δq_i = q_{i+1} − q_i（11 维，归一化本体差；末 chunk 置零）] = 211 维。
- `motion_mlp = Mlp(211 → 768 → 768, GELU)` → m_i ∈ R^D。
- Δq_i 给出 chunk 的净位移（比 20 个 delta 的和更稳），对 UMI 数据同样可得。

### 4.3 事件 token e_k（世界在这一步变了什么）
- 对每个过渡 k−1 → k（k = 1..K−1）：w̄_pre = 平台 k−1 静止 chunk 的 w 均值，w̄_post = 平台 k 静止 chunk 的 w 均值（各 L2 归一）。
- `event_mlp = Mlp(3×768 → 768 → 768)` 作用于 [w̄_pre ; w̄_post ; w̄_post − w̄_pre] → e_k。
- 坐标 p_e = k − 0.5（过渡中点）。事件 token 告诉策略"接下来世界要变成什么"——这是 BPP 完全没有的目标信号，也是 ORION 式"关键帧 = 物体状态变化"的 token 化。
- 事件 token 的输入全部来自冻结的世界支路（无梯度进 ViT 副本）；MLP 可训练。

### 4.4 坐标：宏观 p_i 与段内序号 u_i
- p_i：Stage 0 给出（§3）。
- **u_i ∈ [0,1]（段内位置）**：
  - 过渡 chunk：u_i = ρ_i。
  - 平台 chunk：对平台 k 内的静止 chunk 按时间排序，**把"机器人静止"的连续 run 塌缩成一个**（判据：该 chunk 20 步内 max|Δpos| < `dup_pos_tol`（仿真 1 mm，真机 3 mm）且 |Δgripper| < 0.005；来自 prompt 自己的动作/本体，不看当前观测），得到去重后的名次 r_i ∈ {0..n_distinct−1}，u_i = r_i / max(1, n_distinct − 1)。
  - 这就是"BPP 的时间槽 → 每个平台内重新从 0 开始、停顿塌缩的局部槽"。它不参与定位，只给 prompt 侧顺序。
- `pe_u = Linear(16 → 768)` 作用于 Fourier(u) = [sin(2π f_j u), cos(2π f_j u)]_{j=1..8}，f_j 几何分布于 [0.5, 8]。
- 类型嵌入 `E_type ∈ R^{3×D}`（state / motion / event），可学。

### 4.5 重复计数 n_dup(i)
- 平台内"机器人静止"的连续 run（同 §4.4 判据）长度；非静止 chunk n_dup = 1。
- 用途：注意力 logit 加 −log n_dup(i)（§5.4），使一段 N 个相同 chunk 的总注意力质量等于一个 chunk。
- 这不是去重（所有 chunk 都在、都可读），只是把 softmax 对重复键的线性放大抵消掉。它用的是 prompt 自己的动作，合法。

### 4.6 记忆条目
```
S_i = s_i + E_type[state]  + pe_u(u_i)                  # 键用
M_i = m_i + E_type[motion] + pe_u(u_i)
key_i   = S_i                                            # 按"看到什么"寻址
value_i = S_i + M_i                                      # 读出"从那里做了什么"（含位姿 = 子目标）
key_e = value_e = e_k + E_type[event]                    # 事件条目，p = k − 0.5
sink_j (j=1..4)：可学 (4×D)，键 = 值                        # BPP 原样
```
条目数 = 4 + n + (K−1) ≈ 55（与 BPP 的 54 同量级）。

### 4.7 可选：prompt 自编码器（flag `prompt_self_layers`，默认 2，阶梯 L4 验证）
- 对 token 集 {S_i} ∪ {M_i} ∪ {e_k}（2n + K − 1 个）做 2 层 `TransformerEncoderLayer(768, 8 heads, FFN 3072, norm_first, dropout 0.1)`，自注意力带任务坐标 RoPE（§5.3；S_i 与 M_i 共用 p_i，e_k 用 p_e）；之后按 §4.6 重新配对。
- 作用：让状态 token 吸收邻居（"我之后那个 chunk 要做什么"），弥补 query 侧没有 u_t 的问题。BPP 没有 prompt 自编码（`prompt_encoder_enabled: False`）。

---

## 5. B：相对坐标记忆解码器（替换 BPP 的"绝对槽 + 普通交叉注意力"）

### 5.1 Query token（当前侧）
- BPP 原样 10 个：2 帧 × {agentview CLS, wrist CLS, ee_pos, ee_ori, gripper}。
- **新增 2 个**：
  - 当前世界 token c_t = `world_mlp(768 → 768 → 768)`(w_t)，w_t = 冻结副本对当前无机器人画面的池化特征（L2 归一）。
  - 坐标 token ψ_t = `coord_mlp(18 → 768 → 768)`([Fourier_p(p_t) 16 维（f 几何于 [1/16, 2]）; static_t; ρ_t])。
- 12 个 query 各加可学位置嵌入 `query_pos_emb ∈ R^{12×D}`（BPP 的 `prompt_current_obs_pos_emb` 扩到 12）。

### 5.2 解码器层（×6，D 768，8 头，FFN 3072，norm_first，dropout 0.1；同 BPP 规模）
```
x = x + SelfAttn(LN1(x))                                  # 12 个 query 之间，无 RoPE
x = x + CrossAttnRoPE(LN2(x), keys, values, p_keys, p_t, bias)   # §5.3–5.4
x = x + FFN(LN3(x))
```

### 5.3 任务坐标 RoPE（取代绝对槽与 −β|Δp| 偏置）
- 每头 d_h = 96，其中前 d_rope = 32 维做旋转（16 个频率对），其余 64 维不旋转（纯内容匹配，"partial RoPE"）。
- 频率：周期 λ_j 几何分布于 [0.5, 16]（j = 1..16），ω_j = 2π/λ_j；位置 p 的角度 θ_j(p) = ω_j p。
- q 按 p_t 旋转，key_j 按 p_j 旋转（chunk：p_i；事件：p_e；sink：p_t，即 Δ = 0）。logit = q·k/√d_h 只依赖 Δp = p_j − p_t 与内容。
- 效果：每层每头学自己的 Δp 响应——有的头看 Δp ≈ 0（我在哪），有的看 Δp ∈ (0, 1]（下一个目标），有的看 Δp < 0（回看）。没有 β，没有上限，没有对称压制。v9 的 bias 保留为 flag `bias: off`（消融）。
- 绝对 p 不作为加性 PE 进 key（防"第 15 槽 = 抓取"式捷径）；query 侧有 ψ_t 显式坐标。

### 5.4 键值配对 + 重复归一
- 自定义 `PairedCrossAttention`：K = W_k·key_j，V = W_v·value_j（键值来自不同向量，等价于 Key-Value Memory Network 的寻址/读取分离）。
- logit_j += b_j，b_j = −log n_dup(j)（chunk）/ 0（事件、sink）；flag `dup_norm: on|off`。
- 变长 prompt 的 padding 用布尔 key_padding_mask（BPP 原样）；返回各层各头注意力权重供作图。

### 5.5 输出
- 6 层后得 12 个编码 token；与 10 个原始当前 token 拼接 → 22 × 768 = 16896 维 → `ConditionalUnet1D` 的 global_cond（U-Net 原样：step emb 128，down dims [256, 512, 1024]，kernel 5，FiLM；DDIM 16 步，horizon 16，exec 12）。

### 5.6 参数量
解码器 ≈ 57M（同 BPP）；自编码器 2 层 ≈ 14M；新 MLP/池化 ≈ 4M；U-Net 151M（cond 维度变化只影响第一层）。

---

## 6. 训练

### 6.1 Stage 0（不变，≈20 min/套件）
`ksp9_stage0`：冻结世界 ViT 副本 → 固定投影 → HSMM 拟合（L_seq + L_static + L_inv，p_aug 0.5，partner 匹配）→ 保存 HSMM 参数（σ_s, σ_c, p_pt, p_tp + 发射 MLP）。v10 加载后**冻结**。
理由（写进论文）：两次塌缩结果（§15.13/§15.15）表明分段在动作损失下会退化；PerAct/C2F-ARM/AWE 的关键帧提取同样不是端到端。HSMM 只有 4 个标量 + 一个小 MLP，是"一次拟合的统计分段"，不是学习模块。

### 6.2 Stage 1（端到端，L_diff）
- 可训练：内容 ViT（BPP 的学习率设置）、state_pool、motion_mlp、event_mlp、world_mlp、coord_mlp、E_type、pe_u、query_pos_emb、sink、解码器、（自编码器）、U-Net。
- 冻结：世界 ViT 副本、固定投影、HSMM、定位器（无参数）。
- 损失：BPP 的 ε-预测 MSE（input_pertub 0.1）。无其它损失。
- 数据：BPP 采样（prompt = 同任务一条示范；batch = 同任务其它示范的观测/动作对，batch 100/卡按任务分组）；prompt 节奏增强 p_aug 0.5（pause/speed/retry/mixed，ksp9 原样）；世界支路永不增强（§15.12.A）。
- query 的 p_t、static_t：在线几何定位（ksp9 `read()` 原样，含 query_world_prev 的相位）。可选 flag `pt_jitter`（训练时 p_t 加 N(0, σ²)，默认 off）。
- 调度：BPP 原样（AdamW lr 5e-5，wd 1e-6，betas (0.95, 0.999)，cosine，5% warmup，EMA，bf16，clip 0.3）；Chain 7 ep / Combination 13 ep；checkpoint 按 `unseen_test_mean_score`。冒烟 `--stop-after-epoch 2`。
- 低数据协议先行（每任务 20+5）；若 7 ep 结果达标，主结果即低数据（"更少样例"），并补全量。

### 6.3 回归
`ksp10_bpp_regression`（全部开关关闭 = BPP R1 路径）必须与 `bpp_r1_regression` 在固定 batch 上 bf16 容差内同损失。

---

## 7. 推理（每个控制步）
1. 当前无机器人画面（仿真隐藏渲染 / 非特权 plate / 真机 SAM2+板）→ 冻结副本 → w_t（768）、patch 图 → 16 维。
2. 定位器：static_t（1-chunk 变化 vs 上一帧）、p_t（§3）、EMA(3)、ρ_t。
3. query：10 个当前 token + c_t + ψ_t；记忆键值与事件 token **每次 rollout 只算一次**（BPP 原样缓存）。
4. 解码器（RoPE 角 p_t）→ 22 token → U-Net DDIM 16 步 → 16 步动作，执行 12 步。
5. 日志：p_t、static_t、各层注意力（对 chunk / 事件 / sink 的质量）、ksp10_K。
步时目标 ≤ 1.25× BPP（在空卡上测）；额外开销 = 一次冻结 ViT 前向 + 12 个 query。

---

## 8. 消融阶梯与判据（Chain，低数据，seed 0，2 ep，held-out 500 回合，`--seed 2 --n-inits 50`）

参照（正式 7 ep 调度的第 2 ep checkpoint，P2d）：BPP R1@256 57.6%，M0_tempo 60.0%；**通过线 58.0%**（M0_tempo − 2），下限 55.6%。

| 阶 | 配置 | 测什么 |
|---|---|---|
| L0 | `ksp10_bpp_regression` | 数值等价 BPP（CPU 测试 + 固定 batch 损失） |
| L1 | `ksp10_L1_A_abspe`：A 全开（键值配对、事件、u、dup-norm），B 关（BPP 绝对槽，无 RoPE，无 c_t/ψ_t） | A 单独是否 ≥ BPP |
| L2 | `ksp10_L2_B_pooled`：B 全开（RoPE(p)、dup-norm、c_t、ψ_t），A 关（BPP 单池化 token，键 = 值） | B 单独是否修好 v9.6 的 −10 |
| L3 | `ksp10_L3_full`：A + B，自编码器关 | 主候选 |
| L4 | `ksp10_L4_full_selfenc`：L3 + 2 层自编码器 | 自编码器是否值得 |

每阶：干净 + pause_long + speed_0.5（各 500）。
**决策规则**（执行者不等 Fable）：
- L3 或 L4 干净 ≥ 58.0 → 取高者为主配置，立即开 Chain 7 ep 主训练（g0–5）；另一台机器同时开 Combination 13 ep。
- 只有 L2 ≥ 58.0 → 主配置 = L2（A 变成消融），同上。
- 都 < 58.0 但最好者 ≥ 54 且 pause/speed 不掉 → 报告 Fable，暂不开主训练。
- 最好者 < 54 → 停，报告。
并行：L1–L4 各占 6 卡 ≈ 3 h；0414 g0–5 + 1012 g0–5 + A100 → 两三阶并行，约 6–8 h 出全部结果。

---

## 9. 评测矩阵与预期

主 checkpoint：v10、BPP R1@256、M0_tempo（Chain 7 ep，Combination 13 ep）。

### 9.1 干净
目标 Chain ≥ 81.8（BPP R1@256）、Comb ≥ 64.2。

### 9.2 节奏扰动 prompt（E0 协议：pause_long / speed_0.5 / mixed / retry）
BPP R1 Chain：63.4 / 64.0 / 70.4 / 81.0（干净 81.4）。预期 v10 ≈ 干净 ±3；M0_tempo 也接近干净——与之持平即可，差异在 §9.3/§9.4。

### 9.3 未见冗余类型（若时间允许，2 条 7 ep 训练）
训练增强只用 {pause, speed}，测 {retry, mixed}：M0_tempo 的不变性来自见过的增强，v10 的来自结构。

### 9.4 恢复（P1–P4，E0 协议；主战场）
BPP R1 Chain：P2 26.8% / P3 17.6% / P4 20.8%（RSR 10.1 / 15.7 / 22.4）。目标 v10：P4（效果反转：抽屉又关上 → 坐标退回平台 0 → 重做第一步）≥ 50%，P2/P3 ≥ 40%，RSR ≥ 40%。三张图：
1. 恢复率 vs 扰动时刻的进度（v10 平坦，BPP/M0 随进度下降）；
2. 插入 chunk 上的注意力质量（v10 ≈ 单 chunk 份额，BPP 偏移）；
3. P4 下的注意力-时间图：v10 的地址回退，BPP 的继续前进。

### 9.5 物体重定位（±5 cm 出 BDDL 区域）
目标 ≥ BPP + 10（若评测条件未实现则在主训练期间实现，否则删）。

### 9.6 定位解耦
oracle p_t 与噪声 σ ∈ {0, 0.1, 0.25, 0.5, 1} 曲线；非特权 `masked_plate` 世界视图下的主 checkpoint 评测（世界支路迁移）。

### 9.7 消融（7 ep，时间允许按优先级）
1. **时间坐标对照 `coord: time`**（最重要的一条）：同一套机器（RoPE、键值配对、query 坐标 token），但坐标换成 BPP 的时钟——p_i = i（chunk 序号），p_t = 已执行的控制步/20（开环时钟），u_i = i/(n−1)，无事件、无 dup-norm，`rope_period_max` 改 128。它回答"是坐标还是机器在起作用"：预期干净相近、pause_long/speed 掉到 BPP 水平、P4 不恢复。
2. 无 RoPE（绝对槽）、无事件、键 = 值（不配对）、无 u、无 dup-norm、无自编码器、无节奏增强（结构单独的不变性）、v9.6（偏置版）。

---

## 10. 时间表（到 11-15）

| 日期 | 事项 |
|---|---|
| 10-17 | 本规格；Opus 写 `ksp10`（分支 `cvpr27-v10`）；CPU 测试；执行者跑 L0 回归 |
| 10-18 | 阶梯 L1–L4 冒烟 + 评测（两三台并行）；按 §8 规则选主配置并开 Chain 7 ep + Combination 13 ep |
| 10-19–20 | 主训练；同时 2 ep 快速消融（§9.7 的 2 ep 版）与非特权 plate 线 |
| 10-21–22 | 评测矩阵（§9.1–9.6）三模型 × 两套件；三张图 |
| 10-23–26 | 7 ep 消融（§9.7 优先级前 4 项）；低数据 vs 全量决定；需要则开全量主训练 |
| 10-27–11-05 | 真机：BPP 与 v10 各 2 任务 × 20（含停顿的 UMI prompt、中途扰动）；sim 数据收尾 |
| 11-05–11-14 | 写作、图、补充材料 |

---

## 11. 风险与预案

| 风险 | 概率 | 预案 |
|---|---|---|
| L3/L4 仍 < 58 | 45% | 看 L1/L2 的归因；若 B 单独过而 A 拖累 → 主配置 L2；若都不过 → 回到 §1 的两个原因之外找（可能是训练时 p_t 噪声 → 开 `pt_jitter` 或训练用 teacher p 的混合） |
| RoPE 连续位置早期不稳 | 低 | partial RoPE、norm_first；必要时 d_rope 16 |
| 键不含动作导致重试歧义 | 低 | 自编码器（L4）让状态吸收邻居；E0 显示 retry 对 BPP 也几乎无影响 |
| 事件 token 被忽略 | 中 | 无害；消融报告 |
| 步时 > 1.25× | 低 | 冻结副本已是最小开销；必要时世界 ViT 用 fp16 + 224→196 |
| 真机平台误检 | 中 | 非特权 plate 线 + `false_changing_on_static` 指标；真机先拍底图再入画 |

---

## 12. 与文献的关系（文献复核报告到达后补全 §12.2）

12.1 已知：BPP v2（arXiv 2606.30457，2026-10-05 改题）把 ICL 行为提示归因于任务多样性与密集感知运动信息；其注意力分析显示"查找当前位置 + 读下一里程碑"——我们把这个隐式过程显式化。PACE（arXiv 2610.07917）：动作/历史驱动的阶段对齐，有状态、保留时间 PE——互补。Key-Value Memory Networks（Miller et al., 2016）：寻址/读取分离的先例。RoPE（Su et al., 2021）：相对位置的旋转实现；我们把位置换成世界坐标。ORION / Sci Rep 2025：物体状态变化定义关键帧（离线规划，无策略坐标）。PerAct/C2F-ARM 关键帧、AWE 路点：机器人中心的分段。Know Thyself / Ag2Manip / Robot-Factored WM：机器人/世界像素分解（用于迁移，不用于索引）。

### 12.2 第三轮文献核查（研究代理，2026-10-17 07:40 PDT；全文报告在对话记录）
- **结论**：组合新、组件各有先例；没有先例"用世界状态变化构造示范坐标并作为 prompt 的位置编码/注意力几何 + 从无机器人视图无状态定位"。审稿人最可能的两句话："TCC + 抠图"、"PACE 已经在同一基准上涨了"。
- **十大威胁（按序）**：PACE（2610.07917：同基线同基准，有状态进度对齐，Chain 88.9→94.0、Comb 79.1→83.3）；ORION（2405.20321：物体关键点变点 → 关键帧，观测匹配关键帧；模块化规划器）；HOST（2607.20033：单段人类视频的"任务进度流形"，预测未来观测）；BPP v2 自身（策略已隐式做里程碑查找）；Rewind-IL（2604.16683：示范检查点特征库，物理回退）；Instant Policy（2411.12633：图扩散，隐式阶段感知与扰动鲁棒）；TCC（1904.07846：无状态最近邻对齐）；Ag2Manip（2404.17521：去主体视图作进度/奖励）；STRAP（2412.15182：S-DTW 对齐）；Vid2Robot（2403.12943：进度感知对齐损失）。
- **必答基线/评测**：BPP + 时间扭曲/停顿增强（M0_tempo，已有）；BPP + 静止块去重（已备）；PACE 只引用并说明；AWE/速度-夹爪关键帧替代平台（机器人中心对照，补入 §9.7 优先级后段）；S-DTW 对齐作"无分段"的节奏不变对照（时间允许）；机器人可见 vs 无机器人特征；RoboRecover 的 LIBERO 子集（2609.28952，1000 个偏差场景）作恢复的外部基准；未见冗余类型（训练只用 pause/speed，测 retry/mixed）——文献里没人做过，可以占住。
- **写作要点**：BPP v1 的 DrawAnything 训练数据本身含变速与噪声（Fig. 10），LIBERO-Gen 没有停顿/变速增强；WARP-RM（2606.28320）独立证明"时间推进不等于任务推进"，可作动机 (1) 的引用；"约 30% UMI 示范不可执行"没有一手来源，论文只能写成我们自己数据的观察（UMI-3D 的 32.5% 是策略试次失败，不是示范）；BPP 的超参（20 步 chunk、50 槽、4 sink、CLIP ViT-B/16）我已从上游代码核实（`libero_defaults.yaml`、`pair_prompt_encoder.yaml`、`libero_policy_dunetp.yaml`）。
- **已采纳的借鉴**：RoPE 连续坐标（§5.3）、键值记忆网络的寻址/读取分离（§5.4）、ALiBi 式距离偏置作为消融（`bias: on`）、GVL 的 Value-Order Correlation 作坐标单调性指标（补入 §9.6）。**未采纳**：TCC 训练的世界编码器（两次塌缩记录；作为未来工作）、PACE 的训练期注意力监督（会把方法变回有监督阶段结构）。
- **必须写的限制**：循环世界状态（取—放回）下无状态定位有歧义；相机扰动（LIBERO-Plus）会打击无机器人 agentview；按原样报告。

---

## 13. 实现映射（给 Opus；细节见 `experiments/KSP10_IMPLEMENTATION_BRIEF.md`）

- 新包 `implementation/ksp10/`，**导入** ksp9 不变的部分（world、plateau、locate、match、augment、data、world_cache、plate），不复制、不修改 ksp9（v9.6 冻结为消融）。
- 新文件：`memory.py`（§4：state_pool、motion_mlp、event_mlp、u、n_dup、条目构造）、`attention.py`（§5.3–5.4：任务坐标 RoPE、PairedCrossAttention、解码器层、可选自编码器）、`policy.py`（`KSP10ObsEncoder(PairPromptObsEncoder)`、`KSP10Policy(DiffusionUnetPolicy)`）、`config.py`（开关）、`configs/`（§8 的 5 个 + 主训练 + Combination）、`tests/`、`eval.py`（扩展 ksp9 的评测开关：日志 p_t/static/注意力质量；P1–P4、oracle/noise、plate 复用）。
- 开关：`mem_split: paired|pooled`、`events: on|off`、`u_pe: on|off`、`dup_norm: on|off`、`rope: task|off`、`prompt_pe: absolute|none`（rope=off 时用 BPP 槽）、`query_world_token: on|off`、`query_coord_token: on|off`、`prompt_self_layers: 0|2`、`bias: off|on`（v9 偏置，消融）、`pt_jitter: 0.0`、`dup_pos_tol_m: 0.001`、`coord: world|time`（§9.7.1 的时间坐标对照；第二批实现，Phase 0 通过后再加）。
- **`coord: time` 的定义（第二批，Fable 2026-10-17）**：prompt 侧 p_i = i（chunk 序号 0..n−1，不看世界）、u_i = i/(n−1)、无事件（events 强制 off）、dup_norm 强制 off；query 侧 p_t = 该样本在其示范里的时间 / 20（训练：query 帧在自己示范中的 chunk 序号，即 BPP 隐含的"同任务示范按时间对齐"；评测：已执行控制步 / 20 的开环时钟，不看世界，EMA 关），static_t ≡ 0、ρ_t = p_t 的小数部分；`rope_period_max` = 128（坐标范围 ~50）；世界支路只为日志保留。其余开关与主配置相同。它回答"是世界坐标还是机器在起作用"。
- 全部开关关闭 + `prompt_pe: absolute` + `prompt_proprio: absolute` = BPP R1 路径（`ksp10_bpp_regression`）。

---

## 14. 阶梯第一批结果与混合方案（Fable 2026-10-17 17:00 PDT）

### 14.1 证据（全部 2 ep，held-out Chain，500 回合）
| 配置 | 位置索引 | 世界项 | 干净 | pause_long − 干净 |
|---|---|---|---|---|
| M0_tempo（BPP + 增强） | 绝对槽 | 无 | **60.0** | −1.4 |
| abs-PE + bias（v9.6 架构，2×2） | 绝对槽 | −β‖Δp‖ | **60.8** | −1.4 |
| BPP R1@256（无增强） | 绝对槽 | 无 | 57.6 | **−11.6** |
| v9.6 | 任务坐标 PE | −β‖Δp‖ | 50.0 | +2.2 |
| PE-only（2×2） | 任务坐标 PE | 无 | 43.8 | −1.0 |
| **L3（v10 全开）** | 任务坐标 RoPE | RoPE | **52.0** | −0.2（speed_0.5 +1.2） |
| L4（L3 + 2 层自编码器） | 同上 | 同上 | 0.6（评测时注意力 99.9% 在 sink） | — |

读法：
1. **把绝对槽换掉是错的**（对 LIBERO-Gen）：任务坐标作为唯一位置索引损失 8–16 点；换成 RoPE 只追回 2 点。原因不是坐标错——oracle p_t 早已证明定位够用——而是 LIBERO-Gen 的示范是**脚本生成、节奏一致**的，BPP 的槽序号在这里本身就是一个近乎完美、且比我们更细（每个 chunk 唯一）的阶段索引：slot k ≈ phase k。世界坐标在平台内是常数，粗于它。
2. **世界项叠加在绝对槽上是中性偏正的**（60.8 vs 60.0）：它不伤干净成绩。
3. **节奏鲁棒性在 LIBERO 上完全由增强提供**：所有带增强的格子 pause_long 都只掉 ≤ 1.4，包括 M0_tempo。"结构带来不变性"在 LIBERO 的干净/节奏评测里没有可测的增量；只有无增强对照（`p_aug 0`）能展示它，而那不是论文主表。
4. L3 的差距集中在 put X on plate 一类（−14 到 −28）：放置目标要读"过渡末端/下一平台"的 chunk，在槽空间里它是一个稳定的序号，在世界坐标里要靠内容在平台内分辨——这就是平台内盲区的代价，u_i 没有补够。
5. L4：自编码器让记忆在评测时完全不可读（训练 loss 正常）。自编码器出主线；是否路径不一致由执行者 20 分钟诊断决定，优先级低。

### 14.2 决定：混合索引（Hybrid）
- **保留 BPP 的 50 个绝对槽作为细索引**（加在键上，值经 S 带一次），**世界坐标作为相对项叠加**（RoPE 或 v9 偏置），A 的记忆结构（状态键/运动值、事件、u、dup-norm）和 query 侧的世界/坐标 token 保留。两个候选：`ksp10_H_rope`（槽 + RoPE）、`ksp10_H_bias`（槽 + −β‖Δp‖，2×2 已证中性）。
- 故事随之改写（诚实版）：**"时钟在世界与它一致时是好索引；我们保留时钟，加一个由世界锚定的相对索引，在世界偏离（扰动）或节奏偏离（人手示范）时把读取拉回正确的地方。"** 组件层面仍与 BPP 大不相同（记忆结构 + 相对世界索引 + 无状态定位 + 事件 token）；"替代时钟"的提法放弃。
- 论文的主张必须来自时钟失效的地方：**P1–P4 扰动恢复**（时钟继续前进、世界坐标退回）、未见冗余类型、真机人手 prompt。干净成绩目标仍是不输 BPP（混合已有 60.8 的证据）。

### 14.3 决定性实验（今晚，优先级最高，用已有的 2 ep checkpoint，不需训练）
- abs-PE + bias（cvpr27-dev 的 2×2 checkpoint）、M0_tempo@2ep、BPP R1@256@2ep 三者的 **P4、P2**（之后 P3）：500 回合，RSR 与恢复用时。这是"世界坐标到底买到了什么"的直接回答。预期：abs-PE + bias 的 P4 ≫ M0_tempo（时钟不会退回，坐标会）。若没有差别，世界坐标在 LIBERO-Gen 上没有可测收益，这条线在仿真上失败，只能寄望真机——那时要重新评估是否投稿。
- 注意力校准：BPP@256@2ep 与 M0_tempo@2ep 的 sink/chunk 质量（50 个干净 trial），判断 L3 的 sink 0.75 是否异常。

### 14.4 阶梯续跑
- L2、L1 按队列跑完（L1 = A + 绝对槽，告诉我们记忆结构本身是否中性；L2 基本等于 v9.6 的 RoPE 版）。
- 之后立刻跑 `ksp10_H_rope`、`ksp10_H_bias`（各 3 h，ws6），通过线 58.0 不变。主配置 = {H_rope, H_bias, L1} 中过线最高者；若 A 的结构（L1/H）比 abs-PE + bias 低 ≥ 3 点，主配置退为 abs-PE + bias（ksp9 代码），A 的结构作为消融报告——用数据决定，不按偏好。
- `coord: time` 对照不再需要（2×2 已经是它）。

---

## 15. v10.1：世界-自我双层坐标（ego-world coordinate）——补平台内盲区（Fable 2026-10-17 18:00 PDT）

### 15.0 先承认两件事
- BPP 的 B 早就读腕部相机：prompt 的每个 chunk token 池化了 [agentview CLS, **wrist CLS**, 位姿, 朝向, 夹爪, 动作]，当前侧 query 里也有 wrist CLS。v10 的状态 token 同样含 wrist CLS。所以"内容"里一直有腕部画面；BPP 缺的（我们也缺的）是把它当**坐标**用。
- BPP 的 `prompt_pos_emb`（50 × 768 可学绝对槽）提供了平台内顺序和每个 chunk 的唯一身份。我在 v9/v10 里知道它存在却低估了策略对它的依赖（以为内容匹配能自己学出顺序）；2×2 把这个代价测成了 11–16 点。v10.1 用腕部视野的变化量把顺序补回来，**不用时钟、不用本体**。

### 15.1 定义
- 腕部流：prompt 的腕部图像 `eye_in_hand_rgb`（不遮，手指可见；UMI 与真机同一相机）→ **确定性变换**（该相机 key 的评测变换 `key_eval_transform_map[ego_key]`，永不增强）→ CLIP 归一化 → **冻结 ViT 副本** `ksp9_world_vit`（构造时从 agentview 内容 ViT 深拷贝的 CLIP 初始权重；BPP 两个相机的 ViT 都从同一 CLIP 初始化，所以它就是"冻结 CLIP 看腕部图"）→ LayerNorm 后的 CLS e_i（768）+ patch 图 Ep_i（196 × 768），与 `_world_from_tokens` 的 WorldFeatures 路径同样处理。腕部流永远在线计算（不走 world_cache）。
- 自我度量（与世界支路 §15.12.B 同配方，按平台各自加权）：对平台 k 的 chunk 集 I_k，权重 w_k = `patch_change_weights(Ep[I_k])`（该平台自己的腕部变化图），嵌入 ε_i = `task_weighted_embed(Ep_i, R, w_k)`（R = 同一个固定投影 768→16）。消融 `ego_metric: pooled`（直接用 e_i）。
- **平台内进度 η_i**：平台 k 的 chunk 按时间排成折线 [ε_{s_k}, …, ε_{e_k}]，η_i = 从 s_k 到 i 的累计弧长 / 平台总弧长（总弧长 0 → 全 0；单 chunk 平台 η = 0）。停顿 chunk 腕部不动 → 增量 0 → 与前一 chunk 同 η；变速 = 同一曲线重采样 → 同画面同 η。
- **坐标**（`coord_scheme: ego_world`）：平台 k 内 p_i = 2k + η_i；过渡 k→k+1 内 p_i = 2k + 1 + ρ_i（ρ 仍是世界弧长）；事件 token p_e = 2k + 1.5；p ∈ [0, 2K − 1]，边界处连续（平台末 η=1 → 2k+1 = 过渡起点；过渡末 ρ=1 → 2k+2 = 下一平台起点）。RoPE 周期 [0.5, 32]；坐标 token 的 Fourier 周期同样 [0.5, 32]。`coord_scheme: world` = v10 原样（L3），保留作对照。
- u（段内分数，加性 PE）：= η（平台）或 ρ（过渡），替代去重名次；dup-norm 不变。

### 15.2 定位（无状态，每步）
1. 世界层不变：当前无机器人画面 → static_t；静止 → 最近平台顶点 k；变化 → 过渡折线最近点 (k, ρ_t)。
2. 静止行：当前腕部画面 → 同一确定性变换 → 冻结副本 → 用平台 k 的权重 w_k 嵌入 → `_nearest_on_polyline`(ε_t, 平台 k 折线, pv = η 顶点值) → η_t；p_t = 2k + η_t。
3. 变化行：p_t = 2k + 1 + ρ_t。
4. 几何定位器本来就无状态（v9.6 起 p_t 不过 EMA；EMA 只在比较器路径），v10.1 不加任何状态；ψ_t 的输入仍是 [Fourier(p_t); static_t; frac_t]（维度不变），frac_t = η_t（静止行）或 ρ_t（变化行）。腕部最近点距离 d_ego 只进 trace（诊断），不进网络。
5. 训练时 query 行同样在线算：static_t 来自 `online_static`（数据管线已经给 `ksp9_query_world_prev` / `has_prev`，首块视为静止），query 腕部图 = 历史最后一帧，确定性变换，一次冻结 ViT 前向/步。`pt_jitter` 的裁剪上界改为 2K − 1；评测控制 `pt_override` / `pt_noise_sigma` 是世界坐标单位的诊断，在 ego_world 下直接报错（不换算）。
6. 事件 token 的坐标：边界 k−1→k（k = 1..K−1）的事件在 2k − 0.5（= 前一平台 k' = k−1 的 2k' + 1.5，§15.1）。

### 15.3 不变的东西
Stage 0（HSMM、K、ρ）、记忆结构（状态键/运动值、事件、dup-norm）、RoPE 机制、Stage 1 只有 L_diff、冻结副本、BPP 调度与协议。没有任何新的可学习坐标部件 → 没有新的塌缩入口。

### 15.4 建前检查 G-a(η)（1 卡 20 分钟，训练前必过）
在 R1 低数据示范上：(a) 平台内 η 与时间的 Spearman ≥ 0.9（干净脚本示范应近似线性）；(b) 插入停顿后原 chunk 的 η 变化 ≤ 0.05；(c) 0.5×/2× 重采样后对应帧 η 差 ≤ 0.1；(d) **跨示范定位**：同任务两条示范，把 B 的平台 k 腕部帧投到 A 的平台 k 折线上，frac(|η_B(投影) − η_B(自身)| ≤ 0.25) ≥ 0.8。(d) 不过 → 先换 `ego_metric: pooled`，再不过 → 备选 ②（VAVA 微调腕部编码器），不开训练。
**重跑结果与修正（2026-10-18 00:50 PDT）**：按内部/边缘拆分后，(b) 的偏移全在平台**内部**（边缘 p90 = 0，内部 p90 0.14–0.16，中位 0.02–0.03），(c) 内外都偏（speed_0.5 内部 p90 0.19–0.21；speed_2 内部 p90 0.37–0.48）。我之前"边缘抖动"的预测是错的：边缘 chunk 的 η 按定义钉在 0 和 1，任何归一化总长的变化都表现为内部偏移。现在最符合数字的机制是**子 chunk 尺度的特征粗糙度**：停顿 chunk 重复的是前一 chunk 最后一步的帧（第 39 帧，不是第 20 帧），在第 40 帧旁边多了一个近重复顶点，|20→39| + |39→40| > |20→40|，总长（归一化分母）变大；变速改变顶点密度，折线长度随采样密度变（speed_2 顶点减半最差）。(d) 两个度量都过（pooled 0.877 更好），E_pooled 照训。修法：在 ε-简化折线（Douglas–Peucker，ε = `ego_simplify_rel` × 平台顶点的 RMS 离散度）上量弧长，被丢顶点按在所在弦上的投影插值；默认 0（不改变在训的 E），由 `k10_eta_check.py --simplify-rel 0,0.1,0.2,0.3,0.5` 在真实特征上扫描后选值。合成探针显示：粗糙度远小于曲率尺度时有效，相当时效果有限——所以以真实特征的扫描为准；若 E_pooled 的 pause/speed 评测不掉，这项只是打磨。
**判据语义（2026-10-17 21:40 PDT 明确）**：关卡 = (d)（跨示范投影 = 推理时的真实用法）；(a)–(c) 是稳定性诊断，(b)/(c) 按平台**内部** chunk 的 p90 判（≤ 0.05 / ≤ 0.1），边缘 chunk（平台首尾，HSMM 重分段时 ±1 chunk 抖动）单独报告——那是世界层自己的抖动，`coord_scheme: world` 同样有。首轮结果：(a) 过（Spearman 1.000）；(b)/(c) 按"每条示范的最大偏移"不过（0.119 / 0.263 / 0.178），但全部 chunk 的中位偏移 0.021 / 0.000；(d) 过（task_weighted 0.806，pooled 0.877，|Δ| 中位 0.137 / 0.084）。

### 15.5 配置与判据
- `ksp10_E_full` = **L2**（见 §16，2026-10-17 20:40 PDT 改基：原为 L3）+ `coord_scheme: ego_world` + 周期 32；`ksp10_E_pooled`（ego_metric pooled）消融。2 ep 冒烟，通过线 58.0（M0_tempo@2ep − 2），同时看 pause_long / speed_0.5。
- 判读：E_full ≥ 58 → 主配置，开主训练（ws6）；52 < E_full < 58 且 H_rope ≥ 58 → 顺序确实是缺口、η 的精度不够 → 走备选 ②/④；E_full ≤ 52 → η 没起作用，回看 G-a(η) 的 (d)。


---

## 16. 阶梯补全后的修正（Fable 2026-10-17 20:40 PDT）：L3 的差距来自 A，不是来自丢掉绝对槽

### 16.1 新证据
- **L2（只有 B：BPP 池化 chunk token（key = value）、无事件、无 u，任务坐标 RoPE + dup-norm + c_t / ψ_t，`prompt_pe: none`）= 61.2**（Chain 低数据 2 ep，held-out 500）；M0_tempo 60.0，BPP@256 57.6，L3 52.0，L4 0.6。
- L3 的注意力：sink 0.75 + 事件 0.14，chunk 只有 0.11（BPP 0.61、M0 0.53 在 chunk 上）。解码器几乎不读 L3 的记忆。
- 恢复（2 ep，各 500）：P2（目标位移 8 cm）abs-PE+bias 23.4 > M0 18.6 ≈ BPP 17.6（+4.8 [+1.0, +8.6]）；P3 / P4 世界项无帮助（−2.4 / −5.0 对 M0）；L3 P4 14.4 / P3 11.4，与时钟模型无差别；三者重定位时间相同。

### 16.2 修正 §14 的诊断
§14 说"把绝对槽换成任务坐标丢了平台内顺序与身份，代价 8–16 点"——这是从 v9.6 的 2×2 推出来的（v9 的**加性**任务 PE + 全局偏置确实比绝对槽差 16 点）。L2 证明 **v10 的 B（相对 RoPE + 坐标 query token）不需要绝对槽就能持平增强后的 BPP**。L3 比 L2 低 9.2 点，二者只差 A：成对键/值（键 = 无动作的状态 token，值 = 状态 + 新 MLP 的运动 token）、事件 token（新 MLP，输入是单位化向量 → 早期近乎常量 → 行为像额外的 sink）、u_pe。注意力数字支持这个读法：A 的记忆不可读，解码器退到 sink，L4 的自编码器把这一点推到极端。
我在 §14 的错误：把 v9.6 2×2 的结论直接搬到了 v10 的 B 上，没等 L2 就定了"槽"的诊断。v10.1 的自我层因此被建在了错误的前提上——它不是为干净任务"补差距"所必需的。

### 16.3 v10.1 的位置（不撤，改用途）
自我层不再是"修干净差距"的部件，它的价值在：(i) 真机 iPhUMI prompt 只有腕部相机，世界层弱或不存在时它是唯一坐标；(ii) 平台内冗余（再抓取、绕路）世界状态不变，只有腕部坐标能区分"第一次"和"重试"；(iii) 对 P2 类扰动世界项有用（+4.8），自我层不该破坏它。`ksp10_E_full` 改基到 L2；判据改为"E ≥ L2 − 2（干净）且 pause / speed 不掉、P2 不掉"，赢点在真机与冗余 prompt，不在仿真干净分。

### 16.4 决定
1. **主配置 = L2 的开关**（Phase 1 规则 b）。立刻开 Chain 7 ep（ws6）；Combination 13 ep 随后。
2. 取消 1b.3（L3 → 4 ep）。H_rope、L1 降为低优先级诊断（L1 回答"A 加上槽是否也坏"）。
3. A 的三个部件在 L2 上各做一个 2 ep 消融（成对键/值 only、事件 only、u_pe only），找出哪个有害、哪个中性——主线之外，有空卡再跑。
4. E_full（L2 基）：G-a(η) → 冒烟 → 2 ep，比 L2：干净 ≥ 59.2、pause / speed ≤ −3、P2 ≥ L2 − 2 → 进 Combination 与真机线；否则 E 只去真机。
5. 恢复的论文表述改为"世界状态扰动（P2 类）"，P3 / P4 作为局限如实报告（从未见过的位姿重做，训练数据不含）。
6. §14 的"决定性测试"结论：显式坐标不是恢复的瓶颈；BPP 本来就按内容重定位。
