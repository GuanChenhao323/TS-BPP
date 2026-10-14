# Design v3 (Fable, 2026-10-11 ~09:20): KSP-CLG (Compile–Locate–Ground) — major redesign of BPP (a)(b), (c) unchanged

Status: proposal after the user asked for a MAJOR redesign of BPP parts (a) and (b) (2026-10-11 09:15). Under review.
Fable hand-back preserved below (Chinese).

（(c) ConditionalUnet1D/FiLM/DDIM/horizon 16/exec 12 不变，只扩展其条件输入维度且新增列零初始化。v2 的 KSP 组件（scorer、预算门、ordinal PE、反事实数据、feasibility mask）全部保留，成为新 (a) 的内部件。代码事实已在 upstream @96294c3 核对。）

## 0. 两条新核实的约束
1. UMI 观测集（config/task/umi.yaml、umi_prompt.yaml）：camera_right_main_rgb + camera_right_ultrawide_rgb（两路都是腕部 iPhone 相机）、gripper_right_eef_pos/rot（obs_pose_repr: relative，且在 prompt 中 prompt_type: ignore，只用于算 prompt 动作）、gripper_right_gripper_width（prompt 中保留）；动作 action_pose_repr: relative，prompt_relative_to: last。没有第三人称相机，prompt 没有绝对位姿。新 (a)(b) 不能依赖 agentview 或绝对位姿；腕部视角 + 夹爪宽度 + 相对位姿/动作为公分母。
2. ViT patch token 已在手：TransformerObsEncoder 以 global_pool='' 运行 timm vit_base_patch16_clip_224，aggregate_feature 仅取 feature[:, [0]]（CLS）；feature_aggregation=None 即得 (B, 1+196, 768)。LIBERO 图像 224×224（128 上采样），每相机 14×14 patch；两相机各一个 ViT-B（share_rgb_model: False），prompt 与当前观测共享 ViT。global_cond = flatten(10 当前 + 10 cross-attended) = 15360 维，cond_predict_scale: True。

## 1. 核心洞见与架构故事
一句话：一条示范应被编译成少数几个空间上有落点的 key state（必须成立的世界/夹爪构型）加上它们之间的净过渡，而不是一串按秒索引的快照；执行时策略先用当前观测与自己已达成的 key 记忆定位下一个 key，再在当前场景中把这个 key 的内容落地到 patch 级对应位置，最后由不变的扩散解码器生成到达它的动作。三个动词 = 三个模块：Compile（新 a）、Locate + Ground（新 b）、Act（c 不变）。
目标 1：Compile 把 transit 压成"净过渡"token，key 只保留 embodiment 无关信息（腕部视角 + 相对接近几何 + 夹爪）；feasibility mask 处理 query 侧。目标 2：Locate 把 prompt 的 key 序列与自身历史被同一编译器编译出的"已达成 key"对照；Ground 在当前场景找到下一个 key 的位置。全软、无 FSM。
定位：DINOBot/IMOP/"thousand tasks" 的 retrieve→align→replay 的学习版、闭环版、in-context 版。
Fig. 2：左 Compile（2 Hz 候选 → 共享 ViT → summary token + 7×7 patch bank → 相对位置 temporal encoder → scorer → 预算门；K 个 key 带 rank，相邻 key 之间 transition token）；中 Locate（tgt = 10 当前 token + M 记忆 token → 复用 6 层解码器 → K 路进度 q）；右 Ground（当前 patch 对 key patch bank 做层级 cross-attention，logit 加 τ·log q_k → 热图 → 8 grounded token）；底部 FiLM 条件 = [current; located; grounded]；插图：碗掉落 q 从释放跳回抓取。

## 2. 架构（d=768；n_c 候选数；K 保留 key 数；M 记忆 token 数）
### 2.1 Compile（新 (a)）
- a1 候选帧：stride 10（2 Hz），每候选 = 帧 t_i 观测/本体 + 其后 20 步动作（重叠 50%，复用 action_proj）。可选：key 处 ±0.25 s 细化。解决 A1。
- a2 共享 ViT：CLS+196 patch；CLS 走原 key_projection_map；patch 2×2 avg-pool 成 7×7，同一 projection。bank (n_c, cams, 49, 768)。解决 A2。
- a3 相对动作/接近几何：保留原动作 token；新增 approach token（窗口内 20 步动作积分成相对窗口末位姿的 20×(3+6) 轨迹 → Mlp(180→768)）；新增 temporal-conv token（Conv1d(10→64,k=5) → flatten → Linear→768）。输出投影零初始化。≈0.9M。解决 A3。
- a4 绝对位姿作可丢弃模态：LIBERO ee_pos/ee_ori 以 p=0.3 modality dropout（UMI 本就没有）。
- a5 summary token：原 AttentionPoolLatent 池化 {agent CLS, wrist CLS, ee_pos, ee_ori, gripper, action, approach, tconv} → s_i。
- a6 temporal encoder：2 层 TransformerEncoderLayer(d768, 8 头, FFN 3072, pre-LN)，只用相对位置（每头距离分桶偏置，32 桶），输出投影零初始化 → 初始恒等。≈14M。解决 A4。
- a7 key scorer：[s̃_i; s̃_i−s̃_{i−1}; s̃_{i+1}−s̃_i] → Linear(2304→256) → GELU → Linear(256→1)；偏置 +4。≈0.6M。
- a8 预算门：hard-concrete（β 2/3→1/3，γ −0.1，ζ 1.1），Lagrangian 预算 (1/n_1Hz)Σπ_i ≤ ρ(t)；硬判决 stop-grad 用于 rank/transition。
- a9 ordinal PE：r_i = Σ_{j≤i}k_j − 0.5(1−k_i)；表 E ∈ R^{101×768}，1..50 行由 prompt_pos_emb 初始化，51..100 复制第 50 行。key token = s̃_i + E[r_i] + e_type^key。
- a10 transition token：相邻硬保留 key 之间 [相对 SE(3)（pos 3 + rot6d 6）、Δgripper 1、平均 gripper 1、时长分桶 8（p=0.5 dropout）] → MLP(19→256→768) + E[r_k+0.5] + e_type^trans。≈0.2M。
- 输出 memory 𝒫 = [4 sinks; K keys; K−1 transitions]，patch bank 𝔅 ∈ R^{K×cams×49×768}。推理时缓存一次；训练期软门候选仍在 memory 中、带 b_i 偏置。

### 2.2 Locate（新 (b) 第一层）
- b1 10 个当前 token + prompt_current_obs_pos_emb（复用）。
- b2 记忆 token：机器人自身历史按 1 Hz 切块，用同一编译器（no_grad）编译，scorer top-M（M=4），s̃ + 自身 rank 的 E[·] + e_type^mem，经 Linear(768→768，恒等初始化)；历史动作注入扩散噪声（GMP 做法）；记忆整组 dropout 0.3；当前→记忆自注意力 logit 加可学习 β_mem（初值 −6）。训练时历史特征来自每 epoch 用 EMA 模型 no_grad 刷新的特征缓存（Chain ≈15.5 万 1 Hz chunk）。
- b3 解码器：复用 BPP 6 层；tgt = [10 current; M memory]，memory = 𝒫，float memory_key_padding_mask。输出取 10 个当前 token（15360 维与 BPP 同构）。
- b4 进度读数 q ∈ Δ^K：末层各头、10 当前 token 平均的 K 个 key 列注意力。

### 2.3 Ground（新 (b) 第二层）
- g1 最新一帧两相机 14×14 patch（带梯度）经同一 projection → (B, 392, 768) + 相机类型嵌入。
- g2 1 层 MHA(8 头)：Q=当前 patch，K/V = 𝔅 展平 (≤784) ∪ 4 null token；logit 加 τ·log q_{k(j)}；W_Q=W_K=W_V 恒等初始化，输出投影零初始化 → 初始为 CLIP 特征相似的非参数对应。≈2.4M。
- g3 每相机 attention pool（4 latent）→ 8 token → flatten 6144 → Linear(6144→1024)。
- g4 global_cond = [15360; 1024 grounded]；UNet cond_encoder Linear 新增 1024 列零初始化（≈14.7M）。

### 2.4 参数与成本
复用 ≈450M；新增 ≈42M，除 scorer/transition 外全部恒等/零初始化。prompt 2 Hz 使 prompt 图像约 100 张/batch（每 batch 1 条 prompt），总体 +10–15%。微调 Chain ≈4 h，Combination ≈2.5 h。

## 3. 训练
L = Σ_k m_k‖ε̂_k−ε_k‖²/max(Σ_k m_k,1) + λ·((1/n_1Hz)Σπ_i − ρ(t))。全部新件只由动作损失驱动。
数据：B1 时间扭曲；B2 绕路示范；B4 恢复 EC + detour-return；B3 禁自配对；feasibility mask + retime；绝对位姿 dropout 0.3；记忆 dropout 0.3。所有基线同数据。
Warm-start：ViT、key_projection_map、AttentionPoolLatent、prompt_pos_emb→E、prompt_current_obs_pos_emb、sinks、6 层解码器、UNet 全部迁移；新件恒等/零初始化 → 第 0 步 = BPP。
阶段：Stage 0 数据层（M0'）；Stage A Compile（go：clean ≥ M0'−2，扰动 prompt +10，事件召回 ≥0.7，prompt-sensitivity ≥0.8×M0'）；Stage B1 记忆 + EC（go：held-out RSR +8 或重定位 +15）；Stage B2 Ground（go：Combination clean +3 或错物体/错位置失败 −30%）；Stage T2 从头训练受限执行器 proxy。

## 4. 推理与重定位
prompt 编译一次缓存；每控制周期：10 token + 392 patch；记忆每 20 步刷新；解码器 → located + q；grounding → 8 token；FiLM → DDIM 16 步。失败后无判决：EC 数据教会"记忆说已完成、场景说未完成 → 重抓"；grounding 在当前帧找到物体新位置。

## 5. 新颖性与攻击
vs BPP、ICRT、HOST、SimpleICL、DINOBot/IMOP/thousand tasks/Instant Policy/KAT、StellaVLA/Big Picture/Instant-Fold/KEMO、GMP。攻击：模块多、计算重、启发式够、记忆 copycat、对应能否学出、增益来自数据 — 对应回答见原文。

## 6. 风险
新件恒等/零初始化 → 失败模式是"没增益"而非"崩"；唯一监督动作损失 + 预算；无硬判决。回退链：B2 → B1 → A → v2(M3) → M0' + C3。

## 7. 实验矩阵
M0'、A、A-uniK/A-gripK、A-dense2Hz、A-absPE/A-noTrans/A-noApproach、M0'+EC/A+EC/A+B1、Full/A+B2、B1-only/B2-only、Full×2 seed、M0'×2 seed ≈16 组 ≈104 h；Tier 2 ≈42 h；评测 40–60 h。
需用户决定：批准整体重设计与阶段化顺序；FiLM 条件扩 1024 维；M=4、ρ*=0.35、bank 7×7 默认；RML63 限位与 UMI pilot 统计。
