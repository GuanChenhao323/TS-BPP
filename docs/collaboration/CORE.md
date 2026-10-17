# CORE — 项目最重要内容（单一权威文档，有变动直接改这里）

最后更新：2026-10-17（Fable）｜当前方法：**v9.6 TC-BPP**（规格 `design/v9_spec.md` §15.13–§15.16、§16）｜分支 `cvpr27-dev`

- 方法规格：`design/v9_spec.md`（唯一权威）；实现 brief：`experiments/KSP9_IMPLEMENTATION_BRIEF.md`；手册：`experiments/SSH_RUNBOOK_KSP9.md`（Opus 写）
- 数据：`canonical_256`（256 分辨率 + 机械臂掩码，SSH 任务 data256，报告 `results/data256_report.md`）
- 历史规格（已取代，不回退）：v7.x `design/v7_*`、v8 `design/v8_spec.md` / `v8_insight_fable.md`、v9 交接 `design/fable_v9_brief.md`
- 工作日志：`worklog/`；分工：`ROLES.md`

## 1. 目标与约束
- CVPR，11 月中旬截稿，导师目标 highlight；LIBERO-Gen 仿真 + UMI 真机（RealMan RML63III-6FB，固定 agentview + 腕部鱼眼，与仿真同构；用户负责）。
- 动机：(1) 模型自己把 prompt 里的关键状态与冗余分开（停顿、变速、重试、绕路；UMI 人手示范约 30% 不可执行）；(2) 失败 / 扰动后快速准确重定位并恢复。
- 协议：低数据（每任务 20+5 条）从头训练，BPP R1 同协议，单 seed 0；checkpoint 与 BPP / PACE 一致按 `unseen_test_mean_score` 选并注明；主结果成立后上全量数据。
- 原则：不回退到更简单的旧方法；只跑直接推进主线的实验；PACE（arXiv 2610.07917）为同期工作，只引用不复现；本体感受差不作为进度 / 定位证据（捷径）。
- 用户决定（2026-10-15）：主线 = v9；端到端训练，课程为前期事件损失权重大、扩散权重小；去掉 prompt 里的绝对位姿；直接用任务坐标替换 50 个绝对槽；仿真可注入冗余（UMI 冗余是自然的）；后续加物体重定位评测。

## 2. 基线
| 系统 | Chain | Combination |
|---|---|---|
| BPP R1（低数据，从头，seed 0）——主对照 | 81.4%（用户简报；CORE 旧记录 76.0%，以配对评测为准） | 64.2% |
| BPP 作者 checkpoint（全量数据） | 86.8% | 78.4% |
| PACE 论文（其协议，其 BPP 88.9/79.1） | 94.0% | 83.3% |
| 新增基线行 | BPP R1 + 节奏增强（M0_tempo） | 同 |

## 3. 洞见与题目
- **关键状态就是跨示范不变的世界变化。** BPP 按"示范里的第几秒"索引、靠绝对位姿锚定，记住的是身体什么时候在哪里；
  v9 按任务坐标 τ = (事件 k, 该事件完成度 ρ) 索引与锚定，事件由模型从示范里发现，K ≥ 2 不设上限，当前观测无状态地映射进同一坐标系。
- 对 PACE 一句话：PACE aligns by remembering what the robot did; we align by observing what the world is.
- 三张只有本机制才能预测的图：冗余 chunk 上的注意力质量 ≈ 0（BPP ≈ 40%）；扰动后恢复率与已走进度无关；K 分布随任务复杂度右移。
- 题目（暂）：*Index Demonstrations by What Changes in the World: Task-Coordinate Behavior Prompting*

## 4. 方法（代码 `implementation/ksp9/`，细节见 `design/v9_spec.md`）
- **A′ chunk embedding**：内容 token p_i = BPP 原样（图像 + 20 步 delta 动作，**无绝对位姿**）；世界向量 w̄_i = 遮机械臂的 agentview 过共享 ViT；
  事件提取器 = 边界门（hard-concrete，首尾强制，K ≥ 2）+ 软成员度 + (pre, post, reg) 描述子 + 投影式 ρ；PE(τ_i) 替换绝对槽；所有 chunk 保留。
- **B′ prompt encoder**：当前世界向量 w̄_t → 效果比较器 s_k（无时间、无历史、无本体）→ k*、ρ_t → cross-attn logit 偏置 −β·d(τ_i, τ_t)，β 可学习、初始 0（β=0 即 BPP）。
- **C**：BPP 扩散 U-Net 不变。
- **损失**：L_diff + L_rec（推 K 多）+ L_inv（跨示范 Hungarian，推 K 少）+ L_gate + L_loc；全部自监督；模拟器物体状态只做验证指标。
- **课程**：Stage 0 热身（事件 + 比较器，1–2 GPU·h）→ Stage 1 端到端联合，w_diff 0.1→1，β 前 10% 冻结为 0。
- **夹爪 / 手臂**：只在世界支路遮（切捷径），动作支路保留原图；夹爪宽度只进当前本体。
- **退化开关**：`prompt_pe/prompt_proprio/bias/world_mask` 全退化 = BPP R1 回归测试。

## 5. 判据（`design/v9_spec.md` §8）
- G-a（Stage 0 离线）：K_Chain 中位数 > K_Comb；增强前后边界 Jaccard ≥ 0.8；教师边界召回 ≥ 0.8；比较器 k* 准确率 ≥ 0.8、超前率 < 15%。
- G-b（2 ep 冒烟，Chain）：干净 ≥ BPP@2ep − 2；β > 0.1；插入 chunk 注意力 < 10%；超前率 < 20%；步时 ≤ 1.25×。β ≈ 0 = 方法层面失败，停下诊断。
- G-c（主结果）：干净 ≥ BPP R1；pause/speed 掉点 ≤ 5；P2–P4 恢复 ≥ 50%；物体重定位 ≥ BPP + 10。
- 不达标：诊断（K 分布、Jaccard、超前率、β、注意力质量）→ Fable + Opus 修方案 → 用户确认 → 重跑。不回退。

## 6. 时间表
| 周 | 内容 |
|---|---|
| W1（10/15–21） | SSH data256；Opus ksp9 代码 + 测试；Stage 0 热身 → G-a；BPP R1 + M0_tempo 基线 |
| W2（10/22–28） | Chain 2 ep 冒烟 → G-b；Chain 7 ep / Combination 13 ep 主训练；评测矩阵（clean 1000 配对、4 节奏、P1–P4、重定位） |
| W3（10/29–11/4） | 消融（no-mask、β=0、固定 K=4、保留绝对槽、prompt 含绝对位姿、DINOv2 世界支路）；全量数据 |
| W4（11/5–11） | UMI 离线可视化（事件、K、定位）；写作 |

## 7. 状态与待决（2026-10-16 晚）
- 方法现状（v9.6）：世界支路 = 无机器人渲染 + 冻结 ViT 副本 + 固定投影（无学习表示）；平台 HSMM 只在 Stage 0 拟合、之后冻结；连续任务坐标 p=k+ρ 替代绝对槽；无参数相位感知最近路径定位（任务加权度量）；偏置 −β|Δp|；**prompt 内容保留绝对位姿**（§15.16）；Stage 1 只有 L_diff。
- 已验证：平台模型（P1c）、提取器不变性（P1d/P1h）、定位 0.877（P1g/P1h）且**定位不是策略瓶颈**（v9.6 oracle p_t 49.6% = 几何 50.0%）；策略依赖任务坐标（P2c：坐标塌缩 12% vs 完好 36.8%）；位姿回填修复第一子任务（87→91%）。未验证：策略层面任何正增益；pause/speed/扰动恢复一个数都还没有。
- **卡点（v9.6 G-b，2026-10-17）**：2 ep 干净 50.0% vs M0_tempo@2ep 60.0% / BPP R1@256@2ep 57.6%（正式调度参照；旧 66% 是 2 卡 BPP，作废）。差距在第二子任务（条件成功 0.55 vs 0.69）。定位已排除 → 差在策略怎么用坐标：PE(τ) 与/或 偏置（β=2.41）。2×2（PE-only、abs-PE+偏置，各 2 ep）归因后再定修法；主训练不开。候选修法与判读分支见 spec §15.16.2。
- 新 G-b 尺子：干净 ≥ 58.0%（M0_tempo@2ep − 2）且 ≥ 55.6%；注意力门改为 pause_long − clean ≥ −2。proj-64 Chain 未过 → 缓存线关闭，Stage 1 全部在线 full 空间。
- 进行中：PE-only 评测（约 1 h）；abs-PE+偏置 冒烟（d980b95，约 4 h）；g6/g7：v9.6 / M0_tempo@2ep / BPP@256@2ep 的 pause_long、speed_0.5 与按任务/子任务拆分 → `K9_P2d`。
- 已备好（35b3b2f）：post-G-b 批次——PE-only、abs-PE、BPP+静止块去重（pixel/robot）、非特权 masked_plate 线、oracle p_t + 噪声注入曲线、恢复率-进度曲线、推理步时判据；64 维缓存线（P1i′）。
- 文献定位（spec §16）：组合新、组件有先例；PACE 互补；BPP v2 改题；审稿人必答实验已列。
- 原状态列表见下。

## 7a. 旧状态条目
- [x] 2026-10-15 Fable 文献核查（UMI 不遮夹爪；PACE 威胁；视频进度 / 过程学习相关工作）+ v9 结构讨论四轮 → 用户批准 v9。
- [x] `design/v9_spec.md`、`experiments/KSP9_IMPLEMENTATION_BRIEF.md` 写入；SSH data256 提示词已交用户。
- [x] 2026-10-15 Opus：`implementation/ksp9/` + 测试（CPU 41 passed；server 测试待 Phase 0）+ `SSH_RUNBOOK_KSP9.md`；24 条 FABLE-REVIEW 与规格问题见 `worklog/2026-10-15_opus_ksp9.md`。
- [ ] SSH：`canonical_256` 低数据子集 + 20 留出任务；env_wrapper 在线掩码开关；`results/data256_report.md`。
- [x] K9 Phase 0 + Phase 1（`results/K9_P1_gate_a.md`）：R1 回归通过（loss 相对差 0.0）；掩码方向 bug 已修；**G-a 失败：Stage 0 两套件全部塌到 K=2**。
  Fable 诊断（spec §14）：Hungarian 丢弃代价 μ 与归一化匹配代价不在一个尺度 → 初始化时事件 0 匹配不上 → 唯一梯度是"关门"；L_rec 在反抗但输了；局部极小。不是 λ_rec 问题。
- [x] K9 P1b（`results/K9_P1b_feature_diag.md`）：两个特征级检查都不过——教师边界在 ‖Δw‖ 的**低谷**（平台边缘），弦重建奖励切碎搬运曲线而非找平台 → §3 的归纳偏置错误。
- [ ] **v9.2（spec §15，用户批准 2026-10-15）：平台模型**。关键状态 = 世界停驻的平台；两相半马尔可夫链（静止 / 过渡）给出 K 与相后验；ρ = 过渡段内弧长比；
  L_seq（边际似然）替代 L_rec；世界图像改 robot-invisible 渲染；几何定位器无参数。建前检查 **P1c 通过**（robot-invisible 下边缘召回 0.94/0.86，K 中位数 3/2 = 教师；mask+fill 无分离 → 世界图像正式定义为无机器人视图）。下一步：渲染 `agentview_world_256`（低数据子集 + 留出）→ Stage 0 v9.2 → G-a（`K9_P1d_gate_a_v92.md`）。
- [x] v9.1（spec §14）：强制单调匹配启动 + 自适应 μ；Stage 0 固定 W（只学门与比较器）；门初始化偏开；λ_g=0 先跑。
  重训前先跑两个特征级检查（`K9_P1b_feature_diag.md`：事件在冻结特征里可见？重建景观对？），不过则先换特征 / 重建形式。
- [ ] Stage 1 前：query 帧 ±1 用数据集帧索引做确定性检查。
- [ ] 风险：β≈0（G-b 可见）；世界向量被阴影噪声主导；大幅重定位只解决一半。

## 8. 历史摘要（细节在各 design / results 文件）
- v7.x（Latent Key Programs + Relational Gap Reader）：C0-full Combination 68.6% vs BPP 64.2%，增益来自本体感受 gap（捷径）；Chain 1.6%；节奏变化下与 BPP 同样掉点。
- E0（证伪，GO）：BPP 节奏变化掉点 Comb −31.8/−31.0/−14.4/−3.6，Chain −18.0/−17.4/−11.0/−0.4；Chain 扰动恢复 10–22%；约 40% 注意力落在停顿帧。
- v8（EKP，规则效果 key + 效果函数 g + 进度 j）：Chain 干净 7 ep 15.3%、2 ep 23.6%，越训越差；j 超前（72% 调用超前，训练任务同样）= 外观捷径；
  真实进度窗口也只 41%（信息瓶颈）；动作头强依赖窗口。v8.2（学出的效果函数 E，模拟器标签）已实现未训练，标签检查未过 → 被 v9 取代。
- 诚实结论：到目前为止唯一的正增益（+4.4）来自捷径；key 选择、定位、恢复、变速、UMI 都还没有证据。v9 是第一个把这些全部放在一个机制下的版本。
