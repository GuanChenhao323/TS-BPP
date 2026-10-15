# CORE — 项目最重要内容（单一权威文档，有变动直接改这里）

最后更新：2026-10-13（Opus）｜当前方法：**KSP v7.6**（C0=v7.5 + L_eq + key 预算 + H′，见 `design/v7_6_spec.md`；主结果 #1 = C0-full 68.6%）｜分支 `cvpr27-dev`

- 规格：`design/v7_2_FINAL_spec.md`（含决策表）+ 增量 `design/v7_3_spec.md`；B 的推导：`design/v7_1_reader_relational_gap.md`；总览图：`design/v7_1_overview.html`
- 代码审查：`design/review_v7_code_fable.md`（H1/H2/M1/M2/M4 已修）
- 实验手册：`experiments/SSH_RUNBOOK_KSP7.md`（v4/v5 手册作废；v5 代码仅作参考，**不作为回退方案**）
- 工作日志：`worklog/`；分工：`ROLES.md`

## 1. 目标与约束
- CVPR，11 月中旬截稿；LIBERO-Gen 仿真 + UMI 真机（RealMan RML63III-6FB，6-DoF，末端位姿 + IK；用户负责）；6 GPU。
- 目标：(1) 模型自己学出关键状态与冗余（UMI 人手示范约 30% 不可执行）；(2) 失败后快速准确地重定位并恢复。
- 用户决定：A、B 从头重新设计；C（扩散 U-Net）不变（条件宽度可变）；当前只用 BPP 提供的 LIBERO-Gen 数据；
  **低数据协议（每任务 20+5 条）从头训练，BPP 与本方法同协议对比；单 seed（seed 0）**；赢了再上全量数据。

## 2. 基线
| 系统 | Chain | Combination |
|---|---|---|
| BPP R1（低数据，从头，seed 0）——主对照 | 76.0%（Chain 配对评测待做） | 64.2%（eval_run 500 ep，r0；r1 域 63.2%；正式评测 60.6%） |
| BPP 作者 checkpoint（全量数据） | 86.8% | 78.4% |
| PACE 论文（其协议，其 BPP 88.9/79.1） | 94.0% | 83.3% |

## 3. 洞见与题目
- 行为提示是由"关键构型"组成的隐藏程序；训练时专家自己的下一步动作（事后）揭示它在追哪个 key。
- 策略按"关系"（key 的内容在我视野的哪里）和"差异"（还差什么，拆成相机运动与物体运动）读取 key，并对残差行动。
- 只靠动作损失同时学到：哪些是 key、我在第几个 key、怎么动。
- 题目：*Count Keys, Act on the Gap: Latent Key Programs for Behavior Prompting*

## 4. 方法（代码 `implementation/ksp7/`）
- **A（KeyTokenizer）**：1 Hz 块 + 块内事件帧（夹爪开合 +4 步 / 停顿）；每块 token = 汇总 s、动作 a、相对本体 p（无绝对位姿）；
  ViT 倒数第二层 patch → 7×7（两相机）与 14×14（腕部）特征；打分器（不看位置，输入含动作突变分数）→ hard-concrete 门，按 key 计价；软序数 rank。
- **B（stage 2：Relational Gap Reader）**：每个 key 的后置构型帧 vs 当前帧：相关体 → 双向软对应 → 可学习权重 + 3 步 IRLS 的相似变换
  （相机运动）→ 物体运动 = 位移 − 相机运动 → 523 通道残差图 → 卷积 → 残差 token 与摘要；累积链接（有序）先验、事后后验（看未来 16 步动作）、
  窗口（当前 key + 下一 key）、composer（不看 prompt）→ 24×768 条件。
- **B（stage 1：通用读取器）**：同样的 A 与进度模型，读取器换成带窗口偏置的 6 层 cross-attention（= 消融 B9），21×768 条件。
- **损失**：扩散 + β·KL(后验→先验) + λ·key 价格 + 反事实换 key 铰链项；日程见规格 §4。
- **推理**：编译一次 prompt；每控制周期：先验 → 滤波（转移概率由训练后验统计）→ 窗口 → 读取 → 扩散。

## 5. 实验与判据（手册 KSP7）
- P0 测试/数据检查（含 BPP issue #3 Combination 重叠核实）→ P1 冒烟（步时 ≤1.2× BPP，显存）→
  P2 S1/S2 Combination、S2/S1 Chain（seed 0；≥500 episodes + PACE 10×10）；BPP R1 用同协议重评。
- GO：S1 Combination ≥ 67.2（配对基线 64.2 + 3）且先验-后验一致率 ≥ 0.70；S2 ≥ S1+3 或放错位/抓错 −30%。
- **未达标时的原则（用户 2026-10-12 决定）：绝不回退到旧方法/更简单的方法。** 停下 → 用日志诊断（H_q、H_p、agree、l_cf 与 l_swap、kept、
  ego_fraction、失败分类）找出原因 → Fable + Opus 修改方案 → 用户确认 → 重跑。
- 消融：B1 关系、B2 差异、B3 有序先验、B4 窗口、B5 事后、B6 相机/物体拆分、B7 反事实、B8 事件帧、B11 变化点 key、B12 精细层、B13 门；
  B10 Perceiver-K 尚未实现。警报：B1+B2 合计 < 2 pt → 说明 B 的关系/差异没被用上，需深入诊断并改进 B（不是放弃 B）。
- 评测：tempo、P1–P4 注入、key-swap、VOC、PACE 失败分类、crossover。

## 6. 时间表
| 周 | 内容 |
|---|---|
| W1（10/12–18） | 代码完成（已完成）→ P0/P1；S1 Combination 首跑 |
| W2（10/19–25） | S2 Combination/Chain，BPP R1 重评，GO 判断 |
| W3（10/26–11/1） | 消融 + 分析评测 |
| W4（11/2–8） | 全量数据 + 真机（用户） |
| W5（11/9–15） | 写作 |

## 7. 状态与待决
- [x] v7.2 规格定稿；两阶段代码、评测支持、Fable 代码审查与修复全部完成并推送。
- [x] P0 完成（`results/K7_P0_tests.md`）；3 个问题已决定并修复（`results/K7_P0_decisions.md`）：先验累积链接加增益 4（原式 p(z=0) 至少 12%）、
  KSP7 评测 prompt 用 R1 时间域（BPP R1 两种域都评、取高者）、事件帧去重。
- [x] P0b 全过；P1 冒烟工程全通（步时 1.09×），但训练信号显示**读取器从一开始就被忽略 → 先验/后验坍缩到 DONE**、
  换 prompt 不影响损失、腕部相机运动拆分退化（`results/K7_P1_smoke.md`）。
- [x] Fable 诊断（`design/v7_3_critique_fable.md`）：根因是"读取被忽略"（凸混合窗口早期是噪声、路径深、DONE 常量），坍缩是后果；
  CF 铰链在忽略点梯度为零；腕部 similarity 拟合锁在夹爪上（需 attached 层）。
- [x] 用户同意 v7.3 方向；v7.3 已实现并推送（9d053d9 + 审查修复 7728437），Fable 代码审查：无阻塞
  （修了 eval 时 MHA fast path 把浮点 bias 当成屏蔽的严重 bug、swap 指标被 scaffold 污染等）。
  另发现 v7.2 的 IRLS 权重总质量≈1 被 Tikhonov 压成恒等 → 腕部 ego≈0 的第二个原因，已修。
- [x] Phase 1b 探针（`results/K7_P1b_probes.md`）：BPP R1 读的是 prompt 里的目标（同场景异目标 early +26%、异场景 +361%、同任务他 demo 0%）
  → Combination 上 prompt 必须读；v7.2 什么都没读；压缩日程是共同原因（且 2600 步冒烟全程在 LR warmup 内）；腕部权重 46% 在夹爪上。
- [x] v7.3.1（Fable §5）：局部 soft-argmax（去掉全局 soft-argmax 的收缩偏差，agentview 假 scale 0.925）、CF 权重偏向后段/低噪声、
  用低噪声样本的 S 解锁。
- 用户决定（2026-10-13）：**优先证明完整方法有效并超过 SOTA**；顺序 = S2 Combination 低数据 → 过门槛后立刻 S2 Chain 低数据
  + S2 全量数据（与作者 ckpt / PACE 比）；S1、消融、分析评测全部放到主结果成立之后。全量数据 selection 现在就在 CPU 上准备。
- [x] Phase 1c（`results/K7_P1c_v73_smoke.md`）：**未通过**——同一步数下 BPP 读目标 +52%，v7.3 S2 +0.7%、S1 +0.03%；DONE 坍缩已修。
  Fable（high）诊断（`design/v7_4_decision_fable.md`）：我们去掉了绝对位姿后，当前侧没有任何"位置"通道（BPP 靠 prompt 绝对位姿 − 当前绝对位姿读目标）；
  ×100 速度 token 是不读目标的捷径；CF/必要性负样本来自过期 ~160 步的缓存（量到的是"过期"不是"读目标"）。
- [x] v7.4（`design/v7_4_spec.md`）：本体感受 gap（key 位姿 ⊖ 当前位姿，动作坐标系，不喂绝对量）、速度 dropout、原始 prompt 缓存 + 每步新鲜编译负样本、
  S_hard 解锁、静态图改用 prompt 自身帧、eval τ 跟随 progress。
- [x] Phase 1d（`results/K7_P1d_v74_matrix.md`）：本体感受 gap 让读目标第一次达到 BPP 水平（V2 +65.7%，seed1 +74.7%，loss 0.83× BPP），
  H-B 证实；但读取全在训练专用的 scaffold 里（部署协议只 +2%），必要性判别头把 agentview 对应关系压成均匀（几何崩坏），速度 token 仍是捷径。
- [x] 与 Fable（high）两轮商讨 → v7.5（`design/v7_5_spec.md`）：去掉 scaffold、去掉显式速度（改为 γ(t−1) 的 ego_prev token）、
  必要性头改为只计量不回传、CF 铰链在解锁后才启用；H′（目标组恒可见）作为备选臂；主判据改为 q 窗口 P-a″（无 scaffold）。
- [x] Phase 1e（`results/K7_P1e_v75_matrix.md`）：**C0-full 成功率 68.6% vs BPP R1 64.2%**（配对 +4.4，CI −0.6..+9.4，单 seed），
  过 GO 门槛 67.2；读目标在部署路径上成立（先验窗口 = 后验窗口，无泄漏）。未解决：几何（部分 seed 与 C0-full 的 agentview 对应坍缩）、
  key 压缩（kept/n 始终 1.0）、定位（H_q 2.2）。
- [x] 与 Fable 商讨 → v7.6（`design/v7_6_spec.md`）：关联等变损失 L_eq（已知随机相似变换监督对应与 IRLS）、key 数 Lagrangian 预算 ρ*=0.4、
  H′ 采用、硬窗口作为备选臂。C0-full 记为"v7.5 Combination seed 0"。
- [ ] 进行中（24 h 计划，手册 Phase 1f；用户决定只用 seed 0）：C0 Chain + BPP R1 Chain 配对评测；v7.6 几何/压缩冒烟（闸门 G-a/G-b）；
  之后全量数据 C0（保险）+ v7.6 低数据 Combination（闸门 G-c）。
- [x] 第三轮与 Fable 商讨（`design/v7_6_decision_fable.md` §7）：单 seed 不加训练 seed，改为加大配对评测（1000 episode、两组 init、逐任务表）；
  v7.6 保留并加三处修改：key 位姿噪声（让视觉 gap 在恢复/UMI 场景下必需）、预算优化器修正（λ_max 10, η 1e-2，失败则 top-k）、
  硬窗口作为"失败后重定位"的候选机制（闸门 G-hw）；立即在 C0-full 和 BPP 上跑 P1–P4 扰动恢复评测。
- [x] 闸门 G-b 失败（`results/K7_P1f_Gb.md`）：0.2T 时所有门控同时从全开翻到全关，保留 1/n，无法恢复；且保留 1 个 key 时 l_diff 不变。
- [x] 第四轮与 Fable（§8）→ **v7.7 压缩**：门控居中有界 + 每个 prompt 精确阈值（soft top-k，不可能坍缩，无对偶变量）；
  "保留哪些"由 prompt 自重建损失 L_rec 决定（能否从保留的 key 重新生成 demo 动作，AWE/MDL 思路）。
  诚实结论：在 Combination 上动作损失不需要中间 key，压缩不能靠动作损失证明；key 选择的论据 = 重建准则、Chain 顺序、UMI 不可行段。
- [ ] 进行中（手册 Phase 1g）：S2_nc（v7.6 无压缩）低数据正式训练立即开跑（SOTA 主线不等压缩）；T1/T2/T4/T5 廉价诊断；
  T5 通过后跑 E_comp_C（v7.7）冒烟 → 闸门 G-b′。
- [x] T1/T2/T4（第五轮，Fable §9）：单个中间 key 可替代，全部去掉 +33%；非事件 key 比事件 key 更重要；目标读取约 68% 来自目标组。
  → 中间 key "单个冗余、整体必要"（waypoint 机制），v7.7 不变；事件召回不再作为闸门；G-b′ 改为匹配损失 + 重建优于随机。
  下一步 T7（区分"必要"还是"训练习惯"）、T6（固定子集：选哪些 key 对动作损失是否重要）。
- [x] T7/T6（第六轮，Fable §10）：E_comp_A 仅剩的 key 是第一个 chunk，所以它其实"没有目标" → 平均 loss 只 +3%，但目标读取 0.17×
  （说明目标配置本身最关键，v7.7 强制保留最后一个 chunk 已解决）。T6：固定 40% 时任何规则挑法都 +4–5%，按动作损失贪心挑只 +0.4%
  → 存在几乎无损的 40% 子集，规则找不到，需要学出来。v7.7 排序保持（L_diff 经随机门控 + L_rec），rec_weight 按 T5/T6 定；
  G-b′ 新增 (2b)：学到的子集要比随机好 ≥2%、离贪心 ≤2%（pown 探针）。
- [x] BPP 评测协议核查：测试初始状态 = LIBERO 预生成的 50 个，物体只在 2 cm×2 cm 区域随机，prompt 来自同任务其他示范 → 布局基本不变。
  用户决定暂不加物体位移评测。
- [x] 第七轮方法审查（Fable §11）：不需要 v8，v7.7 保留 + M1（测试时窗口默认用无记忆先验，滤波作备选）+ M2（CF hinge 关闭、
  cf_every 8，省约 15% 时间）+ M3（视觉关系路径的论据限定在 P2/P3/UMI）+ M4（SOTA 行取 S2_nc 与 v7.7 中较好者）。
  一个故事：prompt = 关键配置组成的程序；(A) 预算门控保留覆盖性的路标集合（L_rec+L_diff）；(B) 在 gap 上行动（LIBERO 上本体感受精确，
  视觉关系作为以物体为锚的残差）；(C) 重定位 = 在 gap 空间里找最近路标（无记忆先验）。
- [x] **用户决定（2026-10-14）：主线转 v8（EKP，效果 key + 效果函数 g + 可回退进度 j），只做必要实验**（`experiments/V8_PLAN.md`：E0 证伪、
  E1 冒烟、E2 主训练、E3 主评测、E4 三个消融、E5 全量数据）。v8 Tier-1 代码已实现（`design/v8_spec.md`，d219244）；
  Fable 复查后修正：g 不输入 γ（防捷径）、抓取标签 = 正在持有（可回退）且由其释放取代。PACE 视为同期工作，不复现。
- [x] E1（2700a04）：g/j 学会；loss 1.075× BPP，Fable §J 豁免 loss 条款 → E2 已开（4491f5d：touch 规则、10 cm 合并、末尾抓取→FINAL、S8_path）。
- [x] **E0（208cd4c）：GO。** BPP 在节奏变化下大幅掉点（Comb −31/−32，Chain −17/−18）；Chain 扰动恢复只有 10–22 %；
  BPP 对插入片段的注意力与片段数量成比例（停顿帧上约 40 %）。retry 拉不开（→ 不退化行）；C0-full 掉得和 BPP 差不多
  （→ 基线行"没有效果语义的 key 选择"）；C0 Chain 干净场景 1.6 %（不报告）。
- [ ] **Fable §K（2c9ed73）：** Chain 闸门 = E1 2-ep S8 干净成功率 ≥20 % 继续 / 5–20 % 并行诊断 / <5 % 先诊断；
  v8.1 弧长锚定（`anchor='arc'`，S8_arc）已实现，S8 自身在 pause_long/speed_0.5 掉 >5 pt 才重启 E2；
  E3 新增：ksp8_pending 重定位读数、P3/P4 上 --v8-history、natural_mess 行；唯一新训练基线 = BPP+节奏增强（M0_tempo）。
- [x] Fable §L：v8.1 撤回（用户：前后帧没问题；key 动作片段保留）。审查结论：规则编译器像手工工程 → v8.2。
- [ ] **v8.2（用户批准 2026-10-15，Fable §M）：一个学出来的效果函数 E 同时做三件事** —— 在 prompt 自己的帧上判断哪些候选变化
  持久（编译 key，去冗余 = 动机一）、在当前场景上判断哪些 key 成立（进度/重定位 = 动机二）、作为读取窗口。
  "key = 持久的世界变化"。训练标签来自模拟器物体状态 sidecar（仅训练用）；规则编译器退为 UMI 兜底和 S82_rule 行。
  代码已实现（S82 / S82_nopersist，sidecar 生成、k8_world_stats、k8_key_pr）；冒烟闸门见手册 Phase 3 / v8.2。
- [ ] 历史记录：用户担心本体感受 gap 是捷径、缺 CVPR insight。新开 Fable 会话提出 v8「Effects, not poses」
  （`design/v8_insight_fable.md`）：prompt = 持久效果的程序；关键状态 = 效果发生后的场景状态；进度由当前场景推断（不靠时间/历史）。
  文献调研：组合是新的；最接近 PACE（arXiv 2610.07917，历史记忆式进度）→ 定位为"无历史、基于场景状态"的对应方法。
  第一步 = 1 天证伪实验（冗余 prompt + P1–P4，在 BPP R1 / C0-full 上）。
- 诚实结论：目前 +4.4 来自"本体感受 gap 读目标"，key 选择、定位、视觉关系 gap、恢复、变速、UMI 都还没有证据。
- 旧条目：Phase 1c（v7.3 冒烟，旧提交）→ 报告 → v7.3.1 短冒烟；SSH 侧 GPU 同步优化分支待在最新 cvpr27-dev 上 rebase 后合并。
- [ ] 待做：B10 Perceiver-K 对照；key-swap 在 1/3、2/3 进度处探测（审查 M7）；全量数据 selection（W4 前问用户）。
- 风险：从头训练隐变量模型的收敛/课程敏感；单 seed 方差；真机数据尚未采集。遇到问题一律诊断并改进方案，不回退。
