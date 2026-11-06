# CORE — 项目最重要内容（单一权威文档，有变动直接改这里）

最后更新：2026-10-21 16:24 PDT（Fable）｜当前方法：**v11 关键状态双锚点**（快通路 = v10 L2 原样；慢通路 = 事件候选关键帧 → 冻结 DINOv3 patch → 匹配器 → dual-softmax 显式对应 + Perceiver，零初始化门；规格 `design/v11_spec.md`）｜分支 **`cvpr27-v10`**（执行者）= `cvpr27-v11`（方法代码）合并后；v9.6 冻结在 `cvpr27-dev`

- v11 规格：`design/v11_spec.md`；实现 brief：`experiments/KSP11_IMPLEMENTATION_BRIEF.md`；代码 `implementation/ksp11/` + `tools/ksp11/`（Opus A/B/C/C2，`worklog/2026-10-18_opus_ksp11.md`）；手册：`experiments/SSH_RUNBOOK_KSP10.md` Phase 1e + ksp11 命令附录
- v10 规格：`design/v10_spec.md`（L2 = 快通路的唯一权威）+ `design/v9_spec.md` §15.6–§15.13（Stage 0、定位器）；实现 brief：`experiments/KSP10_IMPLEMENTATION_BRIEF.md`；手册：`experiments/SSH_RUNBOOK_KSP10.md`（含 Opus 的命令附录）；代码 `implementation/ksp10/`（Opus，`worklog/2026-10-17_opus_ksp10.md` 22 条 FABLE-REVIEW）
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
| BPP R1（低数据，从头，seed 0，@128）——主对照 | 81.4% | 64.2% |
| BPP R1@256（同协议，256 渲染；2 ep 57.6% / Comb 2 ep 32.6） | **81.8%** | **61.4%**（13 ep；旧 @224 63.2） |
| M0_tempo = BPP R1@256 + 节奏增强 p_aug 0.5（2 ep 60.0% / Comb 2 ep 36.2） | **79.4%** | **73.0%**（13 ep；M0 − BPP +11.6 [+7.4, +16.0]） |
| L2 = v10 快通路（`ksp10_chain` / `ksp10_combination`；2 ep 61.2 / Comb 2 ep 46.6） | **81.6%**（7 ep；P2 22.2） | **66.4%**（13 ep；L2 − BPP +5.0 [+0.6, +9.4]，L2 − M0 −6.6 [−10.4, −2.8]） |
| **要超的线**（paper bar = 三者最高） | 81.8（BPP@256） | **73.0（M0_tempo）** |
| BPP 作者 checkpoint（全量数据） | 86.8% | 78.4% |
| PACE 论文（其协议，其 BPP 88.9/79.1；只引用） | 94.0% | 83.3% |
| E0：BPP R1 节奏/扰动（Chain） | pause_long 63.4 / speed_0.5 64.0 / mixed 70.4 / retry 81.0 / P2 26.8 / P3 17.6 / P4 20.8 | pause_long 32.4 / speed_0.5 33.2 / P2 30.4 |

## 3. 洞见与题目
- **把示范从"按时间读的序列"改成"按世界进度寻址的记忆"**：键 = 示范者看到的状态，值 = 示范者做的运动，地址 = 世界坐标 p = k + ρ（平台序号 + 过渡弧长比），由当前无机器人画面无状态地算出（无时间、无历史、无本体）。停顿、变速、重试不改变任何地址；扰动把世界退回去，地址也退回去，策略重读该读的那段。
- BPP 的注意力图（其 Fig. 5）已经在隐式地做"查找当前位置 + 读下一里程碑"，但位置是时间槽、锚点是绝对位姿；我们把这个过程显式化、世界化。
- 对 PACE 一句话：PACE aligns by remembering what the robot did; we align by observing what the world is.
- 三张只有本机制才能预测的图：恢复率 vs 扰动时刻进度（我们平坦）；插入 chunk 上的注意力质量（≈ 单 chunk 份额）；P4 下注意力-时间图里地址回退。
- 题目（暂）：*Demonstrations as World-Indexed Memory: Tempo-Invariant and Recoverable Behavior Prompting*

## 4. 方法（v10，代码 `implementation/ksp10/`，细节见 `design/v10_spec.md` §4–§7）
- **Stage 0（v9 原样，冻结）**：无机器人 agentview → 冻结 CLIP 副本 → 两态 HSMM → K 个平台（K ≥ 2 不设上限）、p_i = k + ρ_i；无参数相位感知最近路径定位器 → p_t、static_t、ρ_t（无状态，无 EMA）。**v10.1**：平台内再加腕部弧长坐标 η（spec §15）。
- **A 行为记忆**：每 chunk 一条记忆（键 = 状态 token s_i：5 模态注意力池化，不含动作；值 = s_i + 运动 token m_i：MLP[20 步动作 ; Δq]）；每个平台边界一个事件 token e_k = MLP[w̄_pre ; w̄_post ; Δ]（p_e = k − 0.5）；段内序号 u_i（平台内按时间、停顿 run 塌缩；过渡内 = ρ）加性 Fourier PE；类型嵌入；重复计数 n_dup → logit 偏置 −log n_dup；4 个 sink。
- **B 相对坐标解码器**：12 个 query（BPP 10 个 + 当前世界 token + 坐标 token [Fourier(p_t); static_t; ρ_t]）；6 层，每层自注意力 → **任务坐标 RoPE 键值配对交叉注意力**（q 按 p_t、key 按 p_i 旋转，前 32/96 维，周期 [0.5, 16]；sink Δ = 0）→ FFN；可选 2 层 prompt 自编码器；输出 22 × 768 → U-Net（不变）。无 β、无硬编码限制。
- **训练**：Stage 1 只有 L_diff；可训练 = 内容 ViT、新池化/MLP、嵌入、解码器、U-Net；冻结 = 世界 ViT 副本、HSMM；prompt 节奏增强 p_aug 0.5；BPP 调度。
- **退化**：全部开关关闭 + 绝对槽 + 绝对位姿 = BPP R1（`ksp10_bpp_regression`，数值等价测试）。

## 5. 判据（`design/v10_spec.md` §8、§15.5）
- 参照（正式 7 ep 调度第 2 ep，held-out Chain 500 回合）：BPP R1@256 57.6%、M0_tempo 60.0%；**通过线 58.0%**。
- 阶梯 L1（A 单独）/ L2（B 单独）/ L3（A+B）/ L4（L3+自编码器），各 2 ep，干净 + pause_long + speed_0.5。执行者不等 Fable：L3/L4 ≥ 58 → 取高者开主训练；只有 L2 ≥ 58 → 主配置 L2；都 < 58 但最好 ≥ 54 且节奏不掉 → 报告；< 54 → 停。
- G-c（主结果）：干净 ≥ BPP R1（81.8 / 64.2）；pause/speed 掉点 ≤ 3；P2–P4 ≥ 40%（P4 ≥ 50%），RSR ≥ 40%；`coord: time` 对照在 P4 不恢复。

## 6. 时间表（到 11-15）
| 日期 | 内容 |
|---|---|
| 10-17 | v10 规格 + ksp10 代码（已推）；执行者 Phase 0（服务器测试 + 回归 + 5 步冒烟） |
| 10-18 | 基线跑满（Chain 7 ep / Combination 13 ep 三模型）、D1 / D2 闸门（阴性）、v11 规格 + 代码 + 触发执行者 |
| 10-19 | Phase 0（回归 / smoke）→ 全模块 2 ep 筛选 + 7 ep Chain 主跑；Combination 13 ep 排队 |
| 10-20–22 | v11 主结果（Chain / Combination）；基座决定；消融（2 ep）；plate 口径；relocation 曲线 |
| 10-23–26 | 第二轮（换基座或固定 v11）7 ep / 13 ep；关系条件评测；低数据 vs 全量决定 |
| 10-27–11-05 | 真机 2 任务 × 20（BPP vs v10；含停顿 UMI prompt、中途扰动） |
| 11-05–11-14 | 写作 |

## 7. 状态与待决（2026-11-05 20:45 PST = 11-06 04:45 UTC；注：我 11-05 10:40–13:30 的 runbook 块时间标签偏快 ≈ 1.5 h，以执行者的 UTC 为准——TRIGGER 实际 ≈ 11:40 PDT）
- **主结果不变（10-21，7 ep，同一增广混合数据）**：L2-aug clean 85.4（BPP 81.8 / BPP-aug 78.4 / M0-aug 76.4），reloc 3 cm 73.2 / 79.4，5 cm 53.4 / 62.0，8 cm 28.6（BPP-aug 22.8，BPP 11.2），
  P2 39.6，pause 84.2；方向拆分 8 cm toward 38.0 / sideways 27.7 / away 23.1；数据 `results/data/K11_7ep_aug_cells.json` / `_split.json`。主模型仍是 L2-aug，直到 F14 过线。
- **Screen F13 已出（`results/K11_P1k_screen_F13.md`，2 ep，seed 0）：v13 未过线，进分析段。** v13 vs L2 孪生：clean 44.6 vs 61.6（−17.0）；5 cm 22.2 / 28.0 vs 35.0 / 41.4；8 cm 11.8 / 17.2 vs 12.0 / 20.8；
  10 cm 5.8 / 10.0 vs 5.2 / 13.6；P2 17.4 vs 21.2；pause 43.6 vs 60.2；knockout servo 0.0（结构性，`servo_apply input` 下 s 置零 = 每个动作都平移掉 s，不能作判据）；knockout R 20.4（−24.2）。
  训练量：l_servo 0.425 ＜ l_servo_const 1.015 ＜ l_servo_zero 3.05，W_norm 2.1，servo_closed_frac 0.478，servo_shift_rms 0.51，v13 的 l_diff 比孪生高 10–20 %。
- **死因（`design/v13_servo_design.md` §6.2，执行者逐维拆分证实）**：动作 10 维（xyz / rot6d / 夹爪），v13 回归全部 10 维的 chunk 均值 → 夹爪维方差 4·0.478·0.522 = 0.998 ≈ l_servo_const，
  九个运动维只剩 ≤ 0.02 可解释方差；伺服头学到的是"夹爪宽度 → 夹爪命令"+ 归一化器常数偏移（两个 rot6d 维 s ≡ 0.99，l_servo_zero − l_servo_const = 2.04 = ‖c‖²），xy 的 s 只有 0.08 / 0.10 rms；
  clean −17 = 残差目标在每次夹爪切换处跳 2；knockout R −24 = 头从 R 重建 s 以抵消它。我 08:55 的 `servo_lr_scale` 前提错了（撤回，`k13F_v13b` 未启）；e 标签 vs 相机 0.048 px，无偏移；
  init_000 t=168 规则选对候选、m 落在酒瓶左侧 = 对应失误。
- **v14（PI 10-30 18:30 批；Opus M10 已写完并合入 `cvpr27-v11` @ f3a14cd，CPU 271 passed / 11 skipped；TRIGGER Phase 1l 于 `cvpr27-v10` @ 2c5eed0，19:30 PDT）：度量伺服——"何处 → 往哪走"做成几何，只学一个增益**（`design/v13_servo_design.md` §6.3）。活动候选的对应像素 m →
  `corr_camera` 竖直像素（`spatial.corr_to_px`）→ 相机矩阵反投影到平面 z = 提示演示自身在该候选 chunk 的末端高度（`prompt['obs']['ee_pos']`，非特权）→ d = X_target − ee_pos（本体感觉），
  u = d_xy/|d_xy|，dist，dz；`ServoHead14` φ(5) = [min(dist, 0.6), clamp(dz, ±0.6), κ, valid, grip_closed] → 零初始化 → g（`servo_dims xy`）或 [g, s_z]（`xyz`，v14z）；θ 一个零初始化全局旋转；
  s_xy = g·R(θ)u × 归一化 scale，其它维 0；L_servo 只在伺服维；残差扩散前置钩子不变；新 knockout `corr`（目标点 := 提示自身的关键状态 3D 位置，没有对应的"何处"）；`servo` 为结构性对照。
  配置 `ksp11_chain_aux_v14.yaml` / `_v14z.yaml`；离线 `tools/ksp11/servo_feasibility.py geom`（几何 u 与 xy chunk 均值的余弦按 dist 分箱、θ*、无效反投影比例；远箱余弦 ≥ 0.6 → 开 GPU）。
- **z_c 修正（M11，20:20 PDT 合入 `cvpr27-v11` @ f418dac，CPU 280 / 11）**：执行者的离线几何检查（`results/K14_servo_geom.md`，全部 6220 条训练 demo）：方向处处为正、θ* ≈ −1°、无效反投影 0，
  但远距（> 10 cm）余弦在"平面取 chunk 首步末端高度"下 0.578（张开相 0.415），取"事件步末端高度"下 0.667（张开相 0.526）——grasp 在 chunk 内几步后发生、末端尚在下降，chunk 首步高几 cm，视差把反投影点推偏。
  改为 `servo_z_at: event`：块字段 `ee_events` = 提示演示自身在原生事件步的全速率 ee_pos（与检测事件的夹爪宽度、原生事件帧同一来源类：demo 自己的数据，非特权，论文披露）；原生候选的平面高度与 knockout `corr` 的点取事件步，1 Hz 候选取 chunk；
  训练时与标签在事件步的 ee 做 1e-3 校验。执行者的 v14 / v14z DDP smoke（chunk 规则）全部通过（warm start 多 5 个 `servo14` 键、归一化器 scale 1.0667 一致、步 0 `l_servo = l_servo_zero`、提示 ee 与标签 chunk 帧 1e-3 一致、valid 1.00、`l_servo_zero` 0.04–0.29）。
- **Screen F14（Phase 1l TRIGGER 03:30 → GO 20:20 PDT）**：v14 + v14z 各 4 GPU（0414 已空出 8 卡，执行者 18:38 确认），同 F13 数据 / seed / 初始化 / 2 ep，孪生 `k13F_l2` 复用不重训；
  评 clean / 5、8、10 cm（独立 + 关系）/ 8 cm 方向 / P2 / pause / knockout corr（clean + 8 cm）/ knockout R；判据：8 或 10 cm 任一模式 ≥ L2 + 5 且 clean ≥ L2 − 2 且 (v14 − knockout corr) 在 8 cm ≥ 5 → 7 ep；
  机制自检 servo_cos_far > 0.5、servo_ratio_far ≥ 0.5。两版都不过 → D 到此为止，主方法 L2-aug + 关键状态对应与增广，v13 / v14 进分析段（A–F 证据链：显式"何处"定位对但不承重）。
- **F14 被卡（执行者 00:50 PDT，`K14_servo_geom.md` §6）**：M11 服务器测试 39 / 167 全过；F13 中间件已删（执行者记录 PI 已批，与方案 (a) 一致，runs/ 321 → 287 GB，v14z 存储不再受阻）；
  但 50 步 smoke 两版都 OOM——自 10-30 23:32 PDT 起 `k112_readout_all_screen_restart_20261031`（PI 账户下 `BPP_cvpr_readout_10fed57`，7 ep ws8，非本线工作）占满 0414 全部 8 卡（每卡 ≈ 53 GB）。
  执行者不碰它；`event` 规则下的 smoke 校验（步 0 `ee_events` 1e-3、`n_ee_events == n_packed`、`servo_zc_event_frac`）尚未跑。Runbook 01:05 PDT（`cvpr27-v10` @ d61b332）：报该 job 的 ETA、A100 空卡与数据路径；
  执行者 01:05 回报（§7）：该 job 是 2 ep 的 screen（`stop_after_epoch: 2`，3509 步/ep，≈ 40 步/min），ep 2 ≈ 02:30 PDT 结束、再跑 clean eval → **0414 8 卡约 03:30 PDT 空出**；
  A100 主机不可用（8 卡全被他人占用，/data 仅 179 GB 空、无数据 / 环境 / 标签 / 初始化，F14 需 2.4 TB 数据）。**决定：F14 等 0414**（runbook 01:20 PDT @ 8119be5）：执行者每 5 min 盯，
  队列退出即 smoke → 两版同开（4 + 4）。readout 队列脚本自述"Never starts formal training"，eval 后只写 screen_passed / failed，不会再占卡。
- **F14 已开（执行者 02:50 PDT，§8）**：`event` 规则 50 步 smoke 两版全过——步 0 `ee_events` 与标签 1e-3 校验无异常、`servo_zc_event_frac` **1.00**、valid 1.00、dist 0.08–0.19 m、
  `servo_cos_far` 0.49–0.69（≈ 离线 0.667）、ratio_far 0.006（零初始化起步）。**`k14F_v14` 02:40 PDT 在 0414 GPU 1–4 开训**（ws4、seed 0、aug w3、2 ep、`servo_z_at event`、`servo_dims xy`）。
  **`k14F_v14z` 03:19 PDT 在 GPU 0,5,6,7 开训**（readout 队列 03:08 以 screen_failed 退出释放 GPU 0；GPU 6 空 ≥ 10 min，按 runbook f8dee27 规则 (a) 自动开，无需共卡）。
  v14 03:18 时 step 1001 / 6531（1.19 s/it，无错误）→ ep 2 ≈ 07:15 PDT 结束，v14z 晚 ≈ 40 min；逐 batch 的 servo_cos_far / ratio_far 噪声大（0.14–0.87 / 0.11–8.2），ep-1 末按窗口均值看 tripwire。
  runs/ 311 GB（readout 线涨了 24 GB），两个 2 ep run 仍在 400 GB 守卫内。
- **v14 ep 1 读数（执行者 05:12 PDT，§8c）**：tripwire 未触发；全程 `servo_cos_far` 0.42–0.47（均值 0.45，平坦）、`l_servo / l_servo_zero` = 0.82 ≈ 1 − cos²——增益拟合是对的，伺服能解释多少完全由方向质量决定；
  `servo_ratio_far` 中位 1.6 / 均值 3.5 是逐行比值取均值的伪象（远距但 xy 几乎不动的 lift / descend / pause 行分母小），不是过冲；θ 漂到 2.5°；`servo_zc_event_frac` 0.76–0.88（原生候选占比，符合预期）。
  0.45 vs 离线 0.667 不可直接比：离线只给 |真实 xy chunk 均值| ≥ 0.05 的行打分（83 %），训练诊断含全部远距有效行且一半 query 是经模型 m_soft 读的增广行。Runbook 05:45（@ 78c31a9）：报告前跑 `geom --cos-min-norm 0`
  （canonical + 增广 demo 标签）给可比的 oracle 远距余弦；自检（cos_far > 0.5）降为诊断项，**判据仍是成功率规则**不变。
- **差距归因（执行者 05:30 PDT，§8d）**：可比口径 oracle 远距余弦 canonical 0.611 / 增广 0.626 ≫ 训练 0.45 → 几何上限不是原因，**模型的对应点 m_soft 是差距（≈ 0.17）**；活动候选 κ 均值 0.056（对偶 softmax 质量弥散），
  frac_far 0.61；v14 ep 2 初段 cos_far 升至 ≈ 0.5。诊断：m_soft 是 14×14 热图的全局期望，热图弥散 / 多峰时被整体质心拉偏（soft-argmax 经典失效）；m_hard 无此偏置但无梯度。
  **M12 已写完、审过、合入（`cvpr27-v11` @ 991d37c，CPU 286 / 11；07:20 PDT TRIGGER Phase 1m 于 `cvpr27-v10` @ 2b2dec1）**：编码器键 `servo_point: soft（默认，位级 = M11）| hard | local3 | local5 | prior5`
  （argmax 邻域 3×3 / 5×5 内的 p 加权均值、梯度经窗内权重；prior5 = 先把 argmax 和窗限制在提示自身点 `cand_pt[a]` 投影半径 3/14 的圆盘内），只换伺服反投影的点，`corr` knockout / 读出 / 损失不变；
  训练诊断（log 步、no_grad）：`servo_cos_far_{soft,hard,local3,local5,prior5}`、有标签时 `servo_cos_far_oracle` / `servo_pt_err_<rule>`（到 oracle 点的中位水平误差）/ `servo_wrong_mode_frac`（argmax 偏离标签点 > 2 patch）。
  探针 `k15_probe_point`：v14 ep-2 EMA 全量热启动、ws2、`log_every 1`、30 步、不存 ckpt，在 F14 评测空出的 2 张卡上跑（≈ 10 min），报告 `results/K15_servo_point_probe.md`。
  读法：local5 / prior5 ≥ oracle − 0.05 → 点规则救回方向（v15 = 该规则）；hard ≈ local5 ≈ soft ≪ oracle 且错峰 > 0.3 → 对应找错地方（v15 = prior5，否则改匹配器）。F14 不过线则当晚开 Screen F15。
- **Screen F14 结果（执行者 10:25 PDT，`K14_servo_geom.md` §10；两版训完 rc 0，守卫未触发、无需删任何东西，runs/ 383 GB；`n_ee_events == n_packed` 500/500）：两版都不过线。**
  v14 / v14z vs L2 孪生：clean **36.8 / 39.2 vs 61.6（−24.8 / −22.4）**；5 cm 独立 21.6 / 20.0 vs 35.0；8 cm 独立 9.8 / 10.6 vs 12.0；10 cm 独立 5.2 / 4.6 vs 5.2；v14 关系模式 5/8/10 cm 24.8 / 16.0 / 9.0
  vs 41.4 / 20.8 / 13.6；pause 40.4 vs 60.2。无任何 8 / 10 cm 格 ≥ L2 + 5（最好 0.0），clean 远低于 L2 − 2 → **按判据 v14 / v14z 不进 7 ep**；knockout corr / R / servo 与 v14z 其余格仍在评，完整报告 `K11_P1k_screen_F14.md` 随后。
- **F14 完整报告（执行者 12:28 PDT，`results/K11_P1k_screen_F14.md`；13 格 × 2 run，结果表 `K11_RESULTS_TABLE.md` §6）**：补齐的格——P2 13.2 / 12.6 vs 21.2；knockout corr clean 19.6 / 20.6（−17 / −19）、8 cm 3.6 / 2.8（−6 / −8）；
  knockout R clean 28.6 / 23.2（−8 / −16）；**knockout servo clean 2.4 / 0.0**（策略完全依赖平移的存在）。方向拆分：L2 在"朝基座挪"上远好于 v14（8 cm 22.8 vs 12.0），伺服只在"远离"上略好（CI 内）。
  训练：v14 的 l_diff 自 1000 步起恒高于孪生 ≈ 0.002（0.0217 vs 0.0200）——残差目标更难，与"不可纠正噪声"的读法一致；v14 与 v14z 所有格都在 CI 内（z 维伺服无可测影响）。
- **我的读法（runbook 10:40 PDT @ 325ae4b）：clean 塌陷是 F13 的同一模式（v13 −17、v14 −22…−25），是"输入平移式伺服"这个机制本身的性质，不是点规则的问题。**
  机制：s 对 chunk 均值的方向余弦 0.45（远距行），|s| 在一半远距行 ≥ 目标本身，而 s 被加到 chunk 的每一步 xy 上；U-Net 只能通过 R 的学习特征间接看到 s，无法度量地抵消其误差，于是 s 的误差直接进入执行动作
  （v13 中 knockout R −24 正是 U-Net 借 R 重建 s 的证据）。点规则最多把方向抬到 oracle 的 0.61 / 0.63——即便几何完美，"chunk 均值指向关键状态点"这一先验也只解释远距 xy 能量的 ≈ 38 %，其余全是不可纠正的噪声。
  结论：下一版改的是**对应信息进入策略的方式**（"何处"要让去噪器看得见、能按阶段加权，而不是开环地平移动作），不是再调伺服。
- **PI 10:55 PDT："我去上课了，你自行决定" → 我定了 v15 并派 Opus M13（worktree `m13_where`，brief `/home/claude/m13_brief.md`；设计 `design/v13_servo_design.md` §7）**：
  编码器键 `where_cond off | on`（活动候选的度量几何 f(10) = [Δ_xy = X − P_a, d = X − ee, |Δ_xy|, dist, κ, valid, closed]，0.1 m 单位、±0.6 m 截断，经零初始化线性投影 `ksp11_slow.where` **加到** U-Net 全局条件 [L2;Z;R] 上）、
  `servo_shift on | off`（off = 不建增益头、s ≡ 0、前置钩子恒等）、`servo_dir goal | delta`（delta = u 取 Δ̂_xy 而非 (X − ee)，φ 加 |Δ_xy|，增益只由 L_diff 学：train `servo_weight 0`）；默认位级 = v14；
  新 knockout `where`；诊断 `where_W_norm / where_inj_rms / where_cond_rms / where_delta_mean / where_delta_big_frac / where_delta_err`、trace `ksp11_where_delta`。两份 yaml：`ksp11_chain_aux_v15`（A：cond，无平移）、`_v15s`（B：cond + Δ 向平移）。
  **Screen F15**：A + B 各 4 GPU，F14 的判据不变；`servo_point` 由探针定；若失败几何的 c_p ≈ 0（策略已到物体），B 的前提不成立 → 只开 A（另 4 卡给 A 的 servo_point 变体）。M13 写完 → 审 → 合入 → TRIGGER（目标 15:00–16:00 PDT 开训）。
- **失败几何（执行者 11:05，`K14_reloc_failure_geometry.md` §2；状态原来就在每条 trial 的 npz 里，无需重跑；8 cm 独立格 500 条/run）**：
  首次闭爪落在挪位物体上：L2 63 % / v14 56 %；其中成功者 c_p −0.05，**失败者 c_p −0.20 / −0.23（沿挪位方向、朝提示位置欠 ≈ 1.6–1.9 cm，垂直误差 1.5 cm）**，只有 ≈ 5 % 真去了"老地方"；
  其余 37 % / 44 % 首次闭爪在别的物体（多数是任务的更早阶段，部分是抓错物体，待拆）。clean 格 |o_p| 中位仅 1.7 cm，无可测位移。
  **v14 评测时 X_target 距最近物体中心中位 4.5 cm**（上界：关键状态点是抓取时的 ee，本就偏离物体中心），成功 episode 并不更准（5.9 vs 4.3 cm）；knockout corr 下 clean 19.6 vs 36.8——策略依赖平移的存在（结构性共适应）。
  **读法**：强假设（"策略去提示的位置"）不成立，弱假设成立——沿 Δ̂ 的系统性 20 % 欠冲，占全部 episode 的 54 %；这正是度量条件 d = X − ee / Δ 能修的东西，**前提是对应点够准**：匹配器精度（探针 `servo_pt_err_<rule>`，待出）
  是任何"何处"用法的瓶颈。F15 仍按 A + B 开（B 的前提以弱形式成立）；`servo_point` 取探针最优规则。
  **8 cm 失败解剖（§2d–2e，L2 500 条）**：成功 60；在物体旁失败 271 = **漏抓 103（欠冲 ≈ 3.5 cm，c_p −0.41）** + 抓到后后段失败 168（c_p −0.14）；闭爪在别处 169 = 合法早阶段后失败 78 + 抓错物体 21 + 闭空 57（c_p −1.1…−1.4，部分是"去老地方闭空"）+ 晚抓到 13。
  相对 clean 的 192 条失败，挪位多出的 ≈ 250 条失败里 ≈ 70 % 在抓取阶段（漏抓 / 闭空 / 抓错），即"何处"问题主导挪位失败——度量条件 d = X − ee 正对此；后段超额 ≈ 70 条（从挪位处出发的搬运外推）。v14 比 L2 多 11 条抓错、12 条闭空。
- **两项正在跑的诊断为下一版定方向**：(1) Phase 1m 探针不变（`servo_wrong_mode_frac` / `servo_pt_err_*` 决定"匹配器是否落在物体上"——任何用当前场景点的设计都依赖它）；
  (2) 新增 CPU 分析 `results/K14_reloc_failure_geometry.md`：8 cm 格每条 episode 的首次闭爪位置相对真实物体位置在挪位向量上的投影 c（c ≈ −1 = 策略去了"没挪位时物体该在的地方"= 提示 / 规范先验占上风；c ≈ 0 = 到了物体、失败在后）
  ——它直接检验"挪位失败 = 缺一个沿 Δ 的修正"这一假设，决定下一版把 Δ = X_target − P_a（提示→当前的关键状态点位移）作为去噪器的条件输入、还是作为由 L_diff 学增益的结构性修正。
- **探针出了（执行者 11:33，`results/K15_servo_point_probe.md`；服务器测试 172 过，一行测试侧 detach 修正已并入 88c809d）**：五种点规则远距余弦 0.483–0.500，**oracle 自己也只有 0.500**；到标签点的中位误差 **2.7 cm**（各规则相同）、argmax 偏离 > 2 patch 仅 **1.2 %**
  → 匹配器落在物体上，0.5 的天花板是"平移目标几何"本身，不是点——与 §7.2 的诊断一致；`servo_point` 保持 soft。评测时的 4.5 cm（到物体中心）确为上界（抓取点 ≠ 中心）。
- **M13 已写完、审过、合入（Opus ≈ 40 min；`cvpr27-v11` @ 197996d 合并 + 88c809d，CPU 297 / 11；`cvpr27-v10` @ 9418b1b 合并，**Phase 1n TRIGGER @ e5303b0，13:30 PDT**）**：如 11:50 条所述；
  投影宽度 = cond_layout 之和 36 D（D = 768 → 27 648）；`check_encoder_train`（delta 需 servo_weight 0、servo_shift off 需 servo_lr_scale 1）接到 launcher；26 份 yaml。Opus 的两点偏离已接受：delta 方向用有界单位向量 Δ/√(|Δ|²+1 cm²)（避免 1/|Δ| 梯度回灌对应）；
  **已知局限**：Δ = X − P_a 在"没挪位"的行上不为零（X ≈ 物体中心的估计，P_a = 抓取时的 ee，差一个按物体恒定的抓取偏置 + 2.7 cm 噪声）——A 的 W 可借上下文学掉常数偏置，B 的单增益不能；若 A 有效，下一步 Δ' = X − X_p（提示关键帧足迹质心反投影，同一感知两侧相消）。
  **Screen F15**：A（`ksp11_chain_aux_v15`）+ B（`_v15s`）各 4 卡、2 ep、F14 协议；评测加 knockout where；报告 `K11_P1n_screen_F15.md` 含两 run 的 8 cm 失败几何与评测时 Δ vs 真实挪位向量。判据同 F14。存储：若 400 GB 守卫只容一个 run → 先开 A、B 等 PI 批删 F14 的 ep-2 resume state（我不代批 runs/ 删除）。
  **执行者 11:50 PDT（`K11_P1n_screen_F15.md` §0–1）**：`BPP_cvpr_k16` 建好、knockout where EXEC-FIX（eval 工具一行）、服务器测试跑中；**存储**：383.4 GB 下两 run 都放不下（峰值各 23.8 GB + 16 GB 预留 = 447）——
  执行者称 PI 10:50 PDT 在其会话中直接授权"磁盘不够时自行删"，据此删了已结束 run 的 resume 材料：F14 两 run 的 ep-2 state / latest / ep-1 EMA（**ep-2 EMA 保留**）、`k11H_{l2,m0}_aug_comb13` 的 ep-13 state / latest（13 个 EMA 全留）
  → 319.3 GB，投影 383 ≤ 400，两 run 都放得下。**A 的 smoke 11:48 PDT 在 GPU 3,4,5,7 开跑**；B 等 GPU 0（v14z 最后一格）空出；GPU 6 的不可见 2.3 GB 进程在 23 % 利用率，不算空闲。
  服务器测试 177 过 + 2 条 v15 测试失败→均为测试侧（U-Net 全局 RNG、首次调用运行态），我修测试（bb7d55a）不动方法代码，执行者复跑 2 过；smoke B 全过（loss = l_diff + corr 到 1e-7、`servo_delta_zero_frac` 0、L_diff 单独到达增益头）。
  **Screen F15 12:44 PDT 开训**：`k16F_v15`（A）GPU 0–3、`k16F_v15s`（B）GPU 4–7，ws4、seed 0、aug w3、2 ep、v92c 初始化、F14 协议；warm start 新键恰为 `where.*`（A）/ `where.*` + `servo14.*`（B）。
  评测四波已 armed（决策格：clean、8 cm 独立、knockout corr / where @ 8 cm 先出）。ETA：ep 1 ≈ 15:10 PDT、训完 ≈ 17:35、决策格 ≈ 18:45、全部 ≈ 22:00 PDT。runs/ 319 GB，峰值投影 383。
- **F15 ep 1 读数（执行者 15:24 PDT，`K11_P1n_screen_F15.md` §3；两 run 15:18 PDT 过 6531 步，无错误；runs/ 361 GB，ep-2 投影 386 ≤ 400）**：A / B 的 l_diff 完全相同且 = v14 的（3000–6531 步 0.0261 vs 孪生 0.0242，高 0.002）——A 没有平移，所以这 0.002 不是平移的锅，是慢通路 / corr 损失共享骨干（v11 起一直如此），不追。
  `where` 投影在长：W_norm 0 → 5.2、注入 rms 0 → 0.04（特征 rms 2.55，未归一化几何）；valid 1.00。**`where_delta_err` 中位 3.0 cm = |X − X_oracle|**（≈ 探针 2.7 cm）→ Δ = X − P_a 跟踪 oracle 抓取点位移到点误差之内；
  于是 `where_delta_mean` 12 cm（big_frac 0.92）是训练混合里提示 vs query 的真实位移分布（aug w3 + 自然初始化散布），**不是我在 TRIGGER 里担心的"抓取点 − 物体中心"偏置**（那偏置在 3 cm 内）——Δ 在训练时就是有信息的，评测挪位 5–10 cm 落在其范围内；"Δ′ = X − X_p" 的改进撤回优先级。
  **B 的增益头在 `servo_weight 0` 下没被 L_diff 训起来**：W_norm 0.038 → 0.025（权重衰减占上风）、shift rms 1.5 mm、g ≈ 0、l_servo = l_servo_zero（F14 的 v14 同期 W 0.32 / shift 0.086）。原因：同一信息已经经 `where` 加性进入条件，平移通路没有梯度压力。**B 的前提（只靠 L_diff 学 Δ 向增益）在 ep 1 被证伪；B ≈ A（到 1.5 mm）。** 我接受为结果而非故障：给增益找有监督目标，唯一诚实的目标 |Δ| 正是 A 经 W 学的东西。
  **Runbook 15:35 PDT（`cvpr27-v10` @ da97825）**：两 run 照跑到 ep 2；B 的评测只做决策格（clean、8 cm 独立、knockout corr / where @ 8 cm）然后停、放卡——A–B 的逐格差作为"几 mm 权重扰动"的评测噪声底（单 seed 协议下第一次有这个数）；
  A 决策格出来即按 F14 判据：**过线 → 立即开 7 ep `k16M_v15`**（`ksp11_chain_aux_v15`、全量增广集同 L2-aug 7 ep、v92c 初始化、seed 0、8 卡；停 A 其余 screen 评测，B 决策格跑完再接卡、不共卡；7 ep 存储先投影 400 GB 守卫，不够则报缺口并 HOLD，不删）；**不过线 → A 全量评测继续**（8 cm 失败几何 + 评测时 Δ vs 真实挪位向量紧随决策格），GPU 4–7 空出留给 Screen F16（代码由我在读完决策格后定）。
- **执行者 15:36 PDT（§3e）两问 → runbook 15:39（`cvpr27-v10` @ e6e2af4）**：(Q1) 7 ep 的参照是 **`k11G_l2_aug7`**（Chain L2-aug：`canonical_aug100` w3、0.5/0.5、v92c、lr 5e-5、seed 0、**ws4**）——我写的 `canonical_aug_comb_f` 是 Combination 混合，错了；`k16M_v15` 取 `k11G_l2_aug7` 的准备行换 `--config ksp11_chain_aux_v15`（+ F15 A 的 corr-camera / v15 标志），**ws4、4 卡**（同全局 batch、同步数，与 85.4 可比；ws8 会多一个差异），≈ 10 h；另 4 卡继续 A 的全量 screen 评测 + B 的决策格，不共卡。
  (Q2) 7 ep 存储：F15 结束后 runs/ ≈ 369.7 + 7 ep 需 62.6 GB = 432 > 400，**缺 ≈ 32.3 GB**。执行者称 PI 今日在其会话中直接授权"磁盘不够时自行删"，拟在 A 过线后删两个 F15 run 的 ep-2 training_state + latest.ckpt（33.2 GB，EMA 保留，余量仅 0.9 GB）。**我既不授权也不反对（无法核实，runs/ 删除是 PI 与执行者之间的授权，记录在此供 PI 查看 / 纠正）**；技术上该排序合理（2 ep screen 的 resume 材料，无人续训）；我明确要求不动：`k11H_*_aug_comb13` 的 EMA、`k11G_l2_aug7` 的 EMA、`k13F_l2` 的 EMA、F14 的 ep-2 EMA；再要余量须向 PI 报数，不是删。代码内守卫是兜底。
- **F15 两 run 17:37 PDT 训完（执行者 §3f，rc 0；runs/ 369.8 GB，与投影一致；评测 17:38 开：A 全量于 GPU 0–3、B 决策格于 GPU 4–7，决策格 ≈ 18:45 PDT）**：ep 2 的 l_diff 与孪生差缩到 ≈ 0.001（0.0211 vs 0.0200）；`where` 投影继续长（W 6.6、注入 rms 0.068、特征 rms 4.8）、`where_delta_err` 中位 **2.75 cm** 平稳、`servo_pt_err_soft` 2.8 cm、wrong_mode ≈ 0；B 的增益头仍惰性（shift 0.8–1.0 mm，g ≈ 3e-4）。`k16M_v15` 已按 `k11G_l2_aug7` 孪生准备好（n_aug 11375、7 ep、ws4、lr 5e-5、seed 0、aug100 w3、v92c；where_cond on / servo_shift off），**未启动**，等 A 的决策格。
- **Screen F15 决策格出了（执行者 19:09 PDT，§4；结果表 `K11_RESULTS_TABLE.md` §7）：不过线，`k16M_v15` 未启动。** A / B / L2 孪生：clean **59.6 / 53.6 / 61.6**；8 cm 独立 **12.2 / 12.2 / 12.0**；knockout corr @ 8 cm 11.4 / 11.4；knockout where @ 8 cm 10.8 / 11.8。判据：8 cm +0.2（要 +5）；clean −2.0（恰在边界）；A − knockout corr **+0.8（要 ≥ 5）→ FAIL**。
  **读法**：(1) clean 回来了（59.6，噪声内）→ F13/F14 的塌陷就是输入平移，`where` 输入不伤 clean；(2) 8 cm 纹丝不动、两个 knockout 几乎零代价 → **策略在评测时根本不用给它的度量"何处"**，尽管信号是对的（训练 `where_delta_err` 2.8 cm）。训练日志早说了：A 的 l_diff = 孪生到 0.001——`where` 通道不降扩散损失，就没有任何东西训 U-Net 去读它。为什么没损失：训练分布内当前图像已经告诉策略物体在哪（提示 vs query 抓取点位移均值 12 cm 的 demo 它不靠 where 也拟合了），度量通道与图像通路冗余；只在评测挪位——图像通路泛化差、提示的世界坐标把策略往提示位置拉（K14 §2 的 −20 % 欠冲）——它才有用。**训练里从不需要的通道，评测时不会被读。下一版必须让对应在训练中"必要"，而不只是"可用"。**
  (3) **噪声底**：B = A 到 1 mm，clean 却差 **+6.0**（单任务最多 12/50），8 cm 三格 0.0 / 0.0 / −1.0 → 500 trial 下 clean 差 < 6 不可读（判据第 2 条"恰在边界"两边都是噪声）；8 cm 格很紧。单 seed / 500 trial 协议不变，但以后 clean 的比较按此读。
  (4) 02:05 UTC 起有一个我们看不见的进程占满 8 卡各 14 GB（GPU 4–7 利用率 72–98 %），不是我们的，压在 A 的 wave-2 评测之上；A 的评测继续，不在它用的卡上新开任何东西。
  **Runbook 19:20（`cvpr27-v10` @ 3537e0d）**：A 全量评测继续 + 完整报告（含 A 8 cm 失败几何、**评测时 Δ vs 真实挪位向量**——决定 v16 能否依赖 Δ）；**oracle 诊断**（EXEC-FIX，分析用、特权标注）：`--prompt-ee-shift oracle` = 把真实挪位向量加到提示的原始 `ee_pos`（整条提示），关系模式 8 cm 上 A 与 L2 各 500 条——抬 ≥ 5 → 提示的世界坐标就是那股拉力，v16 = 由对应驱动的提示重锚定；不抬 → 拉力在提示图像 / 学到的空间先验，v16 另找杠杆；并问执行者 BPP 提示 token 的低维字段与归一化入口（v16 要在该编码器之前改提示坐标）。
  **v16 候选（待与 PI 定）：对应驱动的提示重锚定**——把提示里关键状态邻域的世界坐标按对应位移 Δ_k = X_k − P_k 平移后再给策略（"显式对应给何处"的字面形式）；训练时 Δ_k ≠ 0（均值 12 cm），重锚定后的提示与 query 更一致，L_diff 必须可测地下降，策略学会依赖它；评测时提示跟着挪位物体走；knockout corr 由构造必然伤。
- **执行者 19:32 PDT（§5）**：(a) BPP 提示 token 的事实：低维键 `ee_pos`(3，世界绝对坐标) / `ee_ori`(6) / `gripper_states`(2) 每 1 Hz chunk 一行，各自一个 Linear token，与 2 个图像 token + 1 个动作 token（20 步 delta 展平）由 AttentionPool 合成**每 chunk 一个 token**；`ee_pos` 用 range 归一化到 [−1,1]（scale ≈ 3.27/3.01/4.46），**8 cm 平移 ≈ 0.25 归一化单位**——提示的世界坐标确实进 token，oracle 检验有意义；v16 的入口 = `KSP11Policy.prompt` 收到的原始 `prompt['obs']['ee_pos']`（归一化之前）。(b) `--prompt-ee-shift oracle` 已写并单测（EXEC-FIX，分析用）；约束：挪位向量按 init 播种，一个 batch 25 个 env 25 个向量，而块几何每提示一份 → **须 `--n-envs 1`**；reset 后读挪位记录、恢复 RNG 重新 prompt，RNG 流与普通格一致。**Runbook 19:50（@ c36281b）**：4 个匹配格（A / L2 × 普通 / oracle，关系 8 cm，`n_envs 1`），接在 A 的评测流之后跑在 GPU 0–3（外来进程压在我们之上，4–7 仍不碰）；抬 ≥ 5 → 提示世界坐标是拉力 → v16 = 对应驱动的提示重锚定；否则 v16 另找杠杆。
- **v16 候选已写成 `design/v13_servo_design.md` §8（候选，待 oracle 诊断与 PI）**：死因 = 通道"可用但在训练中不必要"（§8.2）；候选 = **把当前末端表达在被匹配的关键状态系里**：BPP 的 receding 低维 token 喂 `ee_pos − Δ_a`（xy，a = 活动关键状态，Δ_a 来自对应；无效行 Δ_a = 0 → 位级回到 L2），每步一次输入编辑、闭环、动作上不加任何东西（形式 b）；或等价的提示重锚定（形式 a，需每步重算提示 token）。训练时 Δ_a 均值 12 cm 不为零，重表达后的输入与提示更一致 → L_diff 应可测下降 → 梯度经 Δ_a 回到匹配器（L_diff 第一次直接训对应）；knockout corr 由构造必伤。**Runbook 19:38（@ 429b645）加第二组 oracle**：`--ee-shift oracle`（当前 ee 减真实挪位向量，n_envs 25，A 与 L2，关系 8 cm，与现有普通格比）先跑，再跑 n_envs 1 的提示平移 4 格；(b′) 抬 ≥ 5 → v16 = (b)；只 (a′) 抬 → (a)；都不抬 → ee token 不是杠杆，另找。
- **执行者 19:41 PDT（§5e）**：两个 oracle EXEC-FIX 都已写好、单测通过（`--ee-shift oracle` 按 env 从当前原始 `ee_pos` 减挪位向量，n_envs 25 可用）；oracle 队列已布在 GPU 0–3（A 的 wave 4 开始后 GPU 2–3 空出 → 先跑 ee-shift 对（A、L2 各 500，关系 8 cm），再 n_envs 1 的 1-trial smoke 定每 trial 时间，然后 4 个提示平移格）。ETA：A wave 3 ≈ 22:10 PDT 结束 → ee-shift 对 ≈ 22:10–23:40 PDT 出。注意：L2 的普通关系 8 cm 格（20.8）跑在 k13 树，ee-shift 的 L2 格跑在 k16 树（L2 路径相同，报告中标注）。
- **F15 A 的 wave 2–3 + 第一个 oracle（执行者 23:39 PDT，结果表 §7）**：A vs L2 孪生——独立 5/8/10 cm **34.2 / 12.2 / 6.8** vs 35.0 / 12.0 / 5.2；关系 5/8/10 cm **38.0 / 21.0 / 15.0** vs 41.4 / 20.8 / 13.6；pause 55.0 vs 60.2；knockout corr clean 58.2（−1.4）、knockout where clean 52.8（−6.8，在 6 点噪声底边缘）。**A 在每一格都 ≈ L2**：where 条件通道全程未被使用，判据在所有格上都不过（10 cm +1.6 / +1.4）。
  **oracle (b′) 当前 ee 减真实挪位向量，L2 关系 8 cm：22.2 vs 普通 20.8 → +1.4，不抬。** 读法：当前 ee 的坐标 token 不是定位的杠杆；但 (b′) 有一个混淆——若策略用"图像里的物体 − 本体 ee"做度量，减 o 会让它过冲 o（图像物体在 p+o、ee 读作 e−o），相位对齐的收益可能被抵消；**(a′) 提示 ee 加 o 才是干净的反事实**（相位对齐 ✓、图像−本体度量 ✓、只剩提示图像的拉力），等 n_envs 1 的 4 格（A 的 ee-shift 格也在跑）。(a′) 抬 → v16 = 形式 (a)；不抬 → ee 坐标通道整体无关、拉力在视觉域 → v16 必须在视觉域给"何处"或改训练制度（见下条候选）。
  **第二候选 v16-M（"遮挡逼近"训练；设计待写、待 PI）**：训练时以概率 p 把当前 agentview 中活动物体的像素邻域遮掉（标签 `ksp11_corr_px`，训练标签、论文披露）只给 BPP 的观测编码器，匹配器看原图，where 条件照给；评测不遮。逻辑：度量通道在训练里"不必要"是因为图像已给出物体位置——遮掉它，L_diff 就必须经 where 走逼近段；评测挪位时策略已学会按度量"何处"逼近，近段靠腕部相机收尾。风险：策略在 clean 上是否因依赖 2.8 cm 精度的 where 而多漏抓；两条路线在评测时同时存在而不一致时的权衡未知。
- **F15 收尾 + oracle (b′) 的几何（执行者 11-01 00:05 PDT，§5f / §6a）**：A 的 P2 25.2（L2 21.2）、knockout R clean 57.2；10 cm 独立 / 关系 +1.6 / +1.4（判据不变）。**A 的 8 cm 失败几何逐类 = 孪生**（near-成功 45/45、near-抓到后败 161/168、near-漏抓 101/103 …，c_p 差几百分之一）：where 输入对夹爪去哪毫无影响。
  **oracle (b′) 当前 ee 减真实挪位向量（关系 8 cm，n_envs 25）：A 18.4 vs 21.0（−2.6）、L2 22.2 vs 20.8（+1.4）——成功率不动；但几何大动：L2 首次闭爪的 c −0.33 → −0.08、漏抓 116 → 94、到第 2 阶段 182 → 209。****读法（今天最有用的结果）：提示锚定的欠冲是真的、ee 坐标 token 是它的杠杆、oracle 把它修掉了——但 2 ep 下成功率的瓶颈在下游（抓取质量与后续阶段），不在逼近几何。任何"何处"机制在 2 ep 的成功率上限就是这个 oracle（+1.4），≥ L2 + 5 不可能达到；2 ep screen 量错了量，它能看见的是几何（c_p、漏抓数、到第 2 阶段数）。**
  **执行者报"评测时 where 误差 6–10 cm（训练 2.8 cm）"需先分解**：Δ − o_prompt = (X − obj_now) − (P_a − obj_prompt)，后者 g 是提示的**抓取偏置**（抓取时的 ee ≠ 物体位置，沿口 / 把手抓有几 cm），按任务恒定、不为零——训练指标 `where_delta_err` = |X − 物体标签| 看不见 g（我在 ep 1 撤回"已知局限"是错的）。clean 下 o = 1.7 cm 而 |Δ − o| = 6 cm，很可能主要是 g；若是，修法是原计划的 **Δ′ = X − X_p**（提示物体用同一感知定位，g 两侧相消），不是换匹配器。
  **Runbook 00:10（`cvpr27-v10` @ e6dbe0f）**：(1) 分解评测误差：|X − obj_now|（匹配器本身的评测误差）、|g| = |P_a − obj_prompt|、|(X − g) − obj_now|（Δ′ 理想值），远 / 近拆分；(2) **同一 ee-shift oracle 跑在 7 ep 主模型 `k11G_l2_aug7` 上**（关系 + 独立 8 cm，各 500，含失败几何）——这是任何逼近修正机制在全训练下的上限：抬 ≥ 5 → 机制值得做、screen 必须改读几何；不抬 → "何处"在 7 ep 也不是成功率杠杆，与 PI 重谈方法；(3) §6b 的 4 格提示平移（5 任务 × 50，n_envs 1，≈ 02:00 PDT）照跑。不开训、不删。
- **分解出了（执行者 00:16 PDT，§5g）：是匹配器，不是 g。** |X − obj_now| clean **4.9** / 8 cm 独立 **9.0** / 关系 **8.5 cm**（训练行 2.8），|g| 只 ≈ 2 cm，Δ′ 无用。**误差随挪位增大**——外观匹配不该在乎物体在哪，随位移增长的误差是位置先验在漏：嫌疑一 `learned_aux` 的 CorrAdapter（帧内自注意力作用在带位置信息的 DINO token 上，由训练任务位置上的辅助损失训出）；嫌疑二 soft 点本身（κ ≈ 0.06，94 % 质量弥散，留出场景上弥散部分把均值拉得更远）。**这是整条"何处"线的真正瓶颈，而且是个可离线回答的感知问题。**
  **Runbook 00:30（`cvpr27-v10` @ 1164a42）K16 感知探针**：EXEC-FIX `--dump-frames`（首次闭爪前每次调用的 agentview / 腕部帧、ee、各物体位置、活动候选）→ A 在 5 任务 × 10 init × {clean, 8 cm 独立, 8 cm 关系} 重跑一小份；离线用 A 的 ep-2 EMA 算每种变体的 X：shipped（learned_aux + soft，须复现 4.9 / 9.0 / 8.5）、learned_aux + hard / local5 / prior5、**frozen**（无 adapter，同骨干）× soft / hard / local5，报 |X − obj|_xy 远 / 近中位数、κ、错峰率，对照 K15 训练行 2.7 cm。读法：某变体在 8 cm 场景 ≈ 3 cm → 对应可迁移，v16 建在该变体上，"何处"线继续；全部 ≥ 7 cm → 这些特征上的对偶 softmax 定位不了挪位的留出物体，与 PI 重谈（感知优先）。7 ep oracle 与 §6b 照跑（7 ep oracle 优先占卡）。
- **执行者 00:26 PDT（`results/K16_matcher_generalisation.md` §0）**：改为在线探针 `--corr-probe`（比我设计的 dump + 离线重算更好：复用已编译的提示侧）——在策略算几何的那一刻顺带算 {learned_aux q, frozen q（同骨干、同 ω / τ、无 adapter）} × {soft, hard, local5, prior5} 的点并用策略自己的反投影，每次调用一行 jsonl；校验：learned_aux + soft 必须等于 shipped X 并复现 4.9 / 9.0 / 8.5。格：A ep-2 EMA，§6b 的 5 任务 × 10 init × {clean, 8 cm 独立, 8 cm 关系}；n_envs-1 作业后 smoke，7 ep oracle 之后跑 3 格（GPU 0–2）。接受。
- **oracle (a′) 提示 ee 加真实挪位向量（执行者 01:05 PDT，§6b；n_envs 1，5 任务 × 50，关系 8 cm，四格同码同种子）**：A 28.4 → 30.4（+2.0）、L2 32.0 → 31.6（−0.4），**成功率不抬，几何也完全不动**（c −0.38 → −0.35 / −0.35 → −0.39；§6a 的当前 ee 平移是 −0.33 → −0.08）。**读法：往提示位置的拉力不经提示的 `ee_pos` token，而是当前本体 `ee_pos` token 上学到的"绝对位置先验"**（当前 ee 对着学过的图像 / 提示上下文读，锚在训练位置上）；只有把当前 ee 表达到提示系里才解锚。两种形式对这个策略不等价：(b) 作用于几何，(a) 什么都不做；2 ep 成功率都不抬。→ v16 若做，只能是 (b)（`ee_pos − Δ_a`），且前提是 Δ_a 在评测分布上够准（K16）、以及 7 ep 下几何修正能换成成功率（§6c，08:04 UTC 开跑，≈ 2 h）。
- **11-01 11:15 PDT：执行者自 01:12 PDT（a65e711）起无推送 10 h。** 按其时间表，7 ep oracle 四格（01:04 开跑，≈ 2 h）与 K16 三格（其后 ≈ 1 h）应在 ≈ 04:30 PDT 前出完——结果很可能已在服务器上但未推送（`K11_P1n_screen_F15.md` §6c、`K16_matcher_generalisation.md` §2），或执行者会话已停。我无法重启它；**请 PI 回来后戳一下执行者会话**（或告诉我它已被停）。watcher 继续盯。期间我不动方法代码。
  **昨夜结论一页（供 PI）**：(1) F15 不过线：clean 回来（59.6 vs 61.6），8 cm 不动（12.2 vs 12.0），knockout corr / where ≈ 0 —— where 条件通道在训练里"可用但不必要"，策略不读。(2) 噪声底：近乎同一模型（B = A 到 1 mm）clean 差 6.0，500 trial 下 clean 差 < 6 不可读；8 cm 格紧。(3) oracle：把真实挪位向量从**当前** ee 减掉 → 提示锚定的欠冲消失（c −0.33 → −0.08、漏抓 ↓、到第 2 阶段 ↑）但 2 ep 成功率不动（+1.4）——拉力是当前 ee token 上的绝对位置先验（提示 ee 平移什么都不改），2 ep 的成功率瓶颈在下游（抓取 / 后续阶段），**任何"何处"机制在 2 ep screen 上都到不了 +5**；7 ep 上是否能换成成功率 = §6c（待）。(4) 匹配器在评测分布上不迁移：|X − 物体| clean 4.9 / 8 cm 9.0 cm（训练 2.8），误差随挪位增大 = 位置先验在漏（嫌疑 learned_aux adapter / soft 点）；K16（待）判 frozen / hard 是否 ≈ 3 cm。(5) v16 若做只能是形式 (b)：`ee_pos − Δ_a`（当前 ee 表达到被匹配的关键状态系里），前提 = K16 找到可迁移的对应 + §6c 显示 7 ep 下几何修正能换成功率；两者任一不成立，方法要重谈（感知优先 / 读几何而非成功率的 screen）。
- **执行者 11-02 09:12 PST 推送（其会话昨夜中断，结果 11-01 上午就出了；注：11-01 02:00 起太平洋时间为 PST，前面 11-01 的 "PDT" 标签按 PST 读）：§6c 7 ep oracle + K16 §2。**
  **§6c（`k11G_l2_aug7` ep-7 EMA，关系 8 cm）：普通 42.4（第一个 7 ep 关系 8 cm 格，进论文表；2 ep 孪生 20.8）→ 减真实挪位向量 23.8（−18.6）**。几何：7 ep 的欠冲只有 c −0.16（2 ep −0.33）——**7 ep 的策略已经从图像纠正了 ≈ 84 % 的挪位**；减全量 o 变成过冲（c +0.05），抓取崩掉。一个"何处"修正还能补的残差 ≈ 1.3 cm（漏抓类 77/500 的 c_p −0.31 ≈ 2.5 cm）——**低于匹配器在好物体上的精度（2–3 cm）**。独立 8 cm 的 oracle 格无效（EXEC-FIX 在独立模式下没有 displacement 字段，0/500 施加；普通格 27.0 复核了 28.6）。
  **K16 §2：匹配器误差是按物体的，不随挪位增长。** cream cheese 2–3 cm、bowl 3–7 cm（clean 与 8 cm 相同，= 训练行水平）；**酒瓶 13–16 cm 到处如此、错峰率 0–2 %** → 匹配找到了瓶子，是 **`servo_z_at event` 把落在高处（瓶身上部）的 patch 反投影到抓取高度平面** 的几何 bug（高物体通病）；§5g 的 "4.9 → 9.0" 是各格里酒瓶任务占比不同的合成效应。frozen 在非高物体上更差（bowl 4–20 cm，错峰 17–60 %），hard / local5 / prior5 不优于 soft。
  **我的结论（给 PI 商讨）**：(1) **"度量何处修正逼近"这条线（v13 → v15）在本基准 7 ep 上没有空间**：图像通路已纠正 84 %，残差低于对应的精度；再出一版 servo / where 不可能过线也不可能给 7 ep 加分——前提在 2 ep 成立、7 ep 基本消失。我不再沿这条线迭代。(2) 高物体反投影是真 bug，无论后续怎么用对应都要修（方案：用抓取前关键帧里 P_a 投影处的 patch 做点对点对应 → 同一物理点、同一高度，顺带消掉 g）。(3) D 还可能有空间的地方：独立模式（7 ep 独立 8 cm 27.0 vs 关系 42.4，差 15 点——每个物体各自挪，第二阶段的放置目标 / 选错物体）与超出增广范围的挪位（12 cm：图像通路的纠正是否掉下去）。已让执行者出这两处的失败几何与 12 cm 格（runbook 09:35 @ 30ad6bf，连同独立模式 oracle 修复复跑与高物体高度核算）。不训、不删。
- **执行者 09:21 PST（§6d、K16 §3）**：**7 ep 独立 vs 关系 8 cm 的 15 点差（365 vs 288 次失败）主要在第二个子任务的抓取：被单独挪走的第二个物体 106 次"从未抓到"（净 +68），其余 +25 在任务 1 的放置（目的地没跟着动）、+19 在任务 1 的抓取。**第一个物体的逼近在 7 ep 已被图像通路基本纠正（c −0.16）；丢分在**后一个关键状态的物体被独立挪动**时——"没抓到"而不是"抓错"（7/113）。而 `gen_aug_demos.py` 只挪子任务 1 的物体（独立）或 + 其地标（关系）：**增广数据里子任务 2 的物体从未被挪过** → 这是训练覆盖的缺口，也是唯一还有空间的 regime（≈ 21 点）。K16 §3 量化确认高物体 bug：酒瓶匹配到的 patch 在瓶底附近，P_a 平面高出 10.1 cm → 12–15 cm 误差；按匹配面自身高度反投影 3.5 cm；bowl 说明平面应取"匹配面的高度"而非固定体高。
  **Runbook 09:55（@ 212838f）**：(1) 7 ep 独立格里任务 2 逼近的 c / c_p（策略是去提示里物体 2 的老位置，还是到了物体 2 抓不上）；(2) **分阶段 ee-shift oracle**（任务 1 未完成时按物体 1 的位移、完成后按物体 2 的）= 按关键状态的"何处"在全训练下的上限；(3) 增广数据覆盖核对（哪些物体被挪过；留出任务中子任务 2 为可动物体的数量）；(4) 12 cm 两格照跑。
  **给 PI 的两条路**：(A) **数据**：把生成器扩到"每个子任务的物体各自挪"（replay 本来就按子任务偏移），重训 L2-aug 7 ep（≈ 10 h）——大概率把独立 8 cm 从 27 抬上去，仍在"关键状态定义增广"的故事里；D 进分析段（oracle 解剖是很强的分析）。(B) **推理期 D**：按关键状态逐物体的 where 让策略真用上——需要平面高度修复 + 让 where 在训练里"必要"的制度（遮挡）+ ≥ 2 轮 screen + 7 ep，13 天内风险高；且同样的 trap：训练里物体 2 不挪，where 对它也"不必要"。我倾向 (A)，并把 (2) 的 oracle 上限作为分析段的核心数字。
- **执行者 09:37 PST（§6e / §6g）：前提在后一个关键状态上成立。** 7 ep 独立 8 cm，完成了子任务 1 的 300 条里，4 阶段任务中物体 2 "从未抓到"的 82 条，其逼近点 **c −0.66 / c_p −0.62、距物体 2 7.3 cm**——策略往提示里物体 2 的老位置走了三分之二（物体 1 的同一量是 −0.16）；抓到了的 c −0.41 / −0.19。3 阶段任务（先开门 / 开灶）的单物体失败也 −0.37。**数据核对：9 788 条"子任务 1 有可动物体"的增广 episode 里 0 条挪过子任务 2 的物体**；留出 10 任务中 7 个是 4 阶段（暴露于此缺口）。→ 图景清楚了：**数据覆盖到的关键状态（物体 1），7 ep 的图像通路纠正 84 %，度量 where 没空间；数据没覆盖的关键状态（物体 2），策略按提示位置走（c −0.66），where 前提成立、空间 ≈ 21 点。**分阶段 oracle（按关键状态切换的 ee-shift）在跑 = 这块空间的全训练上限；12 cm 两格与独立 oracle 修复格同跑。
  **我的建议（待 PI）：两条并行。** (A) 生成器扩到"每个子任务的物体各自挪" + L2-aug 7 ep 重训（4 卡，≈ 10 h）——保主数字（独立 8 cm 27 → 上去），仍是"关键状态定义增广"；(B) **D 的一枪，命题变得可检验**："度量 where 让策略对训练里从未挪过的关键状态也能定位"——v16 = where 条件（v15 A）+ 平面高度修复（匹配面高度）+ **遮挡逼近训练**（训练时把活动物体在 agentview 里遮掉给 BPP 编码器，让 where 在训练里必要；对物体 1 学会读 where，迁移到从未挪过的物体 2）；训练数据仍只挪物体 1（与 L2-aug 同），评测独立模式物体 2 挪位 → L2-aug 走老位置（−0.66）、ours 到物体 2——这是 D "跨关键状态泛化"的直接证据，(A) 则是"数据全覆盖"的对照。2 ep screen 改读几何（物体 2 逼近的 c、clean 在噪声内），再 7 ep；时间：Opus 半天 + screen 9 h + 7 ep 10 h → 11-05 出；与 (A) 各用 4 卡并行。风险：遮挡对 clean 的影响、3 cm 对应精度、只有一枪。
- **执行者 10:24 PST（§6c′ / §6f）**：独立 8 cm 整段 ee-shift（修复后）27.0 → 12.6：逼近修好（c −0.21 → −0.02）但搬运 / 放置期间 ee 仍被平移而目的地没动 → 任务 1 放置失败 87 → 141——是 oracle 自身的伪象（按关键状态切换的 where 在放置阶段 Δ = 0），不是机制的；分阶段 oracle 到任务 1 放置前同样有此伪象。**12 cm（超出增广范围）**：关系 19.8（首次逼近仍 c −0.16，失败变成抓错物体 42 → 90：挪 12 cm 后目标落到别的物体的提示位置附近——"哪个物体"的错，外观匹配的关键状态正对此）；独立 6.2（物体 1 逼近 −0.37、物体 2 −1.00：两个关键状态都往提示位置走）。Runbook 10:40（@ 291d857）：加**按关键状态切换的 oracle**（物体 1 位移到抓住为止 → 目的地位移（未动则 0）到任务 1 完成 → 物体 2 …）= 诚实的上限；其余等 PI 定。
- **执行者 10:35 PST（§6h）分阶段 oracle，7 ep 独立 8 cm：27.0 → 23.0。** 两个逼近都修好了（物体 1 c −0.21 → −0.04；物体 2 −0.66 → −0.30，"从未抓到" 106 → **59**），但物体 1 的平移持续到搬运 / 放置（目的地没动）→ 任务 1 放置失败 87 → 133（+46）把子任务 2 的 −47 抵消。按关键状态切换的 `oracle_ks`（抓住即切到目的地位移，未动则 0）正是去掉这个伪象，在跑，≈ 11:45 PST 出——它才是"按关键状态的 where"的诚实上限；按 §6h 的分项推算应在 27 + ≈ 10 左右。
- **按关键状态切换的 oracle 出了（执行者 11:37 PST，§6i；7 ep 独立 8 cm）：27.0 → 30.8（+3.8，CI 重叠）。** 两个逼近都修好（物体 1 c −0.04、物体 2 −0.66 → −0.14，"从未抓到" 106 → 61），放置伪象大部分去掉（133 → 103，仍比普通 87 多 16：切换时 ee token 跳 8 cm，策略没见过），但救回来的逼近多数死在后段（任务 2 放置 44、全阶段到达仍败 13）。**结论：在 7 ep 上，即使是完美的、按关键状态的 where（以 oracle 形式经当前 ee token 给进去），独立 8 cm 也只抬 ≈ 4 点——逼近不是独立模式的主瓶颈，覆盖外的后段（抓取质量 / 放置）才是；而这些 where 解决不了，只有数据覆盖能。**
  **我的决定（按 10-31 的授权；代码级、可逆、不占 GPU）：派 Opus M14 扩展生成器**（worktree `m14_each`，brief `/home/claude/m14_brief.md`）：新模式 `each` = 场景里每个可动物体各自挪 Δ_n（镜像评测的独立模式；`offsets()` 本就按物体字典偏移；联合可行性检查；现有模式位级不变）+ launcher 多 aug 根 + CPU 测试 + worklog。随后由执行者生成 `canonical_aug100_each`（同 100 任务 / demo / draws / distances）、渲染 256、打标签，**L2-aug 7 ep 重训**（4 卡 ≈ 10 h，与 `k11G_l2_aug7` 同协议；存储需 ≈ 63 GB，runs/ 370 → 缺 ≈ 33 GB，**删除是 PI 的事**）。D 是否再做推理期的一枪（(B)，上限按 §6i 只有 ≈ +4）由 PI 定；我的建议是 D 进分析段（oracle 解剖是完整的、可发表的分析），主方法 = 关键状态结构（B）+ 关键状态定义的增广（全覆盖）。
- **M14 写完、审过、合入（Opus ≈ 30 min；`cvpr27-v11` @ 533e04e，CPU 306 / 11；`cvpr27-v10` @ e43d7fa 合并，Phase 1o TRIGGER @ 98b100b，12:11 PST）**：`gen_aug_demos.py --modes each`——每个可动物体各自挪 Δ_n（子任务物体先、再其余；逐个放置、联合可行性、`--each-attempts` 32）、可动地标用自己的 Δ、记录加 `deltas` / `directions`、demo key 用 50–99 段（与 aug100 并集不撞 UID）、现有模式位级不变（Opus 用改前函数在假场景上生成 34 条记录做回归，11 个人工突变全被测试抓住）。**启动器多根被阻塞**（代码在 `tools/ksp/aug_data.py` + `ksp9/imagesrc.py`，Opus 不能动；worklog 给了 ≈ 40 行的最小改法）→ 执行者按 worklog 的配方在磁盘上合并成 `canonical_aug100_v2`。TRIGGER：checkout `BPP_cvpr_k17` → 1 任务 smoke → 生成 100 任务 `each` → render256 → 标签 → 合并 → **准备** `k11G_l2_aug7e`（= `k11G_l2_aug7` 换数据根，其余相同）→ 评测含独立 8 cm 的阶段拆分与 12 cm 格；**7 ep 的启动等 PI 定存储**（缺 ≈ 33 GB，我不授权删除）。时间：数据 ≈ 4–6 h，7 ep ≈ 10 h → 不被存储卡住则 11-03 下午出。
- **执行者 12:19 PST（`results/K11_P1o_aug_each.md` §1–4）**：`BPP_cvpr_k17` 建好、20 条 CPU 测试过；**1 任务 smoke 全过**（49 条 `each` episode 全部 4 个可动物体都挪、|Δ| = distance、key ≥ 50、子任务 2 的物体每条都在；保留率 3/5/8 cm 65/41/38 %，主要是 place_miss；无 free-joint 错误）；**100 任务全量生成 12:18 PST 开跑**（40 workers，8 卡全空、无外来进程）→ render256 → 标签 → Stage-0 检查，链 ≈ 17:00–18:00 PST 完；磁盘合并 ≈ 1.7 TB 写（NAS 充裕）。7 ep 存储按 L2 的实际体积重算：53.3 GB，runs/ 371.2 → **缺 24.5 GB**；候选仍是 F15 两 run 的 ep-2 state + latest（33.2 GB）；执行者已在其会话里直接问 PI，启动等答复。
- **执行者 14:33 PST（§5–6）：`canonical_aug100_each` 生成完**（100 任务 2 h 02 min，0 错误；**5768 条 `each` episode**，aug100 为 11375；258 GB 原始；key 全在 50–99 段）。**覆盖检查：子任务 2 的物体在 5763 / 5768 条里被挪，剩 5 条都是 `turn_on_the_stove_and_then_put_the_bowl_on_the_plate`（阶段 1 无物体、阶段 2 的 bowl 全挪）→ 实际 100 %**（对照 aug100：0 / 9788）；每个物体 |Δ_n| = 该条的 distance（0 违例）。保留率 3/5/8 cm **70.2 / 54.0 / 40.1 %**（attempts 各 3512；8 cm 时 grasp_miss 1016 成最大失败类——子任务 2 的物体挪开后离回放的接近轨迹更远；replay0 基线 87.8 %）。链在跑：render256（24 workers，GPU 0–7）→ world → labels → `check --strict` → Stage 0，**ETA ≈ 01:00 UTC = 17:00 PST**。**磁盘合并已准备并挂起等 `EACH_CHAIN_DONE`**（`k7/k11/merge_v2.sh`：raw + 256 逐任务 h5py copy 不重压、`total` 求和、manifest 拼接、标签硬链接 + `index.json` 合并、全程断言 UID 不相交；1 任务测过：165 + 71 = 236 组、`actions`/`states`/`agentview_rgb` 位级相同、6.8 GB 26 s）。合并后自动**准备（不启动）`k11G_l2_aug7e`**：`prep7.sh` 的 `k11G_l2_aug7` 行逐字 + `--aug-root canonical_aug100_v2 --aug-256-root canonical_256_aug100_v2`，`aug_plumbing` 校验 + 配置 diff + 5 步 ws2 smoke。**启动仍等 PI 的存储决定（缺 24.5 GB）。**
- **执行者 15:44 PST（§7）：存储已解决、启动已挂起。** 执行者称 PI 在其会话里批了（≈ 15:00 PST，"可以，删了就开训"；这是执行者转述）；它删了 `k16F_v15` / `k16F_v15s` 的 `training_state/epoch_000002` + `latest.ckpt`（删前确认无进程在用），两 run 的 EMA、日志、prep/retention json 全留。runs/ 删前 346（他人的 run 自 §4 的 371.2 缩了）→ **315 GB**，7 ep 投影 **368 ≤ 400**。`k7/k11/aug7e_launch.sh` 在跑：等 `AUG7E_PREPARED` + smoke `rc=0 errors=0` → 复核存储投影 → 取前 4 张 ≤ 10 % util、< 2 GB 的卡 → **只启动一次** `k11Gtrain.sh k11G_l2_aug7e ksp11 <gpus> 29841`（= `k11G_l2_aug7` 的启动器 `BPP_cvpr_k111E`）。ETA：链 01:00 UTC → 合并 1–1.5 h → 准备 + smoke → **启动 ≈ 02:30–03:00 UTC（18:30–19:00 PST）**；7 ep ≈ 10 h → **评测 ≈ 05:00 PST 11-03 起**，评测矩阵（k11G_l2_aug7 全矩阵 + 独立 8 cm 阶段拆分 + 12 cm 两格，≈ 4 h）→ 11-03 上午出 `K11_P1o_aug_each.md` 结果段。
- **执行者 11-03 05:57 PST（§8）：合并完、`k11G_l2_aug7e` 已开训。** 链比 ETA 晚 ≈ 7 h（`EACH_CHAIN_DONE` 08:12 UTC = 00:12 PST；标签 5768 / 5768、Stage 0 frac_same_K 0.796）。**`canonical_aug100_v2`：raw + 256 各 100 / 100 合并、manifest + 标签合并、`check --strict` 干净、n_aug 17143 = 11375 + 5768**；配置 diff 对 `k11G_l2_aug7` 只差 aug 根、run_dir、数据 sha256（7 ep、ws4、lr 5e-5、seed 0、w3、0.5/0.5 全同）。Smoke 1 在 0414 g0,1 `rc=1`（外来作业占着，12 s/it）→ 等待器按设计全停、未启动；Smoke 2 在 1010 g4,5 `rc=0`（2.4 s/it；16 条 traceback 全是良性的 multiprocessing `.nfs` 清理 OSError）。**启动：09:35 UTC（01:35 PST）在 1010 GPU 4–7**，`k11Gtrain.sh` + `BPP_cvpr_k111E` 8efa942+aug-plumbing；runs/ 315、投影 368.3 < 400。**注意：PI 10-28 的规则是"只用 0414 和 A100，1010 先不要用"；执行者称 PI 11-03 在其会话里放开了 0414 / 1010 / 1012（"哪个先空用哪个"）——这是执行者转述，待 PI 确认。** 进度：ep 1 EMA 11:30 UTC、ep 2 EMA 13:02 UTC，≈ 1.5 h / ep → **7 ep ≈ 20:40 UTC = 12:40 PST 11-03**，随后评测矩阵 ≈ 4 h → **结果 ≈ 17:00 PST 11-03**。
- **执行者 11-03 07:47 PST（§9–10）：1010 上的 run 按 PI 要求停了，改在 0414 续训。** 执行者称 PI 在其会话里说"你把1010的kill了，让给别人"（07:44 PST）——与 10-28 的 GPU 规则一致，上一条的"放开 1010"疑问就此了结。停时 **3 / 7 ep 完**（ep 4 ≈ 75 %）；留 `epoch_0001–0003_ema.ckpt` + `latest.ckpt` + `training_state/`（ep 3 末）；1010 g4–7 已归零。**续训排队在 0414**（`k7/k11/aug7e_resume0414.sh`）：PI 说 0414 现在有人要用、有人预约，**先等 1 h（到 16:47 UTC = 08:47 PST）**，之后每 2 min 找 4 张 ≤ 10 % util、< 2 GB 的卡 → 取锁 → 复核存储投影 → **只续一次** `training_state/epoch_000003`（ws4、同代码同环境），不重试。剩 4 ep ≈ 6 h → 最早 **≈ 15:00 PST 完、评测 ≈ 19:00 PST 出**；0414 被占则顺延。论文披露项：`k11G_l2_aug7e` 在 ep 3 边界从保存的训练状态续训（优化器 / EMA / step 恢复），`k11G_l2_aug7` 为连续 7 ep；两者 seed 0、协议相同。
- **执行者 11-03 ≈ 16:00 PST（§11）：`k11G_l2_aug7e` 7 ep 训完。** 续训 16:47 UTC（08:47 PST，等满 1 h 即拿到 0414 g0–3）→ `train rc=0` 23:48 UTC（15:48 PST）；7 个 EMA 齐（`epoch_0001…0007_ema.ckpt`）；runs/ 335、投影 365。GPU 用量：1010 g4–7 09:35–15:44 UTC（按 PI 要求停）、0414 g0–3 16:47–23:48 UTC。**评测矩阵 22:58 PST 开跑（§12，ep-7 EMA）**：`e_evals7.sh` = `d_evals7.sh`（`k11G_l2_aug7`）同设置（held-out Chain 10 × 50、seed 2、`r1_post_action`、n_envs 25、/dev/shm BPP、`BPP_cvpr_k111E`），**13 格**：clean；reloc 3/5/8/**12** cm × ind/rel；pause_long；P2；d2b nearest/farthest；两波 7 + 6 在 0414 g2–5；≈ 5 h → **≈ 04:00 PST 11-04**；随后独立 8 cm 失败几何 + 阶段拆分 → 表行。
- **执行者 11-04 00:06 PST（§13）：`k11G_l2_aug7e` 第一波 7 格出，过线。** 对照 `k11G_l2_aug7`（500 试/格，括号为 95 % CI）：**clean 82.4 [79.4, 85.4] vs 85.4（−3.0，≈ 1.3 SE，噪声内）**；5 cm 独立 **59.4** [55.6, 63.2] vs 53.4（**+6.0**，参考在 CI 下）、关系 62.0 vs 62.0（0）；**8 cm 独立 35.6 [32.0, 39.4] vs 27.0（k16）/ 28.6（k111E）（+8.6 / +7.0，两参考都在 CI 下）**、关系 45.0 vs 42.4（+2.6，噪声内）；12 cm 独立 8.0 vs 6.2（+1.8，噪声；12 cm 在增广范围 3–8 cm 之外，图像通路的纠正在那里衰减，不是本轮目标）、关系 18.4 vs 19.8（−1.4，噪声内）。**判据"独立该抬、关系不该掉、clean −2 正常"三条全满足。** 阶段拆分（首个失败阶段）：**子任务 2 从未抓到 106 → 81**（−25，正是 `each` 覆盖瞄准的类）；任务 1 目的地未动却放错 87 → 48（−39：策略不再把物体 1 的 Δ 带进放置——`each` 让每个关键状态各自重锚定，不只首次抓取）；**代价：任务 1 抓错物体 39 → 63**（+24 / 500，≈ 2.5 SE）——位置先验被溶解后，残余失败变成"哪个物体"的对应错误，正是显式对应关键状态（D）的论题所在。关系 8 cm 从未抓到 63 → 45；12 cm 独立成功 31 → 40。文件 `$AUD/k11G/k11G_l2_aug7e/stage_split.json`（+ `stage_split_aug7_ref.json`）。
- **执行者 11-04 00:15 PST（§14）：评测在 0414 上按 PI 要求停（别人要用卡）。** 第一波 7 格完整；**第二波 6 格（3 cm 独立/关系、pause_long、P2、d2b 近/远）08:06 UTC 起跑即被杀，须从头重跑**，等 PI 放卡。g2–5 用了 06:58–08:15 UTC。
- **Fable 11-04 00:25 PST runbook（63d9f68）**：第二波等 PI 放卡（0414 或 A100，2 卡 3+3 亦可）从头重跑 → §15，对照 aug7 参考（3 cm 73.2 / 79.4；pause 84.2；P2 39.6；d2b 84.8 / 83.8），任一格超噪声下降则重开主模型之议；离线（无 GPU）：独立 8 cm 抓错物体类 63 vs 39 按任务拆、抓的是谁（同类 / 子任务 2 物体 / 干扰物）、它与 prompt 中物体 1 位置的距离 vs 目标的——"抓了离 prompt 位置最近的"= 先验残留（数据 / 轮数可解），"抓了像的"= 对应错误（D 的用例）；关系 8 cm 45 个从未抓到同拆；aug7e 独立 8 cm 失败几何（物体 1 / 2 逼近 c）对 aug7；表 §1c 加 `k11G_l2_aug7e` 7 ep 行（第二波标 pending）+ 脚注 ep-3 边界续训（论文披露）。不训、不删。
- **执行者 11-05 00:53 PST（§15–17 + 表 §1c 行）：第二波 6 格出（0414 g0–3，14:18–16:05 UTC 11-04，PI 要求的 6 h 等待之后）。** 对照 aug7：3 cm 独立 74.6 vs 73.2（+1.4）、**关系 74.6 vs 79.4（−4.8）**、pause 81.4 vs 84.2（−2.8）、**P2 31.4 [27.8, 35.0] vs 39.6（−8.2）**、d2b 远/近 83.0 / 82.6 vs 84.8 / 83.8（−1.8 / −1.2）。
  **噪声口径修正（runbook 09:00 PST @ ea18ed5）**：两边都是 500 试格，差的 SE = √2 × 2.1 ≈ 3.0——"参考落在 aug7e 的 CI 外"把参考当精确值、高估了；按既有规则（差 < 6 不可读），3 cm 关系 −4.8（1.6 SE）与 pause −2.8 是噪声，**只有 P2 −8.2（≈ 2.7 SE）可读**。
  **§16 抓错物体拆分**：独立 8 cm 63 vs 39 里 **56 / 31 是"先抓了子任务 2 的物体"**（look-alike 0——没有任务有同类两件；干扰物 7 / 8）；其中 33 / 56 的 obj2 并不比目标更靠近 prompt 的 obj1 位置 → **不是位置先验，是关键状态"顺序"错**（which-sub-task-object），分布在 6 个可动 obj1 任务中的 5 个（最大：酒瓶→碗 4 → 12、奶酪→碗 6 → 11）。子任务 2 从未抓到的 81 / 106 条：逼近点仍在目标一侧（欠冲），更靠近 prompt 位置的比例 56 % → 42 %。
  **§17 几何**：4 阶段任务 obj2 从未抓到 62 / 82 条，c −0.66 → −0.54（c_p −0.62 → −0.47，到 obj2 7.3 → 5.1 cm）；抓到了的 −0.41 / −0.19 → −0.17 / −0.07；3 阶段单物体不变（−0.37）；obj1 不变（≈ −0.12）。`each` 对后一个关键状态的重锚定是部分的，不是全部。
- **主模型之议因 P2 重开（只因 P2）。** P2 = 末端进入 8 cm 内时把待抓物体平移（E0 §E0.3）——这是论文动机 (2)"扰动后重定位"的直接测试格（L2-aug 39.6 vs BPP 26.8 是这条主张的数字），7e 掉到 31.4。独立挪位 5 / 8 cm 的 +6 / +8.6 与 P2 的 −8.2 是同一枚硬币：后一关键状态的覆盖换来独立模式，代价在近距离晚跳的重抓（机制成本）或只是标称精度（同 clean −3），**由 §18 的 P2 拆分定**（runbook item 1：触发后首次闭爪相对位移向量的 c、首个失败阶段、按任务）。两行都进表；主行待 §18。
- **执行者 11-05 01:02 PST（§18）：P2 −8.2 的 80 % 是触发率伪象。** P2 在末端进入 8 cm 内才触发：aug7e 触发 414 / 500、aug7 383 / 500；aug7 有 103 次成功是**扰动根本没发生**（`open_top_drawer → wine_bottle` 49 / 50 未触发）。只看触发子集：20.3 % vs 24.3 %（−4.0，1.4 SE，噪声）。两模型在晚跳 4 cm 后首次闭爪都在老位置（c ≈ −1）——最后一个 chunk 内谁都不重捕获，P2 的成功全靠重试；aug7e 多出的失败类是"老位置闭空后转去抓子任务 2 的物体"（+45），与 §16 的 obj2-first 同属**顺序错**一族。3 cm 关系 −4.8 按任务分散（6 任务 −2…−9、2 任务 +3 / +7、2 任务 0）= 噪声。
  **决定（runbook 09:40 @ e2f89aa）：主行 = `k11G_l2_aug7e`**；P2 列从此报"总体（触发子集，n 触发）"，所有 7 ep 模型离线补触发子集 → §19（含 BPP-aug / M0-aug：L2-aug 39.6 vs 31.8 的 P2 领先是否也是触发率，必须查）；顺序错进 limitation，不建模块。Combination 13 ep 对（`k11H_l2_aug_comb13` / `k11H_m0_aug_comb13`，训完从未评）准备好等卡——无增广时 L2 66.4 输 M0_tempo 73.0，这是论文最大的洞。
- **PI 11-05 ≈ 10:00 PST：不投 CVPR（来不及），标准按 CVPR；硬伤后续补齐；"何处"要重新想方法，然后让执行者 / Opus 验证。**
- **"何处"的重想（Fable，待 PI 点头后派 Opus）——v17 锚系本体**：v13 → v15 都是给策略加一个它没理由读的通道；v17 只改一个策略**已经在读**的输入的坐标系（oracle (b′) 证明当前 `ee_pos` token 承重：平移它，逼近几何就动）：当前 ee 表达在活动关键状态的锚系里，ee′ = ee − X_a + P_a（X_a = 匹配器给出的 prompt 锚点在当前场景的位置，P_a = prompt 自己在该关键状态的 ee），**从训练起就这样**（不是推理期编辑），无有效匹配时退回绝对 ee。不加通道、不加损失、不加增益头、不动动作；外加匹配器的点对点规则（query patch = P_a 在 prompt 关键帧的投影处，按 P_a 高度反投影——高物体 bug 与抓取偏置 g 按构造相消）。**主张 = 外推**：同一份 3–8 cm `each` 数据，12 / 15 / 20 cm 处数据模型崩（7e 12 cm 独立 8.0）、v17 不崩；relocation 曲线到 20 cm 是主图。训练分布里 prompt–query 位移均值已 12 cm，ee′ 在训练里天天有信息。风险：图像通路的绝对先验在 OOD 处压过 ee′（第二阶段 = 图像侧锚定：以 X_a 为中心的裁剪替代全局 agentview 的定位角色）；匹配器 OOD 可靠性。
  **两道 GPU 闸门先于写码（runbook 10:20 @ e760662，等 PI 放卡）**：Gate 0 = 7e 上按关键状态切换的 oracle 在 12 / 15 / 20 cm 独立 + 关系（oracle − plain ≥ +10 → 派 Opus 写 v17；+4…+10 → v17 连同图像侧裁剪；< +4 → 本体系不是 OOD 的杠杆，不写）；Gate 1 = 匹配器 12–20 cm 误差（corr-probe，含点对点规则；每类物体 ≤ 4 cm → 锚可靠；酒瓶仍 > 8 cm → v17 带逐物体有效性门）。之后 Combination 对、P2 触发子集、图。
- **执行者 11-05 01:20 PST（§19–20）**：PI 在其会话放了 **1012 的 g1,2,3,5,7，10 h（17:10 UTC 起）；1010 已被导师收回，今后只有 1012 和 0414**。Gate 0 17:11 UTC 在 1012 开跑（7e ep-7 EMA，plain 15 / 20 cm + oracle_ks 12 / 15 / 20 cm，独立 + 关系，10 格，ETA ≈ 19:00 UTC）→ Gate 1（A 的匹配器 + corr-probe，12 / 15 / 20 cm；p2p 规则代码里没有，先按现有规则）→ Combination 13 ep 对（g1,2,3,5，≈ 00:00 UTC 11-06）。
  **§19 P2 触发子集（全部 7 ep 模型）**：L2-aug w3 24.3、7e 20.3、w1 20.8、M0-aug 18.5、BPP-aug 18.3、L2 无增广 10.0（n 触发 383–422）。**L2-aug 对 BPP-aug 的 P2 领先从 +7.8 缩到 +6.0（≈ 2 SE）**，仍正；无增广 L2 明显低于全部增广模型。所有模型同一失败形态：晚跳后首次闭爪在老位置、然后闭空或转抓下一个任务物体——**没有模型在闭合 chunk 内重捕获，P2 的成功全是重试**（动机 (2) 的 limitation，所有模型共有）。表 §1c 的 P2 列已改"总体（触发子集，n）"。
- **Opus M15 已派（11:00 PST，worktree `m15_anchor`，brief `/home/claude/m15_brief.md`）**：`ee_frame absolute | anchor`（当前 ee 的归一化 token 在 ksp10 快通路分词之前改成 N(ee) + scale ⊙ (P_a − X_a)，窗内每步同一平移；定位器 memo 一次；X_a 默认 detach；无效行退回绝对；knockout `ee_frame`）+ `servo_point p2p`（query = P_a 在 prompt 关键帧投影处的单个 patch，local5 窗，按 P_a 高度反投影；`p2p_min_mass`）+ 诊断 / trace（`ksp11_ee_frame_shift`、`ksp11_anchor_X/P`、`ee_frame_anchor_err`）+ yaml `ksp11_chain_aux_v17` / `_v17soft` + CPU 测试 + worklog。不加参数、不加损失、默认位级不变。代码无 GPU、可逆；**是否开 Screen F17 由 Gate 0 定**（< +4 → 代码留着不跑）。
- **M15 写完、审过、合入（Opus ≈ 26 min；`cvpr27-v11` @ b2354e6，CPU 316 / 11；`cvpr27-v10` @ 69ef1f2 合并，runbook 11:50 PST @ be9e83d）**：`read()` 拆成 `_parent_read / _slow_pre / _slow_post`（默认位级不变，服务器测试绑旧 `read` 逐项比对）；`anchor` 下定位器先算一次并 memo（`_localize` 覆写；`pt_jitter > 0` 与 anchor 互斥为配置错误——两次调用会推进定位器的有状态部分，Opus 拒了"读两遍"的回退，对）；慢通路 + v14 几何在 raw ee 上算 → 归一化 ee token 的 xy 加 scale ⊙ (P_a − X_a)（float64，无效行 `torch.where` 原样）→ ksp10 的 read 分词；`servo_point p2p` 用 `Correspondence.correspond` 新返回的 Qn 与候选关键帧的 Kn 做单 patch 单边 softmax（τ = corr_tau，无 ω），local5 取点，无效行 NaN 点自然传到 `_servo14_dir` 的无效；knockout `ee_frame`；trace `ksp11_ee_frame_{valid,shift,applied}`、`ksp11_anchor_{X,P,kind}`；train 诊断 `ee_frame_{valid_frac,shift_mean,shift_big_frac,anchor_err,oracle_rows}`；每个 v14 配置的 log 步多算 `servo_cos_far_p2p / servo_pt_err_p2p`（已有值不变）。Opus 的 FABLE-REVIEW 要点：release / transit_end 候选的 p2p query 在 `corr_dst_frame run_start` 下落在目的地位置（桌面 / 盘子）而非物体——这正是放置关键状态该锚的点，接受；`--corr-probe` 不在仓库（执行者工具），p2p 要执行者加；`tools/ksp/eval_run.py` 的 knockout 选项要执行者 EXEC-FIX 加 `ee_frame`。
  **执行者下一步（runbook be9e83d）**：服务器测试 → EXEC-FIX 两处 → 50 步 smoke（`K17_v17_bringup.md` §1：memo 校验无错、`ee_frame_valid_frac` 0.6–0.95、`shift_mean` ≈ 0.08–0.15 m、`anchor_err` ≤ 4 cm、p2p vs soft 的点误差）；Gate 1 若已跑完再补一遍 p2p 规则（§2b，瓶子的数字）。**Screen F17 只在 Gate 0 ≥ +4 且 PI 放卡时开**：`k17F_v17` vs `k13F_l2` 孪生，F15 协议，格 = clean、8 cm、**12 / 15 / 20 cm 独立 + 关系**、knockout ee_frame（clean、12 cm）、孪生补 12–20 cm；**判据读几何**（12–20 cm 独立的物体 1 首次逼近 c 从孪生的 −0.4…−1.0 抬到 > −0.2 至少两档、clean ≥ 孪生 − 6、knockout 把几何打回孪生 = 承重；成功率 +5 是 bonus）；过 → `k17M_v17e`（7e 协议换 v17 配置，7 ep）→ 3–20 cm relocation 曲线对 7e。
- **Gate 0 出了（执行者 11-05 10:33 PST，`results/K17_where_gates.md` §1；7e ep-7 EMA，1012 g1–5，17:11–18:23 UTC）**：oracle_ks − plain：**12 cm 独立 8.0 → 13.4（+5.4）、关系 18.4 → 26.4（+8.0）**；15 cm 1.4 → 5.8（+4.4）/ 14.4 → 19.8（+5.4）；20 cm 0.2 → 1.0 / 8.6 → 10.8（噪声内）。**几何：oracle 平移让物体 1 的首次逼近在每个距离都落到物体上（独立 12 / 15 / 20 cm 的 c −0.01 / +0.01 / +0.07，plain −0.15 / −0.20 / −0.36），物体 2 走了大半（−0.46 → −0.07、−0.81 → −0.23），obj2-first 顺序错减半（75 → 42、139 → 68）**；但 15 / 20 cm 下瞄准了也有 105 / 135 条从未抓到物体 1——**12 cm 以外的上限是远处摆放的抓取执行（覆盖），不是瞄准**。
  **读法与决定（runbook 12:35 PST @ 515f532）**：F17 触发条件（任一格 ≥ +4）满足；我 10:20 定的"+4…+10 → 加图像侧锚定"前提是"图像先验压过 token"，几何说的是反面——token 足以把瞄准做到 c ≈ 0，**图像侧锚定不做**（除非 F17 的几何显示训练进去的 token 被压过）。v17 的主张 = 瞄准（12 / 15 / 20 cm 的 c 对孪生），远处抓取上限是所有模型共有的 limitation。执行者问卡序：Combination 对已占 g1,2,3,5 跑到 ≈ 00:00 UTC，**F17 放不进本次 10 h 预约 → (a) 保 Combination 对，F17 等 PI 下一次预约（4 卡 ≈ 5 h 训 + 3 h 评；7 ep 再 4 卡 ≈ 10 h + 5 h）**。
  **v17 bring-up（§1b）**：1012 不通 github，代码以 bundle 进 `BPP_cvpr_k17v` @ be9e83d；EXEC-FIX：knockout `ee_frame`、probe 的 `learned_p2p`；服务器测试首轮 5 个 v17 测试失败，全是测试侧（测试 prompt / batch 缺 `ee_events`，M11 规则）→ 执行者修测试 → **`-k v17` 11 过、整目录 468 过 / 1 跳**；smoke 改 ws1 / log_every 10 在 g7、Gate 1 之后（`resolved_config.yaml` 改 log_every 被 worker 拒——接受偏离）。Gate 1 在 g7 跑、同一遍带 `learned_p2p`。
- **Gate 1 出了（执行者 11-05 11:53 PST，`K17_where_gates.md` §2；`k16F_v15` ep-2 EMA + `learned_p2p`，K16 5 任务 × 10 inits，12 / 15 / 20 cm 独立，1012 g7）**：酒瓶（定 `servo_point` 的数字）learned soft 13.2 / 12.7 / 10.9 cm，**p2p 14.2 / 14.7 / 12.2（全部更差 +1.0 / +2.0 / +1.3；fc@t +0.8 / +2.7 / +3.3），碗也更差（+1.8 / +2.0 / +0.3），没有一格赢** → **按规则 F17 用 soft（`ksp11_chain_aux_v17soft`，runbook 13:05 PST @ 1af442c）**，p2p 不跑。p2p 按 P_a 高度反投影也没消掉瓶子 11–15 cm 的误差 → 执行者的猜测：obj_now 是瓶体原点，示范抓点离原点 ≈ 10 cm，**瓶子那行可能是度量伪象**（X 对抓取是对的、|X − 瓶体| 却大）；我让它做 CPU 检查（同一度量对成功瓶子试次首次闭爪的 eef xy → §2b；≤ 5 cm 则 K16 §3 的"高物体反投影"读法作废）。**更重要的发现：学到的匹配器在增广范围外退化**——碗 soft 全试次 6.3 → 9.1 → 14.7 cm（8 cm 时 2.9，K16 里到 8 cm 是平的），wrong-mode 0.31 → 0.47 → 0.59（8 cm 时 ≈ 0）；frozen 处处更差（wrong-mode 0.68–0.83）；hard / local5 / prior5 没有一个稳定赢 soft。即 **v17 在 12–20 cm 的收益上限不止是 Gate 0 的 oracle，还被匹配器的 OOD 误差压着**（匹配器只在 3–8 cm 训过 aux 损失，学到的像是一个局部性先验）。F17 里加一个**条件格**：若 v17 的 12 cm 独立物体 1 首次逼近 c < −0.10（没复现 Gate 0 的几何），跑 v17 + knockout `ee_frame` + 执行者的 oracle_ks 工具（= 带 oracle 锚的 v17，12 cm 独立 500 试、1 卡），把"匹配器错"与"策略没用这个 token"拆开。匹配器范围是 F17 之后的下一条轴（候选、不动数据：aux 损失的 prompt / query 跨布局配对——同一场景 100 个 aug 布局两两位移到 16 cm，现有数据就有；但会把"外推"主张改写成"成对见过到 16 cm"，PI 定）。
- **Combination 13 ep 增广对出了（执行者 11-05 11:55 PST，`results/K11_comb13_aug.md`，表 §3 两行已加 @ ce5cc76；1012 g1,2,3,5，18:37–19:53 UTC，比估计早 4 h）**：**L2-aug 66.6 / 63.8 / 62.6 / 56.8（clean / 关系 3 / 5 / 8 cm）vs L2 66.4 / 62.4 / 54.8 / 46.0 → 8 cm +10.8（3.4 SE）、5 cm +7.8（2.5 SE）、clean +0.2；M0-aug 68.8 / 69.6 / 64.0 / 59.8 vs M0_tempo 73.0 / 67.4 / 60.0 / 49.6 → 8 cm +10.2（3.3 SE），clean −4.2（1.5 SE）。** 收益全在第一子任务（抓）：8 cm 处 66.0 → 82.6 / 70.8 → 85.6，3 → 8 cm 的首子任务跌幅从 12–14 缩到 3–6；放置成了 8 cm 的主要损失（wrong place 22.6 → 26.6）。**L2-aug 在 Combination 上不赢 M0-aug**（每格 −1.4…−5.8，≤ 1.9 SE，噪声内但方向一致）；差距大半在"两只黑碗"任务（`on the cookie box → wooden cabinet`）：L2-aug 92–96 % 抓另一只碗、成功 0 / 0 / 6 / 20，M0-aug 42 / 66 / 58 / 54（三个无增广参考都是 60–100 % 抓错）；去掉它 9 任务里 L2-aug 在 8 cm 领先 5 个。无地标任务仍随距离掉得最多（80 → 63.5 / 76 → 62），但 8 cm 处两者都比参考的 40–50 高 12–24。**论文最大的洞补上了**：增广在 Combination 也买到挪位鲁棒性、clean 不变；但诚实写法是——世界坐标寻址（L2）的优势在 Chain（clean +9、8 cm 独立 +8.2 对 M0-aug），在 Combination 的关系挪位上**没有**优势，同类两件时世界坐标地址还会指错那只（look-alike 的 grounding 失败，所有模型共有、L2 系最重）。这条进 limitation 与 §16 的"顺序错"并列；不为它建模块。
- **§1c 远处抓取上限拆分出了（执行者 11-05 12:14 PST，CPU）**：oracle_ks 在 15 / 20 cm 从未抓到物体 1 的 105 / 135 条里，**够不到（从未在 5 cm 内闭爪、末端停在 ≈ 10 cm 外）36 / 36 %、碰撞（途中把别的物体或目标推开 4–6 cm）36 / 47 %、姿态（闭爪时腕转 56° / 99°、高 4 / 11 cm）4 / 12 %、"到了位姿也对仍没抓到"24 / 4 %**；目标位置 0 / 105、6 / 135 在示范末端工作空间凸包外，27 / 45 在该物体训练摆放凸包外（超出中位数仅 2–4 cm）→ **上限是学到的覆盖（逼近距离、无碰路径、陌生摆放处的腕姿），不是物理可达**；奶酪（小物体）占够不到与碰撞的大头。论文写法：远处摆放要的是更多摆放覆盖，不是更好的"何处"；与 v17 的瞄准主张正交。注意：家具碰撞没记录，归入"够不到"。
- **§2b 出了（执行者 12:17 PST）：瓶子的 X 误差是真的，不是度量伪象**——成功的 clean 瓶子试次（n 16）里学到的 X 离实际抓取点 16 cm（对瓶体 16 cm，一样）；8 cm 独立 / 关系 14–15 cm（n 1–3）。frozen 在瓶子上反而 5–7 cm，碗上 32 cm。K16 §3 读法保留，但 p2p 按 P_a 高度反投影也没消掉它（§2）→ 高度不是全部原因（我的猜测：抓取关键帧里 P_a 投影处的 patch 被夹爪自身占住，匹配的是夹爪不是瓶颈；待 F17 后看）。**F17 不改**（runbook 12:35 PST）：同一物体类上**一致的** X 偏置对策略只是换了个常数坐标系，可学；F17 回答的是瓶子的偏置在训练对与评估之间是否一致。§3 报告加瓶子任务拆分（clean 与 12 cm 的成功与 c）；瓶子任务 clean 退、碗 / 奶酪涨 → 那时再定逐物体有效性门（10:20 规则预留的那条）。
- **v17 smoke 出了（执行者 12:36 PST，`K17_v17_bringup.md` §1；p2p yaml 对 v15，同批次配对，ws1 g7）**：结构检查全过——无 memo / p_t_used 错、loss 同步（l_diff 与 v15 差 ≤ 0.5 %）、warm start 不加 key、`shift_mean` 0.087 m（0.055–0.137）、`shift_big_frac` 0.55、训练行上 p2p 点误差 8.5 vs soft 9.6 cm（略好）。两条带外：`valid_frac` 1.00（结构性：有效性 = servo 有效性，`p2p_min_mass` 0 无门——我定带时假设了一个不存在的门）、`anchor_err` 中位 6.0 cm（= 匹配器在混合批次上的训练行点误差 8.5–10.5 cm，含瓶子任务；≤ 4 cm 的参考是 K16 fc@t 的 2.7，错了）。**两条带作废，定 (a)：F17 `_v17soft` 现在起（runbook 12:50 PST @ 0981bbd）**；(b) 再 smoke soft 只会确认 ≥ 6 cm、白花 20 min。**1012 g5 被外来进程占了（100 % util）** → F17 在 g1,2,3,7（ws4），≈ 01:50 UTC 训完；孪生 12–20 cm 格等 g5 干净或训完再插；03:10 UTC 预约到点杀剩余格、下次续。方法层面记一笔：锚的噪声 ≈ 6 cm（含瓶子 16 cm 的系统偏置）是 ee′ 的信息下限，F17 的几何会告诉我们策略在这个精度上有没有用它。
- **F17 中断与续跑（执行者 cc84d14，`K17_v17_bringup.md` §2；我 runbook 20:40 PST @ 7826f52）**：`k17F_v17` 第 1 epoch 正常（ep-1 EMA 在）；**第 2 epoch 末尾 400 GB 存储守卫拒存（runs/ 393.7 GB）→ 退出，ep-2 EMA 没写**。执行者清了已完成 run 的 training_state + latest.ckpt（`k11G_l2_aug7e` ep 7、两个 k112 screen；EMA 一个没删），runs/ 336 → 301 GB，从 ep-1 state 续跑 g1,2,3,7（它的标签 21:21 PST；按 git 时间 ≈ 04:00 UTC 起，≈ 07:00 UTC 训完，再 4–5 h 格）。**续跑在 03:10 UTC 预约到点之后起——卡由 PI 在执行者对话里定，我没动。** F17 不重启，训完按 dd2c108 顺序跑格 → §3。
- **PI 经执行者提的需求——EMA 不再堆积：已做（M16，`cvpr27-v11` @ a6a0488，341 passed / 11 skipped）**：`tools/ksp11/train_ksp11.py --ema-keep-last N|all`（默认 1）+ `--ema-keep-epochs 2,7`；新 EMA 完整写好后才删本 run 更旧的 `epoch_XXXX_ema.ckpt`，不碰 `.tmp*` / `latest.ckpt` / `training_state/`，每 epoch 写 `checkpoints/ema_prune_receipt.json`，删失败只告警。准备期参数（进 resolved_config / preparation.json 与 resume identity），**已准备的 run（含 F17）不受影响**，从下一次准备起生效（k17M_v17e 或之后）；执行者需先把 a6a0488 打 bundle 到 1012。已完成 run 的中间 EMA 手删仍是 PI 在对话里批——不删结果表里的 epoch、不删在跑的 run。
- 待执行者：F17 训练（g1,2,3,7）→ §3；图。**F17 改为现在开（runbook 12:15 PST @ dd2c108，我定的：Combination 对早完 4 h，g1,2,3,5 在 PI 的预约里空转到 03:10 UTC）**：smoke 过检查即起 `k17F_v17` = `ksp11_chain_aux_v17soft`（F15 协议，g1,2,3,5，≈ 5 h → ≈ 01:30 UTC）；训练期间孪生 `k13F_l2` 的 12–20 cm 格在 g7；训完 v17 格按 12 cm 独立 / 关系 → clean → 15 → 20 → 8 cm → knockout 的顺序，03:10 UTC 没跑完的留到下次预约（ckpt 在）。不删。
- **方法层面（Fable 给 PI 的回答，11-05 08:40 PST，待 PI 定）**：B/D 线（v11.0 → v15）是在给"策略不读它在训练里不需要的通道"打补丁，六轮 screen + 四组 oracle 结论一致——读不到；oracle 强行读入 7 ep 上限 +3.8。所有正效果来自"关键状态结构 × 关键状态锚定的数据"（L2-aug 85.4 vs BPP-aug 78.4 的交互；`each` 的独立 +8.6）。**建议定稿：主方法 = L2（何时）+ 关键状态锚定的示范合成（何处，`each`）；显式对应 = 分析段（A–F + oracle 解剖："为什么策略不读显式 where、完美 where 上限 +4"）+ 真机 / UMI 的锚定器（discussion），不再做推理期模块，v16 不做。** 文献对照：ICLR（2603.07530）在 LIBERO 上推理时丢掉显式空间 trace 反而最好（54 vs 33，"布局差太小"），真机才赢；DIPOLE 的 modality dropout = 我们的 v11.2(b)（clean −5）；DINOBot / RoboTAP 的对应按构造承重但控制器不是学的；MimicGen / DemoGen / Instant Policy 的空间泛化都来自生成数据。可选一枪：增广范围 3–8 → 3–12 cm 重训 7 ep（≈ 1 天），回答 12 cm 崩塌；不跑也成立。§16 说明抓错物体是顺序错（obj2 先抓），不为它建模块。

## 7-prev5. 状态与待决（2026-10-30 03:00 PDT）
- **主结果不变（10-21，7 ep，同一增广混合数据）**：L2-aug clean 85.4（BPP 81.8 / BPP-aug 78.4 / M0-aug 76.4），reloc 3 cm 73.2 / 79.4（独立 / 关系），5 cm 53.4 / 62.0，
  8 cm 28.6（BPP-aug 22.8，BPP 11.2），P2 39.6，pause 84.2；plate（非特权视角）口径 84.6 / 35.6 / 53.0；方向拆分：8 cm toward 38.0 / sideways 27.7 / away 23.1，
  各方向都领先 BPP-aug（27.2 / 21.7 / 22.2）。L2-aug w1（权重敏感性）比 w3 低 2–8（clean 80.4、8 cm 20.6）；数据 `results/data/K11_7ep_aug_cells.json` / `_split.json`。
- **B/D 进主方法（PI 10-25、10-30 坚持）。v12（M6：软选择 + 门 BCE 目标 + 线性伺服残差）在 Screen E 全面低于 L2 孪生**（clean 50.0 vs 60.6，8 cm 11.2 vs 15.2，10 cm 4.2 vs 6.6；
  knockout R / servo 仅 −1.4 / −0.8）。结构性判读（`design/v13_servo_design.md` §1–2）：(1) 五轮里"常开的 −5…−10 clean 代价"与 `readout_offset` 同现（A ≈ 快通路，B/C/D/E 全带偏移读出）；
  (2) v12 软选择 τ_sel 0.1 对 κ·g ∈ [0.01, 0.1] 太大 → 槽被均匀糊掉、门目标 active_frac 0.4–0.6 → g ≈ 0.46 处处相同（我的参数错误）；(3) 线性伺服无相位门控 → 接近相 / 搬运相梯度
  相互抵消，W ≈ 0（我的设计错误）。**v13（已批，单 seed）**：WHEN 选 WHICH——`kf_select next`：按世界坐标进度 p_t 取每类"下一个"关键状态（张开→下一个 grasp，闭合→下一个 release），
  无学习门；WHERE 进动作空间——伺服头 s = MLP(φ)，φ = [Δ 单位向量, |Δ|, κ, valid, grip_closed]（Δ = 活动关键状态像素 − 末端像素），**自带回归损失 L_servo = ‖s − chunk 平均动作‖²**，
  以"残差扩散"（`servo_apply input`：U-Net 输入 x_t − √ᾱ_t·s，对 a − s 做精确扩散，不放大 ε 侧位移）进入扩散头；慢通路精简（无 Perceiver Z、无匹配器块、无偏移读出，R 槽如 Screen A）。
  代码：M7（合入 `cvpr27-v11` @ 1011f5c，CPU 250 passed / 11 skipped；torch 路径与新增服务器测试未在任何机器上跑过）；离线可行性工具 M8（`tools/ksp11/servo_feasibility.py`，执行者先跑：mlp_pix R²_xy ≥ 0.5 且闭合相余弦 ≥ 0.6 → 伺服前提成立）；
  论文图生成器 M9（`tools/ksp11/figs/paper_figs.py`：reloc / direction / tempo / progress / corr / aug）。
- **Screen F13（Phase 1k TRIGGER）**：`ksp11_chain_aux_v13` vs L2 孪生，`canonical_aug100_35` w3，ws4 4+4，2 ep，seed 0；评 clean / 5、8、10 cm（独立 + 关系）/ 8 cm 方向拆分 / P2 / pause /
  knockout servo / knockout R；判据：8 或 10 cm 任一模式 ≥ L2 + 5 且 clean ≥ L2 − 2 且 knockout servo 在 8 cm 掉 ≥ 5 → v13 全增广集 7 ep；否则 v13 为分析段行、主模型仍为 L2-aug。
  论文叙事两种结局都写得通：成功 = "关键状态双锚点都进了执行"；失败 = "何处由数据给、显式通路定位对但不承重"（Screens A–E 的证据链）。
- 待执行者：可行性报告 `results/K13_servo_feasibility.md`；Combination 13 ep 对（L2-aug + M0-aug，`canonical_aug_comb_f`）若已启动让其跑完；7 ep 图（reloc / direction / tempo / progress / aug）
  → `results/K11_paper_figs.md`；评测不可复现 → cell 级比较（500 trial，bootstrap CI）不变。
- 时间：F13 ≈ 1 天（训 + 评）；若过线，7 ep ≈ 2 天 → 11-03 前知道主模型是 v13 还是 L2-aug；写作从 11-01 起按 L2-aug 主线动笔，v13 结果到了再换表。

## 7-prev4. 状态与待决（2026-10-21 16:24 PDT）
- **（10-21 16:24）7 ep 增广结果——这是论文要的结果。** 同一混合数据（100 任务挪位增广，权重 3）、同步数：**L2-aug（世界坐标快通路 + 关键状态挪位增广）clean 85.4**
  （BPP 81.8 / L2 81.6 / BPP-aug 78.4），reloc 3 cm 73.2 / 79.4（独立 / 关系），**5 cm 53.4 / 62.0，8 cm 28.6**（BPP 11.2，BPP-aug 22.8），P2 39.6（L2 22.2），pause 84.2，D2b 84.8 / 83.8。
  增广让世界坐标编码 clean +3.8、让 BPP 的绝对槽 −3.4；L2-aug 领先 BPP-aug 6–10（clean / 3 cm / 8 cm / P2）。= 结构 × 数据的交互：增广子示范略长、带门控等待，BPP 的时钟坐标吃亏，
  世界坐标不吃；关系型 relocation 是世界层起作用的格。待 M0_tempo-aug w3（节奏增广能否替 BPP 补回）与 L2-aug w1（权重敏感性）；BPP-aug 的 clean 代价已拆解（非抓放原语后的
  子目标切换 +12、堆叠放置精度 +8）→ 下一轮数据：放置 ≤ 1 cm 过滤（11 375 → 6 973）+ 开抽屉 / 推盘子任务用 `--open-loop-first` 生成（1/16 → 11/16），正在做。
- **框架建议（P3，待 PI 定）**：主线 = v10 世界坐标 prompt 编码 + 关键状态切段的挪位示范生成；显式对应通路（v11.x）作为分析工具与消融（四轮筛选 + Screen D：作为额外条件通路不帮忙，
  且在同等数据下拖累 5–9 分；定位正确但执行不用——留作论文的分析段）。下一步：Combination 增广数据（CPU，进行中）→ Combination 13 ep 三条；plate 口径的 L2-aug 评测；终表 + 方向拆分 + 配对回放图。
- **四轮 2 ep 筛选（A/B/C/D）给出一致结论：显式对应作为扩散头的额外条件通路，不帮忙。** A（监督对应，v11.1c）clean 55.0 = ws8 快通路；knockout R −0.6（R 不承重）、
  knockout Z −16（头走 Perceiver Z——它读当前帧 patch，是隐式对应）。B（偏移读出 + agentview dropout 0.3）49.4，R 列权重 ×1.5 但头仍走 Z。C（Z 关）50.0，R 终于承重
  （knockout −4.8）但 relocation 最差（5 cm 22.8）；dropout 0.3 是 B/C 掉 5 分的原因。**根因（PI 认可）**：训练分布里 prompt 与当前示范布局只差 1–4 cm，图已给出"在哪"，
  R 冗余；relocation 只存在于评测。→ MimicGen 式挪位示范生成器（执行者，`gen_aug_demos.py`：按夹爪事件切段、相对物体/地标平移、闭环回放、成功才留；
  20 训练任务 400 源 → 2475 条，渲染/标签/Stage 0 零失败；held-out 不碰），采样权重 ×10 使 R-needed 样本 ≈ 30 %。
  **D（同一混合数据、同步数、ws4）：L2-aug clean 64.0 / 5 cm 35.0（独立）40.8（关系）；ours-aug 57.2 / 26.2 / 34.6；ours-aug-Zoff 53.2 / 27.8 / 33.8。**
  慢通路在同等条件下各格低 5–9 分（多格超出 CI 半宽）；R 承重（knockout −4）但承的东西不帮忙。增广本身对快通路很有效（clean 61.2 → 64.0；5 cm 35/41 是迄今最好的 2 ep relocation）。
- **待 PI 决定（方法层面）**：(P3) 接受证据——"何处"由数据（关键状态驱动的挪位增广）而非额外通路给出，主线 = 世界坐标 prompt 编码（v10 L2）+ 挪位增广，基线（BPP、M0_tempo）
  也用同样数据重训，论文贡献改写为"关键状态给'何时'（世界坐标）与'何处'（关键状态切段的挪位生成）"；(P1) 最后一个"更深"的想法——对应不进条件向量而是**改 prompt**：
  用匹配到的位移把 prompt 的子段轨迹/低维量平移到当前布局（测试时 MimicGen），对应由构造承重；风险是 BPP 的 prompt token 以图像为主、低维量影响可能小；(P2) 热力图当图像通道
  喂观测编码器（v11.4，未派）——D 已显示承重的 R 也拖累，概率低。执行者现在只做无悔项：存储清理、80 任务增广收尾（共 100 任务）、准备（不启动）L2-aug / BPP-aug / M0-aug 的 7 ep、缓存提速。
- 评测不可复现（同设置同 seed 的 trial 轨迹不同）：比较一律在 cell 级（500 trial，bootstrap CI）。
- **（14:05 PDT）D3″ → v11.1c；v11.2 开关合入（`cvpr27-v10` @ 2f4991d，CPU 168 passed）**：D3″ 离线验证目的地语义——transit_end 用 run 起点关键帧 + 目的地目标 p_hit 0.39 → **0.67**，
  但 release 0.28 → 0.06：差别在足迹（transit_end 用 run 的两行到达变化，v11_1b 的 release 用持有区间指数加权和，把搬运路径稀释进去）。v11.1c：事件若其持有区间内含过渡 run
  的起/终点，取该 run 的尖锐 F_early / F_late（与 transit 类同），区间内无 run（旋钮、推）才退回持有加权和。待 D3‴ 确认后重启 Screen A；Screen B（v11.2：偏移读出 + agentview
  dropout 0.3）在 0414 空出后开；事件规则 v11_1 对照夹爪命令通道优于旧规则（release 精确率 .948→.964、召回 .985→.995），保持默认；相机矩阵全集恒定。
- **（13:10 PDT）v11.1b 落地并触发（`cvpr27-v10` @ 0c2e61a；Opus M2，CPU 154 passed）**：执行者的宽度轨迹证明 D3′ 的"早 release"是真实的旋钮松手（turn on the stove，
  无搬运），不是检测 bug——但暴露了 HSMM 过渡 run 与夹爪事件**不总一一对应**（旋钮事件被配给了碗的 run）。v11.1b：事件规则 v11_1（相对平台的张开阈值 + 成对去抖；
  六条示范上与旧规则一致，训练集统计待执行者）、足迹改按"抓—放"持有区间自取（`footprint_rule v11_1b`）、release / transit_end 的对应关键帧改为持有起点 / run 起点的世界帧
  （目的地到达前的样子）、辅助目标改为物体下一次静止的像素。执行者排程：服务器测试 → 事件统计 + 静止抖动 / 相机常量检查 → aux 冒烟 → **Screen A**（learned_aux，1010）
  + 并行 D3″ → F224 评测用其冻结代码（旧检查点不含新键）。
- **alive 规则修正**：κ 判据作废（κ = 足迹加权的可匹配度，不是定位；F224 早读 κ_event ≈ κ_random 属正常），改为 clean ≥ 57.2 且 H_event ≤ 0.7·H_random（熵分离，F224 已满足）。
  F224 早读里 g 从 0.119 漂向 0.110 才是真信号：冻结对应只有 ≈ 40 % 正确 → 对扩散头是噪声 → 门自闭（与 V11zw 同源）。
- **v11.2 预案（spec §2.10，Opus M3 在写开关，默认关）**：训练时 prompt 与当前示范布局只差 1–4 cm，显式槽 R 与观测编码器看到的东西冗余，头没有理由走 R。
  (a) 读出加「匹配位置 − 末端像素」偏移（训练用标签 ee_px，评测用本体 ee_pos × 常数相机矩阵）→ 可学跨任务共享的伺服律并外推；(b) 训练时 30 % 行把当前 agentview token 置零
  （modality dropout）→ 头必须经 R 定位。Screen B = A + 两者，A 一开跑、空出 8 卡就开；判读靠 relocation 3/5 cm（对照 V11zw 2 ep）与 knockout R（执行者已加评测开关 88454ea）。
- 新基线表：Combination 关系型 relocation（BPP / M0 / L2 @13 ep；M0 在 3/5 cm 最好，8 cm 三者 ≈ 46–50；掉分主要在第一子任务抓取）；plate 口径 prompt 侧渲染缺失，已批 CPU 补渲。
- **（12:15 PDT）v11.1 代码已合入并触发（`cvpr27-v10` @ ee5cd11 → 748943d）；D3′ 通过设计（`K11_D3b_correspondence.md` + 附录）**：世界视图关键帧 + F_early/F_late 足迹 + τ 0.05 + α 8 下，
  冻结 DINOv3 在 agentview 上定位 grasp 物体 p_hit 0.37–0.43（1 patch 内；机会 0.05；足迹 ≈ 3× 均匀），release 0.23–0.30；**448 比 224 差**（p_hit 0.31 vs 0.44，且步时 2.41×）→ `corr_input` 默认 224。
  执行者：Screen F224（冻结，ws8 2 ep）在 0414；训练集标签（物体 3D 位置 + 像素投影，5.9 k 条）已生成，待 `check`。
- **（12:05 PDT）v11.1b（spec §2.9b，Opus M2 在写）**：执行者发现 2/6 示范的第一个 `release` 在抓取后 1–2 chunk（再抓 / 打滑）→ 事件规则 v11_1（open 阈值相对闭合前平台 + 成对去抖）；
  同时修 release / transit_end 的语义：关键帧改为足迹 run **起始**的世界帧（目的地到达前的样子），辅助目标改为物体**下一次静止**的像素 → 搬运时显式槽给"目的地在哪"而不是"夹爪里的物体在哪"；
  κ 随子任务完成自然推进。F448 停（非优先）；Screen A（learned_aux）等 v11.1b 落地后在 1010 开；D3″ 离线验证并行。
- **v11.0 两轮筛选（8 卡，2 ep）都失败，原因已定位，不是调参问题**：(1) tanh 零门 + U-Net 新列随机初始化 = 梯度死锁，慢通路从未学习（`K11_P1_screen.md`，clean 55.2 = 8 卡下的 L2）；
  (2) 改为 U-Net 新列零初始化（ControlNet 式）后慢通路有梯度，但 κ 停在均匀下限 1/49——显式对应从未形成（随机 W_in + 随机匹配器把 DINO 的相似度结构抹平，且只有
  扩散损失、没有对应监督），显式槽是噪声，网络经 g 唯一的"绝对值"通路（MLP_r 输入）把它关掉（`K11_P1_screen_zw.md`，clean 52.6，−2.6 vs 55.2）。(3) D3：冻结 DINOv3 直接
  dual-softmax 也不定位物体——但该测试的 ω 对 grasp / release 恒为均匀（足迹只给 transit 类且 floor 把背景抬起来），测的是整图对整图（`K11_D3_correspondence.md`）。
- **v11.1（PI 已批方向 + 辅助损失后备，spec §2.9）**：足迹改为 F_early / F_late 并分配给 grasp / release，α = 8 无 floor；关键帧用无机器人视图；显式类 448 px（28 × 28）；
  冻结特征不过 W_in / 匹配器；g 退出 MLP_r；`corr: frozen | learned_aux`（残差适配器 + 训练时仿真物体位置投影的辅助对应损失，推理不用，论文披露）。Opus M / D 正在写
  （分支 `cvpr27-v11-m` / `-d`）；执行者在跑 D3′（修正后的 ω、世界视图关键帧、448、腕部视角、投影指标）并生成训练集标签（物体 3D 位置 + agentview 像素投影）。
- 协议：8 卡只用于 2 ep 筛选（参照 = 8 卡 tanh 版 55.2）；7 ep / 13 ep 主跑回 6 卡；骨干统一 DINOv3。
- L2 Combination 诊断（`K11_P0_comb_diag.md`）：两只同款碗任务的掉分与 p_t 单调性 / static 无关；sink 质量随训练上升（所有任务）。基座问题仍待 v11.1 结果。
- 可行性（10-19）：v11.1 筛选 ≈ 10-20；若显式对应成立且 2 ep 超 55.2 明显 → 6 卡 7 ep；否则 10-22 前要做基座 / 范围决定。中稿概率 ≈ 10–15%。

## 7-prev3. 状态与待决（2026-10-18 17:00 PDT，汇报导师用的摘要）
- **基线跑满了（执行者，`results/K10_P1d_spatial.md`、`K11_P0_comb_baseline.md`）**：Chain 7 ep BPP@256 81.8 / M0_tempo 79.4 / **L2 81.6**（2 ep 的 +3.6 领先跑满后消失，持平）；Combination 13 ep BPP@256 61.4 / **M0_tempo 73.0** / L2 66.4（L2 赢 BPP +5.0 但输 M0_tempo −6.6，CI 不含 0；L2 在 2 ep 领先两者 +14.0 / +10.4，到 13 ep 落到中间——结构早期加速、后期拖累）。**Combination 的线是 M0_tempo 73.0，不是 BPP。**
- **D1 冗余门（基线，`results/K10_P1d_redundancy.md`）：FAIL**。M0_tempo 对 none / detour / hesitate / speed / pause / mixed 全部在 ±5 内（pause −4.8 是唯一 CI 不含 0 的）；只有原版 BPP@256 被静止帧打伤：pause −13.0、mixed −20.0（wrong_place 2→35、wrong_object 0→17），detour / hesitate / speed 无影响。regrasp 生成失败未跑。→ "冗余示范打坏 BPP" 在 LIBERO-Gen 上只对原版成立，节奏增广即解决；冗余这条线不再作为主张（PI 之前已同意降级）。
- **D2 空间门（基线 + L2，`results/K10_P1d_spatial.md`）：in between → Fable 决定 = 不以 prompt 布局失配为卖点。** 自然 prompt-rollout 布局距离只有 1–4 cm（p90 3.1–3.7），D2b nearest/farthest 对三个模型都平（−1.0 / −2.6 / +1.8，CI 含 0）；D2a 弱趋势（−4.9 / −7.3，CI 含 0）；D2c 整体挪 3/5/8 cm 三模型一起崩（BPP 69.0/44.0/11.2，M0 63.4/41.6/11.2，L2 63.6/36.4/9.0；首子任务 97→35%），L2 的世界坐标没有空间鲁棒性。剩余的硬杠杆：**Combination clean（73.0 的线；失败 = place_inaccuracy / wrong_object）与 relocation 曲线（C3 轴）**——这正是 v11 "显式对应给何处" 瞄准的；但 LIBERO-Gen 自然变化太小，论文里的空间证据必须靠 relocation 曲线与 Combination 的关系条件（地标与碗同移）。
- **v11 代码写完并触发执行者（`cvpr27-v10` @ 071eaf8，16:50 PDT；三个 Opus 并行 + 一个补尾）**：`implementation/ksp11/`（config / keyframes / spatial / matcher / policy / trace / warmstart / workspace / data / eval、13 个 yaml、CPU 测试 366 passed）、`tools/ksp11/train_ksp11.py`、`eval_run --policy-kind ksp11`；`k11_regression.py` / `k11_gate_b.py` / `test_configs.py` 由 C2 在 ~2 h 内以 `ksp11: tools C2` 合入（容器重启丢了 C 的后半段）。关键设计保证：P7 第 0 步 = L2（tanh(a) 零初始化门、候选门末层零初始化、慢通路独立 RNG 流、回归检查 `ksp11_l2_regression`：cond 前 22·D 维相等、其余精确为 0、损失相等）；匹配器 RoPE 旋转维 16（我把 brief 的 32 改回规格的 1/3）。ksp11 的 torch 代码还没在任何地方跑过——Phase 0 是第一次执行，预期有工程 bug。
- **（18:10 PDT）工具补齐并合入 `cvpr27-v10` @ 7a95cd7**（`k11_regression.py` 两条回归、`k11_gate_b.py`、`test_configs.py`；合并树 CPU 测试 385 passed）。执行者已经开跑：16:42 PDT 服务器上 ksp11 测试 77 passed / 1 skipped（真骨干测试跳过 = DINOv3 权重还没到，按规则先用 DINOv2），一个测试侧工程修正（注意力路径一致、kwarg 冲突），方法代码未动。
- **执行者排程（runbook Phase 1e）**：权重报告（DINOv3 文件 PI 中继；缺则 DINOv2 @196，主跑用当时在位的骨干）→ Phase 0（测试、两条回归 = STOP 条件、5 步 smoke、eval 管线）→ Phase 1 全模块 `ksp11_chain` 2 ep（clean / P2 / pause_long / D2b；PI 要先看这个）与 Phase 2 7 ep 主跑同时开 → Combination 13 ep（线 73.0）→ 非特权 plate 口径（执行者加 `--ksp9-world-image` 评测开关）→ Phase 3 消融优先级 gate_one / no_explicit / synthicl / no_footprint / no_wrist / m3 / 另一骨干；评测只留 C3 relocation 曲线与 D1 pause / mixed。
- **待决（Fable，看 2 ep 筛选后定）**：(1) 快通路基座：L2（代码现状，P7）还是 M0_tempo 式（BPP 绝对槽 + 节奏增广 + 世界分支只供 Stage 0 坐标）——L2 跑满不如 M0_tempo 是硬事实，v11 若只恢复到 M0 水平不算赢；(2) `pause_merge`（Stage 0 在停顿 prompt 上过分割）默认关、待 PI 批；(3) Combination 关系条件评测的实现；(4) `kf_candidates: strided` / `kf_cross_view` 第二批。
- **可行性（10-18 17:00）**：仿真上要超的是 Combination 73.0 / Chain 81.8；v11 第一次 7 ep 结果 ≈ 10-20；若 v11 ≤ M0_tempo，剩 3.5 周只够一次换基座重跑。中稿概率维持 ≈ 15%。

## 7-prev2. 状态与待决（2026-10-18 03:10 PDT，Fable 5.1 接手后第一条）
- **PI 决定（10-18 02:16）**：关键状态/冗余主张必须在仿真上有证据（不接受只靠真机）；η / v10.2 降级；非特权（mask）世界视图改为主口径；训练集暂不加冗余示范；不写分析型论文，可转投但仿真必须先超 BPP。
- **新方向（PI 认可）：仿真剩余的失分是"空间"而不是"时间"。** E0 taxonomy：Combination 干净 179 个失败里 place_inaccuracy ≈ 70–100、wrong_object ≈ 52；Chain 干净 step_transition 36；P2 全是空间；时间类增强后只剩 −1.4。BPP 的 prompt 侧和当前侧都只有 CLS 级 token，没有 patch 级空间对应（PACE 也没动这一块）。读法：关键状态既回答"什么时候"也回答"在哪里"——冗余 chunk 压成池化 token，关键状态 chunk 展开成 patch 级、与当前观测做空间对应。方法未定，先过闸门。
- **Phase 1d 两个闸门（runbook，只评测基线 BPP@256 ep7 / M0_tempo ep7，不训练）**：D1 = 生成器六类冗余 prompt（+ `none` 对照）→ hesitate / detour / regrasp / mixed 任一让 M0_tempo 掉 ≥ 10 且 CI 不含 0、`none` 在 3 分内 → claim 1 在仿真上有目标；D2 = prompt 布局与 rollout 布局的距离（D2a 分层现有日志；D2b nearest / farthest prompt 指派，同一批 rollout；D2c relocation 0.03/0.05/0.08 m 描述性）→ farthest − nearest ≤ −10 且 CI 不含 0 → BPP 在抄轨迹，空间锚点有空间。两个都阴性 → 仿真上没有关键状态方法能赢的位置，重新谈范围。
- 文献（深度研究报告 10-18 + 三路检索）：PACE（2610.07917）已用跨示范阶段边界对齐监督 BPP 的 prompt 注意力、进度来自自身历史的 fast-weight 记忆，未测 prompt 冗余 / 位移 / 恢复；HOST（2607.20033）进度流形选窗；BPP v2（10-05）附录 F：DrawAnything 上 1.25× 放慢 +5.9%、3 个停顿 +24% 误差（"only moderately"）；WARP-RM、Drop-DTW / VAVA / GTCC = "一致 = 关键、变化 = 冗余"的先例；RoboRecover / RePO-VLA / Rewind-IL：恢复受训练覆盖限制而非索引方式。结论：原则不新，缝 = 非单调冗余 + 空间对应 + 测试时 prompt 不完美。
- 正在跑（不动）：Chain 7 ep（L2，0414 g0–5）、E_pooled 2 ep（1010 g0–5）。
- 可行性（10-18 03:10）：仿真超 BPP 取决于 D1 / D2；两个闸门都过 ≈ 40%；都过之后 4 周内做出显著领先 ≈ 50%；CVPR 中稿综合 ≈ 15–20%。
- **（10-18 05:10 PDT）v11 规格 §0–§2 写出（`design/v11_spec.md`，待 PI 审）**：快通路 = L2 原样；慢通路 = 事件候选关键帧（夹爪开合、过渡起止、首末 + 随机对照，候选数不设上限、patch 预算 ≤ 2,048）→ 冻结 DINOv3-B/16（后备 DINOv2-B/14 @196，同为 14×14 格）patch token（agentview 全部候选、wrist 仅夹爪事件）→ LoFTR 式 2 块匹配器（世界坐标 RoPE）→ dual-softmax 显式对应读出（期望位置 + 置信度，世界层变化足迹为目标区域先验）+ Perceiver K_s = 4 读出 → **tanh 零初始化门**进 U-Net cond（第 0 步 = L2）；候选门负偏置 σ(−2)。贡献句（PI 通过）：关键状态是行为 prompt 的双重锚点——世界坐标给"何时"，显式对应给"何处"，冗余两样都不给。
- **文献第二轮（10-18，CV/4D 一路 + 威胁/空间一路；学关键帧一路待回）**：**SynthICL（2606.08154，Johns lab）已做"当前 patch → 冻结 DINOv3 关键帧 patch 交叉注意力"的端到端上下文模仿**（启发式关键帧、无动作、短视距、抠背景、无布局偏移 / 不完美 prompt 评测、同几何异色物体失败）→ "patch 交叉注意力"不能当贡献；MatchingPolicy（2608.16715）/ MemCorr-DP（2609.06615）冻结匹配器显式对应抗布局偏移；PEWAM（2610.02398）LIBERO 碗移 4 / 8 cm → 12/15、10/15。关键证据："More Structure, Not More Capacity"（2607.09825）16× patch 网格 ≈ 全局 token 32.6、slot 55.0、slot + 显式 2D 目标 68.7；Patch Policy（2607.18236）LIBERO-Goal CLS ≈ patch；IMOP（2405.13178）对应 + 求解器 41.3 vs 回归 29.4；KEMO（2606.23589）关键帧交叉注意力不加门 0/12；SlowFast-LLaVA 等显示"少数全空间帧 + 其余池化"优于等 token 的均匀方案；全学的帧选择器需 5K–100K 样本 + RL/教师。**检索为空的**：prompt 内绕路 / 再抓取 / 犹豫（C2）；端到端上下文方法的布局距离曲线（C3）。必答对照：SynthICL 式（关键帧 patch 交叉注意力、无显式对应）、BPP + 当前 patch、BPP + 全 chunk patch、Instant Policy 参照。D2 档位按惯例 0 / ≤2 / 2–5 / 5–10 / >10 cm × 0° / ±30° / ±45°；Combination 的关系条件 = 地标与碗同移、干扰碗留在示范位置（两只完全相同的碗互换是无操作）。
- PI 决定（10-18 04:38）：走 v11 这条线；关系条件与 Combination 优先级提前（D1/D2 之后立刻排 Combination Stage 0 与 BPP@256 基线）；显式 2D 坐标经零初始化门喂 U-Net；匹配器 2 层起步、3 层消融。

## 7-prev. 状态与待决（2026-10-17 19:30 PDT）
- **阶梯结果（Chain 低数据 2 ep，held-out 500）**：L3 = **52.0**（pause_long 51.8、speed_0.5 53.2：节奏不掉），L4 自编码器塌缩 0.6%（评测时注意力 99.9% 落 sink → 移出主线，`prompt_self_layers: 0`）；v9.6 2×2：任务 PE 43.8 / +偏置 50.0 / 绝对 PE 60.0 / +偏置 60.8；BPP@256 ep2 57.6。oracle p_t = 几何 → 定位不是瓶颈；**干净掉 8–16 点的原因 = 把 BPP 的绝对槽换成任务坐标后丢了平台内顺序与 chunk 身份**（spec §14）。
- **精确诊断（读源码）**：BPP 的 B 早就读腕部相机，但只当内容（chunk token 池化 wrist CLS；query 里也有）；v10 的 key 侧其实有平台内序号 u_i，缺的是 **query 侧**：静止行 p_t = k、ρ_t = 0，query 不知道自己在平台里的位置，RoPE 在平台内退化。BPP 的 50 个可学绝对槽同时给了顺序与身份；我在 v9/v10 低估了策略对它的依赖。
- **v10.1（spec §15，代码已推：`coord_scheme: ego_world`，Opus 提交 118de65…bb82d45，CPU 41 passed）**：世界-自我双层坐标。平台内 η = 冻结 CLIP 副本看腕部帧、按平台自己的 patch 变化图加权后的**停顿折叠弧长分数**；p = 2k + η（平台）/ 2k + 1 + ρ（过渡），事件 2k − 0.5；推理时静止行把当前腕部帧投到平台 k* 的腕部折线得 η_t（无状态）。无新参数、无时钟、无本体、无历史。配置 `ksp10_E_full`（周期 [0.5, 32]）、`ksp10_E_pooled`（CLS 度量消融）；建前检查 `tools/ksp10/k10_eta_check.py`（G-a(η)，真正的关卡是跨示范投影 frac(|Δη| ≤ 0.25) ≥ 0.8）。
- **执行者 Phase 1b（runbook，已推）**：① 现有 2 ep 检查点恢复测试 P4→P2→P3 + sink 质量校准；② `ksp10_H_rope` 2 ep（槽加回去差距消失 = 顺序缺口）；③ L3 训到 4 ep，逐 epoch 与 BPP@256 ep3/ep4 对曲线；④ G-a(η) → 冒烟 → E_full 2 ep，通过线 58.0。不开 Phase 2。
- 判读：E_full ≥ 58 → 主配置；52 < E < 58 且 H_rope ≥ 58 → 顺序是缺口但 η 精度不够 → 备选（VAVA/TCC 对齐微调腕部编码器；成对符号偏移头）；E ≤ 52 → η 没起作用，回看 G-a(η)(d)。
- 论文主张不变：(1) 关键状态与冗余（停顿、节奏、重试、绕路）解耦；(2) 失败/扰动后快速重定位。无时钟坐标在匀速脚本 LIBERO-Gen 上预期**持平** BPP，赢在节奏/恢复/人类 prompt。
- **P1b.1 恢复测试（2 ep，P4/P3，各 500；`results/K10_P1b_recovery.md`）**：abs-PE+bias 10.6 / 10.8，M0_tempo 15.6 / 13.2，BPP@256 12.2 / 10.0；配对 abs-PE+bias − M0_tempo = −5.0 [−8.4, −1.4]（P4）；恢复时间三者相同（≈7 s / ≈4.5 s）；重回被撤销阶段的比例 0.23 / 0.31 / 0.28。**世界坐标偏置叠在绝对槽上不改善恢复**——"显式坐标 ⇒ 恢复"的最简版本在 2 ep 被证伪（混杂：2 ep、单种子、β 大小未报）。BPP 本来就能按内容重定位，三者瓶颈在重定位之后的执行（训练数据没有"从异常位姿重做"）。
- 可行性判断（更新 10-17 19:00）：E_full 2 ep ≥ 58 约 50%；达标后 4 ep 曲线与 BPP 持平约 55%；仿真恢复显著领先降到约 30%；**可投约 25–30%**，前提是把论文重心移到增强补不了的冗余（人类 / UMI prompt 的重试、绕路、再抓取；腕部-only prompt 只剩自我层坐标）和真机。

- **阶梯补全（10-17 20:40 PDT，spec §16）**：**L2（只有 B）= 61.2** ≥ 58 → 主配置 = L2 开关（规则 b），Chain 7 ep 立即开。L3 的 52.0 来自 A（成对键/值 + 事件 token + u_pe 让记忆不可读：sink 0.75、chunk 0.11），**不是**来自丢掉绝对槽——我在 §14 的诊断错了（把 v9.6 加性 PE 的结论搬到了 v10 的 RoPE 上）。v10.1 自我层因此改用途：E_full 改基到 L2，判据 = 不比 L2 差且 P2 不掉；它的价值在真机（iPhUMI 只有腕部相机）和平台内冗余（再抓取 / 绕路）。
- 恢复：P2（目标位移）世界项 +4.8 有效；P3 / P4 无效且 L3 与时钟模型无差别 → 论文恢复表述改为"世界状态扰动"，P3/P4 作局限。
- 可行性（10-17 20:45）：主结果干净持平 BPP 约 60%；P2 类恢复领先约 55%；真机 + 冗余 prompt 领先（claim 1）约 45%；**可投约 35%**。

- **10-18 02:30 PDT**：E_pooled 2 ep clean 57.4 < 59.2 → v10.1 不取代 L2，只留真机线；L2 是所有地方的主配置。冗余生成器 pilot 通过（regrasp 除外，先去掉）；pause 示范让世界层多出平台（K 不一致）→ PI 原则"跨示范一致才是关键状态"的直接证据，进 v10.2（spec §17）。交接文档 `HANDOFF_FABLE_2026-10-18.md` 已写，新的方法 AI 接手。

## 7b. 2026-10-17 06:00 PDT 的状态（保留）
- **v9.6 的结论（P2d）**：2 ep 干净 50.0 vs M0_tempo 60.0 / BPP@256 57.6；oracle p_t = 几何 → 定位不是瓶颈；pause_long 52.2 不掉；第一子任务 91.2 已修；差距在 put X on Y 的第二步。原因在策略怎么用坐标（B 的全局标量偏置压前瞻 + 平台内 PE 相同丢顺序），A 从未改过 → **v10 重做 A/B**（spec §0–§5）。
- **v10 代码已推到 `cvpr27-v10`**（Opus，5 个提交 58e6b79…64e1912；CPU 25 passed，ksp9 未动）。torch 代码尚未运行：Phase 0 是第一次执行，预期有工程 bug 要修。
- 待办：把 `experiments/SSH_RUNBOOK_KSP10.md` 整份交给执行者；cvpr27-dev 上的 2×2（PE-only、abs-PE）让它跑完作为 v9.6 消融记录，不再在 cvpr27-dev 开新训练。
- 已验证（不变）：平台模型、提取器不变性、定位 0.877 且不是瓶颈、策略依赖坐标、位姿回填。未验证：策略层面正增益；扰动恢复零数据。
- 可行性判断（spec §0）：阶梯达 58 约 55%；达标后 7 ep 干净 ≥ BPP 约 60%；恢复显著领先约 70%；**可投约 35–40%，highlight 级约 20–25%**。
- 第二批代码（Phase 0 通过后）：`coord: time` 对照（spec §13 已定义）。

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
