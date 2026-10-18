# 给新 Fable 会话的交接说明（2026-10-15，PI 与 Fable 单独讨论方法重构）

## 0. 你的角色与这次讨论的目标
你是本项目的方法 AI（Fable）。PI（CMU 一年级研究生，负责 UMI 真机部分）要和你单独讨论：
**当前方法（v8 / v8.2）需要改结构。** 请先查文献，再从视觉出发提出有洞察、不模块化的新方案。
目标：CVPR（导师希望冲 highlight），截稿 11 月中旬。必须在 LIBERO-Gen 上超过 BPP，之后在 UMI 真机上验证。

PI 这次明确提出的三点：
1. **机械臂 / 夹爪外观干扰：** 原始 UMI 的做法是加一个 mask，把夹爪区域遮掉。请核实 UMI 等文献的具体做法，并考虑引入。
2. **key 的数量不应由我们设上限：** 应由模型自己学，最少 2 个（当前代码 MAX_KEYS = 8，key 由规则或阈值决定）。
3. **v8.2 不够有 insight，也解决不了问题，要改结构。** 请仔细查文献（behavior prompting、one-shot imitation、video/demo-conditioned policy、progress estimation、keyframe / subgoal / task-graph、object-centric 与 visual correspondence 等），在此基础上提出创新、以视觉为核心的方案。

## 1. 两个动机（不变）
1. **解耦：** 把 prompt（示范）里的关键状态和冗余分开（停顿、节奏变化、重试、绕路），策略不受冗余干扰。
2. **失败后重新定位：** 机器人失败或被扰动后，能快速、准确地找到自己在 prompt 里的位置，从而提高成功率。

PI 曾否决过一个方向：用"本体感受差"（当前位姿与 key 位姿之差）带来的提升被认为是捷径，没有 CVPR 层面的 insight。

## 2. 基线：BPP（Behavior Prompting Policy）
- **prompt：** 同任务的一条示范，切成 20 步一块（1 Hz）。每块包含图像和绝对末端位姿 / 姿态，配 50 个绝对位置编码槽。
- **结构：** Markov 交叉注意力读取 prompt，U-Net 扩散头输出动作。
- **评测协议（保持不变）：** LIBERO-Gen，10 个留出（未见过的组合）任务 × 50 个初始状态。场景布局固定（BDDL 区域 ±1 cm）。
- **两个套件：**
  - Combination：单个子目标的组合任务，BPP R1 = 64.2 %。
  - Chain：两个子目标串联，例如"开抽屉 → 把奶酪放到炉子上"，BPP R1 = 81.4 %。
- **早期探针：** BPP 读取目标时约 72 % 靠绝对本体感受。

## 3. 历史（简）
### v7.x：从 chunk 里选 key + 关系读取（Relational Gap Reader）
- C0-full 在 Combination 上 68.4 %，比 BPP 高约 4 个点。但增益来自本体感受差，被 PI 判为捷径。
- C0 在 Chain 上只有 1.6 %。
- 节奏变化下 C0-full 掉得和 BPP 差不多，说明"选 key"本身没有带来不变性。

### v8（EKP："Effects, not poses"）
- **A：** 规则编译效果 key。只认夹爪开合，加多条阈值规则。
- **B：** 关系读取，沿用 v7.6：双向软对应、IRLS 相似变换、残差图。
- **C：** 效果函数 g。在 pre/post 帧的"足迹"上判断某个 key 的效果是否在当前画面中成立；进度 j = Σ_k Π_{i≤k} g̃_i（放下取代对应的抓取，可回退）；窗口集中在待做的 key 上。
- **D：** BPP 扩散头，不变。

### v8.2（已实现，未训练）
- 同一个学出来的效果函数 E，既在 prompt 末帧上判断"哪些候选变化是持久的"来编译 key，又在当前画面上算进度。
- 训练标签来自模拟器物体状态的 sidecar。key 的动作片段按路程采样，以消除节奏泄漏。
- 卡点：
  - Combination 的教师 key 检查还没通过：12/164 个任务 label-valid < 0.8，夹爪闭合期间物体中途脱离的比例为 21.7 %。
  - 更根本的问题见第 5 节。

## 4. 已有证据
### E0（BPP 的弱点，论点成立）
节奏变化下 BPP 大幅掉点：

| 套件 | pause_long | speed_0.5 | mixed | retry |
|---|---|---|---|---|
| Combination | −31.8 | −31.0 | −14.4 | −3.6 |
| Chain | −18.0 | −17.4 | −11.0 | −0.4 |

- **失败模式：** Combination 变成放错位置；Chain 在两个子目标之间衔接失败。
- **扰动后恢复（Chain RSR）：** P2-8cm 10 %，P3 16 %，P4 22 %。
- **注意力：** BPP 分给插入片段的注意力与片段数量成正比，约 40 % 的 prompt 注意力落在停顿帧上。

### v8（S8，规则 key）在 Chain 上的结果
- 干净场景：7 ep 15.3 %，2 ep 23.6 %，训练越久越差。
- 节奏（2 ep）：停顿只掉 3.2 个点（BPP 掉 18），慢放掉 14.8 个点（来自按时间截取的动作片段）。
- 7 ep 的其他条件：pause 14.6，speed 3.8，mixed 12.2，retry 16.2，P2 5.6，P3 3.6，P4 0.8。
- 训练 l_diff 一直是 BPP 的 1.06–1.22 倍。
- Combination 版本（13 ep）还在训练。

### 诊断 D1–D6（S8 Chain，7 ep）
- **j 不是滞后，而是超前：** 72 % 的调用里 round(j) > 真实进度。什么都没完成时，j 平均已经是 2.17（共 4 个 key），29 % 的调用直接判为全部完成。训练任务上同样如此（D2 只有 8.8 %），所以这不是泛化问题，而是 g 看错了线索。
- **我们的推测：** g 学的是夹爪 / 机械臂的外观，例如"夹爪张开、手臂在上方 → 放置已完成"。
- **D5：** 窗口换成模拟器的真实进度后，对齐的 6 个任务从 15 % 升到 41 %，但 BPP 是 81 %。所以即使进度完全正确，"只记几个 key"的记忆加上动作头仍然明显弱于 BPP。
- **D3：** 推理时改成均匀窗口，成功率 2 %（模型训练时从未见过均匀窗口）；τ = 2 时为 10.6 %。
- **D6：** 窗口前移一格，成功率 0 %；后移一格，13.8 %。动作头强烈依赖窗口。
- **失败类型：** 主要是两个子目标之间衔接失败；用真实进度后，"卡住超时"基本消失，"拿错物体"增多。

### 我们（Opus）的解读：两层问题
1. g 学到了外观捷径（夹爪 / 手臂），导致 j 超前。
2. 即使 j 正确，"记忆里只有 2–4 个 key"也不够。在动作头看来，过渡段（怎么从这里走到那里）不是冗余。另一种可能是动作头训练时有一半时间看的是错误窗口，学会了不信任窗口。

**建议但尚未执行的测试：**
- T1：把示范逐帧回放给模型，看 j 是否同样超前。
- T2：训练时窗口始终用真实 j，评测时用真实进度，测出"只记 key"这一结构的上限。

**Opus 的初步想法（仅供参考，不必采纳）：** key 不再取代 prompt，而是作为索引：进度告诉策略"现在处在 prompt 的哪一段"，策略读这一段的完整内容。

## 5. 约束
- **不回退到更简单的旧方法：** 遇到问题就深入诊断、改进方案。
- **只用单个 seed**（seed 0 训练；评测用 --seed 2 --n-inits 50），只做直接推进主线的实验。
- **PACE**（arXiv 2610.07917，历史记忆式进度）算同期工作，不复现。
- **保持 BPP 的评测协议**（暂不做物体位移评测，除非故事需要）。
- **算力：** 1012 机器 8 张卡（目前空闲），0414 机器 8 张卡（6 张在跑 E2 Combination，明天中午结束），A100 4 张。Chain 训练 7 ep ≈ 10 小时（6 卡），Combination 13 ep ≈ 5 小时（6 卡），一个 500 回合的评测 ≈ 1 GPU 小时。
- **UMI 真机：** RealMan RML63III-6FB，鱼眼腕部相机，夹爪会出现在画面中。方法必须能迁移到真机，不能依赖模拟器特权信息（训练标签例外，且需说明）。

## 6. 协作与代码
- **仓库：** GitHub `chengu-123/TS-BPP`，分支 `cvpr27-dev`，最新提交 9404de6 之后。
- **角色：** Opus 写代码和 runbook；SSH AI 在服务器上执行实验（服务器无法访问 GitHub，通过 bundle 中转）；Fable 负责方法。
- **关键文件：**
  - 方法演进：`docs/collaboration/design/v8_insight_fable.md`（§A–§N）、`docs/collaboration/design/v8_spec.md`
  - 结果：`docs/collaboration/results/K8_E0_falsification.md`、`K8_E1_smoke.md`、`K8_E2_diag.md`
  - 执行手册：`docs/collaboration/experiments/SSH_RUNBOOK_KSP7.md`；总览：`docs/collaboration/CORE.md`
  - 代码：`implementation/ksp7/`
    - `encoder.py`：编译与读取，含 v8 / v8.2 分支
    - `world.py`：v8.2 的候选、世界标签与编译
    - `effects.py`：v8 规则编译器
    - `modules.py`：关系读取、EffectDetector
    - `policy.py`：损失
    - `data.py`：训练数据
    - `eval_prompt.py`：评测时的 prompt 构建
  - 评测：`tools/ksp/eval_run.py`，支持 prompt 变换、扰动 P1–P4、--v8-oracle-progress / --v8-window-tau / --v8-window-shift，以及 natural-mess prompt pool
  - 诊断：`tools/ksp7/checks/k8_progress_diag.py`
  - 世界状态 sidecar：Combination 4600 条已生成；Chain 正在生成

## 7. 请 Fable 输出
1. **文献综述（附可查证的来源）：**
   - UMI 如何处理夹爪 / 机械臂外观（mask、inpainting 等）；
   - demo / prompt-conditioned policy 如何对齐示范与当前状态（时间对齐、DTW、correspondence、progress、task graph）；
   - 学习可变数量的 keyframe / subgoal 的方法；
   - 以视觉为核心的进度 / 阶段估计；
   - 与 BPP 最接近的工作及其弱点。
2. **对诊断结果的独立解读：** 是否同意"两层问题"？有没有更根本的解释？
3. **新方案（1–2 个候选，给出明确推荐）：**
   - 一句话核心 insight；
   - 如何同时解决两个动机；
   - 为什么不是模块堆叠；
   - 以视觉为核心，并屏蔽机器人本体（例如 UMI 式 mask）；
   - key 数量由模型自己学（至少 2 个）；
   - 如何迁移到 UMI 真机；
   - 与 BPP 的公平对比，以及预期在哪些评测行上超过 BPP。
4. **最小验证计划：** 先跑哪 1–2 个实验来最快证伪或证实（利用现有工具和空闲的 8 张卡）；成功 / 失败判据；以及当前代码哪些部分可以复用。
5. **风险与时间表：** 能否在 11 月中旬前完成。
