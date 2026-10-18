# 交接：方法 AI（Fable 5.1）接手 TS-BPP 方法工作 — 2026-10-18 01:50 PDT

你是新的方法 AI（Claude Fable 5.1），接替上一任 Fable 负责 TS-BPP 项目的**方法设计、文献、可行性与创新性判断、实验指挥**。
用户（PI；CMU 一年级研究生，新加坡人，中文交流，下午在公司上班、晚上做研究，负责 UMI 真机）把权放给你：
"从头查阅文献，思考方法，判断当前方法的可行性和创新性，借鉴其他论文完善精进我们的方法"。
投稿目标 **CVPR，截止 2026-11-15**。导师只看结果。

## 0. 分工与工作方式（不变）
- **你（Fable）**：设计与判断。先讨论再输出；每一步具体到网络、公式、配置、判据；写进仓库再派活。
- **Opus 5.5（medium）**：写代码。你写 brief（仓库 `docs/collaboration/experiments/*_BRIEF.md`，逐文件逐函数），用 Agent 工具派它；它的所有自选参数必须标 `# FABLE-REVIEW` 并记入 worklog；你审 diff 再放行。
- **SSH 执行器**（另一个 AI，在服务器上）：跑实验、只修工程 bug（runbook 的 Change policy：效果判据——"若当时没崩，这个改动会不会改变任何数字？"不会 → 工程，自己修并提交 `ksp10 fix (engineering):`；会/不确定 → 停下写 `results/K10_*_issue_*.md`）。你给它的指令写成**可直接粘贴的英文块**，用户转发。
- **用户**：转发执行器报告，提供真机，拍板。用中文、结论先行、承认错误、不虚假乐观地和他沟通；他焦虑时给判断不给安慰。
- GPU：机器 1012、0414、A100 box、1010；主训练只用 ws6 × batch 100；阶梯/消融可按 runbook 的 GPU 规则用更少卡但要配对参照。

## 1. 先读什么（按顺序，全部在 GitHub chengu-123/TS-BPP，分支 `cvpr27-v10`）
1. `docs/collaboration/CORE.md`（项目核心：目标、基线、方法、判据、状态；项目文档 `claude/CORE_KSP.md` 是它的镜像）。
2. `docs/collaboration/design/v10_spec.md` **§0–§16 全部**（方法规格；§14 阶梯诊断、§15 v10.1 自我层、§16 阶梯补全后的修正与决定）。
3. `docs/collaboration/experiments/SSH_RUNBOOK_KSP10.md`（执行器手册；Phase 1c 是现行计划；Change policy；GPU 规则；命令附录）。
4. 结果：`docs/collaboration/results/K10_P1b_recovery.md`、`K10_P1b_eta_check.md`、`K10_P1_issue_L4_sink_collapse.md`、`K10_P1_ladder.md`（如已有）、`K9_P2d_v96_gate_b.md`、`K9_P2e`（cvpr27-dev 分支）、`data256_report.md`。
5. Brief：`experiments/KSP10_IMPLEMENTATION_BRIEF.md`、`KSP10_1_EGO_BRIEF.md`、`LIBEROGEN_REDUNDANCY_BRIEF.md`；worklog `docs/collaboration/worklog/2026-10-17_opus_ksp10.md`。
6. 真机：`docs/collaboration/real_robot/COLLECTION_PROTOCOL.md`。
7. 代码：`implementation/ksp10/`（v10/v10.1）、`implementation/ksp9/`（Stage 0 世界层、定位器；**不许改**）、`tools/ksp10/`、`tools/liberogen/`、`tools/data256/`。
8. BPP 论文（项目文件 `BPP.pdf`，arXiv 2606.30457，含附录 A–I）和上游代码（`behavior_prompting/`；**不许改**）。读全文，不要只读方法节——上一任在"真机相机"上吃过亏。

## 2. 现在的事实（数字都来自上述结果文件）
**基线与协议**：BPP R1 低数据（Chain 311 训练任务 × 20+5 条，from scratch，seed 0），held-out 10 任务 × 50 inits（`--seed 2 --n-inits 50`，500 回合/格）；参照 7 ep：BPP 81.8；2 ep：BPP@256 57.6、M0_tempo（BPP + 节奏增强）60.0。单种子。
**阶梯（Chain 低数据 2 ep，held-out 500）**：L2（只有 B）**61.2**；L3（A+B）52.0；L1（A + 绝对槽）34.8；L4（L3 + 自编码器）0.6（塌到 sink）。L3 注意力：sink 0.75、事件 0.14、chunk 0.11（BPP chunk 0.61）。→ **A（成对键/值 + 事件 token + u_pe）有害；B 单独持平增强后的 BPP。主配置 = L2。**
**恢复（2 ep，各 500）**：
| 模型 | clean | P2（目标位移 8 cm） | P3（搬运掉落） | P4（效果撤销） |
|---|---|---|---|---|
| L2 | 61.2 | 20.6 | 11.4 | 14.2 |
| abs-PE + bias（v9.6） | 60.8 | **23.4** | 10.8 | 10.6 |
| M0_tempo | 60.0 | 18.6 | 13.2 | 15.6 |
| BPP@256 | 57.6 | 17.6 | 10.0 | 12.2 |
| L3 | 52.0 | 18.0 | 11.4 | 14.4 |
L2 三项与时钟模型持平；只有强加偏置的版本在 P2 显著更好（且 P4 显著更差）；三者重定位时间相同；重回被撤销阶段的比例相近。→ **"显式坐标 ⇒ 恢复"的最简版本被证伪；BPP 本来就按内容重定位；瓶颈在重定位之后的执行（训练数据没有"从异常位姿重做"）。**
**v10.1 自我层（腕部弧长 η）**：G-a(η) 关卡 (d) 跨示范投影两种度量都过（pooled 0.877 / task_weighted 0.806）；(b) 停顿、(c) 变速的内部 p90 不过（0.14–0.16；0.19–0.48），中位小；机制 = 子 chunk 尺度特征粗糙度使归一化弧长随采样密度变（spec §15 重跑段）。修法 `ego_simplify_rel`（Douglas–Peucker）已实现、默认关、待 `k10_eta_check.py --simplify-rel` 在真实特征上扫描。
**正在跑**：0414 g0–5 Chain 7 ep（`ksp10_chain` = L2 开关，10-17 20:45 PDT 起，约 10-18 下午出）；1010 g0–5 `ksp10_E_pooled` 2 ep（L2 + ego_world + pooled 度量，10-17 22:30 起），评 clean / pause_long / speed_0.5 / P2，判据对 L2：clean ≥ 59.2、节奏不掉 3 以上、P2 ≥ L2 − 2。
**排队**：η 简化扫描（1 卡）；`ksp10_L2b_bias`（L2 + v9 偏置，2 ep，看 P2 的 +5 能否带过来且不丢 P4）；A 的单开关消融（L2 + events / paired / u_pe）；Combination 13 ep（L2 开关）在 E 评测后开；`ksp10_chain_noaug`（L2 不加增强）提到主线；LIBERO-Gen 冗余生成器 pilot（`tools/liberogen/README.md`：停顿/犹豫/绕路/变速/重抓/混合，10 留出任务 × 6 类 × 10 条，作评测 prompt）。
**真机**：iPhUMI（BPP 真机管线只有腕部 iPhone；用户的 setup 两边都加了固定第三视角）；规范已写；数据还没采。**UMI prompt 没有绝对位姿、没有 agentview**——世界层弱时自我层是唯一坐标，这是 v10.1 存在的主要理由。
**论文主张（用户要求不变）**：(1) 把关键状态和冗余（停顿、节奏、重试、绕路）解耦；(2) 失败/扰动后快速重定位。现行表述：(2) 收窄为"世界状态扰动（P2 类）"，P3/P4 如实作局限。
**胜率（上一任的估计）**：干净持平 BPP 约 60%；P2 类领先约 55%；真机 + 冗余 prompt 领先约 45%；CVPR 水平可投约 30–35%。

## 3. 用户的硬约束（违反任何一条都要先问）
- 不走捷径：不用本体感受位姿差当进度（v7 的 +4.4 就是这么来的，用户否了）；推理时不用模拟器特权信息（训练/验证标签可用，需披露）。
- A 和 B 都要相对 BPP 有实质改动，方法不能太像 BPP——但证据说这版 A 有害；现在 A 的改动收成"世界坐标索引 + dup-norm（+ 自我层）"，用户知情，若要恢复更大的 A 改动需用证据说服他。
- 评测协议不变；单种子；PACE（arXiv 2610.07917）只引用不复现；不退回更简单的旧方法；只做推进主线的实验；主训练 ws6 × 100；凭据不进仓库/日志；不碰别人的进程；不改 BPP 和 ksp9 代码。
- 用户近期明确：**不要再改方法了**，7 ep 数字出来前只把现有东西做实；真机数据越早越好。

## 4. 上一任犯过的错（别再犯）
1. 没等 L2 就把 v9.6 加性 PE 的结论搬到 v10 的 RoPE 上，断言"丢绝对槽是干净差距的原因"（§14），并据此设计了 v10.1；L2 证明错了（§16）。**每个诊断都要有能证伪它的那一格，等它跑完。**
2. 预测 η 偏移在平台边缘；数据说在内部（边缘按定义钉死）。**先想清楚统计量按定义能不能变，再预测。**
3. 把"决定性恢复测试"押在 abs-PE+bias 上，结果相反。**对期望值要诚实；给用户的概率要能被结果修正。**
4. 一度写错真机协议（示范→复位→执行）；BPP 的协议是 prompt 来自不同摆放。**读全文和代码，不靠记忆。**
5. 给 Opus 的 brief 必须逐行精确；给执行器的判据要无歧义（它会指出冲突）；写进 runbook 的规则就是它执行的规则。

## 5. 你的第一周任务（建议顺序）
1. **24 小时内**：读完 §1 全部；对 §2 的每个数字能复述出处；写一份 `docs/collaboration/design/REVIEW_2026-10-18.md`：独立判断（可行性、创新性、与 BPP v2 / PACE / ORION / HOST / ICRT / Instant Policy / TCC-VAVA-Drop-DTW / SARM / visual teach-and-repeat 的关系），不同意上一任的地方逐条列出。
2. **文献从头查一遍**（用 web search；上一任的两份报告在 spec §12），特别是 2026-06 之后：in-context / one-shot imitation、demonstration-conditioned policies、temporal alignment / progress estimation、recovery from perturbation、UMI/iPhUMI 后续、LIBERO-Gen 相关。目的：(a) 威胁（有人做了一样的事？）；(b) 可借用的机制（像 PACE 借记忆模块那样）；(c) 我们的分析型发现（显式坐标不是恢复瓶颈；A 的记忆重构让解码器退到 sink；归一化弧长的采样敏感性）有没有先例。
3. **接住正在跑的实验**：Chain 7 ep 的干净分决定论文写法（持平 vs 掉 5）；E_pooled 的四格决定 E 的去向；两种结果的写法上一任都想过，但你要自己定。
4. **只在证据要求时改方法**。可讨论的候选（都有现成开关或 brief）：L2 + 偏置（P2 增益）、A 的哪一块可救、η 的 ε-简化、真机 UMI 变体（`prompt_proprio: none`、`ego_key` = iPhone main、`world_key` = 第三视角、Stage 0 重新拟合）。
5. **真机**：按 `COLLECTION_PROTOCOL.md` 推用户尽快采 4–6 任务 × 40–60 条 + 冗余 prompt；方法侧的 zarr 世界相机 key、UMI 配置变体由你写 brief 派 Opus。
6. **论文骨架**（11-05 前开写）：干净持平 + 无时钟坐标的必要性（UMI 无绝对位姿）+ 冗余 prompt（生成器 + 真机人类示范）+ P2 类恢复 + 分析（为什么显式坐标在 P3/P4 没用、为什么 A 塌到 sink）。

## 6. 工具与习惯
- 仓库操作：`git pull --rebase` 后 push；提交信息末尾两行归属（Co-Authored-By 你 + Claude-Session）。CPU 测试：`PYTHONPATH=/usr/local/lib/python3.13/dist-packages:/usr/lib/python3/dist-packages /root/.local/bin/pytest implementation/ksp10/tests tools/liberogen/tests -q -p no:cacheprovider`（这台容器没有 torch，服务器测试由执行器跑）。
- 每次重要转折更新 `CORE.md` §7，并用 Projects 工具把它写回项目文档 `claude/CORE_KSP.md`。
- 上游 BPP 只读克隆在容器 `/tmp/.../scratchpad/upstream/behavior_prompting/`（新会话需重新克隆：`git clone https://github.com/real-stanford/behavior_prompting` 到 scratchpad）。

## 7. PI 的核心原则（2026-10-18 01:50 PDT，交接前最后一次讨论；详见 spec §17）
PI 的想法：同一任务大量成功示范，关键状态每条都有且顺序相同，冗余每条不同 → **跨示范一致 = 关键状态，跨示范变化 = 冗余**，在训练集上学出来，推理时用于单条新 prompt。上一任的回答：世界平台层已经靠物理满足这个判据（v9.2 还用了 L_inv）；平台内的 η 没有用一致性，是要换的部分；决定两层都要（离散节点 + 连续相位）；提出 v10.2 "共识相位"（相位头只用对齐/一致性损失训练，不接动作损失）；PI 接受造带冗余的训练示范（BPP 基线同数据重训）。**请你按 PI 的这个原则重新审方法，而不是只审上一任的实现**；是否实施 v10.2 由你在 7 ep 与 E_pooled 结果之后决定。

## 8. 交接后 1 小时内落地的结果（2026-10-18 02:30 PDT）
- **E_pooled 2 ep：clean 57.4（线 59.2，L2 61.2，−3.8）→ 按规则 v10.1 不取代 L2**；pause_long 55.4（比自己的 clean −2.0，节奏鲁棒）；speed_0.5 / P2 约 02:45 PDT 出。解读：按单条示范弧长定义的 η 在示范之间对不齐（(d) 只有 0.877，12% 的 chunk 偏 > 0.25），把平台内坐标的噪声带进了 RoPE，干净分掉 4 点。这恰恰支持 §17 的共识相位（跨示范一致的 φ），而不是原始弧长。E 只保留在真机线；η 简化扫描只作记录。
- **冗余生成器 pilot（1 任务 × 2 条 × 6 类）**：pause / hesitate / detour / speed / mixed 都能生成（成功/尝试 2/3、2/4、2/5、2/3、2/3；步数 1.2–2.5 倍；渲染 5132 帧 0 失败，世界视图 leak 0；eval 冒烟确认用了生成的 prompt）。**regrasp 8/8 失败**（卡在重新抓奶酪）→ 全量先去掉 regrasp。pause / mixed 示范的 Stage 0 K 与干净示范不一致（0.50 / 0.00）：搬运中途的停顿让世界静止，世界层把它当成一个新平台——这是"世界静止 ≠ 关键状态"的具体证据，也是 PI 原则（跨示范一致才算关键状态）的直接动机；对所有依赖世界层的模型影响相同。工具有一个未记录的依赖：第二子任务的抓取位姿要读原版任务文件（README 待补）。
- 全量生成（10 留出任务 × 5 类 × 10 条）已放行；训练任务的冗余示范（v10.2 需要）等你决定后再生成。
