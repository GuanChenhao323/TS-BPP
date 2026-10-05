# TS-BPP：研究动机、理论建模与完整算法实现规范

> **2026-09-30 会话更新：实验主线仅 LIBERO / LIBERO-Gen；“降低对训练任务多样性的依赖”是核心待验证假设。下文绘图实例保留为历史设计，不再执行。最新范围、资源约束和实现状态见 [当前执行入口](README.md)。**
>
> **2026-10-05 方法级修订：最终 W 主线不再把 frozen CLIP + 固定单调匹配产生的窗口对应当作 Locator/Verifier 的训练真值。该旧 W 仅保留为离线 diagnostic/baseline。正式方法新增 Learned Cross-Realization Progress Alignment（下文简称 CRPA）：从同一 exact task 的多条成功 behavior demonstrations 联合学习“跨实现稳定的任务进度”，再用其 stop-gradient 软后验产生 boundary / locator / effect 的弱监督。P-I/P-S simulator predicate 继续只作 privileged diagnostic/upper bound，不进入最终 W 推理。R1 checkpoint 已固定为最后一个 EMA checkpoint，不再由 TEST/VAL recovery 选 epoch。**

> 文档 ID：TSBPP-METHOD-20260930-v1.0  
> 配套文档：`TS_BPP_Experiment_Execution_Playbook.md`  
> 目标：交付给只有原生 BPP 仓库的执行 AI，解释研究问题、算法依据、每个模块、数据契约、梯度与实现步骤。  
> 当前状态：**研究实现规范，不是已验证的方法或实验报告。** 未在本次会话中训练模型、运行仿真或检查用户本地全部数据二进制内容。所有拟新增模块均需实际实现与测试。

---

## M0. 执行授权与不可违反的规则——开始前必须阅读

### M0.1 用户的硬性要求

1. **发现不明白、不确定、与代码不一致或证据不足的地方，禁止擅自决定。** 暂停受影响步骤，向用户提交问题、证据、可选处理及代价，等待确认；不受影响的只读核查可以继续。
2. **实验不理想，先在既定大方法内审计数据、实现、优化与评测。** 不得自行删除结构选择、效果核验、阶段定位，不得改成普通 BPP 后仍沿用 TS-BPP 名称，也不得擅自更换 decoder、监督口径、任务集、指标或测试分布。确需方法变更，先汇报讨论。
3. **禁止杜撰代码、接口、数据字段、论文结论、实验数值或运行记录。** 本文“NEW”类名和文件名是待实现契约，不是上游已有代码。禁止以存在于文档为由声称它已存在于仓库。
4. **先完整阅读 BPP 与 VGGT 的代码目录及相关调用链，再修改。** 直接可复用的实现优先复用；不能只看 README 或局部截图就重写同功能模块。
5. **不得以最小化功能替代完整研究目标。** 可以分阶段验证，但不得将只实现 a′、只做普通完成分类、只用 oracle 阶段、或不包含恢复控制的版本冒充完整方法。
6. 所有数据修改、补采与生成都写入新目录。禁止覆盖官方数据、清空缓存、修改 benchmark 定义、删除失败 episode 或 force-push 原仓库，除非获得对应授权。
7. **实测结果、源码事实、本文设计、待确认假设四者分开。** 静态阅读不能写成运行验证；下载清单不能写成检查过 HDF5/Zarr；无结果时不写“显著超过 SOTA”。

### M0.2 文档状态标记

| 标记 | 含义 | 执行规则 |
|---|---|---|
| `UPSTREAM` | 已定位到固定版本的原代码/文档事实 | 本地复核后优先复用 |
| `NEW-SPEC` | 本方案明确提出的新增实现契约 | 不冒充原生功能；实现、单元测试、用户审阅 |
| `DEFAULT` | 用于首次完整实现的工程默认值，并非最优结果 | 改动需记录；超出预先认可搜索范围需讨论 |
| `APPROVAL` | 改变科学设定、资源、输入或监督口径的待确认事项 | 未批准不执行依赖它的正式训练 |
| `UNVERIFIED` | 本次无法在本地运行或读取二进制验证的内容 | 必须实际核查，不能用推测补齐 |

### M0.3 本次审阅范围与真实性声明

本次已在线读取 BPP/VGGT 官方代码、配置、文档和核心数据流，核对 BPP 用户 PDF 第 3–8、16–24 页及架构表；重点审阅列表在 M1、M19。**未成功把整个 Git 仓库及全部依赖下载到本地逐文件运行；大型 LIBERO 生成脚本是重点函数/配置阅读，不声称其全部数千行及所有子模块都完成逐行审计。** 未下载数百 GB 发布数据检查每一个 episode。原用户要求的“完整本地阅读”因此仍是执行 AI 的开工门禁，不能因为有本文件就豁免。

本文件不承诺“所有问题已解决”。尤其是无人工事件标签的状态对应与完成监督仍为研究风险；处理方案、诊断路径和必须讨论的分叉均明确列出，而不是把风险藏在一个 encoder 框里。

### M0.4 必须先确认的决策表

| ID | 需要确认的事项 | 默认建议与禁止事项 |
|---|---|---|
| A01 | 本地 BPP commit、子模块 commit、数据路径/清单、GPU 和存储预算 | 先核对 M1；不能认为仓库 URL 等于不可变版本 |
| A02 | 原生 RGB 仿真输入与此前 RGB-D 设想的差异 | **建议主比较使用原生 RGB+proprio/action；深度另做批准后的同输入对照。** 不虚构深度、不 silently 新增传感器 |
| A03 | 训练阶段是否允许 simulator privileged state / generator phase 作为标签 | **已固定：最终主线为 learned weak-observation CRPA；P-I/P-S/O 只作单列 privileged diagnostic/upper bound，不进入最终 W 推理。** 禁止把 P 成绩改名为 W |
| A04 | LIBERO 保存的 obs/action/state 时间索引可能不同步 | 保持原 BPP 基线；先验证真实偏移，书面确认新方法侧时间适配，不能擅自整体移位 |
| A05 | 原生 checkpoint 常按 unseen-test rollout 指标选择 | **已固定：R0可忠实复现原规则；CVPR R1完整训练后只使用最后一个 EMA checkpoint，VAL/TEST/recovery success均不选 epoch。** |
| A06 | 本文具体容量、选择预算、标签置信门槛与正式搜索预算 | 初始值均是 DEFAULT，先用户审阅，再固定配置；不因显存不足私自减少核心模块 |

A02–A05 不妨碍只读核查、原生复现与接口测试；它们阻止的是含糊口径下的完整正式成绩声明。

---

## M1. 源码版本、目录与复用事实

### M1.1 固定仓库

- BPP：`https://github.com/real-stanford/behavior_prompting`
- 本次核查 `main` commit：`ec29e62dde999ac3423df7d99a773c1dd28b480e`，提交时间 2026-09-01。
- VGGT：`https://github.com/facebookresearch/vggt`
- 本次核查 `main` commit：`a288dd0f14786c93483e45524328726ab7b1b4ce`，提交时间 2026-05-19。
- 用户指的是上述 BPP 仓库，而不是 ICRT、OpenPI 的 LeRobot 转换版、另一个 diffusion-policy fork。
- 不因 VGGT README 提及新项目而自动迁移到 VGGT-Omega。

执行前保存：`git rev-parse HEAD`、`git status --short`、`git submodule status --recursive`、Python/CUDA/PyTorch/依赖版本、完整 resolved Hydra config。用户本地 HEAD 不一致时，先报告 diff，再决定是否 checkout；不可覆盖未提交修改。

### M1.2 路径约定

下文 `TN/` 是**文字缩写**：

```text
TN/ = behavior_prompting/train_network/
```

它不是 shell 中自动存在的变量。所有命令必须使用完整路径或正确工作目录。

### M1.3 最值得直接复用的原实现

| 上游路径 | 已确认的责任 | 新方案处理 |
|---|---|---|
| `TN/model/prompt/prompt_obs_encoder.py` | `PairPromptTransformerTokenizer`、`PairPromptObsEncoder`；动作 chunk 投影、prompt 缓存、当前 token 与检索 token 拼接 | 保留正常化/键组织/输出契约，新增结构化 tokenizer 与 b′，不把旧类原地改坏 |
| `TN/model/vision/transformer_obs_encoder.py` | timm 视觉 backbone、图像增强/归一化、各模态投影 | 复用同一视觉权重，新增明确 patch-token adapter，不重新训练完全不同感知网络冒充同 backbone |
| `TN/model/common/transformer_decoder_with_attention.py` | 带可读 attention 的 Transformer decoder；已有 `memory_mask` 通路 | 直接复用；将阶段偏置转换成合法 memory attention mask |
| `TN/model/diffusion/conditional_unet1d.py` | `ConditionalUnet1D`，时间嵌入与 FiLM CNN | 保留架构与参数化 |
| `TN/policy/diffusion_unet_policy.py` | `DiffusionUnetPolicy`，扩散采样、compute_loss、normalizer | 新子类/组合封装加辅助损失、历史与 action 有效掩码；保留基础去噪规则 |
| `TN/utils/prompt_util.py` | `PromptActionChunker`、prompt 拼接与 padding | 复用 chunk 时间逻辑，新增 index map，不自行猜 before/after |
| `TN/common/sampler.py` | `SequenceSampler`、按 task/episode 采样 | 增加辅助窗口与原始时间索引，不混淆任务、episode 与原始 HDF5 的 demo |
| `TN/workspace/train_policy_workspace.py` | `TrainPolicyWorkspace`、Accelerate/DDP、EMA、训练/评估/保存 | 复用基础设施，显式扩展同一 forward 的辅助 loss 返回与新参数分组 |
| `TN/dataset/draw_image_dataset.py` | Draw Zarr 数据与任务分组 | 原始数组不变，sidecar 添加标签 |
| `TN/dataset/libero_replay_image_dataset.py` | HDF5→Zarr 缓存、旋转与图像转换 | 保留原管线，sidecar 与原始索引独立保存 |
| `vggt/layers/block.py`、`attention.py`、`mlp.py`、`layer_scale.py` | Transformer 基本组件 | 审阅许可证后复用可兼容模块；使用不含 padding 的样本序列或显式合法 mask 适配 |
| `vggt/models/aggregator.py` | Frame/Global 交替 reshape 与块组织 | 借用组织模式，不直接把多模态动作送入其 RGB image API |

这些路径均应由执行 AI `git ls-files` 与源码打开确认。本文件新增的 `model/tsbpp/` 目录尚不在上游，见 M18。

### M1.4 不能忽略的原生契约

1. BPP 原动作 chunk 使用 `action_dim * action_chunk_n_actions` 展平后经 MLP 得到一个动作 token。新增动作子 token 是真实的 a′ 改动，不能只改名称。
2. b 输出不是只有一个 768 维向量：它将当前模态 tokens 与 lookup 后的 tokens 拼接并 flatten。按本次默认配置，Draw 条件维数为 `2 × 6 × 768 = 9216`；LIBERO 为 `2 × 10 × 768 = 15360`。运行时必须以实际 `output_shape()` 断言，不盲目硬编码。
3. LIBERO 默认 4 个 prompt attention sink tokens；Draw 配置不同。新 memory mask 需要保留相应 sinks。
4. 原 `DiffusionUnetPolicy.compute_loss` 明确不接受 batch 顶层 `valid_mask`；`predict_action` 对 obs 中 `past_action` 有拒绝断言。不能把新字段直接塞进去然后声称上游支持。
5. 原 workspace 根据 `accelerator.num_processes` 缩放学习率。多 GPU 时实际 LR 不等于 YAML 单值；不可二次缩放。
6. dataset action/obs normalizer 和提示 normalizer 必须成对使用。新历史动作不能二次归一化，也不能把已执行 action 当成当前监督 target。
7. 图像 patch 输出不能仅靠把 `feature_aggregation` 设为 `None` 自动加入旧 tokenizer：不同模态 token 数不一致，会触发旧堆叠假设。必须实现 adapter 并测试 shape。
8. 原 rollout 不一定从 checkpoint 读取完整配置；官方文档要求传入训练时的配置修改。新模型恢复必须同时恢复配置与权重。

---

## M2. 研究背景、缺口与论证边界

### M2.1 BPP 已经做了什么

BPP 通过单条完整示范条件化闭环控制。它把 observation/proprio 降频，完整保留动作序列，进行 chunk attention pooling；当前观测历史检索 prompt，再用 CNN-FiLM diffusion 生成动作。训练 prompt 与 query 来自同任务的不同示范，不要求人工时空对应。[P1 §3.3, B01–B04]

因此不能写成：BPP 只会轨迹复制、只看当前单帧、按绝对时间推进、从未见过纠正数据。论文 Figure 5 展示扰动下的提示跟踪；Laundry 使用约 1000 条纠正示范。我们要验证的是显式结构与效果证据是否比它的隐式检索更可靠，而不是把“缺少模块”当作已证实失败原因。[P1 Fig.5, Appendix A]

### M2.2 两个固定目标

**目标 S：必要示范证据与可替换实现的功能分离。** 换一条同任务成功示范的非必要路径，不应错误改变当前任务条件；目标对象、任务效果、必要过程与顺序不能被删掉。

**目标 R：效果驱动的正确提示定位与局部恢复。** 抓空时不因为闭爪/抬升动作已经发生而读到放置提示；保持尚未完成的要求，用当前失败后的物理状态生成纠正动作。

二者统一为：

> **偏离示范动作，不一定偏离任务；动作接近示范，也不一定完成任务。**

结构要求相同，物理状态和执行路线可以不同；实际效果错误时，完成判断必须改变。

### M2.3 不是以“新模块数量”讲创新

- Chunk/Global attention 提供上下文交互能力，不自动识别关键任务。
- 可学习 gate 提供可检验的证据选择，不保证因果独立。
- completion BCE 是常规监督，不是创新本身。
- 新颖性候选是：**同一任务的多条成功 behavior demonstrations 不是用来定义人工阶段，而是用来学习一个跨 realization 稳定的 task-progress space；单条测试 prompt 再被编码成可执行、可核验的有序 requirement 结构。实际执行是否推进，由 requirement-conditioned effect evidence 决定。**
- 需要打败相同数据、感知与纠正经验的 BPP＋普通辅助头。不能把更多参数、深度、历史或数据的收益误归因于结构。

---

## M3. 理论建模：能够论证什么，不能论证什么

### M3.1 输入与策略


行为提示是完整示范，写作
\[
D=\{o_\tau,q_\tau,a_\tau\}_{\tau=0}^{T_D-1}.
\]
其中视觉模态由选定 benchmark 的实际输入定义，不假设所有数据都有 depth。当前可用历史为
\[
H_t=(o_{\le t},q_{\le t},a^{exec}_{<t},\ell_{t-1})_{\text{bounded history}}.
\]

本方案：
\[
\mathcal S_D=F_\theta(D),\qquad
h_t=L_\eta(H_t,\mathcal S_D,b_t),\qquad
A_t\sim\pi_\omega(\cdot\mid E_{cur}(H_t),h_t).
\]
`A_t` 是未来 16 步动作预测（原生默认），`a_t` 是单步动作；执行前 12 步后再观察（默认）。扩散迭代变量写作 `k_diff`，任务交互数量写作 `J`，两者禁止都写 K 后混淆。

### M3.2 状态、交互与 residual

\[
\mathcal S_D=[s_0,g_0,s_1,g_1,\ldots,g_{J-1},s_J].
\]

- `s_i` 是该 prompt 内一个任务状态的观测证据 prototype，可包含核验进度需要的状态信息。
- `g_i` 是连接两个状态的预期 action–effect 交互与必要过程，使用有序 tokens。
- 节点不等于某一个原始 chunk；多个 chunks 可形成一个交互，一个 chunk 可跨边界。
- **不单独输出 residual latent。** 未被保留的示范证据不直接约束动作；当前场景和条件动作分布选择具体 realization。未保留信息不全部等于“因果冗余”，可能是冗余观测或可替换动作细节。

任务状态抽象与完整控制状态不同。手在左/右可能不改变 remaining task，却改变当前动作，因此该信息只应在提示分支中被选择性弱化，不能从当前观测分支删除。

### M3.3 功能不变性与任务辨识性

设两条示范具有相同要求、可替换实现，记为 `D1 ~task D2`，这是由数据与任务约束支持的关系，不是从端点相等自动推出。

希望：
\[
\pi(A\mid H,\mathcal S_{D_1})\approx\pi(A\mid H,\mathcal S_{D_2}).
\]
对于同一当前状态、真正不同的目标/必要过程，则不要求两分布一致。在当前动作尚未分歧的时刻，也不强迫输出不同动作。

同终点不代表同任务。绘制顺序、插入约束、明确要求的操作顺序需要保留。只有起终点相近，不能无条件交换 transition；还要核对对象角色、过程要求及当前执行可行性。

### M3.4 证据选择的充分性—压缩权衡

令门控变量 `z` 选择 prompt 局部证据。概念目标：
\[
\min \mathbb E[\mathcal L_{act}+\lambda_m\mathcal L_{match}+\lambda_s\mathcal L_{state}]
+\lambda_z\mathbb E[\|z\|_0].
\]
意义是：尽量少传递示范证据，但保留下来的信息要同时支持动作、定位、完成核验。它不是“最少关键动作数”的证明，也不是绝对因果必要性。

`global output = structure`、`local output = residual` 均不成立。Global/Chunk 只是交互范围。局部短促接触可能关键，长距离平滑绕行可能可替换。

### M3.5 为什么执行与核验需要共同表示

同一个 prompt 交互 `g_i` 是期望，实际窗口 `e_t=C(H_{τ:t})` 是证据：
\[
u_{t,i}=V(g_i,e_t).
\]
固定 `g_i`，左/右成功均应被认可，抓空不能被认可；固定实际 `e_t`，换成不兼容的对象/目标要求则应不匹配。这阻止两个捷径：根据运动外观认成功；完全不读 prompt 的通用成功检测。

其梯度机制是普通可学习比较：BCE 对 logit `l` 的导数为 `sigmoid(l)-y`，梯度通过 Verifier 回到 ChangeEncoder 和 prompt g 编码器。不存在必须人工提供的“正确变化向量 e_GT”。但必须有可信的匹配标签 y。

### M3.6 三个重要的不可能性/非保证边界

1. **仅成功、无反例时无法证明绝对必要性。** 数据中稳定出现的习惯可能被保留。论文只能先讲数据支持的结构；因果干预问题保留待后续用户讨论。
2. **latent 纯净不由功能损失保证。** `g=[task,unused path bit]`，decoder 忽略后半部分仍可最小化任务损失。因此 explicit gate、信息路径检查及行为反事实评测不可省，且不能声称互信息为零。
3. **同图像/历史无法区分的物理状态不可凭网络恢复。** 遮挡时保留 unknown；失败不等于低分，低分也可能是尚未执行或证据不足。

### M3.7 L_inv 的准确地位

固定 query、同一个噪声动作及目标 y，对不同兼容 prompt 的预测 f_p：
\[
\mathbb E_p\|f_p-y\|^2=\|\bar f-y\|^2+\mathbb E_p\|f_p-\bar f\|^2.
\]
而
\[
\mathbb E_{p,p'}\|f_p-f_{p'}\|^2=2\mathbb E_p\|f_p-\bar f\|^2.
\]
故原跨示范 MSE 已含条件波动惩罚；显式 L_inv 是有限样本训练的加强项，不能单独成为主要创新或解耦证明。

### M3.8 可验证的贡献，不提前承诺成绩

H1：选择后的 prompt 在不损害必要过程的条件下，对无关 realization 更稳定。
H2：同一个 g 支持的效果核验比普通完成头更能泛化到新 prompt。
H3：效果证据驱动的检索减少错误推进和恢复后误读提示，并转化为实际控制成功。
H4：增益超过同输入、同容量、同纠正数据的强基线，而非仅来自额外资源。

### M3.9 Learned Cross-Realization Progress Alignment（CRPA）

> **方法决策记录 — 2026-10-05：** 用户已批准将最终 W 从“冻结 generic CLIP/DTW 生成固定伪阶段/效果标签”改为 **learned Cross-Realization Progress Alignment (W-CRPA)**。旧 W-static 保留为诊断和弱监督 baseline；P-I/P-S 保留为 privileged diagnostic/upper bound。此修改直接属于最终方法，不允许后续执行 AI 因结果不佳自行退回 P 或固定伪标签。

最终 W 不再先用一个冻结外部描述子生成“阶段真值”。对同一 exact task 的独立成功示范
\[
D^a,D^b,D^c\sim \mathcal D_{\text{same-task-success}},
\]
学习进度编码器
\[
z_j^a=P_\rho(X^{a,\text{state}}_j),\qquad \|z_j^a\|_2=1.
\]

这里 `X_state` 只含**观测/本体的内容 token**，禁止含：

- prompt chunk 的绝对/归一化序号；
- source timestamp / episode progress fraction；
- task ID / stage ID；
- action token 本身；
- simulator predicate / reward / done。

chunk 内相机/模态标识与 horizon 内局部顺序允许保留；这些不能直接告诉网络“当前是整条任务的第几成”。这样若学到跨 demo 对应，至少必须依赖实际状态/效果证据，而不能读 normalized time 作弊。

对两条成功示范定义可丢弃的 soft monotone alignment：
\[
M^{ab}=\operatorname{SoftMonoAlign}(Z^a,Z^b).
\]

pair-HMM 的 match emission **不能直接使用 raw cosine/temperature 加固定 drop penalty**。这样即使两个序列内容完全常量或无关，只要 cosine 不低，monotone DP 也会被迫走近对角 match，等价于偷偷使用“相对时间顺序”制造对应。最终默认先计算
\[
S_{ij}=\frac{\langle z_i^a,z_j^b\rangle}{\tau_p},
\]
再使用双向 distinctiveness：
\[
e_{ij}^{match}
=
\log\operatorname{softmax}_j S_{ij}
+
\log\operatorname{softmax}_i S_{ij}.
\]
只有一个 chunk 同时是对方行、列中相对突出的候选时，match emission 才高。raw_cosine 仅保留为显式负控/消融，不属于最终默认。drop-left/drop-right 仍有显式有限分数，因此无稳定对应时允许保持 unmatched。

它是一个 pair-HMM / soft monotone DP 后验，不要求两个 realization 等长，也不要求每个 chunk 都配对。匹配路径保持顺序，drop 用于速度差、额外接近动作和 realization-specific 片段。**被 drop 不等于“因果冗余”**；它只表示该片段没有获得跨实现稳定对应。

CRPA 自身由四类信号训练：

1. **alignment-weighted contrastive consistency**：匹配后验定义跨 demo 正样本，远离其它候选；
2. **cycle/transitivity consistency**：`a→b→c` 与 `a→c` 的进度对应应一致，避免任意局部配对；
3. **match-mass / terminal anchoring**：防止 all-drop，并让同任务成功终态在 progress space 中可对应；不强迫不同初始配置的起点完全相同；
4. **state-content anchor**：由 progress embedding 通过一个小 MLP 重建**detach 的、position-free state-content summary**。它不提供时间/阶段标签，只用于阻止“所有 progress embedding 完全相同”成为无梯度的退化驻点。target 只来自同一批已经编码的视觉/本体内容，不运行第二个视觉模型。

记为
\[
\mathcal L_{\mathrm{prog}}
=\lambda_{\mathrm{nce}}\mathcal L_{\mathrm{prog\text{-}nce}}
+\lambda_{\mathrm{cyc}}\mathcal L_{\mathrm{prog\text{-}cyc}}
+\lambda_{\mathrm{mass}}\mathcal L_{\mathrm{prog\text{-}mass}}
+\lambda_{\mathrm{term}}\mathcal L_{\mathrm{prog\text{-}term}}
+\lambda_{\mathrm{anchor}}\mathcal L_{\mathrm{content\text{-}anchor}}.
\]

CRPA 后验生成 W soft target 时必须 `stop_gradient`。Locator/Verifier 不能反过来把 CRPA 伪标签改到更容易拟合自己的方向。CRPA 参数只由其自身跨 realization objective、共享视觉梯度以及经审阅的结构一致性损失更新。

这提供的是**数据支持的 task-progress abstraction**，不是因果必要性的数学证明。最终“关键/冗余”主张仍由 same-task different-realization 的行为反事实和 selector ablation 验证。

### M3.10 W-CRPA 两项实现语义修正（2026-10-05）

这两项属于已批准 W-CRPA 方法的实现语义，不是额外的特权监督或新任务输入。

**(1) Prompt / query / reference 统一 native state-token space。**

ProgressStateEncoder 比较的三类状态必须来自同一个 BPP observation token space。Prompt progress 每个 chunk 只使用同一次视觉前向中的每相机 CLS token，以及 BPP 原生 low-dimensional projection；不使用 4×4 region token、TS-specific modality/camera embedding、结构专用 proprio MLP、action token、chunk ordinal 或 source time。Query 的 BPP current horizon=2 只取最新真实帧的 modality tokens作为 progress state；causal reference 本身是一帧。正常 structure 分支仍完整保留 spatial region、action 和 ordinal 信息。

因此：

```text
normal prompt structure view = regions + proprio_TS + actions + chunk ordinal
CRPA prompt state view       = native camera CLS + native lowdim projection
CRPA current state view      = latest native camera CLS + native lowdim projection
CRPA reference state view    = one causal native observation in the same space
```

否则 current→prompt progress posterior 可能主要反映两个编码域之间的差异，而不是 task progress。

**(2) Boundary target 必须是 shared progress change，而不是 shared correspondence。**

Pair-HMM 对左侧相邻 chunk `j -> j+1` 计算两个端点同时被匹配的精确联合后验，并允许右侧两个端点之间 drop 任意数量 realization-specific chunks：

\[
P^{ab}_{j,k,\ell}
=
P\!\left[(j,k)\in\pi,(j+1,\ell)\in\pi,\ell>k\mid D^a,D^b\right].
\]

这样不同速度不会被错误限定成 `k -> k+1`。但存在对应关系本身仍不是 boundary。令归一化 progress state 的变化幅度为

\[
d^a_j=\frac12\|\bar z^a_{j+1}-\bar z^a_j\|_2,
\qquad
d^b_{k,\ell}=\frac12\|\bar z^b_{\ell}-\bar z^b_k\|_2,
\]

则 boundary 的 soft shared-change target 为

\[
a_j^{ab}
=
\sum_{k<\ell}P^{ab}_{j,k,\ell}\sqrt{d^a_jd^b_{k,\ell}}.
\]

联合端点匹配概率 `sum_{k<l} P` 单独作为该 target 的 confidence/weight。这样一段轨迹即使能被完整顺序对齐，只要 progress state 几乎没有变化，就不会被监督成一串人工 boundary。只有“跨 realization 对应可信 + 两边均发生 state change”的区间才产生强 boundary evidence。该 soft target 对 boundary head stop-gradient。


---

## M4. 原生数据与张量契约

### M4.1 两个 benchmark 不共用虚构的动作空间

| 项目 | DrawAnything-Sim 原配置 | LIBERO / LIBERO-Gen 原配置 |
|---|---|---|
| 控制频率 | 10 Hz | 20 Hz |
| 原始动作 | `[x,y,pen_down]`，3 维，位置目标 | 7 维 pos3+axis-angle3+gripper |
| 策略动作 | 3 维 | 10 维 pos3+rot6d6+gripper |
| 原当前历史 | 2 步 | 2 步 |
| 视觉 | `image`，224×224 RGB | `agentview_rgb`,`eye_in_hand_rgb`，224×224 RGB |
| 低维 | `agent_pos`2，`pen_down`1 | `ee_pos`3，`ee_ori`6，`gripper_states`2 |
| prompt 动作 chunk | 10 步 | 20 步 |
| 动作预测/执行 | 16 / 12 | 16 / 12 |
| 默认 CNN 条件维数 | 9216 | 15360 |
| depth | 原生无此输入 | 默认 `camera_depths=False`；不能假设发布包有 |

“通用”指每个兼容 domain 内跨任务共享参数、测试新任务不微调。不宣称一个未设计动作适配的单模型能同时直接输出 2D 绘图与 6DoF 操作。

### M4.2 统一变量（2026-10-05 CRPA / 单 query 修订）

    B        query batch size
    Bp       独立 actor prompt 数，原 BPP task-batch 通常为1
    Np       某条 prompt 的有效 chunk 数
    d        768（DEFAULT，匹配原 BPP）
    Dp       CRPA progress embedding dim，DEFAULT 256
    Ca       prompt 内每 chunk 动作数：Draw10 / LIBERO20
    Da       策略动作维数：3 / 10
    Nc       native current tokens：Draw6 / LIBERO10
    J        该 prompt 预测交互段数，变长
    Kg       每 g 的有序 token 数：8（DEFAULT，容量不是定理）
    Nm       结构 memory 长度 = (J+1)+J*Kg+可选原生sink数
    H_low    低维/已执行动作历史采样数，DEFAULT 8；不是8份额外RGB
    R_ref    effect比较用真实过去参考观测，DEFAULT每query最多1个
    U_actor  正式训练中每条query的diffusion actor预测次数，固定1
    U_seq    可选连续runtime诊断长度；不得把actor loss重复U_seq次冒充必要训练
    P_prog   同 exact task 的成功prompt数：2条启用pair CRPA，3条启用cycle

正式 R1 的训练组织原则是：

\[
\boxed{\text{one BPP-style actor query}
+
\text{sparse causal evidence}
+
\text{cross-realization prompt progress branch}}
\]

CRPA 增加的是同 task 的 prompt 表示计算，不是把每条 query 展开成多个完整视觉历史和多个 diffusion actor forward。当前观测仍使用原 BPP horizon=2。长历史若需要，优先保存低维/已执行动作摘要；额外 RGB 仅限 comparison reference / 经审阅的稀疏证据，不回到曾导致训练慢一个数量级的 U×H dense visual unroll。

### M4.3 训练 batch 与 provenance 契约

最终 W 不再需要离线固定的 state_target / match_target / boundary_target 作为主监督。CRPA target 在训练图中由同 task 成功 prompts 实时产生；sidecar 负责来源、时间、独立性与有效动作，而不是提供 GT stage。

    batch = {
        "obs": current_obs_horizon2,
        "action": FloatTensor[B,16,Da],

        "prompt": actor_prompt_Da,
        "paired_prompt": success_prompt_Db,
        "third_prompt": success_prompt_Dc_or_none,

        "query_uids": list[str],
        "prompt_uid": str,
        "paired_prompt_uid": str,
        "third_prompt_uid": str | None,

        "tsbpp": {
            "comparison_reference": ...,
            "history_lowdim": ...,
            "history_valid": ...,
            "history_offsets": ...,
            "observation_index": LongTensor[B],
            "action_index": LongTensor[B],
            "action_valid": BoolTensor[B,16],
            "query_valid": BoolTensor[B],
            "source_group_id": list[str],
            "independence_evidence_id": list[str],
            "manual_reset_mask": ...,
            "valid_imitation_action": ...,
            "visible_evidence_mask": ...,
        },

        "privileged_supervision": None | {...},
    }

约束：

1. prompt / paired_prompt / third_prompt 必须是同 exact task、不同原始成功 realization；仅路径名不同、同轨迹复制、同一 source fingerprint 的 view 不算独立。
2. Recovery episode 是 query-only，不能进入三条成功 prompt pool。
3. comparison_reference 必须是真实已经发生的同一 query episode 观测；不能由正确 stage 挑选。
4. W-CRPA 模式下固定 P/W target sidecar 禁止进入 compute_loss；P diagnostic 使用独立 provider 和独立实验名。
5. tsbpp provenance 不进入 native obs encoder 的普通 key 遍历；只有显式模块读取其允许字段。
6. 所有图像只在真实需要的 prompt/current/reference 集合上编码一次，并按已批准增强共享规则去重；禁止跨 optimizer step 缓存可训练 backbone feature。

### M4.4 标签与输入隔离

训练可有 simulator state、对象 ID、phase、完成检查等**sidecar 标签/评估证据**；部署输入白名单只能为 RGB(/批准的depth)、proprio、已执行动作、相对时间、prompt 与模型自身历史。

任何下列字段进入模型推理都属于泄漏：任务标准答案字符串、query未来帧、未来动作、真实当前stage索引、sim predicate truth、恢复开始标记、干预发生时刻、评估目标图（原配置 ignore 时）。为它们写自动泄漏测试，不能仅口头保证。

---

## M5. a′ 模块一：多模态局部 token 化与 VGGT-inspired 编码

### M5.1 为什么必须在最终 pooling 前改变交互

原独立 pooling 得到一个 p_j 后，视觉、本体和整段动作已经压缩；再加 global encoder 不一定能恢复丢失的局部时序。我们保留 chunk 内多个 tokens，先解释片段在整条任务中的作用，再决定什么传给后续网络。

### M5.2 具体局部 token 化（NEW-SPEC）

每个 chunk：

1. 复用 BPP 的 timm CLIP ViT 视觉模型、crop/resize/颜色增强与 normalization。分别从真实存在的 camera key 取得 patch features。
2. 当前控制通路继续用原 CLS 输出；a′ 的提示通路由新 adapter 取得 patch grid。**共享 backbone 参数，不共享可变历史状态。**
3. DEFAULT 使用 4×4 的空间区域聚合（16 tokens/相机）加 1 个 CLS。16 是容量默认，不是只允许最低分辨率的功能裁剪；必须配 7×7/原 patch grid 容量消融。若小接触/细线信息不足，先报告证据，再按批准的配置升容量，不能换任务避开问题。
4. 每个有效 action step 经过 `Linear(Da,256)→GELU→Linear(256,768)`，得到 Ca 个动作 tokens；不将整段 action 展平成唯一 token。
5. 每个 proprio key 使用独立两层 MLP `dim→256→768`。维度和 key 顺序来自真实 shape_meta，不手写混用。
6. 正常 structure 路径加入：模态 embedding、相机 embedding、chunk 序号 encoding、chunk 内动作相对序号 encoding。**CRPA 的 progress view 例外：只保留视觉/本体内容及模态/相机标识，不含 action token、chunk 序号、source timestamp。** 两条 view 必须来自同一次视觉/本体前向，不能复制第二个 backbone。episode 坐标平移/旋转不能破坏 goal 关系；默认不做未经验证的 SE(3) 数据增强。

每 chunk 的 token 数 DEFAULT：Draw 为 `17 visual +2 proprio +10 action=29`；LIBERO 为 `34 visual +3 proprio +20 action=57`。如实际相机/shape_meta不同，运行前重新打印 shape，不将这里的值当隐藏常数。

输入/输出：

```text
X_local[j]: [Pj,768]，j=0...Np-1
valid_action[j]: [Ca]
local_payload[j]: [Pj,768]
```

时间位置必须对应实际 chunk 开始与动作区间；不是“第 j 个 chunk = 第 j 个子任务”。最后不足 Ca 的动作按原 native 规则处理有效 mask。原 `pad_end_prompt_actions=no` 可能丢失尾部动作：新增结构的终止状态需要独立读取实际 prompt 末端观测，并标明 `terminal_obs`，不能伪造补零动作来表示完成。

### M5.3 两条计算路径，避免假筛选

**Payload path：**局部 tokens 先经过两层 chunk 内 Transformer（DEFAULT d768、8 heads、FFN3072、pre-LN、GELU），不混入其他 chunk 的内容。该路径保留局部动作/视觉细节，作为后续被选择的真实值。

**Selector-context path：**复制/引用局部特征，通过 3 组 Chunk→Global 交替块（总 6 个新 Block，DEFAULT）得到上下文特征，只用于 gate 与 boundary 预测。

```text
局部 tokens X ── local blocks ── L_j ────────────────┐
                            │                     │ 被选择的值
                            ▼                     │
                   Chunk ↔ Global ×3              │
                            │                     │
                       gate/boundary               │
                            └── z_j ──────────────┤
                                                  ▼
                                        Select(z_j, L_j)
```

**不允许**把 selector-context 的完整 global embedding另开旁路交给 g/action decoder，否则删去某 token 时，其信息已可能写进所有保留 token。

这仍不是信息论独立性证明：门控模式本身可泄漏任务或路径，视觉 backbone 的单帧 patches也已相互交互。需通过输入替换与门控控制实验验证实际依赖，不能用热图证明因果。

### M5.4 VGGT 如何真正复用

VGGT 原 `Aggregator` 默认 24 个 frame blocks＋24 个 global blocks、d1024、16 heads、2D RoPE，输入是图像。我们不直接实例化完整 `VGGT` 再塞 action tokens。

复用 `vggt.layers.block.Block` 及其 attention/MLP/LayerScale 组件，创建自己的 `AlternatingChunkGlobalEncoder` wrapper：

- chunk 路径逐 chunk reshape 为 `[1,Pj,d]`；global 路径将该 prompt 有效 tokens 合并为 `[1,sum(Pj),d]`。
- chunk 内使用动作/空间/模态位置，global 仍保留 chunk 顺序，不采用图像集合无序假设。
- 不启用 VGGT 的 camera token、reference-frame 特例、几何头、DPT/TrackHead、相机监督、2D RoPE 对动作时间的硬套用。
- 原 VGGT `Attention.forward(x,pos=None)` 没有任意 padding mask 接口，`MemEffAttention` 的 xFormers 路径也不能假定可用。**DEFAULT 逐独立 prompt 的无 padding 序列运行，输出后再 pad。** 原 BPP task-batch 通常一条 prompt，可缓存重复共享。若要 fused 多 prompt padding，新增 mask 适配必须与逐样本输出对齐测试通过。
- 使用原 Block 的 checkpoint 支持降低显存可以，但不能悄悄删 global 层或截断长 prompt。
- 不装载 VGGT 几何权重冒充已预训练的机器人模型；BPP 视觉 backbone 的既有预训练事实独立记录。
- 文件头许可与仓库 LICENSE 一并保留，确认代码复用条件；本文件不替代许可证审查。

### M5.5 复杂度与缓存

global token 数 `N=sum Pj`，密集 attention二次复杂度。以 LIBERO57tokens×100chunks 为例，N=5700，不应在 CPU 或小显存上盲目跑。记录 N、每层峰值显存、前向时间；用 SDPA、checkpoint、同任务 prompt 去重和有效序列分桶优化，不改变信息内容。

如果官方最长序列配置下无法执行，触发 A06。允许的方案应先比较分桶/重计算/分布式与有证据的局部token预算，不得自动截断末尾任务或把高分辨率绘图改成终点任务。

### M5.6 CRPA 的 anti-shortcut 内容分支

`LocalPromptTokenizer` 需额外暴露 `progress_chunks`，与正常 `chunks` 同源但用途不同：

```text
normal chunks:
  vision/proprio/action + modality/camera + local action order + chunk ordinal
  → 供 a′ structure / selector / actor

progress_chunks:
  vision/proprio content + modality/camera
  → 不含 action token、不含 chunk ordinal、不含 source time
  → 只供 CRPA progress encoder
```

视觉和本体值必须复用同一次 native backbone / MLP 计算，禁止为了 CRPA 再跑第二套视觉 backbone。`progress_chunks` 只删除会泄露 episode progress 的附加编码，不更改原图像增强、归一化或感知权重。

`ProgressStateEncoder` DEFAULT：

```text
每个 progress chunk [Pi,d]
  → LN
  → learned query cross-attention pooling, 4 heads
  → residual MLP d→d→Dp
  → L2 normalize
Dp = 256
```

同一个 projector 也读取 native current observation tokens 产生 `z_t^cur`。当前 horizon 内的位置编码可以保留，因为它只描述最近2帧的局部顺序；不得给它完整 episode 的 elapsed-time / normalized-progress。

`SoftMonotoneAligner` 输入两个 `[Na,Dp]`、`[Nb,Dp]`，匹配分数为 cosine/temperature，另有显式 drop score。用 forward-backward 计算每个 match edge 的后验 `M_ab[i,j]`，而不是先 argmax 再把离散路径当标签。输出必须保存：

```text
match_posterior [Na,Nb]
left_drop_posterior [Na]
right_drop_posterior [Nb]
log_partition
row/column match mass
```

所有概率均是 learned alignment posterior，不是物理成功概率。

### M5.7 从 CRPA 到 prompt requirement 的连接

CRPA 不替代 a′ 的 selector / predicted boundary / s-g 结构，而是给它提供**跨 realization 的学习约束**。

结构编码器必须记录每个预测 `s_i / g_i` 实际读取了哪些 source chunks，形成：

```text
state_chunk_support      [J+1,Np]
transition_chunk_support [J,Np]
```

这两个矩阵来自模型自己的预测窗口与真实 token/chunk source map；不能由 W/P 标签直接指定。

跨 demo progress posterior `M_ab` 可诱导：

\[
C_s^{ab}=R_s^a M^{ab}(R_s^b)^\top,
\qquad
C_g^{ab}=R_g^a M^{ab}(R_g^b)^\top.
\]

对高质量 mass 使用 stop-gradient `C_s/C_g` 约束两条 prompt 的 requirement 表示一致；没有稳定对应的 state/transition 保持 unknown，不强行一对一。

这使“跨 realization 稳定”真正约束到最终供 Locator、Verifier 和 actor 使用的 `s/g`，而不只是一个旁路 progress head。

---

## M6. a′ 模块二：显式证据选择、边界与 s/g 聚合

### M6.1 Context-conditioned gate

每个局部 token 组产生 log-alpha：

```text
selector-context token h → LayerNorm → Linear(768,256) → GELU → Linear(256,1)
```

DEFAULT 使用 hard-concrete 风格连续门控（NEW 实现；公式参考 L0 正则化论文，不声称 BPP/VGGT 已有 gate）：
\[
v=\sigma((\log u-\log(1-u)+\log\alpha)/\tau),\quad u\sim U(0,1),
\]
\[
z=\operatorname{clip}_{[0,1]}(v(\zeta-\gamma)+\gamma),
\]
\[
P(z>0)=\sigma\left(\log\alpha-\tau\log(-\gamma/\zeta)\right).
\]
DEFAULT `tau=2/3, gamma=-0.1,zeta=1.1`，具体与实现单元测试一致。推理使用确定性 gate值；不使用随机采样导致同一prompt每步结构抖动。推理编码一次缓存。

门控作用于 token 的 value及聚合log权重；padding是真无效，不等于低gate。若推理所有候选为零，输出明确 null/unknown并记录，而不是暗中把全部tokens接回去假装selection成功。通过最小覆盖约束降低此类退化，见 M11。

### M6.2 Gate 的粒度和解释

视觉区域、动作步/短动作组、本体组使用独立门控。保留一帧不等于保留其中所有动作。门控分数只能解释“模型在当前监督下保留了什么”，不能直接标成物理 necessary。

保留预算按模态/有效长度归一化，避免让长动作段把稀少但必要的观测挤掉。state窗口的最小证据保留与transition的细粒度信息预算分开报告。

### M6.3 边界 head 与 W-CRPA interval supervision

边界 head 仍在 prompt 的真实 action 时间轴上预测：

    boundary feature[t] [768]
       → LN → Linear(768,256) → GELU → Linear(256,1)
    output boundary_logits [Tp]

但最终 W 不再要求 frozen descriptor 给出一个“正确20Hz边界帧”。CRPA 对两条成功 realization 的相邻 progress chunk 产生 shared-transition support。因为另一条 realization 可能在两个对应状态之间多出被 drop 的片段，不能只接受严格的 k→k+1；默认使用：

\[
a_j^{ab}
=
\sum_{k<\ell}
M^{ab}_{j,k}M^{ab}_{j+1,\ell}.
\]

也就是当前 prompt 的 j→j+1 只要求在另一条 realization 中对应到**严格向前**的两个状态，中间允许存在额外 chunk。另一个方向对称计算。

同时定义该 transition 的可监督权重：

\[
w_j^{bdry}
=
\min\left(
\sum_kM_{j,k},
\sum_kM_{j+1,k}
\right).
\]

如果两端没有可靠 match mass，CRPA 只是“不知道是否对应”，**不是 boundary=0 的负证据**，因此该 interval 的 W boundary weight 为0。

shared-transition 只说明“在 prompt chunk j→j+1 的真实动作区间内存在跨 realization 稳定的 progress change”，不声称事件精确发生在某一帧。因此实现使用 interval noisy-OR：

\[
P(B_j=1)
=
1-
\prod_{t\in I_j}
(1-\sigma(l_t^{bdry})),
\]

再与 stop-gradient shared-transition score 做 soft BCE。I_j 必须来自真实 source action indices，不从 normalized chunk index 构造。

三条 realization 时，可对 ab/ac/bc 的 shared-transition support 做一致性聚合；不同 pair 明显冲突则该区间降低权重或保持 unknown，不能平均后制造伪确定事件。

前后端点由真实 prompt 起止定义；内部边界由模型预测。forward 中永远使用预测 boundary，不以 CRPA/P label 插入节点。离散 peak extraction 仍不会接收 actor loss 对“边界位置”的直接梯度；boundary head 主要由 L_boundary^W（或单列 P diagnostic）更新，共享表示还可由 L_prog/L_req/L_act 更新。

P-I/P-S 诊断允许把真实 predicate event interval作为另一个 target来源，但必须记为 L_boundary^P，不能与 W target 混成“自动兜底”。


### M6.4 状态 s_i 聚合

每个边界取前后有限状态证据窗口，区分pre/post，不把整个未来交互塞进当前节点。使用 learned state-query 对被选的视觉/proprio局部 tokens 做一层 cross-attention，再 LN/FFN输出：

```text
state_tokens: [Bp, J+1, 768]
state_valid: [Bp, J+1]
state_source_windows: 整数起止索引，仅用于对齐/可视化，不是在线阶段真值
```

s_i 可以使用完整prompt上下文进行节点身份解释，但被送出的观测值来自选择后的窗口。它代表任务相关状态证据，不要求robot左/右位置相同。

### M6.5 transition g_i 聚合

用 `Kg=8` 个有顺序 learned queries，对两边界间被选的动作/视觉/本体 tokens 做两层 cross-attention+FFN，d768、heads8、FFN3072。Query加相对顺序编码；Keys保留段内相对时间和模态。

可加宽松的相对位置偏置而不是强制1query=等长1/8时间。具体 DEFAULT 先只保留relative position embedding，避免固定速度假设。

```text
transition_tokens: [Bp,J,Kg,768]
transition_valid: [Bp,J]
structure_memory:
  interleave s_i and g_i banks → [Bp,Nm,768]
token_type: state / transition / sink / padding
token_transition_id: -1 for state/sink, i for g_i
memory_key_padding_mask: [Bp,Nm], True means invalid for native MHA
```

不在g中直接加入固定训练 task ID；物体角色和目标关系应从示范证据中获得。不同task共享同一交互时可有相容g，不能把所有跨task样本强制拉远。

### M6.6 连续绘图与可变容量

Draw 的一条复杂Bezier/自交图形可能需要持续读取细节。若通过8token无法保持所需图形，不能把绘图failure称为“可选style”。应检查分段频率、保留预算和现有maxprompt长度，按批准范围扩展。

只用pen_down上升/下降当语义边界不足：多段连接笔画可能没有抬笔，插入过程中也可能无gripper切换。gen内部part索引可作oracle诊断，不自动成为主模型需要预测的语义真值。

---

## M7. b′ 的观测编码与 Change Encoder

### M7.1 b′ 用什么，不用什么

用：原生当前观测通路＋短因果时序窗口＋模型自身的任务状态记录。
不用：Gaussian map、未来query帧、真实task phase、sim物体状态、外部重试标记作为在线输入。

视觉backbone与a′复用权重，输出可缓存但训练时不能detach掉需要训练的分支。prototype/观测缓存的key包含模型版本与prompt UID，不能将上一步旧权重特征混入当前loss且不记录。

### M7.2 辅助历史的具体组织：稀疏视觉，低维长历史

2026-10-05 已批准的计算组织不再是每个时间点 H=8 份额外 RGB。

在线/正式训练每个 actor query 使用：

    current observation:
      原 BPP horizon=2 RGB + proprio

    comparison reference:
      同一 query episode 中已经发生的一份真实过去观测
      （用于 r→t effect 语义；不是由GT stage选择）

    bounded causal history:
      最多 H_low=8 个 proprio / executed-action 摘要
      + relative offsets / validity
      RGB仅在明确需要且通过稀疏visual pool去重时存在

因此视觉主成本接近“native current + one sparse reference + prompt(s)”，而不是 U×H×camera 的 dense visual expansion。历史动作/本体仍保留足够跨度来判断“刚才做了什么、是否重试、是否回退”，但不需要把每个历史锚点重新过可训练 ViT。

训练参考必须满足：reference_time < current_time；来自同 episode；不读取未来；不依据正确 s_i/g_i 选择；reference 缺失或观测质量不足时 effect target weight=0；同一个 recovery attempt 可保存自己的 reference，但 attempt marker本身不进入模型。

若后续证据表明某类短接触仅凭 current2+reference 无法辨识，可以增加局部稠密短窗，但需单独记录算力与必要性；不得恢复成所有 query 都固定 H=8 RGB 的高成本实现。


### M7.3 网络（NEW-SPEC）

逐帧视觉CLS或适量局部patch读出（复用BPP视觉，不新造worldmap），proprio和已执行action经MLP投影至768，加时间/模态编码，送入2层 TransformerEncoder：

```text
input evidence tokens: [B,Wh*Mh,768]
2 × (pre-LN MHSA 8heads + FFN3072 GELU + residual)
4 learned evidence queries cross-attend history
output e_t: [B,4,768]
```

Wh包括有效参考及近期帧；b′只在当前调用时用已存在历史，窗口内可以双向attention，因为所有帧已发生。对未来mask的需求是数据时间边界，不是机械地所有历史必须triangular。

输出e_t不是成功类别、不是向量M_after−M_before，也不代表严格因果变化。它是为后续matching学习的证据。

### M7.4 它如何被训练

主训练信号来自 M9 的 L_match；梯度经过 Verifier回到C及共享视觉。可选自监督视角/时序任务不属于当前主干，不得未经批准扩展。

其原理：若只编码闭爪抬升，成功与抓空产生同一e、同一g，BCE无法同时预测1/0。降低误差要求保留可区分的观测证据。但背景shortcut仍可能存在，因此必须有同场景近邻正负、不同路径成功、固定e换g等数据。

不声称“有这个loss就自动去ego-motion”。视觉位姿变化大且缺乏支持数据时必须报告未完成泛化，而不是追加Gauss来救结果。

---

## M8. State Locator：共享的 prompt-local 状态匹配网络

### M8.1 输入输出

从当前视觉、本体和短历史得到state readout z_t；可复用 M7 的底层时序tokens，但独立readout query，不能只用压缩的“变化量”而丢掉持续状态。

```text
z_t: [B,768]
s_i: [B,J+1,768]  (同task prompt扩展到query batch)
locator_logits: [B,J+1]
```

加入prompt节点位置/历史资格的特征可帮助区分重复效果，但不输入query绝对elapsedtime、真实节点ID或固定taskclass。

### M8.2 具体匹配

\[
r_{t,i}=\mathrm{MLP}_{loc}([z_t,s_i,z_t\odot s_i]),
\qquad p_t=\mathrm{softmax}(r_t+\text{valid-state mask}).
\]

MLP为 `Linear(3d,768)→GELU→Linear(768,256)→GELU→Linear(256,1)`，同一权重比较任意prompt节点。所有同domain任务共享。

unknown不简单作为一个没有训练样本却自称已学好的类别。DEFAULT 使用有效证据不足、locator熵/最大分数、locator与核验冲突的校准拒识条件形成显式运行状态，并单独报告coverage。要新增learnedunknownhead需已存在标注或批准。

### M8.3 W 监督：由 learned progress posterior 投影到预测 state

最终 W 不从 frozen CLIP/DTW sidecar 读取 stage label。给当前真实观测得到
\[
z_t^{cur}=P_\rho(X_t^{cur}),
\]
与当前 behavior prompt 的 CRPA chunk embedding 比较：
\[
q_t^{chunk}(j)
=
\operatorname{softmax}_j
\left(
\frac{\langle z_t^{cur},z_j^D\rangle}{\tau_q}
\right).
\]

再使用**模型自己预测的** `state_chunk_support = R_s` 投影到状态：
\[
\bar p_t
=
\operatorname{Normalize}\left(
q_t^{chunk}R_s^\top
\right).
\]

`bar p_t` 在 Locator loss 中必须 detach：
\[
\mathcal L_{loc}^{W}
=
-\sum_t w_t^{prog}\sum_i
\operatorname{sg}[\bar p_t(i)]\log p_t(i).
\]

权重 `w_prog` 由可见性、chunk→state support 和 posterior entropy 连续计算；没有足够 mass 时为0/unknown，不设置“正确stage”。Locator梯度更新 locator、`s_i` 和共享主干，但**不通过该 loss 更新 CRPA target**。

在 P 诊断中仍可使用真实条件支持集合评价/监督 Locator，但必须报告为 P，不得与上述 W 混写。

状态已经成立但窗口里无新变化时，Locator仍应定位到该状态；Verifier核验的是一次 reference→current 的有向 effect，两者语义不同。

---

## M9. Effect Verifier：要求—实际证据的可学习比较

### M9.1 输入输出与网络

```text
g_i: [B,Kg,768]，预期交互tokens
e_t: [B,4,768]，已观测执行证据
2-layer Transformer cross decoder，g作query、e作memory
Pool(query outputs) → Linear(768,256)→GELU→Linear(256,1)
effect_logit [B] → sigmoid → u_t,i
```

默认使用可复用的 BPP attention decoder层（适配小n_layers=2），或等价明确实现；不能同时额外读raw prompt bypass g。

图中的u是support score，不自动是已校准的真实概率。验证集进行温度/阈值校准，阈值固定后再测test。

### M9.2 W 的 effect target：progress crossing，不是“执行过动作=完成”

训练时 comparison reference `r<t` 必须是真实已经发生的同一 query episode 观测。用 M8.3 的 CRPA 投影分别得到 stop-gradient 状态分布：
\[
\bar p_r,\bar p_t\in\Delta^{J}.
\]

transition `g_i` 位于 `s_i→s_{i+1}`。定义 soft crossing target：
\[
\bar y_{r,t,i}^{W}
=
\left(\sum_{k\le i}\bar p_r(k)\right)
\left(\sum_{k\ge i+1}\bar p_t(k)\right).
\]

直观上：reference 仍在 `g_i` 之前，而 current 已有证据位于其之后时，target 接近1；抓空、无效果、掉落后回到早期状态或仍停在当前 requirement 时，target 保持低。它不需要人工命名“grasp/open/pull”。

为避免宽分布制造假完成，监督权重为：
\[
w_{r,t,i}^{W}
=
m_{r,t,i}\,
(1-\hat H(\bar p_r))\,
(1-\hat H(\bar p_t)),
\]
其中 `m` 是当前 transition 的真实 prompt support / visibility mass，`Hhat` 为归一化熵。没有足够观测或状态 posterior 高熵时保持 unknown。

Recovery correction 数据提供关键反事实：

```text
same g_i
failed attempt:    motion发生，但 p_t 仍在 i 或更早 → y≈0
successful retry:  不同motion，p_t 跨到 i+1 之后 → y≈1
```

因此 Verifier 必须学习 effect evidence，而不能只数执行动作或 elapsed time。

**固定 g 对照：**不同合法 realization 成功应为高 crossing，失败/未推进为低 crossing。  
**固定 e 对照：**同一 evidence 对当前 `g_i` 与不兼容 requirement 应有不同分数；跨 task 不兼容负例只有在 requirement pairing 有明确证据时使用，不能把所有其它 task 当负例。

### M9.3 损失、stop-gradient 与 P 诊断

\[
\mathcal L_{match}^{W}
=
\frac{\sum_{r,i}
w_{r,i}^{W}
\,\operatorname{BCEWithLogits}
(l_{r,i},\operatorname{sg}[\bar y_{r,i}^{W}])}
{\sum_{r,i}w_{r,i}^{W}+\epsilon}.
\]

梯度更新 Verifier、Change/Execution Evidence Encoder、`g_i` 与共享主干；target CRPA posterior在该 loss 中 stop-gradient。

P-I/P-S 可以替换 `bar y^W` 为仿真谓词产生的 effect label做 privileged diagnostic，但必须独立命名为 `L_match^P`。P 与 W 不同时混成一个“更强标签自动兜底”的主实验。

不需要人工 `e_GT`。人工重试点、source action index 和 collector failure type只是离线 provenance，不能直接当 effect target。

### M9.4 正确性边界

- `未完成`不是`失败动作`。接近阶段的样本不应因y0被从动作训练删除。
- `完成过`不是`仍然满足`。依赖当前状态检查防止掉落以后永远保留已抓住。
- `某物体被抓住`不是`指定物体被抓住`。需要角色不兼容对照。
- `终点相同`不是`必要过程完成`。g_i必须保留所要求过程信息与顺序；窗口不足时不能肯定完成。
- 不把观测差异分类解释成干预因果证明。

---

## M10. b_t、β_t、状态融合与 stage-aware attention

### M10.1 三个量严格区分

\[
u_{t,i}:\text{刚才的证据支持 }g_i\text{ 完成到什么程度};
\]
\[
b_t(i):\text{当前位于 }s_i\text{ 的融合信念};
\]
\[
\beta_t(i):\text{接下来优先执行 }g_i\text{ 的程度}.
\]

低u可能需要继续g_i；高u通常提示进入下一节点并执行g_(i+1)。禁止直接h=Σu_i g_i。

### M10.2 每个 rollout 独立保存的状态

```text
RuntimeState (NEW)
  prompt_uid, model_version
  belief: [J+1]
  status: active / uncertain / completed / stopped
  active_attempt_id
  attempt_start_observation_index
  reference_evidence (有限摘要)
  last_consumed_effect_window_end
  completion_log (时间、transition、证据置信；不是永久状态真值)
  recent_locator_window
  retry_budget / elapsed_budget
```

多env runner必须每个env实例一份；不跨task/DDP进程共享一个belief，不随随机minibatch顺序继承状态。

### M10.3 默认融合机制（NEW-SPEC，不冒充贝叶斯定理）

对当前有质量足够的新证据窗口，计算自环/前进候选权重：
\[
w_i^{stay}=p_t(i)b_{t-1}(i)(1-\hat u_{t,i}),
\]
\[
w_{i+1}^{advance}=p_t(i+1)b_{t-1}(i)\hat u_{t,i},
\]
其中hat u仅对正在核验的attempt和有新证据的transition开放；不是每帧对所有g扫出高分就推进。合并各来源后归一化得到候选belief。

p和u非独立，乘积是工程融合，不是精确后验。DEFAULT校准后保持2次连续推理点证据一致再提交离散completion（会带来延迟，必须报告）。阶段注意力使用softbelief，不仅用argmax。

**2026-10-05 approved progress contract:** p 与 u 的分歧本身不是动作禁用条件。两者分歧时不得提交离散 forward progress；保留/更新 soft progress belief，使 actor 继续围绕仍未确认完成的 requirement 读取 prompt。只有输入/历史不可用、明确不可恢复、无有效 transition payload、预算耗尽或任务已完成时才禁止 actor。所有候选质量不足时也不得归一化成伪确定节点；该情形是 hard uncertainty。因 learned heads 暂时分歧造成的 progress ambiguity 与 hard uncertainty 必须分别记录。

### M10.4 初始化、重复证据与回退

- 初始化依据当前可见状态匹配，可从中间节点开始；不能要求已经握着物体也必须重新做一次抓取。
- 若任务定义要求过去某事件确实发生，单凭终态不能恢复其历史；未知历史标uncertain。
- 同一个变化窗口只能被消费一次；推进后重设reference/attemptID，不能u高连跳多个阶段。
- 掉落/擦除导致当前状态与已完成条件不再一致时，允许定位回同一有序结构的先前兼容状态。DEFAULT连续2次**新的、合格的当前观测**给出同一更早 locator 状态后提交 re-anchor；不再要求一个没有语义监督的 `condition_check_supports_rollback` 布尔门控。回退依据仍必须来自允许的当前观测，不能读 simulator predicate、retry marker 或 GT stage。
- 若当前状态不在已学可恢复区域，unknown而不是强匹配到最相似节点并乱动。

### M10.5 β 与 token-level bias

非终止状态对应下一交互：
\[
\beta_t(i)=\frac{b_t(i)}{\sum_{j=0}^{J-1}b_t(j)+\epsilon}.
\]
只有active状态使用；终止或unknown不通过这个归一化强制继续动作。

每个g_i子token共享阶段偏置，s和sink保持中性：
\[
B_t(k)=\begin{cases}
\lambda\log(\beta_t(i)+\epsilon),&k\in g_i,\\
0,&k\text{是有效state/sink},\\
-\infty,&k\text{为padding}.
\end{cases}
\]
DEFAULT λ=1，验证候选{0,0.5,1,2}必须在试验登记中提前固定；ε=1e-6。

### M10.6 如何接原 Transformer

当前native tokens C_t为query，S_D为memory：
\[
Q=C_tW_Q,\ K=S_DW_K,\ V=S_DW_V,
\]
\[
\mathrm{CA}=\mathrm{softmax}(QK^\top/\sqrt{d_h}+B_t)V.
\]

复用 `TransformerDecoderLayerWithAttention` 的 `memory_mask` 通路。PyTorch MHA 对每sample不同bias需要shape `[B*nhead,Nc,Nm]`；扩展到全部query positions/heads。先合并padding到相同floatdtype mask，避免bool/float混用导致行为不同。sinks是合法memory，不能被当作stage0或padding。

self-attention、FFN、残差、层归一化和原prompt-current位置编码组织保留。s/g加type和顺序embedding，新memory长度超过原pos_embed最大值时必须明确支持，不静默截断。

原b产生 `[B,Nc,768]` lookup输出，与原当前tokens拼接flatten：Draw9216、LIBERO15360。只改memory来源和crossattentionmask，不把c输入缩成768。

### M10.7 训练与推理：soft progress guidance + discrete commit

**User-approved update, 2026-10-05.** 动作分支与 progress 提交分离：

- 训练 actor 仍用模型自己的 prediction-owned soft stage distribution，`beta` 对 actor stop-gradient；P/W/GT stage 标签只进辅助 loss。
- 在线 actor 也不再因为 Locator 与 Verifier 暂时不一致而被 hard veto。只要真实当前观测/历史可用、存在合法非终止 transition payload 且 episode 未完成/停止，就由当前 soft progress `beta_t` 做 stage-aware lookup。
- **forward commit** 仍是严格的：当前 attempt 的新 effect window 合格、Verifier 支持超过已校准完成准则、Locator 同时支持下一 progress state，并经过固定 confirmation 次数后，才更新 committed progress、attempt reference 与 completion log。
- 若 Verifier 高而 Locator 仍在当前 state，或 Locator 提前到下一 state 而 Verifier 不支持，记录为 progress disagreement，**不 commit**；继续围绕未确认完成的 requirement 行动。
- **backward re-anchor** 是当前状态识别问题。连续新的高置信 Locator 观测稳定指向更早可恢复 state 时，可在 retry budget 内重新锚定；不使用 privileged rollback flag。
- hard block 仅用于：观测/历史不可用、明确不可恢复、没有任何合法 transition payload、预算耗尽、completed/stopped。不得用任意 fallback threshold 把 non-discriminative detector 变成 gate。
- calibration 必须允许 `not_deployable`。VAL 上没有正辨别力时不产生运行阈值，也不使用 stale/default 阈值做正式 closed-loop 结果。

训练组织不要求为每条 actor sample 做 U=4 完整 diffusion unroll。主 actor 保持 BPP-style random single-query update；effect 分支使用真实 causal reference + native current evidence（额外长历史可保留低维 action/proprio 摘要）。连续多点 runtime sequence 用于验证 progress dynamics/恢复，而非把每个动作 loss 重复 U 次。若实现仍保留多点 auxiliary sequence，其 pointwise loss 必须说明必要性与计算预算。

该更新保持所有学习模块：Prompt Structure、Selector、Locator、Change/Execution Evidence Encoder、Effect Verifier、Stage-Aware Lookup 与原 FiLM-CNN diffusion actor。改变的是 learned progress evidence 的控制职责：它指导**读什么 requirement、何时提交 progress**，而不是成为容易拒绝一切动作的外部 FSM。

---

## M11. 全部训练目标、权重与梯度规范

### M11.1 原生动作扩散必须忠实保留

用 query 的真实有效 action chunk `Aq`，而不是 prompt 的 action：
\[
\tilde A_k=\mathrm{AddNoise}(A^q,\epsilon+\sigma_{pert}\epsilon',k),
\]
\[
\mathcal L_{act}=
\frac{\sum_{b,\ell,d}m_{b,\ell}\left(\epsilon_{b,\ell,d}-
\epsilon_\omega(\tilde A_k,k;E_{cur}(H_b),h_b)_{\ell,d}\right)^2}
{D_a\sum_{b,\ell}m_{b,\ell}+\epsilon_0}.
\]

原配置 `input_pertub=0.1`，注入噪声是扰动后的epsilon，监督仍为原epsilon。这是实际源码细节，不得凭常识去掉。scheduler默认DDIM：train50steps、squaredcos_cap_v2、clip_sample true、epsilon prediction，inference16steps。所有比较使用同版本同设置。[B03, C03]

动作valid mask只排除已知坏动作、无效padding/跨错误边界，不把“尚未完成但正确接近”的动作排除。mask全空时跳过L_act并记录，不除零、不制造零loss当好结果。

### M11.2 同任务跨 realization 的采样

一个task-batch内参考prompt来自一个完整成功episode，query来自其他episode；需要排除同UID，原生task-balanced pipeline不一定保证排除。新的 exclusion仅用于我们的pair构造时，应给相应严格baseline同样的排除规则，区分原生复现与公平增量实验。

同query可以使用两条兼容prompt做L_inv。兼容不只由taskID决定：必要过程/对象角色不同的prompt不得被拉成相同，sharedsubtask跨task也不直接负例。

### M11.3 W-CRPA 的状态与分段目标

最终 W 的 state / boundary supervision 都来自 learned progress posterior，而不是固定 stage sidecar：

\[
\mathcal L_{state}^{W}
=
\lambda_b\mathcal L_{boundary}^{W}
+
\lambda_q\mathcal L_{loc}^{W}.
\]

- L_boundary^W：M6.3 的跨 realization shared-transition interval objective。
- L_loc^W：M8.3 的 current observation → prompt progress → predicted state support 软目标。
- 两者 target 均 stop-gradient；target 高熵、support不足或来源不独立时 weight=0。
- 预测的 J 可与任意外部 P 事件数不同；W 不存在“GT stage index=预测state index”的假设。
- forward 的 structure、beta、lookup 始终来自模型预测，不使用 W/P teacher forcing。

P diagnostic 若存在真实 condition/event sidecar，仍走独立 mapping/coverage统计，用于上界与故障定位；其 loss 名必须带 ^P，不能覆盖 W 的 denominator 或把 missing W 自动替换为 P。


### M11.4 匹配与选择目标

L_match见M9。选择目标采用expected L0率及最低覆盖：
\[
\mathcal L_{select}=\frac{1}{N_{valid}}\sum_jP(z_j>0)
+\lambda_{cov}\sum_{\text{有效窗口}}\left[\max(0,n_{min}-\sum_jP(z_j>0))\right]^2.
\]

DEFAULT `n_min=1`（每有效状态/交互窗口至少有证据可读），不是人工指定哪个动作必须保留。分模态报告selected ratio并按组归一化。用L_act/L_loc/L_match来约束充分性，不做“全部原始action重建”反向强迫g记住精确路径。

不能只看选择率低就宣布学出了冗余。budget必须和任务保持性能一起报告，必要信息漏删是失败而不是压缩成功。

### M11.5 Cross-realization progress objective

对同一 exact task 的2–3条独立成功 prompt，CRPA 的 match posterior来自 differentiable soft monotone DP。DEFAULT 不使用 source time / index 构造 pair cost。

**Alignment-weighted InfoNCE**
\[
\mathcal L_{\mathrm{prog\text{-}nce}}
=
-\sum_i m_i
\log
\frac{\exp(z_i^a\cdot \tilde z_i^b/\tau_c)}
{\sum_j\exp(z_i^a\cdot z_j^b/\tau_c)},
\]
其中
\[
\tilde z_i^b=\sum_j\hat M^{ab}_{ij}z_j^b,
\]
`Mhat` 是行归一化且 stop-gradient 的 match posterior，`m_i` 是有效 match mass。这样 constant embedding 不能同时把正确 centroid 与其它时刻区分开。

**Cycle/transitivity**

cycle 不能只对 match matrix 做行归一化；若某一行实际 99% 是 drop，强行把剩余1%归一成概率1会把“几乎没有对应”伪装成高置信循环。因此每个方向使用带显式 DROP 状态的行分布：
\[
P^{ab}_i=[M^{ab}_{i,:},d^{ab}_i],\qquad
\sum_jM^{ab}_{ij}+d^{ab}_i=1.
\]
组合时
\[
M^{a\rightarrow b\rightarrow c}=M^{ab}M^{bc},
\]
\[
d^{a\rightarrow b\rightarrow c}
=
d^{ab}+M^{ab}d^{bc}.
\]
再与 direct a→c 的 [M,d] 做 symmetric stop-target CE，并对 A/B/C 三个方向平均。这样 all-drop 可以是“循环一致但无对应”，它不会被 cycle loss 本身误判成好 alignment；L_mass 负责明确惩罚这种退化。

只有三条独立 realization 都存在时启用；两条时只用 pair losses。

**All-drop prevention**
\[
\mathcal L_{\mathrm{prog\text{-}mass}}
=
\left[\max(0,m_{\min}-\frac1N\sum_i m_i)\right]^2.
\]
`m_min` 是预登记的工程下限，不是“多少chunk必须关键”的语义标签。

**Terminal semantic anchor**：同task真实 terminal observation 由 source contract 明确提供。只对 terminal progress embedding做同task一致性，不强迫起点一致，因为初始配置可不同。

**State-content anti-collapse anchor**：对每个 progress chunk 的 position-free vision/proprio tokens (X_j^{state})，构造
\[
c_j=\operatorname{sg}\left(\operatorname{Norm}\left(\frac{1}{|X_j|}\sum_{x\in X_j}\operatorname{LN}_{\rm no\text{-}affine}(x)\right)\right),
\]
并用一个仅属于 CRPA 的小 decoder (R_\psi)：
\[
\mathcal L_{\mathrm{content\text{-}anchor}}
=
\frac1N\sum_j
\left(1-\cos(R_\psi(z_j),c_j)\right).
\]
它不是新的语义监督，不读取动作/时间/阶段；target 侧使用无可学习仿射参数的 functional LayerNorm 并整体 detach，因此不会通过 target 反向更新共享视觉或 ProgressStateEncoder。作用只是保证 progress code 必须保留足够的当前状态内容，从而让 exact constant-collapse 具有非零纠正梯度。该 decoder 不用于推理。

此外由 alignment posterior产生跨 realization **shared-transition score**：
\[
a_j^{ab}
=
\sum_{k<\ell} M^{ab}_{j,k}M^{ab}_{j+1,\ell}.
\]
严格 k<ell 而不是 k+1，允许另一条 realization 在同一 progress transition 中插入可drop片段。boundary loss 另外乘两端 match mass 的最小值；缺 correspondence 是 unknown，不作为“没有boundary”的负标签。多 realization的一致性、selector/structure充分性和后续真实闭环共同决定哪些 shared change 最终成为稳定 s/g 分割。单条 demonstration 的剧烈绕行动作不会因为幅度大自动成为 task boundary。

### M11.6 L_inv：requirement-replaceability 的 actor 约束

固定同一query `Aq,Hq,k,epsilon,epsilon'`、兼容prompt p1/p2：
\[
\mathcal L_{inv}=w_{pair}\left\|
\epsilon_\omega(\tilde A_k,k;H^q,\mathcal S_{p1})-
\epsilon_\omega(\tilde A_k,k;H^q,\mathcal S_{p2})\right\|^2.
\]

`w_pair` 不再仅靠“task ID相同”自动设1；它由 exact-task identity、独立source审计及 CRPA 的 shared-progress support共同决定。不能比较不同扩散噪声后把合法多模态轨迹强迫相同。

### M11.7 完整目标与 DEFAULT 权重

最终 W：
\[
\mathcal L=
\mathcal L_{act}
+\lambda_p\mathcal L_{prog}
+\lambda_m\mathcal L_{match}^{W}
+\lambda_b\mathcal L_{boundary}^{W}
+\lambda_q\mathcal L_{loc}^{W}
+\lambda_z\mathcal L_{select}
+\lambda_i\mathcal L_{inv}
+\lambda_r\mathcal L_{req}.
\]

`L_req` 是 M5.7 的跨 realization `s/g` consistency；只使用 CRPA 有足够 match mass 的结构对。P diagnostic 用相同网络但将 `L_match/L_loc/L_boundary` 的target来源显式标为 P，不与 W 混合。

首次实现 DEFAULT 只用于开训前梯度尺度验证，不宣称最优：
```text
lambda_p = 0.1
lambda_m = 0.1
lambda_b = 0.1
lambda_q = 0.1
lambda_z = 0.001
lambda_i = 0.05
lambda_r = 0.05

# L_prog 内部首版：
score_mode = dual_softmax       # raw_cosine 仅作负控
drop_score = -1.0
content_anchor_weight = 0.1
```
若实际梯度范数差数个数量级，先按每项有效样本归一化和实现错误审计，再讨论权重；不能因为某项难学就私自设0。

主网络联合训练。CRPA target对 Locator/Verifier/boundary stop-gradient，但 `L_prog` 自己必须更新 progress encoder 和共享视觉特征；`L_req/L_inv` 则把跨 realization约束传回最终 `s/g` 与 selector/actor。

### M11.8 梯度矩阵（2026-10-05修订）

| 模块 | L_act | L_prog | L_match/loc/boundary W | L_select | L_inv / L_req |
|---|---:|---:|---:|---:|---:|
| 共享视觉/backbone | 是 | 是 | 是（target侧stopgrad） | 经过selector | 是 |
| ProgressStateEncoder | 否 | **是** | **target侧无梯度** | 否 | 可通过L_req读表示时仅主分支 |
| a′ local payload与s/g | 是 | 间接共享视觉 | 是 | 间接 | **是** |
| contextual selector | 通过连续gate | 否 | boundary/shared结构可有 | 是 | **是** |
| boundary head | 离散peak后actor不回传 | target生成无梯度 | **是** | coverage间接 | L_req可经结构support时有 |
| Change Encoder / Verifier | DEFAULT不经actor beta | 否 | **L_match有** | 否 | 否 |
| State Locator | DEFAULT不经actor beta | 否 | **L_loc有** | 否 | 否 |
| b/c lookup + FiLM-CNN | **是** | 否 | 通常否 | 否 | **L_inv有** |
| CRPA posterior target / P label / task metadata | **无** | posterior可微用于L_prog | **作为target时stopgrad** | 无 | 无 |

共享特征导致交叉梯度是预期；任何 stop-gradient 改动必须写入配置和日志。

### M11.9 优化器、EMA、训练精度

继承benchmark原AdamW、视觉lr缩放、scheduler、bf16、clip、EMA和Accelerate。所有NEW参数必须进入optimparamgroups并通过原`validate_optimizer_parameters`，冻结/不冻结范围打印。

- 记录配置LR和实际LR；原workspace乘world_size，梯度累积并非这里自动再次乘LR的理由。
- EMA包括所有学习模块；不要EMA actor却用最新nonEMA selector导致结构不一致。
- 每次保存full model、optimizer、lr_scheduler、EMA、config、source commits、label sidecar hash、split manifest、normalizer、gate与calibration参数。
- 不保存跨episode的b_t作为全局模型权重；部署reset时清理。
- fusedattention可用则复用，但必须回归验证bias路径是否真的生效；某些fastpath绕过mask会直接破坏方法。

---

## M12. c：保留原 BPP FiLM-CNN 的精确接口

### M12.1 保留项

- `ConditionalUnet1D` 的 down_dims `[256,512,1024]`、kernel5、n_groups8、diffusion_step_embed_dim128、cond_predict_scale true。
- 时间Sinusoidal embedding→MLP→与flatten current+prompt cond拼接。
- residual CNN block 中将condition投影为scale/bias，`scale*out+bias`（不要随意改为 `(1+scale)`）。
- horizon16、执行12，actionnormalizer和rotconverter。
- inference num_steps16，具体epsilon/sample预测跟随实际配置。

### M12.2 输出

```text
native obs tokens C_t: [B,Nc,768]
lookup tokens Z_t:     [B,Nc,768]
global_cond = concat(C_t,Z_t, token-axis).flatten(1)
noise/action tensor:  [B,16,Da]
return: action [B,16,Da], action_pred [B,16,Da] + diagnostics
```

runner负责切执行prefix；不要policy和runner各切一次造成错位。LIBERO送env前由已有`transform_action_for_policy(...,undo=True)`等实际转换路径恢复raw7；具体调用方向以源码与单测确认，不凭形参名猜。

### M12.3 缓存与输出兼容

`set_prompt/clear_prompt/reset`分别定义清楚：更换prompt清理structurecache和belief；普通一步控制只更新H/b，不重编码D。缓存key=(promptUID, model/EMA version,normalizer,tokenbudget)。

原base `output_shape()` 常做dummyforward，新实现不能在shape探测时提交真实b或消耗completion事件；提供无副作用shape描述或临时isolatedruntimecontext。

---

## M13. 标签 sidecar：训练能否成立的接口

### M13.1 默认研究路径与批准的诊断路径

**W-CRPA（weak observation）最终主线：**利用同 exact task 的多条独立成功示范学习跨 realization progress posterior，再用真实 current/reference 观测产生 soft Locator/Effect/Boundary target；不使用 simulator predicate、GT stage 或人工操作阶段。旧 frozen-descriptor W-static 仅作 diagnostic/baseline。

**P（privileged supervision）单列路径：**用仿真物体、generator phase或predicate产生离线标签，但网络推理不读它们。它仍是更强监督，必须A03批准并单列，不能称“从纯示范自动发现”。

**O（oracle inference）仅诊断：**在线给正确stage/完成值，测下游潜力与定位瓶颈，不作为最终方法。

文档不能用P/O悄悄填W的漏洞。W覆盖率不足时，报告并讨论是否批准P，而不是自行修改主张。

### M13.2 W 主线：learned cross-realization progress，不再固定伪阶段

**2026-10-05 方法级修改。** 原 `extract_weak_window_features.py + weak_alignment.py` 路线保留为 diagnostic/baseline，用于回答“冻结 generic descriptor 能否做对应”；它不再提供最终 W 的 Locator/Verifier target。

正式 W 在训练图内执行 CRPA：

1. 一个 task-batch 固定一条 actor prompt，同时额外抽同 exact task 的1–2条独立成功 prompt，仅用于 progress/requirement consistency；不得和 query UID相同，也不得只是同一轨迹的另一个view/copy。
2. 每条 prompt 的 native vision/proprio 只编码一次；`progress_chunks` 复用这些值，不执行第二套视觉模型。
3. `ProgressStateEncoder` 不接 action、chunk ordinal、source time，输出 state/effect content embedding。
4. pair-HMM soft monotone aligner计算 match/drop posterior；2条demo启用 pair NCE/mass/terminal，3条demo再启用cycle/transitivity。
5. posterior产生 stop-gradient soft boundary target，并通过 `state_chunk_support / transition_chunk_support` 约束两条 prompt 的 `s/g` 表示。
6. 当前 query/ref observation 用同一 progress projector得到 prompt-relative progress posterior；据 M8/M9公式生成 `L_loc^W` 与 `L_match^W`。
7. posterior高熵、support不足、来源不独立时全部保持 unknown/weight0。不得退回 frozen CLIP label 或 P predicate“补齐”W coverage。
8. recovery query也可读取 CRPA progress posterior；failure→current没有推进自然形成soft negative，correction后跨越 requirement形成soft positive。collector的failure type与predicate只用于离线审计，不输入 target公式。

**anti-shortcut必须实测：**
- 打乱同一demo chunk顺序后 alignment质量应显著下降；
- 只给 normalized index/time 的 probe应禁止作为主模型输入；
- 去掉RGB只剩time/UID时CRPA不能维持高质量对应；
- 相同长度但不同task prompt不可因位置相似而自动对齐；
- 对同task不同速度/路径，progress posterior应比raw chunk index更稳定。

若模型仍仅学习“越靠后越完成”，这是方法失败，不允许用更强time prior掩盖。


### M13.3 Sidecar 文件格式（NEW-SPEC）

推荐每源episode一个`.npz`存数组，加一行JSONL manifest；不改原始HDF5/Zarr。示例为schema不是已有字段：

```json
{
  "schema_version": "tsbpp-sidecar-1",
  "source_uid": "dataset_revision/relative_hdf5_path/demo_12",
  "source_hash": "真实文件或审计manifest的hash",
  "time_convention": "obs_before_action|obs_after_action|verified_custom",
  "raw_length": 432,
  "control_hz": 20,
  "label_source": "weak_obs|privileged_offline|human_review_eval",
  "split": "train|validation|test",
  "task_group": "仅sampler使用，不进入policy",
  "arrays_path": "relative/path/episode_labels.npz",
  "approval_id": null
}
```

静态 sidecar 不再需要存 final-W 的 `state_target/match_target` 真值。R1 W 只保存 source/time/independence/recovery provenance；CRPA soft target在训练时由固定模型版本实时产生并记录诊断摘要。P diagnostic 可另存物理标签。若保留兼容schema，target字段必须注明来源且 W 不得读取 P 字段。

NPZ/manifest至少应能提供：

```text
obs_source_index[T]          原始观测索引
act_source_index[T]          监督动作索引
history_end_index[T]         截至当前最后可用索引
source_group_id / independence_evidence
attempt_id[T]                离线审计；禁止在线输入
retry_marker[T]              离线审计；禁止在线输入
valid_imitation_action[T]    正常/纠正可模仿动作
manual_reset_mask[T]
visible_evidence_mask[T]

# 只有P或diagnostic namespace允许固定物理target：
boundary_target[T]
boundary_weight[T]
completion_target[R]
completion_weight[R]
label_source = privileged_offline | diagnostic_only
```

同一query不同prompt需存`pair_map.jsonl`：两UID、对应源/目标区间、角色/过程兼容标记、置信、来源hash。不能用同一个stage数字假定跨task语义相同。

### M13.4 W 中“未推进/已推进”的来源

W-CRPA 不再把成功episode前半段自动标0、后半段自动标1。对 reference/current：
- `bar p_r` 与 `bar p_t` 均由当前模型的CRPA state posterior产生并detach；
- 当前 transition 的crossing probability按 M9.2计算；
- posterior高熵、prompt state support不足或reference不可见时weight=0；
- failed attempt后current仍对齐到相同/更早progress，得到soft negative；
- correction后current跨过当前requirement，得到soft positive。

Recovery的 `attempt_id/retry_marker` 只用来审计采集连续性和BC mask，**不直接决定W target**。这避免模型通过“现在被标成retry”猜到应当重试。

BPP LIBERO `create_dataset.py` 对episode末端的reward/done转换仍不能当W effect标签。P诊断可以读取独立physical predicate，但W consumer和P consumer必须互斥。


### M13.5 不能避免的决策点

若训练数据无法可靠判断某个phase或effect：不造标签；该项loss对应mask=0。若某类任务大部分被mask而无法训练完整能力，必须汇报覆盖率并停止该正式实验，不能靠“模型应该会泛化”完成交付。

### M13.6 Recovery 数据的职责边界（2026-10-05）

当前已批准 recovery registration 发布的是 **correction-only query episode**，不是把整条失败轨迹重新当成普通成功示范训练。

- 失败/under-act 动作在原 collector artifact 中完整保留用于物理审计；
- 注册训练 HDF5 从 retry 前一个真实 predecessor row 开始，保证 R1 post-action 对齐；
- predecessor action 只提供时序衔接，不作为 BC target；
- 真正 supervised actor actions 全部是 retry_start 之后实际执行的 correction actions；
- recovery episode 永远不进入 behavior prompt pool。

因此它训练的是 **correction competence**：actor 学会从真实失败后状态如何继续执行。它当前**不直接把失败尝试作为 Verifier 的显式负标签**。W-CRPA / Effect Verifier 的 progress/effect 学习仍来自正常成功示范之间的跨 realization 对齐和 causal reference→current 关系，并在 recovery 测试中检验其对 failure state 的泛化。

这一区分必须保留。若未来要让完整 failure→current 轨迹也参与 Verifier 训练，需要额外设计：

1. 完整连续 recovery history 可读；
2. failed attempt action 必须 BC-mask=0；
3. BPP + same data baseline 也要获得等价的动作 mask / auxiliary stream；
4. 不得把 simulator failure predicate 直接作为最终 W 输入。

在上述公平 contract 未单独批准前，不得把 correction-only registration 偷换成 full-failure imitation dataset。

---

## M14. 一次训练与部署的可执行伪代码

以下对应2026-10-05批准后的W-CRPA主线。实际实现位于 `implementation/tsbpp`；伪代码用于固定数据流和stop-gradient职责，不替代源码。

```python
# training: one BPP-style query batch + 2/3 independent successful prompts
for batch in task_balanced_loader:
    D_a = batch.actor_prompt
    D_b = batch.independent_success_prompt_b
    D_c = batch.independent_success_prompt_c_or_none
    Q   = batch.query_rows                       # recovery rows remain query-only

    # ---------- a': one visual pass per real prompt frame ----------
    S_a, Z_a = encode_prompt_and_progress(D_a)   # Z has no action/time/chunk ordinal
    S_b, Z_b = encode_prompt_and_progress(D_b)
    S_c, Z_c = encode_prompt_and_progress(D_c) if D_c else (None, None)

    # ---------- learned cross-realization W ----------
    M_ab = soft_monotone_pair_hmm(Z_a, Z_b)
    L_prog = pair_progress_loss(Z_a, Z_b, M_ab)
    L_req  = requirement_consistency(S_a, S_b, stopgrad(M_ab))
    L_boundary = interval_boundary_loss(S_a.boundary_logits,
                                        D_a.real_action_intervals,
                                        stopgrad(shared_transition(M_ab)))

    if D_c is not None:
        M_ac, M_bc = align(Z_a,Z_c), align(Z_b,Z_c)
        L_prog += cycle_and_other_pair_progress(M_ab,M_ac,M_bc)
        L_req, L_boundary = average_all_reviewed_pairs(...)

    # ---------- one native actor query; no U=4 repeated diffusion ----------
    current_tokens = native_current_encoder(Q.current_obs)       # horizon=2
    z_t = progress_projector(current_tokens)
    z_r = progress_projector(Q.causal_reference_obs)

    pbar_t = stopgrad(project_to_predicted_states(z_t, Z_a, S_a.state_chunk_support))
    pbar_r = stopgrad(project_to_predicted_states(z_r, Z_a, S_a.state_chunk_support))

    history_evidence = change_encoder(Q.causal_history)
    p = locator(current_tokens, S_a.states)
    u = verifier(S_a.interactions, history_evidence)

    L_loc   = soft_locator_loss(p, pbar_t)
    y_cross = stopgrad(progress_crossing(pbar_r, pbar_t))
    L_match = weighted_effect_loss(u, y_cross)

    # actor uses prediction-owned soft progress; W/P target never enters lookup
    beta = predicted_soft_progress_for_training(p, u).detach()
    h = stage_aware_lookup(current_tokens, S_a.memory, beta)
    L_act = native_BPP_diffusion_loss(Q.action_chunk, h)

    # same query + exact same diffusion noise, compatible prompt B
    L_inv = same_query_same_noise_prompt_swap(S_a, S_b, Q)

    L = L_act + .1*L_prog + .1*L_match + .1*L_boundary + .1*L_loc \
        + .001*L_select + .05*L_inv + .05*L_req
    backward_exact_logical_batch(L)
    native_clip_optimizer_scheduler_ema_step()
```

```python
# inference: one successful behavior prompt, no P/GT stage/failure marker
policy.reset_episode()
cached = policy.set_prompt(successful_prompt)   # structure + prompt progress once
while action_budget_remaining:
    H = append_only_real_history(obs, executed_actions)
    current = encode_native_current(obs)
    z_t = progress_projector(current)            # evidence for re-anchoring
    p = locator(current, cached.states)
    u = verifier(cached.interactions, encode_effect_history(H))

    belief = update_soft_progress_belief(p, u, H.quality)
    if belief.status in ("completed", "stopped"):
        break

    # disagreement => do not commit progress, but do not automatically block actor
    beta = uncommitted_requirement_distribution(belief)
    h = stage_aware_lookup(current, cached.memory, beta)
    A = native_BPP_diffusion_predict(obs, h)
    obs = execute_first_native_12_steps(A)
```

关键契约：**effect证据决定何时commit progress；learned-head disagreement本身不是hard action veto。** hard stop只用于输入/历史无效、明确不可恢复、无合法transition payload、预算耗尽或任务结束。

---

## M15. 当前仓库实现模块与代码契约（2026-10-05）

当前研究实现已经位于用户仓库 implementation/tsbpp/，不再以早期文档里的假想 model/tsbpp/ 路径作为真实文件。下面按当前责任记录；是否运行通过仍由 SSH 环境测试决定。

| 当前路径 | 主要类/函数 | 责任 |
|---|---|---|
| implementation/tsbpp/prompt_tokenizer.py | LocalPromptTokenizer, PromptTokens | 共享BPP ViT/MLP；生成正常structure tokens与不含action/time/chunk ordinal的 progress_chunks |
| implementation/tsbpp/selection.py | AlternatingChunkGlobalEncoder, ContextEvidenceSelector | VGGT-inspired Chunk/Global组织、hard-concrete选择 |
| implementation/tsbpp/prompt_structure.py | OrderedPromptStructureEncoder | 预测boundary、s/g聚合、chunk support映射 |
| implementation/tsbpp/progress_alignment.py | ProgressStateEncoder, SoftMonotoneAligner, CRPA losses/targets | learned cross-realization progress、pair-HMM posterior、W locator/effect/boundary target |
| implementation/tsbpp/evidence.py | ExecutionEvidenceEncoder, PromptStateLocator, PromptEffectVerifier | causal evidence readout、状态匹配、requirement-conditioned效果核验 |
| implementation/tsbpp/stage_lookup.py | StageAwarePromptLookup | 复用BPP decoder memory-mask通路 |
| implementation/tsbpp/belief.py | BeliefUpdater / progress commit helpers | soft progress guidance、discrete commit/re-anchor |
| implementation/tsbpp/structured_obs_encoder.py | StructuredObsEncoder | native current encoder、prompt cache、CRPA current readout、lookup条件拼接 |
| implementation/tsbpp/structured_training.py | JointStructuredDiffusionPolicy | L_act/L_prog/L_match/L_loc/L_boundary/L_select/L_inv/L_req 联合训练 |
| implementation/tsbpp/prompt_pair_supervision.py | pair manifest/provider | same-task independent successful prompt采样及来源审计 |
| implementation/tsbpp/canonical_joint_batch.py | canonical query adapter | 单query + sparse causal reference/history + prompt pair/triple组装 |
| implementation/tsbpp/structured_runtime.py / libero_joint_runner.py | online controller | soft progress guidance、真实history、动作执行和runtime日志 |
| implementation/tsbpp/runtime_calibration.py | calibration | fixed-final model上的VAL score calibration；无辨别力时not-deployable |
| tools/build_equivalent_prompt_pairs.py | CLI | 构造同task独立成功realization pair/triple候选；不是人工stage标签 |
| tools/collect_libero_recovery.py | CLI | grasp/place连续失败→纠正数据 |
| tools/collect_libero_chain_primitive_recovery.py | CLI | Open/TurnOn/Push under-act→retry连续数据 |
| tools/register_libero_recovery_training.py | CLI | 仅发布correction query，禁止进prompt pool |
| tools/train_ts_joint_fullscale.py | launcher | P diagnostic / 后续W正式训练的完整native epoch生命周期 |
| tools/evaluate_ts_final_ema.py | final evaluator | 固定final-epoch EMA之后的校准与TEST；不选epoch |

### 必须复用而非重写

原生 normalizer、rotation transformer、ConditionalUnet1D、noise scheduler、BPP current visual encoder、图像预处理、Hydra/Accelerate/EMA、native LIBERO success接口。

### CRPA 新增接口硬约束

    PromptTokens:
        chunks
        progress_chunks
        source_chunk_indices

    ProgressStateEncoder:
        encode_chunks(progress_chunks) -> [Np,Dp]
        encode_current(native_current_or_reference_tokens) -> [B,Dp]

    SoftMonotoneAligner:
        (Za,Zb) -> match/drop posterior + log partition

    JointStructuredDiffusionPolicy:
        W mode consumes pair/triple prompts and emits:
          L_prog, L_req, L_boundary_W, L_loc_W, L_match_W
        P mode consumes privileged provider separately

progress_chunks 与 normal chunks 必须共享同一次视觉 backbone 输出，不能为了“独立”而再实例化或再跑一套 ViT；独立的是位置/action shortcut的信息路径而不是感知权重。


---

## M16. 单元测试与集成验收

| 测试ID | 内容 | 必须满足 |
|---|---|---|
| U01 | 原生encoder→c接口 | Draw9216/LIBERO15360或实际resolved值完全一致 |
| U02 | action转换 round-trip | raw7→rot6D10→raw7的几何等价；不比较axis-angle非唯一坐标的简单逐元素误差 |
| U03 | prompt变长padding | 单样本与混合长度batch有效输出数值一致，padding不受关注 |
| U04 | MHA memory bias | λ=0与改memory后的普通lookup一致；手动增bias后对应g权重变大 |
| U05 | state/sink/pad映射 | state/sink中性、g偏置、pad完全不可读 |
| U06 | CFG/condition尺寸 | 不存在误把768h送进原9216/15360条件线性层 |
| U07 | 因果输入 | 改query未来，当前e/p/u/action输出不变（固定随机噪声） |
| U08 | 标签隔离 | 改gtstate/retrytag但保持输入不变，前向输出不变 |
| U09 | 失败动作mask | 掩去某步后该步误差不贡献actloss；正常接近y0仍可贡献actloss |
| U10 | selector旁路 | gate关掉某局部value后，它不经globalpayload旁路进入g；gatepattern泄漏另作诊断 |
| U11 | 全关/全padding | 可控unknown无NaN；禁止偷偷回接全prompt |
| U12 | 梯度归属 |每NEW参数属于optim且有预期梯度；e受match训练，标签无梯度 |
| U13 | prompt cache | 同rollout不重复编码；换prompt/EMA权重版本必刷新 |
| U14 | Runtime隔离 | 两env的b/attempt/log绝不串扰；reset只清相应env |
| U15 | 证据只消费一次 | 一次completion不能连跳多个g；待观测时不重复提交 |
| U16 | drop/re-localization | 失去当前条件时允许回定位，日志不自动等于currenttruth |
| U17 | train-vs-infer stage | actorforward不含oracle选择；单步和因果unroll逻辑一致 |
| U18 | 图像时间配准 | savedobs与replayedstate/act前后对应通过逐帧检查；失败触发A04 |
| U19 | checkpoint | save/load后固定输入输出一致；EMA、calibration和normalizer齐全 |
| U20 | baseline退化 | 关闭NEW机制的指定消融仍是明确variant，不悄悄变成另一算法 |
| U21 | CRPA anti-time-shortcut | progress branch改变/删除chunk ordinal、source time、action后输出不受这些字段直接影响；正常structure path仍保留它们 |
| U22 | soft monotone posterior | 小矩阵与穷举path partition/posterior数值一致；match+drop边缘概率满足守恒 |
| U23 | all-drop/constant collapse | synthetic constant embedding不能靠all-drop获得伪零目标；mass/contrastive objective产生有效惩罚 |
| U24 | pair/triple来源独立 | 同UID/同source fingerprint不能充pair或第三支持；recovery query不能进入prompt pool |
| U25 | W/P隔离 | weak_progress模式传入P/static target provider必须报错；privileged模式不得改W posterior |
| U26 | current→progress target | 改normalized episode time/GT stage不改变W target；改真实current/reference视觉/本体应改变target |

单模块小样本拟合用于验证实现，不作为最终泛化成绩。验证s/g学习时，绘图/过程任务不能只看taskID准确率。

---

## M17. 核心隐藏问题与预设处理

### M17.1 相同stageID不代表相同语义

每条prompt自己的阶段编号是局部索引。必须通过prompt具体s/g比较；跨task正负由角色/效果/过程对应决定，不能用i相等直接配对。

### M17.2 全局selector可以通过选择位置泄漏

即便payload只局部，selector产生的稀疏图案也有信息。结论应限于实际任务功能不依赖无关路径。评测需要在保留图案固定和重新选择两种条件下替换prompt内容，不靠热图或probe alone宣称无泄漏。

### M17.3 终点相同但顺序不同

如果数据组把两种任务要求混为一类，L_inv会错误抹平顺序。官方LIBERO-Gen BDDL不编码先后，顺序来自独立配置。只能根据真实taskconfiguration组织，不根据最终predicate相等自动合并。

### M17.4 稀疏因果证据漏掉短事件

正式组织已不再默认读取2s×8份RGB。短接触可能只在current2/reference之间瞬时发生，因此首先检查 native current horizon=2、reference时刻、腕部/外部相机是否真的可见，以及低维/action history能否证明持续效果。若确有可观测但被采样遗漏的短事件，再增加局部稠密短窗并单列计算开销。不能用未来画面、GT event frame或恢复成全局dense H=8视觉来补漏洞。

### M17.5 不可逆损坏和一般分支

画错不可擦除笔迹、物体掉出工作空间、抽屉卡死等不能靠回读prompt必然恢复。此类情况单独记录不可恢复/unknown，不剔除后只报“可恢复”高分，需定义可恢复性及独立验证依据。

### M17.6 旧数据observations可能泄漏动作后果

LIBERO转换代码存在post-action采图与同索引action的组合；原BPP已经使用这种releaseformat。TS-b的effect窗口必须明示实际时间，不把当前action后果伪装成执行前可用。若发现问题，保留原复现成绩，另经批准做统一修正对照，不能只改ours或隐瞒。

### M17.7 梯度和科学主张

动作/匹配/定位共享网络并不保证协同。必须比较共享g与独立控制/核验code、同参数普通auxhead、只a′或只b′、同数据BPP。若共享不起作用，先诊断，再讨论修改，不擅自删去论证难的实验。

---

## M18. 集成顺序、变更门禁与交付物

实施顺序：

```text
固定source与data manifest
    → 原生BPP复现与时间索引审计
    → tokenizer双路径 / CRPA pair-HMM / anti-shortcut单测
    → a′ structure + CRPA + b′ + c完整单batch
    → same-task独立成功prompt pair/triple来源审计
    → recovery各primitive collector/postflight与公平query-only注册
    → W-CRPA小规模可证伪训练（同时保留P upper-bound）
    → full native epochs + fixed-final EMA
    → 同任务不同realization、正常任务、失败恢复、机制消融
```

每个里程碑提交：代码diff、sourcecallgraph、测试日志、resolvedconfig、数据provenance、实际结果、不确定性与下一步授权请求。

发现差结果时按顺序核查：时间对齐→action/rotation/normalizer→data pairing/labelcoverage→mask与bias→gradient/optimizer/EMA→校准与推理状态→分布覆盖→科学假设。具体报告模板在实验文档E12。不可直接“降级成无图BPP试试”而不标注消融并征得方法变更授权。

正式模型交付必须有：

- 两个domain的训练/推理完整config和真实运行命令；
- 全部NEW模块源码，无stub/常数假实现；
- 原生与新算法的统一数据manifest与独立evaluationgroundtruth；
- 已跑unit/integration日志；
- checkpoint及normalizer/calibration/split/sourcehash；
- 失败案例、负结果、资源消耗与已批准改动记录；
- 用户确认过的A01–A06决策，不能默认用户批准未讨论的privileged训练。

---

## M19. 阅读清单与审阅深度

以下列表明确区分当前静态核查和执行前必须补全的内容。**看过函数片段不写成跑通过完整文件。**

| 组 | 本次核查内容 | 执行前补全要求 |
|---|---|---|
| BPP核心模型 | prompt_obs_encoder、transformer_decoder_with_attention、diffusion_unet_policy、主要visionencoder逻辑，已逐段追踪数据/shape/forward/loss | 本地完整读取文件及所有imports，保存callgraph；核对与固定SHA一致 |
| BPP配置/文档 | Draw、LIBERO/Gen主要model/task/modifier、README/environment、各docs | 展开Hydra最终结果，子模块与可选modifier完整阅读 |
| BPP dataset/sampler/workspace | task采样、normalizer、主要加载转换、训练回路、缓存及LR缩放 | 所有分支尤其恢复、val、DDP、poolmask在本地完整阅读运行 |
| Draw环境/生成/runner | 环境step/render/reward/save-restore，程序生成、source labels、主要runner | 完整读取utils/demo收集/所有metric聚合；运行小型无训练回放 |
| LIBERO生成/转换 | generator对象操作、stage接口、失败保留、create_dataset、配置与renderer | 数千行生成脚本所有相关分支、BDDL及子模块逐一读；未读分支不允许凭名调用 |
| VGGT | aggregator、Block、Attention、VGGT forward、训练README与license；核心交替实现已核查 | 所有导入layer/utils/依赖文件和许可证细节在本地复核；不声称审阅了所有示例资产 |
| 发布数据 | HF仓库存在、目录/文件metadata及loader契约 | **未读取完整二进制**；必须实际audit HDF5/Zarr及本地下载版本 |
| 执行状态 | 源码静态核查和PDF局部提取 | **未训练、未安装整套仿真、未报告任何实验成绩** |

用户要求完整阅读：执行AI先 `git ls-files` 产生read_manifest，对每个源码/config标注read_complete/不在执行链/未读。对于影响方法的未读文件，必须读完，不能仅用本文摘录代替。

---

## M20. 一页文字 Overview（W-CRPA最终主线）

    TRAINING: same exact task, multiple independent successful realizations
            D_a                D_b                D_c(optional)
             │                  │                  │
             └──── shared BPP vision/proprio encoder ─────┘
                             │
                ┌────────────┴────────────┐
                │                         │
     normal structure path         anti-shortcut progress path
     vision/proprio/action         vision/proprio content only
     + chunk/order encodings       no action / no source time / no chunk ordinal
                │                         │
     Chunk↔Global + selector              ▼
     + predicted boundaries          ProgressStateEncoder
                │                    Z_a,Z_b,Z_c
                │                         │
                │                 Soft monotone pair-HMM
                │                 match/drop posterior M
                │                         │
                ├──── L_req ◀─────────────┤
                ├──── L_boundary^W ◀──────┤
                │                         └──── L_prog / cycle
                ▼
     S_D=[s0,g0,s1,...,sJ]  (single test prompt encodes once and caches)

    QUERY TRAIN/INFERENCE
     current native RGB/proprio horizon2 ────────────────┐
     one real past comparison reference + lowdim/actions │
                             │                           │
                             ▼                           ▼
                    current progress z_t          Execution Evidence e_t
                             │                           │
     prompt progress Z_D + predicted state support      │
                             │                           │
                      W soft state target                │
                             │                           │
                         State Locator p_t        g_i + e_t → Verifier u_t,i
                             │                           │
                             └──────── soft progress belief b_t ───────┐
                                                                      │
                              disagreement: no progress commit         │
                              effect+locator agree: discrete commit    │
                                                                      ▼
                                                         beta_t requirement priority
                                                                      │
     native current tokens ─query→ BPP Transformer decoder ←memory─ S_D
                                                                      │
                                                        [current, lookup] flatten
                                                                      │
                                                        original FiLM-CNN diffusion
                                                                      │
                                                       predict16 / execute12
                                                                      │
                                                       observe actual new effect

训练时 CRPA 给 Locator/Verifier/Boundary 的 W target全部 stop-gradient；actor lookup仍用模型自身 prediction-owned soft progress，避免teacher stage进入控制。Recovery query不作为prompt；它提供“动作发生但progress未推进 / 不同纠正动作后progress推进”的关键反事实。最终模型选择固定为最后一个EMA checkpoint，VAL只对该固定模型做运行分数校准。


## M21. 最后一轮接口核验补充：避免代码“看似接上”

### M21.1 原 compute_loss 返回标量

固定BPP源码中 `DiffusionUnetPolicy.compute_loss(batch)`返回一个标量Tensor，`forward(batch)`直接转发它。新policy要保持训练workspace期望的返回契约：返回总标量loss，辅助项可通过显式的日志接口/metadata单独取出。**不能直接改成 `(loss, diagnostics)` 或dict而不修改并测试调用方。**

原 `predict_action` 返回 `action`、`action_pred` 和 `obs_encoder_metadata`。新诊断建议放入metadata，避免runner的`dict_apply(...detach...)`碰到Python字符串/对象。若返回`RuntimeState`对象，必须在runner外维护，不能把不可Tensor化对象混进原动作dict。

### M21.2 原 prompt/reset 调用名

上游真实policy方法是 `prompt(prompt_dict)` 与 `reset(action_exec_horizon=None)`；其内部先normalize prompt再调用obs_encoder.prompt。本文伪代码的`set_prompt/reset_episode`是新封装语义，**不能直接认为原生方法同名**。最安全的集成是新policy实现/继承真实prompt/reset方法，并在内部调用新结构cache和runtime管理。

### M21.3 真正的 optimizer 覆盖

原get_optimizer将`self.model.parameters()`与`obs_encoder.get_optim_groups(...)`合并。若new locator/verifier位于policy上层而不属于obs_encoder，它们不会自动进入已有paramgroups。必须显式加入，按parameter id去重，并使用原验证器检查全部trainableparams。

### M21.4 predicted J 与评测时序

阶段数量和边界是模型输出，training sidecar只是监督；metrics评估需用独立时间窗口mapping处理少分/过分情况。不允许把每个预测节点强行对应到任意GT直到看起来准确。report至少包括missed/extra boundaries与匹配coverage。

### M21.5 绘图原指标的精确定义

原`compute_draw_distance_points`是两项**非平方**最近邻欧氏均值之和，不再除2；空集返回inf。`DrawEnv.compute_reward`对board旋转补偿后取该距离的负值，`center=False`。主实验复用原函数，同时额外报告干预后finalerror与过程保持；不能自行换成平方Chamfer或对齐平移后更小的数值。

---

## M22. 可追溯源码与资料索引

正文中的 `[Bxx/Cxx/Dxx/Rxx/Vxx/Px]` 对应以下条目。GitHub文件链接固定到已核查commit；HF数据与外部论文另记revision。路径来源与NEW实现分开。凡本地目录、CLI或签名与此处不一致，先报告，不猜测修正。

| ID | 固定来源 | 用途及审阅范围 |
|---|---|---|
| B01 | [BPP prompt tokenizer / encoder](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/prompt/prompt_obs_encoder.py) | a/b、action flatten、sinks、cache、输出拼接 |
| B02 | [BPP TransformerDecoderWithAttention](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/common/transformer_decoder_with_attention.py) | 已有 memory_mask→MHA 通路，不能重写后遗失mask |
| B03 | [BPP DiffusionUnetPolicy](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/policy/diffusion_unet_policy.py) | loss标量、epsilon目标、input_pertub、normalizer与接口断言 |
| B04 | [BPP ConditionalUnet1D](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/diffusion/conditional_unet1d.py) | FiLM-CNN、condition和timeembedding |
| B05 | [BPP TransformerObsEncoder](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/vision/transformer_obs_encoder.py) | CLIP/timm特征、modality/augmentation、patch适配限制 |
| B06 | [BPP prompt utilities](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/utils/prompt_util.py) | PromptActionChunker、padding与promptcollation |
| B07 | [BPP sampler](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/common/sampler.py) | task/prompt/query抽样、原始索引与history长度 |
| B08 | [BPP TrainPolicyWorkspace](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/workspace/train_policy_workspace.py) | Accelerate、LR×worldsize、EMA、groupbatch、checkpoint |
| B09 | [DrawImageDataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/dataset/draw_image_dataset.py) | Zarr读取、trainingdemo cap、原生normalization |
| B10 | [LiberoReplayImageDataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/dataset/libero_replay_image_dataset.py) | HDF5转换、字段筛选、rot6D、图像flip、cache |
| B11 | [BPP normalizer](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/common/normalizer.py) | 现有归一化接口，必须保留实际参数 |
| C01 | [Pair prompt encoder config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/model/obs_encoder/pair_prompt_encoder.yaml) | d768、视觉backbone和模块组合 |
| C02 | [Prompt diffusion U-Net config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/model/prompt_diffusion_unet.yaml) | flatten_output及obsencoder设置 |
| C03 | [Base diffusion U-Net config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/model/diffusion_unet_base.yaml) | DDIM50/16、epsilon、CNN维度与input_pertub |
| C04 | [Draw BPP training config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/draw_policy_dunetp.yaml) | batch200、40epochs、LR、EMA、modalityposfalse |
| C05 | [Draw task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/draw.yaml) | 动作3、obs/exec/horizon、任务与runner设置 |
| C06 | [LIBERO BPP training config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/libero_policy_dunetp.yaml) | batch100、sinks、LR、clip、prompt输入 |
| C07 | [LIBERO default task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/libero_defaults.yaml) | 动作10、两相机、proprio、history与runner |
| C08 | [Combination task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/liberogen_spatial_combination.yaml) | train inverse/test selected views |
| C09 | [Chain task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/liberogen_goal_chain.yaml) | first/second/chain训练混合与test |
| C10 | [Combination modifier](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/modifiers/libero/liberogen_spatial_combination.yaml) | epoch/rollout/checkpoint实际覆盖 |
| C11 | [Chain modifier](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/modifiers/libero/liberogen_goal_chain.yaml) | epoch/rollout/checkpoint实际覆盖 |
| C12 | [Draw base config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/draw_policy_base.yaml) | eval_test monitor及配置合成 |
| C13 | [Policy base config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/policy_base.yaml) | workspace/EMA/W&B、训练公共设置 |
| D01 | [Environment](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/environment.yml) | 依赖版本，不能自动换最新版 |
| D02 | [DrawAnything-Sim documentation](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/docs/drawanything_sim.md) | 真实下载/训练/评估CLI和发布文件名 |
| D03 | [LIBERO-Gen documentation](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/docs/liberogen.md) | views、生成器、HDF5/BDDL差异、真实CLI |
| D04 | [LIBERO documentation](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/docs/libero.md) | 子模块安装、原任务、收集与路径配置 |
| D05 | [BPP README](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/README.md) | 仓库组织、安装与发布范围 |
| D06 | [Submodules](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/.gitmodules) | LIBERO、ICRT和real-env实际子模块 |
| R01 | [DrawEnv](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env/draw/draw_env.py) | step/render/reward、save/restore、保持cursor的rollback |
| R02 | [Draw utilities](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/utils/draw_util.py) | 准确Chamfer定义、target读取、可视化 |
| R03 | [LIBERO demonstration generator](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/generate_demonstrations.py) | TaskDemonstrationGenerator、真实控制接口、keepfailures；大型文件需补全本地全读 |
| R04 | [LIBERO create_dataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/create_dataset.py) | step后obs、前5skip、末步rewards/dones=1的风险 |
| R05 | [LIBERO regenerate_dataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/regenerate_libero_dataset.py) | 重渲染/数据生成需沿用真实逻辑并审计 |
| R06 | [Draw runner](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env_runner/draw_runner.py) | exec12、save/restore、静止早停、评估与cache |
| R07 | [LIBERO runner](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env_runner/libero_image_runner.py) | 环境初始化、action转换、原生rollout |
| R08 | [LIBERO environment wrapper](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env/libero/env_wrapper.py) | ControlEnvForRunner、camera_depths与controller |
| R09 | [Procedural Draw generator](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/draw/procedural_generate_drawings.py) | 图形部件、penup变式、输出labels、内部part索引 |
| R10 | [LIBERO generation spec](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/generate_demonstrations_configs/generate_spec.yaml) | grasp/place/waypoint变式参数 |
| R11 | [LIBERO task generator](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/gen_extra_libero_envs.py) | BDDL、views、任务metadata；大型脚本未称全行审计 |
| R12 | [Link generation outputs](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/link_generated_demonstrations.py) | 链接/复制与清缓存的副作用 |
| R13 | [Draw official experiments](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/experiments/draw_sim/baselines_and_ablations.sh) | 正式原生模型与消融命令 |
| R14 | [Combination official experiments](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/experiments/libero/liberogen_spatial_combination.sh) | 原生设置复现入口 |
| R15 | [Chain official experiments](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/experiments/libero/liberogen_goal_chain.sh) | 原生设置复现入口 |
| V01 | [VGGT Aggregator](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/aggregator.py) | Frame/Global交替、输入维度、reference tokens和无mask限制 |
| V02 | [VGGT Block](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/layers/block.py) | 可复用的attention/FFN/LayerScale组织 |
| V03 | [VGGT Attention](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/layers/attention.py) | SDPA接口、forward(x,pos)、不能假设支持paddingmask |
| V04 | [VGGT main model](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/vggt.py) | 几何预测模型不是多模态机器人编码器 |
| V05 | [VGGT training instructions](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/README.md) | 官方finetune对象，不等于机器人训练方案 |
| V06 | [VGGT license](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/LICENSE.txt) | 复用前连同文件头声明核查 |
| P1 | [BPP 用户提供论文（arXiv 2606.30457v1）](https://arxiv.org/abs/2606.30457) | §3.3/图2：原架构；图5：扰动跟踪；附录E：LIBERO-Gen；附录H：模型设置。用户PDF为本次事实依据。 |
| P2 | [VGGT: Visual Geometry Grounded Transformer](https://arxiv.org/abs/2503.11651) | 交替attention的研究来源，不等于必要/冗余分解。 |
| P3 | [Learning Sparse Neural Networks through L0 Regularization](https://arxiv.org/abs/1712.01312) | hard-concrete gate的机制来源；本文网络和任务目标为NEW设计。 |
| P4 | [Drop-DTW](https://arxiv.org/abs/2108.11996) | 允许drop的有序对齐，不保证effect语义或因果正确性。 |
| P5 | [Diffusion Policy official project](https://diffusion-policy.cs.columbia.edu/) | 动作扩散基础，不据此声称自动避障/恢复。 |
| HF1 | [Draw data](https://huggingface.co/datasets/austinpatel/drawanything_sim) | metadata/docs核查；没有声称二进制全集已读取。 |
| HF2 | [Combination HDF5 data](https://huggingface.co/datasets/austinpatel/libero_gen_spatial_combination_hdf5) | metadata核查；按本地实际manifest确定下载版本。 |
| HF3 | [Chain HDF5 data](https://huggingface.co/datasets/austinpatel/libero_gen_goal_chain_hdf5) | metadata核查；不能混用OpenPI/LeRobot转换版。 |
| HF4 | [Draw official checkpoints](https://huggingface.co/austinpatel/drawanything_sim) | 供原生复现，不声称本次已跑。 |
| HF5 | [Combination official checkpoints](https://huggingface.co/austinpatel/liberogen_spatial_combination) | 同上。 |
| HF6 | [Chain official checkpoints](https://huggingface.co/austinpatel/liberogen_goal_chain) | 同上。 |

这些链接证明源码/论文对应关系，不证明代码在用户机器可直接运行，也不证明新增方法已经有效。未确认的二进制数据、API分支、标签质量、资源与科学设定仍按文首规则处理。

**文档执行总原则：充分阅读、直接复用、完整实现、真实验证；不确定先讨论，失败先诊断，改变大方法必须先获用户确认。**
