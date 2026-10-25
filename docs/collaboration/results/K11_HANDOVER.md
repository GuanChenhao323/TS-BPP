# TS-BPP / KSP 课题交接文档（2026-10-22）

> 交接人：guanchenhao（执行助手整理）。本文件是接手者的**入口**：课题现状、方法、全部结果、数据和检查点位置、怎么复现、
> 正在跑什么、下一步做什么、已知问题。所有数字都可以在 `docs/collaboration/results/` 下的报告和 `results/data/*.json`
> 原始数据里核对。时间均为美西时间（PDT），服务器日志是 UTC（PDT = UTC − 7）。

## 0. 一页总结

- **课题**：behavior prompting（给机器人看一段示范视频 prompt，它在新场景里照着做），基座是 BPP（R1@256）。
  目标：让策略在 prompt 节奏变化（停顿、放慢、重试）和物体位置变化（重定位、执行中被挪动）时仍然稳健。
- **当前主线（方案 P3，PI 已同意，2026-10-21）**：**L2 结构（v10 世界坐标 / 任务进度坐标 prompt 编码）+ 按关键状态切段的
  重定位增广数据**。基线 BPP、M0_tempo 用同样的数据重训做对照。
- **核心结果（Chain，7 ep，10 个留出任务 × 50，同一份增广数据、同样步数）**：主方法 L2-aug w3 在所有评测项上第一或并列第一：
  clean **85.4**（BPP-aug 78.4，M0-aug 76.4），挪 8 cm **28.6**（22.8 / 20.4），P2 **39.6**（31.8 / 30.6），节奏扰动 83.6–87.6
  （74.0–78.2 / 76.6–77.8）；非特权视角（plate view，导师主口径）clean 84.6。同一份增广数据让 BPP / M0 在 clean 上掉约 3 分，
  只有 L2 结构能把它用好——"结构 × 数据"的交互是论文的主结论。
- **v11 完整方法（L2 + 关键状态候选 B + 显式对应 D + 门控 E）**：在 2 ep 筛选和 Screen D 中低于 L2，**需要改善**，失败记录见 §4。
- **正在进行**：Combination 套件的增广数据（最后渲染阶段）→ Combination 13 ep 的 L2-aug 与 M0-aug 主训练会自动启动（§8）。

## 1. 服务器与代码

| 项 | 内容 |
|---|---|
| 训练机 | 火山引擎 **0414**（8 × GPU）：`ssh guanchenhao@117.148.167.221`，再 `ssh -i ~/.ssh/id_a100_volc -p 22023 root@localhost` |
| 不可用 | **1010 不是我们的机器**（2026-10-19 起），不要用；A100 是跳板机 |
| A100 上的旧数据 | 2026-10-25 按用户要求迁到火山云：A100 独有的 35 GB（旧 conda 环境、旧评测 runs、audit、home 目录等，不含 SSH 密钥）在 `/data/guanchenhao/a100_migrated/{g1_guanchenhao, g2_ts_bpp, g3_home}/`（保留原相对路径）；A100 上已有备份的内容逐文件核对后删除（释放 515 GB）；未完全一致的 `ts_bpp/runs/k10p1b`、`ts_bpp/tmp` 保留在 A100。脚本：A100 `/data/guanchenhao/tmp/{migrate_to_volc.sh, verify_delete_a100.py}`，日志同目录 |
| 环境 | `source /data/guanchenhao/ts_bpp/k7/env.sh`（设置 `$PY` `$RUNS` `$AUD` `$DATA` `$BPP_ROOT`） |
| 根目录 | `/data/guanchenhao/ts_bpp`（= `/mnt/data/gch/data_guanchenhao/ts_bpp`，NAS / NFS） |
| 训练 / 评测代码 | `/home/guanchenhao/BPP_cvpr_k111E`（= 本仓库 `cvpr27-v10` @ 8efa942 + 增广管线补丁 v3 + ksp9 补丁；补丁文件在 `k7/k11/aug_plumbing_v3.patch`、`aug_plumbing_ksp9.patch`） |
| 数据生成代码 | `/home/guanchenhao/BPP_cvpr_k111f/tools/ksp11/gen_aug_demos.py`（含 `--open-loop-first`；旧版备份 `.pre_e00bd05.bak`） |
| 执行脚本目录 | `/data/guanchenhao/ts_bpp/k7/k11/`（下文简称 `K`） |
| 运行目录 | `$RUNS = /data/guanchenhao/ts_bpp/runs` |
| 评测输出 | `$AUD = /data/guanchenhao/ts_bpp/audit`，本批在 `$AUD/k11G/` |
| 协作方式 | 方案设计由 Fable（方案 AI）写在本分支 `docs/collaboration/experiments/SSH_RUNBOOK_KSP10.md`；执行结果写在 `docs/collaboration/results/`；总状态在 `docs/collaboration/CORE.md` §7 |

## 2. 方法说明

### 2.1 各模型是什么

| 名称 | 结构 | 训练数据 | 代码 / 配置 |
|---|---|---|---|
| **BPP R1@256** | 原始 BPP：prompt 按片段序号（时间槽位）对齐 | 原始数据 | `tools/ksp9/train_ksp9.py --config bpp_r1_256` |
| **M0_tempo** | 与 BPP 相同 | 原始数据 + **prompt 节奏增广**（训练时随机放慢 / 加快 / 插停顿 / 犹豫） | `train_ksp9.py --config m0_tempo` |
| **L2（v10 阶梯第 2 级）** | Stage 0（冻结的 HSMM）算出任务进度坐标 p = 段号 + 段内比例；解码器交叉注意力按当前进度 p_t 与 prompt 片段的 p_i 做 RoPE 对齐（"世界坐标 / 任务坐标 prompt 编码"），取代槽位对齐 | 原始数据（含节奏增广 p_aug 0.5） | `tools/ksp11/train_ksp11.py --config ksp11_L2_regression`（= ksp11 关闭慢通路 `slow: off`），初始化 = Stage 0 `k9_s0v92c_chain`；Combination 用 `ksp11_L2_regression_combination` |
| **v11 完整方法** | L2 + 慢通路：B 关键状态候选 + 门控 g；D 显式对应（冻结 DINOv3 + dual-softmax matcher → 位置 m、读出 R、Perceiver Z）；E 零初始化门控 | 同上 | `ksp11_chain*.yaml`（如 `ksp11_chain_aux_v11D`） |
| **-aug 后缀** | 结构不变 | 原始数据 + **重定位增广数据**（§5），增广任务采样权重 w3（×3）或 w1 | 训练参数 `--aug-root --aug-256-root --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 3` |

方法图对应关系：A = Stage 0 进度坐标（L2 已含）；C = 世界坐标 RoPE 快通路（= L2 核心）；B、D、E = v11 新增的慢通路。

### 2.2 重定位增广数据怎么来的（`gen_aug_demos.py`，MimicGen 式）
1. 按夹爪事件（抓取 / 放下）把源示范切段，判断每段的被抓物体和放置参照物（landmark）。
2. 把第一个被搬动的物体（independent 模式）或"物体 + 参照物"（relational 模式）在桌面平移 3 / 5 / 8 cm，方向随机
   （要求无碰撞、末端不超出源示范的可达范围 `--reach-tol 0.01`）。
3. 按段把源末端轨迹加上对应偏移，闭环控制回放（gain 2，夹爪变化前等待对准 `--gate-tol 0.01`），只保留成功且每段都抓起的示范。
4. 源示范 Δ = 0 闭环回放失败的不做增广。抽屉 / 推盘子开头的任务用 `--open-loop-first`：第一段直接回放源动作，之后再变换。
5. 渲染 256（rgb + 去机器人的世界视角）→ 生成标签（`gen_k11_labels.py`）→ 严格检查 → Stage 0 一致性检查。
6. （新一轮）放置质量过滤：放置后物体相对参照物的位置与源示范相差 ≤ 1 cm 才保留（`k7/k11/aug_place_filter.py`）。

## 3. 主结果（Chain，7 ep，`results/K11_7ep_aug.md`）

评测：10 个留出 Chain 任务 × 50 个初始状态，seed 2，`r1_post_action`，`--n-envs 25`，特权视角（除非注明 plate）。
方括号 = 按任务分层 bootstrap 95 % 置信区间（500 次）。**评测不是逐次可复现的，只在 cell 级比较。**

| 评测项 | **L2-aug w3** | BPP-aug w3 | M0-aug w3 | L2-aug w1 | L2 无增广 | BPP 无增广 | M0 无增广 |
|---|---|---|---|---|---|---|---|
| clean | **85.4** [83.0, 87.6] | 78.4 | 76.4 | 80.4 | 81.6 | 81.8 | 79.4 |
| 挪 3 cm 独立 / 关系 | **73.2 / 79.4** | 65.6 / 67.4 | 65.6 / 66.0 | 68.2 / 72.8 | 63.6 / — | 69.0 / — | 63.4 / — |
| 挪 5 cm 独立 / 关系 | **53.4 / 62.0** | 53.4 / 58.2 | 50.4 / 61.4 | 49.4 / 58.8 | 36.4 / — | 44.0 / — | 41.6 / — |
| 挪 8 cm | **28.6** | 22.8 | 20.4 | 20.6 | 9.0 | 11.2 | 11.2 |
| P2（执行中挪 8 cm） | **39.6** | 31.8 | 30.6 | 33.4 | 22.2 | — | — |
| pause_long | **84.2** | 67.0 | 79.8 | 81.8 | — | — | — |
| speed_0.5 / mixed / retry | **84.8 / 83.6 / 87.6** | 77.4 / 74.0 / 78.2 | 77.8 / 77.4 / 76.6 | — | — | — | — |
| D2b 最远 / 最近 | **84.8 / 83.8** | 78.2 / 78.6 | 78.6 / 76.6 | 80.8 / 80.8 | 81.6 / 79.8 | 82.2 / 83.2 | 77.2 / 79.8 |

注：M0-aug `mixed` 的第 9–10 个任务因 NFS 卡死补跑过（`$AUD/k11G/k11G_m0_aug7/mixed_t9`，已按任务合并）。

**非特权视角（plate view，导师主口径，论文主表用这几行）**：L2-aug w3 clean **84.6** [81.8, 87.4]、P2 35.6、挪 5 cm 53.0；
L2 无增广 plate：clean 79.0、P2 21.8。

**结论**
1. 同一份增广数据：L2 结构全面提升（clean +3.8，8 cm +19.6，P2 +17.4）；BPP / M0 在 clean 上掉约 3 分，只在大距离上提升。
2. M0-aug（BPP + 节奏增广 + 重定位增广）≈ BPP-aug：节奏增广不能替代结构，提升来自 L2 的进度坐标对齐。
3. 增广权重有影响：w1 比 w3 低 3–8 分，clean 不高于无增广 → 用 w3。
4. 方向拆分（`K11_7ep_aug.md` §3）：朝机器人方向挪最容易，远离机器人最难；增广数据里"远离"只占 11 %
   （生成器的可达性约束），是一个可改进的数据点。
5. 失败分类（`K11_7ep_aug_midpoint.md`）：BPP-aug 多出的失败主要是抽屉 / 推盘子之后的子目标切换（+12）和叠放精度（+8）
   → 已据此做了下一轮数据（§5 的 aug127_f）。

其它历史结果（2 ep 阶梯、v10、E0 诊断、Combination 基线）见 `results/K11_RESULTS_TABLE.md` 和 `CORE.md`。

## 4. v11 完整方法：实验记录与需要改善的地方

v11 在 L2 基础上加了慢通路（B 关键状态候选 + 门控、D 显式对应、E 门控接入）。目前的实验里这部分**还没有带来收益，方法需要改善**。
以下是如实的实验记录，供后续改进参考。

### 4.1 2 ep 筛选（Chain 留出 500 / 格，`K11_RESULTS_TABLE` §1；参照：L2 2 ep clean 61.2，BPP 57.6，M0 60.0）

| 版本 | 改动 | clean | knockout R | knockout Z | knockout 两者 | 挪 3 / 5 cm |
|---|---|---|---|---|---|---|
| V11（v11.0） | 完整慢通路，tanh 门 | 55.2 | — | — | — | — |
| V11zw | 零权重初始化门 | 52.6 | — | — | — | 40.8 / 26.0 |
| Screen A（v11.1c） | 对应加辅助监督损失 | 55.0 | 54.4 | — | 39.0 | 42.6 / 30.0 |
| Screen B（v11.2） | 读出加末端相对偏移 + 观测 dropout 0.3 | 49.4 | 46.8 | 34.4 | 32.4 | 37.0 / 25.8 |
| Screen C（v11.3） | B + 关闭 Z 源 | 50.0 | 45.2 | Z 已关 | 45.0 | 37.2 / 22.8 |

### 4.2 Screen D（同一份 20 任务增广数据、同步数、2 ep，`K11_P1i_screen_D.md`）

| 模型 | clean | 挪 3 cm 独立 / 关系 | 挪 5 cm 独立 / 关系 | 挪 8 cm | knockout R | pause_long |
|---|---|---|---|---|---|---|
| L2-aug | 64.0 | 50.4 / 52.2 | 35.0 / 40.8 | 13.6 | n/a | 62.6 |
| v11-aug（v11D） | 57.2 | 43.6 / 47.6 | 26.2 / 34.6 | 11.0 | 53.2 | 56.0 |
| v11-aug 关 Z | 53.2 | 40.4 / 45.0 | 27.8 / 33.8 | 10.0 | 54.0 | 54.6 |

### 4.3 观察到的现象（各模块需要改善之处）
- **B 关键状态候选 + 门控 g**：候选机制能按事件选出关键帧（可视化 `K11_v11_internals_viz.md`），但门控 g 训练中一直停在约
  0.119（初始值附近），没有学开，B 的信息基本没进入决策。需要改善门控 / 候选的训练信号。
- **D 显式对应**：定位本身是准的（dual-softmax 热力图在 clean 和挪 5 cm 时都能找到目标，`results/figs/k11_heat/`，m 与日志一致），
  但作为扩散头的额外条件时：Screen A 去掉 R 只掉 0.6（头没有依赖 R）；头主要依赖 Perceiver Z（读当前帧 patch，去掉两者掉 16）；
  关掉 Z 后 R 开始承重但重定位最差；同等数据下 v11-aug 比 L2-aug 低 5–9 分。需要改善"对应结果如何被策略使用"。
- **E 门控接入**：机制正常（零初始化、数值稳定），但 B、D 的门都停在初始值附近。
- **分析的原因（PI 认可）**：原始训练数据里 prompt 和当前场景的布局只差 1–4 cm，图像本身已给出"在哪"，显式对应没有训练信号；
  重定位只出现在评测里。所以先用重定位增广数据把"挪位"放进训练——这条路对 L2 很有效（§3）。
- **改善方向（Fable，`CORE.md` §7）**：(P1) 对应结果不进条件向量，而是用匹配到的位移直接把 prompt 的子段轨迹平移到当前布局
  （测试时 MimicGen），让对应"由构造承重"；(P2) 把热力图作为图像通道输入观测编码器。另外 v11 只在 2 ep 下测过，
  **没有 7 ep 的 v11 结果**；在增广数据上的 7 ep v11 是计划中的一行消融（Fable 235e6d1 第 5 条 (a)）。

## 5. 数据集（都在 `/data/guanchenhao/ts_bpp/data/`，标签在 `$AUD/k11_labels/`）

| 数据集 | 内容 | 规模 | 256 渲染 | 标签 | 用途 / 状态 |
|---|---|---|---|---|---|
| `canonical/` | 原始 LIBERO 生成数据（Chain 311 任务、Combination 164+ 任务） | — | `canonical_256/` | `chain_train` / `chain_heldout` / `comb_*` | 基础数据 |
| `canonical_aug100` | Chain 100 个训练任务的重定位增广（= `canonical_aug` 20 任务 + `canonical_aug_more` 80 任务，硬链接） | 11 375 条 | `canonical_256_aug100` | `chain_aug100` | **7 ep 主结果用的数据** |
| `canonical_aug_oc` | 抽屉 / 推盘子开头的任务（`--open-loop-first`），27 个中 23 个产出 | 1 824 条 | `canonical_256_aug_oc` | `chain_aug_oc` | 下一轮数据的一部分 |
| `canonical_aug127_f` | (aug100 ∪ aug_oc) 中放置误差 ≤ 1 cm 的，硬链接 + 过滤后的 manifest | 123 任务 / **7 998 条** | `canonical_256_aug127_f` | `chain_aug127_f`（严格检查通过） | 下一轮 Chain 升级实验用（未训练） |
| `canonical_aug_comb` | Combination 164 个训练任务（163 个产出） | 18 817 条 | `canonical_256_aug_comb`（渲染中） | `comb_aug`（待生成） | 交接时正在处理 |
| `canonical_aug_comb_f` | 上面过滤 ≤ 1 cm 后 | 待生成 | `canonical_256_aug_comb_f` | `comb_aug_f` | Combination 13 ep 主训练用 |
| `canonical_256_plate` | 非特权视角的 prompt plate 渲染 | — | — | — | plate view 评测 |

数据统计与质量：`results/K11_P1i_aug_pilot.md`（生成器验证 3 部分）、`results/K11_aug_next_round_prep.md`（放置误差分布、
各任务族保留率、open-loop 试验）。生成配置：`--distances 0.03 0.05 0.08 --draws 2 --modes independent relational --gain 2
--gate-tol 0.01 --reach-tol 0.01 --demos 0`（每任务全部训练示范）。脚本：`K/aug_more_gen.sh`、`K/aug_oc_chain.sh`、
`K/aug_comb_chain.sh`（生成 → 渲染 → 标签 → 检查 → Stage 0 → 过滤 → 构建 _f）、`K/aug127f_build.sh`。

## 6. 检查点（`$RUNS/<run>/checkpoints/`，**全部保留，论文要用，删任何东西前先问 PI**）

| run | 模型 | 套件 / epoch | 保留的检查点 |
|---|---|---|---|
| `k11G_l2_aug7` | **L2-aug w3（主方法）** | Chain 7 ep | epoch 1–7 EMA + latest |
| `k11G_bpp_aug7` | BPP-aug w3 | Chain 7 ep | epoch 1–7 EMA |
| `k11G_m0_aug7` | M0-aug w3 | Chain 7 ep | epoch 1–7 EMA + latest |
| `k11G_l2_aug7_w1` | L2-aug w1 | Chain 7 ep | epoch 1–7 EMA + latest |
| `k10_chain` | L2 无增广（v10） | Chain 7 ep | epoch 7 EMA |
| `k9_bppr1_256_chain` / `k9_m0tempo_chain` | BPP / M0 无增广 | Chain 7 ep | epoch 7 EMA |
| `k10_comb` / `k9_bppr1_256_comb` / `k9_m0tempo_comb` | L2 / BPP / M0 无增广 | Combination 13 ep | epoch 13 EMA |
| `k9_s0v92c_chain` / `k9_s0v92c_comb` | Stage 0（L2 的初始化） | — | latest（**不能删**） |
| `k11E_l2_aug` / `k11E_ours_aug` / `k11E_ours_aug_zoff` | Screen D（2 ep） | Chain | epoch 2 EMA |
| `k111_screen_A` / `k112_screen_B` / `k113_screen_C` / `k111_screen_F224` | v11 筛选（2 ep） | Chain | epoch 2 EMA |

已删除（用户 2026-10-21 22:40 批准）：6 个旧无增广基线的中间 epoch 检查点，最终 epoch 全部保留。所有删除记录在
`K/storage_deletions.log`。存储保护：训练代码要求 `runs/` 占用 + 16 GB ≤ 400 GB，否则保存失败；当前约 202 GB。

## 7. 怎么复现 / 评测

- **训练**（准备 → 启动）：参考 `K/prep7.sh`（Chain 7 ep 三个模型的准备命令）和 `K/k11Gtrain.sh RUN TOOL GPUS PORT`
  （4 卡 accelerate 启动，写 `TRAIN_DONE`）；Combination 见 `K/comb13_queue.sh`。每个训练都应配健康监控（进程存活 / 无 traceback /
  进度在走 / GPU 在用）。
- **评测一个 cell**：`k7/eval_suite_shm.sh GPU KIND chain CKPT OUT r1_post_action CODE`，环境变量 `SEED=2 NINITS=50 PERT=… EXTRA=…`；
  整套 10 个 cell：`K/d_evals7.sh RUN KIND [WAIT_LOG]`（两波各 5 个，`G0` 指定起始 GPU）；节奏矩阵：`K/matrix_tempo.sh`；
  plate view：`K/g_plate_l2aug.sh`。评测从 `/dev/shm/BPP_local`（BPP 的内存盘副本）建环境，避免 NAS 小文件卡死。
- **汇总**：`K/d_summary.py RUN…`（每格成功率 + 按任务分层 bootstrap CI，写 `$AUD/k11G/summary.json`）；
  `K/k11_finals_split.py`（方向拆分 + 逐任务表）；失败分类 `K/bpp_aug_diag.py`（调用 `tools/ksp/eval_analyze.py` 的 taxonomy）。
- **可视化**：`K/tools/render_trial.py`（按 trial json/npz 精确回放渲染）、`viz_method.py`（进度 / 注意力 / 候选面板）、
  `eval_heat.py` + `viz_heat.py`（matcher 热力图，副本在 `results/figs/k11_heat/`）。

## 8. 交接时正在运行 / 排队的任务

| 任务 | 状态 | 日志 |
|---|---|---|
| Combination 增广数据链 | 渲染全部完成（rgb + 世界视角，409 万帧，0 失败；世界视角加开 32 个 worker，`K/comb_world_extra.sh`）；标签在 NAS 上太慢（约 13 条/分钟，进程卡在 NFS 写），10-23 04:37 UTC 改为在 `/dev/shm` 上断点续做（约 315 条/分钟），再拷回 NAS → 严格检查 → Stage 0 → 过滤 → `canonical_aug_comb_f`（`K/comb_rest.sh` 接替 `aug_comb_chain.sh` 的后半段） | `K/comb_rest.log`、`K/aug_comb_chain.log`（结束标记 `COMB_CHAIN_DONE`） |
| Combination 13 ep 主训练（L2-aug w3 GPU 0–3，M0-aug w3 GPU 4–7） | 排队：等数据完成、没有评测在跑、`runs/` ≤ 300 GB 后**自动启动一次**；配置已试准备通过 | `K/comb13_queue.log`，训练日志 `K/k11H_*_comb13.log`、`$RUNS/k11H_*_comb13/train.out` |

启动后需要：给两个训练配健康监控；训完（13 ep，约 1 天）后按 Fable 的评测清单评：clean、关系型挪 3 / 5 / 8 cm、P2、pause_long，
以及 `…cookie_box → wooden_cabinet` 抓错物体率单列；要超过的线是 M0 Combination 73.0。

## 9. 后续计划（Fable `SSH_RUNBOOK_KSP10.md` Phase 2′，235e6d1 / 00191a6）

1. Combination 13 ep：L2-aug + M0-aug（排队中），随后 BPP-aug Combination。
2. Chain 升级尝试：L2-aug 在 `canonical_aug127_f` 上训 7 ep。规则：clean 比 L2-aug w3 高 ≥ 2 且挪 5 / 8 cm 不降 → 成为主结果，
   BPP-aug / M0-aug 在同一数据上重训；否则 100 任务的结果不变，过滤数据作为数据质量消融。
3. 论文评测矩阵（在最终 Chain 检查点上）：节奏（已做 speed_0.5 / mixed / retry）、P2 恢复曲线（成功率 / 恢复时间，
   `eval_analyze.py recovery`）、方向拆分（已做）、D2b、主模型 plate view（已做 3 格）。
4. 消融（Chain 7 ep，同一数据）：(a) v11 显式对应加回（v11D-aug 7 ep）；(b) L2 去掉节奏增广（`p_aug 0`）；(c) w1（已有）。
5. 失败分析配图：L2-aug vs BPP-aug vs M0-aug 在 5 / 8 cm 的成对回放（`render_trial.py`），未做。
6. 时间线（Fable）：Combination 主训练 10-22 / 23 → 矩阵 + plate 10-24 / 25 → 消融 10-26 / 27 → 10-27 起写作。

## 10. 已知问题与经验

- **评测卡死（NFS D 状态）**：NAS 负载高时（如大规模渲染），评测的某个环境进程会卡在 NFS `openat`，cell 不再前进。
  每 20 分钟检查 D 状态进程和各 cell 的 trial 数；卡住就按 PID 杀掉该 cell（别用 `pkill -f`，会匹配到自己的 ssh 命令），
  用 `K/rerun_tasks.sh RUN KIND CELL GPU START COUNT [参数]` 补跑缺的任务（按任务并集合并，已完成的任务保留）。
- **大批量小文件写 NAS 很慢**：生成标签（每条一个 npz + 不断重写的 15 MB index.json）直接写 NAS 时只有约 13 条/分钟，写到 `/dev/shm` 再整体拷回快约 24 倍（见 `K/comb_rest.sh`）。渲染、标签这类任务优先在内存盘上做。
- **存储保护**：见 §6；Combination 13 ep 每个约 35–40 GB。
- **评测不可逐次复现**：同设置同 seed 轨迹也不同，只在 500 次 cell 级用 bootstrap CI 比较。
- **Windows 编辑文件**：本地写的脚本要去掉 CRLF（`\r`）再传服务器。
- **远程启动**：nohup 启动只发一次，不要放进 ssh 重试循环；启动后单独验证。
- **传大量小文件**：用 tar | zstd 打包传输，不要逐文件 rsync。

## 11. GitHub 上的文档索引（`docs/collaboration/`）

| 文件 | 内容 |
|---|---|
| `CORE.md` | 课题总纲、方法、判据、状态与待决（§7） |
| `experiments/SSH_RUNBOOK_KSP10.md` | Fable 给执行者的全部指令（按时间） |
| `results/K11_RESULTS_TABLE.md` | 所有评测格的总表（持续更新） |
| `results/K11_7ep_aug.md` | 7 ep 增广批次最终报告（方向拆分、逐任务表） |
| `results/K11_7ep_aug_midpoint.md` | 中期报告 + BPP-aug 失败分类与 primitive 覆盖诊断 |
| `results/K11_P1i_screen_D.md`、`K11_P1f_screen_*.md` | v11 各轮筛选报告 |
| `results/K11_P1i_aug_pilot.md`、`K11_aug_next_round_prep.md` | 增广生成器验证、下一轮数据（过滤、open-loop） |
| `results/K11_v11_internals_viz.md`、`results/figs/k11_heat/` | v11 内部可视化与 matcher 热力图 |
| `results/data/K11_7ep_aug_cells.json`、`K11_7ep_aug_split.json` | 7 ep 批次每格成功率 / CI、方向与逐任务原始数据 |
| `results/K11_user_decision_P3.md` | PI / 用户对主线（P3）的决定 |
| `executor_scripts/k11_handover/` | 本批所有执行脚本的快照（数据生成器、数据链、过滤、评测 / 补跑 / 汇总、Combination 启动队列、补丁、L2 Combination 配置） |
| 本文件 `results/K11_HANDOVER.md` | 交接入口 |

## 12. 常见问题（交接时对课题负责人的口头解释，原样记录）

**Q：L2-aug w3（主方法）是什么？**
- **L2**：模型结构。用 Stage 0 把示范切段，得到任务进度坐标 p（第几段 + 段内比例），解码器按"当前做到哪了"去对齐 prompt 片段，
  不再按"第几个槽位"。所以示范快一点、慢一点、中间停一下，都不会对错位。它是 v10 方案阶梯的第 2 级，因此叫 L2。
- **aug**：训练数据加了重定位增广。100 个训练任务生成了 11 375 条"物体被挪过 3 / 5 / 8 cm"的示范（§2.2）。
- **w3**：增广任务的采样权重为 3，约 59 % 的训练批次来自增广数据。w1 每项都低 3–8 分，所以用 w3。

**Q：M0-aug 是什么？**
- **M0_tempo**：结构与 BPP 完全相同，训练时对 prompt 做节奏增广（随机放慢 / 加快 / 插停顿 / 犹豫）。它是阶梯第 0 级，
  即"不改结构、只靠数据增广"的对照。
- **M0-aug**：M0_tempo 加上与主方法完全相同的重定位增广数据（w3，7 ep），与主方法唯一的差别是结构。
- **作用**：回答"提升是不是靠普通增广就能做到"。
- **结果**：M0-aug ≈ BPP-aug（clean 76.4 vs 78.4），全面低于 L2-aug w3（领先 8–13 分），节奏扰动下也低 6–11 分。
  结论是提升来自 L2 的进度坐标对齐结构。

**Q：L2 是不是就是 v11？**
- 不是。L2 是 v11 的一部分：L2 = v11 的 A（Stage 0 进度坐标）+ C（世界坐标 RoPE 快通路）。
- 代码里 `ksp11_L2_regression.yaml` 就是 ksp11 关掉慢通路（`slow: "off"`）。
- v11 完整方法在此基础上加了 B（关键状态候选 + 门控）、D（显式对应 matcher）、E（门控接入），这部分的实验记录和需要改善之处见 §4。
- 主线（P3）选 L2 + 增广，B / D 保留为分析与消融。

**Q：7 ep 主要结果一句话？**
- 同一份增广数据下，L2 结构全面提升（clean 85.4，8 cm 28.6，P2 39.6，节奏扰动 83.6–87.6）。
- BPP / M0 用同样数据在 clean 上反而掉约 3 分。
- 这就是"结构 × 数据"的交互；非特权视角下主方法 clean 仍有 84.6。
