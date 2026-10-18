# KSP7 → v8 结果速查表

> 仓库副本（本地原件 ssh_ai/K8_RESULTS_QUICKREF.md）。截至 2026-10-15 03:15 UTC（太平洋时间 10-14 20:15）。由 SSH 执行代理维护。
> - 所有成功率都是 LIBERO-Gen 留出测试任务上的仿真原生成功率。
> - "500 ep" 指 10 个任务 × 50 个初始状态（`--seed 2 --n-inits 50`）；"1000 ep" 是 seed 2 + seed 3。
> - 括号里是 95% CI，按任务分层 bootstrap 10 000 次；Δ 指与同一模型自己干净场景的配对差。
> - 仓库报告在 `docs/collaboration/results/`（分支 `cvpr27-dev`）。

---

## 0. 一句话现状
- **E0（BPP 证伪矩阵）结论 GO**：BPP 怕节奏变化，物体被移动后很少能恢复。
- **v8（S8）两项都只部分成立**：
  - Chain 2 ep checkpoint 干净场景 23.5%，过了 Chain 闸门（≥ 20%）；
  - 节奏泄漏一半成立：停顿只掉 3 个点，慢放掉 15 个点。
- **主线已改为 v8.2**（Fable §M.11），正在生成世界状态 sidecar，之后做 S82 冒烟。
- **E2 两个训练（S8 Chain 7 ep、S8 Combination 13 ep）还在跑**。

---

## 1. 基线（低数据协议：每任务 20 训练 + 5 验证，从头训练，seed 0，单 seed）

| 模型 | 套件 | 干净场景 | 说明 / run 目录 |
|---|---|---|---|
| BPP R1 | Combination | **64.2%**（60.8–67.6，500 ep，`r0_native`） | `bpp_r1_combination164_13epochs_seed0_20261001`；评测 `k7_r1_comb_clean50_r0_native` |
| BPP R1 | Chain | **81.4%**（78.2–84.4，500 ep，seed 2） | `bpp_r1_chain311_7epochs_seed0_20261001`（ckpt sha `3dbc17d0…`）；评测 `k7_eval_r1chain_r0_s2_n50` |
| C0-full（v7.5） | Combination | **68.6%**（E0 复测 68.4%） | `k7_v75_C0full`；需 `--ksp7-legacy-v75`；比 BPP +4.4 pt（CI −0.6..+9.4） |
| C0（v7.5） | Chain | **1.6%**（两次独立评测一致） | `k7_p1f_C0_chain`（sha `70930358…`）；失败分类：拿错物体 241、放错地方 110；**不报告** |
| BPP 原作者 ckpt（全量数据） | Chain / Combination | 86.8% / 78.4% | 仅参考 |

**BPP R1 Chain 的训练 loss 参考**（ws6，每个 epoch 4354 步；第 2 个 epoch 最后 10%）：`observed_loss` = **0.0196**。

---

## 2. E0 证伪矩阵（报告 `K8_E0_falsification.md`，commit 208cd4c）
**判定：GO**。两个套件上，BPP 在 {pause_long, speed_0.5, mixed} 都掉 ≥ 10 个点；BPP Chain 的恢复率 ≤ 22%。

### 2.1 配对下降（seed 2，500 ep）

**Combination**

| 条件 | BPP R1：成功率 | BPP R1：Δ | C0-full（v7.5）：成功率 | C0-full（v7.5）：Δ |
|---|---|---|---|---|
| clean | 64.2 | — | 68.4 | — |
| pause_long | 32.4 | **−31.8**（−36.4..−27.0） | 46.8 | −21.6 |
| speed_0.5 | 33.2 | **−31.0** | 50.6 | −17.8 |
| mixed | 49.8 | **−14.4** | 49.8 | −18.6 |
| retry | 60.6 | −3.6（−7.4..+0.2） | 55.4 | −13.0 |
| P2 8 cm | 30.4 | −33.8 | 29.8 | −38.6 |

**Chain**（C0 Chain 全在 0–1.6%，是地板效应，不报告）

| 条件 | BPP R1：成功率 | BPP R1：Δ |
|---|---|---|
| clean | 81.4 | — |
| pause_long | 63.4 | **−18.0** |
| speed_0.5 | 64.0 | **−17.4** |
| mixed | 70.4 | **−11.0** |
| retry | 81.0 | −0.4 |
| P2 8 cm | 26.8 | −54.6 |
| P3 | 17.6 | −63.8 |
| P4 | 20.8 | −60.6 |

### 2.2 失败分类（主要失败类型）
- **BPP Combination 在节奏扰动下**：wrong_place 从 4 增至 115（pause_long）、109（speed_0.5），即把东西放错地方。
- **BPP Chain 在节奏扰动下**：step_transition 从 36 增至 89–110，即两个子目标之间衔接失败。
  - P2：step_transition 275；P3：step_transition 213、wrong_place 123；P4：grasp_failure 129、stall_timeout 99。
- **C0-full**：各条件都以放置不准（place_inaccuracy）为主。

### 2.3 恢复率（RSR）

| 模型 | 条件 | RSR | 恢复用时 |
|---|---|---|---|
| BPP Combination | P2 8 cm | 27.8%（23.4–32.5） | 4.0 s |
| C0-full | P2 8 cm | 14.7% | 5.1 s |
| BPP Chain | P2 / P3 / P4 | **10.1% / 15.7% / 22.4%** | 5.2 / 4.3 / 6.7 s |

- P4 在 Chain 上触发了 464/500 次；在 Combination 上（Phase 1h）一次都没触发。
- `relocalize` 对 BPP 和 C0 legacy 都没有轨迹（n_trials = 0）。v8 的评测现在会记录 `ksp8_*` 轨迹，供 E3 使用。

### 2.4 BPP 在插入片段上的注意力（是均匀分配时的多少倍）

| 套件 | retry | pause_long |
|---|---|---|
| Combination | 1.18× | 0.74×（0.429 / 0.582） |
| Chain | 1.04× | 0.82× |

**结论**：BPP 不会忽略冗余片段，约 40% 的注意力落在停顿帧上。脚本是 `k7/e0att.py`。

### 2.5 其他历史结果（v7.x）
- **P1h**：C0-full 的恢复率不如 BPP。
  - RSR：P1 34% 对 43.6%，P2 51% 对 66%，P3 9–10% 对 17.6%。
  - P4 在 Combination 上从未触发。
- **G-b**：v7.6 的 key 预算在 0.2T 时所有门同时翻转。
- **G-a**：通过，但 G-a′ 不通过。

---

## 3. v8（S8，效果 key 编译器）

### 3.1 effect stats（编译器统计，CPU）
标签可用比例平均值（label-valid）：

| 编译器版本 | Chain | Combination | 说明 |
|---|---|---|---|
| 02d9386（E1 用） | 0.984 | 0.969 | 拧旋钮 turn_on_the_stove 0.35；no_motion 拒绝 38 次 |
| 32968cb | 0.985 | 0.971 | 去掉 no_motion 规则；cream cheese 多出 key |
| 4491f5d（§J，E2 用） | **0.986**（合并半径 0.04） | **0.977**（合并半径 0.10） | 见下 |

**4491f5d 的细节**
- **合并半径**：Chain 用 0.10 时有 5 个"奶酪放进碗再放酒瓶"任务被误合并，所以 Chain 改用 0.04（runbook 规则）。
- **Combination**：合并 14 次，距离 0.1–9.8 cm，没有任务因合并下降。
- **仍低于 0.8 的任务**：
  - Chain：放酒瓶到酒架 0.72、turn_on_the_stove 0.73；
  - Combination：3 个"碗放到盘子"任务，各 0.72。
- 文件在 `results/k8_e1/`。合并距离在 NAS 的 `k7/k8e2j/*.pairs.json`（由 `k7/k8_merge_wrap.py` 生成）。

### 3.2 E1 冒烟（S8 Chain，2 ep，ws6，代码 02d9386，报告 `K8_E1_smoke.md`，commit 2700a04）

| 指标 | 值 | 闸门 |
|---|---|---|
| eff_valid / g_acc / j_mae | 0.986 / 0.986 / 0.034 | 通过 |
| l_diff / BPP @2ep | **1.075–1.08×** | 1.03× 不通过；Fable §J 对 v8 豁免此项 |
| NaN | 0 | — |

逐 epoch 的 l_diff 与 BPP 之比：1.28（0.25 ep）→ 1.08（2 ep）。C0 Chain 同窗口为 1.6×。

### 3.3 E1 checkpoint（2 ep）的干净评测 — Chain 闸门：**通过（≥ 20%）**

| seed | 成功率 |
|---|---|
| 2 | **23.6%**（20.6–26.8） |
| 3 | **23.4%**（20.4–26.6） |

逐任务（seed 2）的 S8 / BPP / C0：
- 开中间抽屉 → 奶酪到炉子：0 / 86 / 6
- 开上层抽屉 → 酒瓶到柜顶：4 / 98 / 2
- 推盘子 → 碗到盘子：0 / 44 / 0
- 碗到盘子 → 奶酪进碗：10 / 74 / 2
- 碗到柜顶 → 奶酪到盘子：32 / 80 / 0
- 奶酪到盘子 → 碗到奶酪：30 / 80 / 2
- 奶酪到柜顶 → 酒瓶：30 / 86 / 4
- 酒瓶到炉子前 → 碗：28 / 98 / 0
- 酒瓶到酒架 → 碗：18 / 70 / 0
- **开炉灶 → 碗到炉子：84 / 98 / 0**

第一步不靠夹爪的 3 个任务（开抽屉 ×2、推盘子）在 0–4%，这是 v8 第一版的已知局限：第一步没有 key。

### 3.4 节奏泄漏（同一个 2 ep checkpoint，Chain，seed 2）

| 条件 | 成功率 | Δ | BPP 的 Δ |
|---|---|---|---|
| clean | 23.6 | — | — |
| pause_long | 20.4 | **−3.2**（−6.0..−0.4） | −18.0 |
| speed_0.5 | 8.8 | **−14.8**（−18.2..−11.4） | −17.4 |

- 慢放会泄漏：key 的动作片段原来按时间取。v8.1（S8_arc）因此被撤回。
- v8.2 改为按路程采样动作片段（`chunk_mode='arc'`，代码 3d16da7 / fd5f7e6）。

### 3.5 S8_path 冒烟（ws2，2 ep，Chain）— **不采用**
- 第 2 ep 末 l_diff 是 BPP 的 **1.040–1.048×**，是 S8 的 0.965–0.974×，g_acc 不变（0.988）。
- 没有压到 1.03× 以下，而且 ws2 每个 epoch 的更新次数是 ws6 的 3 倍，比较还偏向它。
- 因此 E2 Combination 用 S8。

### 3.6 E2（正在跑）
- **E2 Chain**：`runs/k8_e2_S8_chain`，S8，ws6，7 ep，no-warp，合并半径 0.04，代码 4491f5d，1012 g0–5。
  - 第 2–3.5 ep 的 l_diff 是 BPP 的 1.04–1.17×；g_acc 0.99，j_mae 0.03。
  - 训完后自动在 g0/g1 跑干净评测：`k8_e3_S8chain_clean_s{2,3}_n50`。
- **E2 Combination**：`runs/k8_e2_S8_comb`，S8，ws6，13 ep，no-warp，合并半径 0.10，代码 4dedc3d（worktree v8d），0414 g0,1,2,3,6,7，2026-10-15 02:51 UTC 启动。

### 3.7 E3 已有的行：自然冗余 prompt（BPP，seed 2，`--prompt-pool natural_mess`）

| 套件 | 有入选示范的任务 | 入选示范 / 检查数 | natural_mess 成功率 | 同样这些任务的干净场景 | 差 |
|---|---|---|---|---|---|
| Combination | 6 / 10 | 9 / 500（停顿 5、接触太短 2、合并 2） | 74.0%（69.7–78.3，300 ep） | 68.3% | **+5.7** |
| Chain | 6 / 10 | 11 / 500（停顿 5、合并 3、重抓 2、接触太短 1） | 75.7%（71.7–79.7，300 ep） | 79.0% | **−3.3** |

**被跳过的任务**
- Combination：从桌子中央 → 饼干盒、盘子旁 → 炉子、饼干盒上 → 木柜、盘子上 → 桌子中央。
- Chain：碗到盘子 → 奶酪进碗、酒瓶到炉子前 → 碗、酒瓶到酒架 → 碗、开炉灶 → 碗。

**结论**：真实示范里的冗余又少又轻，BPP 基本不掉分。这一行适合当"不退化"行。

run 目录：`k8_e3_bppcomb_natmess_s2_n50`、`k8_e3_bppchain_natmess_s2_n50`。

---

## 4. v8.2（Fable §M / §M.11，代码 ≥ fd5f7e6，worktree `BPP_cvpr_v8e`）
- **测试**：CPU 19 项通过；GPU v82/v8 子集 6 项通过；完整 `ksp7/tests` 144 项通过。
- **世界状态 sidecar**：
  - 冒烟 20 条 0 失败，每条约 27.5 s（16 进程）。需要 `--asset-marker /chiliocosm/assets/`。
  - 物体：碗、奶酪、酒瓶、盘子；关节：橱柜三层抽屉。
  - Chain 全量 7755 条，0414，40 进程；Combination 全量 4100 条，1012，32 进程。截至 03:12 UTC 均 0 失败。
- **还没有**：W_chain / W_comb、S82 冒烟、key 精度/召回检查。

---

## 5. 关键 checkpoint 与 run 目录（NAS：`/data/guanchenhao/ts_bpp/runs/`）

| 名称 | 目录 | 代码 | 状态 |
|---|---|---|---|
| E1 S8 Chain 2 ep | `k7_p1f_S8_chain_e1` | 02d9386 | 完成；ckpt sha `587baf6e…`（报告里写的 `baf6ef69…` 是截断后的） |
| S8_path Chain 冒烟 | `k8_e2_S8path_chain_smoke` | 4491f5d | 完成（不采用） |
| E2 S8 Chain | `k8_e2_S8_chain` | 4491f5d | 训练中 |
| E2 S8 Combination | `k8_e2_S8_comb` | 4dedc3d | 训练中 |
| M0_tempo（BPP + 节奏增强） | `k8_m0tempo_comb` | 4dedc3d | 已 prepare，推后（等 S82 冒烟通过） |
