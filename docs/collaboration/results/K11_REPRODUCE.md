# K11 结果复现说明（2026-10-27，执行助手整理）

本文说明怎样复现我们已报告的关键结果：Screen B (v11.2)、L2（2 ep / 7 ep）、L2-aug（Screen D 2 ep / 7 ep 主方法）。另附一次复现差异排查的结论（§1）。

所有命令都在火山 0414 上执行。连接方式见 `docs/collaboration/SERVER_ACCESS.md`；交接总览见 `results/K11_HANDOVER.md`。

---

## 1. 同学复现 Screen B 差 10 分：排查结论

**现象**
- 同学用同样的配置重训 v11.2（= 我们的 Screen B）。
- 他测出 clean 38.0；按我们的评测参数（带 labels、n-envs 25）重测后是 40.0。
- 我们原来测的是 49.4。

**已排除的原因（逐项核对过）**

| 检查项 | 结果 |
|---|---|
| 数据集 | 相同：`canonical_256`；Chain 311 任务训练集；同一个 `scope_plan.json` / `sidecar manifest` |
| 训练配置 | `preparation.json` 只有 `z_source` 一项不同（他显式写了 `current`，这正是默认值）；`resolved_config.yaml`（8 000 多行）除了代码文件哈希外完全一致 |
| 初始化 / labels / 相机 / 卡数 / 轮数 / seed | 都相同：Stage 0 `k9_s0v92c_chain`、`chain_train`、`cam_agentview_chain.npz`、8 卡、`--stop-after-epoch 2`、seed 0 |
| 训练过程 | 两边 loss 曲线几乎重合：l_diff 开头 0.2490 / 0.2490，中段 0.0231 / 0.0234，结尾 0.0204 / 0.0200 |
| 测试用的 prompt | 500 个测试 trial 的 prompt 两边逐一相同 |
| 评测代码与参数 | 交叉评测证明不是评测造成的，见下表 |

**交叉评测（clean，500 次，2026-10-27）**

| 检查点 | 评测代码 / 参数 | clean |
|---|---|---|
| 我们的（`runs/k112_screen_B`，在 0414 训练） | 我们当时的评测（`BPP_cvpr_k111e`） | 49.4 |
| 我们的 | **他的评测代码和参数** | **47.6** [43.8, 51.4] |
| 我们的 | 我们后来的评测代码（`BPP_cvpr_k111E`） | 48.6 [44.8, 52.6] |
| 他的（`runs/v12_screen_20261024/baseline`，**在 1010 训练**） | 他的评测 | 38.0；带 labels、n-envs 25 重测 40.0 |
| 他的 | **我们的评测代码和参数** | **37.8** [33.8, 41.8] |

**结论**
- 我们的检查点用哪套评测代码都是 48–49 分；他的检查点用哪套都是 38–40 分。
- 所以差距来自**训练出来的检查点本身**，与数据、配置、评测都无关。

**还不能确定的根因，有两种可能**
1. **同配置重训的随机波动。** 多卡训练不是逐位可复现的。2 epoch 的筛选模型还没收敛，同一配置重训一次，差几分甚至 10 分都有可能。我们从没对同一配置跑过多次重训，所以还没有量过这个波动有多大。
2. **训练机器不同。**
   - 他的 v11.2 基线在 **1010** 上训练，他的 dynamic 在 **0414** 上训练。
   - 他在 0414 上训的 dynamic 也正好是 49.4，和我们 0414 上的 Screen B 相同。
   - 另外，他的基线训练记录里 `global_step` 是 6515，比正常的 6531 少 16 步（`gradient_steps` 同为 6532）。原因不明，可以作为排查 1010 运行的线索。

**重训验证（2026-10-28，已完成）**
- 在 **0414** 上用原代码 `BPP_cvpr_k111e`、原命令（只改 `--out`）把 v11.2 再训了一次：`runs/k112_screen_B_rep1`，8 卡，16:36–19:07 UTC。
- clean = **48.6** [44.6, 52.6]（`BPP_cvpr_k111E` 评测，n-envs 25，带 labels）。
- 和原来的 49.4 一致。因此在 0414 上重训是可复现的（约 ±1 分）；同学那次 38–40 分，最可能的原因是在 **1010** 上训练（环境或机器不同，具体是什么还没查到），而不是同配置重训本身的波动。

**建议**
- 以后做筛选对比时：**候选模型和对照模型必须在同一台机器、同一套代码、同一批次训练**。不要拿另一台机器、另一次训练的对照去比；对照组最好也重训。
- 同学那次"dynamic 比基线高 11.4"的结论，正好受到上述混杂的影响：基线在 1010、dynamic 在 0414。和我们 0414 上的 v11.2（49.4）相比，dynamic（49.4）并没有提升。

---

## 2. 通用准备（所有复现都要做）

```bash
source /data/guanchenhao/ts_bpp/k7/env.sh        # 设置 $PY $RUNS $AUD $DATA $BPP_ROOT
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
export CODE=<下表的代码目录>
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
cd $CODE
```

**训练分两步**
1. **准备 run 目录**：执行下表中的 `train_xxx.py --config …` 命令。它会写 `preparation.json`，并把代码冻结到 `$CODE/run_sources/<run>`。
2. **启动训练**：
   ```bash
   CUDA_VISIBLE_DEVICES=<卡> accelerate launch --num_processes <ws> --main_process_port <端口> tools/<ksp10|ksp11>/train_<ksp10|ksp11>.py --worker --out $RUNS/<run>
   ```
   `<ws>` 必须等于准备时的 `--world-size`，脚本示例见 `k7/k11/k11Gtrain.sh`。训练完会得到 `checkpoints/epoch_000N_ema.ckpt`，评测用的就是这个 EMA。

**评测**
- 每个评测项各跑一个 `eval_run.py`：Chain 的 10 个留出任务，每任务 50 个初始状态，`--seed 2 --prompt-time-protocol r1_post_action`。
- 结果在 `<out>/summary.json` 的 `overall`（成功率 + 按任务分层 bootstrap 95% CI）。
- 封装脚本：
  - `k7/eval_suite.sh GPU KIND chain CKPT OUT r1_post_action CODE`（环境变量 `SEED=2 NINITS=50 PERT=none EXTRA="…"`）；
  - `k7/eval_suite_shm.sh`：同上，但从内存盘 `/dev/shm/BPP_local` 建环境，避免 NAS 卡死。
- 留出任务 manifest 是 `$DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.hdf5.manifest.json`（10 个）。`--manifest` 和 `--wrong-task-pool` 都传这 10 个。

**评测公共参数**（下文记作 `$EV`）：
```
--n-inits 50 --seed 2 --prompt-time-protocol r1_post_action --ksp9-mask-flip vertical
--image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention
```

**复现的允许误差**
- 评测本身不能逐次复现（同设置重跑，trial 结果不同），单格大约 ±2–4 分，应落在原 95% CI 内。例如我们的 Screen B 检查点三次评测分别为 49.4 / 47.6 / 48.6。
- 重新训练的波动可能更大（见 §1）。要复现"数字"，最可靠的是**直接评测 NAS 上已有的检查点**（§3 每项第 4 步）。

---

## 3. 各结果的复现

### 3.1 Screen B（v11.2，2 ep）— clean 49.4，挪 5 cm 25.8

1. **代码**：`/home/guanchenhao/BPP_cvpr_k111e`（commit 2f4991d）；冻结副本 `BPP_cvpr_k111e/run_sources/k112_screen_B`。
   - 注意：k111e 读不了带 `z_source` 字段的新检查点。评测新检查点请用 `BPP_cvpr_k111E`。
2. **准备**：
   ```
   tools/ksp11/train_ksp11.py --config ksp11_chain_aux_v112 --suite chain --out $RUNS/<新run名> --bpp-root /home/guanchenhao/BPP
     --plan /data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json
     --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json
     --data-root /data/guanchenhao/ts_bpp/data/canonical_256 --world-size 8
     --init-checkpoint /data/guanchenhao/ts_bpp/runs/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2
     --labels-root /data/guanchenhao/ts_bpp/audit/k11_labels/chain_train
     --corr-camera /data/guanchenhao/ts_bpp/audit/k11_labels/cam_agentview_chain.npz
   ```
3. **训练**：8 卡，`accelerate launch --num_processes 8`，**在 0414 上**。
4. **评测**：
   ```
   tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $RUNS/k112_screen_B/checkpoints/epoch_0002_ema.ckpt
     --checkpoint-sha256 <sha256sum> --bpp-root /home/guanchenhao/BPP --manifest <10> --wrong-task-pool <10> $EV
     --ksp11-labels /data/guanchenhao/ts_bpp/audit/k11_labels/chain_heldout --gpu <g> --allow-busy-gpu --out <out>/clean
   ```
   - 挪 5 cm：加 `--relocation --relocation-param distance_m=0.05 --label d2c_0.05`。
   - **`--ksp11-labels chain_heldout` 必须加。** 不加时，v11.2 的末端位置改用相机投影估计，结果不同。
5. **期望**：clean 49.4；挪 3 / 5 cm 37.0 / 25.8；P2 18.0；长停顿 48.0；去掉 R 46.8，去掉 Z 34.4。

### 3.2 L2（v10），2 ep — clean 61.2，P2 20.6，长停顿 61.0

1. **代码**：`/home/guanchenhao/BPP_cvpr_k10`（commit 071eaf8）。
2. **准备**：
   ```
   tools/ksp10/train_ksp10.py --config ksp10_L2_B_pooled --suite chain --out $RUNS/<新run名> --bpp-root /home/guanchenhao/BPP
     --plan …/chain311_preparation_20261001/scope_plan.json --sidecar …/source_protocol_chain311_20261001_v1/manifest.json
     --data-root /data/guanchenhao/ts_bpp/data/canonical_256 --world-size 6
     --init-checkpoint /data/guanchenhao/ts_bpp/runs/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2
   ```
3. **训练**：6 卡。
4. **评测**：用已有检查点 `runs/k10_ksp10_L2_B_pooled/checkpoints/epoch_0002_ema.ckpt`。
   ```
   tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint <ckpt> --checkpoint-sha256 <sha> --bpp-root /home/guanchenhao/BPP
     --manifest <10> --wrong-task-pool <10> $EV --gpu <g> --allow-busy-gpu --out <out>/clean
   ```
   - 注意是 `--policy-kind ksp10`，不加 labels。
   - P2：`PERT=P2` 加 `--perturbation-param distance_m=0.08`。长停顿：`--prompt-transform pause_long`。
5. **期望**：clean 61.2，P2 20.6，长停顿 61.0。

### 3.3 L2（v10），7 ep — clean 81.6

1. **代码**：同 3.2（`BPP_cvpr_k10`）。
2. **准备**：同 3.2，但用 `--config ksp10_chain` 和 `--stop-after-epoch 7`。
3. **训练**：6 卡。
4. **评测**：用已有检查点 `runs/k10_chain/checkpoints/epoch_0007_ema.ckpt`，命令同 3.2（加 `--label clean`）。
5. **期望**：clean 81.6；挪 3 / 5 / 8 cm 63.6 / 36.4 / 9.0；P2 22.2；D2b 最远 / 最近 81.6 / 79.8。

### 3.4 L2-aug（Screen D，2 ep）— clean 64.0，挪 5 cm 35.0 / 40.8

1. **代码**：`/home/guanchenhao/BPP_cvpr_k111E`（commit 8efa942 + 增广数据管线补丁，见 `k7/k11/aug_plumbing_v3.patch`；冻结副本 `run_sources/k11E_l2_aug`）。
2. **准备**：
   ```
   tools/ksp11/train_ksp11.py --config ksp11_L2_regression --suite chain --out $RUNS/<新run名> --bpp-root /home/guanchenhao/BPP
     --plan … --sidecar … --data-root /data/guanchenhao/ts_bpp/data/canonical_256 --world-size 4
     --init-checkpoint /data/guanchenhao/ts_bpp/runs/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2
     --aug-root /data/guanchenhao/ts_bpp/data/canonical_aug --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 10
   ```
   增广数据 `canonical_aug` 为 20 个任务、2 475 条。
3. **训练**：4 卡。
4. **评测**：用已有检查点 `runs/k11E_l2_aug/checkpoints/epoch_0002_ema.ckpt`。
   ```
   tools/ksp/eval_run.py --policy-kind ksp11 … $EV --n-envs 25 --ksp11-labels /data/guanchenhao/ts_bpp/audit/k11_labels/chain_heldout
   ```
   - 挪位：`--relocation --relocation-param distance_m=0.05`。关系型再加 `--relocation-param mode=relational`。
5. **期望**：clean 64.0；挪 3 cm 50.4 / 52.2（独立 / 关系）；挪 5 cm 35.0 / 40.8；挪 8 cm 13.6；长停顿 62.6。

### 3.5 L2-aug w3（主方法，7 ep）— clean 85.4

1. **代码**：同 3.4（`BPP_cvpr_k111E`）。
2. **准备**：
   ```
   tools/ksp11/train_ksp11.py --config ksp11_L2_regression --suite chain --out $RUNS/<新run名> --bpp-root /home/guanchenhao/BPP
     --plan … --sidecar … --data-root /data/guanchenhao/ts_bpp/data/canonical_256 --world-size 4
     --aug-root /data/guanchenhao/ts_bpp/data/canonical_aug100 --aug-256-root /data/guanchenhao/ts_bpp/data/canonical_256_aug100
     --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 3
     --init-checkpoint /data/guanchenhao/ts_bpp/runs/k9_s0v92c_chain/checkpoints/latest.ckpt
   ```
   - 不加 `--stop-after-epoch`，完整训 7 ep。
   - 增广数据为 100 个任务、11 375 条。w1 版本把 `--aug-task-weight` 改成 1。
3. **训练**：4 卡，约 12 小时（`k7/k11/k11Gtrain.sh RUN ksp11 GPUS PORT`）。
4. **评测**：用已有检查点 `runs/k11G_l2_aug7/checkpoints/epoch_0007_ema.ckpt`。整套评测见脚本 `k7/k11/d_evals7.sh RUN ksp11`：
   - 使用 `eval_suite_shm.sh`；
   - 参数为 `--n-envs 25` 加 `--ksp11-labels chain_heldout`；
   - 10 个评测项：clean，挪 3 / 5 / 8 cm（独立 + 关系），长停顿，P2，D2b 最近 / 最远。
   - 节奏评测项见 `k7/k11/matrix_tempo.sh`。
   - 非特权视角见 `k7/k11/g_plate_l2aug.sh`：`--ksp9-world-image masked_plate`，`--image-root` 指向 `canonical_256_plate`。
5. **期望**：

   | 评测项 | 期望值 |
   |---|---|
   | clean | 85.4 [83.0, 87.6] |
   | 挪 3 cm（独立 / 关系） | 73.2 / 79.4 |
   | 挪 5 cm（独立 / 关系） | 53.4 / 62.0 |
   | 挪 8 cm | 28.6 |
   | P2 | 39.6 |
   | 长停顿 | 84.2 |
   | 放慢 / 混合 / 重试 | 84.8 / 83.6 / 87.6 |
   | D2b（最远 / 最近） | 84.8 / 83.8 |
   | 非特权视角：clean / P2 / 挪 5 cm | 84.6 / 35.6 / 53.0 |

---

## 4. 常见坑

- **机器**：训练请在 **0414** 上做。1010 不是我们的机器，而且 §1 显示在 1010 上训练的结果明显偏低（原因待查）。候选与对照必须在同一台机器上训练。
- **评测参数**：
  - ksp11 系列必须加 `--ksp11-labels chain_heldout`；
  - Screen D 及之后用 `--n-envs 25`；
  - 评测用 EMA 检查点（`epoch_000N_ema.ckpt`）。
- **代码版本**：
  - 用表中写明的代码目录。新代码请另建 worktree，不要改旧目录；
  - 旧代码（k111e）读不了新检查点（多了 `z_source` 字段），要用 k111E 或更新的版本。
- **NAS 卡死**：评测进程卡在 NFS 的 D 状态时，按 PID 杀掉卡住的那格，用 `k7/k11/rerun_tasks.sh` 补跑缺失的任务。
- **存储**：`runs/` 有 400 GB 的保护上限（已用 + 16 GB ≤ 400 GB），启动训练前先检查空间。
