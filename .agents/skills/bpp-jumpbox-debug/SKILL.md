---
name: bpp-jumpbox-debug
description: 在 guanchenhao 的 A100-server 跳板机上使用 LIBERO Chain 或 Combination 的 debug8 小样本，排查原生 BPP 数据加载、动作格式、多卡采样分片和缓存配置。适用于 TS-BPP 项目的工程调试。
---

# 用跳板机调试 BPP

## 登录与选数据

本地执行 `ssh guanchenhao@117.148.167.221`。在远端用 `hostname` 确认当前主机为 `A100-server`。数据在这台机器自己的 `/data/guanchenhao/dataset` 上。0414、1010 的共享 NAS 使用另一套路径。以下检查调用跳板机已有的原生 BPP 源码；调试本地 TS-BPP 改动时，另行核对远端实际加载的代码版本。

| 套件 | BPP 的 Hydra task | 训练样本 | 固定测试样本 |
|---|---|---|---|
| `Chain` | `liberogen_goal_chain` | first-step、second-step、完整两步任务各 8 条 | 1 个两步任务，8 条 |
| `Combination` | `liberogen_spatial_combination` | 1 个组合任务，8 条 | 1 个留出组合，8 条 |

每个任务保留原始 `demo_0` 至 `demo_7`。套件下的 `debug8/manifest.json` 记录任务所属划分、轨迹长度、源文件和子集的 SHA-256。核对本机 HDF5 时使用 `subset_sha256`。每个套件都有完整的任务定义和初始状态，可离线检查数据。使用默认 `delta` 动作；需要绝对动作时先查清单的 `abs_actions_in_all_demos`。

## 从本地验证读取和 8 路分片

在 **TS-BPP 仓库根目录** 执行。最后一个参数选择 `Chain` 或 `Combination`。脚本通过 SSH 标准输入运行，无需把仓库部署到服务器。

```bash
ssh -o BatchMode=yes guanchenhao@117.148.167.221 \
  'cd /home/guanchenhao/BPP && CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 /data/guanchenhao/envs/bpp-cu128/bin/python - Chain' \
  < .agents/skills/bpp-jumpbox-debug/scripts/check_debug8.py
```

脚本校验 HDF5 哈希，按官方 train/test 划分逐个读取任务，调用原生 `LiberoReplayImageDataset` 转换数据，再用 PyTorch 的 `DistributedSampler` 为 8 个逻辑 rank 各取一个样本。每个划分通过时输出 `PASS`、可采样窗口数以及观测和动作形状。缓存位于 `/dev/shm` 的独立临时目录，正常退出时自动清理；如需换盘，可通过 `BPP_DEBUG_CACHE_PARENT` 指向已有可写目录。这项检查只用 CPU；GPU 显存、NCCL 通信和反向传播需要单独实测。

## 让原生 BPP 使用同一套小样本

以下命令在**跳板机**执行。修改第一行即可切换套件。每次切换都在导入 LIBERO **之前**设置 `LIBERO_CONFIG_PATH`，让 LIBERO 从对应的 `config.yaml` 同时找到演示、BDDL 和初始状态。BPP 的数据加载器从这份配置读取数据根目录。

```bash
suite=Chain
case "$suite" in
  Chain) task=liberogen_goal_chain ;;
  Combination) task=liberogen_spatial_combination ;;
esac
cd /home/guanchenhao/BPP
bpp_python=/data/guanchenhao/envs/bpp-cu128/bin/python
export LIBERO_CONFIG_PATH="/data/guanchenhao/dataset/$suite/debug8"
export MUJOCO_GL=egl
debug_cache="/data/guanchenhao/ts_bpp/cache/debug8/$suite"

"$bpp_python" -m behavior_prompting.train_network.train \
  --config-name libero_policy_dunetp --cfg job \
  "task=$task" "task.dataset.cache_dir=$debug_cache/train" \
  "task.env_runner.cache_dir=$debug_cache/rollout"
```

`--cfg job` 只打印组合后的配置。检查 `task.dataset_splits`、`task.unseen_dataset_splits` 和两处 `cache_dir`。实际调试沿用这组覆盖参数，训练输入使用 train 划分，留出任务用于评测。训练和 rollout 分别使用套件专属缓存，避免误读全量实验的缓存。

收到实际 GPU 调试任务后，先在跳板机执行 `nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv`，按当时可用卡数选择 GPU。原生多卡入口可查服务器上的 `/home/guanchenhao/BPP/docs/liberogen.md`。小样本用于工程验证；方法筛选和正式训练按仓库 [AGENTS.md](../../../AGENTS.md) 执行。
