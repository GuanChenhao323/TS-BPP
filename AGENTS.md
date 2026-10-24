# Agent instructions

适用范围：整个仓库。更新日期：2026-10-24。

## 实验执行规则：先筛选，再正式训练

- 新方法、新配置或实质性修改，必须先按正式训练调度完成 **2 epoch 筛选**，并完成本轮规定的评测。
- 筛选使用 `--stop-after-epoch 2`，保留正式训练的总 epoch、学习率和调度设置。不得用 `--epochs 2` 或 `--smoke-steps` 的压缩调度代替效果筛选；少量 step 的工程冒烟仅用于检查执行正确性。
- 启动筛选前，明确本轮对照模型、评测条件和通过标准。通过标准未定义时，先向用户澄清；不得事后修改标准或直接套用其他模型、数据、GPU 数量下的历史阈值。
- **只有筛选评测达到预先明确的通过标准，才能启动正式训练。禁止在结果出来前提前或并行启动该候选的正式训练。** 未通过时记录结果并停止该候选的正式训练流程。
- 训练 loss 有限、梯度正常或训练进程成功退出，均不能替代任务成功率等规定评测结果。保留配置、checkpoint、评测样本数、指标和日志，使通过判断可复核。
- 用户明确指定的例外按其指示执行并记录。本文规则取代旧文档中“筛选与正式训练同时启动”或“不等待筛选结果”的安排。
- 正式训练预算以本轮明确的实验协议为准；不得将“15 小时”视为现有固定预算。续训前核对停止条件、完整训练状态、配置哈希和 GPU 数量；不得绕过已有一致性检查。

这是 agent 的执行约束。现有启动器尚未自动强制整个“筛选 → 评测 → 达标 → 正式训练”流程，执行者必须主动遵守。

## 两个 A100 计算节点：登录与代码上传

以下路径于 2026-10-24 实测。0414 和 1010 是两个火山计算节点，A100-server 是连接它们的跳板机。

| 节点 | 主机名 | 从 A100-server 的连接路径 |
|---|---|---|
| 0414 | `di-20260414171222-n5wzl` | 反向隧道 `root@localhost:22023` |
| 1010 | `di-20261009220153-8pvmx` | 经 0414 转发至 `root@10.208.165.29:2222` |

先在本地登录跳板机：

```bash
ssh guanchenhao@117.148.167.221
```

在跳板机上登录 0414：

```bash
ssh -i ~/.ssh/id_a100_volc -p 22023 root@localhost
```

或在跳板机上登录 1010（私钥保留在跳板机，通过 0414 转发）：

```bash
ssh -o ConnectTimeout=15 \
  -o 'ProxyCommand=ssh -o BatchMode=yes -o ConnectTimeout=12 -i ~/.ssh/id_a100_volc -p 22023 root@localhost -W %h:%p' \
  -i ~/.ssh/id_a100_volc -p 2222 root@10.208.165.29
```

本地需已配置 A100-server 的公钥登录。A100-server 直连 `10.208.165.29:2222` 或 `115.190.60.96:51687` 的测试均超时，不使用这两条直连路径。

### 上传已提交的代码

两节点共享 `/mnt/data/gch/` NAS，**代码只上传一次**。以下以 `cvpr-v12` 为例；GitHub 推送与服务器部署是两个独立步骤，bundle 仅包含已提交内容。

本地仓库中，在检查并提交本轮改动后执行：

```bash
git push -u origin cvpr-v12
git bundle create /tmp/cvpr-v12.bundle cvpr-v12
scp /tmp/cvpr-v12.bundle \
  guanchenhao@117.148.167.221:/data/guanchenhao/ts_bpp/tmp/cvpr-v12.bundle
```

在 A100-server 上用 SSH 标准输入转发到 0414 的 NAS（本次该节点的 scp 通道返回 `Connection closed`）：

```bash
ssh -o BatchMode=yes -i ~/.ssh/id_a100_volc -p 22023 root@localhost \
  'cat > /mnt/data/gch/data_guanchenhao/ts_bpp/tmp/cvpr-v12.bundle' \
  < /data/guanchenhao/ts_bpp/tmp/cvpr-v12.bundle
```

在 0414 上导入分支并建立新 worktree：

```bash
REPO=/mnt/data/gch/home_guanchenhao/BPP_cvpr
BUNDLE=/mnt/data/gch/data_guanchenhao/ts_bpp/tmp/cvpr-v12.bundle
git -C "$REPO" bundle verify "$BUNDLE"
git -C "$REPO" fetch "$BUNDLE" cvpr-v12:refs/remotes/local/cvpr-v12
git -C "$REPO" worktree add --detach \
  /mnt/data/gch/home_guanchenhao/BPP_cvpr_v12 refs/remotes/local/cvpr-v12
```

上述 worktree 命令用于首次部署。若目录已存在，先检查工作区改动、当前提交及是否有任务使用它；不得覆盖或重置。运行中的版本保持冻结，后续部署可使用带提交短哈希的新 worktree 目录。

两节点均通过 `/mnt/data/gch/home_guanchenhao/BPP_cvpr_v12` 访问首次部署的代码。分别运行 `git -C <代码目录> rev-parse HEAD`，确认与本地提交一致；服务器 worktree 可保持 detached HEAD，分支引用保存在共享仓库中。不要在旧主 checkout 中执行 `git pull`，旧任务可能仍引用其文件。

数据、权重和环境不随 Git bundle 上传。每个实验使用独立 run 目录；两节点的 GPU、进程和 `/dev/shm` 缓存分别管理。训练前按 [服务器文档](docs/collaboration/SERVER_ACCESS.md) 检查空卡与路径，并遵守本文 2 epoch 筛选规则。

## 文档索引

按任务查阅对应文档，避免只依赖根目录 README 判断当前实验：

| 文档 | 用途与注意事项 |
|---|---|
| [README.md](README.md) | 项目概览、目录说明、依赖、历史实验和协作约定；实验状态截止 2026-10-05，当前方法须继续查阅下列文档。 |
| [CORE.md](docs/collaboration/CORE.md) | 研究目标、方法、基线和决策背景；部分段落尚未随最新决策更新。 |
| [P3 方法决策](docs/collaboration/results/K11_user_decision_P3.md) | 2026-10-21 已采纳方向：L2 世界坐标编码 + 挪位数据增强，v11 显式对应用于分析与消融。 |
| [实验执行手册](docs/collaboration/experiments/SSH_RUNBOOK_KSP10.md) | 训练、评测、资源和排程；优先核对最新日期的 Phase 2′ 更新，历史条款不得覆盖本文筛选规则。 |
| [实验结果表](docs/collaboration/results/K11_RESULTS_TABLE.md) | 各模型与评测条件的已有结果；注意更新时间，远端可能已有尚未回填的结果。 |
| [服务器连接与共享存储](docs/collaboration/SERVER_ACCESS.md) | SSH 路径、NAS、代码同步与 GPU 使用规则；优先阅读顶部最近验证记录。 |
| [角色与协作流程](docs/collaboration/ROLES.md) | 实验记录和协作职责；其中人员、分支和资源描述包含历史约定。 |
| [v11 实现说明](docs/collaboration/experiments/KSP11_IMPLEMENTATION_BRIEF.md) | 模块、训练入口、回归与实现细节。 |

遇到相互冲突的实验安排时，先遵守用户当前明确指示及本文规则，再核对有日期的决策与实际配置；无法判断时先澄清，勿启动长时间训练。
