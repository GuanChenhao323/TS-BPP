# Chain 311：独立时间合同与正式训练准备

2026-10-01 10:00:37 UTC 冻结全部 **311 个 Chain TRAIN 任务**，固定 **6,220 train + 1,555 val**。完整低维审计、来源协议检查和 7,775 UID loader 验收均通过；10:02:57 UTC 完成 **7 epochs、6 ranks、`max_train_steps=null`** 的 CPU 准备，**没有启动训练**。没有读取 TEST、RGB/action payload，没有拟合标签或 normalizer，也没有修改 canonical 数据。

这份新合同继续使用已经审阅的**来源层推广假设**：逐 UID 的完整 joint +1、时钟和保存来源签名必须通过，才从原 13 层回放证据推广宏观 `obs[k-1] → action[k]`。它不是逐 UID RGB 时刻验证，也不是完成度、成功或 imitation-quality 标签。

| 来源目录 | 任务 | train | val |
| --- | ---: | ---: | ---: |
| `libero_goal_chain_firststep_view` | 21 | 420 | 105 |
| `libero_goal_chain_secondstep_view` | 146 | 2,920 | 730 |
| `libero_goal_chain_selected_inverse_view` | 144 | 2,880 | 720 |
| 合计 | 311 | 6,220 | 1,555 |

相比旧冻结合同的 Chain 282，本次增加 29 个 `selected_inverse_view` 任务。新增 580 train + 145 val 全部属于已审阅 strata 3/5，没有新来源、字段缺失、拒收或配额删减。全 311 任务的 **1,804,291** 个相邻 joint 对精确满足 `obs/joint_states[t] == states[t+1,1:8]`（train 1,444,101；val 360,190），RMSE/最大绝对误差均为零。实际时钟增量范围 `[0.04999999999997229, 0.0500000000000167]` 秒，符合元数据 20 Hz，容差 `1e-8`。0.25 秒初时钟有 3,120 train / 780 val；0.50 秒有 3,100 train / 775 val。

时间索引维持 `k=1..T-1`：query 读 `obs[k-1]`，监督 `action[k]`，已执行历史的包含端点为 `k-1`。真实 `obs[T-1]` 独立保存，terminal action/success 为 `null`；不伪造 `action[0]` 的 pre-observation。原生 BPP baseline prompt 仍按原模型输入结构运行，`terminal_obs_in_native_prompt=false`。

新 scope 是原已授权 495 文件计划的**训练范围派生物，不是下载计划**。`files` 与父计划全部 `suite=chain, split=train` 的条目及顺序完全相同。顶层 `parent_plan`、`parent_plan_sha256` 绑定父计划，scope 的 311 / 6,220 / 1,555 统计独立重算。`source_bytes_sum_for_this_scope=361,882,144,415` 是发布端原始源文件之和，**不是当前存储占用或新增预算**；当前 311 份 canonical 共 83,540,508,454 bytes，仅统计、未复制。预算继承原 200 GB 总额与现行 150/5/45 GB 分类分配。

| 固定工件 | 远端路径 | SHA256 |
| --- | --- | --- |
| 原父计划 | `/data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json` | `6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712` |
| Chain scope | `/data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json` | `b96bbf3f7afcd26ce2ca7faf3c804e35ed9788bfa871c77decebd122a106e8de` |
| 新 Chain 合同 | `/data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json` | `a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef` |
| 新冻结快照 | 同上目录 `snapshot.json` | `497ff844a1d5f85c692fa0589f6130db6e67328d412b6ff3dfff01c00d52e31c` |
| Chain 正式配置 | `/data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001/resolved_config.yaml` | `4f04f023ad2bf0ea5cc3286357ef3e29f5117f60c7c2ac1a9258f2625698ae2b` |

训练目录状态为 `prepared_not_started`，冻结代码在 `/home/guanchenhao/TS_BPP/run_sources/bpp_r1_chain311_7epochs_seed0_20261001`。配置直接 compose 原 Chain 官方配置，由现有 formal protocol validator 验收，7 完整 epoch，无 stop/step 截断。仍是原 BPP 架构和通用视觉预训练初始化，不加载作者 Gen policy 权重；数据按已披露固定 20/5 配额。选择 JSON 的 `plan_sha256` 绑定新 scope，scope 再绑定原 495 父计划；将来完整 10 个 Chain TEST 的评估范围必须由父计划取得，不能从训练 scope 推断或手选。

原 Combination 的父计划、旧合同与正式配置在操作前后 SHA 完全相同：旧合同仍为 `c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd`，Combination 配置仍为 `b608ff46f56582e369c11152e8ec0b20ce897a3e90c8edd2b82643d688fd7abb`。没有替换共用源文件、旧合同或正在运行的冻结代码。

实际 CPU 单线程过程耗时 139.74 秒，审计主进程峰值 RSS 237,412,352 bytes；新 bundle 52,700,335 bytes。无新增下载、GPU、timer、训练进程或图像缓存。检查的是完整索引/证据 SHA、published manifest SHA、当前 canonical size/mtime 及已记录的 canonical SHA；**没有重新读取完整 HDF5 算 SHA**。

- [最小新增编排脚本](../tools/prepare_chain311_time_contract.py)：仅复用已审阅生成器和正式 CPU preparation，输出路径独占创建。
- [实际命令与环境](../audit/chain311_preparation_20261001.command.sh)、[本地退出记录](../audit/chain311_preparation_20261001.local_run.json)、[日志](../audit/chain311_preparation_20261001.stdout.log)、[远端运行记录](../audit/chain311_preparation_20261001_metadata/preparation/run.json)。
- [完整 loader 验收](../audit/chain311_preparation_20261001_metadata/preparation/validation.json)、[独立集合/来源汇总](../audit/chain311_preparation_20261001_metadata/summary.json)、[正式 protocol 验收](../audit/chain311_preparation_20261001_metadata/prepared_run/protocol.json)。
- [本地元数据镜像索引](../audit/chain311_preparation_20261001_metadata/MIRROR_INDEX.json)：仅 JSON/JSONL/YAML，没有复制 7,775 个 NPZ 或 HDF5，不能当作完整本地 bundle。

10:04:51 UTC [最终只读状态](../audit/runtime_status_chain_prepared_20261001.json)：Combination 六 rank 都已完成 11/13 epoch 并继续运行；Chain 为 `prepared`、无 worker；本次 CPU PID 1312544 已退出。项目占用 **158,543,689,157 / 200,000,000,000 bytes**，所有分类均在限额内，剩余 41,456,310,843 bytes。下一步由总控等待 Combination 完整完成并核实终态 checkpoint/state，再决定评估和 Chain 的 GPU 排程；本任务没有启动这些动作。
