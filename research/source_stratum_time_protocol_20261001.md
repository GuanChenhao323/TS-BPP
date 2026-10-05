# 来源层推广的 R1 时间合同：固定已发布快照

2026-10-01 06:18:04 UTC 固定 **446 / 475 个 TRAIN 文件**：Chain 282、Combination 164。全部通过；纳入 **8,920 train + 2,230 val = 11,150 UID**，逐任务保留原 20/5 配额。29 个未发布任务不在本合同内，本轮没有为追赶采集进度再次冻结。没有读取 test、RGB/action payload，没有拟合 normalizer 或语义标签，也没有启动训练。

这份合同采用**明确披露的来源层推广假设**：从已回放的保存来源推广宏观 post-action 保存顺序，同时要求每个纳入 UID 的完整 joint/state 时序、来源签名和当前源文件身份通过核验。它**不是** 11,150 UID 各自完成 RGB 回放的声明，不能作为完成度、成功或 imitation-quality 标签。

## 真实结果与边界

| 已冻结来源目录 | 任务 | train | val |
| --- | ---: | ---: | ---: |
| `libero_goal_chain_firststep_view` | 21 | 420 | 105 |
| `libero_goal_chain_secondstep_view` | 146 | 2,920 | 730 |
| `libero_goal_chain_selected_inverse_view` | 115 | 2,300 | 575 |
| `libero_spatial_selected_combinations_inverse_view` | 164 | 3,280 | 820 |
| 合计 | 446 | 8,920 | 2,230 |

- 全部 **2,310,150** 对满足 `obs/joint_states[t] == states[t+1, 1:8]`，最大绝对误差与 RMSE 都为 0：train 1,848,142 对，val 462,008 对。每条 XML 都验证 Panda 前七个 hinge 关节顺序及 state 展平宽度。
- 全部 state 时钟符合 20 Hz，逐增量范围 `[0.04999999999997229, 0.0500000000000167]` 秒，容差 `1e-8`；0 个异常/字段缺失/新来源。初时钟 0.25 秒：train 5,160、val 1,290；0.50 秒：train 3,760、val 940。
- 来源固定依据 [已回放 13 层证据](libero_saved_source_time_contract_20261001.md)，引用 SHA `499a47163d655611db7ae36ed1e2393373fbcca114679714355239b4e13c246c`。此前回放的 after-step RGB 邻帧偏差仍保留，不改写为精确像素复现。
- 匹配字段是保存目录、两个 BDDL parent、LIBERO XML asset 前缀、20 Hz、初时钟、seed/abs_actions 存在组合。原 13 层中的 seed 组合是文件级集合；这里显式投影到逐 UID 成员资格。seeded UID 同时属于 mixed/seeded-only 层时，记录全部候选，优先较窄层；缺 seed 的 val 必须属于已回放缺 seed 类，不能借用 seeded 类。未知资源路径拒绝。
- 任何 UID 不通过则整任务拒绝，保留全部失败证据，不能删除坏 val 后凑训练配额。本次冻结与逐 UID 检查均无拒绝。
- 重新核验的是 published-manifest SHA、源文件 size/mtime 和已记录 canonical SHA；**未重新读取完整 HDF5 计算 SHA**，也未证明逐 UID RGB 微观时间。源文件当前统计在开始、读取后、发布前、独立 loader 验收时检查。

## 可消费的索引合同

保持 `schema_version=tsbpp-causal-time-indices-1`，增加显式 `evidence_type=source_stratum_protocol_v1`。旧 35 UID bundle 没有修改，旧证据仍走独立兼容分支。

对原始长度 T：查询 `k=1..T-1` 使用 `obs_source_index=k-1`、`act_source_index=k`、`history_end_index=k-1`，后者是已执行 raw action 的包含端点。`action[0]` 没有存档 pre-observation，不构造完整 effect tuple；真实 `obs[T-1]` 作为单独终端观测，不泄露给较早 query。终端 action、success 均为 `null`，`done=1` 不转成成功。

`episodes.jsonl` 每 UID 记录 role、raw_length、源 manifest/stat、canonical 已记录 SHA、NPZ SHA、`time_evidence_sha256` 与 `source_stratum_id`；`time_evidence.jsonl` 保留逐 UID 全序列关节/时钟证明、XML SHA、实际来源签名及命中的已审阅层。`per_uid_rgb_verified=false`、`semantic_labels_generated=false`。Top-level 不伪装成原 `evidence_suite_sha256s` 的逐 UID 回放集合。

完整远端 bundle：

```text
/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json
SHA256 c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd
```

其他固定摘要：

| 内容 | SHA256 |
| --- | --- |
| `snapshot.json` | `bc8baba01e7f8eedf780ff5a62b9e338c259e2f7f4559a77c58a56a82e202a8f` |
| `episodes.jsonl` | `d27488d0fb86fd875c6d6663cb00691f43846b7dbb1fe9899cb14f6f85d3edcc` |
| `time_evidence.jsonl` | `df67dcb6a10d32b1ee1e8d01ad2ec9e0272875f610e270281b9ade0a56bcedbd` |
| 批准的 200 GB 计划 | `6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712` |

远端共 11,150 个 NPZ；验证前 bundle 75,290,864 bytes。固定源 canonical 合计 108,264,395,211 bytes（仅统计，未复制）。[本地 metadata 镜像](../audit/source_protocol_snapshot_20261001_v1_metadata/MIRROR_INDEX.json) 保留 JSON/JSONL 和日志，**没有重复下载 NPZ 或源数据**，不能将该镜像当作完整本地 bundle。

## 实现与实测

- 新增 [生成工具](../tools/promote_causal_time_sidecar.py)、[协议验证 helper](../implementation/tsbpp/source_stratum_contract.py)、[聚焦测试](../tools/test_promote_causal_time_sidecar.py)。[causal_replay.py](../implementation/tsbpp/causal_replay.py) 仅增加新证据类型分支，保留旧合同逻辑；没有改 dataset、workspace、R0 或 canonical。
- 31 项 CPU 测试通过：新协议 10、既有 causal loader 10、既有 sidecar 11。覆盖未知来源、坏 val、固定配额、真实数组合同、源变化、输出保护、部分写入失败、重新哈希后的坏证据及旧类型降级拒绝。合成 RGB/action 是不可读取 ExternalLink，确保工具不依赖其 payload。
- 真实 CPU 审计 06:18:06–06:20:36 UTC，PID 542599；[launch 与完整命令/环境](../audit/source_protocol_snapshot_20261001_v1_metadata/run.launch.json)、[日志](../audit/source_protocol_snapshot_20261001_v1_metadata/run.log)、[汇总](../audit/source_protocol_snapshot_20261001_v1_metadata/audit_summary.json)。GPU 禁用，OMP/OpenBLAS/MKL 单线程，无安装或新增下载。
- 06:20:57–06:21:39 UTC 用隔离新 `CausalReplayContract` 实际加载全部 NPZ，核验全部 JSONL/NPZ SHA，并对每个 UID 调用 `validate_episode` 再验 manifest、role、长度和源 stat；[结果 passed](../audit/source_protocol_snapshot_20261001_v1_metadata/validation.json)。旧 35 UID manifest SHA 仍为 `4963b972d422b6c8d738320c3c079915a4f95f0ed13693339a8b4cf1b151261b`。

现有远端训练代码没有被本任务替换。实测 loader 位于 `/home/guanchenhao/TS_BPP/source_protocol_staging_20261001/implementation/tsbpp/`；[隔离部署文件 SHA 清单](../audit/source_protocol_stage_20261001.json)。正式 loader 接入需同步本地 `causal_replay.py` 与 `source_stratum_contract.py` 两个文件，由 root 执行；本任务未启动任何正式训练，也未更改 Combination 13 / Chain 7 epochs、`max_train_steps=null` 的正式要求。

可重复的本地轻量检查：

```bash
.conda/envs/bpp-cu128/bin/python -B -m unittest discover -s TS_BPP/tools -p test_promote_causal_time_sidecar.py
.conda/envs/bpp-cu128/bin/python -B -m unittest discover -s TS_BPP/tools -p test_causal_time_sidecar.py
PYTHONPATH=TS_BPP/implementation:BPP:BPP/deps/LIBERO:BPP/deps/robomimic .conda/envs/bpp-cu128/bin/python -B -m unittest discover -s TS_BPP/implementation/tests -p test_causal_replay.py
```
