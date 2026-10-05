# 已发布 train canonical 的完整关节/时间快照审计

2026-10-01 **04:59:02–05:00:17 UTC（北京时间 12:59–13:00）**，CPU 只读核验固定快照内全部 **429 个训练文件、8,580 个明确 train demo**。所有 **1,728,992 个可比较相邻对**都精确满足：

```text
obs/joint_states[t] == states[t+1, 1:8]    t = 0 ... T-2
```

每个 demo 都先根据其实际 `model_file` XML 检查 Panda 七关节顺序、joint defaults 和 flattened state 宽度，再使用该切片。没有仿真、GPU、RGB/depth/action 数组读取，没有读取 val/test 数组，也没有扩展 10 UID 的 RGB/action sidecar allowlist。

## 固定范围

先检查现有审计：已有 3 文件 / 150 demo、8 文件 / 200 demo 的关节审计及 5 任务 × 2 demo 的 RGB/action 回放，没有等价的完整 train 快照结果。

本次在读取任何关节/state 数组前，固定已发布 train manifest 的路径集合、内容 SHA、canonical stat、来源 revision/SHA 和各文件 20 个 train episode UID。检查 manifest 的 20 train + 5 val 配额，但**只有 train UID 进入数组读取循环**。快照冻结后发布的新文件不加入本轮。

| 来源 | 固定文件数 | train demo | 总帧 | `+1` 精确匹配相邻对 | 主阈值运动帧 |
|---|---:|---:|---:|---:|---:|
| chain / firststep | 21 | 420 | 56,835 | 56,415 / 56,415 | 52,628 |
| chain / secondstep | 146 | 2,920 | 518,077 | 515,157 / 515,157 | 463,618 |
| chain / selected_inverse | 98 | 1,960 | 567,350 | 565,390 / 565,390 | 533,204 |
| combination / combinations_inverse | 164 | 3,280 | 595,310 | 592,030 / 592,030 | 562,630 |
| 合计 | **429** | **8,580** | **1,737,572** | **1,728,992 / 1,728,992** | **1,612,080** |

完整计划有 475 个 train 文件；快照时仍有 **46 个 train 文件 / 920 个计划保留 train demo** 未发布，均不在本次结论内。Combination 的 164 个 train 文件均已覆盖；Chain 覆盖 265/311。20 个官方 test 文件不进入本次快照或数组审计。

## 运动帧与 offset 比较

直接复用 [libero_joint_time_audit.py](../tools/libero_joint_time_audit.py) 的 `verify_state_layout`、`offset_errors`、`summarize`。偏移候选 `−2,−1,0,+1,+2` 使用共同 `t=2…T−3`；运动 mask 为候选窗口四个相邻 state 对的最小七关节 RMS 位移，阈值沿用此前的 `1e−6 / 1e−4 / 1e−3 rad`。没有基于本次结果重新选择阈值。

| 运动阈值 | 保留运动帧 | 唯一最佳 `+1` 的 demo | `+1` RMSE / median / p95 | 同索引 offset 0 RMSE（rad） |
|---|---:|---:|---:|---:|
| 1e−6 | 1,702,465 | 8,580 / 8,580 | 0 / 0 / 0 | 0.0095584262 |
| 1e−4（主） | 1,612,080 | 8,580 / 8,580 | 0 / 0 / 0 | 0.0098166026 |
| 1e−3 | 1,475,665 | 8,580 / 8,580 | 0 / 0 / 0 | 0.0102505700 |

共同候选帧总数为 1,703,252；本轮没有整条 demo 运动帧为空或最佳 offset 并列。主阈值 offset 0 的 pooled median 为 `0.0077075996 rad`。所有 offset 的 RMSE、median、p95 和每 demo 统计均保留，没有把重复帧当独立实验次数，也没有生成匹配标签或成功标签。

## State 时钟、缺失与异常

所有 8,580 demo 的环境元数据均声明 20 Hz；所有 state 时间相邻增量的整体范围为：

```text
0.04999999999997229 ... 0.05000000000001670 seconds
```

在事先定义的 `1e−8 s` 容差下，没有偏离 0.05 s、非正增量或非有限时钟。缺失 states/joint_states/model_file、XML 布局失败、维度/长度不符、非有限关节值均为 **0**；manifest 拒绝 **0**，demo/file 读取异常 **0**。

**同一来源目录也混有不同的 state 初始时钟。** 本次每个文件内部的 20 个 train demo 初始时钟一致，但不能从 source directory 推断唯一初始 tick：

| 来源 | 首 state time≈0.25 s 的 demo | 首 state time≈0.50 s 的 demo |
|---|---:|---:|
| firststep | 180 | 240 |
| secondstep | 2,920 | 0 |
| chain selected_inverse | 20 | 1,940 |
| combination inverse | 2,040 | 1,240 |
| 合计 | 5,160 | 3,420 |

因此 sidecar 仍应使用当前发布数组的 source index，不能按目录名统一减去五个原始采集 tick。State 的 20 Hz 时钟也不是 RGB 独立 timestamp 的证明。

## 证据与复现

- [snapshot.json](../audit/train_joint_full_snapshot_20261001/snapshot.json)：固定路径、manifest SHA、来源版本、文件 stat、train UID。
- [summary.json](../audit/train_joint_full_snapshot_20261001/summary.json)：逐文件前后 stat/manifest hash、分来源结果、偏移指标、例外列表。
- [demonstrations.jsonl](../audit/train_joint_full_snapshot_20261001/demonstrations.jsonl)：8,580 条逐 demo 低维统计，不含 RGB。
- [validation.json](../audit/train_joint_full_snapshot_20261001/validation.json)：独立检查 UID 集合恰好等于快照、无重复、所有索引对计数/时间元数据一致，及下载后审计文件 hash。
- [调用层](../tools/audit_canonical_train_joint_time.py)、[新增测试](../tools/test_audit_canonical_train_joint_time.py)：三个新测试和三个既有关节核心测试均通过。新测试用不可解析 RGB 外链确认数组核验不需要 RGB，并验证 train/val/test 隔离、晚发布项排除及真实异常保留。

429 个来源文件的 size/mtime、发布 manifest SHA 在本次核验前后均未变；**没有重新扫描整个 HDF5 做全文件 SHA**。三个主结果文件合计 31,680,074 bytes，只包含索引来源与低维统计，未复制 RGB。

实际远端目录为 `/data/guanchenhao/ts_bpp/audit/train_joint_full_snapshot_20261001`，已同步同名本地审计目录。命令由 900 秒上限限制，实际约 75 秒 exit 0：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout 900 /data/guanchenhao/envs/bpp-cu128/bin/python -B \
  /home/guanchenhao/TS_BPP/tools/audit_canonical_train_joint_time.py \
  --plan /data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json \
  --canonical-root /data/guanchenhao/ts_bpp/data/canonical \
  --out-dir /data/guanchenhao/ts_bpp/audit/NEW_TRAIN_JOINT_SNAPSHOT
```

工具拒绝覆盖已有输出目录；复现时必须指定新目录。它保持原核心算法不变，仅增加固定 train 快照、相邻帧全范围检查与时间/异常记录。

## 结论边界

这次把**关节字段的保存索引事实**扩展到快照内全部 train demo；它不证明全部训练文件的 RGB/action 因果合同、控制器观测延迟、恢复标签或 completion 语义。最后 `obs[T−1]` 没有存档 `states[T]` 可比较，不能由本次 `T−1` 个相邻对给它补造状态或成功结论。

未修改 canonical、R0、sampler、已有因果 sidecar 或 allowlist。后续新发布的 46 个训练文件需要另一次明示快照核验；将 RGB/action 合同推广到其他来源仍需相应回放或可追溯生产证据。
