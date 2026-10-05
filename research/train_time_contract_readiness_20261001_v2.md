# 完整训练池时间合同：05:54 UTC 固定快照的证据与缺口

新快照覆盖当时已完整发布的 **442/475 个 TRAIN 文件、8,840 个 train demo**。全部 **1,818,894 个相邻 joint/state 对**精确满足 `obs_joint[t] == states[t+1,1:8]`，状态时间增量符合 20 Hz，未发现字段、布局、数值、时钟或来源变化异常。同一个固定快照的来源元数据仍归入此前 13 层，**没有新增来源层**。

这扩大了逐 UID 的低维证据；没有把关节结果当成全部 RGB 的验证，没有修改 35 UID allowlist 或生成标签。仍有 **33 个 chain TRAIN 文件 / 660 个计划 train demo** 在冻结时未发布，不能声称整个 475 文件池已完成合同验收。

## 实际执行

冻结与低维审计：2026-10-01 **05:54:37.688–05:55:54.448 UTC**，约 77 秒，纯 CPU，exit 0。来源元数据复用这个已固定的 snapshot，**没有再扫描一次目录来混入后续发布项**。不读取或复制 RGB，不访问 val/test 数组，不使用 GPU。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout 900 /data/guanchenhao/envs/bpp-cu128/bin/python -B \
  /home/guanchenhao/TS_BPP/tools/audit_canonical_train_joint_time.py \
  --plan /data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json \
  --canonical-root /data/guanchenhao/ts_bpp/data/canonical \
  --out-dir /data/guanchenhao/ts_bpp/audit/NEW_TRAIN_JOINT_SNAPSHOT
```

本次输出为远端 `/data/guanchenhao/ts_bpp/audit/train_joint_full_snapshot_20261001_v2`，本地同名镜像。来源元数据检查调用既有 `inventory_libero_save_sources.inspect_source`，输入严格为其 `snapshot.json` 的同一 train 列表；输出 `save_source_inventory_20261001_v2/inventory.json`。

| 来源 | TRAIN 文件 | train demo | 原始帧 | 精确 +1 相邻对 |
|---|---:|---:|---:|---:|
| firststep | 21 | 420 | 56,835 | 56,415 |
| secondstep | 146 | 2,920 | 518,077 | 515,157 |
| chain selected_inverse | 111 | 2,220 | 657,512 | 655,292 |
| combination inverse | 164 | 3,280 | 595,310 | 592,030 |
| 合计 | 442 | 8,840 | 1,827,734 | 1,818,894 |

motion 阈值 `1e−6 / 1e−4 / 1e−3 rad RMS` 下分别有 1,791,545 / 1,697,892 / 1,555,629 个可比较运动帧；三个阈值下各 8,840 个 demo 的唯一最佳 offset 均为 +1。主阈值 `1e−4` 的 offset +1 RMSE=0，offset 0 RMSE=`0.0098206870 rad`。没有把静止帧或 tied offset 强算成支持。

首 state time 约 0.25 秒的 demo 有 5,160 个，约 0.50 秒的有 3,680 个；所有 state 增量在 `[0.04999999999997229, 0.0500000000000167]` 秒，按既定 `1e−8` 秒容差无异常。首时钟不可统一成同一个采集 tick。

## 与已回放来源层的对照

与此前 436 文件元数据快照相比，新增 6 个 chain 文件：已有第 3 层（混合 seed、0.50 秒）从 45 增至 48，第 5 层（有 seed、0.50 秒）从 59 增至 62；其他 11 层数量不变。全部属于已做代表性 RGB/action 回放的元数据层。与先前 429 文件完整 joint 审计相比，本次增加 13 文件、260 train demo。

已回放来源的宏观证据见 [13 层报告](libero_saved_source_time_contract_20261001.md)：31 个不同 train UID，新增 22 个演示的 before RGB 两相机 110/110 最近 `obs[k−1]`；after 仍有明确不一致。这里的来源匹配是完整 BDDL 父目录、env 父目录、XML 资产来源、首时钟、seed/abs-action 字段类与控制频率匹配，**不是历史生成代码 commit 一致的证明**。

## 正式协议仍需明确的边界

1. **剩余 33 个 TRAIN 文件**需要在发布后进入新的冻结快照，补齐低维字段/时钟与来源签名核对；新签名或异常必须保留、定位，不能自动套用已有规则。
2. **来源层代表性回放与逐 UID 全量 RGB 验证不同。** 当前证据支持把已回放层作为显式 R1 宏观时间约定的依据，但若正式实验选择按来源层推广，应在配置中固定 manifest/证据版本、来源匹配条件、未知来源拒绝规则，并明确这是协议假设。此次没有执行这种推广，也没有扩大 allowlist。
3. **精确像素时间和成功语义尚未获得。** RGB 没有独立原生 timestamp，控制时间只能推导；恢复控制器/observable 状态不完整，after 最近邻偏差未消失。真实末观测 `obs[T−1]` 可以保留，`done=1` 不能转成成功或 W 的 completion 标签；失败恢复与 imitation 质量仍需独立证据。
4. **角色隔离继续保持。** 本次只有 TRAIN task 的 train UID；已有 25 val 仅完成单独工程时间核验，不参与标签/normalizer 拟合。这里没有给 test prompt 或其他未审阅 UID 生成合同。

可固定的纯索引定义仍为：`k≥1: obs_source_index=k−1, act_source_index=k, history_end_index=k−1`；action[0] 的存档 pre-obs 不存在；真实末观测单独读取，成功 unknown。regenerator 的先存 obs 分支继续作为另一合同处理。

## 可复核文件

- [固定 snapshot](../audit/train_joint_full_snapshot_20261001_v2/snapshot.json)，SHA `13563d1b90e8989d67f95125cdeac0514aeba684229bc4846a01f8a63e8b0fa6`。
- [全量汇总](../audit/train_joint_full_snapshot_20261001_v2/summary.json)，SHA `0317c6e6b09ff95dbb46d75fc5c824412d3151cc9634df95c957e2c8c2b2e093`；[逐 UID JSONL](../audit/train_joint_full_snapshot_20261001_v2/demonstrations.jsonl)。
- [同快照来源对照](../audit/save_source_inventory_20261001_v2/inventory.json)，SHA `6ef87bb419fbdfa5e8ce2a97fe29bc98c4fb810cb8646abb194dede8f78bdb10`。
- [独立验证](../audit/train_joint_full_snapshot_20261001_v2/validation.json)：8,840 UID 集合完全一致、无重复、所有来源 manifest hash/stat 未变，两项审计的 snapshot SHA 相同，0 新来源层。镜像 snapshot、JSONL、summary 与元数据 hash 均已检查。

本次直接复用已测试工具，没有新增模型代码、变更原数据、安装软件或下载数据集。后续新增发布内容不在本次统计内。
