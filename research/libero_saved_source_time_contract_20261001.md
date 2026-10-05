# 13 个存档来源层的 RGB/action 时间证据

在固定 **436/475 个已发布 TRAIN task** 的快照上，新增 **11 task × 2 train demo** 回放已经完成。结合此前 10 个 train demo，覆盖当前观察到的全部 13 个元数据层，涉及 15 个 task、31 个不同 train UID。共 32 次 demo 回放包含一个重复 UID，不能当成 32 个独立样本。

新增 22 个 demo 的非首 anchor，恢复前两路 RGB **110/110** 均最近 `obs[k−1]`，关节与该存档帧的误差全部精确为零，支持这些已回放 UID 的宏观 post-action 索引。after RGB 仍存在偏差，不能声称精确重放或生成完成标签。**没有扩大已有 35 UID sidecar allowlist，没有修改 canonical、R0 或训练配额。**

## 固定来源与选样

05:22:15–05:22:28 UTC 冻结并读取已完成 TRAIN manifest、data/demo 属性，以及每个 train demo 的 `states[0,0]`。没有读取 val/test 数组或批量 RGB。快照包括 firststep 21、secondstep 146、chain selected_inverse 105、combination 164 个文件；当时尚未发布的 **39 个 chain TRAIN 文件**不进入本次快照。全 475 文件的覆盖仍需后续冻结快照核对。

[snapshot.json](../audit/save_source_inventory_20261001/snapshot.json) 保存源 manifest SHA、canonical SHA 记录、stat 和 train UID；[inventory.json](../audit/save_source_inventory_20261001/inventory.json) 保存实际 BDDL 父路径、env BDDL 父路径、XML 资产前缀、首时钟和 seed/abs_actions 差异。**这些层是观察到的元数据差异，不能证明历史生成程序的 commit。**

保存父路径简称：A 为 `2026-04-09/run_1775801159_8446965/.../libero_goal_extra`，B 为 `2026-01-15/run_1768464177_27736/.../libero_spatial_extra`，C 为原 `libero_goal`，D 为原 `libero_spatial`。完整绝对/相对父路径及 XML 资产来源均保留在上述 JSON，未把不同日期目录合并。

| 层 ID | 发布目录 | 保存父路径 | 首 state 秒 | seed / abs_actions | 快照文件数 | 已回放不同 train UID |
|---:|---|---|---:|---|---:|---:|
| 0 | secondstep | A | 0.25 | seed 混合；均有 abs | 55 | 2 |
| 1 | secondstep | A | 0.25 | 均有 | 91 | 2 |
| 2 | firststep | A | 0.50 | seed 混合；均有 abs | 9 | 2 |
| 3 | chain selected_inverse | A | 0.50 | seed 混合；均有 abs | 45 | 4 |
| 4 | firststep | A | 0.50 | 均有 | 3 | 2 |
| 5 | chain selected_inverse | A | 0.50 | 均有 | 59 | 2 |
| 6 | combination inverse | B | 0.25 | seed 混合；均有 abs | 34 | 2 |
| 7 | combination inverse | B | 0.25 | 均有 | 59 | 2 |
| 8 | combination inverse | B | 0.50 | seed 混合；均有 abs | 27 | 3 |
| 9 | combination inverse | B | 0.50 | 均有 | 35 | 2 |
| 10 | firststep | C | 0.25 | 均无 | 9 | 4 |
| 11 | chain selected_inverse | C | 0.25 | 均无 | 1 | 2 |
| 12 | combination inverse | D | 0.25 | 均无 | 9 | 2 |

每个未覆盖层按 `SHA256(task_uid)` 选第一个 task；任务内按 seed/abs 字段类分别选 `SHA256(episode_uid)` 最小的 train demo，补至两个。另为此前只回放有 seed 演示的两个混合 seed 层补查缺 seed 情况。没有根据 RGB 结果选样或删除不一致样本。

精确 UID、角色、来源 SHA、选样元数据和 BDDL 路径见 [batch0 计划](../audit/save_source_inventory_20261001/alignment_save_source_plan_20261001_batch0.json) 与 [batch1 GPU5 计划](../audit/save_source_inventory_20261001/alignment_save_source_plan_20261001_batch1_gpu5.json)。batch1 初版 GPU1 计划仅作为 GPU 分配前的计划记录，未执行。原始 chain 0.25 秒来源为 `open_the_top_drawer_and_put_the_bowl_inside`，选中 demo_46、demo_40；不能把全部 chain 文件归为 0.50 秒生成来源。

## 实际运行与偏差

环境仍为 `/data/guanchenhao/envs/bpp-cu128/bin/python`、BPP `/home/guanchenhao/BPP`、现有 LIBERO config、EGL、单线程数学库。两个独立 runner：GPU1/PID407629，05:39:27–05:48:59 UTC，16 demo；GPU5/PID407630，05:39:27–05:43:10 UTC，6 demo。每个 demo 前均有显存、util、compute 与 C/G pmon 检查。GPU5 在 05:43:22、GPU1 在 05:50:30 检查无 C/G、util=0，均已释放。

每 demo 恢复 `0,1,5,6,mid,last` 六个 anchor，执行至多两步；共 132 个恢复窗口、242 个原始 action step。主统计仍只计算各窗口第一步，运动阈值仍为 `1e−4 rad RMS`。

| 新增 22 demo 的 RGB 比较 | agentview | eye-in-hand |
|---|---:|---:|
| before 最近 `obs[k−1]`，所有非首 anchor | 110/110 | 110/110 |
| 其中运动 anchor | 97/97 | 97/97 |
| after 最近 `obs[k]`，运动 anchor | 115/119 | 112/119 |
| after，全部 anchor | 125/132 | 112/132 |
| after，仅末端 anchor | 17/22 | 4/22 |

20 个 anchor 至少有一项 RGB 最近邻不支持预期，其中 7 个属于既定运动阈值以上。尤其 batch0 的 16 个末 anchor，手眼 after **0/16** 最近 `obs[k]`；它们的 before 全部仍最近 `obs[k−1]`。不能隐去这个差异，也不能把末帧、`done=1` 或最近邻排名当作完成标签。

新增 before joint L2 max 为 0；after joint L2 median `0.0006177851`、max `0.0024550027 rad`。现有源码的 step 后保存顺序、before RGB/state 还原和完整 joint 顺序支持宏观因果合同；短段恢复未保存控制器内部状态与 observable 相位，不能据此证明精确传感器时刻或每个 after 偏差的具体原因。

对同一 22 个 TRAIN UID 另外检查完整低维序列：[joint_time_selected_train_complement.json](../audit/save_source_inventory_20261001/joint_time_selected_train_complement.json)。**4,144/4,144** 相邻关节对精确 `obs_joint[t] == states[t+1,1:8]`，20 Hz 时间增量、字段和 XML/Panda 关节布局均无异常。此项补充而不替代 RGB/action 实测。

完整 [batch0 suite](../audit/alignment_save_source_20261001_batch0/suite.json)、[batch0 summary](../audit/alignment_save_source_20261001_batch0/summary.json)、[batch1 suite](../audit/alignment_save_source_20261001_batch1/suite.json)、[batch1 summary](../audit/alignment_save_source_20261001_batch1/summary.json) 已同步本地。所有逐 demo 报告 SHA 已核对、source size/mtime 未变；没有重算整个 RGB 文件的 SHA。

## 可供后续协议引用的边界

[stratified_rgb_action_evidence.json](../audit/save_source_inventory_20261001/stratified_rgb_action_evidence.json) 给出逐层签名、所有对应 train UID、suite/report SHA、重复 UID、全部新增不一致 anchor 与未发布数量。其 SHA256 为 `499a47163d655611db7ae36ed1e2393373fbcca114679714355239b4e13c246c`。

对已回放来源支持 `k≥1: obs[k−1] → action[k]`、`history_end_index=k−1`，真实末项独立为 `obs[T−1]`，成功 unknown。现有 [35 UID 工程包](libero_val_time_contract_20261001.md) 不变；这次结果**没有自动授予其他 UID 该合同**。完整池协议仍需核对未发布文件有无新增来源、保持 train/val/test 角色隔离，并由显式配置固定证据版本。regenerator 的先保存 obs 分支仍不可凭名称直接归入此合同。

工具改动限于 runner 的显式 GPU 参数、train/val 角色检查与隔离汇总/元数据工具。11 项 sidecar、3 项 runner、1 项元数据检查测试通过；没有安装、下载、修改全局配置或原始数据。
