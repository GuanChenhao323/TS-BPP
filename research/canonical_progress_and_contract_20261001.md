# 2026-10-01 已发布 canonical 进度与关节契约扩展核验

02:07:38–39 UTC（北京时间 10:07）固定快照：**396/495 个 canonical 已完整发布，396 项 manifest/文件大小/配额检查通过，0 项不一致。** 后续发布项不包含在此快照中。采集仍在运行，剩余 99 项均为 chain 的训练任务。

| suite / 来源 split | 已完成 / 计划 | 保留 train / val / test demo | 累计原始源 bytes | canonical bytes |
|---|---:|---:|---:|---:|
| combination / train | 164 / 164 | 3,280 / 820 / 0 | 148,934,512,632 | 35,548,896,692 |
| combination / test | 10 / 10 | 0 / 0 / 500 | 9,864,419,455 | 4,735,116,118 |
| chain / train | 212 / 311 | 4,240 / 1,060 / 0 | 209,660,504,687 | 48,426,727,089 |
| chain / test | 10 / 10 | 0 / 0 / 500 | 15,848,669,194 | 7,328,470,650 |
| 合计 | 396 / 495 | 7,520 / 1,880 / 1,000 | 384,308,105,968 | 96,039,210,549 |

全部已完成 train 文件均为 **20 train + 5 val**；全部已完成 test 文件均保留其 manifest 记录的全部 50 个 source demo。总计原始 19,800 demo，保留 10,400 demo、2,050,877 帧。已保留数组的逻辑字节数为 203,715,552,234；表中 canonical 大小同时受 demo 选择和无损压缩影响，不能将原始/输出比值解释为纯压缩率。

累计源大小 384.31 GB 表示先后处理过的完整源文件量，**不是当前存盘量**。02:10:15 UTC 的独立 stat 快照为：data/cache 96,135,009,972 B、staging 1,681,923,218 B、checkpoints/logs/diagnostics 6,793,992 B，合计 **97,823,727,182 B（97.824 GB）**，均低于 165/5/30 GB 分类上限和 200 GB 总上限。采集并行运行，该快照不能代表整个下载期间的历史峰值。

证据：[完整发布快照](../audit/canonical_progress_20261001.json)、[实时分类存储快照](../audit/canonical_storage_20261001.json)。本次仅检查 manifest 记录的来源 SHA/revision、actual stat 大小和 episode 配额；**没有重新读取约 96 GB canonical 计算全文件 SHA**。原有转换完成状态与逐块核验声明保留在发布 manifest 中。

## 时间契约扩展

在已完成 train 来源内，按各 source directory 的 `SHA256(task_uid)` 排序，各选前 2 个文件。该规则不依赖误差或语义标签，选中 8 个 canonical，共 200 demo（160 个 train、40 个 val）。本次只是字段诊断，没有拟合任何标签；**没有读取任何 test HDF5 的数组内容**。

沿用原 [libero_joint_time_audit.py](../tools/libero_joint_time_audit.py)，重新校验每个实际 XML 的 Panda 关节顺序、状态宽度和 defaults 后，比较 `obs/joint_states[t]` 与 `states[t+offset,1:8]`。所有 offset 共用 t=2…T−3，运动筛选及指标定义见 [前次索引核验](time_alignment_probe_20260930.md)。主阈值为相邻关节 RMS 位移的窗口最小值大于 `1e-4 rad`。

| 训练来源 | 已发布文件数 | 本次文件 / demo | 主阈值有效帧 | offset 0 RMSE（rad） | offset +1 RMSE |
|---|---:|---:|---:|---:|---:|
| chain / firststep_view | 21 | 2 / 50 | 5,706 | 0.01299073 | 0 |
| chain / secondstep_view | 146 | 2 / 50 | 8,760 | 0.00678697 | 0 |
| chain / selected_inverse_view | 45 | 2 / 50 | 14,396 | 0.00960013 | 0 |
| combination / combinations_inverse_view | 164 | 2 / 50 | 7,677 | 0.01163543 | 0 |
| 合计 | 376 | 8 / 200 | 36,539 | 0.01010706 | 0 |

**200/200 个 demo 的唯一最佳 offset 都为 +1**，即在检查过的运动片段中，`obs_joint[t] == states[t+1,1:8]` 精确成立；160 个 train 与 40 个 val demo 分别均满足。主阈值下 pooled median：offset 0 为 0.00736733 rad，offset +1 为 0。阈值 `1e-6 / 1e-4 / 1e-3` 分别保留 `39,196 / 36,539 / 34,156` 帧，三者均为 200/200 最佳 +1，+1 误差为零。总读取低维序列为 40,092 帧；未读 RGB/depth，未运行仿真或使用 GPU。

实际执行 02:08:54–56 UTC，exit 0。输入文件 size/mtime 前后均未变。各文件、各 demo 和全部五个 offset 的 RMSE/median/p95 见 [扩展结果](../audit/libero_joint_time_extension_20261001.json)；选样规则、输入路径、原脚本 SHA 与快照 SHA 见 [执行记录](../audit/libero_joint_time_extension_20261001.command.json)。

该结果扩大了关节字段索引事实的覆盖范围，仍只涉及抽样的 8 个训练来源文件。它没有验证 RGB/action 的采样时机、控制器缓存延迟、首帧 settling、任务语义/恢复标签或策略效果，不能直接据此对全部数据统一移位。

新增的 [summarize_libero_canonical.py](../tools/summarize_libero_canonical.py) 只读完整发布 manifest 和文件 stat；本次真实运行约 1 秒。没有修改采集工具、原始数据、canonical 或模型/reader 文件，也没有新增数据下载。

## 现成原始 BPP 检查点核查

02:12:55 UTC，只读检查历史项目模型目录和常见 Hugging Face 作者模型缓存：**未发现已下载的作者官方 LIBERO-Gen 检查点**。本地 `bpp_artifacts/models` 也没有 LIBERO/Gen 权重。该“未发现”仅覆盖 [列明的路径范围](../audit/libero_checkpoint_availability_20261001.json)，没有扩大到整台服务器。 02:19:08 UTC 补查历史运行实际使用的 `HF_HOME=/data/guanchenhao/hf_cache`：`hub` 目录存在，但没有名称含 `libero` 或 `austinpatel` 的模型缓存目录；该实际缓存路径已补入检查范围。

远端实际存在：

| 路径（均位于 `/data/guanchenhao/bpp_runs/libero_all_seed0_5gpu_20260918/checkpoints/`） | bytes | 对应来源 |
|---|---:|---|
| `latest.ckpt` | 6,914,481,934 | 我们在原始 LIBERO-130 的 seed-0 复现训练，配置 `libero_policy_dunetp` |
| `epoch=0012-test_mean_score=0.970.ckpt` | 6,914,481,934 | 同一复现训练的较早检查点 |

来源记录：[历史定量核验 README](../../bpp_artifacts/experiments/bpp_paper_validation_20260923/README.md:40)。它们属于原始五个 LIBERO suite，不是作者发布的 Gen Combination/Chain 权重。相同字节数不代表内容重复，本次没有删除或加载任何检查点。

上游文档列出的发布入口分别是 [原 LIBERO](../../BPP/docs/libero.md:53)、[Gen Chain / no-secondstep / Combination](../../BPP/docs/liberogen.md:117)。仅核对了文档与现有文件，没有下载这些发布权重，也没有将历史“用官方代码独立训练”误记为“官方作者检查点”。
