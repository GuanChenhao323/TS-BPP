# 三个 LIBERO 文件的关节观测时间索引核验

实测结果：这 3 个已获批准的 HDF5 文件共 150 个 demo，在排除近静止片段后，全部 demo 都满足 **`obs/joint_states[t] == states[t+1, 1:8]`**，所比较元素的误差为精确零。这里确认的是两个保存字段之间的一帧索引关系；没有修改数据，也没有据此宣布动作、RGB 或全部 LIBERO 数据的时间契约已解决。

运行时间：2026-09-30 08:55:19–08:55:21 UTC。CPU 只读 HDF5/XML，无模拟器导入、仿真步进、RGB/depth 数据读取或 GPU 使用。

## 输入与索引依据

输入的固定发布版本、完整路径、批准范围见 [下载清单](../audit/libero_probe_download_plan_20260930.json)。远端根目录为 `/data/guanchenhao/ts_bpp/data`，三个任务按该清单顺序编号：

| 编号 | 文件所在 split / 任务简称 | demo | 总帧 | states 宽度 / nq / nv |
|---|---|---:|---:|---:|
| 0 | `libero_spatial_selected_combinations_inverse_view` / 两碗之间的组合搬运 | 50 | 7,675 | 92 / 48 / 43 |
| 1 | `libero_goal_chain_firststep_view` / `open_the_top_drawer` | 50 | 3,984 | 79 / 41 / 37 |
| 2 | `libero_goal_chain_selected_inverse_view` / `open_the_top_drawer_and_put_the_bowl_inside` | 50 | 10,208 | 79 / 41 / 37 |

确认 `states[:,1:8]` 的证据链：

1. 远端实际 robosuite 1.4.0 的 `utils/binding_utils.py:224` 与 `:240` 分别读取及保存 `[time, qpos, qvel]`。`robots/robot.py:160` 按 `robot_model.joints` 获取 qpos 地址，`:186` 的 `joint_pos` 按该顺序返回 qpos。源码路径、哈希及摘录见 [索引证据](../audit/libero_joint_state_index_evidence_20260930.json)。
2. 本地同版 `models/base.py:527,541,596` 与 `utils/mjcf_utils.py:687` 表明机器人关节列表沿 XML 树遍历形成；Panda 原始 XML 的关节顺序为 joint1…joint7。LIBERO `scripts/create_dataset.py:201,243` 将 `robot0_joint_pos` 写入 `obs/joint_states`；BPP `regenerate_libero_dataset.py:177,203` 使用同一字段映射。
3. 检查了全部 150 个 demo 的实际 `model_file`：前七个运动关节均为 `robot0_joint1`…`robot0_joint7`，其后才是夹爪和物体关节。每个 XML 均通过 joint type defaults 检查及 `states_width == 1+nq+nv` 检查。保存 XML 省略了 hinge 的 `type`，但无 defaults 将其改成别的类型；MuJoCo 官方文档规定默认类型为 hinge，qpos 顺序按运动树排列。见 [MuJoCo 3.3.0 joint 定义](https://mujoco.readthedocs.io/en/3.3.0/XMLreference.html#body-joint)。

因此本次比较有可核验的状态索引依据，不是根据“Panda 应该有 7 个关节”直接猜切片。该结论仍只覆盖检查过的模型 XML；并未独立确定历史数据生产环境的全部版本。

## 方法与结果

偏移定义：比较 `obs_joint[t]` 与 `stored_qpos[t + offset]`，offset 为 −2、−1、0、+1、+2。所有偏移共用 `t=2…T−3`，排除首尾各两条观测，避免不同偏移具有不同覆盖范围。总共同候选帧为 21,267。

运动筛选：对 `q[t−2:t+3]` 内四对相邻状态分别计算 7 关节 RMS 位移，要求四者的最小值大于阈值。主阈值为 `1e-4 rad`，并报告 `1e-6`、`1e-3 rad` 的敏感性检查。筛选只依赖状态运动，对所有偏移一致。以下 RMSE 为所有选中帧、7 个关节的总体 RMSE；median 为逐帧 7 关节 RMS 的中位数，单位均为 rad。

| offset | 全部文件 RMSE | 全部文件 median |
|---:|---:|---:|
| −2 | 0.04064172 | 0.02935220 |
| −1 | 0.02720696 | 0.01962647 |
| 0 | 0.01364021 | 0.00987513 |
| **+1** | **0** | **0** |
| +2 | 0.01363629 | 0.00987316 |

| 文件 | 主阈值选中帧 | offset 0 RMSE / median | offset +1 RMSE / median | 每 demo 最佳 offset |
|---|---:|---:|---:|---|
| 0 | 7,439 | 0.01128040 / 0.00815850 | 0 / 0 | +1，50/50 |
| 1 | 3,514 | 0.01145516 / 0.00735106 | 0 / 0 | +1，50/50 |
| 2 | 10,008 | 0.01578040 / 0.01368839 | 0 / 0 | +1，50/50 |
| 合计 | 20,961 | 0.01364021 / 0.00987513 | 0 / 0 | +1，150/150 |

阈值 `1e-6 / 1e-4 / 1e-3 rad` 分别保留 `21,267 / 20,961 / 19,771` 帧；三种阈值下均为 `150/150` 个 demo 唯一最佳 offset=+1，+1 的 RMSE 和 median 均为 0。两个字段的保存 dtype 均为 float64。每 demo 的全部偏移 RMSE/median/p95、有效帧数、唯一最优差距和 XML 哈希在 [完整 JSON](../audit/libero_joint_time_audit_20260930_v2.json) 中。

保存状态的时间列相邻间隔均约 0.05 秒，仅有 float64 舍入差。这不证明观测本身有独立、准确的采样时间戳。首帧未纳入偏移判定；首帧同索引 joint RMS 的 median 按文件为 `0.00170420 / 0.00201755 / 0.00417946 rad`，不能由此区分 settling、保存时机或控制器观测更新的贡献。

## 可复现性与边界

实现：[libero_joint_time_audit.py](../tools/libero_joint_time_audit.py)，SHA-256 `43bd1de0b8f572b82b415087a6db114f340a107cb72725515373e1d9fea345f0`。三个合成测试覆盖已知一帧偏移、静止不可判定、XML 映射与错误布局拒绝；均通过。实际远端 Python 为 `/data/guanchenhao/envs/bpp-cu128/bin/python`，NumPy 1.26.4，h5py 3.16.0；安装的 robosuite 1.4.0、MuJoCo 3.3.0 仅查询包元数据，未导入。

实际执行脚本与输入参数保存在 [命令记录](../audit/libero_joint_time_audit_command_20260930_v2.sh)。从项目根目录可重新运行并独占创建新输出：

```bash
(set -C; python TS_BPP/tools/remote_exec.py < TS_BPP/audit/libero_joint_time_audit_command_20260930_v2.sh > TS_BPP/audit/libero_joint_time_audit_repeat.json)
.conda/envs/bpp-cu128/bin/python -B -m unittest discover -s TS_BPP/tools -p test_libero_joint_time_audit.py -v
```

初次执行的 XML 校验过于保守，拒绝了省略显式 hinge type 的合法保存 XML，尚未产出统计；核对官方默认值并增加 defaults 检查后，v2 完整通过。以 v2 JSON 为有效结果。三个 HDF5 的 size/mtime 在成功审计前后未变化；本次没有重算数 GB 的文件哈希，也不将 size/mtime 检查称为完整内容哈希验证。

**允许得出的结论：**这三个发布文件的关节观测在被检验的运动片段中，恰好对应下一条保存状态的 Panda 关节位置。这是明确的字段索引事实。

**仍需验证：**`actions[k]` 的控制区间、RGB 与低维观测的同步、控制器观测缓存/延迟、恢复后首帧与 settling、同一数据集其他文件是否使用同一生产流程。不能把本次字段对应关系直接变成全数据统一移位规则，也不能把 150 个轨迹的相关帧视为独立实验样本或据此给出策略性能结论。
