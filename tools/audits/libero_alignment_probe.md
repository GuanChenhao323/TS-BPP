# LIBERO 时间回放探针

只针对用户批准的工程核验文件运行；不训练策略，不以这几个文件给出科研准确率或低任务多样性结论。

`libero_alignment_probe.py` 每次只读一个 HDF5 的一个 demo。对指定 anchor 恢复 MuJoCo state，再连续执行少量存档动作，比较真实回放的 step 前/后观测和存档 `obs[t-1] / obs[t] / obs[t+1]`。主要数值为 ee_pos、joint_states、gripper_states 的 L2/最大绝对误差，以及 ee_ori 的旋转测地角误差。另比较下一完整存档 state；排除 state 首个时间元素的误差单独列出。

默认禁用相机与 renderer，不需要 GPU。`--rgb` 才渲染并读取对应的有限 RGB 帧，报告原图误差与独立垂直翻转诊断；不选择较小者冒充既定相机约定，不保存视频或帧。原图必须是同分辨率的方形 THWC、最大 512×512。

示例（必须替换为下载清单内的真实文件与对应已有 BDDL）：

```bash
LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config MUJOCO_GL=osmesa \
/data/guanchenhao/envs/bpp-cu128/bin/python \
  /home/guanchenhao/TS_BPP/tools/audits/libero_alignment_probe.py \
  /data/guanchenhao/ts_bpp/data/REPO/demonstration_data/SPLIT/TASK_demo.hdf5 \
  --bddl /home/guanchenhao/BPP/EXISTING_BDDL_ROOT/SPLIT/TASK.bddl \
  --bpp-root /home/guanchenhao/BPP --demo demo_0 \
  --indices 0,5,mid,last --steps 4 \
  --out /data/guanchenhao/ts_bpp/audits/NEW_RUN/alignment_demo0_no_settle.json
```

首次建议 `--indices 0,5 --steps 2` 验证 API/资产，再扩大已批准核验样本。`--indices` 最多 8 个 anchor；每个最多 32 步。输出必须是不存在的 JSON；错误也写结构化报告，退出 2；完成诊断退出 0。需要已有 `LIBERO_CONFIG_PATH/config.yaml`，否则在导入 LIBERO 前停止，避免上游自动创建全局配置。共享 `/tmp/robosuite.log` 的导入期日志转到 `/dev/null`，不改全局配置。

对首帧 settling 疑问，另用新的输出名运行 `--indices 0 --steps 4 --settle-steps 10`。报告保留 settling 前观测和 settling 导致的 state 位移，不能把这个额外操作折叠进原 source index。默认 `--settle-steps 0`；绝对动作模式不允许这个 delta dummy settling 命令。

复用的真实接口：BPP `ControlEnvForRunner`、其 `regenerate_obs_from_state`，以及 LIBERO `postprocess_model_xml`。保存了 `model_file` 时使用经过 LIBERO 路径修正的 XML；不存在时明确记录用当前环境 XML。直接调用 wrapper 的底层 raw `env.reset/step`，避免 BPP wrapper 的 `prepare_observation` 自动翻转与禁相机时取图像键的问题。默认 `--action-rep delta` 读取 raw `actions`（7 维）；明确设置 `absolute` 时要求独立 `abs_actions`。

恢复后调用 controller `update(force=True)`、`reset_goal()`，不假装恢复了历史 controller 内部状态。环境种子优先取 demo attr，否则记录命令行 fallback 及原种子未知。控制频率优先命令行、再 source env metadata、最后明确记录 20Hz fallback。源码中的自定义 controller 参数可能影响重放：原元数据完整记入报告，但探针使用 BPP 默认 OSC controller，不悄悄更改源设定或声称完全等价。

官方 XML helper 只重定位 robosuite 资源。探针随后在内存中把 mesh/texture `file` 含 `/libero/libero/assets/` 的明确后缀映射到本次 BPP 的 `deps/LIBERO/libero/libero/assets`。目标必须是存在的文件，规范化路径或符号链接不得逃出 assets 根；其它路径和 geometry 属性不改。报告保存 `libero_asset_path_remaps` 与 `processed_xml_sha256`，不写回 HDF5、XML 或资产。

其他历史 LIBERO 路径只能显式追加允许 marker，例如 `--libero-asset-marker /chiliocosm/assets/`；参数可重复。默认仅原 `/libero/libero/assets/`，不猜测未知前缀、不接受泛化 `/assets/`。报告记录 `libero_asset_markers` 和每项映射命中的 marker，所有额外 marker 仍复用文件存在及目录边界检查。

`comparison_summary` 是实际窗口误差的描述统计。重复/重叠窗口不作为独立 rollout。静止段、遮挡、state 与 XML 不匹配、缺失原 seed、controller/reset/settling 差异都可能使时间对齐无法判定。`time_contract_verified` 固定为 false，需检查实际误差和协议后再由实验记录明确结论；无论退出 0 或某个 offset 误差较小，都不自动证明全数据时间契约或成功率。

已执行验证仅为 13 项纯数值/模拟环境核心测试，未在此分工中运行真实 LIBERO 数据或创建仿真环境。测试覆盖 pre/post 两种存档构造、边界索引、settling 位移、四元数符号等价、RGB 翻转独立性、非有限值、独占输出、错误报告，以及 XML 资产映射、显式 alias、未知前缀保持、重复 CLI 参数、缺文件、父路径/符号链接越界：

```bash
cd /home/suat_wxb/Desktop/umi
PYTHONDONTWRITEBYTECODE=1 .conda/envs/bpp-cu128/bin/python \
  -m unittest discover -s TS_BPP/tools -p 'test_libero_alignment_probe.py' -v
```
