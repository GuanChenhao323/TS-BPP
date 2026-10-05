# LIBERO-Gen RGB / action 时间契约：5 个训练任务、10 个 demo 的有限核验

实测支持这批样本采用 **post-action 返回观测**：恢复 `states[k]` 后，图像/关节对应存档 `obs[k−1]`；执行原始 `actions[k]` 后，运动片段的图像最接近 `obs[k]`。可以据此构建这批已核验 UID 的保守索引层：`obs[k−1] → action[k]`，`k≥1`。这不表示全部 LIBERO-Gen 文件均已核验，也不表示重放达到逐物理步精确一致。

没有修改原始数据、canonical、原 BPP sampler 或 R0；没有生成 effect/completion 标签，没有把 `done=1` 当成功，没有使用 test 数组。末帧保留为 **最后实际存档观测**，成功与精确完成时刻仍为 unknown。

## 1. 固定输入与实际运行

选样来自 2026-10-01 02:07 UTC 已完整发布的 canonical 快照。各来源按 `SHA256(task_uid)` 排序：firststep 取前两个任务，其余三类各取一个；每任务按 `SHA256(episode_uid)` 取两个明确的 train demo。没有按回放结果筛选任务或 demo。5 个任务、10 个 demo 的完整 UID、manifest SHA、canonical SHA 记录和输入路径见 [固定计划](../audit/alignment_extension_plan_20261001.json)。

| 来源 | 任务 | train demo / 原始长度 |
|---|---|---|
| firststep | turn_on_the_stove | demo_33 / 79；demo_14 / 89 |
| firststep | push_the_plate_to_the_front_of_the_stove | demo_42 / 130；demo_26 / 145 |
| secondstep | put_the_cream_cheese_on_top_of_the_cabinet_10 | demo_44 / 213；demo_8 / 224 |
| chain selected_inverse | push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_top_of_the_cabinet | demo_10 / 353；demo_8 / 327 |
| combination inverse | pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_wooden_cabinet | demo_0 / 187；demo_7 / 179 |

实际运行 **04:23:26–04:29:09 UTC（北京时间 12:23–12:29）**。每 demo 在 `0,1,5,6,mid,last` 恢复 state，各执行至多两步存档动作：60 个恢复窗口、110 个 action step，10/10 子进程 exit 0。相邻/重叠窗口不是独立成功率试验。

环境：`/data/guanchenhao/envs/bpp-cu128/bin/python`，BPP `/home/guanchenhao/BPP`，`LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config`，EGL 物理 GPU 1。每个子进程开始前检查显存、利用率、compute 列表和同时含 C/G 的 `nvidia-smi pmon`；完成后 GPU 1 显存/利用率均为 0，pmon 无进程。各次检查、命令、输出 hash 见 [suite.json](../audit/alignment_extension_20261001/suite.json)。

```bash
LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config \
  /data/guanchenhao/envs/bpp-cu128/bin/python -B \
  /home/guanchenhao/TS_BPP/tools/run_libero_alignment_suite.py \
  --plan /data/guanchenhao/ts_bpp/audit/alignment_extension_plan_20261001.json \
  --out-dir /data/guanchenhao/ts_bpp/audit/NEW_ALIGNMENT_RUN \
  --bpp-root /home/guanchenhao/BPP
```

实际结果目录：`/data/guanchenhao/ts_bpp/audit/alignment_extension_20261001`。输入仅做 manifest SHA、已发布 canonical SHA 记录和文件 stat 检查，没有重新扫描整文件 SHA；所有子回放的输入 size/mtime 均未变。

## 2. RGB / joint / action 的定量证据

比较的是未缩放的存档 128×128 uint8 RGB 与同分辨率原始环境返回 RGB；两者采用相同原始方向，垂直翻转误差另列，没有择优取方向。两侧施加相同垂直翻转不会改变原始 MAE。为人工核验另外按原 BPP 的 `/255 → 垂直翻转 → torch bilinear 224, align_corners=False` 保存了六个 anchor 的两相机联系图；这些显示图的 resize 不替代下表的原分辨率数值。

汇总只使用每个独立恢复窗口的**第一个 action step**，避免把后续重叠步再次计入主比较。所有 offset、误差与非支持项均保留；不将最小误差直接变成置信标签。运动阈值沿用此前低维审计的关节 RMS 位移 `1e−4 rad`，没有根据本次 RGB 结果调阈值。

| 检查 | agentview | eye-in-hand |
|---|---:|---:|
| 非首 anchor：恢复 `state[k]` 后最近 RGB 为 `obs[k−1]` | 50/50 | 50/50 |
| 其中运动 anchor | 44/44 | 44/44 |
| 执行 `action[k]` 后：运动 anchor 最近 RGB 为 `obs[k]` | 54/54 | 54/54 |
| 包含静止末端的全部 after 比较 | 55/60 | 54/60 |
| 单独末端 anchor 的 after 比较 | 5/10 | 4/10 |

50 个非首 anchor 的恢复后关节与 `obs/joint_states[k−1]` 的 L2 **全部精确为 0**。执行 action 后与 `obs/joint_states[k]` 的 L2 median 为 `0.0007659493 rad`、max `0.0021324084 rad`。已有 [8 文件 / 200 demo 低维扩展审计](canonical_progress_and_contract_20261001.md) 提供了更广的 `obs_joint[t] == states[t+1,1:8]` 字段依据，但不能代替 RGB/action 回放。

随后 04:59 UTC 的 [固定 train 快照审计](train_joint_snapshot_audit_20261001.md) 已覆盖当时全部 429 个已发布训练文件 / 8,580 个 train demo，关节 `+1` 关系和 20 Hz state 增量均通过。该低维扩展没有修改本文的 RGB/action 结论范围或 10 UID sidecar allowlist。

after RGB 在预期 `obs[k]` 的 MAE median：agentview **1.56894 / 255**，eye-in-hand **3.00080 / 255**；before 在 `obs[k−1]` 的 median 为 **1.51874 / 255** 和 **1.80426 / 255**。这些是 uint8 数值单位，并非零误差渲染。50 个有下一 state 的恢复窗口，其重放下一 state（去 time）的混合 qpos/qvel L2 median **0.138921**、max **0.523047**；混合单位仅用于暴露回放偏差，不能解释为统一物理距离。

六个存在 RGB after 歧义的 anchor 全是 secondstep/chain/combination 的最后一帧，关节变化仅 `1.73e−5…3.90e−5 rad RMS`。其中第二步任务 demo_44 只有手眼图像反向偏好，其他五项两相机均偏向上一存档帧；全部记录在 [summary.json 的 rgb_disagreements](../audit/alignment_extension_20261001/summary.json)。保留这些非支持项，不删任务或强制它们为正例。

## 3. 源码链修正与数据来源差异

此前 [source_contract_audit.md](source_contract_audit.md) 只详细列出 `deps/LIBERO/scripts/create_dataset.py` 与 BPP regenerator，**遗漏了 Gen generator 使用的 BPP 同名 converter**，本次补正：

1. [generate_demonstrations.py:36](../../BPP/behavior_prompting/train_network/scripts/libero/generate_demonstrations.py:36) 导入同目录 `create_dataset`，在 [2450 行](../../BPP/behavior_prompting/train_network/scripts/libero/generate_demonstrations.py:2450) 调用。
2. collector 先保存初态，再在每次 action 后保存 state；[collect_demonstration.py:258](../../BPP/behavior_prompting/train_network/scripts/libero/collect_demonstration.py:258) 的实际操作是删除最后 state，使中间 HDF5 的 `states[k]` 与将要执行的 `actions[k]` 对齐。不能照抄其“delete first actions”的旧注释，因为代码没有执行该删除。
3. [BPP create_dataset.py:176](../../BPP/behavior_prompting/train_network/scripts/libero/create_dataset.py:176) 先 step，随后保存返回 obs；[199 行](../../BPP/behavior_prompting/train_network/scripts/libero/create_dataset.py:199) 对 states/actions 共用裁切索引，前五步不记录。它保存 abs_actions；有 seed 时 [189 行](../../BPP/behavior_prompting/train_network/scripts/libero/create_dataset.py:189) 要求生成阶段的 playback state error 为 0，没有 seed 时允许误差至 0.01。**这不是当前短段重放也精确的证明。**
4. 默认末步成功检查可由 `skip_done_check` 绕过；[238 行](../../BPP/behavior_prompting/train_network/scripts/libero/create_dataset.py:238) 随后仍重写 rewards/dones 为仅最后一项 1。所以不能凭这些字段构造成功标签。
5. regenerator 仍是另一条路径：[regenerate_libero_dataset.py:172](../../BPP/behavior_prompting/train_network/scripts/libero/regenerate_libero_dataset.py:172) 先存当前 obs，再执行 action，并有 state[0]/10 步 settling 特例。**本次 post-action 索引层不适用于该路径。**

实际 firststep 的四个 demo 缺失 seed、abs_actions，回放 seed=0 明确是原种子未知时的 fallback；其他六个含 seed 与 abs_actions。全部报告到的控制器为 OSC delta，20 Hz，读取原始 7 维 actions，不执行网络 rot6d 的逆变换。anchor 动作数值落在 [−1,1]。

更重要的是，实际首个存档 state time：firststep/secondstep 为约 0.25 s，chain/combination 为约 0.50 s；后续增量为 0.05 s。不能把全部发布数组的第 0 项硬编码成统一原采集 tick 5。本文索引均指**当前发布 HDF5 内索引**，不反推不可见的原始全轨迹。源 RGB 没有独立 timestamp；20 Hz 网格只能称 derived control time。

重放使用存档 XML、已知资产路径重定位和原 BPP helper；没有恢复历史 controller 内存、observable 采样相位等。robosuite 的 `_update_observables` 带采样缓存，force refresh 与原长轨迹的节拍不必相同。因此 post-step 返回观测的宏观顺序，不等于精确证明每个相机/本体字段在同一物理子步采样。

## 4. 可使用的最小索引契约

只对本次明确 allowlist 中的 10 个 train episode 建立隔离 sidecar；对其他 UID/再生成路径不推断。

设发布数组长度为 `T`，监督原始动作索引为 `k=1…T−1`：

| 字段 | 值与含义 |
|---|---|
| `obs_source_index` | `k−1`：query 可见的存档观测 |
| `act_source_index` | `k`：将要监督的下一原始动作 |
| `history_end_index` | `k−1`：已执行原始 action 的闭区间上界；索引空间为 raw action，不是成功/完成标签 |
| 完整已观察 transition | `obs[j−1], action[j], obs[j]`，只能选 `1≤j≤k−1`；`action[0]` 缺少存档 pre-obs，不能伪造其完整 effect tuple |
| `terminal_obs_source_index` | `T−1`，直接读取最后真实存档观测；独立于 action chunk 是否整除 |
| terminal action / success | 不添加 action，不用补零表示完成；success=`unknown` |

这个映射不需要重写 HDF5，也不生成虚构 `obs[−1]` 或 `states[T]`。监督保留 `T−1` 个 query/action 对；第一条 action 因没有存档 pre-obs 排除。最后观测可作为完整**参考 prompt**的真实尾项，不得提前喂给尚未到末端的 query 历史。

`history_end_index` 只声明顺序上已发生，不保证最后一帧能辨认动作结果。特别是静止尾段、遮挡、接触和控制器回放偏差不能转化成 W 的 completion 正负标签。索引存在也不表示 `valid_imitation_action` 的语义质量已确认。

这层索引目前与原 sampler 分离。正式训练接入时，R1 baseline 与 TS-BPP 必须采用同一明示数据版本/有效 action mask；R0 原始配对保持原样。完成此索引审计不等于已经通过 M13 的弱对应、恢复或 completion 标签验收。

## 5. 交付与检查

- [运行器](../tools/run_libero_alignment_suite.py)：固定 5–8 任务、每任务两个 train UID、六 anchor × 两步；独立进程与逐次 GPU C/G 占用检查；新目录保护。
- [汇总器](../tools/summarize_libero_alignment_suite.py)：严格报告 hash 检查，所有最近邻排名/误差/歧义保留；不产生标签。
- [源帧联系图工具](../tools/capture_libero_audit_frames.py)：CPU、只读选中帧；真实 shape/action norm/state time/末标志审计。十张 PNG 总计 **3,141,147 bytes**；[元数据](../audit/alignment_extension_20261001/source_frames/source_frames.json)、[chain 示例](../audit/alignment_extension_20261001/source_frames/task3_demo_10.png)。
- [完整本地回放证据](../audit/alignment_extension_20261001/suite.json)、[汇总](../audit/alignment_extension_20261001/summary.json)；远端同名目录含每 demo JSON、日志和源帧联系图。

原探针的 13 项纯数值/模拟测试通过；新增工具通过语法与 CLI 检查，并完成上述真实 10-demo 有界运行。运行和输出均隔离，没有安装软件、修改配置或下载新的数据集。

## 6. 已生成的纯时间索引 sidecar

2026-10-01 **04:48:43 UTC**，仅用 CPU 为上述 10 个 train UID 生成 `causal_indices_v1`，共 **1,916 个 query/action 对**（原始 1,926 帧，每个 demo 排除没有存档 pre-obs 的 action[0]）。代码：[causal_time_sidecar.py](../tools/causal_time_sidecar.py)；测试：[test_causal_time_sidecar.py](../tools/test_causal_time_sidecar.py)。

CLI 固定接受本次已审阅 `suite.json` 的 SHA-256 `ffb9907a230a028708a5b7570b91a5ed061b43c4d0141030d965359809f31cfe`，并再次校验每个 manifest/report hash、train UID、长度及 canonical size/mtime。其他 evidence suite 或未知 UID 不会自动获得这个合同。没有读取 HDF5 payload 或启动模拟器。

输出为每 demo 一个无 pickle 的 NPZ，加 `episodes.jsonl` 与最后发布的 `manifest.json`。NPZ 只含：

```text
obs_source_index[T-1]              0 .. T-2
act_source_index[T-1]              1 .. T-1
history_end_index[T-1]             0 .. T-2  # raw action 的闭区间上界
action_has_stored_pre_obs[T]       [false, true, ..., true]
terminal_obs_source_index          T-1       # 单独标量
```

`action_has_stored_pre_obs` 仅是存档索引可用性，不是成功、纠正动作或 imitation 质量标签。action[0] 虽然顺序上已发生，但没有完整可见的 before/action/after 三元组；构造 verifier 历史时仍须检查这个 mask。终端 metadata 明确 `terminal_action_source_index=null`、`terminal_success=null`，没有伪造末动作。

实际命令：

```bash
CUDA_VISIBLE_DEVICES='' /data/guanchenhao/envs/bpp-cu128/bin/python -B \
  /home/guanchenhao/TS_BPP/tools/causal_time_sidecar.py \
  --evidence-suite /data/guanchenhao/ts_bpp/audit/alignment_extension_20261001/suite.json \
  --out-dir /data/guanchenhao/ts_bpp/audit/alignment_extension_20261001/causal_indices_v1
```

现有目录受保护，复现时必须选新输出目录。远端输出总计 40,171 bytes（不含后追加的验证 JSON）。[生成 manifest](../audit/alignment_extension_20261001/causal_indices_v1/manifest.json)、[逐 episode 来源记录](../audit/alignment_extension_20261001/causal_indices_v1/episodes.jsonl)、[04:49:44 UTC 独立验证](../audit/alignment_extension_20261001/causal_indices_v1/validation.json) 均已同步本地。

8 项轻量测试通过：非法长度、T=1/T=2 边界、前缀不变性、观测/动作历史不读未来、真实末观测保留、无 pickle 的 NPZ 往返、拒绝覆盖旧输出、拒绝 test/重复 UID 与未审阅 evidence。真实输出额外逐文件验证 SHA 和全部索引值，10 个来源 manifest SHA、canonical size/mtime 仍与回放时一致。

```bash
PYTHONDONTWRITEBYTECODE=1 .conda/envs/bpp-cu128/bin/python \
  -m unittest discover -s TS_BPP/tools -p 'test_causal_time_sidecar.py' -v
```

这只是 `tsbpp-causal-time-indices-1`，**不是完成了 M13 全部语义 sidecar**。尚未接原 sampler/dataset/prompt；R0 与 canonical 未改。未来接入应复用同一个 `post_action_indices(T)` 定义及上述 mask，不分别发明数据与 prompt 的偏移规则。
