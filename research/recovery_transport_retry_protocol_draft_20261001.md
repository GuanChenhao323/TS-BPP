# 运输掉落后单次重抓：最小采集协议草案

2026-10-01。**状态：未实现、未执行的新协议草案。** 已执行的唯一代码修复是原放置控制器失败后不再自动张爪；没有扩大当前 collector 的重试范围，没有新增轨迹或成功标签。当前正式数据仍没有由本轮获得的失败→纠正→成功样本。

## 原试验的证据和停止原因

固定来源为 TRAIN `austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5::demo_44`。原 [trial003 manifest](../audit/recovery_first_trial_20261001T055447Z_protocol_v2/trial_003/manifest.json) 与 [launch receipt](../audit/recovery_first_trial_20261001T055447Z_protocol_v2/launch_result.json) 记录 seed=7、水平 offset=(0.02,0)m、close_steps=8、offset_tolerance=0.003m；实际执行偏移约17.23mm。

| 事实 | 证据与限制 |
|---|---|
| 初次抓取后确有稳定保持 | action/obs147 的 attempt audit：双侧指垫接触10/10帧、物体抬升≥30.80mm、EEF抬升≥30.83mm、相对漂移≤1.182mm。不是“抓空”。 |
| 运输中失去保持 | 左指垫在202失去、203短暂恢复、207起持续失去，219起双侧均无接触；原生放置在250返回False。250后才发生旧 collector 的10步额外张爪。 |
| 没有执行纠正 | [原 as_run](../audit/recovery_first_trial_20261001T055447Z_protocol_v2/collector_as_run.py) 286–290：`stable_grasp_audit → finish_place → return`；只有291–311的`missed_grasp_audit`进入重试。events没有retry事件，manifest为`recovery_attempted=false`。CPU内存反例也只调用一次Place后退出。 |
| 最终未成功 | [数值审核](../audit/recovery_first_trial_20261001T055447Z_protocol_v2/validation/validation.json)：末10帧goal/place均0，native reward总和0。trial003保留为失败，不能移出分母或改名为恢复示范。 |

原 collector SHA256 `237bf8ff7384083ab236e35768120c364e7c2f950ffd5f6b2c9af6d88699e60e`；原 BPP generator SHA256 `05326167c4b18bdffc527274db19a114b53d8e7e6320817eeb08db2286dd19bd`；validation SHA256 `bf364300a4ab18f7fe5fe952a06e9a98901e607798cdaa7f8214eb083fac7652`。本次核对原快照和当前上游源码与这些记录相符。

偏心抓取后在运输中滑脱是可检验假设；不能据此认定具体摩擦、姿态控制或碰撞根因。12个离线恢复状态未发现robot↔cabinet接触，物体↔cabinet接触在抽查230及以后出现；这不足以排除未抽查时刻的接触，更不能从几何重建推出接触力。原控制器还可能因中间位置/目标移动失败返回False，旧日志抑制了具体分支，下一次应记录真实调用和返回原因。

## 本次已经完成的修复

`finish_place()` 在 `complete_stage(...)=False` 时立即返回，不追加放松夹爪动作；写 `goal_audit_status=not_run_controller_failed, goal_window_steps=0, goal_window_object_motion_m=null`。`stable_goal_audit=false` 在此表示未通过/未执行稳定放置审核，不冒充一份新的物理失败窗口。控制器成功时原10步张爪及独立稳定目标审核保持。

CPU回归修复前实测多执行10步（11≠1）；修复后16项通过。原第一次16测试只有工具stdout，没有保存原始测试日志；同步前又实际运行一次并保存新日志。远端只更新主目录两个文件，原快照、数据和运行产物不动，详见 [同步回执](../audit/recovery_failed_place_fix_sync_20261001T105014Z/sync_receipt.json) 与 [新测试日志](../audit/recovery_failed_place_fix_sync_20261001T105014Z/local_tests.stdout.log)。修复不改变 trial003 的历史行为或失败结果。

## 建议下一次仅增加的分支

建议版本名 `transport-drop-retry-v1`，固定同一源/seed/offset和已有阈值、原生20Hz、128×128双相机、总1500动作预算；一条连续 episode 至多一次纠正。只收集一个预登记 trial，保存全部结果，不搜偏移/种子直到成功。

1. 初次尝试仍按原协议执行并审核。若是真抓空，保留原抓空重试分支；若初次抓取稳定，则调用同一个原BPP放置 primitive。
2. 原放置返回False时，先保留当时状态。不得直接重新执行Place，不得自动张爪，更不能reset到父示范。尚持物、仅单帧丢接触、目标已经满足或证据不一致分别记录，不能统称运输掉落。
3. **候选运输掉落资格**：前面有已记录的稳定抓取；返回前最近 `stable_steps=10` 帧左右指垫均无接触；当前目标未满足；物体已经与末端分离。前两项使用已有audit字段，最后一项核对已有物体/EEF相对位姿轨迹。10帧资格是新分支的预登记工程规则，尚未经过真实质量验证，不声称是原BPP判据。信息不足就记录ambiguous并结束，不伪造资格。
4. 对确认掉落分支，在当前环境执行一次既有open/retract动作，再调用原 `complete_stage(None, grasp_stage, demo_idx=0)`。它通过当前物体位姿和原相对抓取几何重新接近，见原 generator 的 `complete_stage()`、`move_and_grasp_object()`、`move_from_to()`；不是回放旧路径到旧物体位置。沿用原抬升/稳定保持审核，通过后才调用一次原放置及稳定goal审核；失败或预算耗尽就结束并保留。
5. 结果分别记录 `transport_drop_then_recovered / transport_drop_retry_grasp_failed / transport_drop_retry_place_failed / ambiguous_or_unreachable`；原抓空类结果不改名。新的grasp/placement返回值仍不等于物理成功，必须有独立连续窗口证据。

这最小版本只在原 primitive 返回后处理失败，**不会在第一个掉落帧立即中断原运输控制**；如果需要逐步中断，应作为后续独立协议，而不是悄悄改原控制器。物体落在柜沿、滚动或不可接近时，原生重抓不保证可行；保留该失败，不能恢复原位置来制造成功。

## 下次必须测量的内容

- 记录每次原生 `move_to_pose / move_from_to / complete_stage` 的进入/退出动作索引、目标、返回值，以及失败时原生诊断文本；不改其gain、速度、路径或阈值。这样才能区分中间位置掉落、目标移动失败、超时及释放失败。
- 逐步核对左右接触、物体相对EEF变化、真实命令与原生控制器goal；原始RGB保留，所有hidden audit字段与policy输入分开。只有物理稳定抓取和最终稳定放置均通过才计为恢复成功；同时报告全部尝试、ambiguous及失败。
- 保留 `T actions / T+1 observations` 的连续pre-action合同、完整父UID/source SHA和失败/纠正事件。纠正过程不恢复state、不拼接另一条轨迹；同父轨迹的派生trial与父源保持同split，不能充独立第三个realization。
- 当前 `action_valid=true` 只表示真实执行过，**不是正确 imitation target**。失败动作、丢物后继续运输、有效纠正动作的训练资格仍需独立审阅/adapter，不能整段自动加入BC。采集用到的原生物体位置/contact/goal是专家控制和离线audit信息，不自动产生W completion标签；两方法未来使用同一批准数据和相同输入协议。

执行前还需把新分支写成独立可测实现并固定代码/协议hash、输出目录、存储额度和资源检查；本草案不构成“已经得到恢复数据”的回执。本轮没有启动新采集、训练或GPU任务。
