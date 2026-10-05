# 正式 R1 基线训练完成后的评估与续作准备核查

日期：2026-10-01。范围：本轮只读核查本地源码与 audit 快照；仅新增本报告，未启动 GPU、训练、评估、远端操作或新监控器。下列缺口是后续接线事项，不是方法效果结论。行号对应本次读取版本。

1. **13 epoch 完成判据已有，当前证据仍是运行中快照。**
   `tools/train_bpp_formal.py:214–219` 只有完整跑到配置 epoch 数才写完成。
   `tools/inspect_formal_training.py:99–136,197–221` 要求所有 rank 完成、launcher/worker 退出、最终 fullstate 身份与各成员 SHA 一致，并记录 `latest.ckpt` SHA。
   更新后的 `audit/runtime_status_20261001_sparse_prompt_final.json:2,8–21,164–216` 是 09:44:40 UTC 的 10/13 epoch、六个 worker 存活、`completion_validated=false` 快照；它不代表此后的实时状态。
   后续应使用原检查器确认完成，再严格重载所选模型；单凭 loss、某 rank 返回或文件存在均不足。

2. **最终 EMA 与验证选模需明确区分。**
   `tools/train_bpp_formal.py:99–104` 固定按最小 `val_loss` 保留一个 top-k checkpoint。
   `../BPP/behavior_prompting/train_network/workspace/train_policy_workspace.py:476–490,584–594,616–631` 的实际顺序是：原始模型验证 loss → 换入 EMA → 保存 top-k/final `latest.ckpt` → 恢复原始参数。
   因而准确名称是“按原始模型验证 loss 选择 epoch，评估该 epoch 的 EMA”；`latest.ckpt` 则是最终 epoch EMA，两者不能混称，不能用测试结果反选。
   最终 `custom_checkpoint_0.pkl` 的 `topk` 保存已选路径/分数，见 `implementation/tsbpp/epoch_resume.py:63–90,210–213`。评估前应固定所用规则、路径与 SHA；现完成检查器尚未比较最终 fullstate EMA 和 `latest.ckpt` 的实际张量。

   最小严格加载路径：按 checkpoint 的 `cfg.model` 构造同结构模型，`strict=True` 加载 `state_dicts.model`，沿用其中 normalizer，不重新拟合。若从最终 fullstate 提取：先严格加载 `pytorch_model.bin`；再按原 `cfg.ema` 与同序模型参数创建 EMA，加载 `custom_checkpoint_1.pkl`，核验 shadow 参数数量/形状并 `copy_to`，最后与 final `latest.ckpt` 逐 tensor 对照。原生 EMA 构造见上游 workspace `:348`；fullstate 在恢复原始参数后保存，见 `epoch_resume.py:248–277`。不能直接把 fullstate 的原始模型权重当作 EMA。

3. **现作者评估入口是 R0，可复用其检查，不能直接命名为 R1 评估。**
   `tools/evaluate_author_bpp.py:65–105` 已实现完整 TEST prompt 池、数字 demo 顺序、task UID 与 canonical SHA 检查；`:175–190` 严格重载模型；`:194–219` 保留原生执行设置，但构造 runner 时没有 R1 时间参数。
   `tools/train_bpp_formal.py:97–98` 关闭训练内 rollout/sample，因此完整训练后仍需独立正式评估入口。
   最小实现可复用上述 helpers、原生 task/初态/prompt 顺序与评分完整性检查；新入口明确记录 self-trained R1、选模规则、模型/配置/数据 SHA 和时间合同。旧作者配置兼容修补只在确实存在旧字段缺失时使用，不应无条件修改本次正式配置。
   原生 R1 prompt 当前不附加独立 terminal 观测，见 `train_bpp_formal.py:152`；后续 BPP/TS 输入公平性须明确 terminal 是否共同提供，不能通过假动作追加。

4. **TEST 纯时间合同尚未就绪；应新增 eval-only 接口，不放宽训练隔离。**
   本轮未发现本地已有 TEST R1 bundle。`implementation/tsbpp/causal_replay.py:97–110,145–158` 明确拒绝 TEST；`source_stratum_contract.py:10–33,50–86` 的来源协议与快照只覆盖 TRAIN 文件内 train/val。
   最小下一步：冻结官方 TEST 完整 prompt 池的 UID/源 SHA，先核查对应生成/转换调用链、来源分层、控制时钟与 obs/action 记录映射，再建立独立 eval-only 纯时间 bundle 和 consumer。已证实适用同协议的来源可复用现索引公式；仅有长度或 TRAIN 的 joint 审计，不能自动证明新的 TEST 来源适用。
   此核查不需要 W、弱完成标签、GT stage、成功率调参或任何训练拟合；保留训练 dataset 对 TEST 的拒绝。时间映射证据也不能表述为逐帧 RGB 精确或语义成功保证。

5. **数据已完成 495/495；Chain 的 29-task 缺口是旧时间合同覆盖，非缺数据。**
   root 已确认采集完成；本地直接数量证据为 `audit/libero_acquisition_watch.json:19–29`：495/495、`completion_validated=true`，范围是 task 身份/manifest/角色/文件尺寸，采集器此前已逐文件 hash。
   `audit/runtime_status_20261001_sparse_prompt_final.json` 记录的是训练/容量状态，本身不含 495/495 计数，故不以它替代采集证据。
   旧 `audit/source_protocol_snapshot_20261001_v1_metadata/audit_summary.json:3–5` 冻结于 446/475 TRAIN tasks；按旧 snapshot 计数为 Combination 164、Chain 282。`tools/train_bpp_formal.py:37–79` 会检查完整 task 集合及每 task 固定 20 train/5 val，因此旧合同不能启动完整 Chain。
   最小后续是为现已发布的全部 311 个 Chain TRAIN tasks 生成新不可变 snapshot/时间合同，再 prepare 正式 7 epoch、`max_train_steps=null` 配置。保留 Combination 已冻结的旧合同不变。本轮未发现本地可核对的 Chain 正式 preparation。

6. **现有监控能触发续作，但尚不验证正式评估产物。**
   `tools/watch_libero_acquisition.py:240–249` 的续作指令覆盖严格重载、评估与下一组训练；`:147–170` 在完成事件的续作 CLI 正常退出后标记 handled，没有检查评估结果 receipt。
   下一步先补 R1 正式评估入口及结果完整性/选模溯源 receipt，再由原监控续作；不另建计时器，不把 CLI 正常退出等同于评估已完成。

建议顺序：核实最终训练完成 → 固定验证选模与严格 EMA/normalizer 重载 → 核查 TEST 来源并发布 eval-only 时间合同 → 运行共同协议评估；同时准备新的完整 Chain TRAIN 时间合同及 7 epoch 配置。上述步骤均不改变已冻结 Combination 训练数据或结果。
