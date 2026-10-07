# SSH AI：REFSCALE 修复验证交接

## 0. 你现在接到的任务

应用并验证 `MCR-20261006-REFSCALE-01`，不是重新设计方法。
ZIP：`TSBPP_refscale_repair_ac98053_20261006.zip`。
它来自本次聊天下载附件；`sandbox:/mnt/data/...` 是聊天环境路径，不是用户Windows或服务器的路径。先确认实际下载/解压位置；缺ZIP时不能只拿本文件猜测压缩包内容。

当前六卡旧训练、frozen source、raw/EMA/optimizer/RNG以及旧日志保持不变。可用GPU须实际检查；本交接不授权杀进程、热改旧运行目录、把旧优化器状态用于新网络，或启动新的完整七轮。新norm/新W目标不能作为PERF15等价迁移。

## 1. 应用与源检查

只在独立干净worktree：

```bash
BASE=ac98053f79cc81c6652fe67214c30e4e66a5745a
REPO=/home/guanchenhao/TS_BPP
# WORKTREE、PKG、RECEIPT 必须由实际机器路径确定，且都不能是运行冻结目录。
git -C "$REPO" worktree add --detach "$WORKTREE" "$BASE"
python "$PKG/apply_refscale_repair.py" --repo "$WORKTREE" --check
python "$PKG/apply_refscale_repair.py" --repo "$WORKTREE" --apply --receipt-dir "$RECEIPT"
```

预检发现基线、source anchor、sha、语法不一致就停止应用，不模糊替换、不删检查、不覆盖新的外部修改。修复包会直接修改两份根主文档。应用器的备份、diff、receipt应同步本地/服务器。验证后提交新branch/commit，不force push。

## 2. 原BPP环境运行实际模块测试

激活原BPP虚拟环境，保留项目真实BPP import路径。清除`TSBPP_REFSCALE_BASELINE_DIR`和其他source-extraction override；**不要把包内tests/local_support加入PYTHONPATH**。

```bash
cd "$WORKTREE"
export PYTHONPATH="$WORKTREE/implementation:$WORKTREE/implementation/tests:$PYTHONPATH"
python -m unittest discover -s implementation/tests -p 'test_refscale_*.py' -v
```

服务器不能把CUDA/依赖skip当通过。继续跑已经存在的history、reference、weak auxiliary、structured training、logical batch、source binding、runner回归。旧测试构造的W reference若只有enriched字段，要明确补齐合成native fixture，不能令生产代码回退；所有测试改动保存diff，并区分fixture修订与方法修改。

重点确认：
- native参考是同次nativeCLS/本体投影，不经过history MLP/embedding；同观测native current对照。
- enriched历史、动作/定位分支、真实source masks/strict-past仍一致；没有第二次backbone。
- 缺失、混合、乱序参考仍合法，身份与mask矛盾仍报错；native不得从enriched猜造。
- none模式与旧Verifier一致；layer_norm模式只增加四个参数张量（d768共3072参数），原score层名保留，进入原optimizer组与全模型EMA，padding不变成证据。
- W目标改变是预期契约修复结果，不能为了追求新旧BCE相等回退旧表示。

## 3. 真实零更新批次

复用原审计已核对的真实TRAIN来源，不使用TEST、不用正确阶段选择参考。导出1..4个源计划batch；至少一个是batch100，覆盖有效/合法缺失参考。结构示例中的uid和索引必须替换为真实记录，不能凭名字创建：

```json
{
  "schema": "tsbpp-refscale-source-plan-1",
  "role": "train",
  "batches": [
    {
      "prompt_uid": "实际A的UID",
      "paired_prompt_uid": "实际B的UID",
      "third_prompt_uid": "实际C的UID",
      "queries": [{"episode_uid": "实际Q的UID", "start_query": 0}]
    }
  ]
}
```

参考数据、正常TRAIN-only normalizer、配置和源计划都需要sha256，不能复用不存在的文件名。示意中的0不是真实采样事实，必须从已核对的源计划导出真实start_query。来源资格、独立性和时钟由实际CanonicalJointBatchAdapter继续检查。

先准备不执行的2x2模型recipe：

```bash
python tools/prepare_refscale_matrix.py \
  --resolved-config "$ORIGINAL_CONFIG" --config-sha256 "$CONFIG_SHA" \
  --output "$NEW_MATRIX_DIR"
```

再对B、D先运行真实零更新检查，A/C用于有限独立归因。每个arm独立进程、同seed/config/plan/normalizer：

```bash
python tools/run_refscale_zero_update.py \
  --resolved-config "$ORIGINAL_CONFIG" --resolved-config-sha256 "$CONFIG_SHA" \
  --normalizer "$TRAIN_NORMALIZER" --normalizer-sha256 "$NORMALIZER_SHA" \
  --source-plan "$REAL_SOURCE_PLAN" --source-plan-sha256 "$PLAN_SHA" \
  --arm D --gpu "$IDLE_GPU" --seed 0 --output "$NEW_ZERO_DIR"
```

入口直接复用`JointTrainPolicyWorkspace._adapter`、真实adapter、production `backward_joint_logical_batch`及PERF15保留视觉激活，不绕过frame_pool准备。它不创建optimizer，不加载旧checkpoint；输出是fresh initialization接口检查，不是旧网络已修复。保存stdout/stderr和exit code。这个新入口尚未在作者环境真实运行，任何native接口失败必须保存原错误，不杜撰完成记录。

应返回：native/enriched路由、逐行支持、实际loss用的z/y/w/valid/导数、norm前后activation、score通道能量、每提示预测状态/交互数、边界target/P_any/max_frame_p及原提取时间、完整loss/denominator和梯度有限性。工具不重建物理标签；输出`physical_accuracy=null`。

## 4. 有界训练对照：通过工程验收后再执行

用既有已经验证的短训框架，不新造AdamW/EMA或学习率缩放。为四个独立进程使用同一native配置/数据计划/seed、相同共有参数初值、fresh optimizer/scheduler/EMA：

| Arm | Reference progress | Verifier norm | 用途 |
|---|---|---|---|
| A | legacy_history_diagnostic | none | 旧语义短对照 |
| B | native | none | reference-only |
| C | legacy_history_diagnostic | layer_norm | scale-only短对照 |
| D | native | layer_norm | 修订候选 |

`model_for_arm`只改这两个模型开关；旧语义必须显式diagnostic标记，且仍有native view作来源/支持检查。不要修改loss权重、boundary阈值、CRPA目标公式、三提示、数据或全局batch来“保证成功”。不能从已坏的旧score权重/Adam矩开始并称为同初始化对照。四臂额外normalization初始化不消耗RNG；应实际核对共有参数hash、按源计划的观测/动作/增强和噪声随机状态。

先原定20步更新链路，随后预注册100步趋势；不得拿100步否定或证明首轮晚期发散。若需要更长观察，明确作为诊断扩展报告，不修改正式7/13轮或提前挑epoch。验收不要求先胜SOTA，但需排除NaN、无支持冒充监督、极端通道尺度/恒定分数和全局裁剪压制。

边界只审计，不修公式：区间p_any拟合并不保证任何单帧达到峰值阈值。若实际只有一个g，记录原因和原预测，不人工插入阶段。任务敏感性/恢复是下一层科学验收，不可用norm之后梯度变小替代。

## 5. 回传与停止边界

回传新的源commit、完整diff、两份主文档版本、所有测试实际pass/fail/skip、真实source hashes、零更新输出、短训各arm的raw指标及异常。无闭环就不报告成功率；P审计和W训练不混。除已批准的reference/native双视图与两处norm外，新增教师、阈值更换、重初始化局部层、损失/学习率/裁剪策略调整或正式重启，都需另行讨论。

本轮CPU包回归：36项，32通过，4跳过。不是服务器历史回归总数，不是133+115累计成绩。
