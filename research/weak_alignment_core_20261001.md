# W 对应候选数学核心（2026-10-01）

已实现 [weak_alignment.py](../implementation/tsbpp/weak_alignment.py) 与 [独立测试](../implementation/tests/test_weak_alignment.py)。这是 M13/E5 的离线对应 bootstrap，**没有生成物理完成标签、没有通过正式标签质量验收**，也没有读取真实训练/测试数组、运行视觉模型或 GPU 实验。

**接口。** `WindowSequence` 显式输入 source/realization UID、源 hash、train/validation split、包含规定过程的 task_group、固定特征来源、已核验时间契约、真实观测索引区间、各相机/本体的 `[N,3,D]` before/change/after 特征及可见性。`AlignmentConfig` 显式给各通道/三部分权重、drop cost、最大配对代价、最小间隔与可见性阈值；这些没有默认的科研最优值。`align_pair(a,b,config)` 保留代价矩阵、双向路径、候选与所有 unknown；`bootstrap_group(sequences,config)` 再要求第三条来源的同窗口三角一致支持。

**来源独立性。** 不同 episode/realization UID 不证明独立。还需 `source_group_id`（审计过的来源组或轨迹 fingerprint）和 `independence_evidence_id`；第三条支持必须与两侧来源组不同，同组多个 view/episode 最多计一次。缺来源证据、缺独立成功记录 `success_evidence` 都保留 unknown。`success_evidence` 由观测/采集审计提供，不允许用匹配分数或源末端 done/reward 推导。字段声明本身仍需上游核实；数学模块不能检测伪造或错误登记的来源组。已发现的重复候选应依据 [来源审计](../audit/canonical_duplicate_candidate_details_20261001.json) 合并来源资格，不能靠重新命名获得支持票。

**算法与边界。** 核心是独立编写的一对一候选窗口单调 DP：匹配、丢左、丢右三种操作，无强制首尾；逐元素 drop 代价均计入目标。正向与转置反向分别求解取一致结果，但对称代价下它们不是独立证据。重复近邻的间隔不足则 unknown；高置信局部对应若交叉，整组标记 ambiguous 并拒绝作为单链候选。分数是可见性乘以相对替代代价间隔，只是未校准匹配启发式，不是完成概率。实际输出始终带 `formal_training_quality_verified=false`、`completion_labels_generated=false`。一对一限制不处理一对多过分段，保守拒绝可能降低覆盖率；不能把丢弃解释成失败或效应负例。

**距离约定。** 每个同名相机/本体通道分别计算并加权，不把不同相机混成位置真值。非零向量用余弦距离；范数 ≤`1e-12` 的有限 change/proprio 是合法零值，双零距离为 0，一零一非零为 1。非有限值为缺失；当前固定视觉接口另将 before/after 零 embedding 视为缺失，因此某个被要求的相机缺失时仍保守 unknown。余弦距离忽略幅度，不证明状态或效果语义；本体的尺度/中心化必须固定且写入 `feature_source_id`，仅调用余弦不等于做过可靠标准化。

**与现有输入接口的关系。** 完整审阅了 `LocalPromptTokenizer` 与 `causal_time_sidecar.py`：不能把含新学习投影、动作和位置嵌入的最终 `PromptTokens` 当作固定弱标签描述。将来可从固定视觉权重及 deterministic preprocessing 提取观测描述，必须记录 projection/预处理版本。当前因果 sidecar 仅为 allowlist 中 10 个 train demo 的索引，不提供 effect/success：`obs[k−1] → action[k]`，执行历史截至 `k−1`；action 0 缺存档 pre-obs。数学核心只保留原观测索引区间，不推造原生时间戳或终端动作；完整离线参考窗口不允许泄漏为在线 query 的未来观测。

**Drop-DTW 查证。** 阅读 [NeurIPS 2021 原文](https://papers.nips.cc/paper_files/paper/2021/file/729c68884bd359ade15d5f163166738a-Paper.pdf) §3 及 [附录 B.1](https://arxiv.org/html/2108.11996#Sx2.SS1)。官方快照 `32ce9c82c6a0d717a94f4139b1902ad146923444` 的 [`dp/exact_dp.py`](https://github.com/SamsungLabs/Drop-DTW/blob/32ce9c82c6a0d717a94f4139b1902ad146923444/dp/exact_dp.py) 实际接口为 `drop_dtw(...)`（单侧 drop）与 `double_drop_dtw(pairwise_zx_costs,x_drop_costs,z_drop_costs,contiguous=True)`（双侧）；[`dp/soft_dp.py`](https://github.com/SamsungLabs/Drop-DTW/blob/32ce9c82c6a0d717a94f4139b1902ad146923444/dp/soft_dp.py) 的 `batch_dropDTW` 是软损失接口。正式 Drop-DTW 支持一对多匹配，不能把本模块称为其复现。结合此前 Git tree 审计与本次根目录/许可证路径检查，未确认可用许可证；本次只参考数学，没有复制、导入或执行其代码。

**实际验证。** 在项目现有 `.conda/envs/bpp-cu128/bin/python` CPU 环境（Python 3.10.20、NumPy 1.26.4）运行以下命令，17/17 通过（约 0.04 s，exit 0）。测试包含小矩阵全部有序子集的独立枚举最优目标检查、已知对应、双侧多余片段、重复歧义、顺序冲突、零变化/零本体、两相机分离、三角一致、来源去重/缺证据及 test/mixed split 拒绝。测试用显式合成来源和成功标记，不冒充真实标签。纯数学模块不写 sidecar；后续调用方应保存完整固定描述、返回的代价矩阵/路径、代码 SHA 和来源记录。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/TS_BPP/implementation" \
  .conda/envs/bpp-cu128/bin/python -B -m unittest discover \
  -s TS_BPP/implementation/tests -p test_weak_alignment.py -v
```

**还缺的真实质量证据。** 候选窗口提取、固定描述与标准化、成功/独立来源资格仍需真实数据接入与审计。按 E5 的 LIBERO 计划，需预先固定至少 30 个训练域任务，覆盖长短段、原语、抓空/遮挡及顺序差异；每类至少 100 个有向窗口对，独立参考与 weak-train 分离。报告配对 precision/coverage、边界区间覆盖/误差、对象角色及过程错误、unknown 和 task/primitive 分层，阈值只在开发集定。文档的 95% precision / 50% coverage 是候选项目门槛，本次没有达到或验证；现有时间审计只有每任务两个 demo，不能直接满足本模块额外第三来源支持，更不能用单调对齐替代完成/未完成独立标注。
