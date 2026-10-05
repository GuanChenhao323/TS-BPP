# 2026-10-01 工作回顾

**2026-10-02 根据现存回执回填，不是 10 月 1 日实时日志。** 下列源记录位于本地 `TS_BPP/audit`／`research`；训练、原始数据和主要评测输出在远端 `/data/guanchenhao/ts_bpp`。具体路径与 SHA 见次日证据索引。

## 已实际完成

- **正式数据**：495/495 个计划文件完成采集、无损转换及核验。Combination 164、Chain 311 个训练任务；各 10 个未见测试任务。每训练任务 20 train＋5 val，共 9,500 train、2,375 val；测试保留 1,000 条源示范。此前三个 HDF5 仅作工程检查，没有把正式训练缩成三个任务。
- **BPP Combination 基线**：6 卡完成 13/13 epochs，19,188 次梯度更新。使用验证 loss 选中的 EMA，在 10 个任务各 50 初态上完整评测：**303/500＝60.6%**，19:23:56 完成。不是 TS-BPP 结果。
- **作者检查点参考**：Combination **392/500＝78.4%**；Chain **434/500＝86.8%**。使用作者 seed2 检查点，仅作独立参考；不能同共同预算下的 seed0 重训结果混称同协议复现。
- **Chain 基线启动**：19:25:23 在确认空闲的 GPU1–6 启动 311 任务、7 完整 epochs；没有减少训练周期。完成时间归入 10 月 2 日日志。
- **时序／评测接口**：按保存源码和真实回放审阅宏观 post-action 协议；14/14 固定 TEST 回放完成，1,000 UID 的 eval-only 时间合同发布。19 项像素最近帧偏差保留，不能写成逐帧 RGB 时间完全验证。评测入口修复 LIBERO datasets 配置层级，沿用原 runner 和严格 normalizer／权重加载。

## 新模块代码做到哪里

| 部分 | 已有实现／证据 | 尚未证明 |
|---|---|---|
| a′ | 共享原 BPP 视觉；局部视觉／本体／动作 tokens；VGGT 官方 Block、Attention、MLP、LayerScale；局部 payload 与全局 selector、gate、边界及 s/g 聚合 | 门控是否选出必要信息、边界训练效果、泛化性能 |
| b′ | 因果历史、Locator、Verifier、belief、stage lookup；原 decoder／diffusion 联合接口 | 可靠正负监督、拒识校准、真实在线恢复闭环 |
| 数据接线 | 新增 `canonical_joint_batch.py`；51 项相关 CPU 测试通过；真实 U=4、H=16 批次有 128 个有效 BC target，无未来输入 | 无完整模型训练；质量与 W 仍 unknown，`formal_ready=false` |

M5.4 要求复用 VGGT 的网络组件，自建交替编码器；明确不加载完整几何网络及其权重。实际代码不是只在文档提到 VGGT，但也不能宣称使用了其几何预训练能力。

## 失败／未改善结果同样保留

- 同三条炉灶示范的 CLS 与 4×4 patch 描述对照，没有一致改善。该工具是离线 W 描述诊断，不是 a′ 神经网络训练；重叠窗口计数不是 precision，不授予训练标签。
- 掉落恢复 trial004：453 actions／454 observations；初始抓稳→运输掉落→一次重抓，最终原生抓取控制器失败。连续时钟、调用与记录合同检查通过，但**没有成功纠正轨迹**；没有 reset／拼接／W 标签。与 trial003 的前250动作及251低维／状态行逐字节相同，RGB不完全相同，不能声称全观测前缀一致。
- TS-BPP 正式训练、正式 joint workspace／LIBERO runner、E5 弱监督验收和必要性／冗余分离实验尚未完成；当前 `L_inv=0`，不能把接口测试说成方法已验证。

主要证据：`audit/formal_combination_eval_20261001_v1/result.json`、`audit/canonical_joint_batch_cpu_20261001_v1/report.json`、`research/vggt_source_alignment_20261001.md`、`research/weak_stove_patchgrid_descriptor_diagnostic_20261001.md`、`audit/recovery_transport_drop_trial_20261001T110620Z/postflight_independent_20261001T112608Z/validation.json`。
