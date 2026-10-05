# 三条炉灶示范：CLS 与 patch-grid 的同口径描述性对照

2026-10-01。本次真实复用[原 CLS 诊断](weak_stove_descriptor_diagnostic_20261001.md)的代码、三个外观括区、所有通道及 before/change/after 等权余弦代价。仅输入替换为已提取的 4×4 patch-grid 拼接描述，仍为同一批 117 个窗口。**结果没有显示统一改善；不能从保留空间信息直接推断对应质量提高。**

括区来自此前模型辅助外观观察，不是独立 GT、成功或完成标签。每通道的 20 次有向比较包含重叠窗口，不是独立样本；下面是描述性计数，**不是 precision、coverage 或 E5 验收结果**。

| 通道 | CLS 最近邻落入括区 | patch-grid 最近邻落入括区 | 最近邻窗口改变次数 |
|---|---:|---:|---:|
| 外部相机 | 19/20 | 18/20 | 3 |
| 腕部相机 | 15/20 | 12/20 | 17 |
| ee_ori | 8/20 | 8/20 | 0 |
| ee_pos | 3/20 | 3/20 | 0 |
| gripper_states | 0/20 | 0/20 | 0 |
| joint_states | 6/20 | 6/20 | 0 |

括区窗口中最好的变化范数名次如下，数字越小仅表示变化范数排名越靠前：

| 通道 | demo_33（36窗口） | demo_14（41窗口） | demo_35（40窗口） |
|---|---:|---:|---:|
| 外部相机 CLS → patch | 2 → 6 | 1 → 4 | 1 → 5 |
| 腕部相机 CLS → patch | 2 → 9 | 18 → 12 | 15 → 21 |

一个明确的括区外近邻变化：demo_35 外部相机窗口 `[68,75]` 对 demo_33 的最近窗口，由 CLS 的 `[62,69]` 变为 patch-grid 的 `[34,41]`；对方最佳括区窗口名次从 1 变为 7。腕部有 2 次由括区外变为括区内，也有 5 次反向变化，全部保留，没有按相机或窗口挑选结果。12 个视觉代价矩阵均改变；24 个本体代价矩阵逐值完全相同。

这只能说明当前**固定图像网格均值拼接 + 原等权余弦代价**改变了信号，并未在这项已观察外观变化上带来一致改善。patch 已经过全图 self-attention，固定网格也不是跨帧物体对应。这里没有量化其物理原因或证明 CLS 在其他任务上更好；不能据此选择相机、调整阈值或产生 W 标签。`visibility=0/unreviewed`、`success_evidence=null` 保持不变。

可复算入口为[新 wrapper](../audit/weak_stove_patchgrid_descriptor_diagnostic_20261001/analyze.py)，[原始结果](../audit/weak_stove_patchgrid_descriptor_diagnostic_20261001/result.json)、[逐项对照](../audit/weak_stove_patchgrid_descriptor_diagnostic_20261001/comparison.json)、[完整代价数组](../audit/weak_stove_patchgrid_descriptor_diagnostic_20261001/all_channel_costs.npz)和[命令](../audit/weak_stove_patchgrid_descriptor_diagnostic_20261001/command.sh)都位于新的审计目录。wrapper 导入旧模块，仅重定向输入及输出位置；旧文件执行前后 SHA 均保持不变。

- 原分析源码 SHA：`75874fddc0a381fc8411cecd5db2916f9e0262cc0f8ebc4e18ace70522100561`。
- 新特征 manifest SHA：`e951a27157effcc3aa202b2f651671aae049ff88f3f3809968a4c706343b7a52`。
- 新逐项对照 SHA：`92cbb252316191592954937a5bc92fa7fe1014112636ccf905a2af51c18b688d`。

[运行记录](../audit/weak_stove_patchgrid_descriptor_diagnostic_20261001/run.json)：本地 NumPy、2 线程、0.451 秒，峰值 RSS 165,855,232 bytes；没有网络、GPU、模型运行或 RGB 读取。只引用既有特征目录，没有复制 32 MB 特征；新增三份主要结果共 829,251 bytes。未修改旧脚本/结果，也未同步远端。
