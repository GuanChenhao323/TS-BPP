# 三条炉灶示范的实际描述子诊断

2026-10-01。使用已提取且通过 loader 的三个 TRAIN 特征包，共 117 个窗口；只运行 NumPy，未读取新 RGB、运行模型、使用 GPU 或改变任何 eligibility/标签。可复算脚本和完整逐通道结果在 [analyze.py](../audit/weak_stove_descriptor_diagnostic_20261001/analyze.py)、[result.json](../audit/weak_stove_descriptor_diagnostic_20261001/result.json)。所有代价矩阵保留在同目录 `all_channel_costs.npz`。

目的：检查现有全局 CLIP 描述是否保留之前视觉审阅中看到的灶盘红色外观变化。那三个变化括区来自模型辅助审阅，**不是独立真值、物理完成标签或成功资格**。本次仅计算各通道的变化范数排序，以及跨示范 before/change/after 等权余弦代价；不拟合阈值，不把 reference 转成训练监督，不合并相机通道。包含视觉相邻两帧的重叠窗口分别为 3、3、4 个，因此下面 20 次有向窗口比较不是 20 个独立样本。

| 描述性检查 | demo_33 | demo_14 | demo_35 |
|---|---:|---:|---:|
| 外部相机：变化括区内最好范数名次 | 2/36 | 1/41 | 1/40 |
| 腕部相机：变化括区内最好范数名次 | 2/36 | 18/41 | 15/40 |

外部相机三个示范间的最近窗口，有 19/20 落入对方红色外观变化括区；腕部为 15/20。四个本体通道分别为姿态 8/20、位置 3/20、夹爪 0/20、关节 6/20。**这些数不是 precision、coverage 或 E5 验收结果**：括区本身不是独立 GT，窗口重复，且比较只能说明这一项外观变化的描述性对应。

这次实测不支持“全局 CLIP 完全漏掉该变化”的说法；外部相机确有可比较信号。同时也说明不能把夹爪/关节相似、任意一路变化峰值、或跨示范最近邻直接升级为完成标签。demo_33 的外部相机最大变化仍在更早的 `[32,39]`，视觉变化最大的地方未必就是所关注效果。

下一步应实现文档规定的局部特征、短持续性 proposal 与分相机证据处理，再在独立训练域质量核查中验证；不能基于这三个已看过的示范选择相机或阈值后，将相同材料报告为独立测试。三个包的 `visibility=0`、`success_evidence=null` 保持原样，正式弱监督资格仍未通过。

实际命令（exit 0）：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=TS_BPP/implementation \
  .conda/envs/bpp-cu128/bin/python -B \
  TS_BPP/audit/weak_stove_descriptor_diagnostic_20261001/analyze.py
```

输出使用独占创建；若复算应先复制脚本到新的诊断目录，并调整输入根路径，不覆盖已有结果。完整来源 SHA 在结果内，脚本 SHA 绑定本次执行版本。未生成训练用语义标签或合格配对。
