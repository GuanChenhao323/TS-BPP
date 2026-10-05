# LIBERO 数据覆盖与存储核查

仅核查官方文件清单和读取源码，尚未下载或转换真实数据。

来源：[Combination 固定版本](https://huggingface.co/datasets/austinpatel/libero_gen_spatial_combination_hdf5/tree/34503f3b51883acf175247b94dd55b2bdc2e1d96)、[Chain 固定版本](https://huggingface.co/datasets/austinpatel/libero_gen_goal_chain_hdf5/tree/5127777ed156e68c0301cf6b08a9fd24c6d14479)，本地机器可读清单 `../audit/official_dataset_inventory_20260930.json`。

| 官方用途 | HDF5 数量 | 字节数 | GiB |
|---|---:|---:|---:|
| Combination 训练 | 164 | 148934512632 | 138.706 |
| Combination 固定测试 | 10 | 9864419455 | 9.187 |
| Chain 训练：21 firststep + 146 secondstep + 144 chain | 311 | 361882144415 | 337.029 |
| Chain 固定测试 | 10 | 15848669194 | 14.760 |
| 合计 | 495 | 536529745696 | 499.682 |

两个完整发布仓库合计 536534170417 字节，仅比上表多 4424721 字节。因此按官方配置筛选 views 几乎不能省盘；secondstep 是正式训练分布的一部分，不能当重复缓存删掉。no-secondstep 消融只需从同一数据源选择子集。发布清单没有重复 HDF5 OID，但这不证明文件内部轨迹无重复。

当前存储风险来自全量源文件与训练缓存叠加。`BPP/behavior_prompting/train_network/dataset/libero_replay_image_dataset.py` 的转换路径对图像和低维数组使用 `compressor=None`；`env_runner/libero_image_runner.py` 及 `utils/libero_util.py` 仍依赖 HDF5 查找任务、读取环境信息和 states。不能把“转成缓存后删原 HDF5”当作现有代码已经支持的方案。

下一步先用少量工程探针测定结构、时间契约、可压缩率和读取开销。这不减少正式任务池，也不产生科研结论。优先评估保持 HDF5 接口的无损重压缩并消除重复训练缓存；若必须换 task store，则训练、prompt、评估应统一读取。所有正式子集通过 manifest 引用同一份数据。

通过小样本验证后，才可逐任务下载、校验、转换、检查逐数组一致与回放可用，再删除该任务临时副本。保留源 revision、文件 hash、转换参数及校验记录。最大单个源文件为 2088515458 字节（约 1.945 GiB），流水线峰值仍需容纳最终存储、当前源文件、当前输出和运行余量；最终总量必须实测，不能承诺在现有空间内必然放得下。

若无损存储仍超出空间，应先分套件执行或明确扩容／数据深度方案，不能为省盘静默减少任务覆盖。原始 BPP 对照与 TS-BPP 使用完全相同的数据内容与预处理。
