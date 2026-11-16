# 固定训练入口与实验 YAML

入口固定为 `/mnt/data/renbingcheng/train.sh`。它解析一个实验 YAML，并将所有配置展开保存到独立 run；没有启动主机白名单。数据和权重引用现有共享 NAS 资产，代码、检查缓存、结果分别位于新目录的 `releases/`、`cache/`、`results/`。

## 日常用法

```bash
bash /mnt/data/renbingcheng/train.sh plan /mnt/data/renbingcheng/configs/action_cross.yaml
bash /mnt/data/renbingcheng/train.sh check /mnt/data/renbingcheng/configs/action_cross.yaml
bash /mnt/data/renbingcheng/train.sh run /mnt/data/renbingcheng/configs/action_cross.yaml
```

`run` 默认脱离终端运行，打印 run 目录、PID 和 `launcher.log`。不需要额外写 nohup。修改 YAML 的 `runtime.gpus` 决定物理GPU编号，`output.root` 决定结果存放位置；`output.run_id` 可指定目录名，省略时生成唯一ID。已存在的同名目录会被拒绝。

```yaml
runtime:
  python: /mnt/data/gch/data_guanchenhao/envs/bpp-cu128/bin/python
  gpus: [4, 5, 6, 7]
  background: true
output:
  root: /mnt/data/renbingcheng/results
  # run_id: my_experiment_01
cache:
  root: /mnt/data/renbingcheng/cache
```

其余模型、数据、采样和优化超参见 `configs/experiments/action_cross.yaml`。默认值展开后保存 `resolved_config.yaml`，不会把学习率再乘一次GPU数：本轮配置LR=5e-5，原训练器四卡缩放后峰值=2e-4，全局batch=400。

数据／协议在 `configs/datasets/`、`configs/protocols/` 登记，完整配置锁继续由 `check_experiment_lock.py` 核对。现附带已批准的 Screen E aug w3 四卡筛选协议；改学习率、数据版本、GPU数量等实验条件需要登记相应协议及配置差异。改物理卡号、结果目录或实验名称不会导致输入／模型验证缓存失效。当前没有授权正式训练预算，`stage: formal` 会明确拒绝；两epoch筛选和303／191门槛保留。

## 检查缓存

首次导入已有成功回执：

```bash
bash /mnt/data/renbingcheng/train.sh import-checks /mnt/data/renbingcheng/configs/action_cross.yaml
```

已登记的新数据描述若没有旧回执，可显式执行 `register-assets YAML` 做一次完整扫描；日常 `run` 不会隐式启动该扫描。

数据导入验证原回执SHA、原扫描完成时刻及各文件扫描后是否变化，保存原始证据；不会复制JSON后把新mtime当作扫描时间。当前数据指纹和输入／共享初始化检查可跨run复用，保留本轮已批准的“历史内容一致性未获证明”限制。

- 数据版本登记后，普通启动只比较文件inode、大小、mtime、ctime；不全量读取TB级内容。不同节点的设备编号不参与缓存身份。
- 数据元信息变化会停止启动；`audit YAML` 显式重新校验变化文件，内容必须仍符合已登记指纹。`audit YAML --full` 才完整读取所有文件。
- 权重、normalizer、源码和基线结果保持SHA校验，元信息相同的已验证文件复用缓存。
- 输入缓存绑定完整有效模型／训练配置、训练和数据代码、资产版本、实际环境和world size；不绑定实验名、输出目录、物理GPU编号或纯启动器修改。
- 工程检查按输入身份、GPU型号和驱动版本缓存。旧工程回执只允许在原节点同一次开机周期内、相同模型／环境条件下绑定当前驱动；其他平台需要一次工程检查。
- 缓存命中不能代替筛选成功率评测。

## 测试、状态与恢复

```bash
# 只做预检和GPU工程检查，不启动筛选训练
bash /mnt/data/renbingcheng/train.sh validate /mnt/data/renbingcheng/configs/action_cross.yaml

# 四进程CPU启动器联调，不使用GPU
bash /mnt/data/renbingcheng/train.sh self-test /mnt/data/renbingcheng/tests/cpu_test_01

bash /mnt/data/renbingcheng/train.sh status /absolute/run/path
bash /mnt/data/renbingcheng/train.sh stop /absolute/run/path
bash /mnt/data/renbingcheng/train.sh resume /absolute/run/path
```

`resume` 适用于新入口创建的run，读取run内冻结的YAML、协议和代码快照。准备阶段中断可重试；训练启动后只恢复最新、完整、哈希核验通过的epoch边界状态，包括optimizer、scheduler、EMA和各rank RNG。没有完整状态时不会拿EMA推理权重假续训。两epoch已结束时直接进入评测，不改停止条件继续训练。

每次尝试保存独立日志。错误会显示具体阶段、子进程退出码、底层报错尾部及日志路径；旧成功rank回执不会被新失败尝试误用。run全流程持有排他锁，GPU按UUID保留协作锁并检查实际占用；空卡按现有规则间隔60秒检查两次。停止命令核对主机、boot ID、PID启动标识，只终止本任务的进程组。

```text
<output.root>/<run_id>/
  experiment.yaml          # 用户实验配置
  protocol.json            # 固定实验协议
  dataset.json             # 数据集描述
  registration.json        # 方法与资产登记
  resolved_config.yaml     # 原生训练器的完整配置
  experiment_lock.json     # 完整配置／源码／输入锁
  provenance.json
  status.json
  launcher.log
  attempts/<attempt_id>/   # 本次检查、训练、评测日志
  checkpoints/
  training_state/
  screening_result.json
```

训练快照位于共享缓存的内容寻址目录，成功发布后不原地修改。控制器发布新版本时切换稳定入口的 `current` 链接；已经运行的任务继续使用原快照。
