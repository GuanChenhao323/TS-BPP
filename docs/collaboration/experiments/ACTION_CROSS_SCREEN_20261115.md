# 动作条件跨图匹配：目标开发机启动说明

本轮交付代码与手动启动入口。用户要求手动启动，最新修订移除主机名限制，统一使用 `/mnt/data/gch` 下的绝对路径，保留实验校验。目标地址为用户指定的 `10.208.165.241:2222`，本轮没有在任何节点启动筛选训练。

## 固定实验协议

唯一候选为 `ksp12_chain_action_cross`：单槽短历史 R、动作／事件条件双向跨图块、仅动作损失。对照直接复用 `k12E_l2` 的 epoch 2 EMA 和已有评测，训练数据保持 6220 条自然轨迹与 5233 条 `canonical_aug100_35` 增广轨迹；增广任务权重 3，prompt/query 比例均为 0.5，normalizer 复用 Screen E 的固定资产。

四张 A100，每卡 batch=100，累积=1；配置学习率 5e-5，原训练器按四卡缩放后主组峰值为 2e-4。完整调度七 epoch，以 `stop_after_epoch=2` 停止，预期每 rank 共 13062 次更新。固定第 2 epoch EMA 做 clean／5 cm independent 各 500 次评测；已确认门槛为 **clean ≥303/500，5 cm ≥191/500**。不自动启动后续正式训练。

## 手动启动

在目标开发机登录后执行。该机须能访问共享 NAS，以及 `/mnt/data/gch/home_guanchenhao/BPP`、`/mnt/data/gch/data_guanchenhao` 和 bpp-cu128 环境。

```bash
cd /mnt/data/gch/home_guanchenhao/BPP_cvpr_action_cross_20261115_fp
git rev-parse HEAD

nohup bash tools/experiments/start_action_cross_screen.sh 4,5,6,7 /mnt/data/gch/data_guanchenhao/ts_bpp/runs/action_cross_20261115/screen_currentfp_g4567 \
  > /mnt/data/gch/data_guanchenhao/ts_bpp/tmp/action_cross_20261115.launch.log 2>&1 < /dev/null &
```

第一参数为四张空闲卡的物理编号。可用第二参数指定一个全新的 run 路径；已有训练日志的 run 会被拒绝，不能通过此命令续训。默认 run 为：

```text
/mnt/data/gch/data_guanchenhao/ts_bpp/runs/action_cross_20261115/screen
```

脚本依次准备配置与源码快照、运行完整预检、在选定四卡上进行 batch=100 的三步工程检查、从 Stage 0 全新初始化做两 epoch 筛选，最后进行两项固定评测。工程检查不写权重，不改变正式学习率调度，不复用工程优化器状态。GPU 必须连续两次检查空闲，间隔 60 秒；任何已有计算进程都会阻止启动。

单独准备或检查时使用：

```bash
AC_PY=/mnt/data/gch/data_guanchenhao/envs/bpp-cu128/bin/python
AC_RUN=/mnt/data/gch/data_guanchenhao/ts_bpp/runs/action_cross_20261115/screen

"$AC_PY" tools/experiments/action_cross_screen.py prepare --out "$AC_RUN"
"$AC_PY" tools/experiments/action_cross_screen.py check --out "$AC_RUN"
```

`check` 仅核对它报告的配置、源码、参考评测结果、输入权重、normalizer 与环境；不能替代 `launch` 中的历史数据内容、采样／共享初始化和目标机工程检查。

## 当前会阻止筛选的资产缺口

Screen E 原始增广 manifest 的 `arrays` 没有新增增广 episode 的内容哈希，`canonical.sha256` 为空，时间 bundle 仅保存文件大小和 mtime。当前不能据此证明历史 raw／256 图像内容与现存文件一致。因此 [本轮登记](../../design/action_cross_registration_20261115.json) 的 `historical_data_content_evidence` 为 `null`，启动器会在 `asset_preflight.json` 写明原因并停止，不会进入工程优化或筛选训练。

需找到历史内容核验记录后，登记其路径和 SHA-256。证据 JSON 格式为 `{"reference_run":"k12E_l2","files":[{"path":"绝对路径","sha256":"历史内容指纹"},...]}`，必须覆盖所选全部 raw 与 256 图像文件；其历史来源还须复核。今天新扫描得到的指纹只能证明当前内容，不能补造历史一致性。若要改变这个要求，需要单独明确实验协议例外。

## 查看结果与重试评测

主启动日志在上面命令指定的位置。run 内的 `lock_check.json`、`asset_preflight.json`、`input_equivalence.json`、`engineering.rank*.json` 分别记录各阶段结论。只有这些前置检查通过后才会出现 `train.log`。训练保留原始完整状态与 EMA checkpoint；`optimization.rank*.jsonl` 记录实际参数组 LR、裁剪前梯度范数与裁剪频率。

训练完成后，`screening_result.json` 给出逐任务成功数、配对置信区间、改善／退化样本和双条件门槛结论。评测失败不会判定通过，也不会触发正式训练。修复评测环境后可独立执行：

```bash
"$AC_PY" tools/experiments/evaluate_action_cross_screen.py --run "$AC_RUN" --gpu 0
```

该命令只接受四 rank 已完整完成两 epoch 的运行，以及预先固定的 `epoch_0002_ema.ckpt`；会复用已完成且核验通过的结果，不选择其他 epoch。

## 交付验证

独立子代理已完成算法与训练／评测脚本审查，两个 P1 和一个 P2 已修复。本机算法与协议测试 194 项通过、5 项跳过；另以原生 BPP 小模型完成 3 项集成测试，验证初始 loss／RNG 与 L2 对齐、三步动作梯度进入跨图模块、语义 chunk 与定位帧分离。真实全量数据与四卡 GPU 检查尚未运行，必须由目标机启动入口完成。详见 [审查回执](../../../log/2026-11-15/action_cross/review.json)。

## 2026-11-15 用户批准的本轮例外

缺失历史内容指纹不再阻止本轮启动。启动前完整读取并生成当前全部 raw／256 文件的 SHA-256，保存 current_data_fingerprints.json；重试时重新核对，内容变化仍会失败。asset_preflight.json 和 screening_result.json 记录历史内容一致性未获证明的比较限制。其余源码、权重、normalizer、采样、初始化、四卡与评测校验保持生效。本段取代上文关于历史指纹缺失阻止启动的说明。
