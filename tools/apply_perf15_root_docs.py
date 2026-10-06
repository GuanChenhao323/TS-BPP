#!/usr/bin/env python3
"""Insert the approved PERF15 execution update into BOTH root specifications.

Default: preflight only. --apply performs hash-checked writes with backups.
This changes the existing root documents, not a second competing specification.
No training process, model, checkpoint, config, Git commit or branch is changed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import tempfile

REVISION = 'ENG-20261006-PERF15'
EXPECTED = {
    'TS_BPP_Method_Theory_Implementation.md': '190fa079276be379e53e7326b6a15636cea94118',
    'TS_BPP_Experiment_Execution_Playbook.md': '6d12bf01096ad37a1d7608af2078ddd170d0391d',
}
COMMON = '''
## ENG-20261006-PERF15：保留视觉激活与等价执行优化

本次用户明确要求关闭视觉重计算，不能再仅把 retained activations 视为未来可选项，也不能以未达到旧 15% 采用门槛为由继续选择重计算。推理与训练的视觉前向不调用 activation-checkpoint 包装；骨干内部的 `grad_checkpointing` / `gradient_checkpointing` 必须关闭。历史字段 `checkpoint_frames` 只表示视觉分块大小，不再表示是否重计算。显存不足时先报告实际批次、峰值和源身份，不得静默重新开启重计算、缩小科学 batch、删除提示或丢弃样本。

当前代码在 `9676e942` 已移除外层视觉重计算；PERF15 新增内部开关防护，以及两项执行优化：

1. `visual_feature_store.py` 保留整个 camera/view 特征表，用整数源映射进行批量 `index_select` / `index_copy`；不再逐帧建立特征切片图。重复物理帧的全部梯度贡献、缺失掩码、增强组、读出形状保持。`features[branch][position]` 保留为只读诊断接口；生产路径不遍历这些单帧张量。
2. `crpa_index_cache.py` 在最多 32 项 / 32MiB 的进程本地缓存中复用形状、具体设备、CUDA stream 对应的 long/bool 拓扑索引。只缓存索引，不缓存任何图像、可训练特征、参数、对齐分数、后验或标签。FP32 动态规划和精确联合后验的公式、加法顺序及梯度保留；三次提示对齐和第二条件动作预测没有删除。此优化不改变联合后验的立方存储规模。

数据 materializer、随机采样、增强顺序、监督/损失/分母、AMP、global batch、optimizer、EMA、固定最后 epoch checkpoint、P/W 隔离均未改变。本轮没有声称解决增强算子融合、全部诊断小归约或 DDP 通信重叠。

'''
METHOD = '''### 方法与计算语义

视觉激活可以活到本步反向完成，但不能跨 optimizer step 缓存可训练视觉特征。拓扑缓存不含学习量，因而不是停止学习/冻结模型。局部测试证明执行关系，不能证明 W crossing 是物理真值、必要信息分离或失败恢复已经成立。

本地实际测试：18 项，17 通过，1 项 CUDA 测试因本环境无 CUDA 明确跳过。实际修改的完整视觉/CRPA模块用真实 PyTorch/torchvision 与小型显式视觉替身运行；独立参照为 `9676e942` 的原 Git blob。不是完整 native BPP、真实 LIBERO、NCCL 或六卡吞吐验收。GPU 接口、真实完整 batch 的梯度/更新/EMA 和最坏形状显存仍须由 SSH 代理复验。

'''
EXPERIMENT = '''### 运行切换与验收

不能把 GitHub 改动等同于正在运行的冻结进程已生效。当前任务需由 SSH 代理在可恢复边界保存 raw model、optimizer、scheduler、完整 EMA、各 rank RNG、epoch/global step 和数据位置，再按显式执行版本迁移恢复。`epoch_resume.py` 当前严格绑定源码和配置，并仅支持 epoch/pending-evaluation 边界；不得声称现有工具支持无损任意步切换，也不得修改旧 `complete.json` 或跳过来源检查。若没有已验证迁移工具，先实现并验证完整状态保持的迁移，不能仅从 `latest.ckpt` 的 EMA 模型冒充续训。旧 run 与状态保持不变。

先运行 `PYTHONPATH=implementation python -m unittest discover -s implementation/tests -p test_perf15_execution.py -v`，再在 BPP 原环境执行现有 temporal visual、CRPA、共享梯度回归。CPU通过数不能代替CUDA测试。使用同一个真实 batch100 逐项对照 retained128 参照的输入、增强、loss/分母、梯度、AdamW/EMA、随机状态和模块调用数；检查 forward+backward 期间视觉模型没有额外重算。检查最长提示和最多唯一帧批次，不以单一batch显存成功代表全数据安全。

通过后分别记录无profiler连续计时与少量CPU/CUDA trace；逐rank对齐更新区间，报告median/mean/P90、allocated/reserved/peak及kernel间隙，不把主机前后向时间等同于GPU持续计算。正常六卡保留模型、输入和损失。是否达到三倍BPP预算按同基线全程训练时间核算，不能把历史3.5秒门槛自动改称三倍预算。不得承诺已经降到2秒或GPU达到90%。

'''


def git_blob_sha(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def new_bytes(raw, detail):
    first, separator, rest = raw.partition(b'\n')
    if not separator or not first.startswith(b'# '):
        raise ValueError('Unexpected root document header')
    return first + separator + (COMMON + detail).encode('utf8') + rest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    plans = []
    for name, expected in EXPECTED.items():
        path = root / name
        if path.is_symlink():
            raise ValueError('Refuse symlink root documents')
        raw = path.read_bytes()
        detail = METHOD if name.startswith('TS_BPP_Method') else EXPERIMENT
        if REVISION.encode() in raw:
            block = (COMMON + detail).encode('utf8')
            if raw.count(block) != 1 or git_blob_sha(raw.replace(block, b'', 1)) != expected:
                raise ValueError('Existing PERF15 section or base document changed: ' + name)
            continue
        if git_blob_sha(raw) != expected:
            raise ValueError('Root document changed; reconcile, do not overwrite: ' + name)
        plans.append((path, raw, new_bytes(raw, detail)))
    if not args.apply:
        print(json.dumps(dict(status='preflight_passed', files=[p.name for p,_,_ in plans])))
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = root / 'log' / '2026-10-06' / 'perf15' / ('root_doc_backup_' + stamp)
    if plans:
        backup.mkdir(parents=True, exist_ok=False)
    receipts = []
    for path, old, new in plans:
        if path.read_bytes() != old:
            raise ValueError('Concurrent root document change: ' + path.name)
        (backup / path.name).write_bytes(old)
        fd, temporary = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(new)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if Path(temporary).exists():
                Path(temporary).unlink()
        receipts.append(dict(path=path.name, before_blob=git_blob_sha(old), after_blob=git_blob_sha(new)))
    result = dict(status='applied' if plans else 'already_applied', revision=REVISION, files=receipts)
    if plans:
        (backup / 'receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
