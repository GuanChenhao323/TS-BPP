# ENGINEERING_PERF — 训练效率常设规则（方案 AI 与 SSH AI 都必须遵守）

建立：2026-10-13（用户要求）。依据：`results/K7_PERF_sync.md`（实测）。有新实测结论直接改这里。

## 0. 结论先行（KSP7 S2 Combination，单卡 A100）
- **数据读取不是瓶颈**：主进程每步等数据中位数 0.13 ms（外层 8 worker、pin_memory 已开）。不要为提速去缓存图像、
  加 worker 或改 DataLoader；`num_workers` 变化还会改变采样随机序列（Playbook §num_workers）。
- **GPU 约 30% 时间在等 CPU**：v7.2 每步约 14,600 次 kernel 启动、约 153 次 CPU-GPU 同步；每次同步都让 GPU 排空队列后空等。
  去掉训练前向里的同步是**数值不变**的提速方式（见 §2、`results/K7_PERF_sync.md`）。
- **一张卡只跑一个训练**：与别的任务共卡时 S2 从 0.67 s/步变成约 2.4 s/步（约 3.5 倍慢），两个约 45 GB 的任务还会 OOM。
  "显存没用满"不是浪费；算力才是瓶颈。GPU 分配见用户的 GPU 规则（0/3/4/7）。
- **不能做的"省计算"**：跨步缓存可训练模块（ViT 等）的输出（等于冻结，改变方法）；改 batch 组成或每 prompt 的 query 数（改变优化，
  对照作废）；fused AdamW 等会改变舍入的优化器实现（收益约 4%，不值得破坏可比性）。

## 1. 方案 AI（写代码的一方）：训练路径里不准出现的写法
训练 forward / loss 里每步都会执行的代码，以下写法会让 CPU 等 GPU（host sync），一律不用：

| 不要写 | 改成（数值相同） |
|---|---|
| `float(t)` / `int(t)` / `t.item()` / `t.tolist()` 只为写日志 | 日志项先存 `t.detach()`，只在写日志那一步 `float()` |
| `if t.any():` / `if t.sum() == 0:` 控制分支 | `torch.where` / 掩码运算（例：`keep | (~keep.any() & top)`） |
| 布尔掩码索引 `x[mask]`、`x[mask].mean()`、`res[mask] = o` | `(x * m).sum() / m.sum().clamp_min(1)`、`torch.where`、按行批量计算 |
| `for s in torch.unique(v).tolist(): ...` | 把 `s` 作为逐行张量参与运算，一次批量调用 |
| `idx = mask.nonzero(); int(idx.max())` 再拿 int 去索引 | 设备上的 `(1,)` 索引 + `index_select` / `index_fill_` |
| `torch.tensor(python_list, device=...)`、`x.new_tensor(CONST)` 放在 forward 里 | `register_buffer(..., persistent=False)` 存常量 |
| `torch.linalg.solve`（每次检查 info） | 矩阵确定可逆时用 `torch.linalg.solve_ex`（同一 LU 求解），并在注释写明为何可逆 |
| torchvision `Normalize` 每次调用 | 缓存 mean/std buffer，做完全相同的 `sub().div()` |
| 读 GPU buffer 里的步数 `self.step_buf.item()` | 主机侧镜像 + `_load_from_state_dict` 里清空（续训时重新读一次） |

例外：**参与训练控制的标量**（如 v7.3 的 `swap_ratio → _update_use`、`use_unlock`）可以同步，但应只在需要的步上
（如每 `cf_every` 步）读，并在代码注释里写明"控制用，不能移除"。评测 / 推理路径不受此限。

**每个性能改动的提交要求**：
1. 对被改写的每一块，在 `ksp7/tests/` 里保留旧实现作参照，测试新实现：算术不变的地方前向逐位相同；求和顺序改变的地方
   rtol ≤ 1e-6；梯度一致。参照：`ksp7/tests/test_ksp7_sync_free.py`。
2. 整体 A/B：同权重 / seed / 输入，旧版 vs 新版的 encoder 前向逐位相同，梯度差不超过"同一代码跑两次"的差（CPU 与 GPU 各一次）。
3. CUDA 上用 `torch.cuda.set_sync_debug_mode('error')` 断言改过的路径不再同步。
4. 不改方法、损失、日程、数据、RNG 调用顺序；提交信息写症状、改法、等价性证据。

## 2. SSH AI（跑实验的一方）：每次冒烟顺带报告效率
- 冒烟（P1/P1c 类）时，在**空闲的单卡**上对准备好的运行目录跑探针（不改任何训练内容）：
  ```
  CUDA_VISIBLE_DEVICES=<g> PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic \
      python $CODE/tools/ksp7/checks/perf_probe.py <RUN_DIR> --start 60 --steps 10
  ```
  报告 `probe_summary.json`：中位 / p90 步时、每步等数据时间、每步同步次数；附 `probe_sync_sites.txt` 前 10 行。
- 判据：每步同步次数 > 30 或等数据 > 5% 步时 → 在结果里标出来交给方案 AI（不要自己改方法代码；纯工程修复按手册规则单独提交并附测试）。
- 步时只在**独占一张卡**时测；共卡测得的数字必须注明"共卡、不可比"。
- 跑完删除探针运行目录里的 checkpoint / training_state 和 `run_sources/<name>`（服务器清理规则）。
