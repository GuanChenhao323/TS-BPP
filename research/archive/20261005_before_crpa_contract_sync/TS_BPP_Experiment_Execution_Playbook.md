# TS-BPP：数据核查、补充采集、训练与实验执行手册

> **2026-09-30 会话更新：当前仅执行 LIBERO / LIBERO-Gen，停止 DrawAnything；最多使用 6 张空闲 GPU，复用 CUDA 12.8。下文 Draw 章节为历史设计，不再执行。任务多样性主实验与最新数据状态见 [当前执行入口](README.md)。**

> 文档 ID：TSBPP-EXPERIMENTS-20260930-v1.0  
> 配套方法：`TS_BPP_Method_Theory_Implementation.md`（以下简称 M 文档）  
> 适用起点：用户拥有原生 `real-stanford/behavior_prompting` 代码、DrawAnything-Sim 与 LIBERO/LIBERO-Gen 仿真及发布数据。  
> 目标：让另一个 AI 能在不改研究目标、不虚构API和结果的情况下，完成资源核查、完整方法实现验证、数据补充、训练、公平评测及问题汇报。

---

## E0. 执行规则与资源真实性

### E0.1 必须遵守

1. **不清楚、不确定、缺数据或代码契约不符：先报告讨论，不擅自修改。** 停止受影响步骤，列出文件/行号/错误日志/实际shape和候选处理；可以继续不受影响的只读核查。
2. **结果差：先在大方法不变下检查实现和数据。** 不自行删除a′选择、g/s、Effect Verifier、State Locator、stage bias，不换decoder、训练集、指标、标签口径，不删失败任务或改成功标准。确需修改，先提交用户批准。
3. **禁止编造任何代码、数据或实验。** 下文NEW工具与配置是实施要求，不是官方文件；没有实现、测试、运行就不能生成“已完成”的报告。
4. 不最小化最终目标。小规模debug允许，但必须标明debug。仅oracle定位、仅a′或仅普通成功头，不能冒充完整TS-BPP。
5. 先完整阅读BPP、VGGT源码目录及将触及的调用链；直接复用已核对的原函数、dataset、normalizer、runner与CNN。不能按论文图另写近似BPP并称复现。
6. 数据与代码只写新目录/分支；删除缓存、移动发布数据、清空输出、修改git历史、外部计算付费、真实机器人执行均需对应授权。
7. 任何对比必须控制输入、数据量、纠正数据、训练budget、初始场景、prompt、随机seed、采样/执行步数和checkpoint选择。变化单独说明。
8. 验证器label不是来自网络自己同一轮的预测，测试真值不进入控制。未来帧不得进入在线历史。禁止将dataset时间偏差当方法优势。

### E0.2 审阅范围

本次在线核查官方BPP/VGGT核心代码、配置、生成/转换/runner的重要路径和HF发布metadata。**没有在本runtime下载完整数据、训练模型或启动LIBERO/Draw仿真；没有检查用户本地版本或每个二进制episode。** 因而“官方应该包含”和“用户本地已验证包含”必须分列。

源码静态结论可用于设计，不能替代执行AI的完整本地阅读、数据字段审计与真实回放。完整阅读日志要求见E1.3及M19。

### E0.3 待批准事项

复用M0的A01–A06编号：本地版本/资源、RGB与RGB-D、弱监督与privileged标签、LIBERO时间偏移、验证/测试模型选择、完整工程预算。未批准时先完成原生复现与只读审计，不开含糊科学口径的大训练。

尤其不能用simulator阶段真值训练/推理后在论文中声称“无额外监督从示范自主发现”，也不能给ours深度而给BPP仅RGB。

---

## E1. 官方资源核查与原生复现准备

### E1.1 固定版本

```text
BPP repo: https://github.com/real-stanford/behavior_prompting
BPP commit: ec29e62dde999ac3423df7d99a773c1dd28b480e
VGGT repo: https://github.com/facebookresearch/vggt
VGGT commit: a288dd0f14786c93483e45524328726ab7b1b4ce
```

用户已给本地repo时不要重新覆盖。先只读运行：

```bash
# 从用户确认的仓库根目录执行
pwd
git rev-parse --show-toplevel
git rev-parse HEAD
git status --short
git submodule status --recursive
git ls-files > /USER_APPROVED_AUDIT_DIR/bpp_tracked_files.txt
```

`/USER_APPROVED_AUDIT_DIR`是必须替换的用户确认路径，不是本机已存在路径。输出路径无权限/不存在时先创建经批准的新目录，不能改用数据目录覆盖。

如果新建干净工作副本，可在授权后：

```bash
git clone --recurse-submodules https://github.com/real-stanford/behavior_prompting.git
git -C behavior_prompting checkout ec29e62dde999ac3423df7d99a773c1dd28b480e
git -C behavior_prompting submodule update --init --recursive

git clone https://github.com/facebookresearch/vggt.git
git -C vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
```

这些命令只适用于新的干净clone。现有有改动repo先报告，不使用`reset --hard/clean -fd`。

### E1.2 依赖和渲染

`environment.yml`是源事实，不用“最新版应该兼容”替代：Python3.10、源码锁定的PyTorch/timm/diffusers/transformers、zarr2.x、Hydra等。[D01]

本次源中关键值：PyTorch2.7.1 CUDA11.8、torchvision0.22.1、diffusers0.35.1、timm1.0.20、accelerate1.10.1、numpy1.26.4、zarr2.16.0、numcodecs0.13.1。其他工具完整从YAML读取，不复制本文若有遗漏的列表当requirements。

可使用官方environment安装，但真实执行前记录：GPU型号/显存、驱动、CUDA、CPU/RAM、可用磁盘、存储类型、并行worker上限。mamba/conda安装日志保存；custom robomimic Git依赖需记录实际安装commit，因为branch是可变引用。

官方LIBERO例子使用`MUJOCO_GL=egl`训练、`osmesa`做部分离线可视化。不能把后端渲染失败当模型失败。先用原环境启动一个reset、10个step、保存RGB，再测试并行。未验证的容器内仿真或GPU运行不得报告成功。

### E1.3 完整阅读清单

必须输出 `source_read_manifest.jsonl`，每条至少：repo、commit、path、文件sha256、read_range/read_complete、用途、复用/修改决定、未解决问题。不得为了完成清单把未读文件标true。

按顺序阅读：

1. README、所有docs、environment、`.gitmodules`及训练experiment shell。
2. 原config组合：benchmark主YAML、model、obs_encoder、task、modifier、rollout、policy_base。
3. train.py、workspace、sampler、dataset、collate、normalizer。
4. prompt_obs_encoder、visionencoder、decoder_with_attention、diffusionpolicy、ConditionalUnet1D。
5. DrawEnv、generator、human collecting、utils、runner与metric聚合。
6. LIBERO wrapper/runner、generator完整相关操作分支、create/regenerate_dataset、BDDL/metadata、源码中引用的LIBERO子模块predicate与控制接口。
7. VGGT aggregator、block、attention、mlp、layer_scale、position_embedding及相关imports；再看VGGT forward和training文档，明确哪些不用。
8. 本方法NEW模块完成后，输出逐模块输入/输出与上游调用图。

M文档已经核对核心代码，但没有替执行AI完成所有本地阅读义务。

### E1.4 已确认、会影响实验的源码细节

| 发现 | 实验影响 |
|---|---|
| Draw发布`procedural_2000_10`，复现命令限制5demonstrations/task | 不能默认用了10条却与论文5条比较 |
| 原Draw只有RGB＋agentpos＋pen；LIBERO默认camera_depths=false | 原数据不保证RGB-D；A02需确认 |
| LIBERO raw action7转为policy action10，包含rot6D | 新history/扰动/回放必须在正确空间转换 |
| 原workspace按进程数乘LR | 4GPU base2.5e-5实际不是2.5e-5，避免错误复现 |
| 原compute_loss拒绝valid_mask；predict_action拒绝past_action | 新sidecar不能无适配塞进去 |
| HDF5→Zarr只复制被shape_meta选择的字段 | 原始states存在不代表训练cache中也有states；sidecar另读原文件 |
| `create_dataset.py`末步写rewards/dones=1 | **不能用最后的1判断失败轨迹成功** |
| `create_dataset.py`step后采obs，states/actions按valid_index取，且跳过前5 | 必须验证obs/state/action实际因果时间映射 |
| 原Draw环境已经支持canvas save/restore | 擦除扰动不是我们首次发明，必须与原BPP在同协议下比较 |
| 原checkpoint配置常以eval_test/unseen_test最大分数挑选 | 区分忠实复现与严格测试隔离，A05确认 |
| 官方生成任务BDDL数量可大于有HDF5的任务数量 | 按可用实际数据统计，不只数BDDL |

---

## E2. 数据审计：官方给的到底够不够

### E2.1 官方发布入口（与用户本地状态分开）

| 数据 | 官方入口/文件 | 本次核查到什么 | 尚未本地核查 |
|---|---|---|---|
| Draw train | HF `austinpatel/drawanything_sim`，`procedural_2000_10.zarr.zip` | 官方docs列出2000任务10demo，复现用5 | ZIP内容、每个长度、坏块、完整hash |
| Draw复杂度变体 | `procedural_2000_10_parts1to3.zarr.zip`、`...parts4to6...` | docs存在此命名 | 实际所有字段与任务重复关系 |
| Draw数量变体 | `procedural_1000_25.zarr.zip` | docs列表 | 本地是否下载 |
| Draw eval | `eval_handmade.zarr.zip`，50任务×5demo | 论文与docs一致 | 本地episode校验 |
| LIBERO-Gen Combination | HF `austinpatel/libero_gen_spatial_combination_hdf5` | 目录/metadata可访问，显示体量约159GB | 全部HDF5逐项内容 |
| LIBERO-Gen Chain | HF `austinpatel/libero_gen_goal_chain_hdf5` | 目录/metadata可访问，显示体量约378GB | 全部HDF5逐项内容 |
| 原LIBERO | `deps/LIBERO`官方下载脚本 | BPP docs给出配置入口 | 用户已有suite/分辨率/转换版本 |

体量来自发布页面metadata，是储存估计，不是本次完整下载测量；未必等于压缩/解压实际磁盘开销。不要自动下载全部数百GB，先清单比对与预算授权。

HF存在其他同名相关OpenPI/LeRobot变体，例如10Hz版本；它们不是原生20Hz HDF5，不得为了方便替代并称同一数据。

### E2.2 下载与解压——只在确实缺失且获批时

```bash
# 示例：官方真实CLI，不是我们新增工具
hf download austinpatel/drawanything_sim --repo-type=dataset \
  --local-dir /APPROVED_DOWNLOAD_DIR/drawanything_sim
```

官方docs用`mv`将ZIP放入datasets再解压。本项目优先保留只读源下载与校验记录，经批准复制/链接到新的实验目录；不移动用户唯一副本。

原解压入口：

```bash
python behavior_prompting/scripts/unzip_zarr.py \
  -i /APPROVED_DRAW_ZIP_DIR
```

运行前完整读该脚本，确认是否覆盖已有目录。HF具体revision用Hub查询记录，不填`main`后假装完全固定。

LIBERO下载真实CLI：

```bash
hf download austinpatel/libero_gen_spatial_combination_hdf5 \
  --repo-type=dataset --local-dir /APPROVED_DOWNLOAD_DIR/combination
hf download austinpatel/libero_gen_goal_chain_hdf5 \
  --repo-type=dataset --local-dir /APPROVED_DOWNLOAD_DIR/chain
```

需将实际`demonstration_data`子目录组织到BPP期望路径；repo自带额外BDDL/init文件，不必覆盖它们。官方link脚本会清stalecache，不得未授权调用到用户原数据根目录。[D03]

### E2.3 Draw实际结构期待值（必须运行验证）

从generator/source可确认新生成数据包含：

```text
data/image             uint8类 RGB帧，实际shape以文件为准
data/agent_pos         [T,2]
data/pen_down          [T,1]
data/action            [T,3]
labels/boundary_angle  每步画板角度
labels/drawing_image   每步无目标overlay的绘制canvas
meta/...               episode/task结束索引、名称等ReplayBuffer结构
```

不要假设存在`grasp_label`、`effect_id`、`stage_id`、`is_essential`、`retry_id`、`part_id`。generator里的`part_final_action_indices`是内部变量，不等于已发布Zarr包含它。

原Draw generator按action前取obs/labels，再step；最后target通过`drawing_image`和boardangle获取。当前网络只读原obs字段，labels只给离线监督或评估。

### E2.4 LIBERO HDF5期待值

典型路径（以实际文件审计确认）：

```text
/data attrs: 环境/任务描述及其他元数据
/data/demo_0/actions           [T,7]
/data/demo_0/states            [T,state_dim]（不能预设具体state_dim）
/data/demo_0/obs/agentview_rgb
/data/demo_0/obs/eye_in_hand_rgb
/data/demo_0/obs/ee_pos
/data/demo_0/obs/ee_ori          raw axis-angle3
/data/demo_0/obs/gripper_states  2
/data/demo_0/obs/joint_states
/data/demo_0/rewards, dones
/data/demo_0/abs_actions         仅部分文件可能存在
```

源码注释/转换路径支持这些契约，但不能据此声称每个发布文件都完整。`states`是回放真值，不自动允许进入模型；`rewards/dones`可能是转换器写的episode末标记，不是逐步效果GT。

dataset loader将rawrotation转6D，图像做垂直翻转和resize；绘图没有同样的图像翻转。新dataadapter必须逐domain沿用，而不是统一applyflip。

### E2.5 不运行训练即可回答的数据充分性矩阵

| 能力/实验 | 发布成功数据能否直接支持 | 需要补什么 |
|---|---|---|
| 原BPP复现 | 原则上是，须实际文件完整及配置一致 | 环境与checkpoint核对 |
| a′较丰富上下文编码 | 是 | 新网络/接口实现，不需先大量重采 |
| 跨realization控制 | 有一定基础，Draw速度/角度/penup、LIBERO grasp/waypoint变式 | 需量化是否有足够路径变化，不可默认left/right齐备 |
| 显式s/g边界和Locator | **原数据没有直接保证** | sidecar弱标签；特权/人工辅助路径必须单列批准 |
| 完成与未完成Verifier | 成功前后能提供部分对照 | 更可靠的相似动作不同结果、真实miss/纠正窗口 |
| 真正的恢复动作学习 | **一般不足** | 连续失败→纠正→成功轨迹，记录可用动作mask |
| 障碍改变后重新实现 | **不保证有该分布** | 真实仿真障碍变式与验证过的成功替代动作 |
| 必要过程保持 | Draw和Chain适合 | 过程评估标签/配对；不能只看最终success |
| 新prompt单示范泛化 | 原官方split可支持 | 保持train/test不泄漏，报告具体泛化范围 |

**结论：现有资源足以开始复现和实现，不足以直接训练并证明两个完整目标。缺的是明确的中间监督、针对性的可替代路径分布和恢复经验，而不是必须重建一套大规模数据集。**

### E2.6 提供给执行AI的只读审计脚本

下面是NEW独立脚本，可以保存为用户批准审计目录下`inspect_dataset_files.py`。它只列目录、shape和少量统计，不声称完整语义检查；不修改源数据、不反复加载整段RGB。

```python
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def inspect_hdf5(path: Path) -> dict:
    import h5py
    result = {"path": str(path.resolve()), "kind": "hdf5", "arrays": {}, "attrs": {}}
    with h5py.File(path, "r") as f:
        result["attrs"] = {str(k): str(v)[:4096] for k,v in f.attrs.items()}
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                item = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
                if obj.ndim and obj.shape[0] and obj.dtype.kind in "biuf" and not ("rgb" in name or "image" in name):
                    sample = np.asarray(obj[:min(4, obj.shape[0])])
                    item["sample_all_finite"] = bool(np.isfinite(sample).all())
                    if name.endswith(("rewards", "dones")):
                        item["last_value"] = np.asarray(obj[-1]).tolist()
                        item["warning"] = "end marker is NOT proof of simulator success"
                result["arrays"][name] = item
        f.visititems(visit)
    return result


def inspect_zarr(path: Path) -> dict:
    import zarr
    root = zarr.open_group(str(path), mode="r")
    arrays = {}
    def visit(name, obj):
        if isinstance(obj, zarr.Array):
            arrays[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype), "chunks": list(obj.chunks)}
    root.visititems(visit)
    return {"path": str(path.resolve()), "kind": "zarr", "arrays": arrays}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refuse to overwrite existing report: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fp:
        for raw in args.paths:
            p = Path(raw)
            if not p.exists():
                raise FileNotFoundError(p)
            if p.suffix in {".h5", ".hdf5"}:
                record = inspect_hdf5(p)
            elif p.is_dir() and p.suffix == ".zarr":
                record = inspect_zarr(p)
            else:
                raise ValueError(f"Pass concrete HDF5 or unzipped Zarr paths, not guessed root: {p}")
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
```

必须在真实zarr2/h5py环境执行。该脚本未经本次仿真环境运行，仅按公开API编写；运行异常时保存错误并核对依赖，不伪造report。完整审计另需任务counts、hash、time mapping、replay图像与split；这些不能被一个shape脚本替代。

---

## E3. 时间对齐、观测泄漏与回放验收

### E3.1 为什么本实验必须先做

a′要解释action与观测转变，b′只能看已发生的效果。若数据把action后的观测与同索引action监督配在一起，网络可能提前看到自己要执行动作的结果。原基线能训练不代表这个时间契约适合新verifier。

### E3.2 逐个数据源确定时间契约

对Draw、原LIBERO、LIBERO-Gen及新增collector分别建立：

```text
obs[t] 是执行哪个action之前/之后？
action[t] 对应什么控制时间和目标？
states[t] 对应obs[t]还是obs[t-1]？
图像保存有无skip/cap/flip/resize？
```

Draw generator观察再step，源码相对直接。LIBERO `create_dataset.py`先step再appendobs，同时states/actions按valid_index且前5跳过；因此可能存在不同源路径的索引关系。**这是待回放验证的源码风险，不直接断言所有发布数据都错误。**

### E3.3 验证步骤

1. 每数据域随机选至少5任务×2demo，包含长短序列与不同原语；train内部选择，不先使用最终test调设计。
2. 保存raw索引0、1、5、6、中间、末端的actions/states/obs形状和图像。
3. 用原环境恢复对应state，`sim.forward`/观测更新沿用官方helper；渲染并与存档图像比较，同样做原垂直翻转和resize。
4. 从state[t]实际执行action[t]，分别比较渲染到存档obs[t]、obs[t+1]、obs[t-1]；记录哪一个匹配，而非只凭视觉印象。
5. 检查动作norm、controller delta/absolute、rot6d逆变换是否一致。恢复flattenedstate时也要恢复必要控制器状态；若无法达到一致，报告helper限制，不编造完美回放。
6. 构建明确`obs_source_index / action_source_index / history_end_index`。新history的最后一项必须真的已经发生。
7. 如需要统一移位，提交A04：列出各数据源、改法、对baseline公平性影响与新dataset版本hash。等待批准。

验收：能解释并重现至少抽查样本的pre/after关系；不能达到时，不生成effect标签和pastactionhistory正式训练。原生复现可独立保留，但不得将其错误因果条件成绩当新方案优势。

### E3.4 发布数据里的隐藏监督字段

Draw `labels/drawing_image`、`boundary_angle`、LIBERO `states`等仅用于离线对应/评估的权限需要明确。使用画板角度真值将图像canonicalize后训练标签属于额外特权帮助，不能声称仅从RGB学出视角不变。所有方法获得相同允许输入；标签生成用什么另外声明。

---

## E4. Split、checkpoint 和公平比较先固定

### E4.1 两条实验轨道，不混成绩

**R0：原论文/官方代码忠实复现。** 保持官方task views、normalizer、输入、checkpoint metric与训练budget，明确原BPP配置可能使用 `unseen_test_mean_score` 等test-side指标选checkpoint。R0只回答“能否忠实复现原基线”，不能据此声称严格TEST隔离。

**R1：CVPR正式比较。** 2026-10-05用户已固定以下协议：

[
\boxed{\text{训练完整跑完规定epoch，最终只使用最后一个EMA checkpoint}}
]

- Chain固定7 epochs；Combination固定13 epochs。
- **没有epoch selection。** validation loss、validation recovery、TEST/unseen success都不能选择epoch。
- native workspace最后一轮先把EMA权重copy到policy，再写 `checkpoints/latest.ckpt`；R1的唯一正式checkpoint就是这个final-epoch EMA文件。
- `checkpoint.topk.k=0`，训练期间不根据val/test生成“best epoch”。
- TEST task rollout从训练loop移出，在训练结束、checkpoint hash固定后单独执行。
- 对TS-BPP，VAL只允许对这个**已经固定的final model**拟合runtime score calibration；它不能决定checkpoint。如果final model的Locator/Verifier在VAL上没有可部署判别点，则结果必须明确为`not_deployable`，不能回退到0/0.5/1等默认阈值再跑TEST。
- BPP与TS-BPP均使用同一个fixed-final-EMA规则。新增recovery data、path variants也不能改变checkpoint选取规则。

实现入口已经在review branch中分开：
- `tools/train_bpp_formal.py` / `tools/train_ts_joint_fullscale.py`：完整训练，最后EMA，训练内不以rollout success选epoch；
- `tools/evaluate_bpp_final_ema.py` / `tools/evaluate_ts_final_ema.py`：固定final checkpoint之后的正式evaluation。

执行AI必须核对 `preparation.json`：
```text
checkpoint_policy = fixed_final_epoch_ema
epoch_selection_metric = null
test_used_for_epoch_selection = false
validation_recovery_used_for_epoch_selection = false
```
任何不满足这些字段的旧run不能混入R1主表。

### E4.2 split单位

- 同一原始示范派生的重渲染、成功路径变体、失败分支和纠正suffix必须同split。
- 同一任务的query与prompt可来自不同episode，但不允许UID相同；error-correction/recovery episode始终是**query-only**，禁止进入behavior prompt pool。
- 新增recovery/variant数据只能由TRAIN任务生成并进入TRAIN；VAL任务只用于模型质量/阈值诊断；official held-out TEST不进入teacher、gate训练、伪标签阈值选择或纠正采集。
- final TEST清单/causal contract应在训练前hash固定，但不在训练期读取结果。
- 所有可恢复性验证用独立执行脚本/指标；不得根据OURS结果挑成功case。
- LIBERO-Gen views可能同任务/同源trajectory跨目录引用，按task UID、source manifest和episode UID查重，不以路径不同就认为独立。

### E4.3 R1 validation的职责

R1保留固定TRAIN/VAL 20/5 normal-demo划分，另加的recovery TRAIN query不改变normal prompt pool。VAL职责只有：

1. 训练过程的loss/coverage健康检查；
2. final EMA固定后，对Locator/Verifier进行runtime calibration；
3. W标签质量、P-I诊断及机制指标；
4. 不参与epoch选择。

Recovery validation若后续采集，也只能评价fixed model的恢复判别/泛化；不能反向选择epoch。若需调超参数，必须在独立开发run中完成并冻结后重新开始正式R1 seeds。

### E4.4 不同泛化主张分开

- unseen prompt：任务已见，示范episode新。
- unseen configuration：同要求、新初始位置/角度。
- unseen combination/order：已知元素的新组合。
- unseen primitive：训练未见动作技能，本方案不承诺。
- recovery generalization：失败类型/幅度/对象或任务不同于TRAIN recovery collector，需要单独分层报告。

LIBERO-Gen总体success提升不能单独证明“关键/冗余分离”或“恢复”。这两个headline claim必须再由D3/D4对应的counterfactual和recovery实验直接支持。

---

## D0. 数据补充的总协议

采集/生成脚本均是NEW或需要hook的扩展，不是假设官方已经有我们的标签与扰动接口。

### D0.1 每个新episode必须保存

```text
source task / BDDL / execution_steps版本
source family_id（同一canonical任务/初始state的所有分支共享）
source episode_uid，parent_uid
collector/controller commit 与参数
seed：task、environment、sensor、intervention分别记录
obs_pre、action_command、action_effective、obs_post的时间关系
RGB(/批准depth)、proprio、实际动作、timestamps
sim states（只做回放/离线eval）
raw reward/done 与独立 predicate check结果
attempt_id、retry位置、reset位置、intervention metadata（不作在线输入）
valid_imitation_action、成功/失败/人工中断status
生成成功率：尝试总数、保留总数、失败总数、丢弃原因
```

仅有改过的动作而没有真实执行后的观测，不是合法数据增强。不能用旧图像搭配新路径。不能将行为结果是未知的样本标为失败。

### D0.2 数量默认与分阶段预算

先完成每种补充类型3–5任务×每任务10条的**collector验证**。这不是最终实验量，不训练出一个demo级模型后就称结论。

collector验证通过且获批后：

- Draw：从train任务抽200个，增加每任务2条成功pen-up实现；其中100任务各2条漏画/擦除后纠正，400+200条是首轮追加候选。
- LIBERO-Gen：从trainviews按原语/对象分层抽30个Combination、30个Chain任务。成功路径变式每任务5条；可恢复干预每任务至少5条有效纠正episode。首轮约600条新增成功/纠正样本，记录为同等给基线的追加数据。
- 正式学习曲线：新增数据0%、25%、50%、100%预算，同一parentfamily不拆分。

这些是资源规划默认，不是已收集数量或充分性定理。若某原语无法获得有效纠正，报告具体覆盖率，不自动将它移出最终测试；讨论是否限制当前研究范围或增加采集。

### D0.3 原语与任务分组

路径变化通常不改变task group；明确的抓法要求、绘图方向/顺序若在任务定义中有约束，不可在增广时删去。所有sidecar记录保留的任务要求，便于判定哪些prompt可交换。

不能对数据中每个动作因素预先写free标签作为在线输入。采集时的变式类型是离线控制与分析标签，不提供给主模型policy。

---

## D1. DrawAnything：成功实现变式与过程保留

### D1.1 直接复用的入口

`TN/scripts/draw/procedural_generate_drawings.py`。官方实际命令：

```bash
cd behavior_prompting/train_network/scripts/draw
python procedural_generate_drawings.py \
  -o /APPROVED_NEW_DRAW_DIR \
  --num-tasks 2000 --demos-per-task 10 --min-parts 1 --max-parts 6
```

生成器输出不能覆盖官方数据。以上完整规模是官方命令形态；本项目collector验证先用批准的小任务数，再生成计划集。

### D1.2 内部代码应怎样复用

源码已有控制点/随机图形部件、`convert_control_points_to_actions`、轨迹执行与Zarr存储路径；每demo会改变boardangle/speed并为pen-up段生成不同移动。复用这些逻辑，而不是重写一个不相同的Draw任务。

修改为新的wrapper/hook时，保留一份canonical任务描述：部件类别、控制点、连接关系、draw/penup标记、随机种子。记录内部`part_final_action_indices`到NEW sidecar，但不得把该字段伪装成官方数据已存在。

### D1.3 具体变式

固定目标图形与必要笔画顺序，仅在已定义pen-up interval改变路径中间控制点、速度和停顿。起终点仍接上相同笔画。所有变式实际调用env.step并记录新观测。

- 不在pen-down几何上随意平滑，然后宣称task不变。
- 不把方向/顺序本来是任务要求的图形混为同组。
- 选取两种pen-up路径时检查实际canvas无新增墨迹；只是更长/更短路径不是胜利证据。
- 初始位置与画板旋转改变后，使用真实渲染观测，不旋转图像却不旋转action。

### D1.4 验证

同task的最终绘制mask经原board对齐后误差应处于自然噪声范围；动作轨迹的pen-up差异确实存在。分别报告pen-down轨迹差异与pen-up差异，确保改变的主要是目标不要求的部分。

用于同query多prompt一致性实验时，query完全相同；只换示范pen-up变式。若不同输入导致不同合法mode，不用逐轨迹MSE强行说失败，评估最终图形与必要过程。

### D1.5 Draw过程标签两种口径

- W：从RGB中绘制痕迹增量与状态前后对应产生弱窗口，不读取labeldrawingimage到policy。
- P/O：读取generator部件边界、canonical弧长、每步drawing_image与boardangle用于标签/评估，必须批准并单列。

连续笔画没有明显pen-up，不得只用pen状态切成一个粗event后不再保存细线过程。可以把笔画内部canonicalprogress作为评估量，在线模型仍需视觉推断，不能输入GTphase。

---

## D2. DrawAnything：漏画/擦除与真实纠正轨迹

### D2.1 优先使用官方已经支持的canvas恢复

`DrawEnv.save_canvas_state()`保存canvas；`reset()`在保存状态存在时走`restore_canvas_state()`，恢复旧canvas、清last_drawn_position、把笔抬起，**保持agent位置**。这不是重新开始一个全新episode。[R01]

现有runner有保存/恢复时间配置。使用前读取实际字段并展开Hydra，不编造`task.erase_at`等上游不存在参数。NEW评测manifest将目标触发tick记录到真实执行事件，时间触发在12步actionchunk边界上可能有偏移，必须记actual_trigger_step。

### D2.2 两种干预分别报告

**Erase/rollback：**在正常绘图已产生部分痕迹后，恢复更早canvas。任务要求不变，已观察到的某些完成条件丢失，需要重新定位。原BPP也展示了此类扰动，不可宣称首次。

**Missed ink：**NEW env wrapper在限定时间窗口抑制实际绘制，但保留实际运动；记录commanded pen和effective ink分开，policy的本体字段应反映真实传感器设定。不能悄悄让pen_down观测假装真实接触而不说明干预模型。

Missed ink是新仿真故障模型，必须明确修改env.step哪个绘图路径、持续多少、如何恢复，不靠修改最终视频来模拟。

### D2.3 纠正数据怎样采

从实际干预后的canvas和cursor继续执行，不reset所有状态：

1. 保存canonical待完成笔画与当前canvas用于**离线collector**。
2. 抬笔到缺失笔画的入口；采用已有轨迹生成器生成可执行接近，而不是传送cursor。
3. 实际重画缺失部分，再继续后续笔画；每step重新渲染。
4. 稳定结束并计算真实最终图形指标。
5. 将故障期错误/无墨迹执行mask为非imitation目标；保留正常接近及纠正成功动作作为acttarget。效果监督可以使用故障窗口。
6. 每条原任务保存无干预对照、干预未纠正尝试、干预后纠正三个条件，UID关联同parent但同split。

collector可使用canonical目标/GTcanvas决定缺失笔画，这是采集专家，不是在线policy输入。必须对BPP与ours提供相同新增纠正数据。

### D2.4 禁止过强的恢复承诺

原Draw只能增加笔迹，错画的墨迹并不一定可通过重画消除。除非环境明确支持擦除器且研究已批准，否则“任意乱画后修复”为不可逆情况，不列为可恢复成功任务。报告不可恢复样本，不能悄悄丢掉。

### D2.5 评估触发

正式测试的干预位置按独立预登记manifest确定：可按实际笔画进度/触发条件的**评估特权监控**或固定时间，二者分开报告，不把该触发信息发给policy。

比较方法共享同一初始场景、prompt、干预参数与允许控制步数。若某方法还没到达触发状态，记录未触发，不用强制teleport让它符合条件；固定时间和条件触发测试各有意义，不能混统计。

---

## D3. LIBERO-Gen：成功路径变式

### D3.1 可复用代码

`TN/scripts/libero/generate_demonstrations.py`、其`generate_demonstrations_configs/generate_spec.yaml`及`TaskDemonstrationGenerator`。

源码已有：对象相对抓取位置、放置位置、中间waypoint、初始robot/object变化；可复用`move_and_grasp_object`、`move_and_place_grasped_object`、`move_from_to`、`set_down_object`、`release_object`等真实函数。[R03]

`complete_stage(from_stage,to_stage,...)`不是任何任务均支持的万能恢复器：部分非grasp/place操作分支不支持，不能靠猜名字调用。打开抽屉、turn stove、push等可能依赖已有teleop片段重放，失败状态下不一定可直接重放。

### D3.2 官方真实CLI与安全目录

```bash
cd behavior_prompting/train_network/scripts/libero
python generate_demonstrations.py --help
```

本次源中已存在的参数包括：`--suffix`、`--include-splits`、`--n-demos`、`--max-tasks-per-split`、`--keep-failures`、`--max-attempts`、`--bddl-files`、`--resolution`、`--start-demo-idx`、`--output-dir`、`--run-dir`、`--num-workers`、`--disable-multiprocessing`、`--status-only`。实际参数组合与各路径依赖先运行help及单task验证；不能把未支持的参数写成训练命令。

官方例子：

```bash
python generate_demonstrations.py --suffix staging \
  --include-splits libero_goal_chain_firststep_view \
  libero_goal_chain_secondstep_view \
  libero_goal_chain_selected_view \
  libero_goal_chain_selected_inverse_view
```

**这只是官方例子，不是训练采集清单。正式补训练数据时必须排除selected测试view。** 按E4批准的trainmanifest生成白名单，再执行；不要原封不动生成测试示范用于训练。

### D3.3 具体收集协议

对每个train任务选一组真实initstate；固定目标物体、目标关系、规定顺序。生成两类有效轨迹，例如左绕/右绕或不同中间高度。使用source支持的waypoint变化与object-relative grasp，不假设默认随机噪声自然覆盖完全不同路径。

若需要显式左右路线，新增collector配置/waypoint provider：

- 先记录参考坐标系（robotbase或相对起终点平面），再定义中间waypoint；
- 不把“全局x正/负”直接等同于相对左右；
- 两条路线均实际执行，在控制/碰撞限制内完成；
- 保存完整obs/actions/state，拒绝只有修改动作没有重渲染的样本；
- 验证末端与物体路径均符合设定，避免机械臂走右但物体穿障碍。

源码默认有中间位置变化量约0.05m、旋转变化约10度、pregrasp距离/goal变化等设置。它们只是原采样范围，不代表任务安全边界；新增更大路径模式需要单task可行性确认和用户预算批准。

### D3.4 成功检查

使用原LIBEROpredicate最终检查，并单独保存要求的顺序是否发生。BDDL仅finalpredicates不足以保证chain顺序；读取独立execution_steps/taskmetadata，离线验证顺序。[P1 E.2]

采集器脚本phase变成“place”不代表已抓住；脚本执行finish不代表物理effect成功。保留真实objectstate/contact/goalchecks用于离线审计，而不是把controller计数当真值。

### D3.5 转换注意

原`create_dataset.py`可转换观测，但需防：前5skip、post-actionobs、失败rewards/dones末步1、原abs/delta混淆。新增collector必须先写不可更改的status与时间sidecar，转换后用sourceindex映射，不根据转换结果反推标签。

原`link_generated_demonstrations.py`会链接/复制并清缓存。不要对officiallivepath调用；新数据走独立目录与新cachekey，读取完脚本并得到用户确认后再链接。

---

## D4. LIBERO-Gen：未完成—纠正—成功

### D4.1 科学目标与统一约束

Recovery数据不是一个新的task ID，也不向policy输入“现在失败了”。每条有效数据必须是：

[
\boxed{\text{真实失败/部分效果状态}\rightarrow\text{真实执行纠正动作}\rightarrow\text{最终native task成功}}
]

统一约束：

- 轨迹内部禁止reset、teleport、直接写sim state；
- simulator predicate/contact/state只用于离线collector审计与P/eval标签，不进入policy observation；
- attempt ID、retry trigger、source action index、intervention amplitude均不进入policy；
- failed/under-act动作不作为BC target；仅实际执行的correction suffix进入query-only imitation data；
- recovery episode不能作为prompt；
- BPP、BPP+aux与TS-BPP得到**完全相同**的recovery query数据与normal prompt pool；
- collector失败、效果未知或最终goal不稳定的episode保留审计，但不得注册为BC。

### D4.2 Chain主要原语的实际源码能力

已核对BPP `generate_demonstrations.py` 与Chain `task_metadata.yaml`。主要first requirement分为：

1. **Grasp X → Place X Y**：原生成器有当前状态可调用的 `move_and_grasp_object` / `move_and_place_grasped_object`；
2. **Open X**：原 `complete_stage` 不实现open；
3. **TurnOn X**：原 `complete_stage` 不实现turnon；
4. **Touch X → Place X Y**：对应push类任务，原 `complete_stage` 不实现touch，主要依赖已有successful action replay。

因此禁止虚构一个通用 `recover_open/recover_stove/recover_push` controller。2026-10-05已批准扩展到主要Chain primitives，采用两套真实执行协议。

### D4.3 Pick/place：missed grasp 与 transport drop

复用 `tools/collect_libero_recovery.py`：

**Missed grasp retry**
- 由同任务TRAIN canonical demo恢复初始状态；
- 用原grasp expert接近，在真实EEF上施加小水平偏置；
- 真正闭爪/抬升；
- contact、object motion、relative drift离线审计确认“EEF动了但物体未被稳定控制”；
- 不reset，从实际miss状态张开/重试；
- 原grasp/place专家完成后续任务；
- 最终稳定goal才可注册。

**Transport drop retry**
- 先确认stable grasp；
- 实际执行导致抓持丢失的控制过程；
- contact消失、object–EEF relative separation及goal未满足共同确认；
- 从真实drop状态重抓并完成place。

工程幅度（如1–3cm抓取偏移、0.2–0.5s局部干预）只是collector初始设置，不是失败定义。注入后仍成功则归入“未形成failure”，不能改标签。

### D4.4 Open / TurnOn / Push：under-act → replay retry

新增 `tools/collect_libero_chain_primitive_recovery.py`，协议ID：

`chain-primitive-underact-retry-v1`

设计依据：这些primitive没有经源码验证的任意失败状态scripted expert，但已有成功TRAIN action trace可重放。因此使用**连续真实执行的弱化交互 + 原trace重试**，不杜撰planner。

流程：

1. 选择exact task的一条verified TRAIN successful demo及其真实初始state。
2. 读取native `execution_steps`只用于collector规划：
   - `Open X` → open；
   - `TurnOn X` → turnon；
   - `Touch X, Place X Y` → push；
   - `Grasp, Place`明确交给D4.3，不走此协议。
3. 在独立audit环境沿原source states定位**first requirement第一次由false变true且之后保持true**的区间；这不是模型stage label。
4. 新建live env，从同一初始state开始连续执行；先真实replay source prefix。
5. 在first-effect前的固定source interaction window，将源动作的EEF motion维缩放（首版 `motion_scale=0.25`，gripper命令保留），逐step真实 `env.step`。只有native requirement在整个attempt结束后仍为false，才接受为under-act failure/partial-effect。
6. **不reset**，从这个真实状态重放未缩放source interaction window；可在固定小次数内重复。只有实际native requirement变true才接受retry。
7. 从实际观察到effect对应的source index以后继续原source suffix，避免重复已经重放过的source进展。
8. 最终额外真实control steps内native full task goal持续成立，才标 `primitive_underact_then_recovered`。
9. 未恢复、under-act反而直接成功、最终goal不稳定等全部保留manifest，但禁止进入BC。

这一协议验证的是**受控partial-effect failure后的恢复**，不是“任意机械故障均能恢复”。正式论文必须按failure family报告，不可扩大表述。

### D4.5 Postflight、注册和公平数据接入

每条collector输出必须通过对应CPU/read-only validator：

- pick/place：`tools/validate_libero_recovery_trial.py`
- Open/TurnOn/Push：`tools/validate_libero_chain_primitive_recovery.py`

validator至少重新检查：

- 连续20Hz真实时钟；
- T actions / T+1 observations；
- 无reset；
- under-act/retry动作与source action+scale provenance一致；
- failure时requirement确实未实现；
- retry后requirement确实实现；
- full native task goal稳定；
- manifest/event索引一致。

通过后：

1. `tools/register_libero_recovery_training.py` 发布 correction-only canonical HDF5；
2. row0 predecessor只用于R1 post-action对齐，不是BC target；
3. `tools/merge_causal_time_bundles.py` 合并normal与recovery causal contracts；
4. `tools/augment_selection_with_recovery.py` 生成hash-pinned recovery-augmented selection；
5. `implementation/tsbpp/recovery_selection.py`验证只有允许的数据字段发生变化；
6. **同一个augmented selection同时传给BPP和TS-BPP launcher。**

P-I物理标签源仍只覆盖原normal demos时，recovery query的P supervision必须保持unknown/mask=0；不能为了让match loss非零给它复制父episode标签。它仍通过真实correction action训练actor。

### D4.6 先做coverage audit，再决定采集规模

运行 `tools/audit_chain_recovery_primitive_coverage.py` 对实际Chain task metadata统计：

```text
open
turnon
push
pick_place
unsupported
```

任何 `unsupported` first-requirement模式必须列出来讨论，不能自动映射到最相近primitive。

正式大规模采集前，SSH agent先做**每类至少1个真实collector smoke**，再做每类3–5个task×若干seed的yield audit。报告：

- attempted trials；
- valid failure/partial-effect形成率；
- retry requirement realization率；
- stable final success率；
- final registered correction count；
- median/分位数 correction length；
- 失败原因分布。

只有collector yield和物理审计成立后才扩大数据量。不能为了达到预设样本数降低failure判据。

### D4.6.1 Correction-only registration 的实验解释

当前注册给BPP/TS-BPP共同训练的 recovery episode 是 correction-only query data。完整失败动作与 predicate/contact/state 保留在collector/postflight artifact，但不会作为普通BC序列送进actor。其科学含义是：

- **训练**：给两种方法相同的“从失败后真实状态如何纠正”的动作能力；
- **不声称**：这批数据已经直接教会 Effect Verifier 识别 failed attempt；
- **测试**：full TS-BPP 是否能凭 normal-demo 学到的 effect-grounded progress 在真实failure上正确re-anchor，是一个真正的泛化问题。

这是比把失败predicate直接喂给Verifier更严格的主实验。若结果表明Verifier对failure完全不泛化，可以把“完整连续failure history + BC mask”作为后续受控扩展，但必须同时实现公平BPP mask/control，且作为新实验协议单独批准，不能在主run中静默启用。
### D4.7 Recovery训练与评测必须拆成三层

最终至少报告：

1. **Re-localization**：干预后模型是否把progress重新指向仍未满足requirement；
2. **Correction competence**：给定正确requirement情况下，actor是否能从失败状态生成有效动作；
3. **End-to-end recovery success**：完整TS-BPP闭环是否最终获得native reward。

公平baseline：

- BPP normal data；
- BPP + same recovery queries；
- BPP + same recovery queries + ordinary effect/completion auxiliary control；
- TS-BPP w/o effect-grounded re-anchor；
- full TS-BPP。

只有full相对“BPP + same recovery data”仍提高，才能支持effect-grounded progress机制贡献；否则收益主要可能来自新增纠正BC数据。

### D4.8 不可恢复与失败处理

- 如果某primitive的source-action retry在真实partial state系统性失败，先报告：它说明现有BPP/LIBERO数据没有可复用的generic recovery expert。不得用sim state teleport把它修成成功。
- 可新增更强离线expert/controller只能在再次批准后实施，并且所有方法共享其数据。
- TEST failure的干预参数/seed必须预注册，TRAIN collector不得根据TEST表现回调。
- policy不能读取collector family或failure type；模型必须从RGB/proprio/history推断当前task progress。

---

## D5. 障碍场景：真正检验“左路被挡，换另一条路径”

### D5.1 为什么必须补充

已有LIBERO-Gen变式包含随机waypoint和init变化，不等于包含“同一任务原路径被新障碍阻断”的系统分布。只靠去掉prompt路径不能凭空学会避障。

### D5.2 新环境变式（NEW）

保留原目标谓词、对象身份、原语与必要顺序，只新增受控障碍配置。需要实际BDDL/XML/碰撞体进入仿真，不是在RGB图像上贴矩形。

1. 选物理上有两条可行路线的train任务与initstate。
2. 原场景有成功左路和右路collector；改变障碍使左路受阻、右路仍可行。
3. 离线专家验证替代路线可执行并完成任务；记录原路径的碰撞事实或可测代价差。
4. 重新渲染并保存新增训练轨迹，不复用原图像。
5. 正式test使用未训练的障碍位置/尺寸种子和固定prompt，保持可行性由独立专家确认。
6. 不把障碍位置真值传给policy；policy读取实际摄像头。遮挡看不见的情况单列，不要求不可能感知。

新的障碍asset与collisionlogic需记录源码diff、尺寸单位、坐标系和successcriteria，不自行更换机器人或动作控制器。

### D5.3 最重要的公平控制

所有方法获得相同新增成功/纠正数据、障碍观测、预算与低层安全限制。不允许ours在线接planner而BPP只采样动作。

不能把“右路也可走”的样本强制标签为必须右路；只要另一条合法路径成功且满足任务，也算正确。原路虽然非必要但仍安全可行时，继续用它不算over-imitation。

### D5.4 不支持时的处理

若选定LIBERO环境无法稳健添加collisionasset，先报告实际失败和替代任务选择请求。不能自动把障碍实验删掉，不能用静态图片假障碍证明真实避障，也不能任意扩展机器人工作台造成不同任务。

---

## E5. Learned W：Cross-Realization Progress Alignment 的训练与验收

### E5.1 研究问题

> **实验协议决策记录 — 2026-10-05：** 用户已批准把最终 W 改为 learned Cross-Realization Progress Alignment。此后正式 R1 的 weak-observation 主线必须使用 `W-CRPA`；旧“冻结CLIP描述子 → 离线DTW → 固定stage/effect sidecar”只保留为 `W-static` diagnostic/baseline。P-I/P-S 只作 privileged diagnostic/upper bound。执行 AI 不得因 W-CRPA 结果差而自行把 P target 混入正式 W。

2026-10-05起，最终 W 不再是“冻结CLIP描述子 → 离线DTW → 固定stage/effect sidecar”。旧路线保留为 `W-static` diagnostic/baseline；正式主线记为 `W-CRPA`。

W-CRPA 要回答：

> **同一 exact task 的多条成功 behavior demonstrations 中，哪些状态变化跨不同 realization 稳定存在？这些共享 progress evidence 能否在不读取 simulator predicate / GT stage 的情况下，监督当前定位与实际 effect 核验？**

它不是一个通用“视频进度百分比”模块。训练时 progress encoder 禁止读取 chunk absolute index、normalized episode time、task UID、stage ID 和 action tokens；否则最容易学到“越靠后越完成”的shortcut。

### E5.2 数据单元与采样

每个 TRAIN task 原有20条 normal successful demonstrations。对一个 actor query batch：

1. 选 `D_actor`：实际供actor条件化的一条成功 prompt；
2. 再选 `D_b`；若启用cycle，再选 `D_c`；
3. 三者必须：
   - exact task identity一致；
   - episode UID不同；
   - source_group/fingerprint独立；
   - 全部role=TRAIN；
   - 不含query episode；
   - 不是同一轨迹的复制/view；
4. actor query仍按原BPP task-balanced采样；额外 prompt只用于CRPA/`L_req/L_inv`，不增加policy推理输入。

Recovery correction episode始终是query-only，不进入这三个成功prompt池。它可以作为 `reference/current` 状态供CRPA progress projector产生soft locator/effect target。

如果一个task可用独立成功realization不足3：
- 两条时仍可做pair NCE/mass/terminal；
- cycle loss权重为0并记录coverage；
- 不复制一条demo冒充第三票。

### E5.3 必须实现的 anti-shortcut 接口测试

在任何真实大训练前，执行AI必须证明：

1. `progress_chunks` 不含action token；
2. 不含chunk ordinal / raw timestamp / normalized episode length；
3. 不含task UID、stage、predicate、reward/done；
4. 与正常 `chunks` 共用**同一次**视觉backbone输出，不额外编码RGB；检查每个prompt有效chunk数必须满足 `len(progress_chunks)==len(chunks)`，不得出现重复append或一条chunk产生两份progress row；
5. current query progress readout不读取训练source observation index；
6. CRPA target进入Locator/Verifier/boundary loss前detach；
7. P label consumer与W-CRPA consumer互斥，不能P为空时自动fallback；
8. TEST prompt/task不能进入CRPA pair/triplet sampler。

另做四个负控：

- **time-only probe**：只给时间/index不允许接入主模型；单独统计它作为cheap baseline能达到多少对应，防止OURS只是复现时间比例；
- **shuffled-order**：同demo chunk随机打乱后cycle/monotonic质量应明显恶化；
- **wrong-task equal-length**：长度接近但task不同，不得产生与same-task同等match mass；
- **constant-embedding synthetic**：不仅要求InfoNCE为高loss，还必须验证**总 CRPA anti-collapse 路径产生非零梯度**。当前实现使用 position-free state-content reconstruction anchor；如果 exact constant progress code 的梯度仍为0，则不得开训；
- **content-anchor leakage test**：anchor target只能由同一已编码 vision/proprio state content detach 得到，修改 action/time/index 不得改变 target；修改真实视觉/本体内容应改变 target。

### E5.3.1 Native state-token parity 与 boundary 语义回归

2026-10-05 静态审查发现并修正两个会让 W-CRPA 偏离方法定义的问题，SSH 实验前必须专门回归：

1. **Prompt/current token-space parity**：prompt CRPA state 必须逐值对应 native camera CLS + native lowdim projection；不能混入 4×4 region、TS modality/camera embedding 或结构专用 proprio MLP。Current horizon=2 只取最后真实帧；reference是一帧。
2. **Boundary = shared change，不是 shared matching**：pair-HMM 必须允许另一条 realization 在匹配端点之间有 drop；boundary target还必须乘两侧 state-content displacement。纯粹“连续可对齐但内容不变”的 synthetic sequence 应得到接近0的 boundary salience。

需要保存以下测试输出：

```text
prompt_progress_token_count_per_chunk
native_modalities_per_single_frame
max_abs_prompt_progress_vs_native_token_error
current_progress_uses_latest_frame_only
pair_HMM_transition_joint_posterior_error_vs_bruteforce
skipped_intermediate_chunk_transition_support
unchanged_sequence_boundary_salience
changed_aligned_sequence_boundary_salience
```

如果 prompt/current parity 不成立，或者 unchanged sequence 仍产生高 boundary target，禁止进入真实 W 训练。

### E5.4 SoftMonotoneAligner 数学验收

对小矩阵穷举所有合法 match/drop monotone paths，与forward-backward实现比较：

- log partition；
- 每个match edge posterior；
- left/right drop posterior；
- 对每个left/right item验证 match-mass + drop = 1；
- 极端high similarity、all-drop、不同长度、单元素、重复相似状态；
- dual-softmax与raw_cosine负控：无辨别内容时default不能被fixed drop penalty强迫match。

Cycle另外做显式 DROP 状态验收。构造“A→B全drop、B→C identity、A→C identity”的合成例，cycle必须判不一致；不能把tiny match posterior行归一化后错误得到perfect cycle。三方向composition都要测。

要求DP内部使用fp32 reference几何；即使BPP主训练为bf16，也不能让长序列log-partition在bf16累积。float64 brute-force只作为tiny matrix测试oracle，production输出不要求float64。

检查复杂度实际由1Hz prompt chunk数决定，而不是20Hz raw frame数。不得把所有raw frames送入O(T²) aligner。

### E5.5 真实数据质量审计：不把P参照偷回W训练

在TRAIN/VAL内部预先固定至少30个Chain任务，按first-requirement primitive分层：

```text
pick/place
open
turnon
push
multi-step continuation
```

其中P-I/P-S、物理predicate和人工审阅只做**独立reference evaluation**，不进入W-CRPA target。

对每个task至少抽3条独立成功demo，报告：

**Progress alignment**
- pairwise match mass；
- progress embedding collapse指标（pairwise cosine分布、effective rank/方差）；
- content-anchor cosine reconstruction error；它只用于collapse诊断，不作为“学到关键语义”的证据；
- row/column entropy；
- cycle/transitivity error；
- terminal retrieval；
- dropped fraction；
- same-task vs wrong-task separation；
- 与raw normalized-time alignment baseline比较；
- 与旧W-static frozen-CLIP matcher比较。

**Boundary**
- CRPA shared-transition soft target对独立物理event window的包含率、峰值偏差；
- realization-specific大运动是否被误报为task boundary；
- 完成事件靠近末端时是否仍可产生非零支持。

**Locator**
- CRPA-derived `bar p_t` 对独立P state support的准确率/soft NLL；
- entropy/coverage；
- 同一物理condition下多个latent state时单独报告歧义，不强行判错一个固定stage。

**Effect**
- W crossing target对P effect reference的ROC-AUC / PR-AUC / Brier；
- failed attempt、successful retry、normal no-change分别分层；
- 不能只报告正例召回；
- 不用TEST closed-loop success调temperature/drop cost。

这些reference metric只用于判断W是否有科学可行性、选择预登记的开发超参；正式训练target仍是W本身。

### E5.6 W-static / W-CRPA / P 的角色必须分开

至少保留三条：

| 轨道 | target来源 | 目的 | 可作为最终方法？ |
|---|---|---|---|
| W-static | frozen generic vision +离线monotone matcher | 旧弱监督baseline/失败分析 | 否 |
| W-CRPA | learned cross-realization progress posterior | 最终主线 | **是** |
| P-I/P-S | simulator predicate/physical state | privileged diagnostic / upper bound | 否，除非论文明确改成privileged方法 |

如果W-CRPA不如P，说明weak progress仍是瓶颈，不允许把P悄悄混进去把结果补高。

### E5.7 Requirement–realization separation 的直接实验

仅看alignment loss下降不能证明“关键/冗余分离”。需要 same-query prompt swap：

1. 固定query observation/history和diffusion noise；
2. 两条same exact-task successful prompts具有可测的EEF/path差异；
3. 比较BPP、BPP+same recovery data、TS-BPP w/o CRPA、full TS-BPP；
4. 测：
   - action prediction sensitivity；
   - `s/g` cross-realization consistency；
   - selector retained-token overlap；
   - native task success；
   - 对真正task-defining对象/效果/顺序的保持；
5. wrong-task或必要过程不同的prompt swap作为反例：模型不应被L_inv拉成相同。

关键结论必须是：

\[
\text{对可替换 realization 更不敏感}
\quad\text{同时}\quad
\text{对真正 requirement 差异仍敏感}.
\]

单独“attention更像”或“gate更稀疏”不够。

### E5.8 Recovery如何进入W-CRPA训练

Recovery collector的sim predicate仍只做数据合法性审计。训练时：

- actor BC target = correction-only真实动作；
- current/reference RGB+proprio/history进入CRPA/Locator/Verifier；
- failed attempt后若progress posterior没有跨过当前transition，形成soft effect negative；
- correction后posterior跨越当前transition，形成soft positive；
- 不输入failure family、retry marker、source-action index。

这样recovery数据同时提供：
1. actor从失败状态执行纠正的能力；
2. “动作发生但effect没发生”的关键反事实。

必须与 `BPP + same recovery query BC` 对比，才能把收益归因到effect-grounded progress，而不是新增数据。

### E5.9 计算预算与训练速度

CRPA不允许把训练重新放大到十天级：

- RGB backbone每个真实frame一次；
- progress分支复用已编码prompt/current tokens；
- actor仍以BPP-style单query计算一次diffusion loss；
- pair/triplet prompt可共享视觉编码并batch；
- soft monotone DP工作在1Hz chunk embedding上；
- recovery/query history保持sparse reference+current视觉，长历史优先低维action/proprio摘要。

正式开训前在同一硬件、同batch做至少50个真实optimizer steps profile。用户的资源上限是：**完整TS-BPP训练时间原则上不超过同设置BPP的3倍**。超过时先排查重复backbone、逐样本Transformer、Python循环、DDP同步和prompt重复编码；禁止通过删CRPA/Verifier/Locator、缩短epoch或减少数据伪装满足预算。

### E5.10 Go / No-Go

进入完整R1 W训练前至少满足：

```text
[ ] CRPA数学单测通过
[ ] anti-time/anti-UID泄漏测试通过
[ ] same-task三demo真实forward/backward有非零L_prog梯度
[ ] exact constant progress embedding在完整L_prog下有非零反塌缩梯度
[ ] progress_chunks数量与真实prompt chunks一一对应，无重复append/重复视觉前向
[ ] content anchor不读取action/time/index/GT字段
[ ] final W不读取P字段
[ ] 30-task reference audit完成，按primitive分层
[ ] same-task alignment优于wrong-task和time-only shortcut
[ ] boundary/locator/effect均有非零有效coverage
[ ] 单步训练速度在可接受预算内
```

不要求这些reference指标“完美”才开训，但如果一个核心primitive的W target基本无辨别力，必须先报告而不是用大训练掩盖。


### E5.10.1 Pair / triplet manifest contract

正式 W-CRPA pair manifest 默认 `pairs_per_prompt=2`，因为 cycle/transitivity 需要 primary + 两条不同 source-group 的成功 realization。生成器必须同时报告：

- 每个 primary 的 independent candidate 数；
- `triplet_capable_prompt_count`；
- `triplet_capable_task_count`；
- TRAIN / VAL 分别覆盖。

正式 launcher 拒绝 `pairs_per_prompt<2` 或完全没有 triplet-capable source 的 manifest。个别 primary 因真实重复来源只能做 pair-CRPA时可以保留，但 SSH audit 必须报告 pair-only / triplet 的实际 batch 比例；不能把少数 triplet 存在写成全数据均有三条独立实现。
### E5.11 SSH 执行顺序（W-CRPA 首次真实验证）

当代码同步到服务器后，**不要直接启动7-epoch全量训练**。严格按下面顺序执行，任何一步失败先回传原始artifact，不自行换方法：

1. **CPU unit contracts**
   - `test_prompt_tokenizer.py`：重点看 progress_chunks 数量、action/time independence；
   - `test_progress_alignment.py`：pair-HMM brute-force posterior、cycle、boundary interval、content-anchor gradient；
   - prompt-pair / canonical batch / W-P isolation相关测试。
2. **one-task real prompt triplet forward**
   - 从TRAIN exact task取3条独立成功demo；
   - 打印 UID、source fingerprint、chunk数、progress shape；
   - 核对 prompt progress token 与同帧 native BPP state token 的数值/shape parity，current progress只读最新帧；
   - 验证 `len(progress_chunks)==len(chunks)`；
   - 保存 match/drop posterior、entropy、L_prog各子项，不做优化。
3. **one logical optimizer update**
   - W-CRPA模式；
   - action query固定1次；
   - 检查 progress encoder、content decoder、selector、boundary、locator、verifier、actor 的梯度归属；
   - P/static sidecar必须拒绝进入 W。
4. **20–100 step tiny overfit / health run**
   - 只用于确认loss、coverage、score分布、没有NaN/全drop/全constant；
   - 不能以“loss下降”宣布方法成立。
5. **30-task W reference audit**
   - 按 E5.5 分primitive；
   - P/人工/物理真值只用于独立评价，不反馈训练target；
   - 与time-only、wrong-task、W-static对照。
6. **真实 step-time profile**
   - 同卡数、batch、混合精度；
   - TS每optimizer step和BPP相比目标约1.5–2.5×，硬上限3×；
   - 若>3×，先查重复视觉、prompt三次独立小batch、pair-HMM Python循环、同步/通信；不删模块。
7. **collector smoke**
   - pick/place、Open、TurnOn、Push各至少1条；
   - 通过对应postflight再注册correction query。
8. **fair recovery-data mini control**
   - BPP + same recovery queries 与 TS-BPP + same recovery queries先各小规模验证data plumbing；
   - recovery episode不得进入prompt pool。
9. 以上全部通过后，才准备正式 **Chain 7 epochs / final-EMA** R1 seed0；seed0没有实现错误后再扩3 seeds。Combination 13 epochs在Chain方法链稳定后执行。

任何执行输出都要保存 commit、config SHA、selection/pair/recovery manifest SHA、checkpoint SHA、GPU/driver、真实命令和退出码。

---

## E6. 原生 BPP 基线：真实命令与复现要求

### E6.1 原生 Draw 训练

在仓库根下进入`behavior_prompting/train_network`。以下来自官方docs；路径占位须实际替换：

```bash
cd behavior_prompting/train_network
accelerate launch --gpu_ids 0,1,2,3 --num_processes=4 train.py \
  --config-name=draw_policy_dunetp \
  task.dataset.dataset_path=datasets/draw/procedural_2000_10.zarr \
  task.dataset.num_training_demos_per_task=5 \
  task.eval_dataset_path=datasets/draw/eval_handmade.zarr \
  exp_name=bpp_native_seed0 \
  group_tag=tsbpp_audit_native \
  training.seed=0
```

原参数：batch200（每进程）、40epochs、baseLR2.5e-5、visualscale.1、EMA、bf16、clip1.5、rollout/val每5epochs；具体最终resolvedconfig为准。4卡实际LR在workspace中缩放。GPU数量改变时，不擅自认为结果可直接对比；先记录effectivebatch和LR规则。

原checkpoint评估：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config-name=draw_policy_dunetp \
  +rollout=draw \
  rollout.checkpoint_path=/ACTUAL_CHECKPOINT_PATH.ckpt \
  task.dataset.dataset_path=datasets/draw/procedural_2000_10.zarr \
  task.dataset.num_training_demos_per_task=5 \
  task.eval_dataset_path=datasets/draw/eval_handmade.zarr
```

官方提醒：rollout配置来自命令行，不自动完整读取checkpointconfig。增加过的任何参数必须保留，否则可能加载成功但行为不等价。

### E6.2 原生 LIBERO-Gen 训练

```bash
cd behavior_prompting/train_network
env MUJOCO_GL=egl accelerate launch --gpu_ids 0,1,2,3 --num_processes=4 train.py \
  --config-name=libero_policy_dunetp \
  task=liberogen_spatial_combination \
  +modifiers=libero/liberogen_spatial_combination \
  exp_name=bpp_comb_native_seed0 \
  group_tag=tsbpp_audit_native \
  training.seed=0
```

```bash
env MUJOCO_GL=egl accelerate launch --gpu_ids 0,1,2,3 --num_processes=4 train.py \
  --config-name=libero_policy_dunetp \
  task=liberogen_goal_chain \
  +modifiers=libero/liberogen_goal_chain \
  exp_name=bpp_chain_native_seed0 \
  group_tag=tsbpp_audit_native \
  training.seed=0
```

源配置：batch100、baseLR5e-5、EMA、bf16、clip0.3；Combination modifier13epochs/每3epoch评估，Chain7epochs/每epoch评估。不要用论文训练小时数代替真实步数。

源experiment清单：

```text
TN/experiments/libero/liberogen_spatial_combination.sh
TN/experiments/libero/liberogen_goal_chain.sh
TN/experiments/libero/liberogen_goal_chain_no_secondstep_ablation.sh
TN/experiments/draw_sim/baselines_and_ablations.sh
```

原批量启动真实入口：

```bash
python launch_many_experiments.py \
  --runs-files experiments/libero/liberogen_goal_chain.sh \
  --gpus 0,1,2,3 --seeds 0,1,2
```

先读shell会运行多少模型，避免未授权大规模启动。不是所有列出的baseline都必须在预检查阶段全跑。

LIBERO独立evaluation的准确rollout config组先通过本地`config/rollout`与官方example确认；未确认时不要编造`+rollout=liberogen`。训练内原runner是确定入口，新评估脚本必须复用同runner。

### E6.3 checkpoint与复现验收

先加载官方checkpoint跑抽样rollout，确认obs/normalizer/旋转/环境输出；再训练seed0观察收敛，最后正式3seed。官方结果含不同数据规模、配置/val设置；只有口径一致才做复现差距判断。

保持各seed完整metrics和视频。BPP原生也可能在某些失败上恢复，不能只挑它失败的视频当理论依据。

若原生明显异常：先排查安装、数据版本、图像flip、actionnorm、controller delta/absolute、checkpointconfig、success计算、代码commit，而不是直接训练ours以“超过坏baseline”。

---

## E7. 新方法实现验收与训练启动规范

### E7.1 当前仓库已经存在什么，什么仍需 SSH 验证

截至 review branch review/effect-progress-contract-20261005，TS-BPP 不再只是文档中的计划目录。当前 GitHub 已存在：

- implementation/tsbpp/prompt_tokenizer.py
- implementation/tsbpp/selection.py
- implementation/tsbpp/prompt_structure.py
- implementation/tsbpp/progress_alignment.py
- implementation/tsbpp/evidence.py
- implementation/tsbpp/belief.py
- implementation/tsbpp/stage_lookup.py
- implementation/tsbpp/structured_obs_encoder.py
- implementation/tsbpp/structured_training.py
- implementation/tsbpp/canonical_joint_batch.py
- implementation/tsbpp/prompt_pair_supervision.py
- implementation/tsbpp/structured_runtime.py
- implementation/tsbpp/libero_joint_runner.py
- recovery collectors / validators / registration tools
- fixed-final EMA BPP/TS-BPP launch/evaluation tools。

这表示方法已有实际实现骨架和大量契约代码，但不等于服务器已验证运行。执行AI接手后的第一任务是从该 branch/commit 同步后做真实 import、unit test、单batch forward/backward、LIBERO smoke 和运行时 profile；发现接口不一致先按源码修 bug，不把“GitHub文件存在”写成“实验已通过”。

特别检查当前 CRPA 链路：PromptTokens.progress_chunks → ProgressStateEncoder → SoftMonotoneAligner → W targets → JointStructuredDiffusionPolicy。任何一处只是文档接口、没有真实 tensor 路径，都必须标为 blocker。


### E7.2 新配置必须如何继承

新Draw继承原`draw_policy_dunetp`的任务、normalizer、视觉主干、U-Net和scheduler，仅替换model.obs_encoder/新policy与增加tsbpp配置。LIBERO同理。

配置schema至少包含：

```yaml
# NEW-SPEC，仅说明必须实现的配置字段
# 不可直接传给原BPP，因为原schema尚未有这些键
tsbpp:
  source_lock: audit/source_lock.json
  sidecar_manifest: data/sidecars/manifest.jsonl
  label_mode: weak_observation
  structure:
    embed_dim: 768
    action_subtokens: per_step
    spatial_grid: [4, 4]
    local_layers: 2
    alternating_pairs: 3
    heads: 8
    ffn_dim: 3072
    transition_tokens: 8
  selection:
    mode: hard_concrete
    temperature: 0.6666667
    gamma: -0.1
    zeta: 1.1
  progress:
    mode: learned_cross_realization
    embedding_dim: 256
    alignment: soft_monotone_pair_hmm
    pair_temperature: 0.1
    drop_score: -1.0
    min_match_mass: 0.4
    cycle_requires_realizations: 3
    forbid_chunk_index: true
    forbid_source_time: true
    forbid_action_tokens: true
  evidence:
    visual_history: sparse_reference_current
    native_current_horizon: 2
    lowdim_history_samples: 8
    max_window_seconds: 2.0
    temporal_layers: 2
    output_tokens: 4
  belief:
    stage_bias_lambda: 1.0
    eps: 0.000001
    confirmation_calls: 2
    stop_gradient_actor_prior: true
  loss:
    progress: 0.1
    match: 0.1
    boundary: 0.1
    locator: 0.1
    selection: 0.001
    invariance: 0.05
    requirement_consistency: 0.05
```

所有值按M文档DEFAULT，用户确认后用于首轮；不是最优声称。动作horizon、execsteps、全局conditiondim不在这里随意改变。

### E7.3 训练前必过

- M16所有关键unit tests，尤其mask、nativeconditiondim、时间因果、label隔离、每env独立belief。
- full model单batchforward/backward，所有相关loss有梯度，无stub。
- 8–16个episode小样本fit，验证监督和实现，不用这个成绩当泛化。
- memoryprofile：prompt最长和querybatch最大配置，报告峰值显存和吞吐；不能截断prompt末任务。
- saved/loadedcheckpoint固定输入确定性对齐；EMA所有modules一致。
- 确认训练forward读取的是predicted S/b，不是oracle stage。

### E7.4 原生基础设施的复用注意

原task-batch workspace为一条prompt配整批query；新增训练仍利用prompt去重，不对每个query重新编码同一长prompt。需要多个prompt做pair时分别前向并缓存当前图，不误复用旧模型缓存。

原policy禁止`valid_mask`和obs`past_action`；新增policy明确消费`tsbpp.action_valid`和专用history，不能只删assert而不修改损失/观测过滤。

DDP因某batch缺少match标签可能unusedparams：使用明确masked零和梯度规则/正确DDP设置，并报告有效样本比例，不为了避免DDP报错自动给假标签。

### E7.5 当前正式 launcher 与使用边界

当前项目不应再编造 draw_policy_tsbpp.yaml 或假设原 train.py 自动认识所有 TS 字段。LIBERO 主线使用当前仓库已经实现的封装 launcher，并先以 --help / prepare-only 方式核对参数：

    python tools/train_bpp_formal.py --help
    python tools/train_ts_joint_fullscale.py --help
    python tools/evaluate_bpp_final_ema.py --help
    python tools/evaluate_ts_final_ema.py --help

W-CRPA 正式 run 必须满足：

- supervision_mode = weak_progress；
- privileged label provider 为空；
- progress alignment config 明确写入 resolved config；
- pair/triple prompt provider 已 hash-pinned；
- sparse reference/current visual protocol开启；
- full native epoch count；
- checkpoint.topk.k = 0；
- training rollout selection关闭；
- final evaluator只读取最终 EMA checkpoint。

P-I fullscale launcher可继续作为 privileged diagnostic，但 experiment name、preparation receipt和论文表格必须明确 P，不能把其结果填入 W 主表。

实际 SSH 命令只有在参数、数据路径、SHA 和GPU编号由执行AI从服务器真实文件解析后才写入run receipt；本文不硬编码不存在的绝对路径。


---

## E8. 完整实验矩阵与执行顺序

每个实验都保存：研究假设、数据manifest、config、实际运行命令、sourcecommit、seed、checkpoint选择规则、walltime、失败/停止原因、metrics、视频与是否使用privilegedlabel。正式测试前固定protocol，结果不理想先按E12检查。

### X0｜原生复现与数据契约

**问题：**当前环境和数据能否正确运行BPP？

**数据/训练：**E1–E3审计，E6原命令。先官方checkpoint，再seed0，再完整3seed。

**验证：**模态/维数/时间索引、normalizer、原生metrics和论文量级。只把显著偏差定位为需排查，不随意给一个“必须精确相等”的不合理标准。

**完成条件：**源版本、数据、输出与指标可复现，视频任务行为合理，日志没有泄漏/异常；baseline异常不得进入主方法成绩比较。

### X1｜W-CRPA progress 学习与辅助目标是否成立

**问题：**learned cross-realization progress 是否真正依赖观测状态，而不是时间/index shortcut？它产生的 boundary / locator / effect soft target 是否有辨别力？

**数据：**E5固定的TRAIN/VAL task集合；same-task独立成功prompt pair/triple。P-I/P-S与物理predicate仅作独立reference evaluation，不进入W loss。

**训练：**先真实单batch，再短程W-CRPA联合训练。actor仍是single-query；CRPA与structure共用prompt视觉。允许单独冻结actor做debug forward，但不能把debug模型称完整方法。

**指标：**
- match/drop mass、entropy、cycle error、terminal retrieval；
- same-task vs wrong-task separation；
- time-only / normalized-index baseline；
- W-static frozen descriptor baseline；
- CRPA boundary对P event interval的reference误差；
- W locator target对P condition support的soft NLL/coverage；
- W effect target在failed/retry/no-change上的AUROC、AUPRC、Brier；
- L_prog、L_req、boundary/locator/verifier真实梯度覆盖。

**失败标准：**若 time-only 与CRPA等价、wrong-task同样高match、constant embedding不受惩罚、或核心primitive的effect target近似常量，则W方法当前不成立；不能通过改completion threshold或混入P标签宣布通过。

**P对照：**P显著优于W说明weak progress仍是主要瓶颈；P也失败则优先查结构、梯度、时间和effect encoder。


### X2｜a′：结构选择究竟是否有用

**问题：**Chunk/Global＋选择是否比相同容量的普通prompt编码更能保留任务、弱化无关路径？

**对照：**BPP；BPP＋同预算更大encoder；交替attention但gate全开；选择但无globalcontext；完整a′。b使用相同普通lookup暂不做效果偏置，这是有标签的**组件消融**，不是完整方法。

**数据：**原成功数据＋D1/D3批准的成功变式，各方法相同。

**训练：**同actionsupervision和匹配数据；参数量/训练compute报告。精细轨迹task不能人为降低难度。

**验证：**固定query、替换同任务prompt实现，目标/过程保持；必要对象/终点变化导致正确响应；gate遮蔽与反事实替换、所选token比例、真实closedloop。

**成功：**无关路径变化下稳定性提升，且正常成功与Draw必要笔画不退化；不能只报告稀疏率高。

**隐藏检查：**固定门控模式替换被删除内容，检查payload旁路；替换被保留目标证据应影响任务选择。gate图本身不证明因果。

### X3｜b′：定位与核验的区别及作用

**问题：**是否能分清相似动作的不同效果，并正确回到当前待完成提示？

**对照：**普通cross-attn；StateLocator-only；EffectVerifier仅auxloss但不更新belief；完整effect→belief→bias；独立控制g和核验g。

**数据：**成功＋D2/D4重试纠正；所有对照相同。固定同一实际窗口分别配兼容与不兼容prompt。

**训练：**共同网络容量、历史窗口、输入。定位只按当前prompt节点监督，不用真实索引前向作弊。

**验证：**状态定位、错误推进/漏推进、检测延迟、重复证据连跳、掉落/擦除后re-grounding、unknown校准。

**成功：**不是仅通过长时间不推进降低错误率；需同时正确推进及时、终任务完成率不降。

### X4｜完整方法：正常原生benchmark

**问题：**完整结构与核验是否损伤BPP本来擅长的任务？

**数据：**R1固定train/val/test；原任务和正常初始分布，不加测试扰动。

**训练：**BPP＋相同新增数据/历史作为主baseline，完整TS-BPP，3seed正式起步。不得ours用不同heldoutprompt挑checkpoint。

**验证：**LIBERO-Gen两suite任务成功、Draw原生距离与额外过程指标、延迟/显存。

**内部非劣门槛候选：**LIBERO成功率差的95%区间下界不低于−3个百分点；Draw平均error相对不高于baseline5%（同时分任务检查）。门槛需预登记；未达先诊断，不能换metric。

### X5｜不同prompt路径、相同当前场景

**问题：**模型是否被示范非必要路径错误驱动？

**数据：**同task不同successpath的promptbank；query场景seed固定，初始观测一致。

**训练：**同D1/D3数据给全部方法，测试prompt与parent独立。

**评测：**一个query场景配2–3种示范路径；固定diffusionseed做条件反事实，再额外多seed测合法multimodality。测任务保持、目标选择、必要过程及轨迹合法性，不要求每次动作完全相同。

**成功：**任务行为对无关prompt变化稳定，但对目标/必要过程变化仍敏感；不能通过忽略所有prompt信息取巧。

### X6｜真实障碍下的替代实现

**问题：**原示范路径受阻时，是否根据当前场景生成另一条有效路径？

**数据：**D5训练变式与独立test障碍manifest。必须有独立可行替代方案证据。

**对照：**相同感知/训练数据的BPP；普通largerencoder；完整TS-BPP。所有在线不加专属planner。

**评测：**goal success、碰撞/非法接触、路径长度与完成时间（在成功条件下另报）、任务过程保持；可行性错误/不可见障碍分别统计。

**内部强信号候选：**相对最强公平baseline成功率提高≥10个百分点、配对CI为正，正常X4不显著下降。不是承诺这个差距会出现，也不是研究价值唯一标准。

### X7｜失败后重定位＋真实恢复

**问题：**识别未完成是否实际带来正确纠正和最终成功？

**条件：**missedgrasp、短偏移、Draw canvas rollback/missedink；drop等只在可恢复协议与数据批准后加入。

**数据：**相同D2/D4给所有方法；测试干预强度/随机种子heldout。触发规则全方法一致。

**评测分开：**(a)注入后还没成功时是否误推进；(b)何时重新定位；(c)是否实际生成正确纠正；(d)固定预算下最终恢复成功。

**必须有三类分母：**所有计划trial、实际成功触发trial、独立确认可恢复trial。不能只报告最后一个高分。

**内部强信号候选：**恢复成功率+10pp、错误推进率相对下降≥25%、核验延迟不明显恶化；统一CI和预算。若只核验准但不会动作，说明控制经验/闭环使用不足，不可写“恢复已解决”。

### X8｜必要过程不被误删

**问题：**选证据是否把需要的细粒度动作一并丢掉？

**任务：**Draw unseen复杂图形、连接笔画/曲线；LIBEROChain明确规定顺序且相同最终predicate可能不足的任务。

**训练：**原完整复杂度分布；不得只训练简单图形回避容量。

**评测：**原距离、笔画覆盖/额外墨迹、过程顺序、requiredinteraction的漏执行；最终goal成功与过程完成分开。

**成功：**在自由移动更灵活的同时，pen-down形状与已要求顺序仍保留；如果终点对但过程错，不算完整任务成功。

### X9｜泛化与数据效率

**问题：**训练共享模型能否仅凭一条新示范泛化，不靠任务ID分类？

**split：**unseenprompt、newconfiguration、unseencombination/order分别报告。不要把训练未见任务的episode切分叫unseenprimitive。

**曲线：**新增纠正数据0/25/50/100%；原示范数量5 vs发布10作为公平数据量对照；训练taskdiversity变化只作正式ablation并固定总步数/样本预算。

**指标：**success/error、核验/定位泛化gap，计算与采集成本。

### X10｜完整消融和机制对照

至少包括：

1. 原BPP；
2. BPP＋同历史/输入＋同纠正数据；
3. 上述BPP＋普通prompt-conditioned完成头；
4. 仅交替attention（不selection、不结构核验）；
5. 全开gate结构编码；
6. selected结构但无effect-stagebias；
7. 无定位、仅完成头；
8. 共享g vs分别控制/核验g；
9. 无L_inv；
10. 4/8/更高g容量与视觉token预算；
11. W-CRPA vs W-static frozen matcher vs获批P标签、O定位上界（明确诊断）；
12. CRPA去掉cycle / 去掉mass / 允许time-index shortcut 的负控；
13. 关闭特定prompt模态的机制检查，不能全部当完整方法。

每个消融都说明是否改变参数量/compute。Ablation在validation确定后只评固定测试一次；不能根据test选择“最漂亮的消融结论”。

---

## E9. 指标、统计、checkpoint 与结论判定

### E9.1 必须保留原指标

**Draw原生距离：**`utils/draw_util.py::compute_draw_distance_points`使用双向最近邻欧氏距离的均值之和：
\[
D(A,B)=\frac1{|A|}\sum_{a\in A}\min_{b\in B}\|a-b\|_2
+\frac1{|B|}\sum_{b\in B}\min_{a\in A}\|b-a\|_2.
\]

它不是平方距离，不是两项再除2；原`center=False`，空mask返回inf。`DrawEnv.compute_reward`先按boardangle对齐canvas，再取负distance。必须直接复用这个函数和原图像约定，不以常见Chamfer库替换造成不同尺度。[R01,R02]

原runner包含vectorwrapper的reward聚合和静止早停。R0按原聚合记录；R1另外记录finalerror、besterror和post-interventionerror，并明确哪一个是主指标。若使用besterror，擦除前已经很好可能掩盖恢复失败，因此恢复实验必须单独看干预后的固定预算结果。

**LIBERO：**沿用真实任务predicate success，另外用独立过程日志评估规定顺序。finalpredicate成功但必要顺序错，不能当“过程也完成”。

### E9.2 本方法专项指标

| 指标 | 定义与注意事项 |
|---|---|
| Valid task success | 原任务成功且规定过程/对象要求正确；另外报告nativegoal-only成功 |
| False advancement | 有独立证据表明当前交互未完成时，模型切到下一交互的比例；同一episode重复帧不当独立统计 |
| Missed advancement | 完成后超出允许观测延迟仍未推进；不能用一味不前进换低False advancement |
| Completion latency | 独立完成时刻到模型确认的时间；报告median/P90及不可观测窗口 |
| Recovery success | 在固定动作步数/尝试预算内，从实际干预后的状态完成任务 |
| Re-grounding latency | 干预后到正确待完成阶段恢复稳定的时长 |
| Unknown coverage | 被拒判/暂停的比例；同时报告已判窗口的准确率，不通过全拒判取得高准确率 |
| Realization sensitivity | 同query不同合法prompt realization造成的任务目标/过程变化与success波动 |
| Token retention | 实際保留token数、分模态比例、随复杂度变化；不是因果解释准确率 |
| Throughput | prompt编码一次时间、每次b′时间、每个diffusion动作块延迟、总controlrate、峰值显存 |
| W progress quality | CRPA same-vs-wrong task separation、match/drop mass、cycle error、boundary/locator/effect reference quality与coverage |

### E9.3 Drawing 的附加指标

原Chamfer可能对覆盖大部分区域的错误图形仍给中等分数，所以同时报告：目标笔迹覆盖、额外笔迹面积、规定笔画/过程顺序、干预后缺失笔画恢复比例。附加指标必须写独立公式、像素阈值和宽度容差并固定，不事后为ours挑容差。

空图inf不静默丢弃。报告空图率；若统计需要有限值作图，显示截断仅作可视化并标明，原数值/均值处理单独披露。

### E9.4 多seed与样本量

首轮工程验证1训练seed不用于最终优劣声明。正式至少3独立训练seed，资源允许时5seed。每seed使用相同测试任务、prompt和初始化manifest；diffusion采样seed独立记录。

默认LIBERO-Gen：10个officialheldouttask×50rollouts×3trainingseeds；若本地可用任务数不一致先报告，不能虚构10个都有数据。Draw：50handmadetasks，各任务按原配置22testrollouts/seed（需核对runner实际分配），总体预算要通过manifest数目检查，不能只拿一个代表视频。

恢复/障碍测试至少在10个任务或全部规定heldout任务上每任务20–50trial/seed；最终数量以预算预注册为准。不要用一个任务几百帧替代多task外推证据。

### E9.5 统计

- 以episode为最小独立执行单位，同任务/同seed具有相关性。
- 报告trainingseed均值/标准差，按任务宏平均，另给episode加权指标。
- 配对方法比较共享init/prompt/interventionseed，采用按task与seed分层/聚类bootstrap的差值CI。
- bootstrap重复10000为DEFAULT，可用Python实现并固定seed；只有3trainingseeds时CI解释谨慎。
- 不将frame当n，不报告未经校正的几十项显著性寻找最优。
- 提前指定X4正常能力、X6路径适应、X7恢复为主要结果，其余机制指标为解释。

### E9.6 对“明显超过SOTA”的执行定义

这是目标，不是当前事实。主文最终应展示相同资源下的最强可复现baseline和外部近邻，报告完整置信区间、正常能力与恢复/适应能力的共同收益。

若只超过原BPP，而不能超过“BPP＋同纠正数据＋普通完成头”，不能宣称核心方法成立；若只是数据更多，应把贡献重新如实描述并与用户讨论，不润色成算法突破。

内部go信号10pp等是优先级参考，不是为了得到10pp可删任务/改扰动强度。所有测试协议冻结后才跑正式成绩。

### E9.7 checkpoint选择：已固定 final-epoch EMA

2026-10-05 已由用户明确固定 CVPR R1：

\[
\boxed{\text{不根据 TEST 或 VAL recovery 选择 epoch；使用最后一个 EMA checkpoint}}
\]

因此：

- Chain 完整 7 epochs；Combination 完整 13 epochs；
- R1 BPP 与 TS-BPP 同规则；
- checkpoint.topk.k=0，训练期不发布“best success checkpoint”；
- VAL loss/CRPA quality/recovery metric可以监控训练健康，但不决定最终epoch；
- 对 TS-BPP，runtime calibration只对已经固定的 final EMA 在VAL拟合；
- calibration若无判别力则该final模型记 not_deployable，不能回退到默认threshold，更不能改选前一个epoch；
- TEST在checkpoint SHA固定后执行一次正式评估；
- R0原生复现可保留上游原checkpoint规则，但必须和R1分表。

每个正式run receipt必须写：

    checkpoint_policy = fixed_final_epoch_ema
    epoch_selection_metric = null
    test_used_for_epoch_selection = false
    validation_recovery_used_for_epoch_selection = false


---

## E10. 新实验工具、日志和文件组织

### E10.1 目录（NEW建议，需用户确认根路径）

```text
PROJECT_ROOT/
  upstream/behavior_prompting/         # fixed source, clean
  upstream/vggt/                       # fixed source, clean
  worktree_tsbpp/                      # our changes
  audit/
    source_lock.json
    source_read_manifest.jsonl
    environment.txt
    dataset_inventory.jsonl
    time_alignment_report.md
  manifests/
    train_tasks.json
    validation_tasks.json
    final_test_cases.jsonl
    selection_rule.json
    approvals.jsonl
  data_original/                      # immutable originals
  data_additional/
    draw_variants/
    draw_recovery/
    libero_variants/
    libero_recovery/
    obstacle_variants/
  labels/
    weak_train/
    privileged_train/                 # only if approved
    eval_reference/                   # never policy input
  runs/
    R0_native/<benchmark>/<seed>/
    R1_main/<method>/<benchmark>/<seed>/
  reports/
    milestones/
    failure_reports/
    final_tables/
```

### E10.2 最小 case manifest

```json
{
  "case_id": "真实生成的唯一标识",
  "benchmark": "draw|liberogen_combination|liberogen_chain",
  "task_definition_hash": "...",
  "initial_state_uid": "...",
  "prompt_uid": "...",
  "prompt_variant_id": "...",
  "env_seed": 0,
  "action_sampling_seed": 0,
  "intervention_kind": "none|rollback|missed_ink|grasp_offset|obstacle",
  "intervention_spec_id": "...",
  "max_control_steps": 550,
  "source_split": "test",
  "feasibility_reference": "独立验证记录，不是ours outcome"
}
```

数字550只是示例LIBERO预算，Draw用其实际配置，不跨domain直接复用。不要把未实现的intervention_type填入runner后静默忽略。

### E10.3 每episode必须保存的结果

```text
method/config/source/ckpt hashes
source labels mode: W/P/O
case_id, task, prompt, initstate, seeds
predicted J、selected tokens、per-modality gate retention
每次控制调用：p_t、u_t、b_t、beta_t、unknown、attemptID
stage注意力权重摘要，必要时原attention文件
计划干预与实际干预时刻、是否触发、可恢复性验证
native goal success / process success / final and best draw error
false advance / missed advance / latencies / stopping reason
steps、retries、walltime、peak GPU memory
video path、raw action trace、action actual-vs-commanded记录
```

日志必须包含失败、未触发、超时、不可观测，不只保留successfulvideos。跨比较方法共享manifest而非手工挑case。

### E10.4 原代码已有与NEW工具的边界

原：train.py、launch_many_experiments.py、vis_hdf5.py、vis_envs.py、官方generator、原runner/metric。

NEW：sidecar构建、门控/belief诊断、interventionwrapper、统一case runner、分层统计脚本。每个NEW脚本实现后必须提供真实`--help`、示例输出、单测与源码路径，不用文档名字假装现成。

建议NEW `scripts/tsbpp/evaluate.py` 必须支持显式case-manifest和outputdirectory参数、固定seed、无oracle默认、保存真实配置；具体CLI在实现时固定并回填文档，不给原BPP强塞不存在的flag。

---

## E11. 训练与资源计划：分阶段但不删核心功能

### E11.1 工程里程碑

| 阶段 | 工作 | 输出 | 继续条件 |
|---|---|---|---|
| S0 | 仓库/数据/环境完整审计 | source/data/time报告 | 关键输入与索引明确 |
| S1 | 原生checkpoint和seed0复现 | 原metrics/视频/配置 | 无系统性错误 |
| S2 | 完整NEW网络和接口tests | M16测试清单 | 无oracle输入/shape/mask错误 |
| S3 | recovery collector + CRPA真实数据审计 | D4/E5 progress质量、anti-shortcut、coverage | W有辨别力；P只作诊断，不自动兜底 |
| S4 | 完整模型少量task过拟合/短训 | loss与闭环诊断 | 各模块有信号、非平凡前向 |
| S5 | X2/X3/短X4pilot | 机制可行性报告 | 不是依赖真值或新资源 |
| S6 | 完整3seed主实验与公平baseline | 正式表格+统计 | 按预注册评估 |
| S7 | 外部近邻、全面消融/UMI扩展 | 论文级证据 | 主结果支持贡献，不隐瞒负例 |

不能在S4小task数据上赢一点就宣称S6完成。S0–S3遇到问题，先报告，不自动重新选择研究题目。

### E11.2 初始化对照

完整方法可以借原BPP兼容组件初始化，但新prompt架构权重不能强行加载成“已预训练”。使用严格加载清单：哪些copied、missing、unexpected、shape-mismatch。禁止`strict=False`后不审查日志。

baseline与ours从相同视觉预训练/同初始BPP checkpoint或同训练预算启动；若ours额外先训baseline，应给baseline等总compute对照并记录。

### E11.3 有限资源下怎么处理

官方报告约4张大显存GPU、不同benchmark约27–34小时，仅是作者条件。新a′token数更长，不能照搬时长承诺。

先测forward内存，再选择经批准的batch、accumulation、gradientcheckpoint、prompt去重。保持effectivebatch与LR语义。GPU不够时不自动删globalattention/g tokens/历史窗口/纠正数据；提交显存剖析和可接受权衡给用户。

磁盘按原data＋解压＋HDF5toZarrcache＋新增data＋checkpoint＋视频估算。避免同一HDF5反复转换出多份巨cache；缓存key要含来源hash，不以旧cache掩盖数据改动。

### E11.4 真实 UMI 与CVPR边界

本手册主体先做你已有的两个仿真domain，不能把2D Draw恢复当成真实机械臂接触恢复的证据。若冲击更强机器人实验，后续真实UMI可验证，但不是凭空已有。

用户已允许少量真实重试记录；实际数量、控制硬件、相机和动作接口需要本地核实。现实采集必须有安全限制、人工急停与批准，不把模拟故障幅度直接移植真机。

真实设置复用同一思想与代码契约，但传感器和动作normalizer不同应新domainadapter，不能声称一个未经适配checkpoint立即跨embodiment泛化。

---

## E12. 不理想结果的诊断与向用户汇报协议

### E12.1 固定排查顺序

**层1：输入与标签**

- 对齐obs/action/state前后顺序是否错？
- RGB flip/resize/normalization、旋转表示、单位是否错？
- `rewards[-1]=1`是否被误当成功？
- query history是否含未来target或GTphase？
- 同task是否混了不同对象/必要过程？
- sidecar是否与原始UID/索引错配、cache过期？

**层2：网络与mask**

- 每prompt是否真的产生变长s/g，而非固定task ID？
- gate是否全开/全关，globalpayload是否绕过选择？
- stagebias符号、shape、paddingmask是否正确？sink是否吞掉全部注意力？
- actor globalcond维数是否保持正确？g是否经过原b而非被无意丢弃？
- fullgraph是否共享参数重复加入optimizer？

**层3：训练与优化**

- 各loss有效样本数/比例、标签coverage、classbalance？
- LR被worldsize缩放一次还是两次？EMA含不含新增参数？
- Lmatch对C/g是否有梯度？boundary离散路径是否误以为有actor梯度？
- bf16/NaN/clip率、DDPunusedparameter是否被假零目标掩盖？
- 原无额外数据baseline是否同样能训练起来？

**层4：推理状态**

- 每env是否独立belief？reset/换prompt是否清理？
- 一次completion是否重复消费连跳？
- u是否误当beta？unknown是否被强制归一化成一个stage？
- 训练是否只用GTstage而部署才用predictedstage？
- Drawrestore是否把policy也reset了，从而是假重启而非re-grounding？

**层5：覆盖与科学假设**

- 标签只覆盖最简单task吗？
- 无reflex恢复controller数据时，actor为什么能学recovery？
- 当前视野根本不可辨识成功吗？
- largerencoder/普通完成头是否已经同样好？
- 指标改进是否由更长timebudget或数据更多解释？

前四层未排除，不以“方法不行”结论结束；第五层仍无效才提出方法改动讨论。

### E12.2 允许与禁止

允许：在已批准配置范围内修bug、修真实索引、修遗漏参数、增加日志、重跑相同seed、审查数据；所有改动留diff和原因。

禁止自行：删模块、改任务目标、增加语言/深度/GTphase输入、把oracle成绩变main、把W改P、换planner/decoder、改testset、剔除失败、改metric/成功阈值、追加计算预算、将“未跑”写“通过”。

若修bug改变benchmark原协议，也需用户确认如何重新比较，不能只修ours。

### E12.3 必填汇报模板

```text
问题ID：
当前阶段/实验ID：
原计划与实际行为：
影响范围：数据 / 架构 / 监督 / 优化 / 推理 / 评测
可复现命令与seed：
代码commit、config、data/label hash：
真实错误日志/数值/视频：
已经排除的原因：
仍不确定的原因：
方案A（不改大方法）：具体改动、依据、成本、风险
方案B（涉及方法/监督变更）：为什么必要、替代解释、需重跑哪些baseline
建议但尚未执行的选择：
等待用户确认的问题：
在确认前可以继续的只读/独立步骤：
```

报告不能写成“我觉得先把模块删掉效果会好所以已删”。提出建议和执行授权是两回事。

---

## E13. 最终表格、图与论文论证对应

### E13.1 主表建议

主表1：原生未见task正常能力，LIBERO-Gen组合/链及Draw距离，所有方法同输入同数据。

主表2：变化场景和恢复，含normal、blockedpath、miss、rollback条件，固定budget与所有trial分母。

主表3：机制，错误推进/漏推进/核验延迟/unknowncoverage＋动作恢复成功，不让classificationalone替代机器人结果。

主表4：公平资源和关键消融，参数/训练数据/额外label、inference latency清楚列出。

表中没有运行的格子用`not run`，失败运行用`failed`及原因，不填预测值。论文原文的其他方法数字可以作为引用背景，但不同设置必须隔开，不与本地实验冒充同表公平对比。

### E13.2 关键图建议

1. **同任务、不同实现**：相同query，prompt左/右，展示选出的对象/交互证据和实际成功，而非只展示门控热图。
2. **动作相似、结果不同**：成功抓取vs抓空，展示g不变、e/u/b变化，错误时仍读原g。
3. **失败恢复完整时序**：干预前、干预后、重定位、纠正、真正完成，标真实观测时刻与模型判断，不能把源视频剪去失败等待时间。
4. **过程不能被删**：Draw曲线/顺序示例，表明可替代pen-up不影响必要pen-down。
5. **监督coverage**：弱标签可靠性—覆盖率曲线，诚实展示难样本而非只showcase。

### E13.3 三类结论必须分清

- **方法事实**：网络结构、损失、输入、数据来源。
- **实验事实**：真实得到的成功率、时间、CI、失败类型。
- **解释/推断**：为什么可能有效、哪些模块与结果相符。

不能用attention看起来落在物体上直接证明模型发现因果结构。不能用近邻probe无法读出path就证明互信息为零。

---

## E14. 开始执行时，另一个 AI 应首先交什么

不是先写大模型代码。第一份交付应当包含：

1. 两个repo HEAD、submodule lock、未提交修改、完整阅读清单与核心callgraph。
2. 本地数据目录树、HF revision/文件hash、实际task/demo数、RGB/depth/动作/labels字段和坏样本。
3. 5–10个样本的obs/action/state前后时序回放证据。
4. 原BPP checkpoint的真实小规模正常rollout与resolvedconfig。
5. A01–A06决策表：哪些已确认、哪些需用户批准；尤其主线W/P与RGB/RGB-D。
6. M15新模块实现计划和复用清单，明确哪些现成、哪些NEW，不以文件名代替实现。

用户确认关键差异后，再执行完整网络实现与数据补充。此流程不是把方法再拖回无限讨论，而是避免先训练出一个数据口径错误的模型。

---

## E15. 最终交付验收表

```text
[ ] 原生代码与依赖已完整阅读和锁定，不是只读摘要。
[ ] 方法完整实现，a′选择、s/g、定位、核验、belief、bias、原CNN均在。
[ ] 原BPP decode/normalizer/action表示未暗中替换。
[ ] 标签source/quality/coverage明确，W/P/O不混。
[ ] 训练/测试输入隔离，没有queryfuture或GTstage。
[ ] 新采集数据真实执行并渲染，失败status未被converter末步1污染。
[ ] 所有模型获得相同新增成功/纠正数据与预算。
[ ] 原生复现、正常能力、路径变化、恢复、必要过程都有评测。
[ ] 指标/阈值/checkpoint规则提前固定。
[ ] 保存所有case，包括失败、unknown、未触发、超时。
[ ] 至少3独立训练seed和按task/episode正确统计。
[ ] 改动与异常均与用户讨论，无擅自方法变更。
[ ] 没有任何编造的代码接口、运行记录、结果或SOTA声明。
```

**完成本表只代表研究过程规范；最终是否达到CVPR竞争力，由真实结果、公平强基线和技术增量决定，而不是由文档长度或模块数量决定。**


---

## E16. 可追溯源码与资料索引

正文中的 `[Bxx/Cxx/Dxx/Rxx/Vxx/Px]` 对应以下条目。GitHub文件链接固定到已核查commit；HF数据与外部论文另记revision。路径来源与NEW实现分开。凡本地目录、CLI或签名与此处不一致，先报告，不猜测修正。

| ID | 固定来源 | 用途及审阅范围 |
|---|---|---|
| B01 | [BPP prompt tokenizer / encoder](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/prompt/prompt_obs_encoder.py) | a/b、action flatten、sinks、cache、输出拼接 |
| B02 | [BPP TransformerDecoderWithAttention](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/common/transformer_decoder_with_attention.py) | 已有 memory_mask→MHA 通路，不能重写后遗失mask |
| B03 | [BPP DiffusionUnetPolicy](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/policy/diffusion_unet_policy.py) | loss标量、epsilon目标、input_pertub、normalizer与接口断言 |
| B04 | [BPP ConditionalUnet1D](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/diffusion/conditional_unet1d.py) | FiLM-CNN、condition和timeembedding |
| B05 | [BPP TransformerObsEncoder](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/vision/transformer_obs_encoder.py) | CLIP/timm特征、modality/augmentation、patch适配限制 |
| B06 | [BPP prompt utilities](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/utils/prompt_util.py) | PromptActionChunker、padding与promptcollation |
| B07 | [BPP sampler](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/common/sampler.py) | task/prompt/query抽样、原始索引与history长度 |
| B08 | [BPP TrainPolicyWorkspace](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/workspace/train_policy_workspace.py) | Accelerate、LR×worldsize、EMA、groupbatch、checkpoint |
| B09 | [DrawImageDataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/dataset/draw_image_dataset.py) | Zarr读取、trainingdemo cap、原生normalization |
| B10 | [LiberoReplayImageDataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/dataset/libero_replay_image_dataset.py) | HDF5转换、字段筛选、rot6D、图像flip、cache |
| B11 | [BPP normalizer](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/model/common/normalizer.py) | 现有归一化接口，必须保留实际参数 |
| C01 | [Pair prompt encoder config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/model/obs_encoder/pair_prompt_encoder.yaml) | d768、视觉backbone和模块组合 |
| C02 | [Prompt diffusion U-Net config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/model/prompt_diffusion_unet.yaml) | flatten_output及obsencoder设置 |
| C03 | [Base diffusion U-Net config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/model/diffusion_unet_base.yaml) | DDIM50/16、epsilon、CNN维度与input_pertub |
| C04 | [Draw BPP training config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/draw_policy_dunetp.yaml) | batch200、40epochs、LR、EMA、modalityposfalse |
| C05 | [Draw task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/draw.yaml) | 动作3、obs/exec/horizon、任务与runner设置 |
| C06 | [LIBERO BPP training config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/libero_policy_dunetp.yaml) | batch100、sinks、LR、clip、prompt输入 |
| C07 | [LIBERO default task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/libero_defaults.yaml) | 动作10、两相机、proprio、history与runner |
| C08 | [Combination task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/liberogen_spatial_combination.yaml) | train inverse/test selected views |
| C09 | [Chain task config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/task/liberogen_goal_chain.yaml) | first/second/chain训练混合与test |
| C10 | [Combination modifier](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/modifiers/libero/liberogen_spatial_combination.yaml) | epoch/rollout/checkpoint实际覆盖 |
| C11 | [Chain modifier](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/modifiers/libero/liberogen_goal_chain.yaml) | epoch/rollout/checkpoint实际覆盖 |
| C12 | [Draw base config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/draw_policy_base.yaml) | eval_test monitor及配置合成 |
| C13 | [Policy base config](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/config/policy_base.yaml) | workspace/EMA/W&B、训练公共设置 |
| D01 | [Environment](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/environment.yml) | 依赖版本，不能自动换最新版 |
| D02 | [DrawAnything-Sim documentation](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/docs/drawanything_sim.md) | 真实下载/训练/评估CLI和发布文件名 |
| D03 | [LIBERO-Gen documentation](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/docs/liberogen.md) | views、生成器、HDF5/BDDL差异、真实CLI |
| D04 | [LIBERO documentation](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/docs/libero.md) | 子模块安装、原任务、收集与路径配置 |
| D05 | [BPP README](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/README.md) | 仓库组织、安装与发布范围 |
| D06 | [Submodules](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/.gitmodules) | LIBERO、ICRT和real-env实际子模块 |
| R01 | [DrawEnv](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env/draw/draw_env.py) | step/render/reward、save/restore、保持cursor的rollback |
| R02 | [Draw utilities](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/utils/draw_util.py) | 准确Chamfer定义、target读取、可视化 |
| R03 | [LIBERO demonstration generator](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/generate_demonstrations.py) | TaskDemonstrationGenerator、真实控制接口、keepfailures；大型文件需补全本地全读 |
| R04 | [LIBERO create_dataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/create_dataset.py) | step后obs、前5skip、末步rewards/dones=1的风险 |
| R05 | [LIBERO regenerate_dataset](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/regenerate_libero_dataset.py) | 重渲染/数据生成需沿用真实逻辑并审计 |
| R06 | [Draw runner](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env_runner/draw_runner.py) | exec12、save/restore、静止早停、评估与cache |
| R07 | [LIBERO runner](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env_runner/libero_image_runner.py) | 环境初始化、action转换、原生rollout |
| R08 | [LIBERO environment wrapper](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/env/libero/env_wrapper.py) | ControlEnvForRunner、camera_depths与controller |
| R09 | [Procedural Draw generator](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/draw/procedural_generate_drawings.py) | 图形部件、penup变式、输出labels、内部part索引 |
| R10 | [LIBERO generation spec](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/generate_demonstrations_configs/generate_spec.yaml) | grasp/place/waypoint变式参数 |
| R11 | [LIBERO task generator](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/gen_extra_libero_envs.py) | BDDL、views、任务metadata；大型脚本未称全行审计 |
| R12 | [Link generation outputs](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/scripts/libero/link_generated_demonstrations.py) | 链接/复制与清缓存的副作用 |
| R13 | [Draw official experiments](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/experiments/draw_sim/baselines_and_ablations.sh) | 正式原生模型与消融命令 |
| R14 | [Combination official experiments](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/experiments/libero/liberogen_spatial_combination.sh) | 原生设置复现入口 |
| R15 | [Chain official experiments](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/experiments/libero/liberogen_goal_chain.sh) | 原生设置复现入口 |
| V01 | [VGGT Aggregator](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/aggregator.py) | Frame/Global交替、输入维度、reference tokens和无mask限制 |
| V02 | [VGGT Block](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/layers/block.py) | 可复用的attention/FFN/LayerScale组织 |
| V03 | [VGGT Attention](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/layers/attention.py) | SDPA接口、forward(x,pos)、不能假设支持paddingmask |
| V04 | [VGGT main model](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/vggt.py) | 几何预测模型不是多模态机器人编码器 |
| V05 | [VGGT training instructions](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/README.md) | 官方finetune对象，不等于机器人训练方案 |
| V06 | [VGGT license](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/LICENSE.txt) | 复用前连同文件头声明核查 |
| P1 | [BPP 用户提供论文（arXiv 2606.30457v1）](https://arxiv.org/abs/2606.30457) | §3.3/图2：原架构；图5：扰动跟踪；附录E：LIBERO-Gen；附录H：模型设置。用户PDF为本次事实依据。 |
| P2 | [VGGT: Visual Geometry Grounded Transformer](https://arxiv.org/abs/2503.11651) | 交替attention的研究来源，不等于必要/冗余分解。 |
| P3 | [Learning Sparse Neural Networks through L0 Regularization](https://arxiv.org/abs/1712.01312) | hard-concrete gate的机制来源；本文网络和任务目标为NEW设计。 |
| P4 | [Drop-DTW](https://arxiv.org/abs/2108.11996) | 允许drop的有序对齐，不保证effect语义或因果正确性。 |
| P5 | [Diffusion Policy official project](https://diffusion-policy.cs.columbia.edu/) | 动作扩散基础，不据此声称自动避障/恢复。 |
| HF1 | [Draw data](https://huggingface.co/datasets/austinpatel/drawanything_sim) | metadata/docs核查；没有声称二进制全集已读取。 |
| HF2 | [Combination HDF5 data](https://huggingface.co/datasets/austinpatel/libero_gen_spatial_combination_hdf5) | metadata核查；按本地实际manifest确定下载版本。 |
| HF3 | [Chain HDF5 data](https://huggingface.co/datasets/austinpatel/libero_gen_goal_chain_hdf5) | metadata核查；不能混用OpenPI/LeRobot转换版。 |
| HF4 | [Draw official checkpoints](https://huggingface.co/austinpatel/drawanything_sim) | 供原生复现，不声称本次已跑。 |
| HF5 | [Combination official checkpoints](https://huggingface.co/austinpatel/liberogen_spatial_combination) | 同上。 |
| HF6 | [Chain official checkpoints](https://huggingface.co/austinpatel/liberogen_goal_chain) | 同上。 |

这些链接证明源码/论文对应关系，不证明代码在用户机器可直接运行，也不证明新增方法已经有效。未确认的二进制数据、API分支、标签质量、资源与科学设定仍按文首规则处理。

**文档执行总原则：充分阅读、直接复用、完整实现、真实验证；不确定先讨论，失败先诊断，改变大方法必须先获用户确认。**
