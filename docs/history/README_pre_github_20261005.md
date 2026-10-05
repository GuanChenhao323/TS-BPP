Current Codex status (2026-10-02, Asia/Shanghai): the user resumed the full TS-BPP work. The attempt-reference route is repaired. The first real P structure/localization diagnostic completed 100 optimizer updates, including 45 with active locator supervision and gradients. All 282 implementation tests passed. Full Chain/Combination TS benchmark training and effect/recovery success remain unverified. Latest: [training evidence and remaining work](log/2026-10-02/1834_TS_structure_training_start.md), [training plot](audit/ts_p_structure_localization_seed0_20261002_v4/training_losses.png). Background execution and all idle GPUs are authorized. Earlier stop statements below are historical.

> **2026-10-02 收尾完成，按用户要求暂停。** Chain完成7/7 epochs及380/500（76.0%）评测；Combination完成13/13 epochs及303/500（60.6%）评测。评测进程与自动续作检测器均已退出，TS新方法尚无正式成绩。最新交接：本地 `TS_BPP/log/2026-10-02/1327_final_handoff.md`，远端 `/home/guanchenhao/log/2026-10-02/1327_final_handoff.md`。以下为历史记录，不得据此重启。

# TS-BPP 当前执行入口

更新：2026-10-01。此文件记录本次会话的最新范围；与两份原始方案冲突时，以用户最新指示为准。

**最新运行核验：Combination 已完成 13/13 epoch，正式 500 次评测于 19:23:56（UTC+8）结束：303/500，60.6%。** 全部 10 任务各 50 初态纳入，验证 loss 选择第 13 个 epoch 的 EMA，normalizer 未改；[完整结果](audit/formal_combination_eval_20261001_v1/result.json)、[汇总](audit/formal_combination_eval_20261001_v1/summary.json)。这是当前 20 train＋5 val／任务、seed0、R1 时间协议的共同预算基线；与作者 seed2 检查点的 78.4% 存在训练数据／协议差异，不能直接归因。Chain 311 已于 **19:25:23** 通过六卡空闲检查并启动，PID `1606937`，完整 **7 epochs**、`max_train_steps=null`；当前初始化，见 [启动器](audit/chain_formal_launch_20261001/launch.py)及[准备记录](research/chain311_time_contract_preparation_20261001.md)。

**自动续作先核查现有运行记录，不重复启动 Combination 评测或 Chain。** 14/14 固定 TEST 回放已完成，七类来源已书面审阅；eval-only 时间合同已发布并通过全部 1,000 UID 验证。[时间合同验证](audit/eval_time_contract_20261001_v1/validation.json)、[来源审阅与限制](research/libero_test_macro_time_review_20261001.md)。19 项像素最近帧偏差保留，不宣称逐 UID RGB 时间戳精确。原生 horizon 550 / action horizon 12 不变；原 10 分钟检测器 PID `863379` 继续保留。

**用户最新采样决定：遵循原 BPP，主协议保持 20Hz 动作、每 20 步参考图像／本体观测，即 1Hz。** 不将 5Hz 暗中改为主协议；±0.1 秒不是两份方案规定的硬约束，已实现按真实观测时刻选窗的独立候选并完成 CPU 检查，见 [稀疏观测方案](research/sparse_prompt_state_protocol_20261001.md)。完整 epoch 要求不变。评估与弱监督改动通过 [85 项 CPU 检查](audit/eval_and_weak_protocol_validation_20261001.json)，TEST 时间回放已完成；TS-BPP 训练效果仍未验收。TS 额外真实终帧与原生 prompt 输入不同，后续公平对照需显式匹配该输入，不能只因同为 1Hz 就声称完全等价。

## 当前研究问题

**只做 LIBERO / LIBERO-Gen 机械臂任务，停止 DrawAnything 的数据准备、训练和评测。** 原始论文、代码和历史结果保留用于追溯，不代表仍在执行绘图实验。

核心目标按方法文档 M2 和用户 10 月 1 日再次明确的要求执行：**失败后正确识别当前状态与尚未完成的要求，并实际恢复执行；分离任务必要证据与可替换的路径、动作实现等冗余信息。** 当前失败不自动意味着任务目标改变。任务数量／数据效率曲线用于检验泛化，不能代替这两个核心问题的直接实验。

待验证机制是：将单条示范变成有序的状态／交互证据，用实际执行效果核验来更新检索，并检验对无关路径变化的稳定性和对必要对象、效果、顺序变化的敏感性。结构化 prompt、稀疏 gate 或进度头本身不证明创新或因果解耦，也不能从设计直接推出性能提升。当前不声称能从单条示范学会训练中完全未见的动作原语。

**优先复用原 BPP 已发布内容并打通原生基线。** 正式计划 495 个数据文件已全部采集并验证；作者检查点用于原生运行核验和单独的参考结果。只有研究不同训练任务数量时才按共同子集重训，不能把见过额外任务的检查点算作低任务数量训练。新增模块只覆盖 TS-BPP 的必要改动，详见 [复用决定](research/bpp_reuse_decision_20261001.md)。

原 BPP 的固定示范预算／任务数量曲线来自 DrawAnything-Sim；LIBERO-Gen 上需重新建立该基线。准确的近邻、原文和实验协议见 [研究审计 §7](research/related_work_audit_20260930.md#7-任务多样性主实验限定-libero--libero-gen)。

## 正式实验与数据准备

- **用户最新要求：正式训练 epoch 与原 BPP 完全一致，不减少。** 直接继承官方 modifier：Combination 13、Chain 7；`training.max_train_steps=null`，每个 epoch 完整遍历正式 dataloader。BPP、TS-BPP 与正式消融都遵守，不以短程 loss／成功率评价方法。此前 20 步仅为工程核验；新准备的 2 epoch GPU 比较已在启动前取消并移除入口，见 [固定要求与取消记录](audit/full_epoch_requirement_20261001.json)。
- **正式任务池保持多样性。** 官方文件清单为 Combination 164 个训练任务、Chain 311 个训练任务，各 10 个固定未见测试任务。495 文件的所选 episode 已完成转换核验及配额审计，数据读取另做来源分层抽样检查；这不等于全部物理时间关系已验证。
- 构建覆盖已见操作、对象角色的嵌套训练子集。分别比较固定每任务示范数、固定总示范数两条曲线；BPP 与 TS-BPP 共用任务／episode ID、prompt、初态和训练样本访问预算，并另报实际计算成本。
- 先完成覆盖审计再确定子集数量；不能用少数方便下载的任务替代正式训练集。3 个 HDF5 已完成格式、时间关系和短段回放核验；其选定示范已无损压缩、通过逐数组验证及真实 CPU minibatch 检查，原始下载副本已按正式配额清理。三个任务不是正式训练范围。
- 使用独立开发数据或预先固定的训练步数选模型；最终未见测试任务不参与选模、标签或阈值调参。不同任务数共用固定最终测试集。
- 用户已删除 `bpp_datasets`。完整两套发布仓库约 536.5 GB，不能假设仍存在或能同时落盘。先从固定版本文件清单确定所需内容，再设计保留任务覆盖的唯一存储形式；压缩率必须实测，不能承诺未经验证的节省量。
- **用户已授权在 200 GB 峰值磁盘占用内自主决定正式下载规模，不需再次申请该范围内的数据下载。** 当前决定保留全部 475 个发布训练任务，逐文件核查后选 20 train＋5 固定 val；20 个未见测试任务保留完整发布示范池。若数据源数量不足或压缩后体积超预算，明确记录，不能静默丢弃任务。
- 预算按十进制字节记账：数据采集完成后，为第二套完整训练断点预留空间，内部额度调整为数据及必要缓存 **135 GB**、转换暂存 **5 GB**、检查点／日志／诊断 **60 GB**，总峰值仍不得超过 **200 GB**。[独立额度记录](audit/storage_allocation_chain_20261001.json) 保留前版记录，不改变任务、示范划分或冻结训练配置。Chain 启动时占用 160.70GB，估计新增检查点峰值 24.85GB；该估计不代替运行时预算检查。
- 这属于共同数据预算下的研究协议，少于原生完整示范池；BPP 与 TS-BPP 共享 UID、显式验证划分、训练预算和选模方式，不声称完整复现原论文成绩。详见 [正式数据计划](research/data_plan_200gb_20260930.md)。

正式采集覆盖计划中的 495 个文件；Combination 全部训练任务已齐并启动正式对照，其余采集仍在进行。调度器在本机通过官方 HTTPS→内存→远端 SFTP 传输，数据只落在远端。一次 HTTP 提前结束已修复并续传，见 [首次恢复记录](research/acquisition_recovery_20260930.md)；历史 [采集日志](audit/acquire_gen25_resume1_20260930.log)、[启动记录](audit/acquire_gen25_resume1_20260930.launch.json) 保留。临时传输错误最多自动续传 4 次，完整 SHA 检查仍强制执行；真实校验、预算等错误会停止，已验证数据可复用。不能把部分采集成功当成全数据完成。

**15:34 采集故障已恢复为 `acquire_gen25_resume2_20261001`，正在重新校验并复用已有文件。** 原运行在 482/495 时遇到训练新旧完整断点共存，检查点分类占用 35.48 GB 超过原 30 GB；按上述显式额度调整后续作。未删除唯一检查点、未改冻结六卡训练、未新建监控器。后续以 [新采集日志](audit/acquire_gen25_resume2_20261001.log)、[新启动记录](audit/acquire_gen25_resume2_20261001.launch.json) 和 [故障恢复记录](research/acquisition_budget_recovery_20261001.md) 为准，仍未宣告采集完成。

**17:28 更新：`acquire_gen25_resume3_20261001` 已正常退出，495/495 全部完成并通过复核。** 保留并重验原有 482 份 canonical，恢复提交 1 份成功 compact，补采 12 份；旧数据的 SHA 和大小均未改变。完整覆盖 Combination 164 train／10 test、Chain 311 train／10 test，每个训练任务显式 20 train＋5 val，共 9,500 train／2,375 val／1,000 test；全量 manifest／指纹隔离审计及 5 任务真实 CPU RGB/action 读取通过。总占用约 158.48 GB。此前 resume2 最可能随续作退出被回收，本次保持前台会话至完成，锁已正常释放。见 [验证结果](audit/acquisition_process_recovery_20261001/completion/result.json) 与 [故障恢复记录](research/acquisition_process_recovery_20261001.md)。原检测器 PID 863379 已确认完成并排队原生完成事件，未新建监控器。六卡 BPP 训练均完成 9/13 epoch，仍运行；时间契约、可信弱监督和完整 TS-BPP 策略仍未验收，不能把本次数据验证称为可训练新策略。

用户已授权自动检测和后续执行。本机后台每 10 分钟检查最新完整计划记录；完成或异常时启动独立的 Codex 续作会话，读取既有方案并推进工作。实时状态、检测器 PID 和后续执行日志路径见 [自动检测状态](audit/libero_acquisition_watch.json)，操作与边界见 [自动续作说明](research/automatic_continuation_20260930.md)。本机需保持开机、联网与 Codex 可用；没有修改系统定时器或全局配置。

**15:17 已按用户新要求将正式训练接入同一个 10 分钟检测器（PID `863379`，旧 PID `252423` 已正常退出）。** 自动镜像逐 rank 进度；全 rank 完成原 13/7 epochs 且最终断点／权重校验通过后，自动继续既定评测和后续实验。续作运行期间仍巡检，采集完成后仍监控训练；不重复创建定时器。真实 Codex 续作自检 exit 0。当前状态与下次检查时间以该检测状态文件为准。

**10 月 1 日作者 Combination 参考评测已完成：392/500，成功率 78.4%。** 10 个固定测试任务各 50 初态，使用作者发布的 seed-2 检查点和原生 runner；严格加载无 missing/unexpected keys，见 [完整汇总](audit/author_combination_reference_seed2_v1_20261001.summary.json) 和 [启动命令与 PID](audit/author_combination_reference_seed2_v1_20261001.launch.json)。这是单个作者检查点参考结果，不是 TS-BPP 成绩或多训练种子复现。一个任务为 0/50，全部计入主结果；远端实际任务定义和初态与固定官方文件一致，失败原因仍未确定。三个评测进程已退出并释放 GPU。远端结果根目录 `/data/guanchenhao/ts_bpp/audit/author_combination_reference_seed2_v1_20261001`；自动续作先读结果，不重复启动本轮评测或检测器。检查点不用于低任务数量实验的初始化。

用户最新授权为“自行进行，不要中断，参考两个文档，除非严重问题才问”。针对进度与优先级的追问，已固定 [工作实账与执行清单](research/execution_checklist_20261001.md)：先形成可比较的原版与新方法训练／执行链路，再以失败恢复和必要信息分离的直接实验检验方案；检查通过不能代替训练或性能结果。

**共同数据协议下的原 BPP 工程训练已跑通。** 5 个工程任务的 10 train＋25 val 已明确核验，完成 20 次实际优化、2 个验证 batch、582 个参数张量变化、EMA 检查点严格重载及一次 48 步短仿真。该短仿真原生 success=0，仅作执行链路检查；不是正式任务成功率或 TS-BPP 成绩。batch 8 训练峰值 allocated 14.82 GB。GPU 0 的进程已退出。该次工程检查不具备完整恢复；现已另行实现完整状态与 CPU 恢复验证，并启动全周期正式训练，见 [当前运行](research/formal_combination_training_20261001.md)。

作者 **Chain** 固定 10 任务 × 50 初态参考已完成：**434/500，86.8%**。使用固定 SHA 的官方 seed-2 检查点，500 个试验全部纳入；是原版参考，不是 TS-BPP 成绩。见 [完整汇总](audit/author_chain_reference_v1_20261001.summary.json)、[启动记录](audit/author_chain_reference_v1_20261001.launch.json)，远端 `/data/guanchenhao/ts_bpp/audit/author_chain_reference_v1_20261001`。自动续作读取现有结果，不重复启动。

时间契约、弱监督缺口和现有数据工具见 [源码审计](research/source_contract_audit.md)。必须先验证具体发布文件属于 pre-action 还是 post-action 保存路径；不盲目统一移一帧。真实执行效果不能由末帧 `done=1` 或归一化时间伪造。

## 资源约束

- 每次使用前检查 GPU 上的进程和显存，只使用没有其他用户作业的卡，同时最多 **6 张物理 GPU**。
- 已有 CUDA 12.8 环境可用，直接复用，不重新安装或迁移。80 GB 卡历史上约 35 GB／LIBERO 进程只是容量参考；新模型先测峰值，再决定是否每卡两个独立进程。一个 DDP 作业内不重复分配同一 GPU。
- 远端代码：`/home/guanchenhao/TS_BPP`；数据、缓存和实验输出：`/data/guanchenhao/ts_bpp`。原 BPP 在 `/home/guanchenhao/BPP`。
- `password.txt` 仅供本机 SSH 读取，不复制到远端、报告或日志。
- 删除 Draw 数据／专用缓存的逐项记录在 `audit/draw_cleanup_*.json`；保留唯一 checkpoint 和历史实验输出。共享 CLIP、环境和 LIBERO 缓存不能按 Draw 缓存删除。

## 实现状态：联合模块已接入，正式 TS 实验待验证

新方法代码在 `implementation/tsbpp`。基线训练期间新增了真实历史／连续批次、联合损失、逐环境运行时及在线动作接口；复用原 BPP 视觉、decoder、UNet 和 scheduler。逐文件改动、数据接线及验证边界见 [联合模块实现](research/structured_modules_20261001.md)。当前冻结基线与完整 epoch 设置未变。

**最新实际进展：**新增 canonical 联合批次适配器，51 项相关测试及真实 U=4 CPU batch 核验通过；没有加载完整模型或开始 TS 训练。VGGT 官方 Block／Attention／MLP／LayerScale 确实用于 a′，不是完整几何网络；离线 patch 描述对照没有一致改善，不能混称 a′ 的训练效果。固定掉落 trial004 已连续执行一次重抓，但原生抓取控制器失败；所有失败轨迹保留。W、质量校准、正式 joint workspace／在线闭环仍未完成。见[最新改动与验证清单](research/eval_and_weak_progress_20261001.md#1123-utc真实数据批次与两项未改善结果)。

本轮 **147 项相关 CPU 检查全部通过**，含原生扩散对照、bf16、跨步／未来输入隔离、EMA 与在线采样；[命令和源码 SHA](audit/structured_modules_validation_20261001.json)。这不替代真实弱监督审计、完整训练和恢复评测。

原 BPP 模型保持；为完整续训，原训练器现增加两处默认空扩展接口及恢复 epoch 起点（20 行新增、1 行修改），训练更新逻辑复用。单进程／双进程 CPU 原循环续训已验证，完整模型 CUDA 检查另行执行，见 [续训实现与证据](research/epoch_resume_implementation_20261001.md)：

| 已实现并做合成检查 | 仍需实现或以真实数据验证 |
|---|---|
| 局部 payload／全局 selector 分离，hard-concrete gate；新参数纳入原生 optimizer/EMA/strict state_dict | 全任务 TS workspace 接线与完整模型 CUDA 训练验证 |
| 共享原生 ViT 的 CLS/区域 prompt tokenizer；真实预训练 CLS 接口核验；预测边界、g/s 有序池化 | 新投影／边界的实际训练与监督质量、状态窗口校准 |
| 历史证据编码、状态定位、prompt 条件效果匹配；35 个已核验 UID 的时间 sidecar | 扩展经过验证的数据范围、可信弱标签、窗口／attempt 实际采样 |
| 每环境可微 belief、证据一次消费、两次确认、预算停止；真实 attempt 参考帧与连续 U=4 | 实际 LIBERO runner 接线、真实恢复轨迹和质量／阈值校准 |
| 原生 attention stage bias/sink；原生 diffusion 联合损失、时间窗口监督映射及 active-only 在线采样 | 真实弱监督覆盖率审计、正式训练与恢复闭环结果 |
| masked losses、只读 HDF5/Zarr 审计工具；分来源时间核验与真实回放 | 全任务范围的时间协议定稿、TS-BPP 端到端训练与泛化评测 |
| 单份 HDF5 的原生 dataset/runner；跨 episode 采样；train-only normalizer；原 BPP 真实训练／重载／短 rollout | 完整模型 CUDA 恢复核验、已启动 BPP 对照的完整周期结果；TS-BPP 在线历史及恢复闭环 |

原 BPP 真实执行证据见 [实际训练报告](research/r1_training_execution_20261001.md)；各项剩余工作的次序和交付物见 [执行清单](research/execution_checklist_20261001.md)。

运行注册表保留 detached 日志；新增运行时同步维护训练可微 belief，并逐步核对数值一致，actor beta 默认 detach。`LookupResult.valid_rows=False` 时不得执行动作。state/sink 不受 stage bias 的设计可能提供旁路，且均匀 beta 随阶段数改变交互总 attention 质量；这些保留为待验证风险，不能只凭单元测试宣布已解决。

在仓库根目录运行现有轻量检查：

```bash
PYTHONPATH="$PWD/BPP:$PWD/TS_BPP/implementation" \
  .conda/envs/bpp-cu128/bin/python -m unittest discover \
  -s TS_BPP/implementation/tests -p 'test_*.py' -v

.conda/envs/bpp-cu128/bin/python -m unittest discover \
  -s TS_BPP/tools -p 'test_*.py' -v
```

2026-10-01 的 71 项 implementation 测试与 56 项 tools 测试通过，见 [检查记录](audit/validation_20261001.json)。新增测试包含小型随机 timm CLIP 的 CLS 逐位一致，以及 tokenizer→structure→原生 lookup 的合成前向/反传。三个真实任务此前读取了 60 train＋15 val，action 为 `[2,16,10]`，RGB 为 `[2,2,3,224,224]`，含示范 prompt，无额外 replay cache；见 [远端 CPU 检查](audit/canonical_cpu_check_20260930.json)。这些检查不等于训练成功、时间契约完整解决或研究假设成立。

10 月 1 日扩大了发布清单和关节字段核验：固定快照 396/495 文件配额一致，另对四类训练来源的 8 文件/200 demo 检查了关节索引关系。它没有验证全部 RGB/action 物理时间，也没有访问测试任务数组用于拟合；详见 [进度与契约扩展](research/canonical_progress_and_contract_20261001.md)。实时采集进度仍以后台检测记录为准。

原 BPP 已用现存自身训练的 LIBERO 检查点和原配置，通过一个真实 canonical batch 的严格加载、损失计算与动作预测；没有更新权重或建立额外缓存。这是复用接口检查，尚非作者 Gen 检查点评测或仿真 rollout。完整文件清单、命令、结果及限制见 [10 月 1 日实现记录](research/implementation_update_20261001.md)。

## 2026-10-02 Codex source reconciliation and observation diagnostic

User-supplied suat_wxb sources reconciled; four missing implementation tests restored. Remote implementation discovery: 269 tests passed. New diagnostic: 10 tests passed. See `log/2026-10-02/1441_codex_sync_and_observation_pilot.md` in the local mirror, or `/home/guanchenhao/log/2026-10-02/1441_codex_sync_and_observation_pilot.md` on the GPU server. Diagnostic plots and JSON are under `audit/observation_feasibility_20261002_v1` locally and `/data/guanchenhao/ts_bpp/audit/observation_feasibility_20261002_v1` remotely. Semantic quality remains unvalidated: zero qualified observation windows, no generated labels, no formal TS training. Source reconciliation and temporary-cleanup receipts accompany the progress log.

## 2026-10-02 Codex P diagnostic reference pilot

A03 approved separate P diagnostic training with W preserved. Thirteen targeted tests passed. One existing failed recovery trace now has separate historical-event, current-condition and stable-goal reference masks; zero actions qualify for correction imitation. No formal training or model success claim. Current receipt and research boundary: log/2026-10-02/1538_codex_P_reference_and_novelty_audit.md locally; /home/guanchenhao/log/2026-10-02/1538_codex_P_reference_and_novelty_audit.md remotely. Small diagnostics: audit/privileged_recovery_event_condition_20261002_v1 locally; /data/guanchenhao/ts_bpp/labels_privileged_diagnostic/recovery_event_condition_pilot_20261002_v1 remotely.
