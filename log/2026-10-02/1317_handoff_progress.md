# 2026-10-02 13:17 交接收尾记录（北京时间）

用户最新指示：**当前任务完成后暂停，完善文档，由另一位 AI 接替。** 当前任务的收尾范围为已启动的 `formal_chain_eval_20261002_v1`、结果验收与交接文档；不启动新训练、不继续模块开发。记录者为本次主会话。

## 评测进展与归属

- Chain 已完整训练 7/7 epochs，不因选用第6轮权重而少训。CPU 严格加载检查完成：`chain_eval_cpu_result.json`；missing/unexpected 均空，固定验证 loss 选中 zero-based epoch5 的 EMA，SHA256 `70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e`。只加载原 normalizer，没有重新拟合。
- 12:58:11 已启动固定10任务×50初态的正式评测，物理GPU1；launcher PID749304、worker PID749305。命令为本目录 `1257_chain_eval.command.sh`，启动审计为 `1257_chain_eval.launch_result.json`。13:15核查已完成5/10任务；**此快照不是最终成功率**。完整结果输出 `/data/guanchenhao/ts_bpp/audit/formal_chain_eval_20261002_v1/result.json`。不要重复启动；以本目录后续最终交接为准。
- 原BPP设置保持：参考观测1Hz、动作20Hz，50初态/任务、10并行环境、horizon550、action horizon12；测试数据不能用于选择checkpoint。
- Combination 13/13 epochs和303/500（60.6%）已经完成；来源见12:47的 `handoff.md`。作者seed2参考结果与当前共同预算seed0实验不是同一训练协议，不能把差距单独归因于新模块或某一种因素。

## 本次新增与修改的代码

| 文件（相对 TS_BPP） | 变化 | 验证 |
|---|---|---|
| `tools/check_joint_real_batch.py` | 新增真实 TRAIN 批次的完整尺寸模型前向/反向检查；不更新optimizer、不训练epoch、不生成伪W | 真实A100 CUDA运行，v1失败保留、修复后v2通过 |
| `implementation/tsbpp/evidence.py` | Verifier scatter前执行 `values.to(logits.dtype)`；解决CUDA autocast下float32目标与bf16来源不匹配 | 真实失败栈、精确回归测试、真实GPU重跑 |
| `implementation/tests/test_evidence.py` | 新增2个混合精度/有效掩码/梯度回归测试 | 与structured training/runtime/inference相关测试合计54项通过 |

精确补丁 `verifier_fix.patch`，部署前后SHA见 `verifier_fix_sync.json`；源码工具SHA见 `joint_real_batch_source.json`。未修改原BPP、冻结 `run_sources`、已完成训练权重或原始数据。CPU普通autocast测试会自动提升scatter类型，不能单独重现CUDA报错；另一个显式bf16 score head测试在修复前准确失败。前后日志全部保留。

本次工程命令与环境：`joint_real_batch.command.sh`。实际Python `/data/guanchenhao/envs/bpp-cu128/bin/python`，Torch2.8.0+cu128，GPU2在每次使用前检查为空闲，检查已结束并释放GPU。另用真实native decoder做3种CUDA bf16 stage lookup小型数值测试均通过，因此没有改 `stage_lookup.py`；见 `stage_cuda_dtype_probe_v1.json`，这不是任务性能实验。

## 真实批次通过的范围与不能宣称的内容

输入为已审核TRAIN炉灶任务：prompt demo33，query demo14和35；B=2，连续U=4，history8，H=16，78个prompt动作、4个1Hz观测及独立真实终帧。636,009,634个参数，条件宽度15360，保持完整尺寸；只从基线checkpoint读取normalizer，**没有加载训练完成的actor权重**，新头随机初始化seed0。

v1因Verifier的float/bf16 scatter失败。v2成功完成真实前向+反向，用时2.297秒（整进程43.85秒）；峰值allocated 16,235,140,096 B，reserved 17,402,167,296 B。所有实际产生的梯度有限。报告分别在远端 `/data/guanchenhao/ts_bpp/audit/joint_real_batch_cuda_20261002_v{1,2}/report.json`，本地镜像 `TS_BPP/audit/` 下同名目录。损失1.09679只是工程观测，不是准确率。

**W与quality仍unknown，runtime未校准；128个BC动作目标全部没有使用prompt lookup。** current encoder、tokenizer、structure encoder部分参数、UNet有非零梯度；evidence/locator/verifier/history没有非零梯度，lookup无梯度。没有optimizer step、EMA/checkpoint重载验收、全部辅助loss有效梯度、最长prompt/最大batch测量或在线闭环runner验收。因此没有完成E7.3整体验收，不能开始声称TS正式训练已就绪，不能把小批次显存外推到原始训练batch。

## 自动续作已停；历史错误已校正

13:15:17创建既有检测器支持的 `TS_BPP/audit/libero_acquisition_watch.stop`，13:15:26检测器自行写入 `status=stopped`并退出；PID863379不存在。见 `1317_pause_receipt.json`。未杀当前Chain评测，也没有创建新定时器。交接后除非用户明确要求恢复，不删除stop文件或重启watcher。

12:47交接中记录“此前自动续作额度失败10次”是当时快照；后来04:53UTC启动的既有续作于05:02:57UTC以exit0结束。该续作发现主会话已启动Chain评测后避让，没有重复作业；增加CPU checkpoint审计，隔离两个未经测试的接口草稿到 `audit/chain_training_complete_handoff_20261002/unvalidated_drafts/`。**草稿未部署，不可当成现有正式workspace。** 来源是本地 `audit/chain_training_complete_handoff_20261002/README.md` 与 `audit/completed_chain_checkpoint_cpu_20261002/README.md`。

## 交由下一位 AI 的工作，当前不执行

1. 先读两份原文和最终交接，确认各数据/模型/角色/时钟约束；基线结果验收后不重复训练或评测。
2. 按E5建立训练域至少30任务、覆盖原语与视角的独立参照；测W precision/coverage与任务覆盖。不得用privileged状态直接冒充W、把unknown quality填1。现有W诊断尚无可信质量结论。
3. 完成joint workspace与LIBERO在线runner；检查所有实际监督分支梯度、optimizer/EMA/checkpoint重载与真实最大长度资源占用。U=4连续查询增加每次更新目标数，必须明确与BPP的有效batch/采样预算匹配，不能默认为同epoch即同预算；不得缩小模型或缩短epoch规避。
4. 诊断保留的失败→重抓仍失败轨迹，获得真实连续成功恢复数据；保留失败，不reset拼接。补兼容prompt对与真实 `L_inv`，以及相同纠正数据、独立终帧输入的公平BPP对照。
5. 上述证据和工程验收满足后，完整13/7epochs、多seed、消融、恢复/定位和任务多样性曲线。当前没有TS正式训练成绩。

代码在 `/home/guanchenhao/TS_BPP`，数据/结果 `/data/guanchenhao/ts_bpp`；最近占用约173.184GB/200GB。最多六张物理GPU，使用前重新查占用。凭据仅在原本的password.txt中，不进入日志或交接副本。
