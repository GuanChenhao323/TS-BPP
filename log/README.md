Current Codex continuation: the user resumed TS-BPP work. The attempt-reference route is repaired. The first real P structure/localization diagnostic completed 100 optimizer updates with 45 locator-supervised updates; all 282 implementation tests passed. Latest: [training evidence and remaining work](2026-10-02/1834_TS_structure_training_start.md). Full TS Chain/Combination training, effect/recovery success and W readiness are still unverified. Background execution and all idle GPUs are authorized; this latest resource instruction supersedes the older six-card maximum below. Earlier stop statements are historical.

# TS-BPP 多 AI 交接入口

主目录：`/home/guanchenhao/log/`（GPU 服务器）。本地可读镜像：`/home/suat_wxb/Desktop/umi/TS_BPP/log/`。日期一律为北京时间（Asia/Shanghai）；机器回执保留 UTC。

**本次收尾已完成，现已暂停，自动续作已停止。先读 [最终结果与停止状态](2026-10-02/1327_final_handoff.md)，再读 [接手指南](2026-10-02/TAKEOVER.md)。** Chain为380/500（76.0%），Combination为303/500（60.6%）；TS新方法尚无正式成绩。 [12:47历史交接](2026-10-02/handoff.md)及[当时核验快照](2026-10-02/status.json)保留供追溯。 历史工作见 [2026-10-01](2026-10-01/work_log.md)。此日志只保存文字、小型状态及证据索引，不复制数据集、模型或视频。

## 接手约定

1. 科研目标、输入与实现依据：[方法原文](references/TS_BPP_Method_Theory_Implementation.md)、[实验原文](references/TS_BPP_Experiment_Execution_Playbook.md)。本次发现这两份原文尚未在远端开发目录落盘，因此在 `log/references/` 提供与本地源文件逐字节相同的副本，供其他 AI 读取；不改原文。用户最新指示优先，尤其只做LIBERO、200GB预算、最多六卡、完整epochs及1Hz采样。
2. 先检查实际进程和输出，不能依据旧 README 的“正在训练”或日志计划重复启动。完成训练、完成评测、通过工程测试、方法有效是四种不同状态。
3. 每天建 `YYYY-MM-DD/`；当天多次更新用 `HHMMSS_主题.md` 追加，注明实际执行者、检查时间、命令、输入／输出、结果、未完成项。不要把回填日志写成当时实时记录。
4. 启动长任务前把 run ID、PID、命令、预计资源和责任会话写进当天日志；接手者先查进程身份和检查点。多个 AI 不同时修改同一模块／启动同一个 run，不覆盖 `run_sources`、原始数据或已有结果。
5. 只做 LIBERO 机械臂任务；动作 20Hz、参考观测 1Hz；Combination 13 / Chain 7 个完整 epoch，禁止以减少 epoch 评价效果。
6. 同时最多六张物理 GPU，使用前检查 C/G 进程、显存和利用率；复用已可用 CUDA 12.8。数据／输出总预算 200GB；当前内部额度数据135／暂存5／模型日志60GB。不安装包、不改全局配置，不把凭据写进日志。
7. 代码：`/home/guanchenhao/TS_BPP`；原 BPP：`/home/guanchenhao/BPP`；数据与实验结果：`/data/guanchenhao/ts_bpp`。原有定时检测器在本机，不在 GPU 服务器，接手时读其状态，不重复建定时器。

12:47最初建立日志时只做只读核查和文档写入；之后已启动Chain正式评测并完成一次Verifier混合精度修复及验证，详见本日追加记录。文件来源和逐次同步SHA见当天 `evidence_index.json`、`*sync_receipt.json`。旧记录不是当前运行指令。
