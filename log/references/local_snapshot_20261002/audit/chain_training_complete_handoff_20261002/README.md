# Chain 完成事件：当前主会话接管，自动续作避让

2026-10-02 05:00 UTC 后记录。本次独立续作已核验实际状态，并确认当前主用户会话正在执行同一阶段。按用户明确去重要求保留已有评测，停止并行实现与启动；原监控器保持原状，未向原会话排队消息。

- 495/495 文件身份、manifest SHA、大小/mtime 与完成审计一致；475 个训练任务各显式 20 train＋5 val，共 9,500 train / 2,375 val / 1,000 test。跨角色完整指纹重复为零。五任务真实 CPU 读取证据在源身份重新核对后复用，本次没有重读全库 RGB。总占用快照 **173,183,780,407 B / 200,000,000,000 B**，不是历史峰值证明。
- Combination 六 rank **13/13**、Chain 六 rank **7/7**，均 `max_train_steps=null`，原训练进程退出。重新对完整终态全部成员做 SHA 核验，含 optimizer / scheduler / EMA / RNG / inference 权重。
- Chain 原保存的验证管理器选中**第6轮（zero-based 5）EMA**，SHA `70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e`；这不改变训练已完整跑完7轮的事实。主会话 CPU 严格加载通过，missing/unexpected 均空，normalizer 未拟合。
- 独立 CPU 全模型审计通过：selected 严格恢复 **967/967 tensor**；从最终 fullstate 按原 EMA 顺序重建，**967/967 与 latest 完全一致**。selected 与 latest 不同，不能用 final 替换验证优选。62.89秒，峰值 RSS 9.19GB，CUDA 未初始化。见[完整审计](../completed_chain_checkpoint_cpu_20261002/README.md)。
- 主会话启动正式 **10任务×50初态** 评测：launcher **749304**、worker **749305**、GPU **1**，原生 horizon550 / action horizon12。归属凭据为 `TS_BPP/log/2026-10-02/1257_chain_eval.launch_result.json`，parent 为 `/home/guanchenhao/log/2026-10-02/1257_chain_eval.command.sh`。05:00:15 UTC worker 存活，GPU约5486MiB，尚无完整成功率。远端结果：`/data/guanchenhao/ts_bpp/audit/formal_chain_eval_20261002_v1/result.json`。

CPU与评测的重复尝试均被已有输出的 no-clobber 保护拦截，未产生第二个作业；原始失败回执保留在 `*.transport.log`。确认具体主会话归属后停止同阶段工作，没有改共享 README、冻结源码、canonical、checkpoint 或 watcher。

本次仅新增本审计目录及 `completed_chain_checkpoint_cpu_20261002/`。曾创建的两个联合数据接口草稿在发现并行主会话后移到 `unvalidated_drafts/`，已离开实现和测试搜索路径；**没有测试、未部署、未宣称可训练**。精确文件列表与 SHA 见 `files.json`，迁移记录见 `drafts.json`。

下一步由活跃主会话验收500次结果，并继续可信W、joint workspace、在线runner和公平输入验证。TS正式训练仍未就绪，不用loss代替成功率，也不新增训练/定时器抢占同阶段。

[机器可读交接](handoff.json) · [远端全量状态](remote_snapshot.json) · [CPU选模结果](check_only.result.json) · [活跃评测身份](active_evaluation_snapshot.json)
