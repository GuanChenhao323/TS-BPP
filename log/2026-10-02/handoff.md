# 2026-10-02 TS-BPP 交接

记录者：本次 Codex 主会话。北京时间 12:47 后核查；精确核查时间和完整回执见同目录 `status.json`。本次用户要求建立按日期日志、说明已做事项与下一步。

## 当前结果

| 实验 | 训练 | 策略评测 |
|---|---|---|
| 共同预算 BPP Combination，seed0 | 13/13 epochs 完成 | **303/500，60.6%** |
| 共同预算 BPP Chain，seed0 | **7/7 epochs，全部六个 rank 完成** | **尚未执行，成功率未知** |
| 作者 seed2 Combination 检查点 | 使用已发布权重 | 392/500，78.4%，仅作者参考 |
| 作者 seed2 Chain 检查点 | 使用已发布权重 | 434/500，86.8%，仅作者参考 |
| TS-BPP 新方法 | 代码／CPU 工程验证已有，正式训练未完成 | 无正式成绩 |

Chain 于 **10月2日 01:02:43（北京时间）**结束，30,478 次梯度更新，六个 worker 与 launcher 已退出。最终完整状态：

`/data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001/training_state/epoch_000007`

latest 权重 SHA256：`3dbc17d0b86b9b496ddb981a125ee21281c1e66b0b8b34f482ea80362cad31b7`。**latest 不自动等于验证最优；下一评测必须由原入口按保存的验证 loss 选择。** progress 中最后一批 observed_loss 不是完整验证均值，也不是任务成功率。

当前保存的验证优选文件为 `checkpoints/epoch=0005-val_loss=0.013544.ckpt`（零起算 epoch5，即第6轮），与 latest 分开。这里只核对文件存在，不替代评测入口对内部 epoch／验证管理器／EMA 的严格检查。04:48:37–04:49:11 UTC 的本次只读复核已重新检查两套完整训练状态与权重哈希，通过；项目占用 **173.184GB／200GB**。GPU快照全部空闲，但下一次启动前仍须重新检查。

Combination run 为 `bpp_r1_combination164_13epochs_seed0_20261001`；完整评测：`/data/guanchenhao/ts_bpp/audit/formal_combination_eval_20261001_v1/result.json`，SHA `2f5bc96ed73ee1b84581d5825581fe8308a37a6dad7ca7d1d9fcf93ce2dc6dd0`。10 个任务成功次数依次为 28、29、31、46、46、1、17、24、49、32，均为50次试验，无删除难任务。

## 为什么训练结束后没有接着评测

本地既有检测器仍记录 `watching`，并检测到 Chain 完成；但完成事件的自动续作已失败10次。最新已读 `automatic_continuation_20261002T034215_355123Z.jsonl` 明确报告调用额度耗尽，事件 exit_code=1。这是续作执行失败，不是训练失败，也不是已开始后续实验。不能把“已排队／定时检测正常”写成“科研自动继续成功”。本次没有修改或重建检测器。

旧 `TS_BPP/README.md` 部分内容停留在 Chain 初始化；本日志及新的只读回执优先。接手先复查进程和结果目录，防止重复评测。旧评测 SSH relay 曾在实际评测退出后停留，本次不依赖该 PID 判断实验完成。

## 下一步，按此顺序执行

1. **补齐 Chain 正式基线评测。** 复用 `tools/evaluate_formal_bpp.py`，先 CPU `--check-only`，核对验证选模／EMA、strict state_dict、normalizer 和全部 TEST prompt，再在空闲 GPU 上评测固定10任务×50初态。结果写新目录，不重训、不用 TEST 选 checkpoint。可执行 CPU 命令见 `chain_eval_cpu_check.sh`，本次日志整理未执行它。
2. **并行推进新方法的数据与工程接线。** 从已实现的 `canonical_joint_batch.py` 接入正式 joint workspace／在线 LIBERO runner；复用现有 VGGT组件、BPP backbone、decoder、UNet。完成真实全模型反传、最长 prompt 显存与吞吐、optimizer／EMA／checkpoint 重载验证。小批次只判断代码正确性，不评价方法成绩；正式训练仍完整13／7 epochs。
3. **先验收监督，再开 TS 正式大训练。** 按实验文档 E5 做训练域内至少30任务、分原语／视角的独立质量参照与 W precision／coverage检查；固定观测规则，不把 privileged contact／predicate 直接改名为 W 标签。官方成功示范声明可记录为来源前提，不等于每个窗口的完成标签。当前真实特征质量仍 unknown；不能填1绕过资格门。
4. **补足真实失败→纠正数据和必要信息对照。** 先诊断保存的重抓失败过程、验证原控制器适用范围，再按 D4 形成多任务连续成功恢复轨迹，保留所有失败；不可 reset 后拼接成恢复。训练／评价同纠正数据的 BPP 对照，补齐兼容 prompt 对与 `L_inv`。TS 独立真实终帧增加输入，需要匹配终帧对照，不能仅凭同为1Hz就声称公平。
5. **跑新方法完整训练与直接实验。** 满足数据、监督、端到端工程验收后，再跑 TS-BPP 全周期、多 seed 和消融；先检验失败后重新定位／恢复、必要信息变化敏感性及冗余路径变化稳定性，再做任务数量曲线。不能只拿训练 loss 或少数任务证明 CVPR 贡献。

上述1是直接可继续的实验；2与3可同步进行。不能把3的科学证据缺口隐藏到预处理里。若 W 在正确时序／角色／视角检查后仍达不到质量门槛，再拿真实对比与成本向用户提出 W/P 或方法调整，不自行换监督设定。

## 可复用代码与证据

- `implementation/tsbpp/{prompt_tokenizer,selection,prompt_structure}.py`：a′。
- `implementation/tsbpp/{history_features,evidence,belief,structured_runtime,stage_lookup}.py`：b′和检索控制。
- `implementation/tsbpp/{canonical_joint_batch,structured_training}.py`：数据／联合接口；数据适配已有真实CPU验证，正式workspace尚缺。
- `research/structured_modules_20261001.md`、`research/vggt_source_alignment_20261001.md`：实现范围／原始来源。
- `research/eval_and_weak_progress_20261001.md`、`research/weak_release_success_evidence_20261001.md`：检查结果与科学限制；以证据索引标明本地／远端存在性，不假定所有本地说明都已同步。

现有 Python：`/data/guanchenhao/envs/bpp-cu128/bin/python`，Torch 2.8.0+cu128；不需重新核对／安装 CUDA。冻结源码在 `/home/guanchenhao/TS_BPP/run_sources/<run_id>`，不得用当前开发目录覆盖它。数据／输出、资源上限与跨 AI 接手规则见上级 README。

**文档可访问性修正：**本次只读索引发现两份原始方案在远端 `TS_BPP/` 顶层不存在。现随日志提供 `../references/` 的两份原文副本，SHA与本地源一致；其他 AI 不必凭历史摘要重建方法。部分历史研究说明／测试摘要也仅在本地，`evidence_index.json` 已明确标注缺失或版本差异，没有把它们伪报为已同步。
