# 2026-10-01 改动与核验

本轮没有改动上游 BPP 模型、训练器、环境或已有权重。原仓库的工作树变化与开始时一致。优先级已按用户问题明确为复用官方内容，见 [复用决定](bpp_reuse_decision_20261001.md)。

## 代码与测试文件

| 新增文件（相对于 TS_BPP） | 改动 |
|---|---|
| `implementation/tsbpp/prompt_tokenizer.py` | 按引用共享原 encoder、相机 ViT 和 projection；新增区域/本体/动作 tokens。有效 mask、来源时间和真实终端观测由调用方显式提供。 |
| `implementation/tsbpp/prompt_structure.py` | 从 context 预测离散边界；从 gate 选择的 local payload 聚合有序状态和交互证据。空证据显式无效；不以全局 context 替代。 |
| `implementation/tests/test_prompt_tokenizer.py` | 11 项：共享/不重初始化、CLS 逐位一致、padding、时间精度、梯度及 tokenizer→structure→原生 lookup 合成集成。 |
| `implementation/tests/test_prompt_structure.py` | 12 项：预测边界、证据隔离、terminal、有序记忆、可变长度、空证据和梯度路径。 |
| `tools/summarize_libero_canonical.py` | 只读已发布 manifest 和文件 stat，核查配额、任务覆盖及存储统计。 |
| `tools/check_native_policy.py` | 已知检查点的原生配置严格加载、真实 train batch 前向检查；不训练、不拟合 normalizer、不创建 replay cache。使用 GPU 前检查 graphics/compute 进程、利用率和显存。 |

更新 `README.md`；新增 `research/bpp_reuse_decision_20261001.md`、`research/canonical_progress_and_contract_20261001.md` 和本文件。上述两个模型模块、两个测试及复用入口已同步至 `/home/guanchenhao/TS_BPP` 并核对 SHA，记录为 `audit/code_sync_20261001.json`；后续文档同步单独记录。

## 检查结果和边界

- 本地既有 `.conda/envs/bpp-cu128/bin/python`：implementation **71/71**、tools **56/56**，exit 0。命令和代码 hash 在 `audit/validation_20261001.json`。新 tokenizer 的精确 CLS 对照使用小型随机 timm CLIP；完整预训练新 tokenizer 尚未做真实数据前向。
- 远端 `/data/guanchenhao/envs/bpp-cu128/bin/python`，PyTorch 2.8.0+cu128，`PYTHONPATH=/home/guanchenhao/BPP:/home/guanchenhao/TS_BPP/implementation`。`LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config`，`HF_HOME=/data/guanchenhao/hf_cache`，HF 离线；`XDG_CACHE_HOME=/data/guanchenhao/xdg_cache`、`TORCH_HOME=/data/guanchenhao/torch_cache`、`MUJOCO_GL=egl`。没有改全局配置或安装包。
- 原生策略真实 batch 检查：`audit/native_policy_interface_v5_20261001.json`，完整命令、输入和检查点 SHA 均在其中。自身原 LIBERO-130 检查点，非作者 Gen 权重；原模型配置无覆盖，strict loading 无缺失/额外键。真实 open-top-drawer train batch，FP32 权重/BF16 autocast，loss/预测全有限，预测 `[1,16,10]`。forward 1.088 秒，峰值 allocated 3,204,609,536 bytes；**该数字只是一条无梯度推理的显存，不能用于决定训练双进程容量**。未进行仿真成功率评测。
- 原生检查器最初试图跳过预训练初始化，触发上游 `pretrained=False` 的 Conv2d 初始化限制，已撤销这一覆盖，沿用原配置与已有缓存。后续修正检查器把本机原生导入后的 4 MiB、无 PID/零利用率状态误判为作业占用的问题；最终规则只允许无进程/零利用率且 ≤8 MiB 的空闲开销，任何外来 PID 均拒绝。8 项模拟检查通过。早期失败记录保留在远端同名前缀无版本后缀及 v2–v4 文件中，没有改上游来绕过失败。
- 固定发布快照 396/495 配额通过；四类训练来源 8 文件/200 demo 的关节偏移扩展核验通过，详见独立报告。最新后台检查 02:24:56 UTC 为 401/495，采集器和原检测器仍在运行，没有创建新定时器。

## 新增审计记录

`audit/canonical_progress_20261001.json`、`audit/canonical_storage_20261001.json`、`audit/libero_joint_time_extension_20261001.json`、`audit/libero_joint_time_extension_20261001.command.json`、`audit/libero_checkpoint_availability_20261001.json`、`audit/validation_20261001.json`、`audit/native_policy_interface_v5_20261001.json`、`audit/code_sync_20261001.json`。

## 仍未完成

真实 RGB/action 时间契约、可信边界/效果弱监督、每个任务数量设置的跨 demo 采样、TS-BPP 全策略/optimizer/EMA/checkpoint/runner 接入及泛化实验。动作边界可能落在稀疏观测之间；状态窗口覆盖率与阈值需要用允许的开发数据验证。当前代码不填造终端观测或标签，也不把合成测试成功当成科研假设成立。
