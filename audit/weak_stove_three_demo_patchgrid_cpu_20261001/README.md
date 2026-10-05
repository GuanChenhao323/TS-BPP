3 条固定 TRAIN stove 示范的 patch-grid CPU 工程检查已完成。不是 W 标签或效果成绩。

- demo_33 / demo_14 / demo_35：原始长度 79 / 89 / 86，r4、stride2 产生 36 / 41 / 40 个窗口，共 117 个。
- 真实缓存 generic CLIP（原 BPP deterministic 预处理），post-head 14×14 patches → 无重叠 4×4 区域均值 → 每相机 12,288 维；窗口 [N,3,12288]，before/change/after。没有把 CLS 改名为局部特征。
- 三条共 254 观测时刻 / 508 相机帧；18 个源观测数组 SHA 与旧 CLS 提取完全相同，source stat 未变。所有 NPZ 数组有限，远端及本地 loader 均通过；visibility=0/unreviewed，success=None，没有生成标签。
- 11:07:03–11:09:14 UTC，CPU 4 线程、131.365 秒、峰值 RSS 1,994,256,384 bytes。CUDA 前后未初始化，PID 1547971 已退出。
- 三份 NPZ+JSON+manifest 实际 32,070,884 bytes（约 32.07 MB，超过此前约20 MB预估）；仅镜像这些小特征和审计记录，没有复制 RGB/HDF5。
- feature_source_id: bd2c3faa787b1ec3fc721687c781c8cb13e868de2fb0d98f962f158351e6cbf6
- manifest SHA256: e951a27157effcc3aa202b2f651671aae049ff88f3f3809968a4c706343b7a52

固定输入沿用 ../weak_stove_three_demo_patchgrid_cpu_20261001.command.sh；环境/软件/耗时见同名前缀 .run.json；同步前旧脚本身份及依赖验证见 .preflight.json、.code_sync.json。

目录内 verification.json 是远端验收，consumer_validation.json 是镜像后逐数组验收，postflight.json 核实进程退出和源 stat，download_receipt.json 记录逐文件镜像 SHA。

局限：patch 已经过全图 self-attention，固定图像区域不是物体对应；区域均值仍可能丢失小接触细节。未校准 matcher 阈值、未运行质量配对或比较收益；旧 CLS 包及其协议 ID 保持不变。
