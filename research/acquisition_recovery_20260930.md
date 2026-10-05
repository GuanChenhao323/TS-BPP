# LIBERO 采集传输截短与恢复记录

2026-09-30 实际恢复了 `acquire_gen25_full_20260930` 的下载中断；未改变 495 文件计划或 200 GB 分类上限，未删除 canonical，未启动训练或 GPU 任务。

## 原因与证据

- 原进程 PID 228139 已退出，远端 status 为 `stopped_with_error`，失败前已提交或复用 5/495 个 canonical。历史状态已独占保存为 [failure_status.json](../audit/acquire_gen25_full_20260930.failure_status.json)。
- 失败任务为 `libero_spatial_selected_combinations_view/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5`。
- 固定源大小为 **748,271,833 B**；09:51:11 UTC 检查到远端 `.part` 仅 **142,269,721 B**，其 SHA-256 为 `fcea0e218ad8c1cd881f4193a8729efe44a347612a77a041afcf525a1de29d14`。这个部分文件哈希不能与完整源哈希作等值比较。
- 旧代码在 HTTP 分块 `read(4 MiB)` 提前返回 EOF 后，将 `received != expected` 与完整 SHA 错误合并报成 `Size or SHA-256 mismatch`。本次实际命中的是长度不足；尚未执行完整文件校验。
- 本机 `/usr/lib/python3.10/http/client.py:455` 的 `HTTPResponse.read(amt)` 确认：指定读取长度时，底层 EOF 可关闭连接并返回空字节，不必抛出 `IncompleteRead`。旧下载器把该 EOF 当作一次传输结束，缺少同次调用内的有限 Range 续传。

可以确认 HTTP 响应体提前结束；现有日志不足以进一步区分源站、代理或网络链路中哪一层导致截短。

## 最小修复与测试

仅改 [download_probe_files.py](../tools/download_probe_files.py)，新增 [test_download_probe_files.py](../tools/test_download_probe_files.py)。

下载器对短响应体、有限种临时 HTTP 状态和网络读错误最多尝试 4 次，间隔 2/4/8 秒；每次在关闭 SFTP writer 后读取真实已落盘长度，再从该偏移续传。206 响应必须具有匹配的 Content-Range 起点、终点和总大小。零字节 `.part` 可续写；超出批准大小的数据不会写入。真正的完整文件 SHA 错误立即停止并保留 partial，不用自动重试掩盖。

全部数据补齐后仍读取远端完整文件计算 SHA-256，与固定清单一致才无覆盖 rename 到源文件路径。返回记录增加 HTTP 尝试次数和中断原因。没有在 pipelined writer 未关闭时调用同一 SFTP 连接的 stat/read。

```bash
python -B -m unittest discover -s TS_BPP/tools -p test_download_probe_files.py -v
python -B -m unittest discover -s TS_BPP/tools -p test_acquire_libero.py -v
```

结果：9 项下载故障测试和 12 项采集事务测试全部通过。覆盖短响应续传、既有/零字节 partial、错误 Range、真实完整 SHA 错误、有限尝试耗尽、503/404、完整 partial 和超量响应。

## 实际恢复状态

新运行：**`acquire_gen25_resume1_20260930`**，本地 PID **248424**。

- [启动记录](../audit/acquire_gen25_resume1_20260930.launch.json) 包含实际命令、代码哈希、历史 partial 大小与哈希。
- [持续日志](../audit/acquire_gen25_resume1_20260930.log)。远端进度：`/data/guanchenhao/ts_bpp/audit/acquire_gen25_resume1_20260930.json`。
- 计划 SHA-256 保持 `6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712`，仍为全部 495 文件。
- 09:56:30 UTC：前 5 个 canonical 已校验后复用，原 partial 从 142,269,721 B 增至 192,470,297 B，确认从已有内容续传。
- **09:57:32 UTC：文件已补齐 748,271,833 B，完整远端 SHA-256 通过，匹配 `7ff1ee60447875c152d8c7819f499d23dbc0eb4d4bf045225d5d87a2cdad99bd`；随后进入 `converting_and_verifying`。** 这同时验证了原 partial 的内容与最终固定源一致。

此时间点运行仍在继续，完成数仍为 5；本记录不声称该任务 canonical 已提交或全部采集已完成。后续状态由主流程的定时检测继续跟踪。
