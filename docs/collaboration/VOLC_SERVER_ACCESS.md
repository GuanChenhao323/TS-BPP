# 火山引擎 8×A100 开发机：连接方法（反向 SSH 隧道）

> **当前可用 = 0414 + 1012（共 16 张 A100-80GB）**（2026-10-13 起，CMU 导师提供）。旧机器 VOLC（di-20261009…）的设置保留在下文。
> 三台的 `/mnt/data` 是**同一个火山 NAS**，`/mnt/data/gch/` 在各台机器上内容相同（数据只需搬一次）。

## 速查

| 名称 | 平台 SSH（不可用） | 隧道端口（A100 的 localhost） | 连接命令（LOCAL） | 主机名 | VOLC 侧隧道日志 |
|---|---|---|---|---|---|
| **0414**（主力） | `ssh -p 36002 root@115.190.60.96` | **22023** | `ssh -J guanchenhao@117.148.167.221 -p 22023 root@localhost` | di-20260414171222-n5wzl | `~/tunnel_0414.log` |
| **1012** | `ssh -p 13598 root@115.190.60.96` | **22024** | `ssh -J guanchenhao@117.148.167.221 -p 22024 root@localhost` | di-20261010174004-c6x4w（名字按用户叫法 1012） | `~/tunnel_1010.log` |
| VOLC（旧） | `ssh -p 20208 root@115.190.60.96` | 22022 | `ssh -J guanchenhao@117.148.167.221 -p 22022 root@localhost` | di-20261009220153-8pvmx | `~/volc_tunnel.log` |

0414 的隧道专用公钥（在 0414 的 `~/.ssh/id_volc_tunnel`，指纹 `SHA256:NAAJ/HbZeCH12yimCQKO1kVm3QAsMHu4oLT/0TyI5g8`）在 A100 上的授权行：
```
restrict,port-forwarding,permitlisten="localhost:22023",command="echo tunnel-only" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILkiCLAf2YYI2tNsBidXaP0J1wWt7d9yk1xd8RCNtKd1 tunnel-0414
```
0414 上的常驻隧道命令（WebIDE 终端运行；容器重启后需重跑）：
```bash
setsid nohup bash -c 'while true; do ssh -N -i ~/.ssh/id_volc_tunnel -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -R 22023:localhost:2222 guanchenhao@117.148.167.221; echo "reconnect $(date)"; sleep 10; done' > ~/tunnel_0414.log 2>&1 < /dev/null & sleep 8; cat ~/tunnel_0414.log
```
1012 的隧道公钥指纹 `SHA256:XSvE9pRMztqy/5SarS43Cb3cTIR1WS2mrTN/7RcIrVk`，A100 授权行：
```
restrict,port-forwarding,permitlisten="localhost:22024",command="echo tunnel-only" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGExdeGd2YpM8JSoWgYODpCW4Vid8iSi0uopq5SwkbuB tunnel-1012
```
1012 上的隧道命令同 0414，只把 `-R 22023` 换成 `-R 22024`、日志换成 `~/tunnel_1010.log`。**易错点**：在某台机器上运行了别台的命令（端口不对）会报 `remote port forwarding failed for listen port …`，因为 A100 上每把隧道钥匙只允许自己的端口；先 `pkill -f "<错端口>:localhost:2222"` 再运行正确的命令。

A100 → 火山机器的数据传输专用钥匙：A100 上 `~/.ssh/id_a100_volc`（注释 `a100-to-volc-transfer`），已加入 0414 与 1012 的 root authorized_keys；在 A100 上：`rsync -a -e "ssh -i ~/.ssh/id_a100_volc -p 22023" <src> root@localhost:/mnt/data/gch/<dst>`。

0414 配置：8×A100-SXM4-80GB、112 CPU、1.8 TB 内存、Ubuntu 24.04、Python 3.12 `/opt/venv/houmo`；根分区 47 GB；数据放 `/mnt/data/gch/`。
新机器重复下文 §3 的四步即可，只需**每台机器用不同的隧道端口**（22022、22023、22024……）并在 A100 的授权行里写对应的 `permitlisten`。
注意：用户发来截图时，公钥用指纹核对（把抄写的公钥算 `ssh-keygen -lf` 指纹，与截图中的指纹比对；I/l/1、O/0 易混）。

建立：2026-10-13。适用对象：用户本人、SSH 执行代理（Claude Code）、以后接手的任何人。
本文件不含任何密码或私钥；私钥只存在于各自机器的 `~/.ssh/` 下。

## 0. 三台机器

| 代号 | 是什么 | 地址 / 登录 | 说明 |
|---|---|---|---|
| **LOCAL** | 用户的 Windows 电脑（运行 Claude Code） | — | 有私钥 `~/.ssh/id_ed25519`（注释 `claude-ksp7`） |
| **A100** | 临时租用的 8×A100 服务器（与其他用户共享） | `ssh guanchenhao@117.148.167.221`（端口 22） | 公网可直连；作**跳板机** |
| **VOLC** | 火山引擎「机器学习平台 → 开发机」，8×A100-SXM4-80GB（CMU 导师 × 清华合作） | 主机名 `di-20261009220153-8pvmx`，用户 `root`，sshd 端口 2222 | 公网**进不来**，但**能出网** |

VOLC 配置：8×A100-80GB、112 CPU、1.8 TB 内存、Ubuntu 24.04、Python `/opt/venv/houmo/bin/python`（无 conda）。
磁盘：根分区 `/` 只有 20 GB（勿放数据）；**`/mnt/data` 是火山 NAS（约 9.5 PB 可用），所有东西放在 `/mnt/data/gch/` 下。**

## 1. 为什么不能直接 SSH

平台页面显示「SSH连接 ON，监听端口 2222，公网调用端口 20208」，对应 `ssh -p 20208 root@115.190.60.96`，但实测连不上：
- 从 A100 发起：TCP 连接直接超时（端口在公网上不可达）。
- 从 LOCAL 发起：报 `Connection timed out during banner exchange / Connection to UNKNOWN port 65535`。那是本机代理/VPN（TUN 模式）先接下了
  TCP，实际也没连到 VOLC。
- 原因：开发机所在资源组「负载网络配置」的私有网络 / 子网 / **安全组全为空**，用户也无权添加安全组 → 公网端口映射未生效。
- 在 VOLC 内（WebIDE 终端）确认过：sshd 在 `0.0.0.0:2222` 正常监听；平台「SSH公钥」框填的公钥已写入 `/root/.ssh/authorized_keys`；
  **出网正常**（`curl https://www.baidu.com` 返回 200，出口 IP 115.190.60.96）。

结论：进不来、出得去 → 让 VOLC **主动**连到 A100，开一条**反向隧道**。

## 2. 隧道原理

```
LOCAL ──ssh──▶ A100 (117.148.167.221:22) ──▶ A100 的 127.0.0.1:22022 ══反向隧道══▶ VOLC 的 localhost:2222 (sshd)
                                                     ▲
                    VOLC 上常驻：ssh -N -R 22022:localhost:2222 guanchenhao@117.148.167.221
```
- VOLC 以 A100 上的 `guanchenhao` 账户发起一条 SSH 连接，并用 `-R 22022:localhost:2222` 请求 A100 在**它自己的 localhost:22022**
  上监听；发到这个端口的连接被原路送回 VOLC 的 2222（sshd）。
- 之后任何能登录 A100 的人，用 `ssh -J`（跳板）连 `localhost:22022`，就等于连 VOLC 的 sshd。VOLC 的 sshd 仍然要求自己的公钥认证。
- 22022 只绑在 A100 的 127.0.0.1 / ::1（sshd 默认 `GatewayPorts no`），公网访问不到。

## 3. 一次性设置（已于 2026-10-13 完成，记录在此以便重建）

### 3.1 在 VOLC 的平台页面（开发机 → SSH公钥）
在「SSH公钥」框中另起一行加入 LOCAL 的公钥（保存后平台会写进 VOLC 的 `/root/.ssh/authorized_keys`）：
```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINCeCyrmZ7/5LFpZ7ixBtg8Nx4K/oFrUxASkfbFoe5FG claude-ksp7
```

### 3.2 在 VOLC（WebIDE 终端）生成隧道专用密钥
```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_volc_tunnel -C volc-tunnel -q && cat ~/.ssh/id_volc_tunnel.pub
```
得到（指纹 `SHA256:4YRktkSqCIlyV1lj2pJceyLiqqU5e0LCc3jGRy5fU5Y`）：
```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIApTasUGQG3334f+1tEPFpdvXADJgXCR/urFNGLkptuf volc-tunnel
```

### 3.3 在 A100 上授权这把隧道密钥（**带限制**）
在 `guanchenhao@117.148.167.221:~/.ssh/authorized_keys` 末尾加一行（原文件已备份为 `authorized_keys.bak_<时间>`）：
```
restrict,port-forwarding,permitlisten="localhost:22022",command="echo tunnel-only" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIApTasUGQG3334f+1tEPFpdvXADJgXCR/urFNGLkptuf volc-tunnel
```
含义：`restrict` 关掉 pty / agent / X11 / 端口转发 / rc；`port-forwarding` 重新允许转发；`permitlisten` 只允许在 `localhost:22022`
上做 `-R` 监听；`command` 强制命令——即使拿到这把私钥，也只能建这一条隧道，不能在 A100 上开 shell 或执行命令。
（注意：曾加过 `permitopen="none:0"`，它是非法选项，会让 sshd **整行作废**、表现为 Permission denied；已删除。）
A100 为 OpenSSH 9.6p1，sshd_config 未禁用转发。

### 3.4 在 VOLC（WebIDE 终端）启动常驻隧道
```bash
ssh-keygen -lf ~/.ssh/id_volc_tunnel.pub; setsid nohup bash -c 'while true; do ssh -N -i ~/.ssh/id_volc_tunnel -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -R 22022:localhost:2222 guanchenhao@117.148.167.221; echo "reconnect $(date)"; sleep 10; done' > ~/volc_tunnel.log 2>&1 < /dev/null & sleep 8; cat ~/volc_tunnel.log
```
- `setsid nohup`：脱离 WebIDE 终端，关掉终端隧道也不断。
- `while true … sleep 10`：断线 10 秒后自动重连。`ServerAliveInterval=30 / CountMax=3`：约 90 秒发现死连接。
- `ExitOnForwardFailure=yes`：如果 22022 被占（例如旧连接还没释放），本次失败退出，循环 10 秒后重试。
- 日志 `~/volc_tunnel.log`：只有 "Warning: Permanently added …" 或为空 = 正常。

## 4. 日常使用

### 从 LOCAL 连 VOLC
```bash
ssh -J guanchenhao@117.148.167.221 -p 22022 root@localhost
```
可写进 LOCAL 的 `~/.ssh/config`：
```
Host a100
    HostName 117.148.167.221
    User guanchenhao
Host 0414
    HostName localhost
    Port 22023
    User root
    ProxyJump a100
Host 1012
    HostName localhost
    Port 22024
    User root
    ProxyJump a100
Host volc
    HostName localhost
    Port 22022
    User root
    ProxyJump a100
```
之后 `ssh volc`、`scp file volc:/mnt/data/gch/`、`rsync -e ssh … volc:/mnt/data/gch/` 都可用。

### 在 A100 与 VOLC 之间传数据
在 A100 上直接：`rsync -a -e "ssh -p 22022" <源> root@localhost:/mnt/data/gch/<目标>`
（需要 A100 上 guanchenhao 的私钥被 VOLC root 授权；否则从 LOCAL 用 `-J` 中转，或在 VOLC 上把 A100 公钥加进 authorized_keys。）

### 检查隧道
- A100 上：`ss -ltn | grep 22022`，看到 `127.0.0.1:22022 LISTEN` = 隧道在。
- VOLC 上：`cat ~/volc_tunnel.log`；`pgrep -af "22022:localhost:2222"`。

## 5. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| `ssh -J … -p 22022` 报 `Connection refused` | 隧道不在。VOLC 容器重启 / WebIDE 实例被平台回收会清掉后台进程 → 在 WebIDE 里重跑 §3.4 那条命令 |
| VOLC 的 `~/volc_tunnel.log` 里 `Permission denied (publickey,password)` | A100 上那行 authorized_keys 被改坏或删掉（检查 §3.3 的选项是否合法、公钥是否完整） |
| `remote port forwarding failed for listen port 22022` | A100 上 22022 被旧连接占着；等 1–2 分钟（ServerAlive 超时）或在 A100 上 `ss -ltnp | grep 22022` 查占用 |
| 连上 VOLC 但 `Permission denied` | LOCAL 公钥不在 VOLC 的 `/root/.ssh/authorized_keys`（平台「SSH公钥」框被改动后会重写该文件）→ 重新加 §3.1 |
| VOLC 重建后 `~/.ssh/id_volc_tunnel` 丢了 | 重做 §3.2，并把**新**公钥替换 A100 上 §3.3 那一行 |

## 6. 安全说明与撤销
- 隧道密钥在 A100 上只能做一件事：在 A100 的 localhost:22022 上监听反向转发；不能登录 A100、不能执行命令、不能做 `-L` 转发到其他地址
  之外的事（`restrict` 默认关闭）。
- 22022 只在 A100 本机可达；A100 上的其他用户理论上可连到这个端口，但 VOLC 的 sshd 仍要求 VOLC 授权的公钥。
- **撤销**：删除 A100 `~/.ssh/authorized_keys` 中 `volc-tunnel` 那一行；在 VOLC 上 `pkill -f "22022:localhost:2222"`（先杀外层 while 循环所在的
  bash：`pkill -f "while true; do ssh -N -i"`）。

## 7. 存储约定
- 代码、数据、环境、checkpoint、日志全部放 `/mnt/data/gch/`（`code/`、`data/`、`envs/`、`runs/` 等）。
- 根分区 `/` 只有 20 GB，不要往里写大文件（pip 缓存也指向 `/mnt/data/gch/cache`）。

## 8. 大批量传数据：打包压缩 + 三条隧道并行（2026-10-13 起的标准做法）

**不要**用 rsync 直接同步大量小文件（conda 环境约 9.4 万个文件：每个文件的 NFS 创建 + 隧道往返 → 只有约 3 MB/s）。
标准做法（脚本在仓库 `tools/migrate/`，A100 上的工作目录 `/data/guanchenhao/ts_bpp/migrate/pack/`）：

1. `mkjobs.py <工作目录>`：按优先级列出要搬的目录，大目录按字节均衡拆成若干份，每份写一个 tar 清单
   （排除 `__pycache__`、`training_state`、`*.lock` 等），输出 `jobs.tsv`。
2. 每条隧道起一个（或两个）worker：`packship.sh <端口>`，端口 **22022（旧 VOLC）/ 22023（0414）/ 22024（1012）**。
   worker 用 `mkdir claims/<job>` 原子领取任务，执行
   `tar -C 源 --no-recursion -cf - -T 清单 | zstd -T16 -3 | ssh -p 端口 root@localhost "cat > /mnt/data/gch/pack/<job>.tar.zst"`，
   传完后让对应火山机器**后台**解压：`setsid nohup sh -c 'zstd -dc … | tar -C 目标 -xf - && rm 包 && date > <job>.done' &`
   （只把解压放后台；写成 `a && b && nohup … &` 会让整串进后台、ssh 会话挂住、worker 卡死）。
3. 三台火山机器挂同一个 NAS，所以任何一条隧道传到的东西所有机器都能看到。

注意事项：
- 火山机器没装 zstd：用 A100 拷过去的 `/mnt/data/gch/bin/zstd`（v1.5.5，两台都能跑）。
- 新端口第一次从 A100 连：先 `ssh-keygen -R "[localhost]:端口"`，再带 `-o StrictHostKeyChecking=accept-new`，否则全部任务报
  `Host key verification failed`。
- 平台会重写 root 的 `authorized_keys`：把 `claude-ksp7` 和 A100 的传输钥匙 `a100-to-volc-transfer` 都写进各机器页面的「SSH公钥」框：
  ```
  ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINCeCyrmZ7/5LFpZ7ixBtg8Nx4K/oFrUxASkfbFoe5FG claude-ksp7
  ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOtLSIoku72mptdJ0DU+j7HhOk6SfTrkOhnh921/f0/u a100-to-volc-transfer
  ```
- 实测（2026-10-13）：conda 环境 zstd -3 压缩 2.3×、canonical hdf5 约 3×；单隧道 6–16 MB/s（压缩后），三条隧道并行合计约
  **21 MB/s 线上 ≈ 50 MB/s 原始数据**（对比：rsync 两条隧道不压缩 14 MB/s；火山机器自己的外网 < 1 MB/s）。
- 进度：A100 上 `tail worker_<端口>.log`；火山机器上 `ls /mnt/data/gch/pack/`（`*.part` 传输中、`*.tar.zst` 解压中、`*.done` 完成）。
