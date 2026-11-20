# 服务器连接与日常操作速查（A100 / 0414 / 1012 / 1010）

> 写于 2026-10-15，由 SSH 执行代理整理，供用户和后续接手的代理使用。
> 隧道的原理和从零重建步骤见同目录 `VOLC_SERVER_ACCESS.md`；本文件只讲"现在怎么连、怎么用"。
> 本文件不含任何密码或私钥。私钥只存在于各台机器的 `~/.ssh/` 下。

## 当前有效连接 — 2026-11-19 验证

本节优先于下方历史记录。检查时间为 2026-11-19 23:13–23:15（America/New_York），对应 UTC 2026-11-20 04:13–04:15。全程只读，未启动训练或评测。

### 节点与登录

- **0414**：`di-20260414171222-n5wzl`，经 A100-server 的 `root@localhost:22023` 登录。
- **1012**：`di-20261010174004-c6x4w`，内网地址 `10.208.165.35:2222`，经 **0414 转发**实测登录成功。
- **1010**：用户确认已关机，不再作为当前计算节点。
- **旧 `22024` 隧道当前指向 0414**：与 `22023` 返回的 hostname、machine-id 和八张 GPU UUID 全部相同。禁止继续将该端口视为 1012。
- 1012 公网入口 `115.190.60.96:13598`：本地连接被关闭；A100-server 直连超时。本次有效路径为下方经 0414 转发的命令。

先从本地进入 A100-server：

```bash
ssh guanchenhao@117.148.167.221
```

然后登录 0414：

```bash
ssh -o BatchMode=yes -o ConnectTimeout=12 \
  -i ~/.ssh/id_a100_volc -p 22023 root@localhost
```

或在 A100-server 上经 0414 转发登录 1012，私钥保留在 A100-server：

```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 \
  -o 'ProxyCommand=ssh -o BatchMode=yes -o ConnectTimeout=12 -i ~/.ssh/id_a100_volc -p 22023 root@localhost -W %h:%p' \
  -i ~/.ssh/id_a100_volc -p 2222 root@10.208.165.35
```

### 共享目录与 BPP 权重

两节点的 `/mnt/data` 均挂载同一 NFS4 存储源：

```text
cnbj3a24d7730f82.13f3mi5ii7myo3n6nu4n0cf1s.nas.ivolces.com:/
```

两端均可访问 `/mnt/data/renbingcheng/ts_bpp`（新项目）和 `/mnt/data/gch/home_guanchenhao/BPP`（原生代码）。新项目 `results/` 本次检查为空；历史权重仍位于 `/mnt/data/gch/data_guanchenhao/ts_bpp/`。下表路径相对此历史根目录，均已核对文件大小并读取文件头：

| 权重 | 相对路径 | 大小（bytes） |
|---|---|---:|
| 作者 Chain 推理版 | `models/author_libero_gen/liberogen_goal_chain_behavior_prompting.inference_only.ckpt` | 2764441585 |
| 作者 Combination | `models/author_libero_gen/liberogen_spatial_combination_behavior_prompting.ckpt` | 6915257998 |
| 自训 R1@256 Chain | `runs/k9_bppr1_256_chain/checkpoints/epoch_0007_ema.ckpt` | 2767166615 |
| 自训 R1@256 Combination | `runs/k9_bppr1_256_comb/checkpoints/epoch_0013_ema.ckpt` | 2765520983 |
| BPP 增广版 | `runs/k11G_bpp_aug7/checkpoints/epoch_0007_ema.ckpt` | 2775686487 |

本轮验证范围为文件存在且可读，未完整加载模型或核对内容哈希。作者 Chain 历史评测使用的完整 `.ckpt` 当前未见于该作者权重目录；现存推理版与历史文件的等价性、续训状态未在本轮验证。

### GPU 瞬时快照

两节点均为 8 张 A100-SXM4-80GB。此表仅记录检查时的状态，启动任务前必须重新检查占用与使用权限。

| 节点／时间（America/New_York） | GPU 0 显存 | GPU 1–7 显存 | GPU 利用率 |
|---|---:|---:|---|
| 0414／2026-11-19 23:13 | 503 MiB | 各 2 MiB | 全部 0% |
| 1012／2026-11-19 23:15 | 664 MiB | 各 8–10 MiB | 全部 0% |

两节点 GPU 0 均有计算进程，进程名在当前容器显示 `[Not Found]`；1012 该进程占约 646 MiB。GPU 1–7 当时未列出计算进程。利用率为零不代表已有进程释放了资源。

---

## 历史验证 — 2026-10-24 (cvpr-v12)

> 以下连接、节点状态和路径记录仅作历史参考；当前操作使用顶部 2026-11-19 验证说明。


This verification applied on 2026-10-24; the 2026-11-19 verification above supersedes it.

- Local Mac → `guanchenhao@117.148.167.221` (A100): public-key login succeeded.
- A100 → `root@localhost:22023` with `~/.ssh/id_a100_volc`: login succeeded; hostname `di-20260414171222-n5wzl` (0414).
- A100 → `115.190.60.96:51687`: connection timed out. A100 → `10.208.165.29:2222` directly also timed out; neither reached authentication.
- A100 → 0414 → `root@10.208.165.29:2222`: public-key login succeeded; hostname `di-20261009220153-8pvmx` (1010). The public endpoint above has not been verified to identify the same instance. The historical 1010 reverse-tunnel port 22022 was not retested.

From A100, use the verified inner connection (the private key remains on A100):

```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 \
  -o 'ProxyCommand=ssh -o BatchMode=yes -o ConnectTimeout=12 -i ~/.ssh/id_a100_volc -p 22023 root@localhost -W %h:%p' \
  -i ~/.ssh/id_a100_volc -p 2222 root@10.208.165.29
```

**Shared code storage:** 0414 and 1010 both mount the same NFS export at `/mnt/data`.
On both hosts, `/home/guanchenhao/BPP_cvpr` resolves to `/mnt/data/gch/home_guanchenhao/BPP_cvpr`.
The README has the same inode (`10696049545214600`), size (5408 bytes), modification time and SHA256
(`7a004ca70771b1623c0126b153332faacc42e2b5a201065c0012fbd14ee1821e`) on both hosts.
Thus the historical statement that 1010 lacks the `/home/guanchenhao` alias is outdated; its `/data/guanchenhao` alias was not rechecked here.

Upload a code revision once to a new checkout on this shared NAS; both machines can read it without a second copy.
For cvpr-v12, a proposed path is `/mnt/data/gch/home_guanchenhao/BPP_cvpr_v12` (not deployed by this verification).
Keep a shared checkout unchanged while jobs use it; create separate worktrees for concurrent code changes.
Each independent experiment needs its own run/output directory, even across machines, because those directories are shared too.
Processes, GPU allocation, container-local dependencies and `/dev/shm` caches remain host-specific and must be checked on each host.

---

## 1. 历史机器一览（2026-10-15，当前连接见顶部）

| 叫法 | 是什么 | 主机名 | 怎么进（A100 上的隧道端口） | 平台页面的公网 SSH（不可用，只用来对号） | GPU / CPU | 现状 |
|---|---|---|---|---|---|---|
| **LOCAL** | 用户的 Windows 电脑（运行 Claude Code） | — | — | — | — | **唯一有 GitHub 凭据的地方**；私钥 `~/.ssh/id_ed25519`（注释 `claude-ksp7`） |
| **A100** | 租用的共享服务器 | `A100-server` | 公网直连：`ssh guanchenhao@117.148.167.221` | — | 8×A100，112 CPU | 跳板机 + 小任务；`/data` 已用 95%，别放大文件 |
| **0414** | 火山开发机（主力） | `di-20260414171222-n5wzl` | **22023** | `ssh -p 36002 root@115.190.60.96` | 8×A100-SXM4-80GB，112 CPU | 主力；g4/g5 偶尔被容器外的进程占 |
| **1012** | 火山开发机（主力） | `di-20261010174004-c6x4w`（**主机名里是 1010，但它是 1012**） | **22024** | `ssh -p 13598 root@115.190.60.96` | 8×A100-SXM4-80GB，112 CPU | 主力；GPU 常被 chenhaoyu 的进程占 |
| **1010**（以前文档里叫"旧 VOLC"） | 火山开发机 | `di-20261009220153-8pvmx` | **22022** | `ssh -p 20208 root@115.190.60.96` | 8×A100-SXM4-80GB，112 CPU（GPU 常被别人占一部分） | CPU 可用；根盘只有 20G；**没有** `/data/guanchenhao`、`/home/guanchenhao` 软链 |

- **三台火山机器是 0414、1012、1010，互不相同。** 按隧道端口区分最可靠：22023 = 0414，22024 = 1012，22022 = 1010。
  - 易混点：1012 的主机名是 `di-20261010…`，它机器上的隧道日志也叫 `~/tunnel_1010.log`（历史命名），但它是 **1012**。
  - 真正的 1010 主机名是 `di-20261009…`，隧道日志是 `~/volc_tunnel.log`。
  - 平台页面的公网 SSH 端口（36002 / 13598 / 20208）连不上，只用来和平台页面对号。
- 火山三台的 `/mnt/data` 是**同一个火山 NAS**，`/mnt/data/gch/` 在三台上内容相同，数据只需要搬一次。
- 火山机器**公网进不来，但能出网**。它们主动连到 A100，在 A100 的 `localhost:2202x` 上开反向隧道（详见 `VOLC_SERVER_ACCESS.md`）。
- 火山机器和 A100 **都没有 GitHub 凭据**，代码进出都要经过 LOCAL（见 §5）。

---

## 2. 历史连接方式（当前命令见顶部）

### 2.1 从 LOCAL 连 A100
```bash
ssh guanchenhao@117.148.167.221
```

### 2.2 从 LOCAL 连火山机器（两种方式）

**方式 A：两跳（更稳，执行代理一直用这个）**
```bash
ssh guanchenhao@117.148.167.221
ssh -i ~/.ssh/id_a100_volc -p 22023 root@localhost   # 0414
ssh -i ~/.ssh/id_a100_volc -p 22024 root@localhost   # 1012
ssh -i ~/.ssh/id_a100_volc -p 22022 root@localhost   # 1010
```
- `~/.ssh/id_a100_volc` 在 A100 上（注释 `a100-to-volc-transfer`），已加进三台火山机器 root 的 `authorized_keys`。

**方式 B：一步跳板（需要 LOCAL 的公钥 `claude-ksp7` 也在火山机器的授权列表里）**
```bash
ssh -J guanchenhao@117.148.167.221 -p 22023 root@localhost   # 0414
ssh -J guanchenhao@117.148.167.221 -p 22024 root@localhost   # 1012
ssh -J guanchenhao@117.148.167.221 -p 22022 root@localhost   # 1010
```

### 2.3 在脚本里远程执行（推荐写法）
多层引号很容易出错。复杂命令先在 LOCAL 写成脚本文件，再这样送过去：
```bash
sed -i 's/\r$//' x.sh                                   # Windows 写出的文件是 CRLF，必须先转
scp x.sh guanchenhao@117.148.167.221:/data/guanchenhao/ts_bpp/tmp/x.sh
ssh guanchenhao@117.148.167.221 'ssh -i ~/.ssh/id_a100_volc -p 22024 root@localhost "bash -s" < /data/guanchenhao/ts_bpp/tmp/x.sh'
```
- 在 `while read` 循环里调 ssh 要加 `-n`，否则 ssh 会吃掉循环的 stdin。
- Python 脚本同理：`... root@localhost "python3 -" < script.py`。

### 2.4 后台任务
所有长任务都必须放在服务器端，用户关电脑不能影响它：
```bash
(setsid nohup bash x.sh > x.log 2>&1 < /dev/null &)
```

---

## 3. 连不上时怎么办

| 现象 | 原因 | 处理 |
|---|---|---|
| A100 上 `ssh -p 2202x root@localhost` 报 `Connection refused` | 火山容器重启，反向隧道断了 | 用户在火山平台 WebIDE 终端里重跑隧道命令（见 `VOLC_SERVER_ACCESS.md` 速查表下方：0414 用 `-R 22023`，1012 用 `-R 22024`，1010 用 `-R 22022`） |
| `Permission denied (publickey)` | 火山平台在用户改"SSH 公钥"框时会**覆盖** `authorized_keys` | 用户去平台页面把 `claude-ksp7`（LOCAL 公钥）和 `a100-to-volc-transfer`（A100 公钥）两行加回 |
| WebIDE 里跑隧道命令报 `remote port forwarding failed for listen port …` | 在这台机器上跑了别台的命令（端口不对）；A100 上每把隧道钥匙只允许自己的端口 | 先 `pkill -f "<错端口>:localhost:2222"`，再跑正确端口的命令 |
| 平台页面上的公网 SSH 命令连不上 | 资源组没有安全组，公网端口映射不生效 | 正常现象，只能走隧道 |
| LOCAL 推 GitHub 报 `schannel: failed to receive handshake` | 本地网络或代理偶发 | 等几秒重试 |

改服务器 SSH 安全配置（sshd 等）的事由用户本人做。

---

## 4. 路径与环境（火山两台写法相同）

- **环境**：`source /data/guanchenhao/ts_bpp/k7/env.sh`
  - 设置 `CODE`、`BPP_ROOT=/home/guanchenhao/BPP`、`PY=/data/guanchenhao/envs/bpp-cu128/bin/python`、`RUNS`、`DATA`、`AUD`、`TMPDIR=/tmp/gch_tmp`、`TSBPP_MTIME_TOLERANCE_NS=1000` 等。
- **软链**：`/data/guanchenhao → /mnt/data/gch/data_guanchenhao`；`/home/guanchenhao` 也在 NAS 上。1010 没有这两个软链，要直接用 `/mnt/data/gch/...`（`/mnt/data/gch/data_guanchenhao`、`/mnt/data/gch/home_guanchenhao`）。
- **代码**：
  - 主 clone `/home/guanchenhao/BPP_cvpr` 停在旧 commit，**不要在这里 pull**，因为老的 eval 直接从它 import。
  - 新代码一律放进新的 worktree：`/home/guanchenhao/BPP_cvpr_<名字>`。
- **其他目录**：
  - 数据：`/data/guanchenhao/ts_bpp/data/`
  - run：`/data/guanchenhao/ts_bpp/runs/`
  - 脚本和日志：`/data/guanchenhao/ts_bpp/k7/`
  - 临时：`/data/guanchenhao/ts_bpp/tmp/`
- **根盘**：0414 和 1012 的根盘约 47G，1010 只有 20G。大东西一律放 NAS。

### GPU 使用规则（用户 2026-10-14）
- A100、0414、1012 上任何空卡都可以用（1010 的 CPU 也可以用）；**从不动别人的进程，一张卡只跑一个训练**。
- 判断空卡用 `bash /data/guanchenhao/ts_bpp/k7/free_gpus.sh`：显存 < 2GB、间隔 60 秒连查两次都满足，并且没被我方进程认领。
- 其他用户有些进程在容器外，`nvidia-smi` 看得到显存，`ps` 却看不到。

---

## 5. 代码与结果怎么同步 GitHub

- 仓库 `https://github.com/chengu-123/TS-BPP.git`，分支 `cvpr27-dev`，**永不 push main**。
- LOCAL 上有一个 bare clone 作中转：`git clone --bare https://github.com/chengu-123/TS-BPP.git relay.git`。

**拉新代码到 NAS**
```bash
# LOCAL
git -C relay.git fetch origin cvpr27-dev:refs/heads/cvpr27-dev
git -C relay.git bundle create x.bundle <NAS已有的commit>..cvpr27-dev
scp x.bundle guanchenhao@117.148.167.221:/data/guanchenhao/ts_bpp/tmp/
# 经 A100 送到火山，建新 worktree
ssh guanchenhao@117.148.167.221 'ssh -i ~/.ssh/id_a100_volc -p 22024 root@localhost "cat > /data/guanchenhao/ts_bpp/tmp/x.bundle && cd /home/guanchenhao/BPP_cvpr && git fetch -q /data/guanchenhao/ts_bpp/tmp/x.bundle cvpr27-dev:refs/remotes/origin/cvpr27-dev && git worktree add -q --detach /home/guanchenhao/BPP_cvpr_<新名字> origin/cvpr27-dev" < /data/guanchenhao/ts_bpp/tmp/x.bundle'
```

**推结果回 GitHub**
1. 在 NAS 的 worktree 上提交（只加文档或结果）：
   ```bash
   git -c user.name=chengu-123 -c user.email=chengu323@gmail.com commit ...
   git bundle create /data/guanchenhao/ts_bpp/tmp/out.bundle <origin头>..HEAD
   ```
2. 把 bundle 流回 A100，再 `scp` 到 LOCAL。
3. LOCAL：
   ```bash
   git -C relay.git fetch out.bundle HEAD
   git -C relay.git merge-base --is-ancestor cvpr27-dev FETCH_HEAD
   git -C relay.git push origin FETCH_HEAD:refs/heads/cvpr27-dev
   ```
4. 远端如果有了新提交，先把新提交送进 NAS，rebase 后再推。

---

## 6. 数据搬运

- 只在 A100 和火山之间，或火山之间搬。**用 `tar | zstd` 打包后经三条隧道（22022 / 22023 / 22024）并行传，到目标机器上脱离终端解包；不要用 rsync 逐个传小文件。**
- 搬完数据后要跑 `fix_mtimes.py`：NAS 的 mtime 只有微秒精度，R1 选择协议要求 `TSBPP_MTIME_TOLERANCE_NS=1000`。
- A100 → 火山的单文件示例：`rsync -a -e "ssh -i ~/.ssh/id_a100_volc -p 22023" <src> root@localhost:/mnt/data/gch/<dst>`。

---

## 7. 常见坑

1. **`pgrep` / `pkill -f` 自匹配**：模式串会出现在你自己的 ssh 命令行里，结果把自己杀掉。用 `[x]yz` 的写法，或者按 pid / 进程组杀（`kill -TERM -- -<pgid>`）。
2. **多层引号**：`ssh A100 'ssh 火山 "..."'` 里一出现单引号就会截断。复杂命令写成脚本文件（§2.3）。
3. **改正在运行的 bash 脚本**之前先停掉它，因为 bash 是边读边执行的。
4. **删除服务器文件**时只写字面量绝对路径；Claude Code 会拦截含变量或通配符的 `rm`。
5. **A100 的 `/data`** 已用 95%；1010 的根盘只有 20G，曾被写满过。
