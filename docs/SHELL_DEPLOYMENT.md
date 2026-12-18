# Banking shell 部署与补充验收 — 2026-11-03

> 2026-11-04：本文针对的旧 `tau3_banking` v1.0.1 已弃用，部署记录和历史验收原文保留。新 Banking 使用 [tau_bench v2 的 BM25 文本入口](TAU_BENCH.md)，不依赖本文的 terminal_use 嵌套沙盒。

本机 `terminal_use` 已通过真实官方 srt、知识检索、隔离及正负评分检查；agent/user 使用模拟响应，没有启动模型服务或使用 GPU。正式数据、GT、benchmark、training_ready 未修改。

## 为什么保留两层

外层 bwrap 管理整个 episode：Python 业务状态、独立工作目录、断网、进程生命周期和资源预算。内层是固定官方 `srt@0.0.23`，用于执行模型给出的 shell 命令，限制其读写范围并隔离 PID。外层 Python 必须读取业务数据库和用户私有场景，模型 shell 不应能读取这些内容，因此不能直接把 shell 放在外层 Python 的相同访问边界中。

保留官方 SandboxManager → srt → 内层 bwrap；没有设置 `enableWeakerNestedSandbox`，没有移除内层 `--proc` 或 PID 隔离，也没有换用 BM25。AppArmor 专用 profile 是命名空间许可，不是另一层文件沙盒；文件/进程/网络隔离仍由这两层 bwrap 实施。

## 实际修复

故障有两层：

1. AppArmor `unprivileged_userns` 拒绝内层 bwrap 的 `setpcap` / `net_admin`，表现为 `loopback: Failed RTM_NEWADDR`。专用命名 profile 允许 user namespace 后，该错误消失。
2. 从宿主 root 启动外层时，外层 procfs 存在只读子挂载，内核拒绝内层创建新 procfs，表现为 `Can't mount proc on /newroot/proc`。同一命令以宿主非 root 身份启动可通过。因此 Banking 使用专用无登录账号启动，进入外层后仍为 uid/gid 65534，capabilities 清空。

部署内容：

| 内容 | 当前配置 |
|---|---|
| 专用账号 | `milu-rollout`，UID 996，默认 GID 988，`/usr/sbin/nologin`，无 home |
| worker 启动身份 | host UID 996 / GID 1001，无附加组；GID 1001 对应已有 Python 环境文件权限，只用于启动子进程 |
| 专用 bwrap | `/usr/local/libexec/milu-rollout/bwrap`，复制自本机 0.9.0；root 所有，无 setuid/file capabilities |
| 执行权限 | root 与专用账号可执行；账号 ACL 只给私有目录遍历、binary 读取执行 |
| AppArmor | `/etc/apparmor.d/milu-rollout-bwrap`，只匹配上述专用 binary，命名 profile 随子进程继承 |
| 私有只读源码别名 | `/run/milu-rollout/project`、`/run/milu-rollout/verifier`，`ro,nosuid,nodev`，父目录仅 root 与专用账号可遍历 |
| 自动恢复 | `milu-rollout-runtime.service`，已 enabled / active(exited)；依赖 AppArmor 和源文件挂载 |
| 部署配置 | `configs/local.json` 的 Banking runtime 设置 `host_uid/host_gid/worker_source` 和只读别名；BFCL 配置保持原值 |

共享盘不支持 POSIX ACL，因此没有放宽 `/mnt/nfs_shared/milu` 的 0700 权限，也没有递归修改共享 Python 环境的权限。私有别名只供受信任的启动过程访问；外层 bwrap 仍逐项挂载源码/必要数据，不挂载整个 project、任务 GT 目录或完整 `/run`。Python venv 只读挂载到对应路径，宿主 API 凭证及证据签名密钥不进入 worker。

`flags=(unconfined)` 是 Ubuntu 支持的命名 profile 形式，明确允许该进程树使用 user namespace；它本身不提供额外文件限制。全局 `kernel.apparmor_restrict_unprivileged_userns=1` 保持不变，系统 `/usr/bin/bwrap` 不改。普通 root 启动的原嵌套命令仍被策略拒绝，专用入口通过，证明没有全局放开。

配置 `host_uid` 后，当前实现要求管理员身份的 Runner 有权限切换子进程 UID/GID；无权限时明确报 `launcher_identity_unavailable`。这不要求被训练模型拥有管理员权限：模型只返回消息，worker 内执行工具。未来以普通用户运行训练进程时，应部署独立受控环境服务，不能直接复用本机管理员启动配置。

## 验收证据

证据目录：`/mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103`。

| 检查 | 结果 / 证据 |
|---|---|
| 完整项目回归 | 33 项通过，81.12 秒；14 条为既有 torch 弃用提示。[日志](/mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/tests_final.log) |
| 官方 shell 正负评分 | task_001 申请 Gold / Bronze 分别为 1 / 0；真实 `shell` → `rg` 检索、用户工具、独立官方评分。[测试源码](../tests/test_banking_shell.py) |
| 隔离 | 专用宿主 UID/profile；内层不能读取业务 DB、worker 源码、外层工作文件、宿主目录、任务 GT；知识文件不可写、网络不可达、capabilities 清空、看不到外层 worker。`/work` 被遮蔽为空目录，真实外层 canary 文件不可读 |
| 模拟 HTTP 全链路 | 3 agent + 4 user，共 7 次本地 HTTP；真实 shell，官方得分 1，完成后重跑 skip；user seed=300 实际透传。[报告](/mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/simulated_http_acceptance.json) |
| 服务重启 | 主动 restart 挂载服务后再次执行身份/隔离/正负评分，3 项通过、19.59 秒；[日志](/mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/tests_restart_verified.log)。未重启宿主机 |
| 安装包 | 0.1.1 wheel 已构建，并脱离源码目录使用安装包执行同一 HTTP 模拟 shell 全链路；7 次调用、官方得分 1、断点 skip。[安装包联调](/mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/installed_http_acceptance.json) |
| 诊断对照 | [root 启动两种入口](/mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/nested_probe.json)、[非 root 嵌套成功](/mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/nested_nonroot_probe.json) |

模拟只替换模型响应，不替换知识检索、业务工具、数据库或评分。没有宣称验证了线上生成 token 用量、模型准确率、97 条全量 Banking 或 GPU RL 训练。

## 同机复建

以下是本机部署步骤，由管理员执行。其他节点先安装原部署说明中的依赖，核对 UID/GID 与 Python 目录权限，不照搬数值 996/1001。`bwrap` 副本固定于本次验收版本；系统升级后需重新复制并验收。

```bash
cd /mnt/nfs_shared/milu/rollout_environment
id milu-rollout || useradd --system --user-group --no-create-home \
  --home-dir /nonexistent --shell /usr/sbin/nologin milu-rollout
install -d -o root -g root -m 0750 /usr/local/libexec/milu-rollout
install -o root -g root -m 0750 /usr/bin/bwrap /usr/local/libexec/milu-rollout/bwrap
install -o root -g root -m 0700 deployment/prepare_banking_mounts.py \
  /usr/local/libexec/milu-rollout/prepare_banking_mounts.py
install -o root -g root -m 0644 configs/apparmor/milu-rollout-bwrap /etc/apparmor.d/milu-rollout-bwrap
apparmor_parser --replace /etc/apparmor.d/milu-rollout-bwrap
install -o root -g root -m 0644 configs/apparmor/milu-rollout-runtime.service \
  /etc/systemd/system/milu-rollout-runtime.service
systemctl daemon-reload
systemctl enable milu-rollout-runtime.service
systemctl restart milu-rollout-runtime.service
```

boot helper 通过系统已有 libacl 给本机私有目录设置访问 ACL，不需要在共享环境安装 setfacl。部署文件在项目中保留副本；systemd 执行的是本机 root 所有的副本。

不使用 GPU 的复测：

```bash
cd /mnt/nfs_shared/milu/rollout_environment
PYTHONPATH=.:/mnt/nfs_shared/milu/rlvr_verifier .venv-banking/bin/python \
  /mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/simulated_http_acceptance.py
```

## 回滚

先停止 Banking rollout 并等待会话关闭，再执行：

```bash
systemctl disable --now milu-rollout-runtime.service
apparmor_parser --remove /etc/apparmor.d/milu-rollout-bwrap
cp /mnt/nfs_shared/datasets/scaffold/rollout_shell_apparmor_20261103/local.before.json \
  /mnt/nfs_shared/milu/rollout_environment/configs/local.json
rm /etc/apparmor.d/milu-rollout-bwrap /etc/systemd/system/milu-rollout-runtime.service
rm /usr/local/libexec/milu-rollout/bwrap /usr/local/libexec/milu-rollout/prepare_banking_mounts.py
systemctl daemon-reload
```

回滚只撤销本次部署；保留无登录账号以维持既有证据目录的属主身份稳定。恢复原配置后 BM25/grep 仍可用，shell 会再次明确报告嵌套不可用。任何情况下都不修改正式数据就绪标记。

背景依据：[Ubuntu user namespace 策略说明](https://discourse.ubuntu.com/t/understanding-apparmor-user-namespace-restriction/58007)、[bubblewrap 上游关于 procfs 子挂载的说明](https://github.com/containers/bubblewrap/issues/284)。
