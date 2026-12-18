# 部署与隔离边界

> 2026-11-04：旧 `tau3_banking`（v1.0.1）已弃用。本文的旧 Banking 依赖和 provision 步骤仅供历史复现；新 Banking 使用 [统一 tau_bench v2 部署](TAU_BENCH.md)，混合训练见 [MIXED_ROLLOUT.md](MIXED_ROLLOUT.md)。

## 环境复建

本机 BFCL worker 使用 `/mnt/nfs_shared/miniconda3/envs/data/bin/python`；Banking 使用项目 `.venv-banking` 的本机只读别名 `/run/milu-rollout/project/.venv-banking`，Python 3.12.14，基于已有 slime Python 创建。Python 包精确版本见 requirements-banking.lock；官方代码和资产见 assets.lock.json。它们固定于 v1.0.1，不跟随 main。2026-11-03 增加的专用启动身份、AppArmor 策略及 systemd 挂载服务见 [shell 部署说明](SHELL_DEPLOYMENT.md)；下方 provision 仅重建项目依赖，不自动修改系统策略。

Ubuntu noble x86_64 上可重建：

```bash
export PYTHONPATH=/mnt/nfs_shared/milu/rollout_environment
python -m rollout_environment.provision \
  --python312 /mnt/nfs_shared/miniconda3/envs/slime/bin/python \
  --project /mnt/nfs_shared/milu/rollout_environment \
  --scaffold /mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/rebuild
```

此命令创建项目 venv、checkout 固定源码、`npm ci` 安装固定 srt，并仅将 socat/ripgrep/libwrap 的固定 deb 解压至项目 runtime/system。系统依赖版本与包 SHA256 在 configs/system-dependencies.lock.json；不执行系统级 apt install。不同 Linux 发行版需另行准备等价依赖并验收。宿主必须已有 Node.js、bwrap、prlimit、git、npm、dpkg-deb；本轮实际版本见验收报告。

部署时同时安装或在 PYTHONPATH 提供现有 `rlvr_verifier`，包括本次 core.py 的显式注册扩展。可在自己的训练 Python 中 `pip install -e /mnt/nfs_shared/milu/rollout_environment --no-deps`。slime Python 已提供 torch/sglang/aiohttp；BFCL worker 环境需要既有 mpmath 和随验证器打包的 parser wheels。不要把 Banking 的依赖安装到 BFCL 环境中。

## 挂载和网络

每个会话使用独立 user/mount/PID/network/IPC/UTS/cgroup namespace（bwrap --unshare-all）、uid/gid 65534、cap-drop ALL。只读挂载 `/usr`、所选 Python prefix/base_prefix、项目包及 verifier 包。Banking 额外挂载固定 tau2 Python 源码、documents/prompts/db.json、user_simulator 指南、Node/system 依赖。**不挂载 tau2 tasks/目录、整个共享数据根、宿主 home 或密钥目录。**

每个 episode 使用独立的限额 tmpfs 和可写工作目录，结束后清理。证据目录保留在宿主，包含 session.json、requests.jsonl、worker.stderr.log 与 record.json。0.4.1 将每个已确认步骤的新增模型调用、外部调用、事件和训练片段追加至 partial.jsonl。只读取以换行符结束的完整记录，按 episode_id 和 step 核对顺序。完整生成记录原子提交后，已完成和已截断的任务清理增量日志。异常或取消保留已有增量。评分结果再原子更新 record.json。恢复时从新 attempt 开始，日志仅用于审计。

所有工具 worker 无外网。Banking 模型/user/evaluator 请求走 stdout JSONL broker，由宿主按角色发往部署配置中的固定模型服务；不是通用 URL 转发。没有声称 bwrap 提供域名白名单。嵌入式检索和重排等需要外部服务的配置当前明确不支持。

shell 保留官方 SandboxManager → srt@0.0.23 → 内层 bwrap。仅加强其 filesystem.denyRead 配置，额外屏蔽 `/assets`、`/app`、`/work`、`/proc`、`/mnt`，保护业务数据库与进程上下文；不改知识文件、工具签名或评分逻辑。官方知识文件仍经 export_documents 导出到专用只读检索目录。内层隔离未真实可用前不允许开始 terminal_use episode。

2026-11-02 的嵌套探测被 AppArmor `unprivileged_userns` 拒绝 `setpcap/net_admin`。2026-11-03 经用户授权配置专用 profile 后，该错误消失，但 root 启动外层时还会触发内层 `/proc` 挂载限制。改用专用非 root 宿主身份后官方 srt 正常运行，外层和内层 PID/network/user/mount namespace 均保留，工具仍清空 capabilities。全局 `apparmor_restrict_unprivileged_userns=1` 未改，系统通用 `/usr/bin/bwrap` 未改。旧失败日志作为历史证据保留。

当前 Banking runtime 的 `host_uid=996`（无登录账号 milu-rollout）、`host_gid=1001`（已有 Python 环境的文件组）仅用于启动子进程，附加组为空；进入 bwrap 后仍为 uid/gid 65534。运行器需有权限切换该身份，否则明确报 launcher_identity_unavailable。`worker_source` 可配置包源码只读挂载源，默认仍为当前安装包；本机使用私有 `/run` 别名。只给本 episode 目录设置启动账号所有权；宿主签名密钥不改所有权，也不挂进 worker。

## 资源预算

所有数值可在 runtime.limits 配置；不改旧 BFCLRuntime 的默认值。

| 限制 | 实现与边界 |
|---|---|
| 单进程地址空间 | prlimit RLIMIT_AS，包含后代继承；不是进程树总内存 |
| 活跃进程树 RSS / CPU / 数量 | 宿主每约 100ms 扫描 /proc 后代，超限杀进程组和 namespace；采样有超调，不是硬 cgroup 配额；已退出子进程 CPU 不累计 |
| 单进程 CPU | RLIMIT_CPU 硬限制，继承到子进程；没有声称整树历史 CPU 精确上限 |
| 文件大小 / FD / core | RLIMIT_FSIZE、RLIMIT_NOFILE=256、RLIMIT_CORE=0 |
| /tmp 容量 | bwrap --size --tmpfs，独立空间；与 RSS 单独限制 |
| /work 总文件大小 | 监控总量；采样有超调，单文件另有硬限制 |
| worker stdout+stderr | max_output_bytes 总输出预算，超限结束；单帧另有限制 |
| 并发 / 请求数量 | 每个共享后端 Semaphore / max_requests；跨多个进程需训练端总体并发限制 |
| 超时 | queue/startup/request/model/episode 独立字段；时间证据保存在 session.json 和模型记录 |

Banking/Node 使用较大的地址空间上限以容纳 V8 虚拟地址预留，同时维持 2048 MiB 活跃进程树 RSS 预算。需要硬进程树 memory.max/pids.max/CPU 配额的生产部署应额外使用 cgroup 服务容器；本实现不会把采样监控宣传为硬 cgroup 隔离。

## 断点与密钥

只恢复批次进度，不恢复 Python 内存会话。requests.jsonl 记已确认请求；请求执行后未确认即标 uncertain 并关闭会话，不自动重试转账类动作。ledger 的 attempt 用进程启动标识核验，完成记录按任务/部署/GT/run_version 跳过；缺少完成产物会报错。

`.evidence-key` 属于宿主验证器部署，不能放进任务、GT、模型 prompt、shell 环境或共享给不可信提交者。日志不保存 Authorization。记录中可能包含官方模拟银行的客户场景和工具数据，属于任务证据；不是真实银行操作。

## Agentic 环境

新增 bfcl_v4_agentic 部署、CPU 向量资产、SerpAPI/已有 JSON HTTP 搜索服务切换及显式 slime bootstrap 阶段见 [AGENTIC.md](AGENTIC.md)。普通 BFCL 和 Banking 配置保持各自解释器与隔离策略。
