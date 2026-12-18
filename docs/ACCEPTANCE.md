> 2026-11-03 Agentic 增补已实现并单独验收，见 [AGENTIC.md](AGENTIC.md)；本文早期段落是 2026-11-02 的历史记录，shell 后续修复见文末。

> 2026-11-04：旧 `tau3_banking` v1.0.1 已弃用；下方旧 Banking 测试记录仅代表历史版本。新入口为 [tau_bench v2](TAU_BENCH.md)，最新混合分发验收记录见本文末尾。

# 验收报告 — 2026-11-02

**2026-11-03 更新：** 下文记录首日验收；其中 shell 部署阻断已通过专用 AppArmor profile、非 root worker 启动身份和私有只读源码别名解决。当前 shell 验收、系统改动和回滚见 [补充报告](SHELL_DEPLOYMENT.md)。原始失败证据不覆盖。

实现位于 `/mnt/nfs_shared/milu/rollout_environment`。证据统一位于 `/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102`。没有修改正式 Parquet、current、GT、benchmark 或 training_ready，也没有启动 RL 训练。

## 结论与实际范围

BFCL 四类普通多轮已通过新后端与旧路径的轨迹对照、正负评分及故障检查。Banking 文本 `bm25` 已通过官方业务/检索/用户工具、正确/错误场景、独立评分和多采样状态隔离；`bm25_grep` 与 `grep_only` 已真实初始化并执行各自官方检索工具。shell `terminal_use` 实际部署阻断。E2B、memory/web_search、embedding/重排、语音没有实现或验收。

slime 接口已通过实际 Sample 类型和 SGLang 解析器测试，保留真实服务返回 ID 的合同已测试。测试的 SGLang HTTP transport 使用明确的 fixture；**没有宣称运行过线上 SGLang 生成或 GPU RL 训练**。

曾完成一条真实 Qwen Banking episode。用户随后明确说明已释放原模型服务以腾出训练 GPU，并授权自行模拟。最终版本采用本地 HTTP 模型模拟完成全链路验收：真实 bwrap、官方动态用户、业务/检索工具、独立官方评分及断点跳过均通过；不占用 GPU。模拟结果不代表模型准确率、真实 token 用量或 GPU 训练验收，早期真实调用与最终模拟证据分别保留。

## 检查与证据

| 项目 | 实际结果 | 证据 |
|---|---|---|
| 新项目核心/集成测试 | 29 项通过，77.96 秒；另 1 项批次完成后跳过测试通过 | [主测试日志](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/tests_release.log)、[批次测试](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/tests_batch.log) |
| 旧验证器全量回归 | 271/271，49.397 秒 | [日志](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/verifier_full_regression.log) |
| current 人工修订记录 | 8 条 × 正负控制 = 16/16；实际索引定位，非 benchmark 标记及原文件哈希不变 | [结果](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/current_regression.json) |
| BFCL 四类任务 | 每类正确轨迹 1 分、错误轨迹 0 分；除 episode_id 外与旧 Runner 逐字段一致 | [测试源码](../tests/test_bfcl_integration.py)、主测试日志与 pytest_release 证据目录 |
| BFCL 顺序与空轮 | 动态工具、miss_func/miss_param、并行批次计一步、每轮 20 步、伪造反馈/错序拒绝通过 | 新测试与原 test_bfcl 回归 |
| 会话隔离与生命周期 | 实际 uid=65534、仅 loopback、无 /root 与 datasets；并发 4 个 BFCL 不串状态；产物读取、路径越界拒绝 | [后端测试](../tests/test_backend.py)、主日志 |
| 故障 | 请求/输出大小、排队超时、请求超时、空闲 episode 超时、崩溃、取消、后代进程清理、重复关闭及 request_id 去重 | 同上；后代检查确认无存活非 zombie 进程 |
| Banking 官方正确/错误业务场景 | task_001 分别申请 Gold / Bronze：1 / 0；真实 BM25、真实用户工具、独立官方 evaluator | [测试源码](../tests/test_banking.py)、主日志 |
| 最终 HTTP 模拟模型联调 | 3 次 agent + 4 次 user，8.118 秒，官方得分 1；user 请求 seed=300 实际透传；重跑 skip 且没有新增调用；GPU 使用为零 | [结果](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/simulated_http_acceptance.json)、[7 次 HTTP 请求响应](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/simulated_http_calls.json) |
| Banking 状态隔离 | 并发 2 个独立 worker，一条修改 DB、一条保持原状态，初始 hash 相同、最终 hash 按预期分开 | [并发日志](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/tests_banking_concurrent.log)及主日志 |
| Banking 证据与错误 | 修改已签名轨迹被拒绝；没有模拟器时明确 model_broker_unavailable；GT 必须等于固定官方任务 | 主日志 |
| 其他本地检索配置 | bm25_grep 的 KB_search、grep_only 的 grep 实际执行成功；尚未逐题跑这两种配置 | [检索证据](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/retrieval_acceptance.json) |
| shell 嵌套 | 官方 srt 在外层 bwrap 中调用失败；不降级 | 同上、[独立 namespace 探测](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/nested_namespace_probe.json) |
| 版本固定与结构 | 1,052 个上游文件 SHA256，含 233 个 Python 源文件、698 个知识文档文件、97 个 task 文件；修改/缺失源阻断 | [锁](../rollout_environment/assets.lock.json)、主日志 |
| 构建与安装 | wheel 构建；脱离源码目录从安装目标启动真实 bwrap | [构建日志](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/build_final.log)、[安装检查](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/package_smoke.json) |

Banking 正负控制使用编写好的 agent/user 消息来检验环境与官方 evaluator；没有 mock 业务数据库、工具实现、检索索引或评分。它们不是模型准确率测试。

## 真实模型历史证据与最终模拟验收

初次完整 episode：`Qwen3.8-27B`，被测模型/模拟用户分别记录，同一服务 `http://10.10.20.155:8000/v1`，文本 Banking、`bm25`、task_001，单并发，157.313 秒。20 次 agent + 4 次 user = 24 次实际请求，结束原因为 `user_stop`。用户实际申请 Platinum Rewards Card，官方 DB 目标为 Gold Rewards Card，独立评分 fail / 0，属于任务错误。

- [完整真实轨迹及评分](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/runs/de1469f57731430da46998302b446eeb/record.json)
- 服务返回的 total_tokens 累计：agent 1,219,407；user 7,104，包含重复上下文，不代表独立语料长度。费用没有定价，不将官方对未知本地模型的 cost=0 当作真实账单。
- 该运行发生于最终 seed 透传修正之前；官方模拟器构造了 seed=300，但当时 broker 未送至 HTTP body。缺陷已修复并有合同测试；对应真实请求不可重写成“当时已传 seed”。
- 真实模型复测在模拟器首个调用前因 ClientConnectorError 中断，正确标为环境/模型服务错误，无 reward、不可训练。[复测证据](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/live_final.json)、[服务检查](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/model_health_final.stderr)。用户随后确认服务已主动释放，最终验收按其要求转为本地模拟，没有重启模型或占用 GPU。

最终模拟使用本地 aiohttp 服务与真实 `ChatModel` / `ModelBroker` HTTP 客户端；只预设 agent/user 模型响应。官方 Orchestrator、UserSimulator、BM25 工具、用户申请信用卡工具、数据库和独立 evaluator 均真实运行。user 的 4 次 HTTP 请求均验证 seed=300，且未携带鉴权头或评分目标；agent 未获得用户私有场景。Gold 场景得分 1，再次执行相同任务/配置由账本跳过，没有新增模型请求。用量字段为显式 synthetic zeros，不用此测试声称验证了实际 token 对齐。

[最终完整轨迹](/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/runs/3f08a3cd12a8418391e5380ce1cdf5c5/record.json)保留模拟模型名称及真实工具、评分证据。

## shell 部署阻断

安装了 Node v22.23.2、srt 0.0.23、ripgrep 14.1.0、socat 1.8.0.0 和 libwrap；宿主 bwrap 为 0.9.0。实际外层 bwrap → 官方 SandboxManager → srt → 内层 bwrap 报：

```
bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted
```

独立嵌套 namespace 探测同样失败。宿主启用了 `apparmor_restrict_unprivileged_userns=1`，但当前证据不足以把故障仅归因于该开关。本项目未修改宿主安全策略、未增加工具 capabilities、未关闭官方内层隔离，也未用 BM25 伪装 shell 验收。

## 可复测命令

```bash
cd /mnt/nfs_shared/milu/rollout_environment
/mnt/nfs_shared/miniconda3/envs/slime/bin/python -m pytest -q \
  --basetemp=/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/retest

PYTHONPATH=.:/mnt/nfs_shared/milu/rlvr_verifier \
  /mnt/nfs_shared/miniconda3/envs/data/bin/python \
  /mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/current_regression.py

# 本地 HTTP 模拟模型；真实 Banking 环境与评分，不启动模型、不使用 GPU。
PYTHONPATH=.:/mnt/nfs_shared/milu/rlvr_verifier \
  .venv-banking/bin/python \
  /mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/simulated_http_acceptance.py
```

线上 SGLang/GPU 训练、97 条 Banking 全量任务和 shell 可用节点仍未验收。最终模型联调采用用户授权的模拟方式；后续真实模型运行可使用 examples/banking.py，不能将模拟结果当作模型能力测试。数据启用继续由数据会话独立审核。

## 统一 τ-bench v2（2026-11-03）

0.3.0 新增 `tau_bench` 四领域中英文本支持。622 行官方 Task/投影/语言绑定校验通过，新增 22 项测试及既有 47 项回归通过；安装包隔离启动、完整交互与公共评分通过。使用 CPU 模拟模型回调，未运行 GPU 模型或改变正式数据训练就绪标记。

[验收报告](/mnt/nfs_shared/datasets/scaffold/tau_bench_environment_20261103/ACCEPTANCE.md)、[机器可读摘要](/mnt/nfs_shared/datasets/scaffold/tau_bench_environment_20261103/summary.json)、[接入说明](TAU_BENCH.md)。

## 混合模式分发与旧 Banking 弃用（2026-11-04）

0.4.0 保持 `rollout_environment.slime.generate` 入口，只有显式 interactive 样本进入环境，其他模式调用 Slime 默认 generate。旧 `tau3_banking` v1.0.1 已弃用，保留历史兼容；新 Banking 使用统一 tau_bench。

38 项 CPU 回归通过：模式与字段优先级、默认生成/评分/hooks、两种排列的混合 batch、实际 RolloutManager 训练数据转换、按原始 rollout 的 GRPO 归一化，以及 BFCL/Agentic/τ 真实环境回归。Agentic 准备阶段可以接收混合样本。默认分支延迟加载环境依赖后，另复跑 16 项分发测试。wheel 0.4.0 隔离安装检查通过，未提供 RLVRVerifier 或环境配置仍可调用默认生成路径。

模拟替换模型传输，不使用 GPU。未进行真实 GPU RL 训练，未修改正式数据的 training_ready。Slime 混合结果展开修正随源码另行交付，不包含在 rollout_environment wheel 中。

[使用说明](MIXED_ROLLOUT.md)、[本轮报告](/mnt/nfs_shared/datasets/scaffold/rollout_mode_dispatch_20261104/REPORT.md)、[测试日志](/mnt/nfs_shared/datasets/scaffold/rollout_mode_dispatch_20261104/tests-final.log)、[Slime 补丁](/mnt/nfs_shared/datasets/scaffold/rollout_mode_dispatch_20261104/slime-mixed-rollout.patch)。
