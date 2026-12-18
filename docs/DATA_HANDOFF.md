# 数据会话交接

> 2026-11-04 状态更新：旧 `tau3_banking` v1.0.1 已弃用，仅保留历史兼容；统一 `tau_bench` v2 已实现，当前说明见 [TAU_BENCH.md](TAU_BENCH.md)。Slime 新增按 rollout_mode 的混合分发，见 [MIXED_ROLLOUT.md](MIXED_ROLLOUT.md)。下面各日期登记保留原始交接语境，正式数据训练就绪标记未由本次开发修改。

本次只开发运行环境，没有数据发布动作。

- BFCL：四类普通多轮支持；13 类单次保留原路径，不能混进 episode 扫描。新后端与旧路径正负回归通过；current 8 条人工修订仍 if_benchmark=False，16 个公开评分控制通过。
- Banking：新 verifier id `tau3_banking` / version `1`，schema 见 schemas/；生成 task 投影与 GT 分离，官方源 commit `fc0055dc4e0a316c3f83133267fbd6faaa770992`。数据尚未入库；本项目不创建正式分片。
- `bm25`：环境/评分正负例和隔离验证通过；用户释放原模型后，按其要求以本地 HTTP 模拟模型完成最终联调，真实官方评分为 1，断点跳过及 seed 透传通过，不使用 GPU。模拟结果不代表模型准确率。
- `bm25_grep` / `grep_only`：初始化和检索工具实际运行通过，未全量任务评分。
- `terminal_use`：2026-11-03 已解决当前节点的嵌套限制，真实官方 shell 检索、正负评分及隔离检查通过；模型联调使用模拟服务。仍未执行全量任务或 GPU RL，不自动启用数据就绪状态。部署要求见 docs/SHELL_DEPLOYMENT.md。
- E2B、format_sensitivity、语音、Banking embedding/reranker 检索不在当前支持范围。
- slime 接口有实际 token IDs/logprobs 的严格合同，缺失则拒绝训练；实际 GPU 训练尚未执行。
- runtime 参数、Python/Node 路径、模型 URL、API key 环境变量名称、签名密钥必须作为部署配置；不进入 GT、去重键或 BFCL 严格 metadata。
- 不改变 `data/tool_calling` 与 `interactive-data/tool_calling` 的平铺布局；不按后端或子集新增数据目录，不恢复旧 SQLite/导出入库入口。
- 批次 SQLite 仅是新运行器的断点账本，不是数据入库入口。任务 ID 与 request_id 证据位于 scaffold 任务目录。

没有自动启用 training_ready。slime 非 evaluation 模式检查行或任务外层显式 training_ready=True；当前未就绪数据会被拒绝进入该训练接口。


2026-11-03 BFCL 协议更新：Adapter 与评分器统一使用 version="2" 和显式 params.kind，GT 根层不含 kind/schema；其他独立标记保持原值。普通多轮及 kind=answer 的普通工具轨迹已做公开评分回归，memory/search 使用新增的 bfcl_v4_agentic 路由，普通 bfcl_v4 路由仍拒绝混入。当前数据版本为 bfcl-verifier-protocol-v2-20261103-v1，未改数据或训练准入。完整对接见 docs/PROTOCOL.md 末节。

2026-11-03 Agentic 增补：665 条任务静态校验、111 个依赖/37 个源会话核对完成。15 组记忆组合及两种搜索工具格式已验收，真实搜索凭据/服务 endpoint 尚未配置；不得据此自动打开 training_ready。完整证据见 [AGENTIC.md](AGENTIC.md)。

2026-11-03 τ 数据新合同：数据端已入库622条官方v2.0.0修订版中英文文本任务，统一rollout_adapter=tau_bench；source为合并后的来源集合（tau1/tau2/tau3、tau2/tau3、tau3），不是运行器分派依据。运行器应读取environment.domain，明确支持airline、retail、telecom、banking_knowledge，并与sub-domain、verifier.params.domain和语言资产cell交叉检查。四个domain的需求与完整字段合同见 [TAU_BENCH_DATA_HANDOFF.md](TAU_BENCH_DATA_HANDOFF.md)，当前数据登记在 `/mnt/nfs_shared/datasets/rl-all-version1/current/metadata/tau_runner_domains.json`。本段是待实现的数据对接登记，不表示已有统一tau_bench实现；现有tau3_banking仍固定v1.0.1，不能直接代用。新增数据全部training_ready=False；本次没有修改运行器/验证器执行代码，也未执行真实模型rollout评分。
