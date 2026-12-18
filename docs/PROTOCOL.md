# 接口、证据和 slime 对齐

## Slime 模式分发

`rollout_environment.slime.generate` 先读取 `metadata.rollout_task.row.rollout_mode`（优先）或 `metadata.rollout_mode`，仅精确值 `interactive` 进入下述交互流程；其余调用 Slime 默认 `generate`。外层仍负责 hooks 与普通任务评分。混合结果按叶子 Sample 展开，GRPO 按原始 rollout 归一化的 hook 及数据映射见 [混合训练说明](MIXED_ROLLOUT.md)。

## 生成与评分

```python
from rollout_environment.backends import BwrapBackend
from rollout_environment.config import RuntimeConfig
from rollout_environment.runner import EpisodeRunner
from rollout_environment.adapters.bfcl import BFCLAdapter
from rollout_environment.verifier import score_record
from rlvr_verifier import bfcl_metadata

config = RuntimeConfig(python="/mnt/nfs_shared/miniconda3/envs/data/bin/python")
backend = BwrapBackend(config)
metadata = bfcl_metadata(row)
adapter = BFCLAdapter(prompt=row["prompt"], verifier=row["verifier"], metadata=metadata)
record = await EpisodeRunner(backend).run(adapter, generate, sample_id=sample_id)
record = await score_record(record, row["ground_truth"], config=config,
    verifier=row["verifier"], prompt=row["prompt"], metadata=metadata, backend=backend)
```

`generate` 是 async 回调，仅获得当前允许的 messages/tools 和轮次信息，返回 assistant 消息、BFCL 函数文本，或 `Generation`。GT 不属于 Runner / Adapter 的生成接口。BFCL `step` 完成一个无工具回答后才释放下一用户轮；空轮、动态工具和每轮 20 次 assistant 限制复用既有语义。

手动步进：`await adapter.initialize(session)` → `await adapter.step(response, request_id=...)` → `adapter.finalize()`。Banking 在 finalize 前调用 `await adapter.finish()`。使用后 `await session.close_session()`；推荐 Runner 自动管理全生命周期。重复 request_id 相同内容返回缓存，相同 ID 不同内容报错；已经失去响应的会话关闭，不自动重试状态修改。请求缓存只在本次进程生命周期有效。

`create_verifier(config)` 返回实际的 `rlvr_verifier.RLVRVerifier`，通过新增显式注册参数把 `tau3_banking` 分发到 BankingVerifier。BFCL 当前使用显式 `{"id":"bfcl","version":"2","params":{"category":"原子集","kind":"ast|relevance|multi_turn|answer"}}`；
GT 根层只保留对应参考载荷，不含 kind/schema。BFCLAdapter 复用验证器同一 validate_context / validate_runner_context，
由 kind 选择判分、由 rollout_mode 选择流程，category 不推导 kind。metadata 仍由 bfcl_metadata(row) 解码一次，
interaction.schema、environment.version 和 trajectory.schema 保持各自原值；运行时 PID、能力、耗时在外层 record。
任务哈希绑定 v2 与显式 kind，旧 v1 轨迹需按新协议重新生成/回放。

## 旧 Banking（已弃用）

`tau3_banking` 固定 v1.0.1，自 2026-11-04 起仅保留历史兼容。新 Banking 使用 [统一 tau_bench v2](TAU_BENCH.md)；以下描述仅适用于旧合同，不能用于新版数据。

`load_task(source, "task_001", "bm25")` 返回 `(task, ground_truth)`；调用者将前者给 `BankingAdapter`，后者只给评分。生成投影仅保留 id/user_scenario/initial_state/user_tools、固定版本、retrieval_config、seed；不含 evaluation_criteria、required_documents、annotations 或参考动作。完整官方任务和文档锁在 assets.lock.json。

任务 `user_scenario` 是官方用户模拟器的私有场景，不能作为被测模型的 prompt。官方 UserSimulator 负责角色翻转、动态回复和用户工具，官方 Orchestrator 负责推进。被测模型仅看到官方 LLMAgent 的可见历史。一次多工具消息仍由官方顺序执行，工具错误作为真实 ToolMessage 返回。

生成环境记录全部发现工具调用；官方评分的 `read_log_allowlist` 仅在独立评分上下文从 GT 推导，按 v1.0.1 重放规则计算 reward。这避免把 GT 中所需工具名单传进生成环境。生成时 raw DB 日志可能多于评分投影，原始 final_state 仅为证据，不自报 reward。官方会重放修改状态的调用、验证其反馈；只读检索和随机用户回复使用记录的真实证据，不在评分时重新调用用户模型。

旧 Banking v1.0.1 协议：

- verifier：`{"id":"tau3_banking","version":"1","params":{"evaluation_type":"all"}}`
- metadata：`{"tau3_banking":{"task": <tau3_banking_task_v1>}}`
- GT：`tau3_banking_ground_truth_v1`，含完整固定官方 task 与生成投影 task_hash；评分核对其与锁定官方任务一致。
- trajectory：`tau3_banking_trajectory_v1`，含官方 SimulationRun、初始/最终 DB hash、最终状态、模型证据、外部终止原因及 host attestation。

HMAC 密钥在部署 artifact_root 下 `.evidence-key`（0600），不挂入 worker、不写入轨迹。验证器需使用生成端同一信任域的密钥。它绑定动态用户与只读检索证据，拒绝任意修改的提交；之后仍调用官方独立评分，不以签名代替评分。密钥不应分发给不可信训练候选端。跨机器部署需要管理员安全同步该密钥，不能把它存进任务列。

## JSONL 后端

请求：`{type:"request", request_id, action, payload}`；响应：`{type:"response", request_id, ok, result}`，失败带 code/detail/uncertain。协议 stdout 与 stderr 分离。保留 JSON 对象插入顺序：BFCL 工具 arguments 转换为字符串后是严格历史的一部分，不能对传输对象重新排序。只有哈希/持久证据采用规范排序。

Banking 的 user/evaluator 调用通过嵌套 `model_request` / `model_response` 帧，带父 request_id 与 call_id。宿主 broker 仅路由已配置的 user/evaluator 角色；忽略 worker 提供的模型名/URL/headers，不接受任意网络代理。当前支持的检索配置不需 embedding 外联。单请求执行计时在等待 broker 时暂停，broker 有独立 model_seconds，整个 episode 的计时持续。

没有 shell 可调用的 HTTP 模型服务，也没有进入 worker 的 API key。agent 与 user 的请求、响应及耗时分别记录。官方对未知本地模型可能给出 cost=0；本项目保留 usage，**0 不是已核实的免费成本**，计费须按服务方实际费率计算。

## 训练列映射

| 现有列 / 新协议 | 使用位置 |
|---|---|
| prompt / training_prompt | 初始题面；rollout 中仅向模型逐步释放 |
| tools / tool_schema_format | BFCL 官方定义或 Banking 官方工具，模型侧转换保留原语义 |
| rollout_mode / interaction | 统一 Slime 入口按模式分发，任务数据区仍分开；BFCL turns / tool_updates 不提前释放 |
| environment | 官方版本、任务初始配置；无 bwrap 路径/密钥 |
| ground_truth / verifier | 独立评分上下文 |
| audit.sample_id / 当前定位索引 | sample_id；不假设 Parquet 顶层有 sample_id |
| training_ready | slime 非评估模式的显式训练准入；本项目不写数据 |
| runtime / user_model / agent_model | 部署 JSON；不进入任务 hash 和旧 metadata |

`task_hash` 对完整任务环境、消息/轮次/工具定义绑定。批次跳过键为 sample_id + task_hash + config_hash；config_hash 含部署配置、GT、显式 run_version 与环境包版本。升级到 0.4.1 后旧键不会命中。只有生成完成或正常截断且评分为 pass 或 fail 才能跳过。异常和取消将释放本进程的 claim。账本按本机进程判活，多节点请分别使用独立账本。模型权重改变必须改变 run_version。账本的 running 行用 PID + boot_id/starttime 判活；进程消失则旧 attempt 标为 interrupted，新 attempt 从原状态重跑。不会使用旧 PID 恢复内存状态。已确认 request_id 在各 episode 的 requests.jsonl。

## slime loss

SGLang `/generate` 的请求直接使用 `input_ids`，响应读取 `meta_info.output_token_logprobs` 的 token ID 和 log probability；缺失/长度不一致即报错。`Generation` 中 prompt/output IDs 均来自当次真实提交和生成，绝不以对 assistant 文本再次分词代替输出 IDs。

训练时每次模型生成一个 slime Sample，tokens = 该次 prompt IDs + output IDs，response_length = output 数量，loss_mask 只覆盖本段 output，值为 1。用户、工具、之前轮次的 assistant 都仅作为该段 prompt；它们自身不重复计损失。同一 rollout 的子 Sample 共用 rollout_id/group_index/最终 reward，适配本地 slime 已有多 Sample rollout 汇总。Slime 0.4.0 评估每次尝试返回一个 Sample。详见 [混合训练](MIXED_ROLLOUT.md)。

交互分支的部分 rollout 恢复、路由专家重放暂不支持；拒绝相应参数。模板重渲染可能不同，所以不伪造单一连续 token 序列。真实 GPU 训练和线上 SGLang 服务尚需部署端启动并验收；当前测试涵盖实际 slime Sample 类型、SGLang 工具解析器及 token 对齐合同。

## 故障分类

- 正常模型答错/业务工具错误：轨迹有效，由官方评分为 fail/0 或其他官方结果。
- 无效元数据/伪造轨迹：verification.status=error，训练过滤。
- 工具进程/模型服务/协议/检索部署故障：record.status=error，保留 code、uncertain 与 partial 证据，训练过滤。
- 未完成时耗尽步数或生成长度预算会标记 truncated。最后一个允许步骤已达到终态时保留任务的终态和官方评分。
- 取消：记录 cancelled、清理进程，向调用方传播 CancelledError。

对任意用户提供的模型回调，不保证能停止其自行启动的外部线程或服务；async 回调应可取消。官方模型 client 的 HTTP 请求与会话可取消。worker 及其命名空间后代由后端清理。

## BFCL v2 的能力边界（2026-11-03）

- 普通工具环境的 kind=multi_turn 仍独立重放并调用官方状态/返回值/空轮 checker。
- 同一普通工具子集也可显式使用 kind=answer，独立重放反馈/历史后仅对最终非工具回答调用官方 agentic_checker；备选答案为 OR，不能当作参考调用程序执行。
- ast/relevance 继续走单次入口；relevance 预期由 GT.expect_tool_call 的严格布尔值决定，不由子集名决定。
- 缺失/未知 kind、版本 1、旧 GT 根标记、非法载荷或不支持组合都明确报错，不补旧字段或换判分器。
- memory/search 使用 `bfcl_v4_agentic` 和 AgenticAdapter；普通 BFCLAdapter 仍明确拒绝这些记录。新路由支持候选模型 bootstrap、快照克隆、受限网络 broker、可信轨迹与官方最终答案 checker，详见 [Agentic 协议和配置](AGENTIC.md)。
- 不改变数据的 training_ready；当前真实 v2 记录继续禁用训练，由数据会话后续单独验收启用。

详见 [验证器协议说明](/mnt/nfs_shared/milu/rlvr_verifier/docs/bfcl_v4.md) 与
[新版真实记录验收](/mnt/nfs_shared/milu/rlvr_verifier/adversarial/20261103_bfcl_v2/README.md)。

## 统一 τ-bench v2

`tau_bench` 使用数据端 `rl_tau_bench_environment_v1`，公共评分 spec 为 `tau_bench/version=1`，metadata 为 `{"tau_bench":{"environment":...}}`，完整 GT 原样独立传入。四领域及语言绑定、Slime 和 batch 入口见 [TAU_BENCH.md](TAU_BENCH.md)。旧 `tau3_banking` 是已弃用的 v1.0.1 历史兼容入口，不用于新训练。
