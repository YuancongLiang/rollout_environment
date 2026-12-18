# rollout_environment

当前环境包为 **0.4.1**，目标训练框架为本机 **Slime 0.4.0**。使用新发布的交互数据时请看 [Slime 0.4.0 接入与复核](docs/SLIME_040_HANDOFF.md)。

为 slime 提供 BFCL V4 普通多轮、Agentic memory/search、统一 τ-bench v2 四领域文本任务的交互环境，并支持与 Slime 默认单轮生成混合训练。旧 `tau3_banking`（v1.0.1）已弃用，仅保留历史兼容。BFCL / τ 的每个交互 rollout 使用独立的 bwrap 常驻 Python 进程，工具状态跨步骤保留；模型调用在受信任的 Runner 端执行。BFCL / τ 评分仍从 `rlvr_verifier.RLVRVerifier.verify` 分发。新增 `harbor` 入口复用 OpenEnv Harbor 服务，由 Harbor 管理 coding agent、沙盒和 verifier。

| 能力 | 当前状态 |
|---|---|
| BFCL base / miss_func / miss_param / long_context | 已实现，真实 bwrap 正负例与旧路径对照通过 |
| 统一 `tau_bench` v2：四领域 × 中英文 | 已实现；独立 v2 源码/依赖、官方语言绑定、双端状态、ALL 评分和 Slime 接口，详见 [接入说明](docs/TAU_BENCH.md) |
| 自建 τ Banking | 已支持 99 条英文 `tau-banking-selfmade`，同一 `tau_bench` 路由；注册文件绑定任务与评分，见 [配置说明](docs/TAU_CUSTOM_BANKING.md) |
| 旧 Banking `bm25`（已弃用） | 历史兼容：模拟模型经真实 HTTP 链路驱动官方工具、动态用户、独立评分及断点跳过，最终联调通过 |
| 旧 Banking `bm25_grep` / `grep_only`（已弃用） | 同一官方适配器，验收范围见报告 |
| 旧 Banking `terminal_use`（已弃用） | 2026-11-03 已修复本机嵌套限制；官方 shell、隔离检查、正负评分通过，模型联调使用模拟服务 |
| slime 按 rollout_mode 分发、实际 token IDs、逐次生成 Sample | 已实现，真实 Sample 类型和解析器测试；未启动 GPU RL 训练 |
| 可插拔 student 生成 / 独立 teacher 监督 | SGLang 默认后端、自定义 token 后端、sampled OPD / Megatron teacher / 全词表 MOPD 接入；见 [生成与蒸馏接口](docs/GENERATION_AND_DISTILLATION.md) |
| BFCL Agentic：KV / vector / rec_sum | 已实现；15 组完整前置链、CPU 向量、快照克隆与可信评分通过 |
| BFCL Agentic：web_search 两种配置 | SerpAPI / 已有 JSON HTTP 服务可切换；本地 HTTP 与公网抓取通过，真实搜索待配置凭据/endpoint |
| `harbor`：OpenEnv / Harbor coding agent rollout | 已接入 HTTP MCP、token/mask 转换、环境奖励及同步版本绑定的全词表 MOPD；CPU 模拟联调通过，真实沙盒/模型待部署，见 [接入说明](docs/HARBOR.md) |
| 本地 Runner 的 E2B、语音、Banking embedding/reranker 检索 | 未实现；Harbor 分支可由远端 Harbor 选择沙盒 |

[验收报告](docs/ACCEPTANCE.md)列出实际证据与限制。[接口和训练说明](docs/PROTOCOL.md)、[部署说明](docs/DEPLOYMENT.md)。

旧 Banking 的历史部署使用专用 AppArmor profile 和非 root worker 启动身份；`milu-rollout-runtime.service` 已启用以恢复只读源码挂载。两层沙盒职责、复建和回滚见 [shell 部署说明](docs/SHELL_DEPLOYMENT.md)。配置了 `host_uid` 的部署需要由管理员身份的 Runner 启动，模型生成仍在训练端执行。

## 使用现有本机环境

```bash
cd /mnt/nfs_shared/milu/rollout_environment
export PYTHONPATH=/mnt/nfs_shared/milu/rollout_environment:/mnt/nfs_shared/milu/rlvr_verifier:/mnt/nfs_shared/milu/slime-0.4.0
export ROLLOUT_ENV_CONFIG=/mnt/nfs_shared/milu/rollout_environment/configs/local.json

# 只检查 bwrap/Python/source 启动；完整任务验收见报告。
/mnt/nfs_shared/miniconda3/envs/data/bin/python -m rollout_environment.cli doctor \
  --config configs/local.json --adapter bfcl_v4

# BFCL 模型交互及独立评分；从 current 元数据索引查找，不使用 prepared 快照。
/mnt/nfs_shared/miniconda3/envs/slime/bin/python examples/bfcl.py --source-id multi_turn_base_0 \
  --ledger /mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/example_bfcl.sqlite

# 新 Banking 使用统一 v2 入口（BM25 文本）。
/mnt/nfs_shared/miniconda3/envs/slime/bin/python examples/tau_bench.py \
  --domain banking_knowledge --language en --task-id task_001 \
  --ledger /mnt/nfs_shared/datasets/scaffold/rollout_mode_dispatch_20261104/example_tau_banking.sqlite
```

`examples/bfcl.py` 的 Parquet 读取需要已有 data/slime 环境中的 pyarrow；可使用 slime Python 执行该例。Banking 的独立 `.venv-banking` 不含 pyarrow。模型配置示例保留原 `Qwen3.8-27B` 地址，该服务已由用户释放以腾出训练 GPU，运行上述模型示例前需配置可用服务；被测模型与 user 模型可分别配置。本次最终联调按用户要求采用本地模拟模型，复现命令见验收报告，不占用 GPU。`/chat/completions` 示例是评估路径，不冒充有实际 token 对齐的训练路径。

## slime 接入

下面的 GRPO 示例使用发布版中的 99 条可训练银行数据。Slime 默认输入键是 input，这份 JSONL 需要显式使用 prompt。普通单轮混训仍需按各自的字段配置导出。

```bash
--prompt-data /mnt/nfs_shared/datasets/rl-all-version1/current/metadata/slime_interactive_export/train.jsonl \
--input-key prompt \
--custom-generate-function-path rollout_environment.slime.generate \
--metadata-key metadata \
--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group \
--custom-reward-post-process-path rollout_environment.slime_rewards.post_process_rewards
```

该入口只把 `rollout_mode == "interactive"` 的样本交给环境，其他样本（包括缺失模式）走 Slime 默认生成与原有评分。可在同一训练 batch 混合使用。元数据映射、GRPO 奖励归一化 hook 和参数要求见 [混合训练说明](docs/MIXED_ROLLOUT.md)。

通过 `--metadata-key metadata` 传入 JSON 对象，形状如下；完整字段见协议文档：

```json
{"rollout_task":{"adapter":"bfcl_v4","row":{"prompt":[],"verifier":"...","ground_truth":"...","tools":"...","environment":"...","interaction":"...","tool_schema_format":"bfcl_v4","rollout_mode":"interactive","training_ready":false}}}
```

`row` 使用完整任务行；示意中的空数组/省略号不能直接运行。新 Banking 使用 `adapter="tau_bench"` 和完整 v2 `row`，其中 `environment.domain="banking_knowledge"`。旧 `tau3_banking` 已弃用。训练入口检查该记录的就绪标记；评估模式可验证尚未启用的记录。本项目没有修改正式数据的就绪状态。

默认 SGLang 后端须将 `configs/local.json` 中 `tool_parser` 和 `chat_template_kwargs` 配成模型对应的解析器/模板；自定义生成后端及独立 OPD 监督见 [生成与蒸馏接口](docs/GENERATION_AND_DISTILLATION.md)。训练返回同一 `rollout_id` 的多个 `Sample`：每次 assistant 生成独立一个训练段，保留提交给服务的 prompt IDs 与服务返回的 output IDs / logprobs。工具和模拟用户只在 prompt 内，不参与输出损失。模板重写历史、动态工具释放不要求整段 token 前缀不变。评估每次尝试只返回一个 Sample，完整轨迹见 `metadata.rollout_record`。业务失败保留官方分数。环境故障在评估和未配过滤器的训练中抛错，启用上述过滤器时训练会丢弃含失败尝试的整组并补采。

交互分支的 `partial_rollout`、路由专家重放等未接入的选项明确报错；中断从新 attempt 重跑。检查点账本只用于批量评估，不用于跳过新权重的训练 rollout。

## 固定版本

- BFCL：`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`，复用现有 `bfcl_worker.handle`、官方工具和 checker。
- 统一 τ-bench：官方 `v2.0.0`，提交 `989d3285ae669e49503324bdb9981bf14fccedeb`，见 [TAU_BENCH.md](docs/TAU_BENCH.md)。
- 旧 τ³-Banking（已弃用）：官方 `tau2-bench` tag `v1.0.1` 对应 `fc0055dc4e0a316c3f83133267fbd6faaa770992`。
- srt：`@anthropic-ai/sandbox-runtime@0.0.23`。
- 源码、任务、知识文档逐文件 SHA256：[assets.lock.json](rollout_environment/assets.lock.json)；Python 依赖：[requirements-banking.lock](requirements-banking.lock)。

不改动已有单次 BFCL、代码题或 SandboxFusion 链路。`rlvr_verifier/core.py` 提供显式的 `interactive_verifiers` 注册参数，禁止覆盖已有路由；无注册时旧行为不变。


BFCL 当前协议已更新为 version="2"，显式 params.kind 决定判分；不再接受 v1 verifier 或 GT 根层 kind/schema。
普通 BFCL 运行器共享验证器的 v2 校验；memory/search 使用显式 `bfcl_v4_agentic` 路由。Agentic 的 bootstrap 阶段、服务切换、命令及验收见 [Agentic 接入说明](docs/AGENTIC.md)。

Agentic 训练在每次候选权重同步后，先调用 `prepare_agentic_samples`，再调用 `slime.generate`；只配置 custom-generate 参数不会隐式生成记忆。完整示例见 `examples/agentic_slime_stage.py`。
