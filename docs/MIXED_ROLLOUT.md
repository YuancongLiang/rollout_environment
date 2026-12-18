# 单轮与交互任务混合训练

统一生成入口保持不变：

```bash
--custom-generate-function-path rollout_environment.slime.generate \
--metadata-key metadata
```

只有 `rollout_mode == "interactive"` 才进入交互环境；其他值，包括 `single`、缺失、null 和未知字符串，直接调用 `slime.rollout.sglang_rollout.generate(args, sample, sampling_params)`。不会根据 adapter、消息数量或 source 猜测任务模式。多条历史消息也可以作为一次默认生成的 prompt。

## 数据传递

2026-12-15 的交互导出使用 `--input-key prompt --metadata-key metadata`，数据文件、准入和抽样限制见 [三方复核](SLIME_040_HANDOFF.md)。普通 BFCL 证据优先写入原始 audit.sample_id。旧输入缺少该字段时回退到 metadata.sample_id，最后才用尝试序号。不同尝试仍保留各自的 rollout_id。

Slime 的 Dataset 不会自动把任意顶层列复制到 Sample。训练导出时将模式保留在以下任一位置，并用 `--metadata-key metadata` 加载对象：

1. `metadata.rollout_task.row.rollout_mode`：已有完整交互任务行，优先读取。
2. `metadata.rollout_mode`：没有上述行内字段时的回退位置。

行内字段存在时，即使值是 null，也以行内值为准。避免在两个位置写冲突值；只有 adapter 而没有模式不会启动环境。

普通样本的 metadata 示例：

```json
{"rollout_mode":"single"}
```

其 prompt、label、rm_type/custom_rm_path 等仍按现有 Slime 单轮配置提供。默认分支原样传递 args、Sample 和 sampling_params，不读取 `ROLLOUT_ENV_CONFIG`，不要求 rollout_task，不施加交互环境的参数限制。外层 Slime `generate_and_rm` 继续负责 hooks 和原有评分。

交互样本在导出器中这样构造 metadata（`row` 是完整原始任务行）：

```python
from rollout_environment.slime import interactive_metadata
metadata = interactive_metadata(row)
```

该函数只接收明确标记 interactive 的行。普通 BFCL 历史行缺少 adapter 时，仅在工具格式为 bfcl_v4 且 v2 验证器类别和 kind 符合普通多轮合同时兼容。请在新导出中显式提供 rollout_adapter。

当前入口为 `bfcl_v4`、`bfcl_v4_agentic`、`tau_bench`、`harbor`。Harbor 的服务配置和任务身份见 [OpenEnv / Harbor 接入](HARBOR.md)。运行配置通过 `ROLLOUT_ENV_CONFIG` 提供；训练准入仍要求行的 `training_ready is True`。本次未修改正式数据的就绪状态。私有 GT、未来消息和 τ 的 dedup_prompt 不能拼入首轮 prompt；τ 的可见首轮由环境构造。

如果导出器还给 Sample 配置了 `generate_function_path`，Slime 会优先使用该路径；要统一分发，留空或设置为本入口。

## 返回与奖励

普通任务返回一个 `Sample`；交互训练返回每次 assistant 生成对应的 `list[Sample]`，共享 `rollout_id`、`group_index` 和最终环境奖励。工具和模拟用户输出不参与输出损失。Slime 外层 hooks 对每个最终 Sample 执行一次，已有环境奖励不重复计算。

Slime 0.4.0 评估会展开列表，所以交互评估每次尝试返回一个 Sample。BFCL 与 τ 以最后一段展示，`episode_segments` 和 `episode_output_tokens` 记录整条轨迹的段数和输出长度，`rollout_record` 指向完整证据。内置 response_length 仍对应展示段。Harbor 评估约定见 [Harbor 接入](HARBOR.md)。

混合训练建议配置下列过滤器。正常的业务零分保留。含有已中止、移除或无有效训练段的组整体丢弃，Slime 补采。自定义过滤器需合并同样的判断。环境故障在评估和没有过滤器的训练中抛错，准入、全局参数和已识别的资产配置错误直接报错。持续的服务故障仍需 Slime 的补采上限保护。

```bash
--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group
```

对于 GRPO/GSPO/CISPO 等使用组内奖励归一化的训练，再添加：

```bash
--custom-reward-post-process-path rollout_environment.slime_rewards.post_process_rewards
```

该 hook 按 `group_index` 分题，每个原始 rollout 只贡献一次最终奖励，再把归一化值广播给它的所有片段。避免长 episode 影响组均值，也避免不同题的奖励混在一起归一化。普通单轮样本沿用同样的组内均值和样本标准差计算；未启用奖励归一化时原样返回奖励。Slime 标准数据源会设置 group_index/index；自定义数据源也须提供它们，或者提供 group_index/rollout_id。若已有自定义奖励后处理，需在其中保持同等的按 rollout 聚合语义。

当前混合方案使用逐样本评分（`group_rm=False`，不加 `--group-rm`）。交互奖励是标量，因此共享配置使用默认空 reward_key；普通 RM 应返回标量或由调用方统一奖励类型。自定义动态过滤器需支持交互的片段列表；不要直接使用只接受普通 Sample 的过滤器。交互分支仍不支持 partial_rollout、路由专家/概率重放，混合训练应关闭这些选项。它们在纯普通任务上的默认行为不变。

含 BFCL Agentic 时，每次同步候选权重后仍须先调用 `prepare_agentic_samples`；可以传入混合样本列表，该阶段只处理标记 interactive 的 bfcl_v4_agentic 样本，其他样本不变。详见 [Agentic 接入](AGENTIC.md)。

## OPD 混训

OPD 混训需要独立的 `rollout_environment.supervision.prepare_supervision` sample hook，让已有环境奖励的片段也准备 teacher 目标。sampled 外部 teacher 使用本页奖励后处理，不再使用把 reward 当作 teacher JSON 的旧后处理；全词表 MOPD 不配置奖励后处理。可插拔生成后端、teacher 类型及完整配置见 [生成与蒸馏接口](GENERATION_AND_DISTILLATION.md)。

## 旧 Banking

`tau3_banking`（官方 v1.0.1）自 2026-11-04 起已弃用，仅保留旧实验兼容及历史证据，不作为新训练入口。新 Banking 任务统一使用 `tau_bench`、`environment.domain="banking_knowledge"` 和 v2.0.0 数据合同，见 [τ 接入](TAU_BENCH.md)。旧任务、GT 和轨迹不能只改 adapter 名字迁移。

旧接口代码未删除；若确需复现历史 Slime 实验，旧 task 结构还需显式设置 `metadata.rollout_mode="interactive"`。旧 `examples/banking.py`、v1.0.1 配置与 shell 部署文档只用于历史复现。
