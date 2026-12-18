# 生成后端与蒸馏监督

Adapter/Session 推进任务环境；`GenerationBackend` 生成 student 动作；`DistillationSupervisor` 对已经生成的 token 准备 teacher 目标。环境奖励与 teacher 目标分别保存。

统一 Slime 入口仍为 `rollout_environment.slime.generate`。只有 `rollout_mode=interactive` 使用本项目的生成后端；其他任务继续走 Slime 默认生成。这些配置不会把 Slime 的普通生成、引擎调度或权重发布自动改成 Megatron。

## Student 生成

异步协议 `rollout_environment.generation.GenerationBackend`：

```python
generation = await backend(observation)  # messages / tools / step_index
```

返回 `rollout_environment.tokens.Generation`，必须带实际 `prompt_token_ids`、`output_token_ids`、逐输出 token 的 `output_log_probs`、任务 Adapter 可用的 `response`、文本和结束原因。`weight_version` 记录实际推理快照版本；全词表 MOPD 强制要求它，且整个交互 episode 只能有一个版本。不能用静态 checkpoint 名或预计版本冒充实际版本。

在 `ROLLOUT_ENV_CONFIG` 的 JSON 中增加以下字段；省略时保持原 SGLang 行为：

```json
{
  "tool_parser": "qwen25",
  "generation": {"backend": "sglang"}
}
```

示例只展示新增字段，须合并现有 BFCL/τ runtime 配置。默认地址来自 Slime router；可用 `generation.url` 覆盖。配置仅在受信任的训练端读取，数据行不能选择工厂或服务地址。

自定义后端使用同步工厂，返回异步可调用对象：

```json
{
  "generation": {
    "backend": "custom",
    "factory": "my_project.megatron_backend.build",
    "config": {"actor_name": "student-inference"}
  }
}
```

工厂签名为 `build(*, args, config, sampling_params)`。自定义分支不构造 SGLang `GenerateState`。需要本地套 chat template 时，可复用 `TokenGenerationBackend`。下面是自有 Megatron Ray actor 的接入形状，`worker`、`tokenizer`、`parse_response` 由部署工厂提供：

```python
from rollout_environment.generation import TokenGenerationBackend, TokenResult

async def generate_tokens(input_ids, sampling_params):
    result = await worker.generate.remote(
        input_ids=input_ids, sampling_params=sampling_params)
    return TokenResult(**result)

backend = TokenGenerationBackend(
    tokenizer, generate_tokens, sampling_params,
    parse_response=parse_response, context_length=32768,
)
```

RPC 返回 `output_token_ids`、`output_log_probs`、`text`、`finish_reason`，以及可选的 `weight_version`、`metadata`。`parse_response(text, tools)` 解析 assistant 消息/工具调用，可以独立实现；不必依赖 SGLang 解析器。`length` 截断不会解析不完整工具调用。

工具调用 ID 必须在整条轨迹中唯一，并与对应工具结果的 ID 一致。默认 `SGLangModel.parse()` 使用每次响应独立的 UUID 前缀与调用序号（`call_<uuid>_<index>`），支持跨轮次、并发调用和新建后端实例；只生成结构化消息的关联 ID，不改写采样文本、token IDs 或 logprobs。自定义解析器也须满足这一约定。旧配方的唯一 ID 包装器可以继续使用，但默认 SGLang 路径已不需要额外包装。

输入 IDs 原样保存，输出不重新分词。后端须确保 logprob 的分布约定与 learner 一致，包括温度、top-p/top-k；长度相等不足以证明数值语义一致。工厂和外部服务负责模型加载、权重同步、资源生命周期。工厂按 episode/预热阶段调用，应返回服务客户端或复用已有 worker。BFCL Agentic 记忆预热和查询也使用同一工厂，配置摘要纳入缓存身份。

本次实现的是后端协议、默认 SGLang 适配和通用 token 回调适配，没有实现特定版本的 Megatron 推理集群。完整切换 student 还需部署 actor/RPC，并适配 Slime 外层调度与权重发布。直接调用后端协议不需要启动 SGLang；Slime 默认 rollout 调度仍有 SGLang 依赖。

## Teacher 监督

Slime 训练增加 sample hook：

```bash
--rollout-sample-hook-path rollout_environment.supervision.prepare_supervision
```

它逐个处理普通 Sample 和每个交互片段，已有环境奖励也会执行。评估、未启用 OPD、removed/aborted 样本跳过。交互 OPD 缺少该 hook 会在生成前报错；不支持 `group_rm=True`。如果其他 hook 会修改 tokens/mask，把监督 hook 放在最后。

交互环境失败的样本没有 teacher 目标，不能进入 MOPD 的训练数据转换。使用动态过滤器 `rollout_environment.supervision.keep_trainable_group`，它支持嵌套片段并丢弃含 removed/aborted/无有效输出的采样组，由 Slime 补采。正常完成但任务得 0 分的组会保留。如果已有自定义动态过滤器，在其中组合此判断。

`DistillationSupervisor.prepare(SupervisionRequest)` 返回 `DistillationTarget`：

| kind | 保存位置 | 用途 |
|---|---|---|
| `sampled` | `Sample.teacher_log_probs` | teacher 对 response token 的 logprob |
| `hidden` | `Sample.opd_target` | 全词表 MOPD 的不可变 hidden 描述符 |
| `learner` | 元数据延后计算标记 | Slime Megatron 训练前向计算 teacher logprob |

请求只包含实际 tokens、response 长度、mask、index 及领域/来源路由信息，不含 GT、私有任务行或环境奖励。teacher 读取完整上下文；只有 student response 中 mask=1 的位置贡献 loss，其他 response 位置仍保留数组对齐。

默认 `supervision.backend=auto` 根据 Slime 参数选择实现，也可显式设 `slime_sampled`、`slime_megatron`、`slime_full_vocab`；与 learner 不匹配会报错。自定义监督配置：

```json
{
  "supervision": {
    "backend": "custom",
    "factory": "my_project.teacher.build",
    "config": {"teacher_version": "immutable-v1"},
    "task_reward": "preserve"
  }
}
```

工厂 `build(*, args, config)` 返回带异步 `prepare(request)` 的对象，返回的目标类型须与 Slime loss 匹配。teacher 权重更新必须同步修改其不可变版本/配置。

默认保留任务奖励。普通样本没有 reward 且原 RM 指向已执行的 teacher hook 时，填 0 避免重复请求；如果是独立任务 RM，则留给 Slime 正常评分。纯蒸馏可设 `supervision.task_reward="zero"`，原奖励保存在 `metadata.environment_reward`。

teacher 故障直接报错，不转成零奖励训练样本。token、mask、teacher 配置变化使监督指纹失效并重新准备；相同输入重复调用不重复请求。此轮未改造 Slime 的旧 replay 入口；其 sampled 路径仍把 teacher JSON 放入 reward，不能直接与新后处理混用。回放接入须改为独立准备 teacher 目标并保留标量任务奖励。

### 外部 sampled OPD

```bash
--use-opd --opd-type sglang \
--custom-generate-function-path rollout_environment.slime.generate \
--rollout-sample-hook-path rollout_environment.supervision.prepare_supervision \
--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group \
--custom-rm-path rollout_environment.supervision.sampled_task_reward \
--rm-url http://TEACHER_HOST:PORT/generate \
--custom-reward-post-process-path rollout_environment.slime_rewards.post_process_rewards
```

Slime 0.4.0 会在所有分段已有环境分数时调用空批量 RM。上面的 `sampled_task_reward` 支持空列表，保留任务分，teacher 只由 sample hook 请求。单教师旧入口 `slime.rollout.on_policy_distillation.reward_func` 仅接受单样本，环境会在执行前拒绝该配置。后处理按 rollout 聚合标量分数，检查每个训练段的 teacher 目标对齐。

上述示例给没有独立任务分的普通训练样本填 0，适用于该部分只做蒸馏的情况。普通任务也需要业务奖励时，配置能接受 Sample 和列表（含空列表）的任务 RM，并独立指定 teacher_url。评估时 hook 跳过 teacher，普通评估数据集要配置自己的 custom_rm_path。

如果任务 RM 和 teacher 都是远程服务，可在部署 JSON 中设 `supervision.teacher_url="http://TEACHER_HOST:PORT/generate"`，将 `args.rm_url` 留给任务 RM。该覆盖只作用于 teacher 的参数副本，不改变任务评分配置。多 teacher 模式使用领域 registry，不与 `teacher_url` 同时配置。

同 tokenizer/词表由部署保证；接口额外验证 teacher 返回的实际 response token IDs。完整 input logprob 数组须与请求 tokens 等长，首个无前缀 token 可为 null。

`--opd-domain-config` 继续用 `slime.opd.sampled` 路由。本机 Slime 0.4.0 已保留显式指定的上述后处理函数。

### Megatron sampled teacher

```bash
--use-opd --opd-type megatron --opd-teacher-load /path/to/teacher_checkpoint \
--custom-generate-function-path rollout_environment.slime.generate \
--rollout-sample-hook-path rollout_environment.supervision.prepare_supervision \
--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group \
--custom-reward-post-process-path rollout_environment.slime_rewards.post_process_rewards
```

teacher 在 Slime learner 中前向计算，hook 不请求 teacher HTTP。student 可继续使用 SGLang；此配置不切换 student 引擎。普通任务需要纯蒸馏时显式设 `task_reward="zero"`，否则配置自己的任务 RM。

### 全词表 MOPD

在已有 `train_mopd.py` / `run-full-vocab.sh` 配置中增加统一生成入口、监督 hook 和上述动态过滤器，继续用 `--use-opd --opd-objective full_vocab_reverse_kl --opd-config ...`。**不加 custom reward postprocessor，也不加 `--opd-type`**。

复用 `slime.opd.rollout.reward_func` 准备 hidden 描述符，但不覆盖环境奖励。此 loss 只使用蒸馏目标；环境奖励保留作记录。每个片段携带实际 student 权重版本，learner 原有策略滞后检查继续生效；缓存满的 429 延后机制保留。

沿用现有 MOPD 的 tokenizer、模型、PP/CP、精度和资源限制。交互训练入口目前要求 `rollout_top_p=1`，其他值需要额外的 nucleus replay 数据，尚未适配；评估不受此限制。

## 验证边界

CPU 测试覆盖自定义生成回调、SGLang token/版本保留、真实 Slime sample hook 与训练数据转换、本地 HTTP sampled teacher / hidden target、奖励保留、评估跳过、故障处理和多轮分组。实际模型、Megatron 生成服务及 GPU 参数更新仍需后续集群联调。

## Harbor 完整任务分支

`harbor` 的 coding agent 循环由 OpenEnv / Harbor 服务驱动，因此不调用逐轮 `GenerationBackend`。其模型 endpoint 单独放在 `harbor.llm_url`；Megatron student 需要提供 OpenEnv 可捕获的 HTTP 推理协议，不能直接填入 token 回调工厂。返回的 Slime 片段仍经过同一个 `prepare_supervision` hook，可使用 sampled 外部 teacher 或 Megatron teacher。当前 OpenEnv 返回协议不含实际 weight_version；Harbor 的 full_vocab_reverse_kl 通过 `train_mopd.py` 的同步批次绑定接入：`prefetch_rollouts=false`、`sync_policy_binding=true`，配合 Harbor `policy_binding=slime_sync`。版本由 learner 发布记录及所有受管理推理实例的实际状态共同确认，任务行或部署不能手填版本；其他 Harbor 全词表路径仍拒绝。详见 [Harbor 接入](HARBOR.md)。

## 0.4.2 与全词表 MOPD 的监督行选择

从环境包 0.4.2 起，Slime 教师目标中的 `rows` 必须与输入样本的监督掩码一致。校验摘要使用原始 token、响应长度和规范区间。未提供区间的旧目标继续按四参数摘要校验。空区间列表表示跳过全屏蔽样本，仍保留原始任务分数。

部署时先在生成节点和 learner 安装同一版本的环境包，再启用 Slime 的 `opd.row_selection: auto`。仍使用 0.4.1 环境时应将该项设为 `'off'`。安装包只包含环境 Python 模块和资源锁文件，外部沙箱、vendor 资源和验证器仍按部署文档配置。
