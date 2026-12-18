# OpenEnv / Harbor 接入

`rollout_environment.slime.generate` 已支持 `harbor`。只有 `rollout_mode="interactive"` 且 `rollout_adapter="harbor"` 的样本进入这个分支；其他模式继续走 Slime 默认生成。

Harbor 接管 coding agent 的完整循环、任务沙盒及 verifier；本项目通过 OpenEnv 的 HTTP MCP `run_rollout` 获取结果，转换成 Slime Sample。不再套 bwrap，不调用 BFCL/τ 的 EpisodeRunner，也不再调用一次 RLVR verifier 覆盖 Harbor 奖励。可运行的任务和 harness 由远端 Harbor 安装及数据集决定，例如 Terminal-Bench、SWE 类任务；仅设置 adapter 不会自动下载这些任务。

## 服务与配置

参考版本固定在 [依赖记录](../rollout_environment/harbor-dependencies.lock.json)：OpenEnv `3659dc73eb8114724209e642eee749cd94348ce3`，Harbor `0.25.0`。接口依据是该提交的 [Harbor models](https://github.com/openenv/OpenEnv/blob/3659dc73eb8114724209e642eee749cd94348ce3/src/openenv/harbor/models.py)、[MCP client](https://github.com/openenv/OpenEnv/blob/3659dc73eb8114724209e642eee749cd94348ce3/src/openenv/core/mcp_client.py)。升级后应重新验证 token、mask、sampling 和会话合同。

Slime worker 只安装轻量 HTTP 依赖：

```bash
cd /mnt/nfs_shared/milu/rollout_environment
python -m pip install -e '.[harbor]'
export ROLLOUT_ENV_CONFIG=/mnt/nfs_shared/milu/rollout_environment/configs/harbor.example.json
```

OpenEnv / Harbor 放在独立的 Python >=3.12 服务环境，避免其 sandbox SDK 和 web 依赖影响训练环境：

```bash
python -m pip install -r /mnt/nfs_shared/milu/rollout_environment/requirements-harbor-server.txt
export OPENENV_HARBOR_TRIALS_DIR=/mnt/nfs_shared/datasets/scaffold/rollout_harbor_integration_20261125/trials
openenv harbor serve \
  --dataset 'terminal-bench@2.0' \
  --llm-url http://127.0.0.1:18000/v1 \
  --model student \
  --host 0.0.0.0 --port 18080 --capture-port 18081 \
  --max-output-tokens 8192 --expose direct
```

这是部署示例，当前没有自动启动 GPU 推理、Docker/E2B 任务或下载训练数据。`student` 必须替换为实际 served model ID。沙盒必须能访问 capture proxy，服务必须能访问 student endpoint；跨机器或云端沙盒不能使用仅本机可达的地址，需按 OpenEnv 的网络部署设置 `--expose`。Docker 需要服务侧可用的 Docker daemon；E2B 等凭据配置在服务侧。

[配置示例](../configs/harbor.example.json) 的 `harbor` 对象可合并进已有 ROLLOUT_ENV_CONFIG。主要字段：

| 字段 | 含义 |
|---|---|
| `base_url` | OpenEnv 服务根地址，代码追加 `/mcp` |
| `llm_url`、`model`、`provider` | Harbor 调用的 student；不使用顶层 `generation` 配置 |
| `datasets` | 允许任务引用的 split/spec 列表；服务也须加载对应数据 |
| `harness`、`sandbox` | 例如 `opencode`、`docker`，或服务支持的其他组合 |
| `reward_key` | 多奖励任务明确选择的评分字段；空字符串使用 Harbor 自己的规则 |
| `max_output_tokens` | 必须和服务 `--max-output-tokens`、Slime `max_new_tokens` 一致 |
| `agent_step_limit`、`agent_timeout_sec` | 每次任务的模型调用次数和 agent 时间上限 |
| `timeout_seconds` | 客户端等待任务的上限，应覆盖建沙盒、agent 和 verifier 时间 |
| `cleanup_timeout_seconds` | 会话关闭等待上限 |
| `artifact_root` | 每次尝试的 record.json 所在目录 |

可选 `api_key_env` / `auth_header` 指定 student 密钥的环境变量名/请求头；`server_api_key_env` 指定访问受保护 OpenEnv 服务的 Bearer 凭据。配置和数据中不要放密钥值。任务行不能指定 endpoint、harness、sandbox、密钥或 Python 工厂；这些只由可信部署配置决定。

## 数据合同

下面是交给 Slime 的一条结构示例。`task_id` 与 `task_index` 必须从当前服务 Task API 查询得到，示例 ID 不能直接训练。训练就绪必须独立审核；本次没有修改正式数据或 training_ready。

```json
{
  "prompt": "",
  "metadata": {
    "domain": "code",
    "rollout_task": {
      "adapter": "harbor",
      "row": {
        "rollout_mode": "interactive",
        "rollout_adapter": "harbor",
        "training_ready": false,
        "environment": {
          "split": "terminal-bench@2.0",
          "task_index": 0,
          "task_id": "<Task API 返回的真实 task_id>"
        }
      }
    }
  }
}
```

Task API：`GET /harbor_env/splits` 查询数据集，`POST /harbor_env/task` 请求 `{"split":"terminal-bench@2.0","index":0}` 查询任务身份。保持服务数据集版本和索引稳定。代码会校验返回 task_id、harness、sandbox；重复使用错误索引不会被当作当前题的有效训练。`rollout_task.adapter` 可省略，回退读取 row.rollout_adapter；显式设置时必须一致。

Agent 的 instruction 来自 Harbor 任务目录，工具结果来自真实沙盒。row 的 prompt、ground_truth、参考解不会随 run_rollout 请求发送。`environment` 目前严格只接受 split、task_index、task_id。

## Slime 训练与监督

```bash
--custom-generate-function-path rollout_environment.slime.generate \
--metadata-key metadata \
--rollout-top-p 1 \
--rollout-top-k -1 \
--rollout-temperature 0.8 \
--rollout-max-response-len 8192 \
--custom-reward-post-process-path rollout_environment.slime_rewards.post_process_rewards \
--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group
```

继续使用现有 Slime 的训练/调度命令，以上为相关附加项。混训的组归一化和嵌套 Sample 处理见 [混训说明](MIXED_ROLLOUT.md)。`group_rm`、partial rollout、路由/概率重放关闭。

训练逐轮返回 `list[Sample]`，共享 rollout_id / group_index / Harbor 最终奖励。只接收 `rollout_type=train`、`capture_level=tokens`，以及有效 agent turn：

- prompt IDs 和 completion IDs 原样使用，不重新分词；历史上下文不会再次分配 response loss。
- 官方 mask 是完整 prompt+completion 长度，要求 prompt 部分全为 0，截取 completion mask 写入 Slime。部分 completion mask=0 会保留，不改成全 1。
- 排除 auxiliary、discarded、trainable=False、全零输出 mask 的 turn。共享 node_id 去重；同一 node 数据冲突则排除整个 rollout。
- 严格检查 token/logprob 对齐、有限数值、实际提交的采样策略、输出长度和可选 context 上限。length turn 标为 TRUNCATED。
- 正常评分为 0 的任务保留；未判分、服务失败、无有效训练 turn 均 ABORTED/remove_sample，记录错误。过滤器按整个采样组排除并由 Slime 补采；持续部署故障应先修复服务。

训练 sampling 只支持正温度、全词表分布（top_p=1，top_k=-1/0，惩罚项为中性值），并逐轮核验 submitted sampling。top-p/top-k 截断、stop/stop_token_ids、seed、min_new_tokens、自定义 logits 处理等未支持参数会在调用前报错。Slime 的三项文本解码显示开关不改变捕获的 token；可读 text 采用 Harbor 返回值。

OpenEnv 当前 run_rollout 不接收每次请求的 max_new_tokens。客户端要求该值与部署声明一致，服务用 `--max-output-tokens` 实施限制，并检查返回长度。这个值是**每个模型调用**上限；总调用数由 agent_step_limit 限制。客户端不能远程修改服务的 cap。

OPD 增加：

```bash
--rollout-sample-hook-path rollout_environment.supervision.prepare_supervision
```

Harbor 片段进入同一独立监督流程，支持 sampled 外部 teacher、Slime Megatron teacher，以及下述同步版本绑定模式的全词表 MOPD。OpenEnv 当前不返回实际 weight_version；同步模式通过 Slime 协调器及受管理推理实例的确认建立版本来源。未启用该模式的 Harbor 全词表 MOPD 仍会明确拒绝。

Megatron 作为 student 时，需要额外提供 OpenEnv 支持的 HTTP 模型服务以及实际 token/logprob 捕获；本项目的逐轮 TokenGenerator 回调不会自动用于 Harbor harness。Slime 外层默认调度仍有其自身的 SGLang 依赖。

## 评估和生命周期

评估传 `purpose=eval`、eval_sampling，可接受 text-only 结果；返回一个任务级 Sample，确保多轮任务不会被重复计入评估分母。该 Sample 无伪造 tokens/logprobs，response_length=0，artifact 标记 trainable=False，仅用于评分和文本查看。训练分支绝不把这种结果降级接收。评估故障记录错误并抛出异常。训练时配置过滤器才会返回 ABORTED 供整组过滤。

一次 episode 创建一个独立 HTTP MCP session，调用 run_rollout 后关闭 session；超时/取消也尝试关闭。取消继续向 Slime 传播，不会被当成任务奖励。请求不自动重试，以免在未知执行状态下重复创建任务。关闭失败会留下不含凭据的告警；远端沙盒最终回收仍由 Harbor 的超时与清理逻辑负责，不能把 HTTP 断开当作云沙盒已销毁的证明。

记录含任务身份、实际训练片段、奖励和 trial/session 关联信息，不落盘 API 请求头或密钥。OpenEnv 服务自身的详细 trial/工具/verifier 记录保存在 OPENENV_HARBOR_TRIALS_DIR。

CPU 验证覆盖实际 HTTP MCP 请求/关闭、取消/超时、Slime Sample 转换、上下文与部分 mask、重复节点、辅助/丢弃轨迹、错误排除、eval、采样限制和原有混训路由。本次未运行真实 Docker/E2B coding agent、GPU 推理或优化器步骤。

## 全词表 MOPD：同步批次版本绑定

使用本机已更新的 `/mnt/nfs_shared/milu/slime-0.4.0/train_mopd.py`。OPD YAML 的 `opd` 下新增：

```yaml
opd:
  prefetch_rollouts: false
  sync_policy_binding: true
  max_policy_lag_optimizer_steps: 1
  # 保留已有 teachers、domains、placement 等配置
```

`sync_policy_binding` 默认 false，不改变已有全词表 MOPD 行为。与 prefetch_rollouts=true 同时配置会在启动前报错。本版不支持此模式下的预取。

部署使用 [harbor-sync-mopd.example.json](../configs/harbor-sync-mopd.example.json)，关键字段：

```json
{
  "harbor": {
    "policy_binding": "slime_sync",
    "llm_url": "managed",
    "model": ""
  }
}
```

这些是对现有 Harbor 配置的补充；base_url、datasets、sandbox、artifact_root 等仍必需。`managed` 会按 Sample.index 在 Slime 已管理并确认版本的推理实例中选择一个，整个 Harbor 任务固定使用这个实例。`model=""` 由 OpenEnv 在该 endpoint 只有一个模型时自动解析。也可以填写实例自身的 root 或 `/v1` 地址，但必须与注册信息匹配；本版不接受 router、DNS 别名代理或任意外部 endpoint，避免把未核验的副本加入调用链。OpenEnv 必须能访问实例公布的地址。

执行顺序：

1. learner 发布权重完成，所有 learner ranks 报告同一已登记版本。
2. RolloutManager 查询唯一可更新模型下的全部实例：实际 get_weight_version 必须等于 learner 发布版本，新实例必须已完成加载。
3. 创建仅在当前批次有效的版本绑定，Harbor 每个任务获得受管理的直接 endpoint；所有训练片段和 artifact 记录对应版本、批次、绑定 ID。
4. 整批 rollout、sample hooks 和 teacher 提交完成后，再查询实例版本、成员和地址；任何变化均拒绝向 learner 返回该批训练数据。
5. 绑定失效；learner 训练；再发布下一版。初始评估和周期评估也通过受管理端点执行，但评估结果不变为训练片段。

版本不是 rollout_id，不读取任务行中的 weight_version，也不接受部署配置手填版本。片段的 Sample.weight_versions 会继续经过既有 learner 的 published_steps / policy lag 检查；teacher 版本仍是独立的冻结版本。

单个协调器独占这些推理实例的权重发布，是本模式的前提。调用前后的查询用于验证状态，不是替代发布互斥的分布式锁。禁止其他训练进程或运维脚本更新同一批实例。当前模式明确拒绝 use_fault_tolerance（任务中自动换实例）、rollout_external、debug/replay 输入，以及 offload_train/offload_rollout/release_train；要求 update_weights_interval=1。仍使用当前 SGLang 管理实例接口，尚未扩展为任意 Megatron student 服务的版本发布协议。

同批任务可以并发。即使关闭预取，一批数据包含多次 optimizer 更新时，后续步骤仍会增加 policy lag；按实际更新次数设置 max_policy_lag_optimizer_steps，不会自动强制为 0 或绕过检查。

全词表模式仍需 `--rollout-sample-hook-path rollout_environment.supervision.prepare_supervision` 与动态过滤器；不添加 sampled OPD 的 custom reward postprocessor / opd-type。完整 teacher 配置沿用 [生成与蒸馏接口](GENERATION_AND_DISTILLATION.md)。此模式涉及 Slime 的 coordinator、RolloutManager、learner publication getter 和 OPD 配置修改，仅安装 rollout_environment wheel 不会自动更新另一份 Slime checkout。

CPU 测试使用真实 Slime 类型和 hook、模拟推理实例及 HTTP Harbor/teacher 服务，验证版本绑定、teacher 目标、learner 版本准入、批次清理、端点/成员/版本漂移拒绝及协调器先后顺序；尚未运行真实多 GPU 权重同步和优化器训练。
