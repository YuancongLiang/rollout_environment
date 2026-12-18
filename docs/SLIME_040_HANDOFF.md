# Slime 0.4.0 交互训练交接与验收

## 2026-12-15 三方复核

目标为本机 `/mnt/nfs_shared/milu/slime-0.4.0` 的工作区。框架修复基于 `c95335af`，仅签出该提交会缺少本次改动。环境 0.4.1 的共享源码已补充普通 BFCL 的稳定题号，发布行使用 audit.sample_id，单独的 Slime index 和 rollout_id 保留尝试身份。

- 当前版本为 `interactive-slime040-metadata-20261215-v1`。使用 `/mnt/nfs_shared/datasets/rl-all-version1/current/metadata/slime_interactive_export/train.jsonl` 训练。文件有 99 条自建银行任务，参数使用 `--input-key prompt --metadata-key metadata`，不要传 label_key 或 tool_key，也不要在 Dataset 提前套用聊天模板。τ 首轮 prompt 为空，由环境初始化。实际模型输入长度由运行时控制。
- 同目录的 evaluation.jsonl 包含全部 2,186 条记录，其中 99 条与训练文件重合。可以做全量检查。独立评估时要按 sample_id 排除训练记录。若要衡量自建银行任务的同分布泛化，应在训练前另行划分留出题。
- 800 条普通多轮 BFCL 已显式路由，验证器的 69 条公共评分对照符合预期。Slime 已实现空 RM 跳过、分组过滤、预算控制、按尝试评估与前置记忆准备。历史银行恢复插件已使用 verify_async，其原有训练启动器仍需单独核对版本。
- 该 Slime 工作区默认数据源单次最多跨一次 epoch。99 条训练题一次请求 128 组时，第 4 次只返回 111 组。修复前建议将 rollout_batch_size 与 over_sampling_batch_size 都控制在 99 以内。此处计算的是题组数，与 n_samples_per_prompt 分开。

## 原始交接清单（历史）

以下三段记录本次修复前的需求，供比对验收。当前使用方式见本文后半部分。

## 发给数据 agent

> 请检查 `/mnt/nfs_shared/datasets/rl-all-version1/current` 的交互数据导出器与 Slime 0.4.0 的 Dataset 对接。核对的发布版是 `jee2003-original-answer-regenerated-20261211-v1`。800 条普通多轮 BFCL 缺 `rollout_adapter`，请在下一版导出显式补 `bfcl_v4`，同时保留 665 条 Agentic 的 `bfcl_v4_agentic`，官方 622 条和自建银行 99 条都用 `tau_bench`。请通过发布流程生成新版本并同步索引和校验信息，保留当前版本用于复现。
>
> 交互导出保留 `row.rollout_mode="interactive"`，将完整行及 adapter 放入 `metadata.rollout_task`，metadata 需要能被 `--metadata-key metadata` 读成对象。可调用 `rollout_environment.slime.interactive_metadata(row)`。保留稳定的 audit.sample_id、版本、语言和域信息。可见 prompt 不得带 GT、未来轮次、隐藏用户约束、去重文本或标准答案。普通单轮任务维持原有路径。
>
> 请用真实 Dataset 读回后统计路由、训练准入、样本 ID 和重复情况，并抽样检查模型收到的首轮消息。当前只有 99 条自建银行任务为 True，另外 2,087 条均为 False。保留布尔类型和已有准入，训练开放另行验收。请交付新发布标识、按类别统计、脱敏导出样例和回归命令。

## 发给验证器 agent

> 请在 `/mnt/nfs_shared/milu/rlvr_verifier` 补公共 `RLVRVerifier.verify` 的跨仓库合同回归，使用 BFCL v2 以及环境注册的 `tau_bench/version=1`。环境端已修正最后一步误截断，本次没有确认验证器仓库存在独立判分缺陷。请先跑回归，按失败用例修复，并保持原单轮路由与注册 API 兼容。
>
> 用 `multi_turn_base` 的 8 步正确轨迹验证步数上限 7、8、9 对应分数 0、1、1。区分普通多轮的 `kind=multi_turn` 和 `kind=answer`，并核对 Agentic 签名轨迹可带可选整型 `query_sampling_seed`。对 τ 请从公开入口检查任务、语言、签名绑定及 NL 裁判正反例。模型业务答错和正常预算截断应为有效 fail，伪造证据、回放执行故障、裁判超时或无效裁判响应应明确报告错误，禁止转为业务零分。保持 status、score、reason 和 route 可追踪。
>
> 交互训练当前只接收 pass 和 fail 及有限数值。若某个交互路由需要合法部分得分，请先提供真实样例与状态语义。请交付逐例预期、实际结果及测试命令。环境内部的 τ 评分器、签名、沙盒和异步桥由 rollout_environment 维护，验证器侧聚焦公共分发和 BFCL 回放。

## 发给 Slime 开发 agent

> 请基于 `/mnt/nfs_shared/milu/slime-0.4.0` 的 `c95335af` 处理以下项目。环境入口已经在本地做了兼容，请从框架入口补保护，并给出可复现的 CPU 测试及一次小规模 GPU 联调记录。
>
> 1. 优先处理 `slime/rollout/sglang_rollout.py` 的 generate_and_rm。约 366–370 行，若 samples_need_reward 为空直接返回已有样本，`slime/rollout/rm_hub/__init__.py` 的 batched_async_rm 也可对空批返回 []。非空时检查返回数量。验收时两段已有任务分，各取一次 teacher 目标，任务 RM 被调用 0 次，原始分数保持不变。普通任务若缺奖励只补缺失的项。
> 2. 优先处理同文件的补采循环和 `slime/data/batch_builder.py` 的 convert。当前先归一化，后处理 remove_sample。请在归一化前拒绝无效尝试所在组或按原组补齐，保留有效零分，给连续失败和总补采设置可配置预算，耗尽后报告各原因计数和证据路径。验收时一条成功加一次超时不得产生 +0.707 的错误优势，全部服务离线须在有限时间内结束。
> 3. `eval_rollout_single_dataset` 当前直接展开列表。框架若支持多段评估，按原始采样尝试分组，校验同一尝试的分数一致。均分和 pass@k 均以尝试为单位，保留每个 prompt 的 k 次独立尝试。环境 0.4.1 已每次评估返回一个 Sample，避免二次去重。验收用同题两次尝试，一次 8 段成功、一次 4 段失败，应记录两条结果、均分 0.5。总输出长度可读 metadata.episode_output_tokens。
> 4. 如果启用 BFCL memory，权重同步后、分组生成前显式调用 prepare_agentic_samples。每次更新与恢复都设置新的 args.rollout_environment_run_version。允许在同一前置记忆上按候选注入 seed，保留其余生成配置。训练和评估都需要准备。旧权重缓存必须拒绝。
> 5. `local/verification-mopd/run-tests.sh` 请直接跑新版环境测试，移除对 0.4.1 测试副本重打 `rollout_environment-tests.patch` 的步骤。新版测试已使用 generation_pacer、BatchBuilder 和现有训练循环。若保留旧版兼容，请按环境版本区分。
> 6. 如果复用历史银行训练插件，请同步迁移 `/mnt/nfs_shared/datasets/scaffold/tau_banking_grpo_20261125/tau_banking_grpo/recovery.py` 约 210 行的自定义评分调用。该路径直接用 asyncio.to_thread 调用同步验证器，绕过了新评分池。保留原有 attempt、裁判日志与产物归属，按下方接口切换。

```python
# 在 recovery.py 现有的异步 score_record 函数中保留日志初始化，替换评分调用
from rollout_environment.verifier import create_verifier, verify_async

engine = create_verifier(config, broker=broker, backend=backend, loop=loop)
result = await verify_async(
    engine, record["trajectory"], row["ground_truth"],
    verifier=verifier_spec(env), prompt=[],
    metadata={"tau_bench": {"environment": env}},
)
return result.as_dict()
```

## 当前环境的使用方式

在训练端和所有 rollout actor 中使用同一源码版本。下列配置示例面向本次交互数据的 GRPO。需要把 `ROLLOUT_ENV_CONFIG` 指向本次部署的配置副本，核对模型地址、模板、工具解析器、运行版本、注册表和证据目录。`configs/local.json` 内含历史服务地址，不能据此判断线上服务已就绪。

```bash
ROOT=/mnt/nfs_shared/milu
export PYTHONPATH="$ROOT/slime-0.4.0:$ROOT/rollout_environment:$ROOT/rlvr_verifier:$ROOT/slime-0.4.0/local/src/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export ROLLOUT_ENV_CONFIG=/path/to/current-deployment.json
```

在现有启动参数中合并以下选项。已有自定义 hook 时从函数内部组合逻辑，避免重复参数覆盖。

```bash
--prompt-data /mnt/nfs_shared/datasets/rl-all-version1/current/metadata/slime_interactive_export/train.jsonl \
--input-key prompt \
--custom-generate-function-path rollout_environment.slime.generate \
--metadata-key metadata \
--rollout-top-p 1.0 \
--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group \
--custom-reward-post-process-path rollout_environment.slime_rewards.post_process_rewards
```

- 保持 group_rm、partial_rollout、路由与 top-p 重放关闭。使用标量奖励及空 reward_key。每个 prompt 有 group_index，每次尝试有唯一 index 或 rollout_id。每次 assistant 输出产生一个训练段，仅该次生成的 token 计入损失。业务失败保留分数。故障样本经动态过滤器按组剔除。评估中或训练未配置过滤器时，故障直接抛出。本机 Slime 修订版默认连续拒绝 32 组时停止，额外补采默认上限为 max(64, 8 × rollout_batch_size)。可通过 `--rollout-max-consecutive-failures` 和 `--rollout-max-resample-groups` 调整。初次联调可将后者设为 0 并保持采样组数和目标组数相等。
- BFCL 与 τ 评估只返回一个 Sample，用最后一段展示，完整轨迹在 metadata.rollout_record。episode_segments 和 episode_output_tokens 记录整条轨迹的段数和输出长度。训练分段接口保持不变。
- 单教师外部 sampled OPD 采用 `--rollout-sample-hook-path rollout_environment.supervision.prepare_supervision`、`--custom-rm-path rollout_environment.supervision.sampled_task_reward` 和 `--rm-url <teacher 的 /generate 地址>`。普通训练样本若没有独立任务分会填 0，需要普通任务得分时请改为独立任务 RM 并设置 supervision.teacher_url。普通评估需配置评估 RM。全词表 MOPD 的参数不同，沿用 `docs/GENERATION_AND_DISTILLATION.md` 的独立方案。
- 批处理账本按本地 PID 和启动身份判活。多节点使用独立账本。0.4.1 将环境版本纳入跳过键，旧记录首次会重新执行。中间日志改为 partial.jsonl，正常结束后以 record.json 为准。外部消费者若依赖旧 partial.json，需要同步更新。

## 本机复测

```bash
cd /mnt/nfs_shared/milu/rollout_environment
export SLIME_ROOT="$PWD/../slime-0.4.0"
export RLVR_VERIFIER_ROOT="$PWD/../rlvr_verifier"
export PATH="/mnt/nfs_shared/miniconda3/envs/slime/bin:$PATH"
export PYTHONPATH="$SLIME_ROOT:$PWD:$RLVR_VERIFIER_ROOT:$RLVR_VERIFIER_ROOT/tests:$SLIME_ROOT/local/src/Megatron-LM"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1
source "$SLIME_ROOT/scripts/local-flash-attn.sh"
export TMPDIR="$(mktemp -d /mnt/nfs_shared/datasets/scaffold/rollout_environment_fix_20261215/retest.XXXXXXXX)"
python -m pytest -q -p no:cacheprovider --basetemp="$TMPDIR/cases" --tb=short tests
```

环境项目的关键用例在 `tests/test_slime_04.py`、`test_rollout_reliability.py`、`test_batch.py`、`test_slime.py`、`test_supervision.py`、`test_tau.py` 和 `test_tau_custom.py`。CPU 测试覆盖真实 Slime 调度、数据转换、沙盒和验证器，候选、用户或裁判模型使用受控响应。生产模型、线上搜索、真实 Harbor 服务及 GPU 训练需另行联调。
