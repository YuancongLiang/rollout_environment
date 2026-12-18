# 统一 τ-bench v2 文本运行器

`tau_bench` 固定官方 v2.0.0 提交 `989d3285ae669e49503324bdb9981bf14fccedeb`，支持 airline、retail、telecom、banking_knowledge 的 en/zh 文本任务。入口读取 `environment.domain`，核对 sub-domain、verifier.params.domain 和 assets.cell。`source` 是范围成员集合，筛选用 `scope in row['source'].split('/')`；它不选择运行器或评分器。

官方修订任务 622 条；范围成员数 tau1/tau2/tau3 为 264/428/622。按 original_subset 保留 text-v1、custom-text-base-extra、custom-text-banking 分母。另已支持 99 条英文 `tau-banking-selfmade` 自建题，见 [自建 Banking 接入](TAU_CUSTOM_BANKING.md)。自建题不计入官方 benchmark 分母。Banking 是 BM25 文本配置，不能作为官方 alltools 语音成绩。

## 本机配置与安装

`configs/local.json` 的 `tau_bench` 段已配置独立 `.venv-tau-v2`、`vendor/tau2-bench-v2.0.0` 和证据目录。旧 `tau3_banking` 固定 v1.0.1，自 2026-11-04 起已弃用，仅保留历史复现；新 Banking 也使用本统一入口。旧 task/GT 不能仅改路由名称冒充 v2 数据。每次开 worker 校验源码、数据和依赖锁；混用旧版本会拒绝启动。新增源码和依赖锁包含于 Python wheel；官方源码、数据和独立 Python 环境需另行部署。

新机器上从数据合同的 source_archive/source_manifest 验证并解压同一提交，然后使用 Python 3.12：

```bash
python3.12 -m venv .venv-tau-v2
.venv-tau-v2/bin/python -m pip install -r requirements-tau-v2.lock
.venv-tau-v2/bin/python -m pip install --no-deps ./vendor/tau2-bench-v2.0.0
PYTHONPATH=.:../rlvr_verifier .venv-tau-v2/bin/python -m rollout_environment.cli doctor \
  --config configs/local.json --adapter tau_bench
```

依赖临时文件和缓存应放在本任务 scaffold 目录。doctor 只测启动，不代替交互验收。

`user_model` 和 `evaluator_model` 使用主机侧 OpenAI 兼容服务，支持 `api_key_env`。`agent_model` 用于 batch；Slime 候选生成使用当前 SGLang router。示例配置沿用原端点，未启动或占用任何 GPU；实际训练前需指向运行中的用户模拟器和独立裁判服务。裁判不可用产生 error 并排除样本，不降级为旧 substring 评分。

裁判请求在模型传输适配层默认补充 `response_format={"type":"json_object"}`，经 `ChatModel` 原样发送到裁判 API；官方评分 prompt、断言和评分源码不变。若官方请求已指定输出格式（例如 JSON schema），保留该格式。用户模拟器和 agent 不被强制要求 JSON。裁判服务须支持该参数；拒绝参数、返回非法 JSON 或缺失断言仍按基础设施错误处理，不自动去除约束重试或计为任务失败。此约束只解决 JSON 格式问题，不处理上下文超长，也不保证断言完整或判断正确。已有 Python 进程需重新加载更新后的模块；本次修改不会自动重启训练。

## 读取与 SDK

```python
from rollout_environment.release_io import ReleaseReader
from rollout_environment.tau_contract import project, verifier_spec
from rollout_environment.adapters.tau import TauAdapter
from rollout_environment.runner import EpisodeRunner
from rollout_environment.verifier import score_record

reader = ReleaseReader(current, index_key='tau_bench_current_index')
# 使用 sample_id/cell 定位；task_id 在领域和语言之间并不唯一。
row = reader.read(reader.index[0])
env = project(row)
record = await EpisodeRunner(backend).run(
    TauAdapter(env), candidate, sample_id=reader.index[0]['sample_id'], broker=broker)
record = await score_record(record, row['ground_truth'], config=backend.config,
    verifier=verifier_spec(env), prompt=[],
    metadata={'tau_bench': {'environment': env}}, broker=broker, backend=backend)
```

`candidate(observation)` 接收 messages/tools/step_index。`broker(purpose, request)` 的 purpose 是 user 或 evaluator。模型凭据、网络请求只在主机侧执行。SDK 中 Generation 可携带服务返回的真实 token IDs/logprobs，训练禁止通过重分词伪造它们。

Slime 保持统一自定义入口；仅 `row.rollout_mode == "interactive"` 进入环境，其他模式走默认生成，见 [混合训练说明](MIXED_ROLLOUT.md)：

```python
sample.metadata['rollout_task'] = {'adapter': 'tau_bench', 'row': row}
# --custom-generate-function-path rollout_environment.slime.generate
# ROLLOUT_ENV_CONFIG=/mnt/nfs_shared/milu/rollout_environment/configs/local.json
```

训练时每段真实候选生成产生一个 Sample，共享 episode 奖励。用户、工具和裁判的输出不计入损失。评估每次尝试只返回一个结果。2026-12-15 核对的 622 条官方记录均未开启训练，自建 99 条记录另见 [自建银行](TAU_CUSTOM_BANKING.md)。

Batch 输入每行 `{"adapter":"tau_bench","sample_id":"...","row":{...}}`；使用现有 batch CLI。断点 ledger 包含 GT 与运行配置哈希，任务失败、基础设施错误分别记录。

## 隔离与评分

每次生成和评分各自启动独立 bwrap worker，调用官方 registry、load_language、build_text_orchestrator、文本 UserSimulator 和 ALL evaluator。官方 builder 私下读取完整 Task，核对投影/语言绑定，并构造 Banking read-log allowlist；随后交互 orchestrator 仅保留生成投影。agent 只收到官方实时消息、policy 和工具；不使用空 prompt 的替代私有 dedup_prompt。

语言包/区域 bundle 同时包含官方任务，因此完整资产只挂载给受信任 worker。该入口固定 native 工具和 BM25，不暴露 shell、Python eval 或任意文件读取接口；历史 results 不挂载。不要把这些路径转交候选 shell。worker 无宿主网络、GPU、home、datasets；本批不需要 Banking terminal_use 的第二层 SRT 沙盒。

telecom 保留用户侧工具、agent DB、user DB 和双向环境同步；初始与最终双端状态哈希保存在轨迹。每个 episode 重新构造数据库。

`create_verifier(config, broker=...)` 返回公共 RLVRVerifier，注册 `tau_bench/version=1`，params.kind=environment、evaluation_type=all、source_version=2.0.0。签名轨迹验证通过后才交给官方 strict replay；按每题 DB/ENV_ASSERTION/ACTION/NL_ASSERTION/COMMUNICATE reward_basis 计算。communication 使用官方语义裁判。NL 裁判缺失判断会报错。服务错误、非法绑定、裁判失败排除训练；正常业务失败得 0 分；步数耗尽为 truncated、0 分。

验收使用脚本模拟模型传输并执行真实官方工具/沙盒，不能解释为真实模型 benchmark 得分。
