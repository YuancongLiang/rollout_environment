# 统一 τ-bench 运行器：数据对接登记

> 2026-11-25：另已接入 99 条 `tau-banking-selfmade` 自建题，沿用 `tau_bench` 路由，通过独立只读任务注册文件绑定源码版本、任务身份和评分内容。见 [自建 Banking 接入](TAU_CUSTOM_BANKING.md)。本页原有 622 条统计描述官方修订任务，不含自建题；正式数据训练就绪标志未改动。

> 2026-11-04 开发状态更新：统一 `tau_bench` v2 入口已实现并完成环境联调，见 [运行器说明](TAU_BENCH.md)。旧 `tau3_banking` v1.0.1 已弃用，仅保留历史兼容。本文的“待实现”登记描述交接时状态；不代表自动启用 training_ready。

数据端采用一个 `rollout_adapter="tau_bench"`，所有任务固定v2.0.0提交`989d3285ae669e49503324bdb9981bf14fccedeb`，不再按tau1/tau2/tau3分别运行。source只记录来源集合，可能为任意组合，如tau1/tau2/tau3、tau2/tau3、tau1/tau3；禁止用source推断执行引擎。

## 业务领域路由

| environment.domain | 官方registry领域 | 特殊要求 |
|---|---|---|
| airline | airline | 语言绑定的航空policy、数据库与工具 |
| retail | retail | 语言绑定的零售policy、数据库与工具 |
| telecom | telecom | manual policy；保留用户侧工具和双端状态 |
| banking_knowledge | banking_knowledge | 官方知识库；本批retrieval_config=bm25 |

每条数据均显式记录environment.domain，且要求它与sub-domain、verifier.params.domain及assets.cell的领域相同。顶层domain=agentic是数据一级分类，不是官方环境名。元数据登记文件为当前版本metadata/tau_runner_domains.json，四个领域共用同一SDK/bwrap进程协议，不需要四套客户端适配逻辑。每次rollout独立初始化环境，不能在不同任务间复用可变数据库或用户状态。

## 加载与评分要求

按environment.version/source_commit锁定官方源码，使用registry.get_env_constructor(domain)和官方multilingual.runtime加载语言/区域数据库与policy；复用官方orchestrator和文本用户模拟器。校验完整Task/生成投影hash、language_context和binding_revision。生成任务中的user_scenario私有给user simulator，不要作为agent user prompt；agent输入只包含官方允许的实时上下文和工具。

评分仍通过RLVRVerifier.verify，使用verifier id=tau_bench/version=1、params.kind=environment、evaluation_type=all、source_version=2.0.0，以及显式domain/language/mode。按v2.0.0每题reward_basis独立评分，区分任务失败与环境故障；不要按source选择旧版本评分器，也不能仅比较参考调用轨迹。

当前库622条唯一任务，英文375、中文247。source=tau1/tau2/tau3 264条、tau2/tau3 164条、tau3 194条。三个范围各自成员数为264、428、622；不同范围共享一行。source按`/`拆分做成员过滤，不能用source==tau1筛选所有tau1任务。

原始GT是完整官方Task的JSON文本；environment只有生成投影。prompt和training_prompt为空数组，由环境动态构造模型输入；去重列含私有信息，禁止直接出库。tools由环境加载。

**此登记不是运行器已支持的声明。** 现有本地tau3_banking固定v1.0.1；新版统一入口必须升级并验收，不能只改名复用。全部新数据training_ready=False。此次只修改数据和对接文档，没有修改环境或验证器执行代码；完成公开入口正负例、隔离和真实交互验收后再解除训练阻断。

## 运行器开发回执（2026-11-03）

本项目已新增独立 `tau_bench` v2 实现；接入方式、隔离边界、当前配置与验收限制见 [TAU_BENCH.md](TAU_BENCH.md)。上文“待开发”描述保留为数据交接时状态。正式数据 training_ready 开关没有修改。
