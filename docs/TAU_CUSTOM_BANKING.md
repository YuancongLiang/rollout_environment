# 自建 τ Banking 任务

2026-11-25：支持 `interactive-data/agentic/part-000002.parquet` 中 99 条英文 `tau-banking-selfmade` 题目。保持 `rollout_mode=interactive`、`rollout_adapter=tau_bench` 和原始 `rl_tau_bench_custom_environment_storage_v1` 合同。Slime 仍使用 `--custom-generate-function-path rollout_environment.slime.generate`。

## 本机使用

`configs/local.json` 的 `tau_bench.runtime` 已配置本批注册文件及 SHA256：

```json
{
  "tau_custom_registry": "/mnt/nfs_shared/datasets/scaffold/tau_banking_custom_runtime_20261125/registry.json",
  "tau_custom_registry_sha256": "ab9531e6167f5beb770bf0d1b8568322c9e4738b5997ace4fcab719aee10eae5"
}
```

使用其他部署配置时，将这两个字段一起放入 `tau_bench.runtime`。分布式 worker 需要能访问该注册文件；路径可以不同，文件哈希必须相同。用户模拟器和裁判仍由 `user_model`、`evaluator_model` 配置。

读取本批数据使用独立索引，SDK、Batch 和 Slime 的调用方式与官方 τ 相同：

```python
from rollout_environment.release_io import ReleaseReader

reader = ReleaseReader(
    '/mnt/nfs_shared/datasets/rl-all-version1/current',
    index_key='tau_banking_selfmade_current_index',
)
row = reader.read(reader.locate('train_banking_001'))
sample.metadata['rollout_task'] = {'adapter': 'tau_bench', 'row': row}
```

2026-12-15 核对的 current 发布版中，99 条自建银行记录均为 `training_ready=True`。运行时仍逐行检查该布尔值，未就绪记录只走评估。发布标志与模型服务、部署配置的可用性需要分别确认。

## 任务注册与更新

从当前发布版本的 layout、report 和专属索引构建只读任务快照：

```bash
cd /mnt/nfs_shared/milu/rollout_environment
/mnt/nfs_shared/miniconda3/envs/data/bin/python -m rollout_environment.tau_custom \
  --release-root /mnt/nfs_shared/datasets/rl-all-version1/current \
  --output /mnt/nfs_shared/datasets/scaffold/tau_banking_custom_runtime_20261125/registry.json
```

注册检查源文件清单与 `source_revision`、每个源 JSON 的大小/哈希、完整 GT、生成投影、索引身份，以及 218 个引用文档与固定官方资产锁的一致性。命令输出部署所需路径及 SHA256。新增或修改题目须先更新正式数据与专属索引，再生成新快照并更新配置中的哈希。不要修改官方题库或伪造官方 ID、`binding_revision`、`language_context`。

当前自建合同限英文 `banking_knowledge`、v2.0.0、BM25 文本模式及该专属索引。未注册任务、错误版本、被修改的投影/初始状态、注册文件哈希不符均拒绝执行；没有注册配置时官方任务仍可照常运行。

## 执行与评分绑定

基础环境源码仍固定 `989d3285ae669e49503324bdb9981bf14fccedeb`。题目作者身份由独立 `task_source.source_revision` 绑定。受信任 worker 从只读注册文件取完整原始 Task，使用固定英文 registry 绑定支持的 caller-provided Task 路径构造运行时语言上下文；上下文中的语言/文档资产仍锁定官方资源，不表示自建题属于官方题库。

自建 GT 的 `task_sha256` 校验原始 JSON（含 `annotations`）；运行时上下文的 `task_sha256` 校验官方 Pydantic Task 规范化结果，两者用途不同。生成时完整任务只用于环境初始化和 read-log allowlist；用户模拟器获得私有 `user_scenario`，agent 仅获得实时对话、policy 和工具。参考动作、评分断言、annotations 不拼入 agent prompt。

评分沿用官方 ALL evaluator 和 strict replay，逐题使用原始 DB/ACTION/NL_ASSERTION 等 `reward_basis`。评分 worker 再次解析注册任务，严格核对完整 GT 和重建后的语言上下文；不能通过重算篡改后 GT 的哈希来替换评分标准。轨迹签名和数据库重放检查保持。错误任务/模型服务故障记 error，正常业务失败为 0 分。

验证在 CPU 上运行真实 bwrap、官方环境和工具；客户与裁判采用脚本模拟。覆盖全部 99 题加载与语言上下文构造、DB/ACTION 正负例、NL 裁判正负例与格式错误、私有信息隔离、GT/上下文篡改拒绝及 Slime token/loss mask 链路。另在固定运行时完成 99/99 题环境初始化与模拟立即结束检查，证据位于 `scaffold/tau_banking_custom_runtime_20261125/initialization.json`。这是接口与判分控制测试，不代表真实模型在 99 题上的业务成绩，也未穷举所有题目的参考动作执行。
