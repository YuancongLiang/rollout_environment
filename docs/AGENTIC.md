# BFCL V4 Agentic v0.2.0

实现位置为现有 `rollout_environment`，适配器名称 `bfcl_v4_agentic`。复用 `BwrapBackend`、`EpisodeRunner`、候选模型回调、证据签名及 slime 多 Sample 输出。只增加官方工具服务和应用记忆快照；`backend.capabilities().snapshot` 仍是 `not_implemented`，不提供进程 checkpoint。

## 数据入口与生成隔离

通过 `ReleaseReader(current)` 读取 `metadata/layout.json`、版本内 `layout_support.release_path`、`metadata/report.json` 的 `bfcl_v4_current_index`。当前验证版本是 `bfcl-verifier-protocol-v2-20261103-v1`。

| 列/资产 | 使用方式 |
|---|---|
| `rollout_adapter` | 必须显式等于 `bfcl_v4_agentic`；不能路由进普通 BFCLAdapter |
| `audit.sample_id` | 宿主记录的样本标识，不假定顶层 sample_id 存在 |
| `prompt`, `tools`, `tool_schema_format`, `rollout_mode`, `interaction`, `environment` | `agentic_contract.project` 验证后形成生成投影 |
| `audit.dataset_import.source_id` | 仅提取来源 ID，其他 audit 内容不进入生成 API |
| `ground_truth`, `verifier` | GT 只在独立评分阶段读取；verifier 提供 v2/category/kind 元数据 |
| `metadata/bfcl_agentic_dependencies.json` | 只选择 ID、原始有序 question、function、scenario；核对 depends_on 顺序和完整内容哈希 |
| `training_ready` | 当前全部 False；训练拒绝，evaluation 可运行。代码不修改该列 |

静态审计涵盖 KV/vector/rec_sum 各 155、搜索两类各 100，共 665 条；依赖 111 条对应 37 个原始前置会话。依赖不是额外评分题。生成 worker 只挂载 Python 环境、经过 manifest 校验的源码与本地 embedding 资产；不挂载数据发布目录、答案、完整 benchmark 或 prepared 快照。

## 记忆：显式 bootstrap → 查询

宿主先对批次调用 `MemoryPreparer.prepare_many(projected_tasks, candidate, model_identity=...)`，或对一条链调用 `prepare`。同一链按官方顺序执行所有前置会话；每个会话是新的 Runner/worker，保留其内层角色顺序和外层轮次，仅通过官方 JSON 记忆连接下一会话。每轮最多 20 次 assistant，另有部署的 episode/总步数预算。

调用官方 `_load_scenario`、`_flush_memory_to_local_file` 和 `add_memory_instruction_system_prompt`，保留已有 final-answer system 提示。KV 保留 core/archival 容量与工具行为；rec_sum 仅由候选工具调用维护字符串，不调用辅助摘要模型。vector 保留 SentenceTransformer 先于 FAISS 的官方导入顺序与 CPU encoder；恢复时依官方实现重新嵌入保存的字符串。

缓存身份包含候选 `run_version`/weights、生成参数/seed/template、BFCL commit、依赖版本锁哈希、后端、场景、完整链内容哈希及 embedding 文件/版本。`run_version` 必须在每次权重同步或恢复到不同权重时改变，不能只填一个永久模型名。

缓存位于 `artifact_root/memory-cache`：跨进程 flock 合并同链在途准备；全链成功才原子发布只读、带签名的 baseline JSON。失败/取消只留下逐会话证据，不发布可命中的半成品；损坏缓存显式报错。缺失快照不会沿用官方“空记忆继续”的宽松路径。

每个查询把 baseline 的应用状态复制到自己 `/work/state`，并用同样的官方加载方法恢复。查询修改不会写回 baseline。前置记录中保留调用、token、耗时、checkpoint，`score=None`、`trainable=False`；query reward 不分摊或重复赋给 bootstrap。评估 ChatModel 没有实际 token IDs 时，不伪造 token 计数；训练 SGLangModel 保留实际返回 IDs/logprobs。

## 搜索服务切换

修改部署文件 `bfcl_v4_agentic.search` 即可切换；数据行和模型工具签名不变。可复制 `configs/search-providers.example.json` 中的配置。

| 服务 | 配置 |
|---|---|
| `serpapi` | 默认 `https://serpapi.com/search.json`、engine=duckduckgo、GET、`SERPAPI_API_KEY` 环境变量。保留官方 q/kl 语义，max_results 在返回结果上裁切 |
| `json_http` | 配置固定 endpoint、GET/POST、鉴权环境变量、query/header/bearer/none；配置 keywords/region/max_results 的请求字段以及结果数组路径、title/link/snippet 字段路径 |

例如已有服务返回 `{"data":{"results":[{"title":"...","url":"...","snippet":"..."}]}}`，设置 `results_path="data.results"` 和 `result_fields={"title":"title","link":"url","snippet":"snippet"}`。字段路径支持点分隔对象层级，空 results_path 表示响应根数组。有效空数组是正常无结果；缺失字段、非字符串结果、服务 error、鉴权、配额和网络故障都是环境错误。

原始结果排序不变。`web_search_base` 通过官方 formatter 返回 title/href/body；`web_search_no_snippet` 只返回 title/href。`fetch_url_content` 的 raw/markdown/truncate 使用官方方法：原 HTML、html2text 转 Markdown、BeautifulSoup 去 script/style 后提取文本。实际工具返回保存进轨迹，评分不重新搜索。

网络只在受信任宿主 broker 中运行。密钥从宿主环境变量读取，既不进入 worker 环境，也不进入请求证据。worker 只能提交搜索关键词/区域/结果数或网页 URL，不能提交 headers、endpoint 或任意网络请求。服务 endpoint 由部署固定，不跟随带鉴权的重定向；网页每次跳转都重新检查 DNS，全体解析 IP 必须为公共地址，并把已验证地址固定给连接解析器，防止 DNS 重绑定。拒绝私网、回环、元数据地址、非 HTTP(S)、认证 URL 和非 80/443 网页端口。

`allow_private_endpoint=true` 仅供管理员明确配置的固定内部搜索服务，不开放网页抓取内网权限。TLS 保持证书验证，默认使用系统 CA `/etc/ssl/certs/ca-certificates.crt`，可通过 `tls_ca_file` 配置企业信任链；不关闭 verify。

并发、每秒请求率、搜索/抓取次数、每次搜索估算费用及总费用上限、响应字节数、超时、最多重试和重定向次数均由 `SearchConfig` 配置。预算按宿主 broker 实例计算；多训练 actor 部署应在搜索网关加全局配额。429/临时 HTTP 故障有限退避，认证和格式错误立即失败。无结果、404 和被网页访问策略拦截的目标返回业务工具结果；持续 429、额度不足、未配置 key、超时、网络及响应大小故障排除训练。实际 provider/configuration/fingerprint 随有时间戳的请求和结果进入签名证据，切换服务不会宣称与官方搜索结果等价。

## 可信评分与训练行为

查询最后一个非工具回答交给公开 `RLVRVerifier.verify`：

```json
{"id":"bfcl","version":"2","params":{"category":"memory_kv","kind":"answer"}}
```

GT 为 `{"ground_truth":["可接受答案", "其他写法"]}`。新增轨迹 `bfcl_v4_agentic_trajectory_v1` 绑定 sample_id/task_hash/source commit、运行配置、模型身份、baseline 指纹或 search identity、全部有序调用/结果、最终回答及终止原因。Runner 用宿主私钥签名；该密钥不挂载到 worker。`BFCLRuntimeBridge.validate_agentic` 校验签名、任务身份和最终回答与真实最后一步的一致性，随后 BFCLVerifier 仍调用固定官方 `agentic_checker`。

本环境的评分入口拒绝未签名 Agentic 轨迹及裸答案；验证器原有独立“仅最终答案检查”入口仍保留，不能把它当作完整环境验收。签名不替代答案检查，调用者自报 reward 没有效力。

正常答错/不知道/有效无结果得官方 0 或 1；20 步或长度截断标为 truncated，记 0 分，已有实际 query tokens 可保留。环境、服务、无效元数据、签名或协议错误标为 error，`trainable=False`；带过滤器的训练丢弃整组，评估与未配置过滤器的训练报错。取消会杀掉 worker/子进程、删除工作区、释放并发槽。解析无效的 native tool_calls 不是最终回答，会记录协议错误；合法工具调用持续执行至非工具回答或预算结束。

## slime 调用顺序

入口仍是 `--custom-generate-function-path rollout_environment.slime.generate`，metadata 为 `{"rollout_task":{"adapter":"bfcl_v4_agentic","row":完整原始行}}`。仅设这个参数不会隐式准备记忆。需在 rollout actor 每次权重同步之后执行显式准备阶段，示例 `examples/agentic_slime_stage.py`：

```python
args.rollout_environment_run_version = "training-run-id:weight-update-42"
await prepare_agentic_samples(args, samples, sampling_params, evaluation=False)
results = await asyncio.gather(*(
    generate(args, sample, sampling_params, evaluation=False) for sample in samples
))
```

每份前置记忆绑定权重版本、采样参数、模板、生成后端和依赖链。开启 Slime 确定性采样时，前置阶段优先使用显式 sampling_seed，缺省使用 args.rollout_seed。分组生成可以在同一份前置记忆上对各查询设置不同 seed，实际查询 seed 写入签名轨迹 query_sampling_seed。其他参数、权重及签名仍须匹配。关闭确定性推理时要求全部参数一致。训练准入单独检查。

训练时每次 query assistant 生成返回一个真实 slime Sample，prompt/output IDs、logprobs 来自 SGLang `/generate` 的实际请求和响应，工具内容仅进入下一次 prompt。所有 query 片段共享最终 reward；bootstrap 的调用不会出现在这些 Sample 中。自定义 rollout 调度需保留 slime 的 sample group 结构；此阶段辅助函数不接管 Megatron/权重更新或修改 slime 源码。

## 本机运行与复建

```bash
cd /mnt/nfs_shared/milu/rollout_environment
export PYTHONPATH=$PWD:/mnt/nfs_shared/milu/rlvr_verifier:/mnt/nfs_shared/milu/slime-0.4.0
export ROLLOUT_ENV_CONFIG=$PWD/configs/local.json

.venv-agentic/bin/python examples/agentic.py --audit
.venv-agentic/bin/python -m rollout_environment.cli doctor --config configs/local.json --adapter bfcl_v4_agentic
.venv-agentic/bin/python examples/agentic.py --scripted --source-id memory_kv_0-customer-0
# 配好候选模型服务后去掉 --scripted；本次开发没有启动 GPU 模型。
# 搜索还需在宿主配置对应 key 环境变量，或切换已有服务 endpoint。
.venv-agentic/bin/python examples/agentic.py --scripted --source-id web_search_base_0
```

本机 `.venv-agentic` 复用 data 环境的 CPU 模型库，并在独立 venv 添加工具依赖。第三方环境版本快照是 `requirements-agentic.lock`（本机 editable 工程不在安装清单中，验证器通过前述 PYTHONPATH 单独提供）；启动时强制检查的工具/embedding 版本是 `rollout_environment/agentic-dependencies.lock.json`。可用 Python 3.11 新建独立 venv 后按完整 lock 安装。普通 BFCL/Banking 继续使用原解释器。

```bash
python3.11 -m venv .venv-agentic
.venv-agentic/bin/pip install -r requirements-agentic.lock
.venv-agentic/bin/python deployment/provision_agentic_embedding.py runtime/all-MiniLM-L6-v2
# 本机下载使用 --endpoint https://hf-mirror.com；固定 revision 与文件 SHA256 不变。
```

模型是 `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`，通过只读 `/assets/embedding` 和 `/work/all-MiniLM-L6-v2` 链接提供给官方构造器；worker 使用 HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE，显式 CPU，无 GPU 设备挂载。原始 ST-before-FAISS 顺序、OMP/MKL/OpenBLAS 单线程设置保留。vector 本机 worker RSS 预算 3072 MiB，地址空间 65536 MiB，非 GPU 内存配额。

## 验收证据

根目录：`/mnt/nfs_shared/datasets/scaffold/bfcl_agentic_environment_20261103/`。

- `static-audit.json`：665 条逐条定位、v2/GT/依赖校验。
- `memory-acceptance.json`：15 组完整链，真实写入/保存/恢复，独立并发查询、恢复前后检索一致；`runs/*` 含完整逐会话证据。另有 `vector-restore-probe.json` 覆盖多个 archival 向量、删除后的稀疏 ID 和 next_id 恢复：排名/文本一致，最大分数浮点差约 1.27e-7（容差 1e-6）。
- `fault-acceptance.json`：五子集 20 步、长度截断、模型故障、取消；缺快照、旧权重、坏哈希、未完成链拒绝，相同链并发合并。
- `search-pytest.log` / `slime-final.log`：两 provider 本地真实 HTTP、两 snippet 形态、三 fetch 格式、鉴权/429/超时/格式/无结果/SSRF/预算，真实 slime Sample 和模拟推理返回 IDs。
- `live-fetch.json`：真实公网 example.com / python.org 抓取，保留返回内容；`live-worker-fetch.json` 进一步覆盖两种工具配置在 bwrap 中通过真实 broker 获取网页并执行三种模式。真实搜索没有 key/endpoint，未声称通过真实 search+fetch 联网验收。
- `repair-regression.json`：当前 8 条人工修订题、14 个正确/错误控制；`verifier-data-regression.log` 覆盖普通 BFCL v2；`shell-regression.log` 回归 Banking 嵌套 shell。

所有候选输出为脚本或模拟传输，真实的是 bwrap、官方工具、模型资产、状态操作和公开评分。结果不代表实际 LLM 成功率。数据就绪开关仍为 False，由数据会话根据真实搜索/模型接入验收另行决定解锁。
