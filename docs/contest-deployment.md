# 赛题部署与规范核对

RADE 使用官方文件名读取场景，通过 Bridge 逐场景执行两种反思模式，并立即导出一基任务编号的 `results`。评测入口为 `bash run.sh --task all --test --out-dir /output`。

依据：[赛题说明](反思式决策赛题信息/反思式决策赛题信息.md)第二至五节、同目录的十个自测 JSON，以及官方输出格式和运行入口补充约定。文件名、索引与入口以补充约定为准。

## 架构与执行链路

```text
TUI / GUI / RADE-contest
          │  newline-delimited JSON
          ▼
interfaces.bridge（独立进程）
          ▼
agent_runtime.RuntimeHost
  ├─ SessionRuntimeController：Session、Journal、Provider 选择
  ├─ ExecutionPlaneManager：Provider、Agent、Tools、MCP 的统一装配
  └─ SceneTaskRunner：场景、基线、反思、截止时间、结果交付
          ├─ agent_core：Agent Loop、模型调用、Tool、Job、取消
          └─ rade_tasks：场景、算法、评分、结果与知识
```

当前依赖方向符合项目边界：Core 不导入 Runtime、前端或领域模块；领域模块不依赖 Core、Runtime 或前端。场景文件访问与快照保存在 Runtime，矩阵校验、分配校验和期望价值计算在领域层。新增 `interfaces.contest` 只发送已有 Bridge 命令、等待结构化终态和报告退出码，不运行 Agent 或求解器。

`norethink` 通过现有实验执行器运行配置中的基线，不调用反思模型。`rethink` 运行同一基线，再由 Agent 查询知识、提出并执行实验，最终选择本次任务中期望价值最高的合法分配。结果在原始场景上重新校验评分、原子写入输出路径，再持久化任务终态。超时可以交付本次已验证结果，但任务仍记录为 `timed_out`，批处理返回非零。

默认基线为 `multi_round_hungarian/default`；它是分轮求解的启发式算法，不代表整个分配问题的全局最优解。Agent 可调用已有实验与算法注册工具，复用相同执行与校验机制。

开启反思时，Runtime 在基线之后自动运行 fast，再交给 Agent 查询知识和验证最多四批假设。设此时为 `now`、场景剩余时间为 `remaining`，搜索截止时间为 `min(deadline - reserve, now + max(120, 0.45 × remaining))`，`reserve` 为最多 5 秒（短预算取 10%）。600 秒预算在初始化开销很小时约可搜索 270 秒；90 秒预算仍受交付预留限制，约可搜索 85 秒。每次模型请求刷新剩余搜索时间、当前最优值、边际收益和停止原因。已试策略族低收益时先允许一次未试策略族探索，再次出现重复策略族低收益才停止；策略族按 `strategy_id` 标识，不推断源码是否具有不同算法语义。一般反思异常仍经过同一结果校验与导出路径：合法结果成功写出时任务可为 `completed`，反思失败另存于 `task.reflection`。用户取消、实际场景预算超时、无合法结果和导出失败保持各自终态。

交付后先归档一条确定性实测经验，再尝试一次模型提取；模型提取使用独立 60 秒预算、8192 输入 tokens、8192 生成 tokens，且不超过已有配置和 Provider 限额。生成预算包含推理模型的 reasoning，不能将完整生成限制等同于最终 JSON 的长度。即使场景已超时，只要本次有效分配已经交付，也允许这次提取；没有交付结果时只保存实测观察。`experience.status` 表示模型提取的真实结果，超时为 `timed_out`，失败为 `failed`，合法空摘要为 `empty`；这些状态仍保留确定性观察的 `memory_ids`。交付后用户取消或关闭只中止归档，不改变已交付任务的终态。不重试、不修补不合法响应。当前已验证的 DashScope `qwen3.8-27b` Chat Completions 路由使用 JSON Schema；其他未知兼容路由仍按其已知能力处理。总耗时包含归档，`solving_elapsed_seconds` 单独记录分配交付耗时，不能将两者混用；正式比赛计时口径仍需主办方确认。

该已验证 Qwen 路由的经验提取使用同一模型的 `enable_thinking=false` 请求设置，由现有 Provider 工厂在 Runtime 内装配；主 Agent 的推理设置不变。其他路由沿用配置的推理设置。提取输入的 `existing_memories` 仅含先前运行的经验，当前运行刚保存的实测观察不作为历史规则回灌。模型可返回合法空摘要，不为凑足经验条数生成无证据的结论。

实验入口已统一为[批量请求与独立 Job](experiment-batches.md)。所有模式的求解器都需要实际进程资源限制：Windows 使用 Job Object，Linux 使用已委派 cpu、memory、pids 控制器的可写 cgroup v2，并需要 `cgroup.kill`。普通 Docker 的默认只读 cgroup 挂载不满足该要求；以下容器启动参数只描述输入输出、配置和容器总资源，正式部署还须由宿主提供上述 cgroup 委派。缺少能力时实验会明确失败。

## 输入输出与配置核对

| 官方要求 | 实现 |
| --- | --- |
| Linux 与 Docker | Python 3.13.12、Debian Bookworm，依赖由 `uv.lock` 锁定 |
| `scene<S>_<I>_<N>_<M>.json` | S 为 1–2，I 为 0–4，N 为处理单元数、M 为任务数；运行前核对矩阵维度 |
| 输入目录 | `DATA_ROOT` 环境变量，默认 `/input` |
| 逐场景写出 | 每个模式完成时由 Runtime 原子写出当前结果，再执行下一项 |
| 输出目录与名称 | `<输出目录>/norethink/<输入文件名>`、`<输出目录>/rethink/<输入文件名>` |
| 输出 JSON | 仅包含 `results` 数组，长度为 N，每项为 1..M 的整数，不接受未分配、`null`、0 或缺项 |
| 固定入口 | `bash run.sh --task all --test --out-dir /output`；镜像默认运行此脚本 |
| 模型核心参数 | `agent_runtime/defaults/provider_config.json` 中配置 `api_key`、`base_url`、`model` |
| 分配校验与评分 | 校验全部处理单元均有合法任务，并以原始 P、v 重新计算期望处理价值 |

输入内容示例：

```json
{"P": [[0.8, 0.7], [1.0, 0.0]], "v": [10, 10]}
```

这里有两个处理单元、两个任务，可命名为 `scene1_0_2_2.json`。官方输出 `{"results": [2, 1]}` 表示第一个处理单元分配给第二个任务，第二个处理单元分配给第一个任务，期望价值为 17。所有处理单元必须分配任务，包括整行成功率为零的单元；多个单元可以分配给同一任务。内部求解与实验产物使用零基 `allocation`，只有最终提交转换为一基 `results`。期望价值按下式重新计算：

```text
sum_j v[j] * (1 - product_{i assigned to j}(1 - P[i][j]))
```

十个自测文件只有 `P`、`v` 字段，实际矩阵分别包括 50×20、40×30、500×200、400×300。扰动会改变维度，不能把规模编号直接当作固定行列数。文件中的 `v` 为一维数组；资料中数学记号 `V` 不等于 JSON 字段名。

## 配置模型

模型默认配置统一维护在 [`agent_runtime/defaults/provider_config.json`](../agent_runtime/defaults/provider_config.json)，容器沿用现有 Runtime 配置初始化流程。当前默认 Provider 为 `contest`，读取 `LLM_MODEL`、`LLM_BASE_URL` 和 `LLM_API_KEY`，协议为 Chat Completions。需要接入主办方指定模型时，通过这三个环境变量配置，不把模型名、地址或密钥写入镜像。

`api_key` 支持直接填写字符串或 `${环境变量名}`。密钥可从容器环境或配置目录 `.env` 提供。`base_url` 必须从容器内部可达；模型服务运行在另一台主机时填写该主机的地址。Windows Docker Desktop 访问宿主机服务可使用 `host.docker.internal`。本镜像只部署 Agent，通过 API 访问模型服务，不包含模型权重或推理服务。

首次运行时，Bridge 将内置默认 `provider_config.json`、`agent_config.json`、Prompt 和 Skill 初始化到 `.RADE/`；容器内为 `/.RADE/`。后续沿用该目录中的运行配置，已有文件不会被默认资源覆盖。配置目录须可写，也保存 Session、实验产物、知识与策略版本。独立比测使用空的运行目录初始化；需要连续场景知识演进时，在同一轮内保留该目录。

`agent_config.json` 中 `scene_task.budget_seconds` 默认 600 秒，表示每个模式的单次场景运行预算；不是两种模式合计 600 秒。资料的“超过 10 分钟速度分为零”是评分条件，不能据此推断官方计时是否覆盖双模式、初始化或经验归档。日志同时记录求解时长和总时长，正式计时口径应由主办方确定。

请求超时位于 `provider.request_timeout_seconds`，生成上限位于 `max_generation_tokens`；默认 `null` 不主动设置生成上限。经验提取的独立生成上限为 `memory.max_generation_tokens`。这些参数通过已有 Provider 映射为模型请求参数。GUI 设置接口中的凭据操作对象用于保存密钥，不能直接当作磁盘上的 `api_key` 字符串。

## 准备自测输入

正式场景按原始文件名放入输入目录。仓库自测文件已符合官方命名，无须重命名；可以直接将 `docs/反思式决策赛题信息/赛题自测场景` 挂载至 `/input`，或将十个 JSON 原样复制到自测输入目录。

## 构建与运行

以下为 Bash 命令。在 PowerShell 中将换行续接符 `\` 改为反引号，或将每条命令写成一行。先创建 `.RADE`、`contest-output` 并准备好 `contest-input`；首次运行的空 `.RADE` 目录会由内置默认资源初始化。

```bash
docker build -t rade-contest:1.0 .
docker run --rm --init \
  --mount type=bind,src="$(pwd)/contest-input",dst=/input,readonly \
  --mount type=bind,src="$(pwd)/contest-output",dst=/output \
  --mount type=bind,src="$(pwd)/.RADE",dst=/.RADE \
  -e LLM_BASE_URL -e LLM_API_KEY -e LLM_MODEL \
  rade-contest:1.0 --task all --test --out-dir /output
```

在宿主环境中设置默认 Provider 引用的 `LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL`，或改用 `.RADE/.env`。不要将真实密钥写入 Dockerfile。镜像构建上下文通过 `.dockerignore` 仅包含所需源码与依赖定义，排除本地配置、密钥、自测答案、运行目录、前端构建产物和 Node 依赖。赛题批处理不需要 Node、GUI HTTP 服务或 GPU。

镜像使用 `uv 0.10.0` 和 `uv sync --frozen --no-dev --no-editable` 安装项目。NumPy 与 SciPy 是默认运行依赖，本地与镜像中的自研算法均可直接导入，用于数组运算、匹配、数值优化、稀疏矩阵和图算法；内置算法仍使用现有标准库实现。兼容版本和平台 wheel 由 `uv.lock` 固定，完整依赖清单见该文件。镜像构建会以 warnings-as-errors 检查两库导入及 SciPy 匹配内核。

受限求解进程启动前，将 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS` 和 `MKL_NUM_THREADS` 设置为该进程的 CPU 核配额，覆盖宿主同名环境变量；当前实验配额为 1。这控制常用 BLAS 后端，不能替代内核 CPU、内存和进程限制，也不能替代各算法显式的 `workers` 等并行选项。自研算法默认使用 `workers=1`，并把 NumPy 索引数组通过 `.tolist()` 转成 Python 整数列表后返回，继续遵循原有分配输出契约。

SciPy 的 HiGHS LP/MILP 后端有独立线程池，使用 `linprog`、`milp` 时显式传入 `options={"threads": 1}`；SciPy 可能提示该选项将转交 HiGHS，这是后端选项传递提示。BLAS 环境变量不会控制该线程池。数值库的线程控制参考 [NumPy 全局配置](https://numpy.org/doc/stable/reference/global_state.html) 与 [SciPy 并行执行说明](https://docs.scipy.org/doc/scipy/tutorial/parallel_execution.html)。

构建需要访问镜像仓库、Python 包源和 tiktoken 的公开词表下载地址。镜像在构建时缓存 `cl100k_base`、`o200k_base`，供 LiteLLM 的 Qwen 等模型 token 估算使用，运行时不必再次下载这两个词表。

`--task` 默认且仅支持 `all`，处理所有匹配正式命名的输入文件；`--test` 按官方模板仅接收，不改变执行流程。输入按文件名排序，每个文件依次执行两种模式；当前结果立即写出，不等待整批计算完成。可以在镜像名后添加 `--mode norethink` 或 `--mode rethink` 单独运行一种模式。只运行一种模式不构成完整提交。输入目录无匹配文件时退出码为 1；场景失败或超时时继续处理其余场景，最终退出码为 1；全部任务完成时为 0。标准输出每行一个结构化任务结果，错误诊断在标准错误中。成功判定依据本次任务终态，不扫描旧输出作为成功依据。

本地安装项目后也可执行：

```bash
bash run.sh --task all --test --out-dir /output
# 等价于 python -m interfaces.contest --task all --test --out-dir /output
```

输入取 `DATA_ROOT`，默认 `/input`。输出优先取 `--out-dir`，其次取 `OUTPUT_DIR`，默认 `/output`。本地自测可设置 `DATA_ROOT` 为输入目录，并通过 `--out-dir` 指向本地输出目录；配置目录仍默认为当前目录下的 `.RADE/`。相对目录在启动时解析为绝对路径，再作为 Bridge 进程参数传入 Runtime。

构建验证后按团队编号与版本号导出：

```bash
docker save -o team_number_image_1.0.tar rade-contest:1.0
docker load -i team_number_image_1.0.tar
```

将 `team_number` 替换为正式团队编号。代码、Dockerfile 和本运行说明应一起提交。

## 正式评测需确认的事项

1. **指定模型与网络**：内置 Provider 列表不代表主办方指定模型清单。正式提交需在默认配置中选择允许的模型和服务参数，并确认容器至模型 API 的连通性。
2. **反思与知识成果**：代码已有基线、实验比较、结构化反思、证据校验、增量知识版本、冲突过滤和跨场景检索。SQLite 中的假设与实验比较记录不能直接等同于赛题所述的完整因果知识图谱或概率图模型；相关方案与专家评分要求仍需技术报告和实测支撑。
3. **评分与交付齐备性**：当前分数复算不等于官方评测。`P_set`、基线惩罚参数、时间排名及其它场景数据需由评测方提供；自行设计场景、场景报告、技术报告和答辩材料也不由镜像替代。
