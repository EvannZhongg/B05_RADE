# 赛题部署与规范核对

RADE 使用官方文件名读取场景，通过 Bridge 逐场景执行两种反思模式，并立即导出一基任务编号的 `results`。评测入口为 `bash run.sh --task all --test --out-dir /output`。

依据：[赛题说明](反思式决策赛题信息/反思式决策赛题信息.md)第二至五节、选手提交模板和《关于B05赛题问题解答的公告》。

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

两种模式都先通过现有实验执行器运行配置中的基线，不依赖模型执行面装配。`norethink` 直接交付基线；`rethink` 在基线验证成功后装配模型执行面，再由 Agent 查询知识、提出并执行实验，最终选择本次任务中期望价值最高的合法分配。模型环境变量缺失、装配失败或模型请求失败时，仍校验并交付本次已验证结果，`task.reflection` 记录失败原因，Runtime 同时报告告警；这不表示反思已成功完成。结果在原始场景上重新校验评分、原子写入输出路径，再持久化任务终态。超时可以交付本次已验证结果，但任务仍记录为 `timed_out`，批处理返回非零。

默认基线为 `multi_round_hungarian/default`；它是分轮求解的启发式算法，不代表整个分配问题的全局最优解。Agent 可调用已有实验与算法注册工具，复用相同执行与校验机制。

开启反思时，Runtime 在基线之后自动运行 fast，再交给 Agent 查询知识和验证最多四批假设。设此时为 `now`、场景剩余时间为 `remaining`，搜索截止时间为 `min(deadline - reserve, now + max(120, 0.45 × remaining))`，`reserve` 为最多 5 秒（短预算取 10%）。600 秒预算在初始化开销很小时约可搜索 270 秒；90 秒预算仍受交付预留限制，约可搜索 85 秒。每次模型请求刷新剩余搜索时间、当前最优值、边际收益和停止原因。已试策略族低收益时先允许一次未试策略族探索，再次出现重复策略族低收益才停止；策略族按 `strategy_id` 标识，不推断源码是否具有不同算法语义。一般反思异常仍经过同一结果校验与导出路径：合法结果成功写出时任务可为 `completed`，反思失败另存于 `task.reflection`。用户取消、实际场景预算超时、无合法结果和导出失败保持各自终态。

交付后先归档一条确定性实测经验，再尝试一次模型提取；模型提取使用独立 60 秒预算、8192 输入 tokens、8192 生成 tokens，且不超过已有配置和 Provider 限额。生成预算包含推理模型的 reasoning，不能将完整生成限制等同于最终 JSON 的长度。即使场景已超时，只要本次有效分配已经交付，也允许这次提取；没有交付结果时只保存实测观察。`experience.status` 表示模型提取的真实结果，超时为 `timed_out`，失败为 `failed`，合法空摘要为 `empty`；这些状态仍保留确定性观察的 `memory_ids`。交付后用户取消或关闭只中止归档，不改变已交付任务的终态。不重试、不修补不合法响应。当前已验证的 DashScope `qwen3.8-27b` Chat Completions 路由使用 JSON Schema；其他未知兼容路由仍按其已知能力处理。总耗时包含归档，`solving_elapsed_seconds` 单独记录分配交付耗时，不能将两者混用；正式比赛计时口径仍需主办方确认。

该已验证 Qwen 路由的经验提取使用同一模型的 `enable_thinking=false` 请求设置，由现有 Provider 工厂在 Runtime 内装配；主 Agent 的推理设置不变。其他路由沿用配置的推理设置。提取输入的 `existing_memories` 仅含先前运行的经验，当前运行刚保存的实测观察不作为历史规则回灌。模型可返回合法空摘要，不为凑足经验条数生成无证据的结论。

实验入口已统一为[批量请求与独立 Job](experiment-batches.md)。求解器通过共享命令执行器作为独立进程运行；应用管理两个实验执行槽位、排队与求解截止时间、取消、输出上限和结果校验。Linux 使用进程组清理普通子进程；Windows 在启动命令前加入 Job Object，正常结束、超时或取消时终止并等待 Job 内的子进程退出，再读取输出和释放工作目录。Job Object 仅管理进程生命周期，应用不设置每个求解器的 CPU、内存或 PID 硬上限。

普通 Linux 和 Docker 默认的只读 cgroup 挂载即可运行，无须修改宿主 cgroup 版本、委派控制器或使用特权容器。部署方按实际机器与评测规则，通过 Docker 的 `--cpus`、`--memory`、`--pids-limit` 设置整个容器的资源上限，Docker 负责适配宿主 cgroup v1 或 v2。容器使用 `--init` 回收孤儿进程。

进程组清理不覆盖主动调用 `setsid` 脱离组的子进程，也不提供不可信代码的文件、网络或权限隔离；场景运行结束后退出容器，由容器生命周期清理剩余进程。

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

## 打包与断网构建

在安装了 Python 3.11+、Git 和 Docker 的联网机器上，从仓库根目录执行以下命令。将示例队名替换为正式队名。

```bash
python scripts/package_contest.py "示例队"
docker build --platform linux/amd64 --network=none --no-cache -t rade-contest:1.0 .
```

打包脚本在 Dockerfile 指定的 Linux amd64 基础镜像中执行 `pip download`，按 `requirements.txt` 选择 CPython 3.13 的二进制包，并用 `uv.lock` 校验 SHA-256。生成的 `wheelhouse/` 供本地构建使用，无需提交到 Git。更新依赖后，用 `requirements.txt` 文件头的命令重新导出清单，将旧的 `wheelhouse/` 移出构建目录后再打包。

上传 `tmp/pkg/<队伍名称>_代码_<时间戳>.zip`。压缩包根目录包含 Dockerfile、run.sh、依赖清单、wheelhouse 和运行源码。源码按 Git 跟踪的文件列表读取工作区内容，新增的运行文件须先加入版本控制。不要上传 Docker 镜像、个人配置或密钥。可解压 ZIP 到空目录，在该目录执行上面的构建命令复核交付内容。

评测机需要能获取或已缓存 `python:3.13.12-slim-bookworm`。构建时 pip 仅从 `wheelhouse/` 安装，随后执行 `pip check` 及 NumPy、SciPy 导入和匹配检查。两个 tiktoken 词表由仓库内的压缩文件生成。最终镜像只复制已安装的环境、运行代码和词表缓存。

## 运行

以下为 Bash 命令。在 PowerShell 中将换行续接符 `\` 改为反引号，或将每条命令写成一行。先创建 `.RADE`、`contest-output` 并准备好 `contest-input`；首次运行的空 `.RADE` 目录会由内置默认资源初始化。

```bash
docker run --rm --init \
  --mount type=bind,src="$(pwd)/contest-input",dst=/input,readonly \
  --mount type=bind,src="$(pwd)/contest-output",dst=/output \
  --mount type=bind,src="$(pwd)/.RADE",dst=/.RADE \
  -e LLM_BASE_URL -e LLM_API_KEY -e LLM_MODEL \
  rade-contest:1.0 --task all --test --out-dir /output
```

在宿主环境中设置默认 Provider 引用的 `LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL`，或改用 `.RADE/.env`。不要将真实密钥写入 Dockerfile。镜像构建上下文通过 `.dockerignore` 仅包含所需源码、依赖清单和本地安装包，排除本地配置、密钥、自测答案、运行目录、前端构建产物和 Node 依赖。赛题批处理不需要 Node、GUI HTTP 服务或 GPU。

求解进程继承部署环境的 BLAS/OpenMP 线程设置；应用不强制单核配额或覆盖线程变量。算法的并行设置见[算法说明](../rade_tasks/algorithms/README.md)。

`--task` 默认且仅支持 `all`，处理所有匹配正式命名的输入文件；`--test` 按官方模板仅接收，不改变执行流程。输入按文件名排序，每个文件依次执行两种模式；当前结果立即写出，不等待整批计算完成。可以在镜像名后添加 `--mode norethink` 或 `--mode rethink` 单独运行一种模式。只运行一种模式不构成完整提交。输入目录无匹配文件时退出码为 1；场景失败或超时时继续处理其余场景，最终退出码为 1；全部任务完成时为 0。标准输出每行一个结构化任务结果，错误诊断在标准错误中。成功判定依据本次任务终态，不扫描旧输出作为成功依据。

本地安装项目后也可执行：

```bash
bash run.sh --task all --test --out-dir /output
# 等价于 python -m interfaces.contest --task all --test --out-dir /output
```

输入取 `DATA_ROOT`，默认 `/input`。输出优先取 `--out-dir`，其次取 `OUTPUT_DIR`，默认 `/output`。本地自测可设置 `DATA_ROOT` 为输入目录，并通过 `--out-dir` 指向本地输出目录；配置目录仍默认为当前目录下的 `.RADE/`。相对目录在启动时解析为绝对路径，再作为 Bridge 进程参数传入 Runtime。

## 正式评测需确认的事项

1. **指定模型与网络**：内置 Provider 列表不代表主办方指定模型清单。正式提交需在默认配置中选择允许的模型和服务参数，并确认容器至模型 API 的连通性。
2. **反思与知识成果**：代码已有基线、实验比较、结构化反思、证据校验、增量知识版本、冲突过滤和跨场景检索。SQLite 中的假设与实验比较记录不能直接等同于赛题所述的完整因果知识图谱或概率图模型；相关方案与专家评分要求仍需技术报告和实测支撑。
3. **评分与交付齐备性**：当前分数复算不等于官方评测。`P_set`、基线惩罚参数、时间排名及其它场景数据需由评测方提供；自行设计场景、场景报告、技术报告和答辩材料也不由镜像替代。
