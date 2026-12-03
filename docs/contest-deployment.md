# 赛题部署与规范核对

RADE 的场景输入解析、两种反思模式和分目录导出已覆盖仓库赛题说明中的运行接口。本次补齐无交互批处理入口、标准模型配置字段和 Dockerfile。最终输出字段、索引规则仍须按主办方后续提交模板核对，不能仅凭生成了 JSON 文件认定已通过官方验收。

依据：[赛题说明](反思式决策赛题信息/反思式决策赛题信息.md)第二至五节，以及同目录的十个自测 JSON。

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

## 输入输出与配置核对

| 项目 | 修改前 | 当前状态 |
| --- | --- | --- |
| Linux 与 Docker 交付 | 无 Dockerfile | 提供基于 Debian Bookworm 的 Python 3.13.12 镜像定义，版本由 `uv.lock` 锁定 |
| `/input/scene<S>_<I>.json` | 按启动工作目录读取 `input/`，仅有交互入口 | 镜像工作目录为 `/`，批处理通过 Bridge 列举正式文件名；S 为 1–2，I 为 1–5 |
| 场景矩阵方向 | 原始 `P` 行为处理单元，列为任务，`v` 与列对齐 | 符合资料公式与自测数据；不按文件名硬编码矩阵大小 |
| 两种反思结果 | 支持单次选择模式，需人工逐次运行 | 默认逐文件运行 `norethink`、`rethink`，每次使用独立 Session，共享知识库 |
| 输出目录与名称 | 已写入 `output/<mode>/<输入文件名>` | 容器内对应 `/output/norethink/`、`/output/rethink/`，同名 JSON |
| 输出 JSON 字段 | `{"allocation": [...]}`，任务索引从 0 开始，未分配为 `null` | 仓库资料未定义官方字段与索引规范，须与提交模板核对 |
| 模型核心参数 | 使用 `key`、`url`、`model` | 配置文件直接使用 `api_key`、`base_url`、`model`，无旧字段兼容读取或迁移 |
| 运行与请求配置 | 已有场景预算、请求超时、生成上限等参数 | 沿用 `agent_config.json`；赛题允许自行配置算法参数，无须新增配置层 |
| 结果校验与评分 | 已有领域校验和独立评分 | 与赛题期望处理价值公式一致；官方额外分配约束仍须以提交模板为准 |

输入内容示例：

```json
{"P": [[0.8, 0.7], [1.0, 0.0]], "v": [10, 10]}
```

这里有两个处理单元、两个任务。内部输出 `{"allocation": [1, 0]}` 表示原始第 0 行单元分配给第 1 列任务，第 1 行单元分配给第 0 列任务，期望价值为 17。校验要求分配数组长度等于 `P` 行数，每项只能是合法任务索引或 `null`；多个单元可以分配给同一任务。期望价值按下式重新计算：

```text
sum_j v[j] * (1 - product_{i assigned to j}(1 - P[i][j]))
```

十个自测文件只有 `P`、`v` 字段，实际矩阵分别包括 50×20、40×30、500×200、400×300。扰动会改变维度，不能把规模编号直接当作固定行列数。文件中的 `v` 为一维数组；资料中数学记号 `V` 不等于 JSON 字段名。

## 配置模型

模型默认配置统一维护在 [`agent_runtime/defaults/provider_config.json`](../agent_runtime/defaults/provider_config.json)，容器沿用现有 Runtime 配置初始化流程。当前默认 Provider 为 `qwen`，使用 `DASHSCOPE_API_KEY` 环境变量。需要接入主办方指定模型时，在该文件中修改默认 Provider 对应的 `base_url`、`model` 和实际上下文容量，再构建镜像。

`api_key` 支持直接填写字符串或 `${环境变量名}`。密钥可从容器环境或配置目录 `.env` 提供。`base_url` 必须从容器内部可达；模型服务运行在另一台主机时填写该主机的地址。Windows Docker Desktop 访问宿主机服务可使用 `host.docker.internal`。本镜像只部署 Agent，通过 API 访问模型服务，不包含模型权重或推理服务。

首次运行时，Bridge 将内置默认 `provider_config.json`、`agent_config.json`、Prompt 和 Skill 初始化到 `.RADE/`；容器内为 `/.RADE/`。后续沿用该目录中的运行配置，已有文件不会被默认资源覆盖。配置目录须可写，也保存 Session、实验产物、知识与策略版本。独立比测使用空的运行目录初始化；需要连续场景知识演进时，在同一轮内保留该目录。

`agent_config.json` 中 `scene_task.budget_seconds` 默认 600 秒，表示每个模式的单次场景运行预算；不是两种模式合计 600 秒。资料的“超过 10 分钟速度分为零”是评分条件，不能据此推断官方计时是否覆盖双模式、初始化或经验归档。日志同时记录求解时长和总时长，正式计时口径应由主办方确定。

请求超时位于 `provider.request_timeout_seconds`，生成上限位于 `max_generation_tokens`；默认 `null` 不主动设置生成上限。经验提取的独立生成上限为 `memory.max_generation_tokens`。这些参数通过已有 Provider 映射为模型请求参数。GUI 设置接口中的凭据操作对象用于保存密钥，不能直接当作磁盘上的 `api_key` 字符串。

## 准备自测输入

正式场景使用主办方提供的文件名，直接放入输入目录。仓库自测资料的编号为 0–4，且带有维度后缀，不能直接挂载为正式 `/input`。以下命令在仓库根目录执行，仅将内容复制到新目录并按 0→1、…、4→5 重命名，不修改原始资料：

```python
from pathlib import Path
import re
import shutil

source = Path("docs/反思式决策赛题信息/赛题自测场景")
target = Path("build/contest/input")
target.mkdir(parents=True, exist_ok=True)
for path in sorted(source.glob("*.json")):
    match = re.fullmatch(r"scene([12])_([0-4])_\d+_\d+\.json", path.name)
    if match:
        scale, index = match.groups()
        shutil.copyfile(path, target / f"scene{scale}_{int(index) + 1}.json")
```

## 构建与运行

以下为 Bash 命令。在 PowerShell 中将换行续接符 `\` 改为反引号，或将每条命令写成一行。先创建 `.RADE`、`contest-output` 并准备好 `contest-input`；首次运行的空 `.RADE` 目录会由内置默认资源初始化。

```bash
docker build -t rade-contest:1.0 .
docker run --rm --init \
  --mount type=bind,src="$(pwd)/contest-input",dst=/input,readonly \
  --mount type=bind,src="$(pwd)/contest-output",dst=/output \
  --mount type=bind,src="$(pwd)/.RADE",dst=/.RADE \
  -e DASHSCOPE_API_KEY \
  rade-contest:1.0
```

在宿主环境中设置默认 Provider 引用的 `DASHSCOPE_API_KEY`，或改用 `.RADE/.env`；切换 Provider 后传入其对应环境变量。不要将真实密钥写入 Dockerfile。镜像构建上下文通过 `.dockerignore` 仅包含所需源码与依赖定义，排除本地配置、密钥、自测答案、运行目录、前端构建产物和 Node 依赖。赛题批处理不需要 Node、GUI HTTP 服务或 GPU。

镜像使用 `uv 0.10.0` 和 `uv sync --frozen --no-dev --no-editable` 安装项目。当前算法实现使用 Python 标准库，不使用 PyTorch、TensorFlow、Scikit-learn 等训练框架；直接依赖锁定版本包括 OpenAI SDK 2.54.0、LiteLLM 1.105.0、MCP 2.2.0、tiktoken 0.14.0、httpx 0.28.1、httpx2 2.13.0、jsonschema 4.26.0、python-dotenv 1.2.3、PyYAML 6.0.3，完整清单见 `uv.lock`。

构建需要访问镜像仓库、Python 包源和 tiktoken 的公开词表下载地址。镜像在构建时缓存 `cl100k_base`、`o200k_base`，供 LiteLLM 的 Qwen 等模型 token 估算使用，运行时不必再次下载这两个词表。

默认处理所有匹配正式命名的输入文件，按文件名排序，每个文件依次执行两种模式。可以在镜像名后添加 `--mode norethink` 或 `--mode rethink` 单独运行一种模式。只运行一种模式不构成完整提交。输入目录无匹配文件时退出码为 1；场景失败或超时时继续处理其余场景，最终退出码为 1；全部任务完成时为 0。标准输出每行一个结构化任务结果，错误诊断在标准错误中。成功判定依据本次任务终态，不扫描旧输出作为成功依据。

本地安装项目后也可执行：

```bash
RADE-contest
# 等价于 python -m interfaces.contest，默认配置目录为 ./.RADE
```

本地入口相对于当前目录读取 `input/`、写入 `output/`；容器将当前目录固定为 `/`，对应赛题绝对路径。

构建验证后按团队编号与版本号导出：

```bash
docker save -o team_number_image_1.0.tar rade-contest:1.0
docker load -i team_number_image_1.0.tar
```

将 `team_number` 替换为正式团队编号。代码、Dockerfile 和本运行说明应一起提交。

## 尚需官方模板与实际评测确认的事项

1. **输出协议**：官方结果字段名、单元与任务的索引基准、未分配表示、额外分配约束，以及是否必须输出耗时和分数。当前 `allocation` 是仓库内部协议，资料没有足够信息证明它就是官方协议。
2. **指定模型与网络**：内置 Provider 列表不代表主办方指定模型清单。正式提交需在默认配置中选择允许的模型和服务参数，并确认容器至模型 API 的连通性。
3. **反思与知识成果**：代码已有基线、实验比较、结构化反思、证据校验、增量知识版本、冲突过滤和跨场景检索。SQLite 中的假设与实验比较记录不能直接等同于赛题所述的完整因果知识图谱或概率图模型；相关方案与专家评分要求仍需技术报告和实测支撑。
4. **评分与交付齐备性**：当前分数复算不等于官方评测。`P_set`、基线惩罚参数、时间排名及其它场景数据需由评测方提供；自行设计场景、场景报告、技术报告和答辩材料也不由镜像替代。
