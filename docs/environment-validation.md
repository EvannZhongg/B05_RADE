# Linux 与 Docker 环境验证

验证日期：2026-12-07。

## 执行策略

执行链路为 TUI / GUI / contest → 独立 Bridge → `agent_runtime` → `agent_core`，场景解析、算法、分配校验和评分仍位于 `rade_tasks`。

求解器直接使用现有 `HostCommandExecutor`，每个 Bridge 共享两个实验执行槽位。保留独立进程、提交起算的排队与执行截止时间、取消、输出上限、代码快照和结果校验。应用不设置逐求解器 CPU、内存或 PID 硬上限，不管理 cgroup 或 Windows Job Object，也不覆盖科学计算库线程变量。容器总资源由部署方通过 Docker 参数设置。

POSIX 下普通子进程随命令进程组在正常结束、超时或取消时清理。Windows 超时或取消仍使用 `taskkill /F /T`。主动脱离 POSIX 进程组的子进程，以及 Windows 已退出父进程留下的孤儿进程，不属于应用清理保证范围；该执行方式不是不可信代码沙箱。

## 实际验证环境

| 环境 | 配置 |
| --- | --- |
| 本机 Linux | x86_64、内核 5.15.0-139、普通用户、cgroup v1/hybrid |
| 本机 Python | `.venv`、CPython 3.13.15，按 `uv.lock` 安装运行、server、test 依赖 |
| 本机 Docker | Engine 26.1.3、cgroupfs、cgroup v1 |
| 生产镜像 | 原有 Dockerfile 构建的 `rade-contest:envtest`、CPython 3.13.12 |
| Docker 测试环境 | 生产镜像附加锁定的 Python 测试依赖，默认 cgroup 挂载，无委派或特权容器 |
| Docker 总资源 | 4 CPU、2 GiB 内存、256 PID，使用 `--init`，断网执行 |

Python 运行依赖包含 OpenAI 2.54.0、LiteLLM 1.105.0、MCP 2.2.0、NumPy 2.5.5 和 SciPy 1.18.1。`uv pip check`、`uv lock --check` 与 `git diff --check` 均通过。

## 本次重构验证结果

| 验证项 | 结果 |
| --- | --- |
| 本机完整 Python 测试 | 1204 passed、18 skipped、397 subtests passed |
| Docker Python 集成测试 | 149 passed、4 skipped、3 subtests passed |
| Linux 子进程清理 | 命令正常结束、超时、取消三种路径均通过 |
| 求解器启动失败 | 失败诊断正常记录，未执行求解代码 |
| 科学计算库 | 自编求解器中的 NumPy/SciPy 求解通过，线程环境继承测试通过 |
| 生产镜像构建 | 通过，包括 NumPy/SciPy warnings-as-errors 检查及匹配内核检查 |
| 生产镜像官方自测 | 10 个 `norethink` 场景全部完成并导出 |
| 输出独立复核 | 10 个 JSON 的字段、完整分配、一基任务编号与原始 P/v 分数复算全部通过 |

本机的 18 项跳过和 Docker 的 4 项跳过均为 Windows 专属检查。本次没有在 Windows 上执行测试。

Docker 集成范围为 `tests/test_execution.py`、`tests/test_contest.py`、`tests/test_experiments.py`、`tests/test_experiment_batches.py`、`tests/test_run_strategies.py`、`tests/test_scene_task_runner.py`。使用只读源码挂载，容器使用默认 capabilities；无需写入 cgroup。

官方自测使用生产镜像内的已安装代码，额外以 UID/GID 1000 运行，设置 `--cap-drop=ALL --security-opt no-new-privileges --network none`，输入只读，输出目录归该用户所有，配置目录使用归该用户所有的 tmpfs。没有添加 cgroup 挂载或特权权限。内存归档关闭，模型参数使用测试占位值；`norethink` 不调用模型。

双模式、反思、模型流式响应、取消与 steer 通过现有 Mock Provider 或本地 HTTP 服务测试。本次没有访问真实模型 API，10 个 `norethink` 自测结果不代表双模式正式提交或反思质量评估。

此前前端构建、类型检查和 188 项前端测试已通过，本次重构未修改 TypeScript 或前端代码。

## 复现

普通 Linux 用户即可执行：

```bash
uv sync --frozen --python 3.13 --extra server --extra test
npm ci
npm run build
uv run --frozen pytest -q -rs
uv pip check
uv lock --check
```

Docker 镜像仍使用原有构建和入口：

```bash
docker build -t rade-contest:envtest .
```

按[部署说明](contest-deployment.md)挂载输入、可写输出和配置目录，以 `--init` 启动；按实际评测机器资源选择 `--cpus`、`--memory`、`--pids-limit`。无须修改宿主机 cgroup 版本或委派控制器。

本次日志与官方输出保存在 `.tmp-review/simplified/`：`rade-simplified-full.log`、`rade-simplified-docker-tests.log`、`rade-simplified-build.log`、`rade-simplified-official.log`、`official-validation.json`、`output/norethink/`。
