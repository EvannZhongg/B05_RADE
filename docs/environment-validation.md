# Linux、Docker 与 Windows 环境验证

验证日期：2026-12-07。

## 执行策略

执行链路为 TUI / GUI / contest → 独立 Bridge → `agent_runtime` → `agent_core`，场景解析、算法、分配校验和评分仍位于 `rade_tasks`。

求解器直接使用现有 `HostCommandExecutor`，每个 Bridge 共享两个实验执行槽位。保留独立进程、提交起算的排队与执行截止时间、取消、输出上限、代码快照和结果校验。应用不设置逐求解器 CPU、内存或 PID 硬上限，不管理 cgroup，也不覆盖科学计算库线程变量。容器总资源由部署方通过 Docker 参数设置。Windows Job Object 仅负责进程生命周期，不设置资源配额。

POSIX 下普通子进程随命令进程组在正常结束、超时或取消时清理。Windows 引导进程先加入 Job Object，再启动实际命令；正常结束、超时或取消时终止并等待 Job 内所有进程退出后才读取输出和释放工作目录。主动脱离 POSIX 进程组的子进程不属于应用清理保证范围；该执行方式不是不可信代码沙箱。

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

本机的 18 项跳过和 Docker 的 4 项跳过均为 Windows 专属检查。以上为原有 Linux/Docker 验证记录，不包含 Windows 生命周期修复的验证。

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

## Windows 生命周期修复补充验证

环境为 Windows、CPython 3.13.12，使用项目 `.venv` 和短的项目内临时目录。修复前新增的实验回归用例稳定复现 `WinError 32`：求解器已返回合法分配，但遗留子进程占用临时工作目录，实验被记为 `failed`。修复后先终止并等待 Job 内的进程退出，实验记录为 `completed`，分配产物、复算分数和临时目录删除均通过检查。

| 验证项 | 结果 |
| --- | --- |
| 命令正常结束、超时、取消的子进程清理，以及实验结果持久化 | 定向测试 17 passed、7 subtests passed |
| 完整 Python 测试（两个 worker） | 1216 passed、6 skipped、404 subtests passed；一个 Hook 测试及其一个子场景失败，CLI 报告 2 failed |
| 安装包和 SDK 黑盒测试 | 完整测试中的五项均通过，覆盖安装后的 Shell 调用 |
| Hook 预算调整后的相关测试 | 197 passed、28 subtests passed |
| 静态核对 | `git diff --check`、`uv lock --check --offline` 通过 |

完整测试的失败来自 Hook 诊断用例对所有分支统一使用 1 秒预算：输出超限分支在并行负载下先触发超时，导致输出预算和 Artifact 断言失败。该用例单独复跑通过。随后仅将非超时分支的测试预算改为 10 秒，专门验证超时的分支仍为 1 秒；重跑命令执行、Hook、Hook 互操作、Job、Job 控制、策略注册、批量实验、实验、场景任务及 contest 十个相关测试文件，全部通过。调整后未重复完整测试，不能将此前完整轮次写为全绿。

完整轮次的 JUnit 报告保留在 `tmp/f4526e78/results.xml`。本轮未重跑 Linux/Docker 测试：Docker 服务未启动，WSL 中现有 Python 3.8 不满足项目要求；上面的 Linux/Docker 结果仍是此前验证记录。

在 Job Object 引导实现上重跑完整套件（默认 4 个 worker）：1217 passed、6 skipped、405 subtests passed。该轮同时修正两处时序敏感用例：Windows 引导进程增加一次解释器启动，进程树清理用例的超时分支预算由 2 秒改为 5 秒；场景预算用例的 mock 客户端禁用重试，避免 500 重试拉长墙钟断言。
