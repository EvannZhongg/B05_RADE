# RADE Release R1 运行手册

## 当前源码清单

本清理包的版本入口是 `release/CURRENT_RELEASE.json`，逐文件哈希位于 `release/validation/7d_clean_source.sha256`。该清单不包含自身；交付 ZIP 的 SHA-256 见同目录整合报告。历史开发日志与旧版发布哈希已从源码包移出，可从未经修改的原 7D ZIP 查阅。本包是 7D 候选源码；正式冻结和竞赛镜像运行需另行核验。

## 6A 知识驱动模式

在 `/state/graph_pipeline.json` 显式设置 `{"enabled":true,"auto_archive":true,"auto_build":true}`，`rethink` 场景在实验基线完成后会自动读取其他已完成场景的可信图谱观察。返回数据包括原 SceneRun、Memory 版本、业务实验 ID、关系和证据引用。只读候选检索受数量限制，最终必须通过治理查询和 `KnowledgeVerifier`；治理标记、损坏来源与仅有 hypothesis 的关系不进入普通 Agent 查询。场景相似度不证明经验可迁移，Agent 仍须运行当前实验。图谱不可用时返回空知识或受控警告，基础求解继续执行。

图谱写入阶段会调用现有治理账本初始化服务，使后续 `query_governed_graph()` 可用。此初始化只在显式启用图谱归档后发生。`norethink` 不调用模型反思或新图谱检索；如果图谱归档选项启用，结果提交后的非模型归档仍可发生。

本阶段确定性 Provider 联调仅证明代码链路，不表示真实大模型利用知识的效果。正式模型配置仍使用下文的环境变量；缺少模型服务时，`rethink` 的真实模型验收未完成。

## 架构与依赖

竞赛入口 `release/contest_entrypoint.py` 只扫描场景并调用现有 `RuntimeHost.run_scene_task()`。Runtime 保持 Agent、实验执行、评分、Session 和 Bridge 的原有实现；正式结果写入后才执行可选的 Collector、Summarizer 和图谱后处理。图谱默认关闭。

本项目要求 Python ≥3.11；Release Dockerfile 选用 Python 3.12.12，依赖来自 `uv.lock`。6A 已在 Docker Desktop 的 Linux daemon 构建镜像并完成十个 `norethink` 场景动态运行；使用真实模型的容器 `rethink` 尚未验证。赛题文档推荐 Ubuntu 20.04 以上，但未强制指定发行版；镜像使用 Debian Bookworm。

## 构建和装载

在项目根目录执行：

```bash
docker build -f release/Dockerfile -t rade-contest:6a .
docker save rade-contest:6a -o TEAM_NUMBER_image_6A.tar
docker load -i TEAM_NUMBER_image_6A.tar
```

`TEAM_NUMBER` 是占位符；正式提交前用主办方实际团队编号替换。镜像 tar 的正式命名和提交方式以主办方最新模板为准。本轮没有擅自生成团队编号或镜像 tar。

## 输入、输出与配置

输入目录放置 `scene1_1.json` 至 `scene1_5.json`、`scene2_1.json` 至 `scene2_5.json` 中实际需要处理的文件。入口拒绝无效 JSON、非法场景和符号链接。每个场景独立执行 `norethink` 与 `rethink`，正式输出为 `/output/<mode>/<输入文件名>`，内容是原 Runtime 提交的 `{"allocation":[...]}`。如果同名结果已存在，入口报错退出，避免误把旧文件当成新结果；重跑前先备份并移走旧输出。

模型连接通过运行时环境变量注入：

```text
RADE_API_KEY        必需，仅在 rethink/both 模式使用
RADE_BASE_URL       必需，仅在 rethink/both 模式使用
RADE_MODEL          必需，仅在 rethink/both 模式使用
RADE_MAX_CONTEXT_TOKENS  可选，默认 32768
```

运行入口把 `provider_config.json` 的密钥字段写为 `${RADE_API_KEY}` 引用，密钥本身不写入配置文件。实际模型能力、上下文窗口和网络访问必须以主办方批准的模型服务核验。

将环境变量写入仅本机可读的临时文件，在该文件中填入真实值，然后运行：

```bash
docker run --rm --env-file /secure/path/rade-model.env \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  -v "$PWD/state:/state" rade-contest:6a
```

容器使用 UID 10001，宿主 `output` 与 `state` 挂载目录须允许该 UID 写入。只运行关闭反思模式、不使用模型时：

```bash
docker run --rm -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  -v "$PWD/state:/state" rade-contest:6a --input-dir /input \
  --output-dir /output --config-dir /state --mode norethink
```

单独运行开启反思模式：

```bash
docker run --rm --env-file /secure/path/rade-model.env \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  -v "$PWD/state:/state" rade-contest:6a --input-dir /input \
  --output-dir /output --config-dir /state --mode rethink
```

不用 Docker 的本地调用：

```bash
python release/contest_entrypoint.py --input-dir ./input \
  --output-dir ./output --config-dir ./state --mode norethink
```

## 日志、数据库和图谱

入口逐场景在标准输出打印 JSON 记录：模式、状态、输入解析耗时、Runtime 结果提交耗时、结果复算值、Token 使用量（若 Runtime 提供）和总耗时。`postprocess_seconds` 是总调用耗时减去 Runtime 记录的提交耗时，包含图谱处理及返回开销，不能当成精确的图谱单独计时。失败只输出错误类型，不回显模型凭证。建议将容器标准输出重定向到受控日志文件。

共享数据库在 `/state/knowledge.sqlite3`。图谱默认不启用；只有显式创建 `/state/graph_pipeline.json`，且设置 `enabled`、`auto_archive`、`auto_build`，才在任务终态后归档和建图。`norethink` 不进行图谱 LLM 调用。

在具有项目 Python 环境的维护终端中只读查询：

```bash
python -c "from pathlib import Path; from rade_memory import GraphService; print(GraphService(Path('/state/knowledge.sqlite3')).query_graph(limit=20))"
```

默认只显示 observed；要看 hypothesis，需显式传 `include_hypotheses=True`。缺少原始 LLM 实体来源的旧关系可能返回 `graph_provenance_unverifiable`，这是安全拒绝，不代表数据库记录被删除。

## 故障恢复和清理

退出码 0 表示所有请求模式均提交并复核；1 表示至少一个场景失败；2 表示目录、输入或配置整体无效。先查逐场景 JSON 状态，再检查 `/state/runs/` 的 Session 记录。任务失败后不得用旧输出替代本次结果。保留需要审计的输出与数据库备份后，可移走对应模式的旧输出重试。

临时测试容器退出后自动删除。仅在确认不再需要恢复或审计时，人工删除专用临时 `state` 和输出目录；不要删除其他项目数据。正式比赛的模型接口、容器资源与截止时间以主办方最新通知为准。
