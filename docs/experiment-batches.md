# experiment_run 批量请求与独立 Job

## 赛题约束与架构判断

[赛题资料](反思式决策赛题信息/反思式决策赛题信息.md)要求在原始 `P`、`v` 上计算期望处理价值，并为每个输入分别交付关闭、开启反思的同名结果。批量实验是一次场景任务内部的候选求解，不替代场景任务，也不直接生成官方提交文件。实验继续输出零基 `allocation`，场景任务复核并选择本次最优合法结果，再导出一基 `results`。

原来的调用链是 `experiment_run → ExperimentRunner.submit → JobManager → execute_strategy → HostCommandExecutor`。它已经具备独立 Job、Session Journal、求解进程取消和结果校验，适合作为批量实验的基础。缺口在于请求只能包含一个实验，没有批次关联和逐项接受结果；注册成功后入队失败的副作用没有完整反馈；内置模块在执行时仍可能读取后续修改的文件；实际求解需在共享实验槽位内执行。

改造后的职责如下，未改变 Bridge 协议或前端执行职责：

```text
experiment_run({registrations?, experiments})
  └─ agent_runtime.ExperimentRunner
       ├─ 保存原始请求、捕获注册源码、发布版本、固定全部执行快照
       ├─ 逐项提交：request_id → 独立 experiment_id
       └─ agent_core.JobManager
            ├─ Session Journal、独立状态、结果回灌、取消
            └─ Runtime 实验槽位 → HostCommandExecutor：独立进程、超时与取消
                 └─ rade_tasks.execute_strategy：执行、分配校验、评分
```

批次是请求关联单位，不额外创建一个执行 Job，不建立另一套 Agent Loop 或 Session 状态。场景基线仍通过 Runtime 的单项内部接口提交，与批次成员共享准备、调度、执行预算和执行逻辑。

## 请求契约

工具入口只接受新的批量结构。单个实验也使用长度为 1 的 `experiments`，不保留旧工具参数格式。

```json
{
  "experiments": [
    {
      "strategy_id": "hungarian_local_search",
      "config_id": "fast",
      "seed": 1
    },
    {
      "strategy_id": "hungarian_local_search",
      "config_id": "fast",
      "seed": 2,
      "parameters": {"restarts": 8}
    }
  ]
}
```

每批最多 32 个实验，每项只要求 `strategy_id`。`request_id`、`batch_id` 和 `experiment_id` 由 Runtime 生成并返回，Agent 不分配这些执行标识；输入不接受 request_id。同一批可以重复提交同一个策略、甚至完全相同的请求，每项都会得到独立标识。响应顺序与输入顺序一致。

场景反思另外受 Runtime 搜索策略约束：先自动运行 `hungarian_local_search/fast`，再允许最多四批候选，每批不超过当前空闲的两个槽位；已有实验未结束时不接受追加批次。仅当最后一批全部为有效结果、全部策略族此前已出现过、对提交前最佳结果的增益不超过 `0.0001 × Ptotal`，才判定重复策略族停滞。策略族使用 `strategy_id`；改 seed、参数、profile 或版本不改变这个标识。首次停滞返回 `family_switch_required=true`、`next_action=test_new_strategy_family`，允许一次仅包含未试策略族的批次；无效结果或首次尝试新族不作为收敛证据。换族之后再次出现重复族停滞，或达到四批上限，才停止追加实验。策略 ID 不验证自然语言所声称的算法新颖性，四批上限仍约束改名候选。拒绝准入返回 `status=not_submitted`、原因和最新 `search` 状态，不注册源码或创建 Job。批次内部按 profile 超时从短到长派发，反馈仍按原请求顺序返回。profile 超时继续包含排队时间，并受场景搜索截止时间约束。

省略 `config_id` 时执行策略名为 `default` 的配置，例如 `{"experiments": [{"strategy_id": "marginal_greedy"}]}`。不存在 `default` 配置时该项拒绝，并列出可选配置；例如 `hungarian_local_search` 必须选择 `fast` 或 `thorough`。不会任取第一项配置。

新代码放入顶层 `registrations` 数组，元素沿用完整注册定义：`strategy_id`、`source_path`、`description`、`parameter_schema`、`profiles` 和可选 `function`。每个策略在同一批只能注册一次，注册后可供多个配置、参数或 seed 组合引用。显式 `version` 始终绑定该版本；未指定版本时，绑定本批注册成功后的当前版本。

请求结构错误或重复注册策略在产生副作用前拒绝整批。通过结构检查后，策略不存在、配置或参数不合法、注册或入队失败都按项处理，继续提交其余独立实验。注册失败时，不指定 version 的依赖项拒绝执行，不会偷偷使用旧版本；显式引用其他可用版本的实验仍可执行。

响应包含 `batch_id`、`request_ref`、`registrations`、`registration_errors` 和按原请求顺序排列的 `experiments`。每项至少包含 request_id：

| 提交结果 | 含义 |
| --- | --- |
| `submitted` + experiment_id | 已创建独立 Job，稍后自动回灌结果 |
| `failed` + experiment_id | Job 已持久化，但线程池拒绝入队；Journal 中有失败终态 |
| `rejected` + error | 未创建 Job；批次审计保存该项错误与此前副作用 |

Job 的 `completed` 表示执行回调正常返回；实验是否成功仍以领域结果的 `status`、`valid`、诊断与产物为准。无效分配、输入修改、退于 incumbent 和求解失败拒绝候选。硬超时或取消可以同时携带此前已完成并独立验证的 allocation，供最终交付选择。

## 部分失败与副作用

批量提交采用尽力接受，不是跨实验事务，不自动回滚注册、删除快照、取消其他实验或重试。

每个批次在运行目录 `experiment_batches/<batch_id>/` 保存：

- `request.json`：原始实验列表、与列表逐项对应的内部生成 request_ids、注册定义、场景摘要及引用、任务标识、接收时间和统一截止时间。原始实验列表不补写执行标识或默认配置，实际配置另外记录在 Job 中。
- `sources/<source_digest>.py`：本批读取的注册源码，包括后续编译或注册失败的源码。
- `audit.jsonl`：按 request_id 或 strategy_id 关联的追加审计，记录捕获、注册文件写入、执行快照写入和提交的开始、完成或错误。
- `submission.json`：本次接受结果；它是提交回执，执行终态以 Session Job Journal 为准。

注册文件每次写入前记录 `write_started`，原子写入成功后记录 `write_completed`，均 flush/fsync。注册成功后，即使所有依赖实验都提交失败，注册仍然保留。写入失败时保留此前成功的文件，不将其描述为已回滚。

若进程在副作用和完成审计之间中断，仅有 started 的操作表示结果待核实，不能推断从未发生。已创建的 Job 可通过 Session Journal 中的 group_id/request_id 找回；恢复沿用现有 `interrupted` 语义，不自动重新执行。若审计存储本身失效，停止接受后续项目并返回工具错误；此前已提交的 Job 继续保留在 Session Journal 中。这些文件与 Journal 不是一个跨文件事务。

## 版本固定与追溯

所有注册输入先读取成字节，再发布注册；所有实验在开始派发之前解析出具体策略版本和独立配置。相同策略版本在批内复用同一次代码捕获，不会因排队期间重新注册而改变。

执行快照包含 `rade_tasks` 的 Python 代码，以及自定义求解文件或策略入口所在 Python 包；整个文件映射以 SHA-256 标识，原子保存为 `experiment_batches/code/<code_digest>.zip`。每个 Job 从捕获的内存字节创建自己的临时执行副本，使用该副本中的 worker、领域代码和算法。修改原始算法、运行文件中的策略快照或后续发布新版本，都不影响已经接受的实验。不同实验也不会共享可写的执行目录。

每个 Job 的 durable details 记录版本、入口、合并后的参数、seed、profile 超时、scene_digest、task_id、code_digest/code_ref、解释器和平台、并发上限；批次成员额外记录 group_id、request_id、request_ref 与原始子请求。执行开始后补充实际可用预算、effective_timeout_seconds 和输出上限，并随 Job 终态持久化。结果反馈与查询返回 provenance，可以沿着 experiment_id 找到以上信息。

分配产物继续保存 allocation_digest，使用结果作为最终提交或反思证据前校验内容摘要。代码快照固定项目 Python 源码；解释器、标准库及第三方二进制依赖仍来自安装环境，不构建虚拟机或依赖镜像。需要跨机器严格复现时，应同时保留部署镜像及依赖锁文件。这些宿主进程以当前用户权限执行，独立进程不是文件或网络权限沙箱。

## 资源限制

线程池负责运行 Job 回调；实验进程另有每个 Bridge 进程共享的 2 个执行槽位，跨本进程内的批次及 Runner 生效。profile 的 `timeout_seconds` 从实验提交开始计算，包含线程排队、执行环境准备、等待槽位与求解时间，同时受场景截止时间限制。等待可以取消；过期实验不会再启动求解进程。不同 Bridge 进程各有独立槽位，不宣称是整台服务器的全局配额。

应用只维护以下执行约束，不设置逐求解器的 CPU、内存或进程数量硬上限：

| 约束 | 执行方式 |
| --- | --- |
| 并发 | 每个 Bridge 共享两个实际实验执行槽位 |
| 求解器输出 | `max(65536, 32 × 原始处理单元数)` 字符，超出时不将完整 spool 读入父进程 |
| 墙钟时间 | 提交时确定 `experiment_deadline = min(submitted_at + profile_timeout, scene_deadline)`；进程只使用剩余时间 |

求解器直接通过 Core 的 `HostCommandExecutor` 启动，继承当前用户权限和科学计算库线程环境。POSIX 命令运行在独立进程组中，正常结束、超时或取消时清理同组子进程；Windows 引导进程先加入 Job Object 再启动命令，在这些路径终止并等待 Job 内所有进程退出后才读取输出和释放工作目录，父命令提前退出也不会遗留子进程。主动脱离进程组的子进程不在 POSIX 清理保证范围内。

应用不要求可写 cgroup 或控制器委派。Windows Job Object 仅管理进程生命周期，不设置资源配额。部署方通过 Docker 的 CPU、内存、PID 参数施加容器总配额，并使用 `--init` 回收孤儿进程。Docker 适配宿主 cgroup v1/v2；本进程的实验槽位不代表整台服务器的总配额，独立进程也不是不可信代码沙箱。

## 取消与超时

| 操作 | 范围与记录 |
| --- | --- |
| `job_control({action: "cancel", job_id: experiment_id})` | 只取消该 Job，记录 `cancellation_reason=job` |
| `job_control({action: "cancel", group_id: batch_id})` | 取消该批所有未结束 Job，记录 `cancellation_reason=group`；已完成结果和其他批次不变 |
| 取消场景/Turn | 沿用 Runtime 的 Turn 取消，记录 `cancellation_reason=turn` |
| 场景预算耗尽 | 所有实验共享同一个绝对截止时间；排队或执行中的实验报告 `timed_out`、`timed_out_by=budget` |
| 单个 profile 超时 | 提交后累计排队与执行时间耗尽时，仅该实验 `timed_out`、`timed_out_by=profile`，其他实验继续；诊断区分等待资源与执行阶段 |
| 小用例或消融组超过合作式软截止 | 立即持久化 Job 告警并记录超出量，Job 保持运行，在剩余硬预算内继续验证 |

取消请求与停止完成是两个时刻：运行中的 Job 会先收到 token，命令及可清理的子进程停止后才发布终态。取消范围不会影响已持久化的注册、快照和成功结果。Core 用通用取消原因记录 deadline 引起的停止，Runtime 将它解释为实验超时，场景任务仍以服务端的预算状态决定最终 `timed_out`，不会把它报告成用户主动取消。

合作式截止、正确性和等预算消融比较分别记录。小用例保留已完成检查；各消融组记录实际求解耗时、预算与超出量。合法结果可以用于最终交付；只要某组实际超出求解配额，消融就标为不可比，等预算差值为 null，观测分差仅是测量事实。

告警通过结构化 Job 进度与结果队列回灌，在下一次正常模型请求前统一加入上下文；不改变正在生成的请求，也不单独触发模型调用。实验总预算、场景硬截止与用户取消仍停止进程，保留已完成检查与已有合法结果。取消场景会交付已有最优合法结果并保持 `cancelled` 终态；硬截止交付保持 `timed_out`。已验证结果进入原子交付后可以完成，随后到达的取消不会删除既有结果。

完整告警事件继续逐条保存在 Journal 中；同一 Job 面向模型的待消费通知只保留最新累计摘要，包含计数、最大超额、阶段、至多三个代表用例和可读取的 evidence_ref。完整矩阵、参数、分配和逐项测量不重复进入自动反馈。无提升、退化或失败候选仍回灌简短结果，省去无提升候选的逐任务变化列表；分数、诊断、合法性与消融可比性不省略。

场景搜索不再以固定 45 秒无实验进展作为终止条件；首次推理和算法准备使用既有搜索预算。四批上限、策略族停滞、上界与绝对截止继续生效。`profile_timeout_seconds` 表示完整配置上限，`stage_timeout_seconds` 记录当前阶段实际可用时限。
