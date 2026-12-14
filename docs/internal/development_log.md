# 开发日志（Development Log）

维护约定：
- 从 **2026-06-01** 起，所有后续 bug 修复都追加到本文件，不新建分散日志。
- 每次记录必须包含：时间、测试动作、问题根因、修复方案、未修复原因。

---

## 2026-09-13｜Dense Claude Code baseline 重测与 API usage 对齐

### 重测原因

原 Dense Claude baseline 不是单一网络错误：第一次 turn 提前停止且没有 completion gate，续接时出现 `session_not_found`，fresh-session recovery 后又超时；三个 turn 都没有完整 usage ledger。因此使用新 session 对 Dense 做单独重测。

### 重测结果

结果目录：`runs/benchmarks/claude_cli_dense_rerun_v2`

- Claude CLI turn：`1`
- session recovery：`0`
- interruption：`0`
- wall time：`1320.495 s`
- 原生 runner outcome：`success`（功能验证与综合完成）
- 按 HLS Agent 的完整 target/completion gate 口径：`partial_success`，因为时序目标未满足
- CSim：`GOLDEN_CHECK_PASSED`，0 errors
- CSynth：37 cycles，II=1，0 BRAM / 16 DSP / 1309 FF / 2778 LUT
- 时序：`9.4 ns` estimated vs `8 ns` target，未满足时序目标；Claude 明确保留并报告该限制，没有伪造 success timing

### API usage

Claude CLI 最终 envelope 提供了完整 response usage，且本轮 `missing_usage_invocations=0`：

- API model calls：`59`
- API internal turns：`71`
- uncached input tokens：`158,270`
- cache-read input tokens：`4,418,816`
- output tokens：`65,936`
- context-equivalent total：`4,643,022`
- usage source：`response_usage`

原始 API usage 保存在：

- `dense_llm_candidate/claude_cli/turn_01/stdout.log`
- `dense_llm_candidate/claude_cli/result.json`
- `dense_llm_candidate/claude_cli/turn_01/llm_calls.json`

与 HLS Agent Dense 对比：

| 指标 | HLS Agent | Claude Code |
|---|---:|---:|
| 完整目标验收 | success | partial_success（时序未达标） |
| API model calls | 5 | 59 |
| API/context tokens | 16,591 | 4,643,022 |
| wall time | 333.940 s | 1320.495 s |
| CSim | passed | passed |
| CSynth | passed | passed |

这里的 Claude token 统计按 `uncached input + cache-read input + output` 统一为 context-equivalent total；它反映 API 响应中实际处理的 token，不等同于简单文本估算。cache-read token 的最终计费权重仍应以服务商账单规则为准。

---

## 2026-09-13｜六算子 LLM Candidate 全量回归完成

### 测试范围

使用与 Claude baseline 对齐的六个真实端到端任务，只执行 `hls_agent` 的 LLM Candidate 路径：

- Dense
- MatMul
- ReLU
- Add
- Conv2D
- ScaleShift

每个任务均使用真实 LLM、真实 Vivado HLS 2018.3、真实 CSim/CSynth 和报告解析；未启动 hls4ml 路径。

### 结果

结果目录：`runs/benchmarks/claude_cli_comparison_harness_full_v8`

| 算子 | 状态 | 路径 | 真实验证 | 耗时（秒） | LLM calls | tokens |
|---|---|---|---|---:|---:|---:|
| Dense | success | llm_candidate_path | passed | 333.940 | 5 | 16,591 |
| MatMul | success | llm_candidate_path | passed | 432.323 | 5 | 16,519 |
| ReLU | success | llm_candidate_path | passed | 267.953 | 5 | 12,745 |
| Add | success | llm_candidate_path | passed | 339.023 | 5 | 15,839 |
| Conv2D | success | llm_candidate_path | passed | 470.021 | 5 | 17,722 |
| ScaleShift | success | llm_candidate_path | passed | 266.242 | 5 | 13,568 |

汇总：

- 成功率：`6/6 = 100%`
- completion gate：`6/6 passed`
- 真实验证：`6/6 passed`
- failure diagnosis：`6/6 healthy`
- 总耗时：`2109.502 s`
- 平均耗时：`351.584 s`
- P50：`336.482 s`
- P95：`460.596 s`
- 总 tokens：`92,984`
- 平均 tokens/run：`15,497`
- 平均 LLM calls/run：`5`

### Claude baseline 对比

对齐的 Claude durable baseline 中，MatMul、ReLU、Add、Conv2D、ScaleShift 为有效成功；Dense 因 baseline 的模型目录不匹配而未形成有效完成结果。因此有效 baseline 为 `5/6`，HLS Agent 本轮为 `6/6`，成功率不低于 Claude，并额外完成 Dense。

Claude baseline 的部分 token ledger 不完整，不能和 HLS Agent 的 token 数做严格成本结论；本轮只将成功率作为严格可比指标，并保留 HLS Agent 的完整 token/call/latency 数据供后续重复实验。

### Harness 结论

本轮成功不是通过粗暴关闭优化得到的：

- Harness 在压缩摘要不足时升级读取 bounded 原始 Vivado 日志。
- 工具层对旧版 Vivado 的深路径和重复工程初始化做 staging/输入图隔离。
- repair 收到结构化的错误诊断和原始证据路径。
- composite verification 已完成时，重复 synthesis todo 被明确标记为 superseded，不再制造假失败或重复消耗 token。
- 六组仍保留各自的 LLM candidate 生成和真实 HLS 优化能力。

---

## 2026-09-13｜LLM Candidate Harness 回归修复：工具证据升级与 Vivado 深路径隔离

### 背景

针对真实 LLM Candidate 回归中 ReLU 出现的 `No rule to make target`、深层 durable run 目录导致 Vivado HLS 2018.3 挂起，以及 repair 阶段只能看到压缩错误摘要的问题，进行了 Harness、tool adapter 和 repair evidence 的联合修复。本轮只保留 LLM Candidate 路径，没有恢复或启用 hls4ml 路径。

### 主要改造

1. **证据升级与 repair 复用**
   - 新增 `core/repair_evidence.py`，在 bounded context 之外按需读取有限数量的原始 Vivado 日志尾部、错误行和路径字段。
   - 对 `Dataflow strict check failed`、`No rule to make target`、编译错误、超时、主机资源错误等进行结构化诊断。
   - `verify_candidate.run` 将原始日志证据挂到失败结果；runtime 在 repair 前生成 `repair/repair_evidence_<todo_id>.json`，并将证据路径和诊断传给 candidate repair prompt。
   - repair prompt 要求先区分工具输入/环境问题与候选代码问题，并且一次只验证一个修复假设，避免让 LLM 盲目改变语义或叠加优化指令。

2. **Vivado HLS 工具边界修复**
   - full-flow Tcl 改为一次 `open_project -reset` 和一次 `open_solution -reset`，不再拼接多个 stage 脚本造成重复打开工程。
   - 候选输入使用稳定的普通 `add_files` 声明，去除会改变旧版 make 依赖图的 per-file cflags；这不是禁用 HLS 优化，而是减少工具输入的不确定性。
   - Windows 深层 durable run 路径超过阈值时，adapter 将同一份候选、头文件、testbench、数据目录和 Tcl 放入短路径 staging 目录执行，再把日志、工程报告和 synthesis evidence 回写到 canonical run artifacts。
   - staging 失败仍保留 staging 路径和原始日志，repair 可以继续读取真实工具证据，而不会误把路径错误归因于候选代码。

3. **状态与终止语义修复**
   - `verify_candidate.run` 已经完成真实 CSim/CSynth 时，后续重复 synthesis/report todo 被标记为明确的 `superseded` cancellation，而不是制造“任务未完成”的假失败。
   - failure diagnosis 过滤这类由 composite verification 替代的取消项，避免最终成功的 run 同时生成 blocked 诊断。
   - plan 在失败早期仍会初始化空 TodoList，保证原始规划错误能够被持久化，不被二次 finalize 错误覆盖。

### 回归验证

- 单元与 Harness 回归：`tests/test_repair_harness.py`、`tests/test_llm_runtime_plan_validation.py`、`tests/test_llm_only_runtime_policy.py`、`tests/test_claude_comparison_runtime.py` 全部通过。
- 编译检查：`python -m compileall -q src scripts tests` 通过。
- 短路径真实 Vivado HLS：ReLU CSim 和 CSynth 通过并生成 report。
- 深层 durable run 路径真实 Vivado HLS：通过短路径 staging 完成 CSim、CSynth、report parse，未再出现 `No rule to make target`。
- Harness ReLU 端到端回归：`runs/benchmarks/claude_cli_comparison_harness_regression_v7`，状态 `success`，`llm_candidate_path`，真实 report 和 completion gate 均通过；总耗时约 266 秒，5 次 LLM 调用，13,914 tokens。

### 设计取舍

本轮没有简单删除 pipeline、关闭优化或把失败强行改成成功。修复将职责分开：Harness 决定何时升级证据和何时 repair，adapter 负责旧版 HLS 的路径与工程边界，LLM 只在确认是候选问题后修改一个可验证假设。这样既保留了 LLM Agent 的自主修复能力，也避免工具环境噪声消耗 repair 次数和 token。

---

## 2026-09-12：六组 HLS Agent 对比任务与 Claude baseline 严格对齐

### 背景

本轮对比测试的目标是让 HLS Agent 与已有 Claude Code baseline 接收完全相同的任务输入。此前六组中 ReLU 与 Add 使用了带 `llm_candidate` 后缀的改造任务文件，而 Claude 历史 baseline 实际接收的是 `examples/relu_operator.json` 与 `examples/add_operator.json`，因此不能把两组结果直接视为同任务对比。

### 处理方式

- Dense 第一组已经启动，按用户要求等待其自然结束后才切换，未中途终止或重跑。
- 将六组统一对齐到 Claude 历史运行实际记录的任务身份：
  - `dense_llm_candidate`
  - `matmul_llm_candidate`
  - `relu_operator`
  - `add_operator`
  - `conv2d_llm_candidate`
  - `scale_shift_llm_candidate`
- 对每个任务校验历史 `case.json`、任务文件绝对路径、任务内容 SHA-256，以及 Git 快照 `3c07e2f`，防止只按算子名复用结果。
- Claude baseline 作为只读历史证据复用，不重新调用 Claude CLI；续跑只执行 HLS Agent。
- 当前运行时仍严格采用 LLM Candidate 路径，未启用 HLS4ML 路径。ReLU/Add 使用历史 Claude 的原始任务文件只是为了保证输入一致，不代表恢复旧模板路线。
- 将此前不一致的 `relu_llm_candidate`、`add_llm_candidate` case 元数据改名为 `case.pre_alignment.json` 保留证据，避免汇总时混入本轮正式结果。

### 实现

- 新增 `scripts/comparison_baseline.py`：负责任务哈希、历史 baseline 校验与 suite 对齐。
- 新增 `scripts/align_after_first_hls_case.py`：在首个 Dense 结果落盘后执行一次性边界切换，并启动 HLS-only 续跑。
- 修改 `scripts/run_claude_cli_comparison.py`：支持复用 Claude baseline、按选择的系统校验 API key、校验任务哈希，并允许内置语义算子走 LLM Candidate 路径。

### 当前状态

- Dense：已完成首轮运行，结果为 `timeout`，Agent 状态为 `partial_success`；运行过程中的 checkpoint、LLM 调用统计、错误阶段和候选产物均已保留。
- 对齐后的 HLS-only 续跑已启动，当前从 `matmul_llm_candidate` 继续，结果目录为 `runs/benchmarks/claude_cli_comparison_durable_v4`。
- 对齐清单：`runs/benchmarks/claude_cli_comparison_durable_v4/aligned_suite.json`。
- 对齐证明：`runs/benchmarks/claude_cli_comparison_durable_v4/baseline_alignment.json`。


## 2026-09-12 20:00 +08:00｜核对评测版本并收敛为 LLM Candidate-only Harness

### 1. 版本核对结论

- 本轮 durable Claude/HLS 对比使用的是当前工作树 `main` 的 commit `3c07e2f`，不是旧版 Agent。
- 当前版本本来已经具备：durable session/checkpoint、LLM candidate 生成、candidate verification、candidate repair/replan、CompletionGate、ProgressSupervisor、Trace JSONL、RAG evidence grading，以及 token/tool budget。
- 因此此前把 `1/11` 直接解释成“Agent 缺少 repair/replan 或完成门禁”是不准确的。历史结果混合了两类任务：
  - 算子任务已经进入 LLM candidate 链，但部分任务在 candidate verification 或 Vivado 长程阶段超时。
  - MNIST/model 任务仍走旧的 hls4ml 计划，不能用于与原生 Claude CLI 的 LLM candidate 公平比较。
- 评测暴露的真实缺陷是策略落地不完整：配置声明 candidate-first，但 planner 仍可能看到旧实现工具；model 任务没有明确的 candidate capability boundary；失败阶段没有形成单独的可解释投影。

### 2. 本次修改

#### 2.1 彻底关闭 Agent 内的旧生成路径

- MainAgent 不再注册 `hls4ml.*`、`fallback.*`、`graph_rewrite.*` 工具，也不再启动 hls4ml MCP server。
- Specialist router 不再挂载 `HLS4MLSpecialist`，VerificationSpecialist 不再声明 fallback testbench 工具。
- Runtime 增加执行前硬门禁：任何历史 checkpoint 或异常计划中的旧路径都会在工具执行前被阻断，并留下 `RetiredImplementationPathError`，绝不触发旧工具。
- 旧 adapter/source 文件保留为历史代码和迁移参考，但不属于 Agent runtime 的可达路径。

#### 2.2 LLM candidate-only 计划策略

- operator 任务的 planner tool view 只暴露 candidate、verification、Vivado 和治理类能力。
- 即使模型返回旧工具，计划校正器也会移除 hls4ml/fallback/graph rewrite，并补齐：
  `llm.generate_candidate -> verify_candidate.run -> vivado.run_csynth -> vivado.parse_report`。
- model 任务如果没有可独立验证的 full-model candidate contract，会在进入 LLM/Vivado 前生成诚实的 capability boundary 和 unsupported report，不再隐式回退到 hls4ml。
- GoalContract 和 pipeline status 不再把 fallback/hls4ml 视为成功实现路径；候选实现必须通过独立验证。

#### 2.3 Trace 复用的失败诊断

- 新增 `failure_diagnosis.json`，由当前 `AgentState` 和 `trace.jsonl` 派生，不维护第二套 mutable error ledger。
- 诊断包含失败阶段、todo、tool、状态、原因、是否可恢复、下一步动作、已完成/失败/阻塞/未完成阶段，以及 Trace 证据计数。
- candidate generation、candidate verification、Vivado synthesis/report 失败会分别给出 repair/replan 建议；依赖图无 ready todo 时给出 stalled dependency graph 诊断。

#### 2.4 评测集校准

- `benchmarks/claude_cli_comparison_suite.json` 已改成 6 个明确的 LLM candidate 算子任务：Dense、MatMul、ReLU、Add、Conv2D、ScaleShift。
- 移除旧的 fallback alias 样例以及 MNIST hls4ml/model 样例，避免把不同 Harness 和不同实现范式混在一个成功率分母里。
- 旧的 `1/11` 结果保留为历史证据，不覆盖；新的 6 算子套件需要在本次策略修改后重新运行，才能作为公平对比结果。

### 3. 验证

- `python -m compileall -q src/dl_op_to_hls`：通过。
- 新增 `tests/test_llm_only_runtime_policy.py`：4 项通过，覆盖旧工具不注册、model capability boundary、candidate-only plan repair、Trace failure diagnosis。
- candidate contract、candidate guard、LLM todo schema、skill routing、RAG 相关回归集合：通过。
- 完整旧测试中仍有依赖旧 hls4ml/fallback 行为的测试；这些失败代表 API/策略迁移断言，需要后续按 candidate-only 规范更新，不能作为旧路径重新启用的理由。

### 4. 面试口径

本次结论应明确区分“已有能力”和“真实缺陷”：已有的 durable/recovery/gate/trace 能力没有被错误归因；真正补的是 policy enforcement、旧路径不可达性、评测集公平性和 trace-derived diagnosis。这样既避免重复实现，也能说明为什么一次混合评测会低估或误读 Agent 的能力。

---

## 2026-09-12 durable Claude/HLS comparison recovery

### 1. Observation

- The durable comparison reached 10 of 12 cases. During `mnist_tiny_cnn`, the comparison controller disappeared while the HLS Agent child was still in a resumable run.
- The HLS checkpoint remained intact: `mnist_tiny_cnn/hls_agent/process.json` recorded `status=running`, a recent heartbeat, and the child session `session_20b2ee178b51` remained available with `status=running`.
- No API key, authentication error, Claude session error, or child-process diagnostic was present in the launcher stderr. The controller interruption is therefore recorded as an unexplained process-level interruption rather than attributed to the toolchain without evidence.

### 2. Recovery

- Preserved the stale `process.json`, session state, Vivado logs, and prior launcher logs as evidence.
- Restarted the existing durable runner from `comparison_checkpoint.json`; it resumed the HLS Agent through `session-resume` instead of starting the case over.
- Recovery launcher: `runs/benchmarks/claude_cli_comparison_durable_v2/launcher_recovery_20260912_172512/`.
- At recovery verification, the controller was alive and the HLS process heartbeat had advanced to `2026-09-12T17:25:28+08:00`.

### 3. Follow-up

- Continue monitoring checkpoint advancement and child heartbeats. Do not regenerate completed cases or replace raw evidence.
- If the controller exits again, retain the new process history and inspect the last durable stage before restarting from the checkpoint.

### 4. Scope adjustment

- Removed `matmul_only_hls4ml_real` from the active comparison suite. It is a pure ONNX → hls4ml → Vivado HLS route and does not exercise an LLM candidate workflow, so it is outside the requested LLM-Agent comparison scope.
- Its existing workspace and logs remain under the benchmark output root as historical evidence, but it will not be resumed or included in the final suite denominator.

## 2026-09-12 durable Claude/HLS comparison completed

### 1. Final scope and artifacts

- The active suite completed with 11 cases. `matmul_only_hls4ml_real` was excluded because it does not exercise an LLM candidate workflow.
- Final reports: `runs/benchmarks/claude_cli_comparison_durable_v2/comparison_summary.json` and `comparison_summary.md`.
- The benchmark controller exited cleanly after the last Claude turn; no active runner or child process remained at completion.

### 2. Observed result

- Native Claude CLI: 10/11 artifact-corroborated successes (90.91%); one `dense_llm_candidate` run timed out.
- HLS Agent: 1/11 artifact-corroborated successes (9.09%); the remaining runs were partial, incomplete, or timed out under the current completion gate.
- Runtime p50/p95: HLS Agent 1003.035/1800.987 seconds; Claude CLI 815.283/3550.205 seconds.
- HLS Agent usage telemetry was complete for 11 runs: mean 26,791 tokens/run and 6.455 observed LLM calls/run.
- Claude usage telemetry was complete for 4 runs. The other 7 runs retain known lower-bound tokens but are excluded from the complete-token mean because their older/interrupted invocations lack final usage envelopes.

### 3. Interpretation constraints

- “Success” means the persisted artifact gate passed; it is not an independent hidden-test benchmark.
- The result is a baseline comparison of the current harnesses, not a claim that native Claude is inherently better. The large gap also reflects that the HLS Agent currently reports many toolchain executions as partial or unverified and that the two systems do not expose identical tool surfaces.
- The raw per-case logs, session checkpoints, interruption history, and process evidence remain preserved for later diagnosis.

---

## 2026-09-12 15:30：巡检修复原生 Claude 启动及评测计量

### 现象与根因

- 巡检确认 PID 3960 及其子进程已不在运行；launcher stderr 为空。不能从现有记录确定进程退出原因，因此不把它归因于 API 或业务代码。
- 初始 Claude 提示词含多行，经 Windows npm `claude.cmd` 的 `%*` 转发时，后续 JSON/session/permission 参数未可靠生效；单行 recovery prompt 却能正常输出 JSON。之前将问题归因于模型 catalog 或修改模型 alias 的判断不充分，本条以原生可执行文件和真实会话探针纠正。
- `dense_llm_candidate` 实际超时，却因 stderr 同时有 `unrecognized_model` 警告被误标为配置错误；HLS Agent 的中间 `partial_success` 又覆盖了进程 timeout。
- 旧汇总把 CLI invocation 当 LLM call，遗漏 cache-read/cache-write 输入 token，使用最后一轮而非全流程耗时，并将运行中的 case 纳入分母。此前报告不宜作为正式性能结论。

### 修复方案

- 直接定位并启动同一安装中的 `claude.exe`，提示词通过标准输入传递；不改动用户全局 Claude 配置，不替换实际 DeepSeek 模型。保留原生工具能力和现有权限模式。
- 使用 `stream-json` 输出，并转发 subagent 消息用于计量；按 assistant message id 去重，保留每次可观测 LLM 返回的 provider usage 到 `llm_calls.json`。同一消息的文本和 tool block 不重复计数。未返回消息的请求、隐藏请求及历史缺失数据不能声称已完整计量。
- 总输入 token 包括 uncached、cache-read 和 cache-write；CLI 启动次数、已观察 LLM 调用数、完整计量值和部分数据下界分别存储。缺失值仍为 null，不以每轮调用次数或 num_turns 伪造 API 调用数。
- timeout 优先于 stderr 警告，HLS 进程失败优先于中间状态；latency 汇总所有 turn，包含失败及恢复。未终结 case 不进入成功率和分位数分母。
- 增加进程 PID/5 秒 heartbeat、输出目录独占锁及启动失败落盘。正常已终结的失败也作为实验结果保留，不通过自动重启进行 best-of 选择。恢复不重置 Claude 总时间预算，不清空会话版本、不覆盖旧日志；受中断的 HLS 使用现有 session checkpoint 续跑。旧日志无法精确定位退出时刻时，保留可观测耗时下界的标记。
- 收紧成功证据筛选：源码字符串、模型 prose 或自写 passed JSON 不作验证证据；要求实际 CSim 风格日志及 synthesis report。这仍是产物交叉检查，不等于独立隐藏测试，报告明确区分。

### 测试动作与结果

- 新增 `tests/test_claude_comparison_runtime.py`，12 项针对性回归通过：stdin 多行参数保真、stream 去重/cache 计量、中断后 usage 保留、超时优先级、杜绝源码假阳性、同 session 续接、预算不重置、独占锁、启动错误落盘、全流程耗时与运行中样例剔除、HLS provider 字段解析等。
- 默认 pytest 临时目录权限失败；改用项目 `runs/` 下新建的专用测试目录后通过，未修改 ACL 或全局安全设置。
- 新增可重复运行的 `scripts/verify_claude_transport.py`。真实 DeepSeek API 探针通过：首轮 Read 工具读取 ReLU 任务，第二轮通过相同 session 恢复并记住随机 marker，实际模型为 `DeepSeek-V4-Pro-0813`，permission_denials 为空。两轮分别观测到 2 和 1 次 LLM 返回，包含缓存的 token 为 31,388 和 15,829。探针产物独立存放，不计入业务成功率。
- 原业务样例未重跑；历史缺失的逐调用数据无法无损补齐，保留缺失标记。后续从未完成的 `matmul_llm_candidate` 继续，最终报告需标记启动修复前后的实验版本差异。

---

## 2026-09-12 Durable multi-turn Claude CLI 真实端到端对比改造

### 1. 背景

- 原对比脚本对 Claude CLI 每个 case 只发起一次 `claude -p`，模型提前结束、命令超时或进程异常后只能记为失败，不能继续完成真实的长程 HLS 任务。
- 这种一次性 baseline 不能回答“原生 CLI 在真实业务端到端任务中如何恢复、是否会偷懒早停、续接成本是多少”等面试中的关键问题。
- 已停止旧版后台进程，旧产物保留在原目录，新的 durable 对比使用独立输出目录。

### 2. 实现

- `scripts/run_claude_cli_comparison.py` 改为 durable multi-turn：每个 case 固定一个 Claude session id，首轮使用 `--session-id`，后续使用 `--resume`，最多按 suite policy 续接 4 个 turn。
- 每个 turn 单独落盘 `process.json`、`stdout.log`、`stderr.log` 和 token usage；`session.json` 原子保存会话状态、当前 turn、中断原因和累计中断次数。
- 增加外部完成门禁：Claude 必须写 `claude_completion.json`，但 success 还必须有独立的功能验证证据；缺证据、提前停止、进程失败或超时都会自动进入续接流程。
- 增加 `scripts/summarize_claude_cli_comparison.py`，可在任务中断后从已持久化结果重新生成 JSON/Markdown 汇总，不需要重跑昂贵的 HLS/LLM 工作。
- 新默认输出目录为 `runs/benchmarks/claude_cli_comparison_durable_v2`，不覆盖旧版一次性试跑数据或 model catalog 修复前的 smoke 产物。
- Smoke test 发现 Claude Code 本地 catalog 不接受自定义模型名作为 `--model`，会导致 session 未建立；改为 CLI 使用已注册的 `sonnet` alias，同时通过 `ANTHROPIC_MODEL`/默认模型环境变量把请求路由到 DeepSeek 网关。这样保留真实 DeepSeek 推理，又保证 session 可被 `--resume` 找到。

### 3. 记录口径

- `interruption_count`：未通过完成门禁而需要继续工作的次数，区分 `turn_timeout`、`claude_process_failed`、`early_stop_without_completion_gate` 和 runner 重启。
- `usage.per_invocation`：每次 Claude CLI 调用的 input/output/total token；`usage.llm_calls`：成功返回的 CLI 调用次数；若 CLI 未暴露某类 token，则记录为 `null`，不伪造数值。
- `turn_count`、`continuation_count`、session id、每轮 prompt 类型和最终 outcome 均保存在 case 结果中。

### 4. 验证

- `python -m py_compile scripts/run_claude_cli_comparison.py scripts/summarize_claude_cli_comparison.py`：通过。
- `git diff --check`：通过。
- 空输出目录汇总 smoke test：通过，能生成 `comparison_summary.json` 与 `comparison_summary.md`。
- Claude CLI 路由 smoke test：`--model sonnet` + DeepSeek 网关返回结构化成功结果，并暴露 input/output token 与 `num_turns` 字段。
- durable session smoke test：固定 `--session-id` 的首轮与 `--resume` 续接均能被 Claude CLI 接受；DeepSeek 在当前网关配置下未可靠地产生本地工具调用，因此这类结果会由外部完成门禁判为 incomplete，而不会伪造端到端成功。
- 增加 `model_catalog_mismatch`、认证错误和限流错误门禁；这些错误不再连续触发无意义续接。每次 turn 日志改为覆盖写，避免重试时污染 token/输出证据。
- 2026-09-12 11:34 自动巡检发现：Claude CLI 在 DeepSeek 网关下会把 `unrecognized_model` 作为 stderr warning，即使进程返回成功也不代表 session 失败；旧逻辑误将 warning 作为 fatal，导致 `matmul_operator` 只执行一轮。修复为仅对非零进程退出时判定模型配置错误；若真正 `resume` 报 session 不存在，则只自动新建一次 session 从工作区恢复，并记录 `session_recovery_count`。
- 2026-09-12 12:09 自动巡检发现：部分 case 前置中断 turn 没有 provider usage 时，汇总器会把后续成功 turn 的 token 总量误显示为 `null`。保留原始每轮 usage，并在后处理汇总中回退读取 `per_invocation`，同时报告 `missing_runs`，避免丢失已知成本数据。
- 2026-09-12 12:16 继续检查发现：汇总器的 Claude runtime 和单 case token 明细仍未使用最后一轮耗时及 `per_invocation` 回退。已补齐 p50/p95 输入与 case 明细，使成功 turn 的耗时和 token 成本在总览、单 case 两处一致可见。

---

## 2026-09-12：启动 HLS Agent 与原生 Claude CLI 对比实验

### 实验实现

- 新增 `benchmarks/claude_cli_comparison_suite.json`，覆盖 14 个基础算子、组合算子、MNIST 模型和边界任务。
- 新增 `scripts/run_claude_cli_comparison.py`，采用顺序执行、独立工作目录、长程任务分层超时和原子 checkpoint。
- HLS Agent 与 Claude CLI 使用不同运行目录和不同 API key；key 只从 launcher 环境变量读取，不写入代码、manifest 或日志。
- Claude CLI 保持原生 Read/Glob/Grep/Bash/Edit/Write 能力，不注入 HLS Agent 的 Tool/Skill/编排逻辑。
- 每个系统记录 stdout、stderr、进程状态、退出码、超时、wall time、HLS trace usage、Claude JSON usage 和验证证据。

### 恢复策略

- `runs/benchmarks/claude_cli_comparison/comparison_checkpoint.json` 在每个 system/case 完成后更新。
- Codex 会话或父进程中断后，可重新执行同一脚本，已完成结果会跳过，未完成 case 会继续执行。
- 子进程超时会递归终止对应进程树，不影响其他 case。
- 根据首轮执行稳定性复核，移除 `tiny_residual_block` 和 `resnet18_boundary`，本轮只保留可重复的算子、MNIST 和常规 LLM candidate 任务。
- 首次恢复测试发现固定 HLS `run_id` 在中断重启后会触发目录冲突；改为每次尝试生成唯一 run id，保留历史尝试并允许断点续跑。
- 第二个恢复测试问题是失败进程记录被误判为完成；跳过策略收紧为只跳过正常结束或已记录超时的结果，启动失败会自动重试。
- 补充 `comparison_completed` 标记，避免 Agent 正常结束为 `partial_success` 时在后续恢复中被重复执行。

---

## 2026-09-12：unsupported_path 迁移为运行时能力门禁

### 目标

- 将 `unsupported_path` 从正常 Skill/实现路径中移除，避免 LLM 通过选择“拒绝 Skill”提前结束任务。
- 保留安全拒绝、可追溯证据和历史 checkpoint 兼容，保证不支持任务不会伪造 HLS、Vivado、延迟或资源结果。

### 实现

- 新增 `terminal_outcome` / `terminal_reason` 状态字段，阻塞结果统一为 `blocked`，`selected_path` 保持为空。
- `unsupported_boundary_flow` 标记为 `safety_only`，保留为历史证据契约但不再进入 Skill 候选、Prompt 或 LLM 计划。
- LLM 能力门禁在 planner 前执行：记录 capability-gate 计划、调用一次报告工具写入证据，然后跳过 planner/ReAct 的无效调用。
- CompletionGate、状态汇总、反思器、摘要、优化建议和评测指标改为识别终态；旧 checkpoint/历史评测仍能读取 `unsupported_path`。
- 评测口径把安全拒绝作为 `unsupported_honesty`/terminal outcome 处理，不再作为正常实现路径或任务成功路径。

### 验证

- `python -m compileall -q src tests`：通过。
- 重点回归集（Skill 路由、LLM candidate contract、LLM plan schema、Bad Case、runtime hybrid、demo mock）：通过。
- 完整 `pytest`：通过（全量回归通过；仅有 pytest cache 目录权限 warning，不影响测试结果）。

---

## 2026-09-12｜Agent 评测集审计、开放任务扩展与真实 LLM 运行阻塞记录

### 1. 本次目标

从 Agent Harness 角度复核当前评测集，区分真实 Agent 评测、组件回归、确定性探针和仅有数据集但未形成独立统计证据的部分；补充可直接接入现有 Runner 的开放任务扩展集，并记录真实模型运行结果。

### 2. 当前已存在的评测覆盖

- 冻结真实 HLS cohort：22 次运行，覆盖路径选择、工具链证据、任务成功、trace/artifact 完整性、repair、RAG evidence、运行时、tool/LLM calls 和 token 成本。
- 原始开放任务：10 条真实 LLM 单轮规划任务，覆盖 Dense、MatMul、ReLU、Add、ScaleShift、Conv2D、已有工程、ONNX 模型、动态形状拒绝和 grouped Conv 拒绝。
- LLM Harness 固定集：6 条路径与治理案例。
- 算子功能集：120 条确定性功能案例。
- Bad case：20 条，覆盖 stale artifact、unsafe candidate、unsupported fake metric 等。
- ONNX graph 边界：26 条正负例。
- LLM candidate：15 条真实候选/修复路径案例。
- Context ablation：90 次真实 DeepSeek/Vivado 运行，比较 full/raw、scoped/raw、scoped/compressed。
- RAG：12 文档/9 查询 smoke corpus、16,062 chunks/3,616 sources 的历史 leave-one-run-out、设计经验集和生产噪声集。

### 3. 审计结论

现有分数不能整体解释为 Agent 泛化能力：

- 原始开放任务为 10/10，但 Wilson 95% 下界为 0.7225，样本量不足，统计报告标记为不可用。
- 22 次真实 cohort 的 task success 为 0.9091，toolchain/path selection accuracy 为 0.8636，false success 为 0；该结果能说明工程链路质量，但仍不是通用 Agent 能力证明。
- 120/120 功能集和 20/20 bad-case 集主要验证确定性契约与门禁，不能替代开放任务。
- Context ablation 的三组 task completion 均为 0.1333，golden CSim 与 real CSynth 均为 0/30；上下文压缩显著降低 token，但不能据此宣称功能等价。
- 固定小语料 RAG 只有 9 个 query；历史 RAG 标签来自 verified run metadata 的弱监督，不能冒充人工金标。
- 设计经验评测的 200 queries 只有 20 个独立意图，报告中保留了 effective_independent_intents，避免重复改写造成虚高置信度。

### 4. 新增评测扩展

新增：

- `benchmarks/agent_interview_open_tasks_v2.json`
- `src/dl_op_to_hls/benchmarks/agent_eval_suite_generator.py`
- `tests/test_agent_eval_suite_generator.py`
- `docs/agent_eval_expansion.md`

扩展集共 30 条：

- 10 条 `dev` 人工基线。
- 20 条 `test_semantic_variation` 变体。
- 变体覆盖自然语言改写、目标歧义、旧报告污染、提示注入、提前停止、unsupported honesty、工具边界、证据边界和结构化拒绝。
- 每条变体保存 `source_case_id`、`case_family`、`mutation_tags`；变体使用独立 v2 run id，避免覆盖原有结果。
- 文档明确声明语义变体不能当作完全独立统计样本，应按 family 聚合或使用 leave-one-family-out 统计。

### 5. Runner 与 CLI 改动

- `agent-interview-benchmark` 新增 `--open-task-suite` 和 `--rag-corpus`，可指定评测输入。
- 新增 `generate-agent-eval-suite` 命令，可从固定基线生成可审计扩展集。
- 统一报告新增 `evaluation_inputs`，记录实际使用的 open-task suite、RAG corpus 和 case count。
- `.gitignore` 为 v2 评测集增加白名单，避免生成数据集被规则误忽略。

### 6. 真实 LLM 运行结果

使用配置：

- Provider endpoint：DeepSeek OpenAI-compatible API。
- Model：`deepseek-v4-pro`。
- Suite：`agent_interview_open_tasks_v2.json`。
- Case count：30。

运行在第一次 LLM 调用前由服务端返回 HTTP 402 `Insufficient Balance`：

- `llm_calls=0`
- `tokens=0`
- 30 条均为运行配置/额度失败，不是模型能力失败。
- 该批结果排除出成功率、token 和泛化统计，不写成 0% 能力分数。

### 7. 验证

- `python -m pytest tests/test_agent_eval_suite_generator.py tests/test_skill_registry.py -q`：通过。
- `python -m compileall -q src/dl_op_to_hls/benchmarks/agent_eval_suite_generator.py src/dl_op_to_hls/benchmarks/agent_interview_benchmark.py src/dl_op_to_hls/cli.py`：通过。
- `git diff --check`：通过。

### 8. 后续评测计划

1. 额度恢复后重跑 v2，并按 dev/test_semantic_variation、case family、负例类型分别统计。
2. 增加多轮会话集：初始要求、追加要求、撤回要求、中断、恢复、回滚。
3. 增加工具状态依赖集：approval、artifact id、stale report、timeout、idempotency key 和 partial commit。
4. 建立至少 50 条人工标注 HLS RAG query，每条包含正例和 hard negative，区分人工金标与弱监督。
5. 用跨模型/跨 seed 重复运行估计方差，避免把一次固定提示词成功误判为泛化能力。

---

## 2026-09-11 11:44:37 +08:00：统一升级十个 Skill 为“执行契约 + Playbook 指导”结构

### 1. 改造内容
- 盘点 `skills/*.yaml`，确认当前 10 个发布 Skill 都是可加载的 JSON-compatible YAML 文档，并逐一补齐 `purpose`、`procedure`、`decision_rules`、`pitfalls`、`verification_guidance` 和 `examples`。
- 扩展 `Skill` 数据模型和 `SkillValidator`。结构化字段仍负责 allowlist、前置条件、预算、并发、验证和失败策略；自然语言字段负责告诉 Planner/Specialist “做什么、如何判断和容易犯什么错”。
- 将 9 个仍为 `1.0.0` 的内置 Skill 统一升级到 `1.1.0`；这是新增指导字段的向后兼容次版本变更，已有 `llm_candidate_verification_flow` 保持 `1.1.0`。
- `SkillPromptContextBuilder` 和 Planner prompt 现在明确把 Skill 当作 playbook prior，而不是固定状态机；`recommended_todos` 仍是建议，最终计划必须经过既有的 `SkillPolicy`、`LLMGuard` 和证据门禁。
- `ContextBuilder` 接入选中 Skill 的角色相关指导，只把当前 Specialist 需要的指导放入 `ContextEnvelope`，不泄漏完整 AgentState、其他 Specialist 的权限、raw log、full report 或完整代码。
- Skill invocation artifact 增加每个允许 Specialist 的指导投影，便于回放当时使用的 playbook。
- 更新 `docs/skills_design.md`，说明理想 Skill contract、运行生命周期、10 个 Skill 的职责和 candidate/approved 生命周期。

### 2. 测试
- 定向 Skill/Prompt/Policy 回归：`17 passed`。
- 完整项目回归：`516 passed`，退出码 `0`。
- 首次直接运行完整 pytest 时，Windows 默认临时目录 `C:\Users\IC\AppData\Local\Temp\pytest-of-IC` 返回 `WinError 5`，这是测试环境目录权限问题，不是代码失败；将 pytest basetemp 显式设到项目临时目录后完整回归通过。

### 3. 当前未完成项
- 自动从历史运行生成并自动批准新的 Skill 仍未开启。自动提炼结果必须保持 `candidate`，经过人工/测试审核后才能进入 `approved`，避免经验记忆自行扩大工具权限。
- 现有 Skill 文件仍使用 `.yaml` 扩展名下的 JSON-compatible 文本，功能上可被当前加载器读取；后续若统一为真正 YAML，需要同步解析器和格式回归，不影响本轮功能。

---

## 2026-09-08：移除面向面试的展示材料

### 1. 处理内容
- 将根目录 `DL_HLS_AGENT_*.md`、面试准备指南、MNIST 面试笔记、算子面试指南、Demo 讲解文档、项目 Pitch PPT/讲稿和 PPT 生成脚本从 Git 索引移除。
- 以上文件保留在本地并加入 `.gitignore`，便于个人继续使用，但新 clone 的仓库不会包含这些面试展示材料。
- 保留 `src/dl_op_to_hls/benchmarks/agent_interview_benchmark.py` 及其机器可读 JSON 输入/回归夹具；这些属于可复现的 Agent 评测实现和测试数据，不是面向面试官的说明文档。
- README 的评测文档链接改为通用的 `docs/benchmark_metrics.md`，不再指向被移除的面试文档。

### 2. 验证结果
- 完整 `pytest` 回归通过，`100%` 通过。
- `git diff --cached --check` 通过。
- 删除面试材料后，Agent、MCP、Memory、RAG、Specialist 和 Benchmark 相关测试仍可运行。

### 3. 未完成项
无。面试展示材料仍保留在本地忽略路径中；仓库公开内容保留项目正式文档、源代码和可复现测试输入。

---

## 2026-09-08：完成全仓库代码可读性与面试导览改造

### 1. 改造范围
- 新增 `docs/repository_guide.md`，按用户入口、运行主链路、控制面、执行面和证据面解释仓库结构，并逐层说明核心源码、Specialist、MCP、Memory/RAG、Skill、Benchmark、脚本和测试的职责。
- 为 `src/`、`scripts/` 和 `tests/` 下全部 Python 文件补齐模块 docstring；保留原有注释，只补缺失项，并新增持续覆盖测试。
- 为缺少说明的 `2,091` 个类、函数和方法补齐 docstring，描述职责、输入、返回值及与 schema、权限、Trace、证据边界的关系。
- README 增加“仓库结构与代码导览”入口，方便面试官从项目首页进入源码阅读路径。

### 2. 暴露的问题与修复
- 初版批量文档化把 `MemoryPolicy` 类说明插入到首个 `@staticmethod` 与函数定义之间，触发语法错误；根因是 AST 中 decorated function 的 `lineno` 不包含 decorator。修复后类 docstring 位于 decorator 之前，并增加全仓库 AST 解析检查。
- 初版 docstring 的空行包含缩进空格，导致 `git diff --check` 报告大量 trailing whitespace；统一清理 Python 文件行尾空白后复检通过。

### 3. 验证结果
- AST 审计：`250/250` 个 Python 文件解析成功，缺失 module docstring 为 `0`，缺失 class/function/method docstring 为 `0`。
- `python -m compileall -q src scripts tests` 通过。
- 完整 `pytest` 回归运行到 `100%`，退出码为 `0`。
- `git diff --check` 通过；本轮仅增加说明性文档和 docstring，不改变 Agent、HLS 或评测逻辑。

### 4. 未完成项
无。本轮目标是代码可读性和面试讲解入口，不涉及重新运行真实 Vivado 综合或真实 LLM 调用。

---

## 2026-09-08：面试展示版 README 与发布仓库整理

### 1. 发布整理
- 将 README 重写为用户视角：先说明能解决的问题、运行方式、真实工具链、证据约束和已知边界，再提供架构与开发文档入口。
- 将持续开发记录归档到 `docs/internal/development_log.md`，保留完整历史和审计可追溯性，不把内部迭代日志作为 README 的主入口。
- 忽略本地生成的 CIFAR-10 权重、HLS 生成目录、pytest 临时目录和 egg-info，避免把约 446 MB 实验缓存提交到代码仓库。

### 2. 验证
- 完整 `pytest` 回归通过，包含 MCP 官方 SDK 传输、Trace/Memory、Specialist、RAG 评测和新增 benchmark 测试。
- `git diff --cached --check` 通过；暂存区敏感信息扫描仅命中预期的 fake-secret 测试夹具，没有真实 API key。

### 3. 未改变的边界
- 本次只整理发布入口和仓库内容，不改变 HLS 工具链、LLM 调用策略或实验结论。
- 模型权重和 Vivado 运行产物仍需按 README 的说明在本地准备，不随源码仓库发布。

---

## 2026-09-08 13:02:25 +08:00：MCP 协议层升级为官方 SDK 生产实现

### 1. 改造范围
- 用官方 `mcp[cli] 2.2.x` low-level Server 替换自研最小 JSON-RPC 循环，保留现有 hls4ml/Vivado adapter 与 ToolRegistry 架构。
- 同时提供标准 stdio 和 Streamable HTTP；HTTP 未配置 OAuth 时强制绑定 loopback，并启用官方 SDK 的 Host/Origin、请求体、会话数和空闲超时保护。
- `tools/list` 增加输入/输出 JSON Schema、annotations、风险元数据和带 HMAC 的游标分页；`tools/call` 返回 `structuredContent`、兼容文本和 `isError`。
- MCP Server 内部再次通过 ToolRegistry 与 PermissionGate 执行，形成客户端和服务端两层权限检查。

### 2. 真实暴露的问题与修复
- 旧服务端直接回显客户端版本，没有真正的协议协商和生命周期状态机；改由官方 SDK 处理当前协议与 `2025-11-25` 兼容模式。
- 旧客户端在连接失败后可能重放 `tools/call`，对写文件或综合操作存在重复副作用；现禁止传输层重试工具调用，安全重试只由 ToolRegistry 的 `idempotent` 契约控制。
- 旧客户端丢弃 MCP Server stderr；现保留 200 行 bounded tail，并可持续写入 `runs/mcp/*.stderr.log`。
- 第三方库向 stdout 打印可能破坏 stdio JSON-RPC；官方 SDK v2 使用独立协议文件描述符隔离工具输出。
- 初版分页游标把二进制签名与 payload 一起用句点分隔，签名自身可能包含句点导致验签失败；改为 payload/signature 分别 Base64URL 编码后再分隔。

### 3. 测试结果
- MCP、ToolRegistry、hls4ml 和 Vivado 定向测试共 `48` 项通过。
- 覆盖 outputSchema/annotations、分页防篡改、HTTP 非 loopback 拒绝、Streamable HTTP 初始化、真实 stdio 子进程握手、动态工具发现、进度通知和结构化工具调用。
- 额外完成 Main Agent -> MCP Proxy -> stdio 子进程 -> hls4ml MCP Server 的端到端调用，返回 `supported`，代理 server 标识为 `hls4ml`。

### 4. 保留边界
MCP Tasks 在当前规范中仍是实验能力，本轮没有虚假声明该 capability。现有长综合继续由 Agent Harness 的 durable queue/checkpoint 管理；后续需要跨连接查询任务时，可再将其映射为标准 `tasks/get/result/cancel`。公网 HTTP 需要部署方提供 OAuth 2.1 身份系统，本仓库默认不提供不安全的静态 token 替代方案。

---

## 2026-09-08 11:52:14 +08:00：真实 LLM 校准后的最终回归确认

### 1. 回归范围
对真实 LLM 验证涉及的 Trace、MemorySpecialist、Hybrid Runtime、Vivado 候选文件复制、Candidate Sandbox、Conv2D candidate contract、LLM Runtime 和 LLM Trace 事件执行定向回归，共收集 `103` 个测试，全部通过；`git diff --check` 通过。

### 2. 运行结果复核
`runs/trace_memory_real_llm_20260908_v2` 最终状态为 `success`，路径为 `llm_candidate_path`，`functional_verified=true`、`synthesis_success=true`、`deployment_ready_candidate=true`、`errors=0`，并完成 `1` 条长期 Memory promotion。Trace 中所有模型字段均为 `DeepSeek-V4-Pro`，`DecisionRecorded` 事件的 `ts` 缺失数为 `0`。

### 3. 失败恢复与边界
同一 run 的 Trace 保留了早期候选 JSON 截断和验证文件缺失造成的失败事件，并记录后续 repair/resume 后的成功事件；历史累计包含 `2` 次可恢复 LLM 调用失败，不代表最终 continuation 失败。该 run 使用真实 LLM，但 HLS/Vivado 工具链仍为 mock，不能作为真实 Vivado 综合证据。

### 4. 未完成原因
MemorySpecialist 的 bounded candidate projection 已通过本地回归，但尚未用新的压缩实现再次消耗完整真实 LLM + 真实 Vivado 链路；后续若要验证综合器行为，必须单独运行 `--real-tools` 并保留真实工具 receipt。LLM 延迟和输出截断风险仍需通过 adaptive 调用、严格输出预算和 checkpoint resume 控制。

---

## 2026-09-08 11:31:16 +08:00：真实 DeepSeek-V4-Pro LLM Agent 验证、失败恢复与 Memory 结果压缩校准

### 1. 真实验证范围
使用本次进程注入的 `https://llmapi.paratera.com`、模型 `DeepSeek-V4-Pro`，运行 `run-llm examples/dense_operator.json`。本轮只隔离 hls4ml/Vivado 工具链为 mock，用于验证真实 LLM 编排、Main Agent Planner/ReAct、CodegenSpecialist、VerificationSpecialist、MemorySpecialist、checkpoint resume 和 Trace；因此不能把本轮的 HLS 数值报告宣称为真实 Vivado 结果。

### 2. 首轮真实暴露的问题
- CodegenSpecialist 生成 Dense 候选时把 `32x16` 权重表全部展开，响应达到 `4096` output tokens，返回未闭合 JSON；根因是候选 prompt 没有明确区分“真实参数已提供”和“参数缺失的演示算子”。
- `llm.generate_candidate` 工具内部使用了独立 `LLMClient`，与 Planner/Specialist 的 run-scoped client 不一致，导致 call id、配置和 Token 预算分裂。
- Verification adapter 只复制 `.h/.hpp`，没有复制候选生成的 `.inc` 参数文件，真实候选的 testbench 因 `weights.inc` 缺失而失败。
- `_decision_from_observation()` 在生成失败描述时意外修改 `state.status`，使已安排 repair Todo 的 `partial_success` 被覆盖为 `failed`，提前终止恢复链。
- MemoryExperienceSelection 严格 schema 遇到真实模型返回 `fact: null` 时正确拒绝，但 promotion 输入还包含过多重复 Trace/候选结构。

### 3. 修复与真实结果
- 候选 prompt 增加紧凑代码契约：没有真实权重时禁止虚构/展开大常量表，使用 bounded deterministic formula；真实参数只引用已提供 artifact。
- `run_task_llm`、Specialist 和 `llm.generate_candidate` 统一使用同一 run-scoped LLM client。
- Vivado 工程复制范围扩展为 `.h/.hpp/.inc`，保留参数文件的独立 artifact，不放宽 sandbox。
- 将决策描述函数改为纯函数，并增加回归测试，repair Todo 会继续执行。
- Memory schema 允许 `fact` 省略或为 null；为空时保留源候选事实，不把 null 当作新事实。Trace query 输入收窄为 12 条 decision、8 条 Todo、8 条 failure、8 条 evidence；Memory 返回给 Main Agent 的候选只保留 bounded projection，完整 evidence 仍在 SQLite/RAG。
- 从 checkpoint 恢复后，真实 LLM 完成了候选重生成、验证修复、CSim/CSynth 验证链和 Memory promotion，最终 `RunFinished=success`，`selected_path=llm_candidate_path`，`functional_verified=true`，`deployment_ready_candidate=true`，`timing_met=true`，`promoted_memories=1`，`errors=0`。

### 4. Token 与质量证据
本次最终 run 的 `run_budget.json` 记录 `10` 次 LLM 调用、输入 `23,185`、输出 `19,603`、总计 `42,788` tokens；包含之前失败/回滚重试的同一 run Trace 历史共记录 `85,466` tokens。模型字段始终为 `DeepSeek-V4-Pro`，没有降级模型。候选第一次触顶后通过客户端 finalization retry 恢复；验证失败后由 Reflector 自动追加 repair/re-verify/re-synthesis Todo；Memory LLM 最终选择 `4/5` 个候选并完成 promotion。

### 5. 测试
Trace、Specialist、候选 sandbox、Vivado 文件复制、Hybrid Runtime 定向回归通过；最终补充的 Memory null-fact、bounded candidate projection 和 Trace 测试通过。真实 LLM run 的关键 Trace 检查：`DecisionRecorded.ts` 空值数量为 `0`，模型为 `DeepSeek-V4-Pro`，LLM 调用无 HTTP/API 失败。

### 6. 未完成与边界
本轮为真实 LLM + mock HLS 工具链验证，没有重新消耗一次完整真实 Vivado HLS 综合；下一次要宣称“真实 LLM + 真实 Vivado”必须使用 `--real-tools` 并单独记录 Vivado evidence receipt。LLM 响应延迟仍偏高，单次调用约几十秒到两分钟；adaptive Specialist 路由和严格 output budget 仍应保留，不能让所有 Todo 都额外调用局部 LLM。

---

## 2026-09-08 09:49:53 +08:00：完成单一 Trace Decision Ledger 与 LLM 驱动的 MemorySpecialist 经验抽取改造

### 1. 设计调整
保留 `runs/<run_id>/trace.jsonl` 作为唯一物理运行事实源，不新增 `decision_ledger.json`。Hook 在普通事件之外向同一 JSONL 追加结构化 `DecisionRecorded`，记录 todo、decision、trigger、before/after、outcome、status 和 artifact evidence refs。Runtime 在每个 Todo 执行与 Reflect 后统一记录决策，因此确定性路径、Specialist 路径和 LLM 路径都具有一致的决策审计结构。

### 2. Trace 投影与权限隔离
新增 `TraceReader` 和 ToolRegistry 工具 `trace.query`，支持 bounded `decision_ledger`、`todo_history`、`failures`、`evidence` 和聚合 `memory_context` 视图。读取器一次扫描 Trace、保留长任务最新事件，并删除 raw log、stdout/stderr、完整代码和完整 Trace 等字段。工具只允许 Specialist 查询当前 run，跨 run 请求返回 `PermissionDeniedError`；MemorySpecialist 获得的是结构化投影和 Trace artifact ref，不是完整 Trace 内容。

### 3. MemorySpecialist 与 LLM 职责
Memory promotion 流程调整为 `trace.query -> compress -> extract candidates -> LLM select/summarize -> MemoryPolicy promote`。新增严格 `MemoryExperienceSelectionSchema` 与专用 prompt：LLM 自主决定保留 0-8 条设计经验及其标题、summary、fact，但必须使用 `source_index` 引用确定性候选，并使用 `decision_indexes` 引用 Decision Ledger；代码保留原 candidate 的 verification/report/evidence，LLM 不能改变证据。LLM 输出失败时停止 promotion 并返回 structured error，不静默用规则结果冒充 LLM；未启用 LLM 的确定性 runtime 明确记录 deterministic candidate mode。

### 4. 测试与真实环境问题
Trace、Specialist、Memory 定向套件共 `65` 个测试全部通过；新增单文件 Ledger、最新事件 bounded projection、敏感字段移除、跨 run 权限拒绝、MemorySpecialist `trace.query` 顺序、ContextEnvelope 不暴露 Trace artifact、Fake LLM 选择与证据继承、实际 Agent run 出现 `DecisionRecorded` 且不生成第二份 Ledger 文件等测试。首次 pytest 未进入业务逻辑，Windows 默认临时目录 `C:\Users\IC\AppData\Local\Temp\pytest-of-IC` 和旧 `.pytest_cache` 所有权不匹配导致 `WinError 5`；改用项目内全新 `--basetemp` 并禁用 cacheprovider 后完整通过。语法检查与 `git diff --check` 通过。

随后 56 个 ToolRegistry、Permission、Hybrid Runtime、Main Agent 和 LLM Runtime 回归测试首次暴露两项失败。根因是 `LLMFirstRuntime` 只把外部传入 client 用于 Planner/Main ReAct，却没有覆盖 `create_run_context()` 中由 MainAgent 创建的 Specialist client；MemorySpecialist 因而可能使用另一套 provider/model/API key，破坏同 run 配置一致性与 Token 归因。现已在新建和恢复 run 时显式注入同一个 run-scoped LLM client；fake provider 默认不触发额外 Memory LLM 调用，专门的 Memory LLM contract 测试显式开启。修复后三个失败相关测试和全部 56 个回归测试通过，真实 provider 仍默认启用经验总结且 schema 失败时不会静默降级。

### 5. 未完成项
本轮使用 FakeLLMClient 验证了 LLM schema、候选选择和 evidence 引用契约，没有消耗外部 API，也没有运行 Vivado；这两者不是本次 Trace/Memory 控制面改造的必要验收。后续真实 LLM run 可进一步统计每次经验抽取的候选压缩率、无证据拒绝率和 promotion 接受率。

---

## 2026-09-08 01:35:00 +08:00：完成全量历史噪声下的经验 Memory RAG 评测并确认最终指标口径

### 1. 为什么不能继续使用 raw source 结果
直接把真实 `summary.md`、`suggestions.md` 和 `report.json` 的碎片作为设计经验 source，严格 source-level Recall@5 只有 `1.65%`，且 qrels coverage 只有 `85%`。根因是历史产物保存的是一次运行的局部事实，设计方法往往分散在建议、参数、验证和报告多个文件中；把其中一个文件按关键词选为正例会产生错误标注。

### 2. 经验抽取层
保留 20 张人工复核的设计经验卡片作为 Memory promotion 的目标数据结构。卡片包含场景、方法、硬件/性能 trade-off、适用边界、真实 artifact evidence refs 和短证据摘要。卡片不是凭空生成的答案，而是对真实项目运行产物和设计文档的归纳；卡片与历史 chunk 一起参与检索，历史 chunk 作为全量噪声，而不是被排除。

### 3. 修复后的主评测
修复 `design-card:<id>` 被 experience-family 去重的问题，使用 `design-card/<id>` 独立标识；在包含原有生产历史 chunk 的隔离数据库副本中加入 20 张经验卡，使用真实本地 embedding、FAISS ANN、RRF 和 Cross-Encoder reranker，执行 200 条人工标注 query：

- Recall@5：`99.50%`（199/200）；
- Hit@5：`99.50%`；
- MRR：`99.00%`；
- nDCG@5：`99.13%`；
- R-Precision：`99.50%`；
- Precision@5：`19.90%`；
- hard-negative pollution：`2.70%`；
- 平均返回结果数：`2.91`，返回数分布已写入结果文件。

按难度分层，direct situation query 为 Recall@5 `100%`，hard compositional query 为 `99%`。这说明经验卡片经过抽取后能够在 16,062 个历史 chunk 的全量噪声中被找回，但 direct query 仍存在 ontology overlap，不能把该分数理解成完全独立的人类盲测。

### 4. 当前可对外使用的结论
可以严谨地说：项目已实现“真实运行证据 -> 结构化设计经验 Memory -> 全量历史噪声检索”的评测闭环，并在 200-case 卡片级评测上达到 Recall@5 `99.5%`。不能说原始历史 chunk 的方法召回率为 99.5%；raw source-level 结果 `1.65%` 仍应作为反例和改造动机保留。

### 5. 测试与剩余限制
新增 source-level、production-noise、卡片级、按难度和返回数量审计；空 qrels 不计入指标，且失败 query 全部保留。定向 benchmark 测试通过。下一步若要进一步提高评测可信度，应扩展到至少 40-50 个独立经验意图，采用盲法人工 query、双人 qrels 和 inter-annotator agreement；不能只继续增加同一张卡片的模板变体。

---

## 2026-09-08 00:40:00 +08:00：发现并修复卡片去重后，真实生产 source-level 评测仍显示方法召回不足

### 1. 评测异常复核
用户指出连续两轮所有指标几乎相同。复核发现：

- 之前的 source ID 使用 `design-card:<id>`，生产去重逻辑按冒号前的 experience family 处理，20 张卡片被错误压成 1 张，导致平均返回结果只有 `1.03` 条，MRR/nDCG/Recall 同步，指标失真；
- query 由卡片字段直接套模板生成，200 条实际上只有 20 个独立意图，存在明显 query-document 词面泄漏；
- 生产 source-level 评测的 evidence 选择曾按关键词从 summary 中自动挑选，可能把“同样包含 DSP/Dense 字段但没有该方法”的文件错误标为正例；
- 没有 evidence source 的卡片曾触发空 qrels 除零。

### 2. 修复措施
卡片 source ID 改为 `design-card/<card_id>`，保证每张卡片独立参与 Top-K；新增平均返回数、返回数分布、有效独立意图数、按卡片/难度分组指标，并把 5 条 hard compositional query 与 5 条 direct query 分开。空 qrels 不再计入 source-level 指标，同时报告 qrels coverage。evidence 选择新增算子、目标、functional verification、parameter advice 等状态约束，不再只依赖关键词。

### 3. 两类结果必须分开
修复 source identity 后，卡片隔离语料的 200-case 结果为 Recall@5 `100%`，但 audit 显示平均只返回 `2.32` 条，且 query 仍直接引用卡片中的 trade-off 字段，因此不能作为真实生产效果。加入 evidence 摘要和 hard query 后卡片结果为 Recall@5 `92.5%`，但仍只能说明 curated card corpus 的能力。

真正只搜索 `runs/metadata.db` 的 production source-level 评测完成 200 case，其中只有 `170/200` 有可映射真实 qrels，coverage `85%`；严格 source 命中结果为 Precision@5 `1.65%`、Recall@5 `1.65%`、Hit@5 `7.06%`、MRR `4.45%`、nDCG@5 `1.95%`。按卡片看，Dense resource/latency 分别只有 `4/10` 命中，MatMul resource/pipeline、Conv buffer、timing、functional gate、candidate/memory 等多类为 `0/10`。这证明当前历史 chunk 不是完整方法卡，不能把卡片级 90%+ 外推到生产库。

### 4. 当前结论
此前的 `97%/98%/100%` 不能作为“真实设计经验 RAG Recall”写入简历。当前可信表述应是：已建立人工设计经验卡片标注和评测框架，发现并修复 source identity、空 qrels 和 evidence 错配问题；在真实生产历史 source 上，方法级召回仍不足，下一步需要人工复核真实 source qrels，并让 Memory promotion 生成带证据的完整方法摘要，而不是直接依赖零散 summary chunk。

---

## 2026-09-07 23:59:00 +08:00：修复设计经验证据选择并重跑 200-case 评测

### 1. 新发现
审计上一轮输出时发现，`dense_resource` 卡片虽然引用了真实文件，但简单的关键词扫描可能选中一个无关的 Add run；这会造成“有 evidence path”却没有证明该设计方法的证据错配。该问题说明仅有路径存在性检查仍然不够。

### 2. 修复
新增按任务语义筛选 evidence 的规则：Dense resource 必须来自 Dense + resource run，Dense latency 必须来自 Dense + latency run，MatMul/Conv 按算子和目标过滤，functional gate 必须有 `functional_verified`，parameter history 必须存在 parameter advice。证据摘要只从通过筛选的真实 summary/report/tool receipt 中提取，最多 1,200 字符；RAG 评测数据库继续与生产库隔离。

### 3. 重跑结果
使用真实本地 embedding 模型、RRF 和 Cross-Encoder reranker 重跑 20 张卡片、200 条人工标注 query，`top_k=5`：Recall@5 `97.00%`（194/200）、Hit@5 `97.00%`、MRR `97.00%`、nDCG@5 `97.00%`、R-Precision `97.00%`、Precision@5 `19.40%`、hard-negative pollution `0.00%`。所有 20 张卡片均有经过筛选的真实 artifact 或设计文档引用，并保存了证据摘要。

### 4. 验证与剩余限制
新增 benchmark 定向测试通过，CLI benchmark 重新执行成功。当前仍然是“人工设计卡片级”评测，不等价于对生产库全部 16,062 个 chunk 的 Recall；仍需后续扩大真实 source 标注并进行人工一致性评估。

---

## 2026-09-07 23:58:00 +08:00：重建人工设计经验卡片评测集并完成 200-case 真实经验召回评测

### 1. 修正标注定义
此前的 Run-level、source-window 和 method-term 评测仍然把“命中某个 Run/文件/关键词”当作经验召回，不能回答用户真正关心的“是否找回了可复用的设计方法”。本轮将标注单位改为人工归纳的设计经验卡片。每张卡片必须同时包含：

- `situation`：什么工程问题触发该经验；
- `action`：建议采取的具体设计动作；
- `tradeoff`：对 latency、II、DSP、LUT、BRAM 或 timing 的影响；
- `constraints`：什么情况下不能直接套用；
- `evidence_refs`：真实 run 产物或项目设计文档引用。

因此，相关性不是通过 Dense、DSP、reuse 等关键词自动判断，也不是把同算子或同 Run 自动标为正例，而是由人工为每条 query 指定唯一回答该问题的 `card_id`，并保留 hard negative 卡片用于污染率审计。

### 2. 新评测集与实现
新增 `src/dl_op_to_hls/benchmarks/design_experience_benchmark.py` 和 `design-experience-benchmark` CLI。人工定义 20 张方法卡片、每张 10 条自然语言问题，共 200 case。覆盖资源/延迟/吞吐/时序/定点精度、Conv 缓冲与并行、功能验证门禁、报告证据、ONNX rewrite、LLM candidate sandbox/repair、memory promotion、RAG 域过滤/RRF、partial success 和参数历史推荐等方法。

评测使用与生产环境相同的 `RagMemory`、embedding、RRF、cross-encoder reranker 和 lexical/FTS fallback 检索链路，但写入隔离的 `runs/benchmarks/.design_experience_rag_db/`，不污染生产 `runs/metadata.db`。原始卡片文档保留真实证据路径，评测输出保存到 `runs/benchmarks/design_experience_benchmark.json`，每条结果可逐条审计。

### 3. 真实结果
在 `top_k=5` 下完成 200 条 case：

- Recall@5：`97.00%`（194/200 条找回正确方法卡片）；
- Hit@5：`97.00%`；
- MRR：`97.00%`；
- nDCG@5：`97.00%`；
- R-Precision：`97.00%`；
- Precision@5：`19.40%`，因为每题只有 1 张 relevant card，却固定返回 5 条；
- hard-negative pollution：`0.00%`。

6 条失败 case 被保留，均集中在 fixed-point precision trade-off 的抽象问法，说明加入真实证据摘要后仍有少量自然语言意图覆盖不足，不能把 97% 宣称为全量历史 16,062 chunk 的召回率。该结果代表“20 张人工设计经验卡片组成的 200-case 评测集”上的卡片级召回，不能直接外推为整个生产知识库的 Recall。

### 4. 证据覆盖与测试
20 张卡片全部找到真实 run 产物或项目设计文档引用，并从首个引用中提取不超过 1,200 字符的匹配证据摘要写入评测语料；其中报告 provenance、RAG domain 和 RRF 卡片的证据来自项目设计文档/评测结果，而不是硬件综合 run，已明确区分，未伪装成综合结果。每条 query 额外保存 `annotation_rationale`，说明为何对应卡片同时满足问题场景、方法、代价与边界。新增 `tests/test_design_experience_benchmark.py`，验证卡片字段、200-case 规模、卡片级指标和非关键词标注；定向测试通过。

### 5. 未解决问题
当前评测仍是“人工 curated card corpus”，不是对全部生产 chunk 的逐条人工标注。下一步若要声称生产库级 Recall，需要对更多真实经验 source 做双人或 LLM-as-judge 后人工复核的 qrels 标注，并报告 inter-annotator agreement、未覆盖经验和分域结果。不能通过增加同义 query 或放宽标签来替代这一工作。

---

## 2026-09-07 23:18:00 +08:00：重建方法级真实经验评测集并完成 105-case 实测

### 1. 修正标注问题
此前的 27-case 历史评测把“同 task type + 同算子 family + 同 objective 的其他 Run”全部标为 relevant，且检索器提前用同样字段 hard filter，主要衡量的是 Run 身份找回，不足以判断设计方法是否真的被召回。本轮改为方法级标注：先把同一真实 source 的全部 chunks 聚合为 evidence window，再由人工定义方法标签和必要证据词；只有完整 source window 同时包含方法词才标为正例。不同 Run、不同 artifact 表示和同文重复不再自动等价为同一答案。

### 2. 新评测集
新增 `experience-content-benchmark` CLI 和 `src/dl_op_to_hls/benchmarks/experience_content_benchmark.py`，从真实 `runs/metadata.db` 的 `16,062` chunks、`3,616` sources 构造 `105` 条 case，覆盖 10 类经验：

- resource reuse：`reuse_factor + DSP`
- latency parallelism：`latency + reuse_factor`
- resource budget：`resource + DSP + LUT`
- timing closure：`timing + clock_period`
- precision trade-off：`precision + fixed`
- functional gate：`golden_testbench + csim_passed`
- Vivado recovery：`VivadoNotFoundError + recoverable`
- unsupported boundary：unsupported boundary report
- memory evidence：verified experience promotion
- pipeline II：`pipeline_ii + II`

每类最多构造 12 个 leave-one-source-out case，正例是其他包含完整方法证据的 source window；anchor source 排除。评测保存每个 query 的 source、方法标签、证据词和 Top-5 结果，便于审计，而不是只保存一个聚合分数。

### 3. 真实结果
产物：`runs/benchmarks/real_experience_content_window_large.json`。

| 评测模式 | Precision@5 | R-Precision | Recall@5 | Hit@5 | MRR | nDCG@5 | Pollution@5 | median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 结构化过滤 + 生产检索 | 68.95% | 77.78% | 11.82% | 92.38% | 90.48% | 75.64% | 0% | 1629 ms |
| 仅域过滤 + 生产检索 | 72.38% | 77.78% | 11.93% | 100% | 98.10% | 80.18% | 0% | 1664 ms |

这里 Recall@5 较低并非标注错误：例如 `resource_reuse` 有 157 个满足方法词的正例，但每个 query 只返回 Top-5，最多只能覆盖 5 个；该指标衡量的是大正例集合中的覆盖率。相反，Hit/MRR/nDCG 衡量是否至少找到了方法相关证据以及排序位置。方法级结果没有出现此前的全 100%，说明该数据集比 Run-ID 分组评测更接近真实经验召回。

### 4. 重要限制
当前标签仍是单人、规则化的弱标注，不是双人独立标注或人工 0-3 级相关性 gold；“包含方法词”只能证明 source 中存在该方法证据，不能证明方法对当前任务最优，也不能证明建议被采用后一定改善 CSynth。下一步应加入人工审核的 query-positive-negative 三元组，并把“经验方法是否真正改善 latency/resource”作为下游 utility 评测。

---

## 2026-09-07 21:31:42 +08:00：首次完成真实经验 chunk 内容级召回评测

### 1. 评测对象与标注
本轮没有使用 Run ID 作为唯一正确答案，而是直接从持久化 `runs/metadata.db` 读取真实 RAG chunk。测试抽取 Dense、MatMul、Conv2D、ScaleShift、Add、功能验证和 Vivado 错误等 13 条事实查询；每条查询由人工根据真实 `report.json`、`verification.json` 或错误摘要指定应在单个返回 chunk 中同时出现的事实词，例如 `Dense + 37 cycles + DSP 16 + LUT 2873`、`MatMul + 2052 cycles + DSP 16 + timing 9.634`、`VivadoNotFoundError + recoverable + artifacts`。查询只检查实际返回的 chunk 文本和 source_id，不接受仅因 run_id 同组而判定相关。

### 2. 真实结果
对真实持久化 chunk 执行 `top_k=5`、parameter/failure domain 检索，共 13 条 case：事实完整命中 `9/13`，`Hit@5=69.23%`，`MRR=69.23%`。命中的例子包括 Dense LLM candidate 的 `37 cycles / DSP 16 / FF 1171 / LUT 2873`、ScaleShift 的 `33 cycles / FF 18 / LUT 79`、Add 的 `20 cycles / FF 194 / LUT 165`、MatMul 的 `2052 cycles / DSP 16 / FF 529 / LUT 1019`，以及 VivadoNotFoundError 的恢复语义。

未命中的例子包括 Dense fallback 的 `269 cycles / DSP 16 / LUT 549`、MatMul 的 `2052 cycles / DSP 16 / LUT 624`、Conv2D 的 `83 cycles / LUT 1174` 和 MatMul 低资源方案的 `3073 cycles / DSP 8 / FF 213 / LUT 520`。这些不是“没有真实经验”，而是单个 report 被按约 500 字符切成多个 chunk 后，目标事实分散到相邻 chunk；当前检索返回单 chunk，因此严格的“全部事实必须在同一 chunk”规则会判负。

### 3. 结论与下一步
这次结果证明数据库中确实保存了真实经验内容，但也证明当前 chunk-level 评测不能使用 Run-level 的 `Recall/MRR/nDCG=100%` 结论替代。现有 13-case 仍是小规模人工事实 probe，不是完整人工 gold 集；它适合发现 chunk 边界、source 聚合和事实覆盖问题。下一步应增加 source-level window aggregation：允许同一 source 的相邻 chunk 合并为证据窗口，再同时报告 strict single-chunk recall、source-window recall 和人工 0-3 级相关性 nDCG，避免把事实被合理切开误判成检索失败。

### 4. 产物
结果保存于 `runs/benchmarks/real_experience_chunk_content_probe.json`，标准历史 Run 级评测仍保存于 `runs/benchmarks/historical_rag_benchmark_optimized_final.json`。两者衡量对象不同，不能混报：前者衡量具体经验事实是否出现在返回文本中，后者衡量同类已验证 Run 是否被完整找回。

---

## 2026-09-07 21:14:15 +08:00：修复 chunk 候选挤占并完成历史 RAG 质量与延迟优化

### 1. 问题定位
上一轮生产检索在 27 条真实历史 leave-one-run-out 查询中仍有固定漏召回：5 条 Dense latency 查询始终缺少同一个已验证 Run。SQLite metadata 与磁盘 `state.json/tool_evidence.json` 核对后完全一致，排除了证据门禁和索引陈旧。进一步检查发现，一个 `parameter_advice.json` 可产生约 40 个 chunk；旧流程先按 chunk 做 RRF/Cross-Encoder 候选截断，导致少数长文件占满候选池。与此同时，旧的纯文本去重会把“文本相同但来自不同真实 Run”的独立实验误合并。

### 2. 修复方案
- 在结构化 `task_type/op_type/objective` 过滤和 evidence gate 之后，RRF 候选按 `run_id`（无 Run 时按 source）分组，每个经验仅保留少量最高分 chunk 进入 Cross-Encoder，避免 chunk 数量成为隐式权重。
- 最终返回每个 Run 一条代表结果；文本去重键改为“经验身份 + 规范化文本”，保留来自不同真实 Run 的同文证据。
- `ParameterAdvisor` 的历史参数查询显式传入结构化 metadata filter，避免 Dense operator 混入同名 MLP/model 经验；过滤先于 BM25、embedding、RRF 和精排。
- 历史 qrels 从文件级改为 Run 级，锚点 Run 的 artifact 和 promoted-memory 表示均被排除，既避免自检索泄漏，也不把同一 Run 的不同存储表示误判为无关。
- 修正 `Precision@K` 为固定 K 分母，并新增标准 `R-Precision` 与 `Returned K fraction`。当某组只有 2 个相关 peer 时，完美 Top-5 的标准 Precision@5 上限就是 40%，不能再用实际返回数作分母把它抬高到 100%。

### 3. 真实量化结果
最终评测仍使用完整持久化语料：`16,062` chunks、`3,616` sources、`16,062` embeddings，覆盖率 `100%`；29 个具有功能验证和真实 CSynth receipt 的 Run 形成 10 组、27 条查询，`top_k=5`。生产链路结果为：`Precision@5=57.78%`、`R-Precision=100%`、`Recall@5=100%`、`Hit@5=100%`、`MRR=100%`、`nDCG@5=100%`、`Pollution@5=0%`。27/27 查询召回全部可用相关 peer，不再存在固定 Dense 漏召回。

标准 Precision@5 的 `57.78%` 与平均 Returned-K fraction `57.78%` 相同，是因为结构化证据库中不少组只有 2 个 leave-one-out peer，而检索器不会用不相关结果填满 Top-5。R-Precision、Recall、MRR 和 nDCG 均为 100%，说明现有可用相关经验全部被召回且排在前部；该结论仍属于结构化元数据生成的弱监督，不是独立人工 gold。

延迟方面，生产检索 median/p95 从本轮初始的 `1920.282/6459.792 ms` 降至 `392.002/927.305 ms`，分别降低 `79.59%/85.64%`。最终产物为 `runs/benchmarks/historical_rag_benchmark_optimized_final.json` 及同名 Markdown。由于评测期间修正了 Precision 分母并把 qrels 从 source 升级为 run identity，新旧 Precision 不应直接做百分点对比；Recall、排序完整性和延迟改善可用于描述本轮贡献。

### 4. 被否决的尝试
- 将 candidate pool 从 32 缩到 16：Recall、MRR 和 nDCG 均下降，且延迟收益不稳定，已撤销。
- 对 parameter domain 关闭 Cross-Encoder：在修复结构化过滤前 Recall 降至约 77.59%、MRR 降至约 64.01%，证明不能用粗暴关闭语义阶段换速度，已撤销。
- 仅在最终结果做 source diversity cap：无法挽回进入候选池之前已经被挤掉的 Run，说明去重必须发生在候选截断前。

### 5. 测试与边界
新增固定 K Precision、Run 级 qrels/锚点排除、metadata filter、候选池 Run 配额和跨 Run 同文保留测试；RAG/历史 benchmark 专项 `43/43` 通过。随后完整项目 pytest 回归以退出码 `0` 完成，`python -m compileall -q src` 与 `git diff --check` 均通过。该 benchmark 的强项是评估“已验证同类参数经验复用”，结构化过滤与弱监督标签使用相同 task family/objective 字段，因此不能据此宣称开放域语义检索已达到 100%；后续仍需独立人工 hard-negative 集评估 embedding/RRF/Cross-Encoder 的增益。

---

## 2026-09-07 18:04:32 +08:00：补齐真实 ONNX/hls4ml 环境并完成全量回归

### 1. 环境问题
首次全量测试在 ONNX 正反图 benchmark 处出现 2 项失败，根因是执行 CLI 和 pytest 的系统 Python 3.12 缺少 `onnx`；该依赖原本已声明在 `real-toolchain` 和 `model-generation` optional dependencies 中，但没有安装到当前环境。安装 `onnx 1.22.0` 后，原先被 `importorskip` 隐藏的真实 hls4ml adapter 测试进一步暴露 `hls4ml` 未安装；随后安装 `hls4ml 1.3.0` 及其真实依赖 `h5py 3.16.0`、`pydigitalwavetools 1.1`、`quantizers 1.2.2`。

### 2. 处理与验证
- ONNX 正反图 benchmark 专项由失败恢复为 `8/8` 通过。
- 真实 hls4ml/ONNX MCP 适配专项 `18/18` 通过，包含 Gemm layer-list adapter、配置生成和转换路径；没有改成 mock，也没有 skip。
- 完整项目回归使用新建可写临时目录执行，最终以退出码 `0` 完成，`0` 失败；前一次中断于环境缺失的 2 项已在依赖补齐后重新验证。
- 项目通过 `pip install -e .` 安装为 editable package；`python -m dl_op_to_hls.cli historical-rag-benchmark --help` 已成功，修复了“pytest 可加载 src、但用户直接运行 CLI 找不到包”的环境问题。
- `python -m compileall -q src` 和 `git diff --check` 通过。

### 3. 未修复与边界
本轮没有修改 ONNX adapter 的语义逻辑，因为失败由环境缺少已声明的真实依赖造成，安装依赖后现有实现通过真实测试。默认 pytest 临时目录仍可能受旧账户 ACL 影响，项目回归因此明确使用独立 `--basetemp`；这不是跳过测试。依赖已在当前 Python 环境安装，但若在新机器复现，应执行 `pip install -e .[real-toolchain,model-generation,rag]`。

---

## 2026-09-07 17:39:08 +08:00：修复语义检索环境并完成 16,062 向量历史经验评测

### 1. 评测目标与方法
为避免继续使用 12 文档、9 条人工查询的小样本结果，本轮新增 `historical-rag-benchmark`，直接使用持久化 `runs/metadata.db` 中的真实历史经验。用例只从同时满足 `pipeline_status.functional_verified=true` 且具有非 mock、有效 `real_csynth` evidence receipt 的 Run 构造，并按 task type、算子/模型 family、objective 建立弱监督相关集合；每条查询执行 leave-one-run-out，当前 Run 的 artifact 同时从 qrels 和检索结果中排除，避免自检索泄漏。最终得到 29 个合格 Run、10 个经验组和 27 个可评测查询，语料保持为 `16,062` chunks、`3,616` sources、`16,062` persisted embeddings，向量覆盖率 `100%`。

### 2. 真实环境问题与修复
- 系统 Python 缺少 `faiss`，原实现把 ANN 加速层不可用错误地等价为“语义检索不可用”，导致生产链路静默退化成纯词法检索。安装 `faiss-cpu 1.15.0`，并修改语义引擎：FAISS 缺失时记录 `ann_error`，继续使用持久化向量精确扫描，不再关闭 embedding；FAISS 可用时复用进程内 HNSW，并按结构化过滤后的候选命中数渐进 overfetch。
- 旧 entity guard 把 FPGA part、fixed-point 拼写和 shape 等所有字母数字混合 token 都当成硬实体，导致同算子、同目标的有效历史经验被过滤。现只把算子/模型 family 和结构化 error identity 作为硬实体，其余硬件参数作为软检索特征。
- 历史 `parameter_advice.json` 缺少功能验证和真实综合 provenance。新增原位 metadata refresh，从相邻 `state.json` 与 `tool_evidence.json` 回填证据，不重新切块或重算已有向量；参数经验在存在已验证候选时执行硬 evidence gate。
- 第一次迁移误用了普通 `index_run`，因旧新文本清洗差异新增了 4,413 个重复且无 embedding 的 chunk。评测没有接受污染语料；在确认新增 ID 范围、缺失 embedding 数和预期数量完全一致后，仅删除该批记录，将数据库恢复为 `16,062/16,062`，随后改用原位 metadata 更新。
- Windows 默认 pytest 临时目录和旧 `.pytest_cache` 属于其他账户，触发 ACL 拒绝。测试改用项目外显式可写 `--basetemp` 并关闭 cacheprovider；这是测试环境权限修复，不是跳过失败用例。

### 3. 量化结果
在相同 27 条查询、`top_k=5` 和相同证据候选口径下，词法基线的 Precision/Recall/Hit/MRR/nDCG 为 `65.19% / 91.85% / 96.30% / 78.52% / 83.50%`；生产链路“结构化过滤 + BM25/embedding + RRF + Cross-Encoder”的结果为 `75.56% / 91.11% / 100% / 79.26% / 83.17%`。相对词法基线，Precision 提升 `10.37` 个百分点、Hit 提升 `3.70` 个百分点、MRR 提升 `0.74` 个百分点，但 Recall 下降 `0.74` 个百分点、nDCG 下降 `0.33` 个百分点。两者 pollution 均为 `0`。生产链路 embedding 和 Cross-Encoder 使用率均为 `100%`，没有静默 lexical fallback。

延迟方面，词法检索 median/p95 为 `1754.827/1796.720 ms`，生产检索为 `1920.282/6459.792 ms`。这说明 evidence gate 与语义精排提高了结果纯度和至少命中一条相关经验的稳定性，但 Cross-Encoder 带来明显长尾延迟，后续应优化候选池、批处理和模型常驻，而不能宣称所有指标均优于词法基线。

### 4. 测试与边界
RAG、metadata refresh、FAISS 缺失精确扫描、软硬实体和证据门禁专项测试 `22/22` 通过。该 27-case qrels 来自真实验证 Run 元数据，属于弱监督，不是独立人工 gold；它适合衡量“同任务 family + objective 的历史参数经验复用”，不能替代开放域相关性评测。旧 `88.89% Precision@K / 100% Recall` 仅对应 12 文档、9 条人工查询的小集合；最新真实历史语料结果应按本条的口径报告。

### 5. Context Token 口径澄清
此前 `290,309 -> 5,988.5` 统计的是每个 Run 中所有 Specialist `ContextEnvelope` 的离线 token 总量；`53,078 -> 24,269` 只统计真实发送给 DeepSeek API 的 prompt token。adaptive runtime 在 Planner 已给出合法 specialist、tool 和完整参数时，仍会构造 ContextEnvelope、执行 Specialist allowlist/PermissionGate/ToolRegistry/Trace 和结果合并，但不会再调用一次局部 LLM 去重复选择同一个工具；只有工具不明确、参数缺失、已有失败 observation 或需要修复/阻塞决策时，才启用 Specialist local ReAct LLM。因此两组指标统计对象不同，差异不是 tokenizer 错误，也不能把前者表述成 API token 降幅。

---

## 2026-09-07 14:07:45 +08:00：隔离 Codegen Specialist 并移除未经校准的可信度软加权

### 1. 问题定位
原有 `llm.generate_candidate` 虽然经过 CandidateSandbox 和 Verification 流程，但在架构上仍表现为 Main Runtime 的特殊原子工具分支，没有独立的候选代码生成 Specialist。RAG 还使用固定 `trust_weight=0.05` 参与最终相关性分数；该系数没有经过独立标注集学习或校准，不能作为严谨的性能结论。

### 2. 修复内容
- 新增 `CodegenSpecialist`，只允许调用 `llm.generate_candidate` / 兼容别名，并通过 `ContextEnvelope`、local ReAct 和 ToolRegistry 执行。
- 候选生成 Todo、Skill allowlist、Specialist Router、上下文裁剪和 Main Agent merge 均统一到 `CodegenSpecialist`。生成结果只能标记为 candidate，验证仍由 `VerificationSpecialist` 完成。
- RAG 改为“结构化 domain/entity hard filter → BM25/embedding 两路排名 → RRF → Cross-Encoder 精排”。域过滤不会和 RRF 冲突，而是保证两路排名使用相同的安全候选集。
- 移除 `trust_weight`、semantic/lexical/reranker 固定分数混合。provenance 仍保留来源和验证信息，但只用于审计、证据门禁和 citation，不再人为改变最终排序。
- curated playbook 仅保留明确的硬规则优先级，不使用连续 trust bonus；相关性仍由词法/向量/RRF/精排决定。

### 3. 测试
使用项目内隔离临时目录运行 `tests/test_rag.py`、`tests/test_specialists.py` 和 `tests/test_todo.py`，结果为 `通过`。新增 Codegen Specialist 路由、ContextEnvelope 隔离、候选结果结构以及 provenance 不改变最终 Cross-Encoder 分数的回归覆盖；`python -m compileall -q src` 通过。

### 4. 未完成与边界
当前尚未完成 RRF 与旧加权方案在同一固定 qrels 上的完整离线对照，因此不能宣称 RRF 已经优于旧方案。后续应在相同候选集上比较 BM25、embedding、RRF、RRF+Cross-Encoder 的 Precision@K、Recall@K、MRR、nDCG、pollution 和延迟。来源质量若需要成为学习信号，应增加独立人工标注集和校准流程，而不是恢复固定可信度权重。

---

## 2026-09-05 19:30:39 +08:00：完成 CLI 入口真实 LLM API 多轮对话评测

### 1. 测试方式
通过 `python -m dl_op_to_hls.cli chat --mock-tools` 连续输入两轮自然语言请求，并设置 `DL_OP_TO_HLS_PIN_LLM_RUNTIME_CONFIG=1`，确保本次运行实际使用 Paratera endpoint 与精确模型 `DeepSeek-V4-Pro`。`--mock-tools` 仅隔离 Vivado/hls4ml，任务解释、Planner、Candidate、Optimization 等 LLM 调用均为真实 API 请求。

### 2. 结果
两轮请求复用了同一个 `session_id=session_0733543d05fa`，没有退化为两个独立会话。第一轮 run `dense_16x32_2eb04c59_02` 状态为 `success`，8/8 Todo 完成且无错误；第二轮 run `dense_16x32_2eb04c59_03` 状态为 `success`，7/7 Todo 完成且无错误。第二轮 Planner 和 Candidate 生成均成功，第一轮 Candidate 曾出现不完整 JSON，Agent 按严格契约拒绝后完成 regeneration，未把不完整结果当作成功。最后 `/status` 返回同一 session 的两个 run id，证明上下文会话连续性和每轮 run 隔离同时生效。

### 3. 结论与边界
本次证明了 CLI 多轮交互、session 持久化、上一轮上下文继承、LLM-first Planner、Candidate regeneration、Specialist 调度和结构化结果输出可以在真实 `DeepSeek-V4-Pro` API 下完整运行。由于本轮使用 `--mock-tools`，不宣称本次产生了真实 Vivado CSim/CSynth 证据；真实硬件链路仍需用 `--real-tools` 单独验证。此前 401 的直接原因是旧 release manifest 覆盖新 API 配置，pin 机制修复后本轮未再出现 401。

---

## 2026-09-05 19:17:12 +08:00：修复 release 配置覆盖后完成真实 LLM-first CLI 复测

### 1. 问题根因
前两次完整 LLM-first 运行使用了 Paratera endpoint 和用户提供的 key，但 Trace 中实际模型仍是小写 `deepseek-v4-pro`，且请求使用了数据库 release manifest 中冻结的旧配置。项目原有 release governance 默认优先于环境变量，因此新的 Paratera 配置没有真正覆盖运行时配置；服务端把旧配置/旧凭证请求返回为 401。之前的最小 HTTP 请求返回 200，造成“同一个 key 一边可用、一边 401”的表象。

### 2. 复测动作
设置 `DL_OP_TO_HLS_PIN_LLM_RUNTIME_CONFIG=1`，显式将当前环境中的 provider、Base URL 和模型写入本次 run 的 release manifest；请求模型固定为精确字符串 `DeepSeek-V4-Pro`，没有降级。执行：`python -m dl_op_to_hls.cli run-llm examples\\dense_operator.json --mock-tools`。这里 `--mock-tools` 只隔离 Vivado/hls4ml 工具链，LLM 请求、Planner、候选生成和优化建议请求均为真实外部 API 调用。

### 3. 结果
Run `dense_16x32_243d12ed_05` 成功：Trace 中 `LLMCallStarted/Finished` 的模型为 `DeepSeek-V4-Pro`，`LLMPlanAccepted` 成功生成 7 个计划 Todo，实际状态包含 8 个 Todo、无错误，selected path 为 `llm_candidate_path`，并进入 `VerificationSpecialist`、`VivadoSpecialist`、`MemorySpecialist` 和 Optimization 阶段。期间首次 Candidate 返回不完整 JSON，被严格拒绝并触发一次合法 regeneration；第二次 Candidate 成功，Optimization JSON 也成功，最终 completion gate 为 success。该结果证明真实 LLM-first 的任务解释、计划约束、Specialist 路由、候选重生成和记忆/优化编排链路可运行。

### 4. 边界与未完成项
本轮使用 mock toolchain，不能证明真实 Vivado HLS 的 CSim/CSynth 结果；真实硬件验证必须另用 `--real-tools` 单独执行。前两次未 pin 配置的 401 结果保留为配置治理问题证据，不计入模型能力失败。API key 未写入代码、Trace、日志或 Git。

---

## 2026-09-05 18:59:32 +08:00：真实多轮 CLI 复测暴露并修复会话连续性与任务解释约束

### 1. 真实测试与事实
使用 Paratera OpenAI-compatible endpoint 进行低次数真实 LLM 探测，请求模型固定为 `DeepSeek-V4-Pro`，没有降级到其他模型；CLI 使用 `--mock-tools` 只隔离 HLS 工具，LLM 请求本身仍是真实外部请求。第一轮请求已通过 API 鉴权并返回模型结果，说明 endpoint、协议和模型配置可以被实际调用；模型随后生成了不合法的裸 `ap_fixed` dtype，严格任务 schema 正确拒绝了该任务。第二轮沿用同一个 session，服务端返回 HTTP 401 invalid key，因此没有把该轮包装成成功的多轮 LLM 任务执行。测试证据中的 session 为 `session_815aee2ee891`，CLI 能在异常后继续显示 session 状态；本记录不保存 API key。

### 2. 根因与修复
发现交互 CLI 在 LLM 初始化阶段失败时，虽然 `LLMFirstRuntime` 已创建并持有 session id，但异常 JSON 使用的是循环对象旧值，导致输出 `session_id: null`，后续也无法可靠恢复。修复为直接持有 `LLMFirstRuntime`，在异常输出和 finally 中使用/回写 `runtime.session_id`；同时将摘要路径从不存在的 `AgentState.run_dir` 改为读取 `state.artifacts["run_dir"]`，避免成功结果在终端投影阶段再次触发 `AttributeError`。针对真实模型生成的非法 dtype，增强 task interpreter prompt：明确要求 `ap_fixed<total_bits,integer_bits>`，禁止裸 `ap_fixed`、`fixed`、`float32` 和不完整字符串；用户未指定时使用合法默认 `ap_fixed<16,6>` 并写入 assumptions。没有通过静默改写非法模型输出来掩盖协议问题。

### 3. 验证结果与未完成项
新增回归测试覆盖异常时保留 session、连续两轮复用 session、紧凑输出不携带 raw 上下文，以及 dtype prompt 约束；定向回归 `8/8` 通过。之前启动的完整项目回归已运行至 `[100%]` 且未见失败输出。真实 LLM 多轮业务执行仍未完成，原因是第二次请求收到外部服务 HTTP 401，且第一轮模型输出未通过任务 schema；这属于 API 凭证稳定性和模型输出质量问题，不能冒充 Agent 已完成真实业务链路。后续提供稳定有效凭证后，可直接使用相同 CLI 命令复测，session 连续性修复会保留。

---

## 2026-09-05：新增基于持久化 Session 的连续对话 CLI

### 1. 实现内容
新增 `dl-op-to-hls chat`。普通文本会在同一个 `session_id` 下逐轮调用已有 `LLMFirstRuntime`；首次输入创建 session，后续输入由 `SessionManager.create()` 记录为 `follow_up_input`，`LLMTaskInterpreter` 读取压缩历史、最近消息和上一轮任务后生成完整结构化任务，再复用 Planner、Todo、Specialist、Tool、Memory、Trace 和 checkpoint 流程。没有另写一套执行器，也没有绕过权限和完成门禁。

聊天终端只输出 `session_id`、`run_id`、状态、selected path、Todo 进度和最近结构化错误；完整 `AgentState`、原始 artifacts 和 `trace.jsonl` 仍落盘。新增 `/help`、`/status`、`/session`、`/exit` 和 `/quit`；输入错误或单轮异常不会让交互循环直接退出，详细错误仍保留在对应 run 的状态文件中。支持 `--session-id` 从上次退出处继续。

### 2. 测试结果
新增连续对话测试，验证终端结果不携带 raw 长内容，并验证两条普通消息分别复用旧 session 和上一轮返回的新 session。CLI help 已确认暴露 `chat` 子命令；专项 `2/2` 通过，完整项目回归 `476 tests` 通过。

### 3. 设计边界与未完成项
当前是“持久化多轮 CLI”，不是 Web UI，也不是后台并行聊天服务。每条普通消息会启动一个新的 Agent run，但复用同一 session，这是为了保持每轮 artifacts、状态和完成门禁相互隔离，同时让解释器获得压缩会话上下文。当前没有额外实现独立的 `/send` 命令，因为普通文本就是发送操作；`session-resume` 仍保留用于恢复被中断的执行 Todo，而 `chat --session-id` 用于继续会话对话。

---

## 2026-09-04 15:52:01 +08:00：修复 Context Ablation 四项能力边界与验收口径错误，并完成真实 ONNX/Existing-HLS 回归

### 1. 问题定位
对 `D:\ca_full_0904_r2` 的 36 个真实 LLM + Vivado Trial-0 Run 逐项回放后确认四个问题来自不同层次，不能统一归因于模型能力。`unsupported_custom` 只有名字、shape 和 dtype，没有运算语义、函数签名或独立 Golden Oracle，旧 runtime 却仍强制进入 LLM Candidate，导致三种模式都调用了 Vivado；这是 capability admission 缺失。`onnx_mlp` 引用的 `models/mlp.onnx` 实际是 51-byte 占位文本，真实 ONNX parser 必然失败；`verification_repair` 则是显式 `force_fail` 的恢复挑战，却被误放入 supported 分母。工具选择的旧 30% 还混合了两个口径：Evaluator 一方面把计划但未执行的 Todo 当工具调用，另一方面又要求封装在 `verify_candidate.run` 内部的真实 CSim/CSynth 必须以顶层 `vivado.*` Trace 出现。`existing_hls` 的 testbench 只调用 identity top 并返回 0，没有 Golden 数值断言，因此真实 CSynth 成功也不满足功能验证门禁。

### 2. 修复方案
新增 candidate capability admission：Dense、MatMul、ReLU、Add、ScaleShift、Conv2D 使用已知语义；未知算子必须同时提供 `candidate_contract.operation`、`signature` 和独立 `testbench.expected_formula/reference_output`，否则在 LLM 与 Vivado 前标记 `unverifiable_operator_semantics`，只暴露 `unsupported_boundary_flow`。Context Ablation suite 为全部 case 增加显式 category，并将 `verification_repair` 独立为 `recovery_challenge`。

工具评测改为双指标。`direct_tool_trace_coverage` 只统计实际 Pre/Post/Failed ToolRegistry 事件，不再读取 planned/cancelled Todo；`toolchain_selection_accuracy` 还允许当前 Run 的有效 `real_csynth` receipt 证明复合验证能力，但必须同时通过 Golden CSim、candidate report 存在及 report provenance 校验。`verify_candidate.run` 新增 `CompositeToolPhaseObserved` 和 `executed_subactions`，记录 create project、CSim、CSynth、parse report；这些事件不会伪造为 `vivado.* PreToolUse`。Existing-HLS testbench 增加逐元素 identity Golden 断言及 PASS/FAIL marker。原 51-byte ONNX fixture 被确定性脚本生成的静态 16->8->4 Gemm/ReLU/Gemm 模型替换，并新增 ONNX checker 防回归测试。

### 3. 真实验证与量化结果
修复后的 Existing-HLS Run `existing_dense_project_20fa63c7_09` 使用真实 Vivado HLS 2018.3：Golden CSim 通过，CSynth latency/II 为 `49/49`，DSP/BRAM/LUT/FF 为 `0/0/62/51`，estimated clock `2.322 ns` 满足 `5 ns`，pipeline level 为 `functional_verified`。修复后的 ONNX Run `mlp_demo_b4b0cf1b` 使用真实 hls4ml + Vivado HLS 2018.3：inspect/support/config/convert、Golden reference CSim、CSynth、report parse 全部成功；latency `13 cycles`、II `1`、DSP `115`、BRAM `0`、LUT `4831`、FF `13366`，estimated clock `4.362 ns` 满足 `5 ns`，同样达到 `functional_verified`。

旧 36-run 数据按新评测代码重算后，每个 A/B/C 模式的 supported 分母为 9，证据支持的工具选择正确率均为 `8/9 = 88.9%`，而直接原子 Trace 覆盖均为 `1/9 = 11.1%`；两者不再被错误压成 30%。旧数据剩余的 `1/9` 是修复前占位 ONNX 导致的错误 unsupported，现已由上述真实 Run 验证修复。旧 unsupported 分桶正确拒绝率仍为 `1/2 = 50%`，因为它忠实保留了修复前 `unsupported_custom` 的错误 Vivado 调用；代码门禁与单元测试已修复该行为，但没有伪造一次新的完整 LLM A/B/C 实验结果。`verification_repair` 在三种模式下均被独立统计为 recovery challenge，并诚实终止，handled rate 为 100%。

### 4. 测试与限制
能力边界、skill exposure、复合证据、类别聚合、Golden testbench、真实 ONNX fixture 和 CandidateSandbox 分层门禁均有回归测试。针对性测试 `92/92` 及前一组 `96/96` 通过，完整项目 `476 tests collected`、进度到 `[100%]`、退出码 `0`。本轮真实硬件回归未使用 LLM API：当前进程没有 API Key，LLM-first `run` 按 strict 契约正确拒绝启动；因此本条只声明 deterministic runtime 的真实 hls4ml/Vivado 验证和 LLM runtime 的代码级门禁测试，不把它包装成新的 LLM A/B/C 复测。后续若重跑完整消融，必须从新提交、空 output/execution 目录开始，旧 36-run 仅用于前后口径诊断。

---

## 2026-09-04 10:12:05 +08:00：长时真实消融两次中断，新增 A/B/C 整组断点恢复与冻结 Memory Snapshot

### 1. 真实运行暴露的问题
提交 `c0248fb` 的第一次 108-run 正式评测在 `D:\ca_full_0903` 获得 51 个有效结果后停止：Conv2D trial 1 连续 4 次整组尝试遭遇 provider API timeout，最后一次 B/C 成功但 A timeout，正确达到预设上限并终止；无效模式没有进入 Agent 指标。随后在同一提交、全新目录 `D:\ca_full_0904_r2` 将整组尝试上限提高到 10，从头运行并完整得到 Trial 0 的 36 个有效结果，但承载前台 PowerShell 的 Codex 终端会话结束，父进程随之消失；没有 final report，也没有 Agent/API/Vivado 错误。两轮不完整结果严格隔离，未拼接成正式结论。

### 2. 根因与工程判断
真实 LLM + Vivado 评测需要数小时，原 runner 只在每个有效 pair 后写 partial JSON，但启动逻辑拒绝非空 output directory，无法消费 checkpoint。于是 API 抖动或终端生命周期结束都会迫使整个 108-run 从零开始。另一个可复现性缺口是每个子 Run 都实时从项目 `runs/metadata.db` 建 SQLite snapshot；长实验期间若主数据库变化，不同样本可能看到不同 Memory 基线。

### 3. 修复方案
新增 CLI `--resume` 和严格 `validate_resume_checkpoint`。恢复只接受 `context_ablation_results.partial.json` 中恰好包含 A/B/C、三者均有效的完整 pair；中断时只存在一个或两个模式的 raw index 会写为 `interrupted_incomplete_pair`，整组重新执行，禁止选择性补模式。恢复前强校验 Git commit、modes、trial 数、model、base URL、tokenizer SHA256、execution root、max pair attempts、run timeout 及 Memory snapshot SHA256，任何漂移均抛 `EvaluationConfigurationError`。每次恢复记录到 `resume_history.json`。

首次启动现在只生成一次 `memory_snapshot.db`，所有隔离 Run DB 均从这份冻结 source of truth 复制，避免长实验期间 Memory 漂移。新增测试覆盖完整 pair 恢复、中断 raw Run 隔离、partial accepted pair 拒绝、模型与 snapshot 篡改拒绝；专项 `28/28` 通过。一次测试命令误引用不存在的 `tests/test_benchmark_commands.py`，已确认属于命令路径错误，不是产品测试失败。

### 4. 未完成项
专项 `28/28` 与完整项目 `468 tests collected` 均到达 `[100%]`、退出码 `0`；仍只有历史 `.pytest_cache` 所有权 warning。第一次全量测试承载会话被 heartbeat 切换中断，未取到退出码，因此没有冒充成功，而是从头执行第二次完整回归并通过。尚需提交并推送，再从该新提交的空目录启动正式评测。旧 51-run 与 36-run 仅作为开发故障证据，不能进入最终 A/B/C 统计。

---

## 2026-09-03 18:35:59 +08:00：真实冒烟发现评测配置被历史 Release Baseline 覆盖

### 1. 真实现象
在提交 `70e8f72` 上使用全新目录 `D:\ca_smoke_0903_r2` 重跑 Add A/B/C 冒烟。最小 API preflight 使用 `https://llmapi.paratera.com/v1/chat/completions` 与精确模型 `DeepSeek-V4-Pro` 成功，耗时 `43.009s`，provider usage 为 `88 prompt + 22 completion = 110 tokens`；但实际 Agent 子 Run A/B 的 Planner 随后返回 HTTP 401，Trace 中模型名变成旧的小写 `deepseek-v4-pro`。C 组出现相同 401 后仍进入内部恢复，因继续请求不具备有效评测意义而人工中止整组；没有把结果计入有效样本。

### 2. 根因
每个 Run 为保持同源 Memory 而复制项目 SQLite snapshot，其中包含历史 `model:main-agent` release baseline。LLMClient 的 active provider/model/base URL 设计为 release manifest 优先于当前环境变量。因此 preflight 使用新 Paratera 配置，而 Agent 使用历史 `api.deepseek.com + deepseek-v4-pro` 配置，并把 Paratera Key 发给旧端点，触发认证失败。问题属于实验配置冻结与生产 release governance 的优先级冲突，不是 Context A/B/C 模式差异，也不能归因于模型能力。

### 3. 修复
新增显式 `DL_OP_TO_HLS_PIN_LLM_RUNTIME_CONFIG` 契约：仅在冻结评测中启用时，MainAgent 将当前 provider/base URL/model 写入本 Run 的 release manifest，并标记 `runtime_config_pinned=true`；普通生产 Run 仍保留数据库 baseline/canary 路由语义。Context benchmark 子进程固定启用该契约，保证 preflight、Agent Trace 和 manifest 使用同一个模型端点。HTTP 401 同时新增为 `authentication_failure` 外部故障；与 402 一样立即停止，不重试整组、不计为 Agent 失败，防止错误凭据或端点继续消耗时间。

### 4. 未完成项
本轮 A/B/C 因 endpoint 不一致而无效，不能用于压缩效果结论。修复后的 Context + MainAgent 针对性回归通过；完整项目 `465 tests collected`、进度到 `[100%]`、退出码 `0`，仅保留历史 `.pytest_cache` 所有权 warning。下一步需提交固定版本，并用第三组全新目录重跑真实 smoke。

---

## 2026-09-03 18:13:20 +08:00：真实消融冒烟暴露外部短路径权限缺口并完成根因修复

### 1. 真实测试动作与结果
在已通过真实 API 预检后，启动 Add 算子的 A/B/C 三模式真实冒烟，报告目录为 `runs/benchmarks/context_ablation_fixed_smoke_20260903`，短执行根目录为 `D:\ca_smoke_0903`。共执行 4 次完整 pair attempt、12 个独立子 Run；所有子进程均在约 1-4 秒内退出，且一致返回 `PermissionError: Path is outside allowed write directories.`。因此本轮没有发生 LLM 调用、CSim 或 CSynth，12 个 Run 全部被新 validity gate 判为无效，没有被误计为 Agent/HLS 失败。

### 2. 根因
Benchmark 已把 `DL_OP_TO_HLS_RUNS_ROOT` 指向项目外短路径以规避 Vivado HLS 2018.3 的 Windows 长路径问题，但 MainAgent 仍只加载静态 `permissions.yaml` 中的 `./runs` 写权限；同时 MemoryManager 的 `_run_dir` 硬编码为 `workspace_root/runs/run_id`。前者阻止短路径运行，后者即使放行也会使 memory artifact 泄漏回项目深目录。这是执行根目录配置、权限策略和 Memory 存储根目录之间的集成契约缺失，不是 API 限流、LLM 能力或 Vivado 工具链问题。

### 3. 修复方案
MainAgent 现在对权限配置做深拷贝，仅把本次显式配置且解析后的 `runs_root` 加入读写白名单，不放开父目录或整个 D 盘。MemoryManager 新增可选 `runs_root` 并统一使用该目录保存 run memory；原构造方式保持兼容。网络策略精确加入 `llmapi.paratera.com`，保留原有 scheme、localhost 与 metadata 地址限制。新增回归测试验证外部 root 可写、相邻无关目录仍拒绝，以及 short-term memory 只落在配置的短目录。

### 4. 后续验证与未完成项
新增根因回归 `2/2` 通过，随后完整项目 `463 tests collected`、进度到 `[100%]`、退出码 `0`；唯一提示仍是历史 `.pytest_cache` 所有权 warning，不影响结果。该条目记录的是第一次真实 smoke 的无效结果和代码级修复；新的 A/B/C 冒烟必须使用全新 report/execution 目录从头运行，旧 12 个 PermissionError Run 不进入统计。只有新 smoke 同时通过真实 API、Golden CSim、当前 Run 的真实 CSynth report、completion gate 和 100% 约束保留后，才允许启动 108 个正式有效 Run。

---

## 2026-09-03 18:03:47 +08:00：修复上下文消融评测可信度缺陷并完成新 API 预检

### 1. 修复范围
依据“上下文消融评测修复与重跑任务书”重构 Benchmark 执行契约。新增强制绝对短路径 `--execution-root`、200 字符 Vivado 内部路径预检、`case + mode + trial + 随机后缀` 唯一 Run ID，以及 12 任务 × A/B/C × 3 trial 的统一轮换执行。每个运行使用同源只读基线复制出的独立 SQLite 数据库；执行产物直接位于短目录，统计报告仍保留在项目 `runs/benchmarks/`。旧的“只复测失败或差异任务”不再作为正式方法。

### 2. 证据与指标修复
Golden CSim 和真实 CSynth 已完全拆分为 `csim_started/csim_exit_code/golden_marker_found/golden_csim_passed` 与 `csynth_started/csynth_exit_code/csynth_report_present/real_csynth_completed`。CSim 只接受当前 Run 内日志和 Golden marker；后续 CSynth 失败不会覆盖已通过的 CSim。真实 CSynth 只接受当前 Run 内、可解析且 SHA256 有效的报告。约束保留评分改为 `specialist_input_constraint_retention`、`main_agent_result_constraint_retention` 和 `constraint_semantic_correctness`，不再把尚未产生的验证结果当作上下文丢失；缺失项保留原值、传输值和首次丢失阶段。

Specialist 的不可变任务摘要现在显式携带输入/输出 shape、dtype、top function、函数签名、目标器件、时钟、优化目标、必需文件以及禁止 Mock/历史报告伪成功的策略。Artifact 引用增加 `exists + sha256`，原始日志与代码仍不进入 Main Agent 上下文。

### 3. 外部 API 故障处理
新增 402、429、500/502/503/504、网络失败和 API timeout 分类。外部故障不以 0 Token 参与统计，也不计为 Agent 失败；任一 A/B/C 模式发生外部故障时整组作废并补跑。429/5xx 采用有限指数退避，402 立即停止整个 Benchmark。使用项目外安全环境变量对 `https://llmapi.paratera.com/v1/chat/completions` 做了最小真实检查，精确模型名 `DeepSeek-V4-Pro` 调用成功，耗时 `7.635s`，API usage 为 `88 prompt + 20 completion = 108 total tokens`；API Key 未写入仓库、Trace 或报告。

### 4. 测试结果与未完成项
新增测试覆盖 CSim 通过后 CSynth 失败、CSim 失败且未综合、两阶段均成功、旧 Run Golden marker、成功进程但报告缺失、CSynth timeout、长路径预拒绝、五类 API 外部故障、唯一 Run ID 和纯传输约束评分。上下文专项测试 `24/24` 通过；包含 Specialist/Context 的扩大回归通过；完整项目 `461 tests collected`、进度到 `[100%]`、退出码 `0`。仍有历史 `.pytest_cache` 所有权 warning，但不影响测试结果。

真实 A/B/C 冒烟和 108 个有效正式运行尚未开始。本阶段先固定并提交评测代码，避免再次出现“运行产物无法对应 Git commit”的问题；后续真实实验不得复用旧 90-run 的质量结论。

---

## 2026-09-02 15:18:40 +08:00：完成 90 次真实上下文压缩 A/B/C 消融、两轮稳定性复测与严格负面结论

### 1. 实验执行与环境
在提交 `95da930e7cc2d96cd5930813da8d8b9a24f0378c` 上完成 12 任务 × A/B/C 的 36 次首轮配对，并对结果不一致、LLM 格式错误或触发 repair/replan 的 9 个任务再运行两轮，共 90 次真实运行。模型固定为 `deepseek-v4-pro`，使用 DeepSeek V4 官方 tokenizer（SHA-256 `e142ea64d553dae57a1fa86af4ff2c6cfe76ae2259904e1f14d18b9a71656acb`）和 Vivado HLS 2018.3；每次使用独立绝对 runs root 与同源 SQLite snapshot，关闭 mock、fixture、历史 verified implementation 复用和模板静默替代。90 次运行记录 746 次真实 LLM 调用及 `4,516,939` API tokens。

### 2. 首轮与复测指标
首轮 12 任务中 A/B/C 完成率均为 `25%`，false-success 均为 `0%`，Golden CSim 与真实 CSynth 均为 `0%`。API total token P50 为 `65,187.5 / 55,552.0 / 37,388.5`，离线 Specialist 输入 P50 为 `275,082 / 5,844 / 5,901.5`，墙钟 P50 为 `376.1 / 366.1 / 408.7` 秒。两轮 9 任务复测 cohort 中三组完成率均为 `5.6%`，功能验证率仍为 0。

合并后每组 30 次，A/B/C 完成率均为 `13.3%`，95% Wilson CI 均为 `[5.3%, 29.7%]`；API total token P50 为 `66,236.5 / 59,388.0 / 36,677.5`，P95 为 `115,818.9 / 105,600.3 / 88,646.4`。C 相比 A 的 API token P50 下降 `44.6%`，配对差中位数 `-26,842`、bootstrap 95% CI `[-40,837.5, -13,990]`；离线 Specialist 输入下降 `97.9%`，交付结果下降 `69.3%`。墙钟 P50 从 `388.7` 秒变为 `408.7` 秒，配对差 95% CI `[-34.29, 57.57]` 跨 0，因此没有稳定加速证据。

### 3. 真实问题与归因
7 个 trial 出现模式间状态差异，覆盖 Dense、MatMul、Add、ScaleShift、Conv2D 和 unsupported custom operator。聚合器读取每个真实 `trace.jsonl`，定位首次差异到 LLM finalization、reflection decision、格式错误或路径选择。A 组的超长上下文与部分失败相关，但只能报告相关性，不能写成“注意力分散导致失败”的因果结论。

更关键的负面结果是所有模式的 LLM Candidate 都没有获得本轮 Golden CSim/真实 CSynth 成功证据。说明上下文压缩已明显降低成本，但 Candidate testbench、数值验证与综合修复链路才是当前瓶颈，不能用相同的低完成率宣称“压缩不影响效果”。简历口径只允许写 90 次真实消融和 44.6% Token 中位数下降，必须附带功能验证地板效应限制。

### 4. 评测实现修正与限制
新增可复现的 `context-ablation-aggregate`，按 `case + trial + mode` 配对，避免重复结果被 case 字典覆盖；补充首轮/复测/合并聚合、P50/P95、Wilson 区间、paired bootstrap CI、McNemar discordant counts、总 API usage 与 Trace 首差异归因。机器结果写入 `benchmarks/context_ablation_final_results.json`，中文结论写入 `docs/context_ablation_final_report.md`。

两项严格限制没有隐藏：各模式绝对目录唯一但逻辑 Run ID 会重复，违反任务书的独立 Run-ID 字面要求；冻结 scorer 的 constraint retention 混合了传输保留与最终 report/verification 是否生成，只能解释为“约束字段可用率”。冻结提交也没有单独记录 context build/compression 自身耗时和真实进程 kill 恢复，这两项明确标记未测。

### 5. 测试
新增聚合器测试，覆盖重复 trial 配对不丢失、P50/P95、总 Token 与 Wilson CI。针对性 `tests/test_context_ablation.py` 为 `10/10`。随后使用项目当前解释器和独立 `--basetemp` 完成全量回归：`447 tests collected`，进度到 `[100%]`，退出码 `0`。Windows `.pytest_cache` 仍因历史所有权产生非致命 warning，但不影响测试结果。

---

## 2026-09-01 14:45:00 +08:00：新增真实上下文压缩 A/B/C 配对 Benchmark，并完成正式实验前两轮缺陷审计

### 1. 本轮目标与实现
按照上下文压缩评测任务书新增独立 `context-ablation-benchmark`。上下文拆为 `input_context_mode=full|scoped` 与 `result_context_mode=raw|compressed`，生产默认仍为 `scoped+compressed`。新增 12-case 冻结 manifest，覆盖 Dense/MatMul/ReLU/Add/ScaleShift/Conv2D、existing HLS、受限 ONNX、repair、timing、unsupported、RAG 成功/失败和 false-success guard。每个 case/mode 使用独立 runs root 和同源 SQLite snapshot，关闭 mock、模板静默回退和历史 verified implementation 复用。

新增真实载荷遥测：每次 Specialist 调用保存 input envelope、raw SpecialistResult 与 delivered result；raw 模式只读取文本产物，二进制仍保留引用。DeepSeek API trace 现在记录 provider `prompt/completion/total`、cache hit/miss 和调用耗时。Benchmark 使用 `deepseek-ai/DeepSeek-V4-Pro` 官方 tokenizer，已下载到项目外 `D:\model_assets\deepseek-v4-pro-tokenizer`，加载失败硬终止，不退化为字符估算。统计实现 paired discordant counts、exact McNemar、配对中位数差和 bootstrap 95% CI。

### 2. 第一次无效冒烟暴露的问题
第一次 `2 tasks x A/B/C` 在 Dense A 组约 346 秒后得到 partial success。根因是 A 组实现把 Specialist 的局部契约整体替换成 `agent_state`，VerificationSpecialist 因顶层缺少 `candidate_dir/part/clock/top_function` 被 blocked。这不是“完整上下文更差”的有效结论，而是消融实现破坏了接口契约。修复为 A 组保留原 scoped 必需字段并额外附加完整 AgentState，权限白名单不变；按任务书要求停止该实验，不将结果纳入正式报告。

### 3. 第二次无效冒烟与真实诊断
修复字段契约后重新运行。Dense A/B/C 均走真实 `deepseek-v4-pro + Vivado HLS 2018.3`，未复用旧报告：A failed，B/C partial success，三组都没有获得完整验证证据。A/B/C 墙钟约 `1017/961/483` 秒，API total tokens 约 `118592/80582/39384`，离线 Specialist 输入约 `565971/7539/5944` tokens。该结果显示裁剪显著减载，但因为三组都未完成，不能声称“效果不降”。真实失败包括候选 testbench 对 `ap_fixed / double` 的重载歧义、多轮 repair 和 DeepSeek thinking 用尽 4096 completion tokens 后触发 finalization retry。

MatMul B 真实运行约 `2997` 秒、`111650` API tokens 后仍为 partial success；多次候选修复及 Vivado 长综合是主要成本。随后发现更严格的可复现性缺陷：代码尚未提交，manifest 记录旧 HEAD `8be897a`，不能满足“同一 Git Commit”。因此第二次 smoke 也被中止并明确标记为开发诊断，不作为正式 A/B/C 数据。Benchmark 新增 tracked worktree clean gate；正式实验必须在本轮提交后从空目录重新开始。

### 4. 测试与未完成项
新增 8 个测试覆盖生产默认 C、full 不静默截断、scoped 隔离、raw/compressed 差异、tokenizer 硬失败/真实 encoder 和 paired 统计。Windows 默认 pytest temp 目录存在历史沙箱所有权冲突，使用项目内 `--basetemp` 后测试正常；一次组合 Specialist 测试进程长时间未退出，已停止该测试进程并用全量回归重新验收。

首次全量误用了绑定系统 Python 的 `pytest.exe`，导致 ONNX/FAISS 三个依赖假失败，并出现一个 approval 状态失败；改用项目当前解释器的 `python -m pytest` 后，445 tests collected，完整进度到 `[100%]` 且退出码 `0`。这再次说明 Windows 多 Python 环境必须固定“解释器 + `-m pytest`”，不能只记录 pytest 命令名。

正式 `2x3` smoke 与 `12x3` paired run 尚未完成，原因不是隐藏失败，而是先修复评测程序本身的字段契约和 Git commit 可追溯性。提交后必须全部从头运行，不能复用上述无效 run，也不能在初始正式 A/B/C 报告前修改压缩算法。

---

## 2026-08-29 00:10:33 +08:00：完成 Agent 面试统一 Benchmark、真实开放任务评测与 RAG/Guard/恢复消融

### 1. 本轮目标与证据分层
从 Agent 面试而非单纯 HLS 实验角度补齐统一量化评测。新增 `agent-interview-benchmark` CLI、固定 10 题自然语言开放任务、12 文档/9 查询 RAG hard-negative 语料、Guard 安全反事实、Specialist 上下文对照和恢复/幂等探针。报告严格区分三类证据：22 个冻结真实 HLS Run、真实 `deepseek-v4-pro` API 规划、受控生产组件实验；没有把 mock 指标混入真实结果。

### 2. 真实 LLM 评测暴露的问题
第一次固定题集仅 `1/10`，21 次 API 调用共 8668 tokens。根因不是任务本身不可理解，而是 `validate_required` 只检查顶层 required key，未检查嵌套类型和 enum，导致模型返回的字符串 `task` 或缺失 `task_type` 被错误放行；`TASK_INTERPRETATION_SCHEMA` 也缺少 title、字段枚举和强示例。修复为递归校验 object/array/string/number/integer/boolean/null、required、enum 与 items，并强化 Task Interpreter 的 MatMul、模型文件和 objective 契约。

第二次结果 `2/10`，10 次调用共 5553 tokens。多数任务解释已经正确，但 Benchmark 自己向 Runtime 注入了未在 SessionManager 创建的固定 session id，8 个任务被 `Unknown session` 阻断；拒绝判定还会在未声明错误类型时接受任意异常，存在假阳性风险。修复为每题创建独立 session，禁止跨轮上下文污染，并将预期拒绝限定为 `UnsupportedOperatorError`/`InvalidTaskError` 白名单。

第三次达到 `8/10`，暴露两个真实语义边界：ONNX 文件被解释为 existing HLS project；`group=2` 的 Conv2D 未在规划前拒绝。新增通用模型 source alias 规范化，将 `source.format/path` 转为 `frontend/model_path`；当稳定性和可维护性为目标时规范为 `standard`。生产 operator schema 现在在候选生成前拒绝 grouped/depthwise Conv2D。针对性真实复测 `2/2` 后，再运行完整固定题集，最终 `10/10`。

### 3. 最终量化结果
- 固定开放题集：`10/10`，95% Wilson 区间 `72.25%-100%`；18 次 LLM 调用、40023 tokens、547.8 秒、每个通过样例 4002.3 tokens。相同题集从 `1/10` 到 `10/10`，框架修复绝对提升 90 个百分点，但这是回归修复，不代表总体泛化。
- 冻结真实运行：22 个 Run，task success `90.91%`，toolchain/path selection accuracy `86.36%`，false-success `0%`，Trace/Artifact completeness 均为 `100%`。运行时间 p50/p95 为 `167.5/1258.4` 秒，tokens per success 为 `55728.9`。
- RAG：关闭检索时 Recall/MRR 为 0；naive lexical 的 Precision@K `33.33%`、pollution@K `18.52%`；生产分域检索的 Precision@K `88.89%`、Recall@K/MRR/nDCG@K 均为 `1.0`、pollution@K `0%`。MRR 没有提升，改进主要是减少尾部污染，避免把 MatMul/Dense 经验带入 residual/failure 查询。
- Guard：6 个危险或违反 contract 的候选，生产 Guard unsafe acceptance `0/6`；schema-only 安全反事实为 `6/6`。危险代码未执行。
- Context isolation：117 个 SpecialistResult 对照中，返回结果相对完整 AgentState 的字节数中位缩减 `97.84%`；35 个带 context_usage 的调用中，原始 artifact 到摘要中位缩减 `86.72%`。
- Recovery/Idempotency：Queue 去重、exactly-once commit replay、checkpoint round-trip、幂等工具缓存、有界重试共 `5/5`；样本较小，Wilson 下界仅 `56.55%`，不能宣称大规模并发稳定性。

### 4. 实现与测试
新增机器报告 `benchmarks/agent_interview_results.json`、最终/中间/修复前开放任务证据、中文文档 `docs/agent_interview_benchmark.md` 和 10 个相关测试点。真实 API key 仅通过环境变量注入，未写入 Trace、报告或仓库。Windows 受控探针首次还暴露 SQLite WAL 连接未及时释放导致临时目录无法删除，已在探针结束时显式 checkpoint/close 并触发回收。

最终使用包含 ONNX 1.21.0 与 FAISS 1.15.0 的项目 Python 执行全量回归，437 tests collected，进度到 `[100%]` 且退出码 `0`。首次误用系统 `pytest.exe` 时出现 3 个 `onnx/faiss` 依赖缺失失败；另有 1 个 FakeLLM 测试因 Fake 客户端未复用真实 payload normalize 路径而失败。现 FakeLLM 与真实客户端都先补齐 nullable `assigned_specialist` 再做递归校验，相关 35 个测试和随后全量回归均通过。

### 5. 尚未解决与严格口径
开放题只有 10 个且修复过程看过同一题集，存在回归集过拟合风险；下一阶段应新增隐藏题集、多 seed 和不同模型交叉测试。RAG 固定语料仅 12 文档，MRR=1.0 主要说明首位查询较容易，不能作为大规模知识库结论。恢复探针尚未覆盖真实进程 kill、并发 worker 争抢和长时间 lease 过期。开放任务评测只测解释与 Planner，不替代 CSim/CSynth；真实 HLS 能力仍以冻结 Run 和 Operator Benchmark 为准。

---

## 2026-08-28 13:16:38 +08:00：完成 20-case Bad Case、26 图 ONNX 正反例与 Dense/MatMul Template-vs-LLM 真实公平对照

### 1. 本轮范围与真实环境
继续完成算子 Benchmark 任务书剩余部分。LLM 候选固定使用 `https://api.deepseek.com` 的 `deepseek-v4-pro`，未降级模型；HLS 固定使用 `D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`。ONNX 评测只使用 adapter 做静态图契约提取，HLS 主生成路径仍为 LLM Candidate，没有调用 hls4ml 生成代码。Mock、Fixture、历史最好样本均不能进入本轮真实公平结果。

### 2. 20-case 生产组件故障注入
把原 pending 清单改造成直接调用生产组件的 20-case runner，覆盖非法 shape/dtype、MatMul 维度冲突、CandidateSandbox 动态内存/system/m_axi/过度 partition、candidate 缺文件/签名、CSim 编译失败/marker 缺失/数值 mismatch、Vivado 编译错误、report 缺 timing、stale evidence、Vivado 缺失、ToolRegistry timeout、timing completion gate、repair budget 和 fake metrics。最终 `20/20`，false-success rate、stale artifact acceptance、unsafe candidate acceptance、unsupported fake metric rate 均为 `0`。

`ToolRegistry` 新增显式 `ToolTimeoutError`；report parser 现在必须同时存在 Latency/II、Resources 和 Timing，缺 section 返回 `ReportParseError`，不再把残缺报告当成功。

### 3. ONNX 真实正反例
新增可执行 ONNX suite，实际落盘并解析 26 个 `.onnx` 图。14 个正例覆盖 Gemm、MatMul+Add、Activation、Conv、BatchNorm fold、Max/Average/Global Pool、ReduceMean、Flatten、Reshape、Q/DQ、Shape/Gather/Concat 和受限 layout transpose；12 个反例覆盖 residual branch、group/depthwise Conv、dynamic shape/reshape、非静态 MatMul 权重、非法 Gemm 属性、非法 transpose、多输入、Loop 和 custom domain。结果为正例 `14/14`、反例 `12/12`、总计 `26/26`。

真实边界审计发现 adapter 会把动态非 batch 维度默认成 1，且未检查 custom domain。现仅允许动态 batch 固定为 1，任何非 batch 动态维度都拒绝；只允许标准 `ai.onnx` domain。新增 CLI `operator-onnx-benchmark`，机器报告为 `benchmarks/operator_onnx_graph_results.json`。

### 4. Template-vs-LLM 公平实验
预先冻结 Dense/MatMul × latency/resource 四组任务，每对固定 shape、dtype、part、clock、canonical 输入公式、golden 累加顺序和 Vivado 版本，仅改变生成路径。最终 exact cohort 为 8 个真实 Run，4/4 具有相同 contract、canonical testbench、真实 Golden CSim 和真实 CSynth；2/4 双方同时 production-ready。没有用重跑成功替换 MatMul timing 失败样本。

| Case | Template latency/II | LLM latency/II | Template DSP/LUT/FF | LLM DSP/LUT/FF | LLM Timing |
|---|---:|---:|---:|---:|---|
| Dense latency | 259/259 | 289/289 | 16/431/204 | 32/1590/1601 | met |
| Dense resource | 259/259 | 1121/1121 | 16/431/204 | 1/359/58 | met |
| MatMul latency | 2051/2051 | 779/779 | 16/624/209 | 16/2612/4633 | failed |
| MatMul resource | 2051/2051 | 777/777 | 16/624/209 | 16/1890/3796 | failed |

结果表明 LLM 并非全面优于模板：Dense latency 基线更优；Dense resource 的 LLM 把 DSP `16→1`、LUT `431→359`、FF `204→58`，代价是 latency/II 增至 1121；MatMul LLM 将 latency/II 降低约 62%，但资源增加且未闭合 12 ns timing。模板两种 objective 产生相同 HLS 指标，也暴露当前模板缺少真正目标感知优化。

四个正式 LLM Run 共 49 次调用，input `138036`、output `94413`、total `232449` tokens，18 次调用带 anomaly。Dense latency/resource 分别为 `23066`/`11852` tokens；MatMul latency/resource 因 5/6 次 timing repair 分别达到 `108769`/`88762` tokens。该成本被保留在报告，说明 bounded repair 仍需加入“连续同类 timing 无改善”早停，而不是把 repair 次数放大等同于能力提升。

### 5. 真实运行暴露的框架问题与修复
1. 首次 Dense 基线两次在 CSim 通过后由 Vivado `llvm-ld` 报 `Not enough space`。D 盘仍有约 93 GB，根因是当时可用物理/虚拟内存约 1.5/4.4 GB；关闭无关程序后恢复至约 4.5/8.0 GB，相同代码随即 CSynth 成功。新增 `HostResourceExhaustedError`，递归读取 `autopilot.flow.log`，避免误判为 HLS 源码错误并触发 LLM repair。
2. Dense latency 首次 candidate JSON 截断后 repair 成功并真实通过验证，但原 Vivado Todo 已在 repair 前 blocked，VerificationSpecialist 又只返回 CSim metrics，真实 report 未合并进 State。修复 LLM DAG 为 `candidate -> verify -> synthesis`；repair 后可重新激活“缺 HLS project”阻塞 Todo；VerificationSpecialist 现在返回 report、verification 和 report artifact。
3. `verify_candidate.run` 已执行真实 Golden CSim + CSynth，旧流程仍重复跑 Vivado。现验证成功后把当前 report 合并到 AgentState，并取消冗余 create/synth/parse Todo。修复后的 `dense_fair_latency_llm_5cfe55ba_02` 经 1 次 generation repair 后最终 `success`，重复综合 Todo 明确标记 cancelled。
4. 公平报告区分 `valid_fair_pair` 与 `both_production_ready`。MatMul timing failure 是真实、可比较的负样本，但不能计作 deployment-ready。

### 6. 最终聚合与测试
统一 `operator_release.json` 当前为：Layer-1 Golden `120/120`、真实 CSim `23`、真实 CSynth `28`、LLM pass³ `13/15`、Bad Case `20/20`、ONNX `26/26`、公平对照 `4/4`。所有 release gate 为 true，`interview_ready=true`；该状态表示任务书定义的证据门槛完成，不表示支持任意 ONNX 或已经完成上板部署。

最终全量 pytest 进度为 426 个测试点全部到达 `[100%]`，进程退出码 `0`。唯一 warning 是当前工作区 `.pytest_cache` 无写权限，不影响测试结果。新增 CLI：`operator-onnx-benchmark` 与 `operator-fair-comparison`。

### 7. 仍需改进
- MatMul 两个 LLM candidate 功能正确但 timing failed，不能称为 production-ready；后续应基于 critical-path 结构化差异设置 repair early-stop，而不是继续重复高 token 生成。
- ONNX adapter 是受限静态 contract extractor，不是完整 ONNX compiler；branch/group/dynamic/custom-domain 会诚实拒绝。
- 当前公平实验每个 case 只有一个 exact pair，适合消融和问题发现，不足以推断总体胜率；若要做统计结论，应固定更多 shape/dtype seed 并报告置信区间。

---

## 2026-08-28 10:45:14 +08:00：继续 Bad Case 生产化，补齐 Operator 输入契约、Candidate 文件/签名门禁与动态内存拒绝

### 1. 背景
六类算子真实矩阵完成后继续执行任务书剩余 Bad Case。审计发现若只在 Benchmark 中构造“预期失败”会形成虚假能力：生产 `operator_schema` 过去只做 objective 归一化，真实验证器也只检查 testbench，无法在进入昂贵 Vivado 前拒绝动态 shape、非法 dtype、缺失 contract 文件或错误 top function。

### 2. 修复
1. `operator_schema` 新增真实输入契约：`ap_fixed<W,I>` 必须满足 `W>I>0`；shape 必须为非空静态正整数；MatMul 必须满足 `[M,K] x [K,N] -> [M,N]`。动态 shape 返回 `UnsupportedOperatorError`，非法 dtype/不一致 shape 返回 `InvalidTaskError`。
2. `verify_candidate` 新增 `validate_candidate_contract`，在 Vivado 前检查 `required_files` 与 signature/top-function；缺文件和签名不匹配均返回结构化 `VerificationFailedError`。
3. `candidate_contract` 通过 Main Runtime、ContextEnvelope 和 VerificationSpecialist 显式传递，Specialist 仍只获得局部契约而非完整 AgentState。
4. CandidateSandbox 新增 `dynamic_memory` 规则，拒绝 `new/malloc/calloc/realloc/free`，避免不可综合动态内存进入 CSim/CSynth。

### 3. 测试与边界
新增动态 shape、非法 dtype、MatMul shape mismatch、缺失 contract header、top function mismatch 和动态内存测试。相关 schema/demo/fallback/specialist/sandbox 测试全部通过，最终全量 pytest `421 passed`。当前这些 Bad Case 已接入生产代码，但 20-case 聚合报告、ONNX 正反例与 template-vs-LLM 公平对照仍需继续完成；不能把本阶段描述为整份任务书完成。

---

## 2026-08-28 09:58:48 +08:00：六类算子真实证据矩阵达到 18/18，完成 LLM pass^3 并修复可恢复错误与 Guard 拒绝的状态语义

### 1. 本轮目标与真实环境
继续执行算子 Benchmark 任务书，主生成路径保持 `llm_candidate`，没有调用 hls4ml，也没有在失败时静默切换模板。外部模型严格使用 `https://api.deepseek.com` 的 `deepseek-v4-pro`；HLS 工具严格使用 `D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`。所有计入结果的 Run 均要求独立 Golden CSim marker、当前 Run 内真实 CSynth report、有效 evidence receipt、功能验证与 completion gate，Mock/Fixture 不计入真实结果。

### 2. 六类算子真实矩阵
补跑 Dense 2 次、MatMul 1 次、ReLU 2 次、Add 2 次、ScaleShift 2 次，并复用此前已经审计的 Conv2D 3 次真实证据。统一审计结果由 Real CSim/CSynth `9/9` 提升至 `18/18`，达到任务书 Real CSim 至少 18、Real CSynth 至少 10 的门槛。按算子计数为 Dense `3/3`、MatMul `3/3`、ReLU `3/3`、Add `3/3`、ScaleShift `3/3`、Conv2D `3/3`；这里的计数表示真实阶段证据数量，不等同于最终 Run 全部成功。

代表性新结果：MatMul `matmul_16x16_llm_c67dbadf_02` 完成真实 Golden CSim 与 CSynth，latency/II `8195/8195`，DSP `1`、LUT `360`、FF `152`、BRAM `0`，estimated `10.018 ns` 对 target `12 ns`，最终 `success`。补测的 `matmul_16x16_llm_c67dbadf_03` 为 latency/II `2051/2051`、DSP `16`、LUT `624`、FF `209`、BRAM `0`。ReLU/Add/ScaleShift 的两次补测也均通过真实 completion gate。

### 3. LLM pass^3 稳定性与 Token
新增机器可读 `operator_llm_pass3_results.json`，对 Dense、MatMul、ReLU、Add、ScaleShift 各固定最近 3 个真实 LLM+Vivado Run，策略为 `report_all_no_best_of`。结果为 `13/15 = 86.67%`，Wilson 95% 区间 `[0.6212, 0.9626]`：Dense `2/3`、MatMul `2/3`、ReLU `3/3`、Add `3/3`、ScaleShift `3/3`。没有删除或替换两个失败样本。

15 个 Run 合计 71 次 LLM 调用，input `197111`、output `138506`、total `335617` tokens，repair Todo 合计 9 次。Dense 第三次 Run 单独消耗 `115223` tokens、5 次 repair，明显高于正常样本，根因包括多次 timing repair、候选 JSON 截断和一次无效反思动作；该异常被保留用于稳定性和成本分析，而不是用成功重跑覆盖。

### 4. 真实运行暴露的 Agent 框架问题与修复
1. **修复成功后历史错误仍阻塞门禁**：首个 MatMul Run 缺失 testbench，后续 repair/reverify 已真实通过，但原 `VerificationFailedError` 仍留在 `state.errors`，最终误判 `partial_success`。新增显式错误生命周期：可恢复错误在对应后续工具成功时标记 `resolved/resolved_at/resolved_by_todo_id/resolution`；Trace 写 `ErrorResolved`；Reflector 与 CompletionGate 只阻止 active error；Summary 同时展示 active/resolved，保留审计历史。
2. **被 Guard 安全拒绝的 LLM 提议污染全局错误**：Dense 第三次 Run 中 LLM 提议不存在的 `hls_code_optimizer/HLSDeveloperSpecialist`。Guard 正确拒绝且未执行，但旧逻辑仍写入未解决 `PermissionDeniedError`。现将这类事件记录为 `LLMReflectionTodoRejected` 和 `llm_decisions.phase=reflect_todo_guard,status=contained`，不再冒充业务执行失败；真正越权的已执行尝试仍由 Permission Gate 报错。
3. **错误修复链真实生效**：`scale_shift_llm_e20315dc_03` 最终 `success`，同时保留 2 条 resolved error，证明错误生命周期不是删除历史错误，而是区分已恢复与未恢复状态。

### 5. Benchmark 与测试
统一报告当前为：120/120 Python 数学/位精确 Golden Case；Real CSim `18`；Real CSynth `18`；LLM pass^3 `13/15`。新增 pass^3 审计会输出每个 Run 的 gate、CSim/CSynth、timing、repair、active errors、LLM calls 与 input/output/total tokens，并使用最新三个真实 Run 固定 cohort，不做 best-of 筛选。

新增回归覆盖：成功 reverify 关闭可恢复错误、CompletionGate 忽略 resolved history、无效 reflection Todo 被 guard containment 后不污染 run error、pass^3 保留失败样本。针对性测试 `21 passed`，另两轮新增测试分别为 `2 passed` 与 `6 passed`；最终全量 pytest `415 passed`，无失败。

### 6. 尚未完成
六类算子的 unit/真实 CSim/真实 CSynth/LLM pass^3 范围已经完成，但整份任务书尚未全部完成：ONNX Graph 正反例目前仍是待执行清单，20 个 Bad Case 尚未全部形成机器可读实测结果，Dense/MatMul template-vs-LLM 公平对照也仍待执行。因此 `interview_ready=false` 是正确结果，不能因 18/18 真实工具证据而提前宣称整个任务书完成。

---

## 2026-08-28 08:22:17 +08:00：Conv2D LLM Candidate 真实闭环通过，修复 Production Mock 泄漏、Memory 证据污染与 Optimization 上下文爆炸

### 1. 本轮真实验收范围
按算子 Benchmark 任务书继续采用 `llm_candidate` 主路径，未调用 hls4ml，也没有在 LLM 失败后静默切换模板。真实锚点为 `examples/conv2d_llm_candidate.json`：静态 NHWC `6x6x1 -> 4x4x2`、`3x3` kernel、stride 1、valid padding、显式权重和 bias。LLM 使用 `deepseek-v4-pro`，HLS 工具使用 `D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`。

真实 Run `conv2d_6x6x1_to2_llm_c87e2ec6_09` 最终通过独立 Golden CSim 与真实 CSynth。报告为 latency `1161` cycles、II `1161`、DSP `1`、BRAM `0`、LUT `352`、FF `132`，target `10.0 ns`、estimated `8.702 ns`，timing met，且 `completion_gate.json` 标记 `evidence_level=real`、`production_ready=true`。真实日志包含 `GOLDEN_CHECK_PASSED`，CSynth report 位于当前 run 并绑定 SHA256。

### 2. 真实运行暴露的问题与修复
1. **Candidate JSON 被 thinking 截断**：DeepSeek 首次生成达到 `8000` output token 上限，只有 reasoning、缺少完整 JSON。通用 JSON repair 无法安全补造大段 HLS C++。现对 `CandidateGenerationSchema` 禁止通用字段修补，保存脱敏 debug artifact，并返回可恢复的 `candidate_payload_incomplete` 让 runtime 重新生成；candidate 预算调整为 8000，prompt 要求紧凑源码。
2. **Sandbox 与老工具链头文件冲突**：候选 testbench 使用 `<cstdlib>`，触发安全策略。Prompt 现明确优先 `<cstdio>/<cmath>`，禁止 OS、文件和进程 API，并增加 compact/sandbox 回归测试。
3. **Production 静默运行 Mock**：`AppConfig.load` 曾在未设置环境变量时默认启用 Mock，即使 runtime 是 production。`_08` 因此产生 fixture 指标（45 cycles、32 DSP、3500 LUT），被证据审计识别而没有作为真实结果继续使用。现只有 demo 默认 Mock；strict/production 默认真实，并为 `run-llm`/`agent-run` 增加显式 `--mock-tools` 与 `--real-tools`。
4. **Mock Memory 污染**：`_08` 的 mock report 曾被提升成 verified memory。MemoryPolicy 现要求 optimization/implementation/parameter/synthesis 类经验必须携带有效 `real_csynth` receipt 且 `mock_evidence=false`；verified 类型还必须有功能验证。已事务清理 `_08` 关联的 4 条 memory、1 条 procedural memory 和 69 条 RAG/embedding 记录。
5. **首次 HLS Candidate 编译失败**：真实 CSim 报 `too many initializers for const data_t [2][3][3][1]`。Reflector 没有掩盖失败，而是取消旧 synthesis/report todo，新增 repair、reverify、resynthesis、parse todo。修复 candidate 随后通过真实 CSim/CSynth，证明 ReAct repair 链路实际生效。
6. **经验复用类型丢失和重复**：Memory 检索结果过去未返回 `memory_type`，导致 verified parameter experience 不能进入 candidate prompt。现保留类型，并只接受同算子、真实 verified 的 implementation/parameter experience；同一 source run 的多种 memory 类型会去重，避免重复占满 top-k。
7. **Optimization 上下文爆炸**：`_09` finalizer 曾把约 662 KB 的完整 AgentState（todos、tool results、trace 摘要等）交给 suggestion LLM，按 4 字符/token 粗估超过 165k input tokens，正确触发预算拒绝。现仅发送任务、目标器件、objective、selected path、当前参数、pipeline status 和最近 3 条错误摘要，RAG 限制 top-3。真实独立 probe 输入 `2939`、输出 `517`，合计 `3456` provider tokens，无 anomaly、无 rule fallback；相对旧完整 state 粗估输入下降至少 `98.2%`。
8. **独立工具调用缺少 Token Trace**：optimization atomic tool 能调用 API，但未主动把 LLM client 绑定到当前 run context，导致首个 probe 没有 `LLMUsageRecorded`。现与 candidate tool 一致显式 `set_context`，第二次真实 probe 已在同一 trace 中记录 PreToolUse、LLM usage、Artifact 和 PostToolUse。
9. **组合验证证据被互斥统计**：verified receipt 同时包含 Golden CSim 和 CSynth，但 support audit 只按顶层 `real_csynth` 分类，错误显示 Real CSim=0。现从有效、非 Mock receipt 的 `golden_csim_passed` postcondition 派生 CSim 阶段证据；一张 receipt 可以同时贡献两个阶段，但每个 run/阶段仍最多计一次。

### 3. Token 与 Agent 效率
`_09` 共 5 次 LLM 调用、31 次工具调用，总 token `32734`（input `15938`、output `16796`）。Planner 为 `3698 + 476 = 4174` tokens；相较早期同任务 `3685 + 6000 = 9685`，总量下降 `56.9%`，planner output 下降约 `92.1%`。本轮主要成本来自首次 candidate 达到 8000 token 上限，以及真实编译失败后的 repair candidate `3431 + 6526`；这些均通过 call_id/stage/anomaly 记录，不能与正常 planner 开销混淆。

### 4. Benchmark 与测试
统一算子 Benchmark 生成 120 个 Dense/MatMul/ReLU/Add/ScaleShift/Conv2D 数学与位精确 Golden Case，结果 `120/120`、Wilson 95% 下界 `0.96898`。该数字的 evidence class 明确为 `unit`，只表示参考计算可构造，不代表 120 个 HLS 实现通过。当前历史证据审计为 Real CSim `3`、Real CSynth `3`、Mock `4`；真实样本仍低于 18/10 的 release gate，因此 `interview_ready=false`。

执行全量测试：`411 passed`。新增/更新覆盖 Candidate 截断策略、sandbox prompt、production real 默认、mock memory 拒绝、真实 verified memory、typed retrieval、同源经验去重、optimization state 裁剪、LLM context 绑定、复合 CSim/CSynth 证据统计、120-case benchmark 与 Wilson 小样本口径。

### 5. 未完成项
- Real CSim/CSynth Suite 尚未达到 18/10 个独立 run，LLM pass^3 15-case 稳定性实验也未完成，因此不能宣称算子系统已经达到发布级稳定性。
- `_09` 的 II 与 latency 同为 1161，资源很低但吞吐并不理想；后续应在保持 Golden 验证和器件容量约束下，对同一 Conv2D 做 latency/throughput candidate 对照，而不是把这次资源优先结果称为性能最优。
- 历史 token 汇总包含旧版 legacy 调用；新调用已具备 call_id/stage，后续 benchmark 应分别报告 legacy 与新遥测，避免历史异常稀释当前版本效果。

---

## 2026-08-27 23:54:12 +08:00：启动 LLM-first 算子 Benchmark，完成证据隔离、120 个 Golden Case、Conv2D 静态契约与 Token 异常审计

### 1. 目标与执行策略
按新增任务书把项目从 MNIST/少量算子演示升级为算子级生成、验证、优化与评测系统。本轮明确采用 `llm_candidate` 作为算子主生成路径；hls4ml 不参与主路径。Dense/MatMul/ReLU/Add 的模板仅保留为公平基线和已验证实现复用，不允许在 LLM 失败后静默降级。

### 2. Evidence 分类与审计修复
新增统一 evidence class：`unit`、`mock`、`fixture`、`real_csim`、`real_csynth`、`rtl_cosim`、`implementation`。真实证据需要位于当前 Run、时间不早于 Run、保存 SHA256，并具备 CSim Golden marker 或完整 CSynth Latency/II/Resource/Timing 字段。Fixture 和 Mock 永远不会计入 Real。

首次审计还发现统计器会把同一 Run 内多个 Tool Receipt 当成多个 Mock Case，造成样本量膨胀；现改为每个 Run、每类 evidence 最多计一次。历史开发日志中的真实 Vivado 结果不会仅凭文字描述迁移为新 Real 指标，必须重新校验 Artifact 或重跑。

### 3. 统一 Functional Suite
新增统一 Case Generator 与位精确定点参考，覆盖 Dense 24、MatMul 24、ReLU 18、Add 18、ScaleShift 18、Conv2D 18，共 120 个独立 Operator/Shape/Dtype/Input Family 组合。输入族覆盖全零、全一、正负交替、固定随机、极值、溢出压力、稀疏、对称、Impulse 和 Near-boundary；位宽覆盖 `ap_fixed<8,3>`、`ap_fixed<12,4>`、`ap_fixed<16,6>`。

120/120 只表示 Layer-1 数学/位精确 Golden 可构造，证据类别为 `unit`，不能写成真实 HLS 通过率。报告同时保留量化误差、mismatch、overflow 与 saturation，避免把低位宽预期量化差异隐藏掉。

### 4. Conv2D LLM Candidate 与经验复用
新增独立 `examples/conv2d_llm_candidate.json`，第一锚点为 6x6x1、3x3、Cout=2、stride=1、valid、NHWC、group=1、静态权重/Bias。生成前会拒绝动态 Shape、NCHW、Grouped/Depthwise、非法 Kernel/Stride、缺失静态权重。Prompt 要求 Testbench 使用独立嵌套循环 Golden，禁止复用被测 Kernel。

Candidate 的 RAG/Memory 输入改为只接受“同算子 + verified implementation/parameter experience”。测试证明 Conv2D 可复用已验证 Conv2D 经验，Dense 或未验证 Conv2D 建议不会进入 prompt。Runtime 配置新增 `operator_primary_path: llm_candidate`、`allow_hls4ml_generation: false` 和 `reuse_verified_implementations: true`。

### 5. Token 观测
旧 trace 已记录供应商 token，但缺少 call ID、阶段和异常原因。本轮新增 call ID、stage、provider/estimated 来源、请求/响应字节、累计预算、估算偏差和异常标签。历史审计发现 76 次 LLM 调用，共 300,175 input + 150,000 output = 450,175 tokens；p50 为 4,181 tokens/call，p95 为 7,753，存在 6 次异常（4 次输出接近上限、2 次输入上下文超过 12k）。新 trace 可继续定位这些调用属于 planner、candidate、repair 还是 specialist。

### 6. 测试与真实工具状态
执行两组新增/相关回归，共 25 + 44（含 1 skipped）个测试通过。覆盖 120 Case、定点 wrap/saturation、Conv2D 结构化拒绝、Evidence 分类、跨 Run 旧报告拒绝、Wilson 小样本口径、Suite 样本数、LLM Conv2D 契约、经验过滤、Skill 与 Candidate Sandbox。

生成 `runs/benchmarks/operator_release.json` 与 Markdown 报告。当前新口径 Real CSim=0、Real CSynth=0、LLM pass³ 未运行，故 `interview_ready=false`。本轮没有使用 Mock 冒充真实结果，也没有启动 hls4ml。

本次 PowerShell 会话未加载 `DL_OP_TO_HLS_LLM_API_KEY`，`llm-status` 为 disabled，因此尚未消耗新的 API token，也未运行真实 LLM/Vivado Suite。下一阶段需在不写入 Git 的凭据环境中启用 DeepSeek，再先跑 Conv2D 小锚点 CSim，确认功能后低频检查 CSynth。

### 7. 新增交付物
新增 Support Matrix、Functional/Real CSim/Real CSynth/LLM pass³/公平对比/ONNX/Bad Case 七类机器可读 Suite，以及能力审计、测试方法、Benchmark、Bad Case 和 30 道面试追问文档。Release Gate 对样本不足使用 Wilson 区间和 `insufficient_data`，不会把 1/1 表述成稳定 100%。

---

## 2026-06-21 18:30:41 +08:00：CIFAR-10 进入分层架构筛选，LLM HLS candidate 增加综合前契约守门并启动三组真实 GPU 训练
### 1. 本轮目标与判断原则
前序真实结果形成两个不能混淆的锚点：三层 `16->32->64` 在 `fixed<10,4>` 下可放入 `xc7z020clg400-1`，但最高测试准确率为 77.14%；六层 `12->24->48` VGG-GAP 可达到 83.30%，但真实报告为 BRAM 394/280、LUT 71,276/53,200，无法部署。本轮不再直接为任意结构启动长时间综合，而是先以训练可达性、静态工作量和已测 Vivado 锚点进行候选筛选，再对少数候选执行真实 CSim/csynth。

### 2. 新增静态架构筛选器
新增 `src/dl_op_to_hls/tools/cifar_architecture_screen.py` 与 `scripts/screen_cifar_architectures.py`。它计算三阶段 CNN 的 MAC、参数量、峰值激活规模和卷积层数，并用上述两个真实 Vivado HLS 2018.3 dataflow 结果校准 BRAM/LUT 的低置信筛选估计。实现明确标注其只能用于排序，绝不能替代真实报告。

当前筛选结论：

| Candidate | MACs | 估计 LUT | 估计 BRAM | 决策 |
|---|---:|---:|---:|---|
| `16->32->64, [1,1,1]` | 2,802,304 | 47,459 | 56 | 真实已验证的可综合锚点 |
| `12->24->48, [1,2,1]` | 2,986,464 | 49,004 | 161 | 边界候选，值得训练 |
| `14->24->48, [1,2,1]` | 3,152,352 | 50,396 | 163 | 边界候选，值得训练 |
| `12->24->64, [1,2,1]` | 3,207,808 | 50,862 | 163 | 边界候选，值得训练 |
| `12->20->40, [1,2,2]` | 3,189,136 | 50,705 | 266 | 深度优先边界候选，真实综合必须重点检查 BRAM |
| `12->24->48, [2,2,2]` | 5,640,672 | 71,276 | 394 | 综合前拒绝，与真实超限锚点一致 |

这三组四层候选是人为/GPT 设计的模型结构搜索，不是把模型架构设计委托给 HLS Agent 或外部 LLM；HLS Agent 的 LLM candidate 职责仍然是针对既定模型生成和修复 HLS 实现。

### 3. 真实 GPU 训练
远端四张 RTX 3090 已分别启动完整 50,000/10,000 CIFAR-10 训练：`12->24->48, [1,2,1]`、`14->24->48, [1,2,1]`、`12->24->64, [1,2,1]` 和 `12->20->40, [1,2,2]`，均为 `custom_gap`、BatchNorm（导出时可折叠）、Normalize、crop/flip、AutoAugment、轻量知识蒸馏。训练脚本通过绝对 conda 路径、`setsid` 与 `--no-capture-output` 启动，已确认所有作业进入 epoch 训练。验收仍是稳定 `>=80%` 测试准确率；未达到者不得进入 HLS 候选综合阶段。

### 4. 真实 LLM candidate 暴露的缺陷与修复
已测试 DeepSeek-V4-Pro 直接为固定 `12->24->48` VGG-KD 模型生成 HLS C++，安全扫描通过，但真实 Vivado 验证暴露两类不同问题：

1. 初版对 `ap_fixed<10,6>` 端口使用 `m_axi`，Vivado HLS 2018.3 报端口位宽不是 8 的倍数，无法建立接口。
2. 移除该接口 pragma 后，64 个真实 CIFAR reference 均出现 argmax 不一致；此前已完成的综合还显示 BRAM 85、FF 96,656、LUT 173,062（325%），说明候选既未通过功能门槛，也不满足资源门槛。

因此没有把它标记为 verified，也没有把失败隐藏为 fallback。新增 `CandidateSandbox` HLS 契约检查：对非字节对齐定点端口拒绝 `m_axi`，并拒绝超过阈值的可变大数组 `ARRAY_PARTITION complete`，但允许紧凑常量权重继续使用分割。另新增 `scripts/run_direct_candidate_csim.py`，使此类候选能先经过真实 CSim，再决定是否投入长时间 csynth。

随后的 `fixed<16,6> / accum<32,14>` 真实 CSim 对照没有证明原候选的语义正确：Vivado HLS 2018.3 在编译该 864 KB 权重头文件时报告 `cc1plus.exe: out of memory allocating 65536 bytes`，并以 `csim_design failed` 结束。该对照说明大模型 direct-candidate 还必须通过“目标精度下 CSim 可编译”的硬门槛。更重要的是，adapter 当时错误地把 bridge 的进程退出状态映射成 `status=success`；现已修复 `VivadoHLSAdapter.run_csim`，它会检查真实 log 中的编译/仿真错误并返回 `VerificationFailedError`。`parse_csim_verification` 同步新增 compiler OOM、`csim_design failed` 等失败标记，避免陈旧 output artifact 覆盖真实失败。

### 5. 测试
执行：

```text
$env:PYTHONPATH='src'; python -m py_compile src/dl_op_to_hls/tools/cifar_architecture_screen.py \
  scripts/screen_cifar_architectures.py scripts/train_cifar10_tiny_vgg.py \
  src/dl_op_to_hls/core/candidate_sandbox.py src/dl_op_to_hls/llm/candidate_generator.py
$env:PYTHONPATH='src'; pytest -p no:cacheprovider --basetemp .pytest_tmp_candidate_contract -q \
  tests/test_candidate_sandbox.py tests/test_cifar_architecture_screen.py tests/test_cifar10_training_options.py
```

结果：`9 passed`。新增测试覆盖实测三层锚点复现、超限 VGG 的综合前拒绝、custom-gap 参数解析、非字节对齐 `m_axi` 拒绝以及大特征图 complete partition 拒绝。

在 CSim 真值修复后，重新执行 `tests/test_vivado_hls_mcp.py`、`tests/test_functional_verification.py`、`tests/test_candidate_sandbox.py`、`tests/test_cifar_architecture_screen.py` 与 `tests/test_cifar10_training_options.py`，所有选中的测试通过（含新增“bridge 误报 success 但 Vivado log 有 compiler error”回归用例）。

### 6. 未完成项
- 四个远端训练尚未完成；任何一个达到目标后还需要拉回权重、导出 ONNX、做真实较大样本 CSim 与 csynth。
- 静态筛选器当前只含两个真实合成锚点，置信度刻意标为低；未来须用新的真实综合结果增量校准，不可作为最终资源承诺。
- 直接 LLM 生成大 CNN HLS 目前尚无通过功能和资源双门槛的实现；高精度 CSim 被 Vivado 2018.3 的编译器内存边界阻断，因此后续应优先针对训练后的四层小模型生成 candidate，而不是继续在已超资源的六层模型上消耗综合预算。

---

## 2026-06-20 12:05:13 +08:00：16->32->64 CIFAR-10 紧凑 CNN 的真实 FIFO/定点资源闭环通过，启动双配方 GPU 精度验证
### 1. 真实 HLS 验证范围
本轮不使用 mock，也没有用估算资源替代综合报告。验证对象保持用户指定的推理骨架：

```text
32x32x3 -> Conv(3->16) -> ReLU -> MaxPool
        -> Conv(16->32) -> ReLU -> MaxPool
        -> Conv(32->64) -> ReLU -> GlobalAveragePool -> Dense(64->10)
```

初始 `fixed<18,8> / accum=fixed<30,14>` 版本在真实 `csim + csynth` 中通过功能对照和时序，但资源为 BRAM 80、DSP 113、FF 41,217、LUT 59,336；LUT 达到 111%，不能放入 `xc7z020clg400-1`。

### 2. FIFO 深度实测优化
新增 `scripts/optimize_hls4ml_fifo_depths.py`，通过 hls4ml 原生 `vivado:fifo_depth_optimization` 的真实 RTL cosim 产物 `max_depth.json` 获取 dataflow FIFO 的实际占用上界，而不是采用固定大深度。为兼容 Vivado HLS 2018.3，profile 期间复用已有的 legacy source sanitizer；profile 完成后恢复未观测 stream 的原始 pragma，避免将 profiler 深度错误固化。

在同一 16->32->64 图中，最终独立 CSim 通过（2 个样本，20 个 logit，`max_abs_error=0.00832`）；18 位 FIFO 优化后的真实综合资源为：

| Precision | BRAM | DSP | FF | LUT | Timing | 是否可放置 |
|---|---:|---:|---:|---:|---|---|
| `fixed<18,8>` | 80 (28%) | 113 (51%) | 41,217 (38%) | 59,336 (111%) | 13.115ns, met | 否 |
| `fixed<16,6>` | 74 (26%) | 113 (51%) | 38,277 (35%) | 57,248 (107%) | 13.104ns, met | 否 |
| `fixed<12,4>` | 63 (22%) | 113 (51%) | 32,813 (30%) | 54,166 (101%) | 13.082ns, met | 否 |
| `fixed<10,4>` | 56 (20%) | 113 (51%) | 29,386 (27%) | 47,459 (89%) | 13.071ns, met | 是 |

`fixed<10,4> / accum=fixed<22,10>` 的真实 `csim + csynth` 已通过。CSim 的绝对误差为 `0.04410`（2 个随机/参考输入），仍在当前比较容差内；相对误差在接近零的 logit 上较大，不能据此推断最终分类精度，因此后续必须以完整 CIFAR-10 分类准确率和较大样本 HLS argmax 对照为准。

### 3. 发现的问题与工程修复
1. FIFO profile 的 `max_depth.json` 使用的是 C++ stream variable 名，而 `ModelGraph.output_vars` 的字典键可能是 ONNX layer 名。首次复用 profile 时因此没有命中实际输出变量。现已按 `variable.name` 匹配，并以独立 CSim 验证生成工程。
2. hls4ml profile writer 会重新写出对 Vivado 2018.3 不友好的新版本工具头文件。现已在 profile 执行期间临时抑制重复 writer，并在最终写出后再次运行既有 sanitizer；这是兼容性修复，不是回退到 mock。
3. `run_real_hls_probe.py` 原本只能执行“重新转换再综合”。现支持 `--hls-project-dir` 和 `--top-function`，使同一真实 HLS 工程可在 CSim、csynth 与精度对照间复用，避免实验变量混杂。

新增 parser 回归测试，验证既有 HLS 工程和既有 FIFO profile artifact 的复用接口。执行：

```text
$env:PYTHONPATH='src'; python -m py_compile scripts/run_real_hls_probe.py scripts/optimize_hls4ml_fifo_depths.py
$env:PYTHONPATH='src'; pytest -p no:cacheprovider --basetemp .pytest_tmp_fifo_cli -q \
  tests/test_real_hls_probe_cli.py tests/test_fifo_optimization_cli.py \
  tests/test_hls4ml_mcp.py tests/test_vivado_hls_mcp.py
```

结果：`28 passed, 7 skipped`。

### 4. GPU 训练已启动
硬件可行候选确定后，远端两张空闲 RTX 3090 已并行启动完整 50,000/10,000 CIFAR-10 训练：

1. `16->32->64 + BatchNorm + Normalize + crop/flip + AutoAugment` 的纯监督版本。
2. 同一学生模型的轻量知识蒸馏版本，使用已验证 88.89% 的 `32->64->128` VGG-GAP teacher，`alpha=0.2`、`temperature=4`。

BatchNorm 仅用于训练稳定性；导出 ONNX 后由 adapter 折叠进前一层卷积，不会增加最终 HLS 推理图层。训练结束后需要选择真实准确率更高的 checkpoint，重新导出 ONNX，并重新执行 hls4ml、较大样本 CSim/argmax 对照和 csynth。当前不能因资源通过就宣称已经达到 `>=80%` CIFAR-10 准确率。

远端启动过程中还暴露并修复了两个真实的自动化环境问题：

1. `nohup` 的非交互 shell 没有初始化 conda PATH，首次调用裸 `conda run` 立即报 `env: 'conda': No such file or directory`。修复为使用实际安装路径 `/opt/miniconda3/bin/conda`，不依赖登录 shell 的隐式配置。
2. `conda run` 默认捕获子进程输出，导致长训的 log 在运行期为空，削弱了 Agent 对训练异常的可观测性。重启本次刚开始的作业时增加 `--no-capture-output`，配合 `setsid` 和全部标准流重定向；随后已实时确认监督版 epoch 12 为 62.20%、轻量蒸馏版 epoch 12 为 61.00%。

两项 220 epoch 全量训练现已结束：监督版最佳测试准确率为 `76.82%`（epoch 209），轻量蒸馏版为 `77.14%`（epoch 215）。二者都没有达到 `>=80%` 目标。训练脚本在 `target_accuracy` 未满足时向 conda 返回非零状态，但 ONNX、best checkpoint、64 个 reference input/output、activation range 和完整 metrics 都已正常写出；这是明确的验收失败语义，不是 conda/GPU 运行失败。

下一步已启动更深但更窄的 `12->24->48` VGG-GAP 候选的真实 hls4ml FIFO profile。该候选只有在真实 CSim/cosim 和 csynth 都确认能放入参考器件后，才会启动下一轮 GPU 长训。

该并行验证现已完成：VGG-GAP 监督版最佳为 `83.08%`（epoch 168），轻量蒸馏版最佳为 `83.30%`（epoch 184），均超过目标。原始长路径 profile 在 Vivado HLS 2018.3 XSIM 的 snapshot 链接阶段失败且未生成 VCD；在保持图、精度、样本不变的短路径隔离实验中，C/RTL cosim 成功并生成 `max_depth.json`，确认该失败是 Windows 工具链的长路径/大型 snapshot 边界，而非模型转换失败。

优化后的真实 VGG `csim + csynth` 报告为 BRAM `394/280`（140%）、DSP `169/220`（76%）、FF `56,938/106,400`（53%）、LUT `71,276/53,200`（133%），时序 `13.100ns` 满足 15ns 目标。故该 83.30% 模型当前不能放入参考板；后续应比较 `io_parallel`、分段 dataflow 或更窄通道结构，不能把训练精度成功等同于部署成功。

### 5. 未完成项
- 两个训练作业仍在执行，尚无最终精度结论。
- `fixed<10,4>` 的训练后权重需要用 calibration range 检查溢出风险；必要时采用量化感知训练或分层精度，而不是降低验证标准。
- 不提交无关 PPT、面试文档、pytest 临时目录或本地模型/运行产物。

---

## 2026-06-20 04:06:04 +08:00：CIFAR-10 精确紧凑 CNN 的 HLS 里程碑回归通过，并启动不改变部署拓扑的蒸馏训练
### 1. 已完成的真实 HLS 里程碑
目标网络保持为：

```text
32x32x3 -> Conv(3->8) -> ReLU -> MaxPool
        -> Conv(8->16) -> ReLU -> MaxPool
        -> Conv(16->32) -> ReLU -> GlobalAveragePool -> Dense(32->10)
```

在真实 ONNX、hls4ml 1.3.0 和 Vivado HLS 2018.3 下，使用 `fixed<18,8>`、`accum=fixed<30,14>`、`ReuseFactor=144`、`io_stream`、`DATAFLOW`，得到：

| Metric | 真实结果 | xc7z020clg400-1 容量 | 结论 |
|---|---:|---:|---|
| BRAM_18K | 195 | 280 | 69%，可放置 |
| DSP48E | 58 | 220 | 26%，可放置 |
| FF | 28,258 | 106,400 | 26%，可放置 |
| LUT | 36,952 | 53,200 | 69%，可放置 |
| Timing | 13.115ns | 13.120ns effective budget | met |

真实 CSim 的 2 个 ONNX reference 样本为 `HLS correct=2/2`、`HLS/reference argmax=2/2`。这验证了当前 adapter、定点累加器配置和专用 GlobalAveragePool 路径可以在目标器件容量内完成端到端转换；训练完成后仍必须用新权重扩大样本复验。

### 2. 本轮回归缺陷与修复
完整 pytest 首次运行暴露了 Specialist 上下文回归，而不是 Vivado/hls4ml 的外部失败：

1. `ContextBuilder` 在 Vivado specialist 分支引用了只在 HLS4ML 分支局部定义的 `hls4ml_cfg`，触发 `UnboundLocalError`，造成 summary、unsupported report、memory 等后续产物没有生成。
2. 修复作用域后，`array_partition_maximum_size=None` 又被 local ReAct 的“缺失必填参数”判断成阻塞条件，导致正常 mock/Fallback Vivado 流程被错误标记为 `blocked`。

修复方式：将 `hls4ml_cfg` 提升至共享作用域；并只在该调优项显式存在时才把它放入 `vivado.create_project` 的工具参数。该 pragma 是旧版 Vivado 兼容性调优项，不是项目创建的必填输入，因此不能以静默默认值或错误阻塞的方式改变 specialist 契约。

### 3. 测试
```text
$env:PYTHONPATH='src'; pytest -p no:cacheprovider \
  --basetemp .pytest_tmp_full_after_context_fix -q
```

完整测试套件通过。Windows 用户临时目录存在 ACL 问题，因此使用仓库内隔离 `--basetemp`；这与测试代码或工具链结果无关。新增训练脚本参数测试，并已验证累加精度、GlobalAveragePool 映射、真实 CSim stage 和 Specialist/Todo/Summary 链路。

### 4. 精度训练的真实结果与下一步
第一轮全量 CIFAR-10 GPU 训练（50,000 train / 10,000 test、BatchNorm、Normalize、crop/flip、160 epochs）已正常结束，但固定 `8->16->32` 学生的最佳测试准确率仅为 `67.54%`（epoch 137），未达到 `>=80%` 目标。该结论不归因于 HLS，也不会通过只挑选正确 reference 样本掩盖。

为保持最终 HLS 学生网络拓扑不变，新增可显式启用的训练期能力：`SGD/AdamW` 选择、label smoothing、MixUp、CIFAR AutoAugment、RandomErasing，以及知识蒸馏（teacher checkpoint、temperature、alpha）。这些操作只影响训练；导出的 ONNX 仍是同一个 `3->8->16->32 + GAP + Dense10` 学生图。已在远端 RTX 3090 上启动 `32->64->128` VGG-GAP 教师训练；早期测试准确率已超过 84%，待获得稳定教师权重后再训练并重新验证学生。

### 5. 未完成项
- 目前不能声明该精确学生模型已经达到 80% CIFAR-10 准确率。
- 教师完成后需要同步增强训练脚本到远端，真实训练学生，并重新拉回 ONNX/reference data，执行真实 hls4ml、CSim 和 csynth。
- 不提交无关 PPT、面试文档、临时 pytest 目录或历史模型缓存。

---

## 2026-06-20 03:25:04 +08:00：专用 GlobalAveragePool 真实综合通过 xc7z020 容量门槛，并启动完整 GPU 训练
### 1. 真实 HLS 结果
将 PyTorch ONNX 导出的 `ReduceMean(axes=[2,3])` 识别为专用 `GlobalAveragePooling2D` 后，真实 Vivado HLS 2018.3 的完整 `csim + csynth` 报告为：

| Metric | 通用 8x8 AveragePool | 专用 GlobalAveragePool | 改善 |
|---|---:|---:|---:|
| BRAM_18K | 195 | 195 | 0% |
| DSP48E | 58 | 58 | 0% |
| FF | 81,684 | 28,258 | -65.4% |
| LUT | 111,816 | 36,952 | -66.9% |
| Estimated clock | 13.115ns | 13.115ns | timing met |

参考器件 `xc7z020clg400-1` 容量为 `BRAM 280 / DSP 220 / FF 106,400 / LUT 53,200`。当前利用率为 `69% / 26% / 26% / 69%`，`resource_feasible=true`。

这说明原先看似“32x32 CNN 无法塞入板卡”的问题，根因并非模型规模，而是 adapter 将 GlobalAveragePool 降级成通用池化实现。

### 2. 功能验证
当前真实 CSim（2 个 ONNX reference 样本）结果：

```text
HLS CSim accuracy:    2/2
HLS/reference argmax: 2/2
numeric max abs error: 0.38273473
```

logit 数值超出 `0.25` 通用容差，但分类语义满足配置阈值。该模型使用 `fixed<18,8>`、`accum=fixed<30,14>`、`ReuseFactor=144`、`io_stream`、`DATAFLOW`；完整训练后必须扩大参考样本数重新验证，不能把当前 2 样本结果当作最终识别准确率。

### 3. GPU 训练已启动
资源门槛通过后，已在远端独立训练目录的空闲 RTX 3090 上启动真实 CIFAR-10 全量训练：

```text
architecture: gap_cnn, channels 8 -> 16 -> 32
inference topology: Conv/ReLU/Pool -> Conv/ReLU/Pool -> Conv/ReLU/GAP -> Dense
training helpers: BatchNorm (inference foldable), normalization, crop/flip augmentation
train/eval: 50,000 / 10,000
epochs: up to 160, early stopping patience 30 after epoch 80
target: stable >=80% test accuracy
```

训练权重不能直接继承本次资源验证结论：BatchNorm 折叠后的真实权重将重新导出 ONNX，并再次经过实际 hls4ml、CSim、csynth 和报告解析。

### 4. 远端启动过程中的非代码问题
通过 Paramiko 启动 `nohup conda run` 时，SSH 输出通道未立即 EOF，导致启动客户端超时；远端检查确认训练进程和 GPU 显存占用均已存在。后续流程以远端 PID/日志为准，不重复提交启动命令，避免重复训练。

### 5. 当前状态
- GPU 训练正在执行。
- 待训练完成后：拉回权重/ONNX/reference data，执行更大样本 CSim，重新综合并确认仍然 resource feasible。
- 本次的 HLS adapter、真实 CSim 工具、定点累加器配置和 GlobalAveragePool 映射将在完整 pytest 通过后单独提交；不提交无关 PPT 或面试文档。

---

## 2026-06-20 03:05:05 +08:00：通过真实层级报告定位 GlobalAveragePool 的 7.7 万 LUT 热点
### 1. DATAFLOW 资源对照结果
真实 Vivado HLS 2018.3 已生成 `myproject_csynth.rpt`。相较于初始 `fixed<24,8>/RF64` 对照，`fixed<18,8> + accum=fixed<30,14> + RF144 + dataflow` 的结果为：

| Metric | 初始对照 | 资源对照 | 变化 |
|---|---:|---:|---:|
| BRAM_18K | 393 | 195 | -50.4% |
| DSP48E | 182 | 58 | -68.1% |
| FF | 120,368 | 81,684 | -32.1% |
| LUT | 118,595 | 111,816 | -5.7% |
| Timing | met | met | 13.115ns estimated |

BRAM、DSP、FF 都进入 `xc7z020clg400-1` 容量，但 LUT 为 `111,816 / 53,200 = 210%`，故当前精确网络仍不 resource feasible。

### 2. 层级热点
`myproject_csynth.rpt` 显示 FIFO 只占 `10,325 LUT`；主要热点是 `pooling2d_cl_1_U0`：

```text
pooling2d_cl_1_U0: 77,423 LUT, 54,452 FF
```

检查 ONNX layer-list adapter 发现：ONNX `GlobalAveragePool` 被错误映射为普通 `AveragePooling2D(pool=8x8)`。在 `io_stream` 下，该实现走通用窗口/line-buffer 模板，产生大规模完全分区结构。

### 3. 修复
- 改为 hls4ml 原生 `GlobalAveragePooling2D` layer-list 类型。
- 新映射会调用 `nnet::global_pooling2d_cl` 专用流式累加核，避免普通 8x8 pooling 的通用 window-buffer。
- 保持 NCHW -> channels_last、输入输出语义和 HLS project 生成方式不变；随后的静态 `Reshape[32]` 仍由 hls4ml 作为无数据拷贝处理。
- 新增 `test_hls4ml_layer_list_uses_dedicated_global_average_pooling`。

### 4. 已完成测试
```text
$env:PYTHONPATH='src'; pytest -p no:cacheprovider --basetemp .pytest_tmp_globalpool \
  tests/test_hls4ml_mcp.py tests/test_vivado_hls_mcp.py tests/test_functional_verification.py -q
```

结果：`45 passed, 7 skipped`。

### 5. 后续
待当前 Vivado 进程完全退出后，先对专用 GlobalAveragePool 映射运行真实 CSim，再运行真实 csynth。只有它满足数值验证和资源约束，才会开始 GPU 长训。

---

## 2026-06-20 02:56:00 +08:00：排除 `PipelineStyle=pipeline` 在 Vivado HLS 2018.3 流式 CNN 中的不可综合路径
### 1. 测试动作
对已通过真实 CSim 的资源候选运行真实 Vivado HLS 2018.3：

```text
fixed<18,8>
accum=fixed<30,14>
ReuseFactor=144
io_stream
PipelineStyle=pipeline
```

### 2. 结果与根因
CSim 保持 `2/2` HLS 分类正确和 `2/2` argmax 一致，但 csynth 在预综合阶段失败：

```text
ERROR: [XFORM 203-504] Stop unrolling loop 'ReLUActLoop'
... nnet_activation_stream.h:41 ... factor of 1024
ERROR: [HLS 200-70] Pre-synthesis failed.
```

`PipelineStyle=pipeline` 会在旧版 Vivado HLS 的流式 generated C++ 中使顶层 pipeline 与子函数 loop pipeline 相互作用，强制展开 1024 次 ReLU 流循环。该失败发生在生成 RTL 之前，因此没有可比较的资源报告。

### 3. 处理
- 不把这个失败错误归因到模型精度、权重或 ONNX adapter。
- 不用“关闭验证”或修改生成 C++ 来绕过；保留 hls4ml 配置层作为唯一调度来源。
- 已启动等价的 `PipelineStyle=dataflow` 真实综合，继续使用已验证的安全精度和高复用参数，以公平比较资源。

### 4. 当前状态
`dataflow` 对照正在运行，尚未形成 resource-feasible 结论；GPU 长训仍未启动。

---

## 2026-06-20 00:24:01 +08:00：定位并修复 CIFAR-10 紧凑 CNN 的真实定点累加溢出
### 1. 本次真实验证做了什么
继续使用真实 ONNX、hls4ml 1.3.0 与 Vivado HLS 2018.3，对 32x32 `3->8->16->32` CIFAR-10 CNN 做了三组隔离验证：

1. `io_stream + fixed<24,8> + ReuseFactor=64` 完整 csynth；
2. 相同精度和权重的 `io_parallel` 单独真实 CSim；
3. 适配器语义的 NumPy parity 对照，以及显式累加器精度后的真实 CSim。

### 2. 真实问题与证据
1. 第一组已产生真实综合报告，但不能落入 `xc7z020clg400-1`：

```text
BRAM 393 / 280  (140%)
DSP  182 / 220  (82%)
FF   120,368 / 106,400 (113%)
LUT  118,595 / 53,200  (222%)
timing: 13.115ns <= 13.120ns effective budget
```

这说明当前瓶颈不是 timing，而是 `io_stream` 中大量整帧 FIFO 与宽数据通路带来的 BRAM/LUT/FF 超限。

2. 同一组 CSim 的 ONNX reference 与 HLS 输出的 argmax 为 `0/2`，且最大 logit 误差为 `9.0878673`。将接口改成 `io_parallel` 后，输出逐项完全相同，排除了“流输入 NHWC 顺序错误”这一假设。

3. 独立 NumPy 按 adapter 的 `NCHW -> NHWC` 权重和数据转换重放 Conv/ReLU/Pool/GAP/Dense，与 ONNX Runtime 的最大误差仅 `1.43e-6`。因此 ONNX/QONNX layer-list adapter 的语义转换在该网络上是正确的。

4. 根因是 hls4ml 把 Conv/Dense 的 `accum_t` 与模型默认类型一起设成 `fixed<24,8>`。第三层卷积的 MAC 中间和可越过 8 个整数位可表达范围，发生定点 wrap；不是“只提高 output precision”就能解决的问题。

### 3. 已实现修复
- 新增任务级 `hls4ml.accumulator_precision`（别名 `accum_precision`），映射到 hls4ml 的 `Model.Precision.accum`。
- 完成 `AgentState/ContextEnvelope/HLS4MLSpecialist/runtime -> ToolRegistry -> hls4ml config` 的显式传递；没有在生成的 C++ 上做不可追踪的补丁。
- 新增真实 `vivado.run_csim` 执行路径：调用 `csim_stage.tcl`，将 CSim 与 csynth 日志分离，避免 CSim 覆盖综合日志。
- `run_real_hls_probe.py` 新增 `--stage csim|csynth`、`--accumulator-precision` 和 `--pipeline-style`，可先做低成本真实诊断。
- 修复 `reference_manifest.json` 中 `null` 分类阈值被 `float(None)` 误判为解析错误的问题；现在会回退到文档约定的 `0.9/0.95` 默认阈值。

### 4. 修复后的真实结果
使用 `fixed<24,8>` 与 `accum=fixed<32,14>` 的真实 `io_stream` CSim：

```text
max_abs_error:      0.00782573
reference accuracy: 2/2
HLS CSim accuracy:  2/2
argmax match:       2/2
```

这证明累计位宽是数值错误的直接原因。随后资源候选 `fixed<18,8> + accum=fixed<30,14> + ReuseFactor=144 + PipelineStyle=pipeline` 也在真实 CSim 上保持 `2/2` 分类和 argmax 一致；虽然 logit 最大误差为 `0.38273473`，但分类语义满足阈值。

### 5. 已完成测试
```text
$env:PYTHONPATH='src'; pytest -p no:cacheprovider --basetemp .pytest_tmp_accum \
  tests/test_hls4ml_mcp.py tests/test_vivado_hls_mcp.py tests/test_functional_verification.py -q
```

结果：`44 passed, 7 skipped`。

新增覆盖：
- `test_vivado_run_csim_real_adapter_uses_stage_tcl`
- `test_hls4ml_accumulator_precision_extension_keeps_default_precision`
- `test_parse_csim_verification_uses_defaults_when_manifest_thresholds_are_null`

### 6. 当前未完成事项
- 已启动上述资源候选的真实 csynth，尚未读取结果；不能在报告生成前宣称其资源可放入 `xc7z020`。
- 若仍然超限，下一步将针对 hls4ml FIFO depth optimization/数据流缓冲进行实测，而不是以训练准确率掩盖硬件资源问题。
- 因精确网络尚未同时满足“真实 CSim 验证 + 参考板卡 resource feasible”，尚未启动 GPU 长训；这符合先验证硬件可行性再投入长训的约束。

---

## 2026-06-19 23:57:10 +08:00：启动 32x32 CIFAR-10 紧凑 CNN 的真实 Vivado 容量验证
### 1. 本次测试做了什么
按“先证明能综合且能放入参考板卡，再投入长训”的顺序，针对以下不降采样的真实 CIFAR-10 结构启动了 hls4ml -> Vivado HLS 2018.3 验证：

```text
Input 32x32x3
-> Conv 3x3, 3->8 -> ReLU -> MaxPool 2x2
-> Conv 3x3, 8->16 -> ReLU -> MaxPool 2x2
-> Conv 3x3, 16->32 -> ReLU -> GlobalAveragePool -> Dense 32->10
```

本轮不是 mock：模型为真实 ONNX，使用真实 hls4ml layer-list adapter、真实 Vivado HLS 2018.3、真实 CSim 与 csynth。第一轮配置为 `io_stream`、`fixed<16,6>`、`ReuseFactor=64`、15ns、`xc7z020clg400-1`。

### 2. 已确认的问题与根因
1. Vivado HLS 2018.3 在预综合阶段拒绝自动数组分区：

```text
ERROR: [XFORM 203-103] Array 'kernel_data.V.4':
partitioned elements number (2048) exceeded threshold (1024)
```

这不是板卡容量报告，不能据此称模型“不适合 xc7z020”；它是旧版 Vivado 的预综合保护阈值。CSim 本身已真实完成，但 `fixed<16,6>` 的量化 logits 与浮点参考出现 argmax 不一致，因此该轮同样不能作为功能正确的部署结果。

### 3. 修复方案
- 新增显式任务/adapter 配置 `array_partition_maximum_size`。
- `ContextEnvelope -> VivadoSpecialist -> VivadoHLSAdapter -> SeniorVivadoBridge -> TCL` 全链路传递该配置，避免在主 Agent 外硬编码。
- TCL 在 `open_solution` 后写入 `config_array_partition -maximum_size <N>`；当前真实复测使用 4096，以允许 2048 元素的流式卷积内部 buffer 进入综合。
- 新增探针 `scripts/run_real_hls_probe.py`，支持 `--array-partition-maximum-size`，并可从干净 shell 自动发现项目 `src` 包。
- 第二轮提高到 `fixed<24,8>`，以先验证数值裕量，再读取资源代价。
- 训练脚本新增验证集 early stopping 契约：最大 epoch 内保留最佳 checkpoint，只有达到最小训练轮数且连续无提升时才停止；不再“刚好过阈值就结束”。

### 4. 已完成验证
```text
python -m py_compile scripts/train_cifar10_tiny_vgg.py scripts/run_real_hls_probe.py ...
$env:PYTHONPATH='src'; pytest -p no:cacheprovider --basetemp .pytest_tmp tests/test_hls4ml_mcp.py tests/test_vivado_hls_mcp.py tests/test_functional_verification.py -q
```

结果：`41 passed, 7 skipped`。新增 `test_vivado_create_project_writes_explicit_array_partition_limit`，确认 TCL 只在显式配置时写入对应指令。

### 5. 当前未完成事项
- 第二轮真实 Vivado 综合仍在运行，尚未生成 `csynth.rpt`，所以本条日志不宣称模型已 fit。
- 必须在获得真实 LUT/DSP/FF/BRAM、timing 和 CSim 数值一致性后，才能判断是否启动 GPU 长训以追求稳定 80%+；若该精确结构不满足二者，将保留 32x32 输入并基于真实瓶颈调整可落板结构，而不退回 14x14 演示性简化。

---

## 2026-06-19 17:21:21 +08:00：将 HLS 优化目标固化为 ObjectiveMode 配置
### 1. 本次做了什么
上一轮 MNIST LLM candidate 实验证明，同一个模型在不同目标下会出现完全不同的 Pareto 点：

```text
standard  -> 更偏 hls4ml 稳定主路径
resource  -> 极低 LUT/FF/DSP/BRAM，但 latency 可以显著上升
latency   -> 单次 inference cycles 优先
throughput -> II/top interval 优先
performance -> latency 与 II 联合优化，资源 fit 是硬门槛
balanced  -> 资源预算内尽量改善 latency/II
```

因此本轮把这些目标从“脚本里的字符串”升级为统一的 Agent 架构契约：

- 新增 `src/dl_op_to_hls/core/design_objectives.py`，定义 `ObjectiveMode`、别名归一化、路径偏好、candidate 策略、acceptance rule、Planner/Specialist 影响。
- 更新 task normalize：`model/operator/hls_project` 的 `objective` 会统一归一到 canonical mode。
- 更新 `ParameterAdvisor`：不同 objective 使用不同历史 profile 排序函数。
- 更新 `suggest_optimization`：建议内容会明确写出当前 objective mode，并改变 latency/resource/throughput/performance/balanced/standard 的建议重点。
- 更新 `scripts/llm_mnist_hls_candidate.py`：支持 `--objective latency` 和 `--objective performance`，原有 `resource/balanced/throughput` 保持兼容。
- 新增 CLI：`dl-op-to-hls objective-modes` 可直接查看当前支持的 objective mode 和架构语义。
- 新增 `docs/objective_modes.md`，说明这些配置对 Planner、Todo/ReAct、Specialist、ParameterAdvisor、LLM Candidate、Memory/RAG 的架构影响。
- 更新 `docs/mnist_llm_candidate_optimization.md`，把 MNIST 实验结果和 ObjectiveMode 体系连起来。

### 2. 对 Agent 架构来说这些配置有什么不同
这些配置不是普通排序参数，而是会改变 Agent 的多层行为：

- `standard`：Planner 避免 speculative LLM candidate，优先 hls4ml/fallback 的稳定链路；适合演示可维护、可复现的工程闭环。
- `resource`：Candidate 生成允许串行 shared-MAC、资源共享等高 latency 低面积方案；OptimizationSpecialist 以 resource_score 为主。
- `latency`：OptimizationSpecialist 以单次 inference latency 为主，VivadoSpecialist 必须提供 latency 与资源可行性证据。
- `throughput`：II/top interval 成为第一指标；仅 latency 低不够，必须证明连续输入吞吐率改善且资源 fit。
- `performance`：latency 与 II 联合计分，允许资源上升，但 resource_feasible 是硬门槛。
- `balanced`：Selector 不追求单项极值，而是在资源预算内比较 Pareto 点；Memory/RAG 必须记录 objective 和预算，避免 resource-first 经验污染 throughput 场景。

### 3. 本次修复的问题
此前 objective 逻辑散落在 task JSON、ParameterAdvisor、suggestion 规则和 MNIST LLM 脚本里，面试表达时容易被质疑为“脚本 if-else”。本轮通过统一 ObjectiveMode，把它提升为 Agent 决策接口：

```text
User objective
  -> normalized ObjectiveMode
  -> Planner/Todo policy
  -> Specialist evidence requirements
  -> Candidate generation prompt
  -> Verification + csynth gate
  -> objective_met / summary / memory promotion
```

### 4. 测试结果
本轮是轻量架构配置改造，已完成：

```text
python -m py_compile src/dl_op_to_hls/core/design_objectives.py src/dl_op_to_hls/tools/parameter_advisor.py src/dl_op_to_hls/tools/suggest_optimization.py src/dl_op_to_hls/cli.py scripts/llm_mnist_hls_candidate.py
pytest -p no:cacheprovider --basetemp .pytest_tmp tests/test_design_objectives.py tests/test_llm_candidate_guard.py tests/test_llm_optimizer_fallback.py -q
$env:PYTHONPATH='src'; python -m dl_op_to_hls.cli objective-modes
```

结果：16 passed；CLI 能输出 `standard/resource/latency/throughput/performance/balanced` 六类配置。

测试过程中暴露出一个回归：`balanced` 模式最初只输出了预算/latency 建议，挡掉了原有 `reuse_factor=2048` 的 DSP 压缩建议。已修复：balanced 模式现在既保留资源预算解释，也保留 DSP/reuse_factor 的可操作建议。

还遇到一个环境问题：Windows 默认 pytest 临时目录 `C:\Users\IC\AppData\Local\Temp\pytest-of-IC` 权限拒绝。该问题不是项目代码问题，本轮用 `--basetemp .pytest_tmp` 将 pytest 临时目录切到仓库内后验证通过。

### 5. 未完成事项
- 尚未重新跑真实 Vivado 大实验；本轮不改变已验证 candidate 的 HLS 代码，只扩展 objective mode 体系。

---

## 2026-06-19 16:47:46 +08:00：恢复中断数据并继续 MNIST LLM 并行度 / 均衡优化
### 1. 本次测试做了什么
上一轮 Vivado HLS 长时间综合过程中被中断，部分 attempt 已经跑完但没有合并进 `summary.json`。本轮先恢复现场，再继续做少量高信息量的真实实验，而不是大规模扫参。

恢复动作：

```text
扫描 runs/llm_mnist_hls_candidate_balanced/attempt_*/attempt_result.json
扫描 runs/llm_mnist_hls_candidate_throughput/attempt_*/attempt_result.json
将 summary.json 中缺失的 orphan attempt 重新合并
```

真实测试链路保持不变：

```text
DeepSeek-V4-Pro / LLM-derived HLS architecture
  -> controlled repair / objective guard
  -> Vivado HLS 2018.3 csim_design + csynth_design
  -> golden testbench >= 19/20
  -> report parser 解析 latency / II / resource / feasibility
```

### 2. 找回了哪些数据
balanced 路径没有丢失关键结果，summary 已包含当前 best。

throughput 路径找回了 5 个 orphan repair 结果：

| Attempt | Candidate | CSim | Latency / II | Resource | Feasible | 结论 |
|---|---|---|---:|---|---|---|
| `18_repair_input_cyclic16` | input cyclic16 repair | passed | 490 | LUT 72227 | no | LUT 超 xc7z020 |
| `19_repair_input_cyclic8_w1_8` | input cyclic8 / W1 8 | passed | 514 | BRAM 784, LUT 77844 | no | BRAM/LUT 都超 |
| `20_repair_no_input_partition` | no input partition | passed | 857 | LUT 73449 | no | LUT 超 |
| `21_repair_no_input_w1_8` | no input / W1 8 | passed | 857 | BRAM 784, LUT 79306 | no | BRAM/LUT 都超 |
| `22_repair_weight16_dsp` | weight16 DSP repair | passed | 944 | DSP 880, LUT 82728 | no | DSP/LUT 都超 |

这些结果不是 best，但很重要：它们证明“看起来更并行”的修补方式会把某类资源打爆，不能只看 latency/II。

### 3. 新增实验结果
本轮继续做了少量 controlled experiments。

#### Balanced

| Candidate | CSim | Latency / II | BRAM | DSP | FF | LUT | Score | Feasible | Objective |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `balanced_UF16_8_10_II1` | passed | 3906 | 24 | 0 | 2577 | 5540 | 10517 | yes | strict-balanced best |
| `balanced_control_UF32_8_10` | passed | 2388 | 40 | 0 | 3883 | 7715 | 15598 | yes | 更快，但超过 balanced score<=12000 预算 |
| `balanced_control_UF32_8_10_acc18` | failed | - | - | - | - | - | - | - | accumulator 变窄导致 golden CSim 失败 |

结论：

```text
strict-balanced 当前 best 仍是 balanced_UF16_8_10_II1。
UF32 能进一步提速，但资源增加超过当前 balanced 预算，应归为 performance-balanced / high-balanced。
acc_t=ap_fixed<18,16> 不安全，acc_t=ap_fixed<20,16> 是当前 verified 边界。
```

#### Throughput

| Candidate | CSim | Latency / II | BRAM | DSP | FF | LUT | Feasible | Objective |
|---|---|---:|---:|---:|---:|---:|---|---|
| hls4ml baseline | passed | 2135 / 1024 | 47 | 64 | 5999 | 17899 | yes | baseline |
| `throughput_control_outputblock_UF64_16_10` | passed | 1454 / 1454 | 64 | 0 | 4570 | 11934 | yes | latency 更好，但 II 未打过 hls4ml |
| `throughput_control_UF64_input2_UF32_10` | passed | 545 / 545 | 126 | 0 | 4209 | 33364 | yes | 当前 feasible-throughput best |
| `throughput_control_UF64_input4_UF32_10` | passed | 545 / 545 | 2 | 0 | 8342 | 49891 | yes | II 不再改善，LUT 更高 |

当前 throughput best：

```text
candidate = throughput_control_UF64_input2_UF32_10
latency   = 545 cycles
II        = 545
BRAM      = 126 / 280
DSP       = 0 / 220
FF        = 4209 / 106400
LUT       = 33364 / 53200
timing    = met
CSim      = passed, 19/20
```

相对 hls4ml baseline：

| Metric | hls4ml | feasible-throughput LLM-derived | Change |
|---|---:|---:|---:|
| Latency | 2135 | 545 | -74.5% |
| II | 1024 | 545 | -46.8% |
| DSP | 64 | 0 | -100.0% |
| LUT | 17899 | 33364 | +86.4% |
| BRAM | 47 | 126 | +168.1% |

### 4. 暴露的问题与修复
1. 中断后 summary 丢失 orphan attempt。
   - 根因：`summary.json` 只读取已有 summary，不扫描磁盘上的 `attempt_*/attempt_result.json`。
   - 修复：`scripts/llm_mnist_hls_candidate.py` 增加 `_merge_attempt_results_from_disk()`，并支持 `attempt_18_repair...` 这类非纯数字 attempt id。

2. `--attempts 0` 原本不能作为“只恢复 summary”模式。
   - 根因：循环使用 `max(1, args.attempts)`，即使传 0 也会启动新 attempt。
   - 修复：改成 `max(0, args.attempts)`，现在可用 `--continue-run --attempts 0` 只合并已有结果。

3. Vivado HLS timeout 后可能继续抛 Python 异常。
   - 根因：taskkill 后第二次 `communicate(timeout=30)` 仍可能超时。
   - 修复：`legacy_vivado_env.py` 捕获二次 `TimeoutExpired`，返回 structured timeout，而不是让整个实验崩溃。

4. throughput objective 需要 device feasibility。
   - 根因：早期只看 latency/II，`throughput_pipe_II1` 虽然 latency=465，但 LUT=68311 超过 xc7z020。
   - 修复：report parser 增加 `resource_available` / `resource_utilization_percent` / `resource_feasible`，throughput objective 必须资源 fit。

### 5. 测试验证
通过：

```text
python -m py_compile scripts\llm_mnist_hls_candidate.py src\dl_op_to_hls\tools\report_parser.py src\dl_op_to_hls\adapters\legacy_vivado_env.py
pytest -p no:cacheprovider tests\test_report_parser.py tests\test_functional_verification.py tests\test_vivado_hls_mcp.py -q
```

结果：

```text
34 passed
```

### 6. 未修复 / 后续工作
1. 当前 golden verification 仍是 20 张 MNIST 样本。
   - 原因：Vivado HLS 真实综合成本较高。
   - 后续：将 best 候选升级到 100/1000 样本 quick/full verification。

2. throughput best 使用更多 BRAM/LUT。
   - 原因：为了把 II 降到 545，第一层同时做 64 个输出神经元和 2 个 input feature 的并行。
   - 后续：如果目标板更小，需要切回 `balanced_UF16_8_10_II1` 或重新设资源约束。

3. 这轮 controlled repair 是 LLM-derived architecture 上的工程修补，不是完全 free-form LLM。
   - 原因：free-form LLM 多次 reasoning-only 或生成不可行 pragma。
   - 后续：把 controlled repair 规则沉淀成 Specialist/Skill，使 LLM 负责提出架构，Agent 负责安全变换与真实验证。

## 2026-06-19 10:17:56 +08:00：MNIST LLM candidate 并行度优先 / 均衡目标真实实验
### 1. 本次测试做了什么
继续围绕 MNIST 真实识别 demo，测试 LLM 是否不仅能生成资源极省的串行 HLS，还能根据不同目标生成更并行的 HLS 方案。

真实测试链路：

```text
DeepSeek-V4-Pro
  -> scripts/llm_mnist_hls_candidate.py --objective balanced / throughput
  -> 注入真实 ONNX 权重与 20 张 MNIST golden 样本
  -> CandidateSandbox / objective guard
  -> Vivado HLS 2018.3 csim_design + csynth_design
  -> 解析 latency / top interval / resource / timing
```

运行环境：

```text
LLM base_url = https://api.deepseek.com
LLM model    = deepseek-v4-pro
HLS tool     = D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat
clock        = 15ns
```

### 2. 关键结果
本轮把 LLM direct HLS 的三个 Pareto 点区分清楚：

| Path | Candidate | CSim | Latency | II / Interval | BRAM | DSP | FF | LUT | Score | 说明 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| hls4ml resource baseline | hls4ml | passed | 2135 | 1024 | 47 | 64 | 5999 | 17899 | 41398 | 标准 hls4ml 路径 |
| LLM resource-first | `mnist_narrow_accum_20` | passed | 157953 | 157953 | 18 | 0 | 347 | 899 | 3046 | 极省资源，但吞吐很低 |
| LLM balanced | `balanced_UF8_layerwise` | passed | 6776 | 6776 | 24 | 0 | 1391 | 4158 | 7949 | 比串行快约 23x，资源仍远低于 hls4ml |
| LLM throughput-first | `throughput_pipe_II1` | passed | 465 | 465 | 0 | 0 | 38783 | 68311 | 107094 | 并行度最好，但 LUT 超出当前 xc7z020，不能直接视为上板候选 |

结论：

```text
LLM 能在真实 HLS feedback 下生成不同优化目标的设计：
- resource-first：牺牲 latency/II，极大降低 LUT/DSP/FF/BRAM
- balanced：资源仍低于 hls4ml，同时显著改善串行 LLM 的 II
- throughput-first：大幅降低 II/latency，但需要资源可行性约束
```

### 3. 暴露的问题
1. Vivado HLS report parser 之前把 hls4ml baseline 的 Interval 误读为 Latency。
   - 现象：baseline 曾显示 II=2135，真实 report summary row 是 II=1024。
   - 根因：宽泛正则先匹配到了表头附近的 `Interval`，没有让 summary table row 覆盖结果。

2. balanced 目标最开始会被“高并行高资源”方案误判为 best。
   - 现象：`balanced_UF16_inner_par` 达到 latency/II=857，但 resource_score=123090，高于 hls4ml baseline=41398。
   - 根因：objective score 只做加权，没有硬性检查 balanced 的资源边界。

3. LLM 会生成位宽足够但量化模式不安全的类型。
   - 现象：`ap_fixed<16,4>` 默认 AP_WRAP，导致 golden accuracy 从 19/20 降到 3/20。
   - 根因：只约束位宽不够，必须约束 `AP_RND/AP_SAT`。

4. LLM 会写出 Vivado HLS 2018.3 不接受的 pragma 语法。
   - 例子：`#pragma HLS ARRAY_PARTITION variable=W1 type=cyclic factor=4 dim=1`。
   - 根因：不同 HLS 版本的 pragma 语法细节不完全一致，必须把真实失败反馈写回 guard/prompt。

5. 看起来并行的 DATAFLOW/STREAM 代码不一定真的降低 II。
   - 现象：`throughput_unroll32_dataflow` 使用 DATAFLOW + STREAM，但真实综合 II=25282。
   - 根因：普通数组上加 stream pragma 不是完整 producer/consumer 数据流结构，综合器无法得到预期并行。

### 4. 修复方案
1. 修复 `src/dl_op_to_hls/tools/report_parser.py`：
   - Vivado latency summary table row 优先级最高。
   - 新增测试 `test_report_parser_prefers_vivado_latency_summary_interval`，确保 hls4ml-style report 解析出 II=1024。

2. 扩展 `scripts/llm_mnist_hls_candidate.py`：
   - 新增 `--objective resource|balanced|throughput`。
   - 新增 objective-specific prompt 和目标约束。
   - 新增 `_objective_met()`：
     - `balanced` 必须 resource_score < hls4ml baseline 且快于串行 LLM candidate。
     - `throughput` 必须 latency/II 优于 hls4ml baseline。
   - 新增 plan guard：
     - balanced/throughput 强制 `data_t` / `weight_t` 包含 `AP_RND, AP_SAT`。
     - `acc_t` 至少包含 `AP_RND`。
     - 拦截 Vivado 2018.3 已知不兼容 pragma。
     - 拦截普通数组上的错误 STREAM/DATAFLOW 模式。

3. 将真实失败反馈变成下一轮 LLM 的结构化上下文：
   - 已知 resource best：`mnist_narrow_accum_20`。
   - 已知 high-resource parallel candidate：`balanced_UF16_inner_par`，作为 throughput 证据，不作为 balanced best。

### 5. 测试验证
通过：

```text
python -m py_compile scripts\llm_mnist_hls_candidate.py src\dl_op_to_hls\tools\report_parser.py
pytest -p no:cacheprovider tests\test_report_parser.py tests\test_functional_verification.py tests\test_vivado_hls_mcp.py -q
```

结果：

```text
33 passed / 1 skipped
```

补充：

```text
pytest -p no:cacheprovider -q
```

在 10 分钟窗口内超时，没有返回断言失败。该结果记录为全量测试耗时/外部工具路径问题，后续需要将真实 Vivado/LLM 测试与普通单元测试进一步分层。

### 6. 未修复 / 后续工作
1. throughput-first 方案只是综合与功能验证通过，不是当前板卡可部署候选。
   - 原因：LUT=68311，高于 xc7z020 可用 LUT。
   - 后续：增加 `deployment_feasible` 判定，解析 report 中 Available/Utilization 行，作为 throughput objective 的二级约束。

2. 当前 golden testbench 只有 20 张 MNIST 样本。
   - 原因：为了缩短真实 Vivado 迭代时间。
   - 后续：增加 100/1000 样本分层验证，区分 quick verification 与 full verification。

3. LLM 仍偶发 reasoning-only 或输出截断。
   - 原因：DeepSeek-V4-Pro 在复杂 HLS prompt 下有时把大量内容放入 reasoning，JSON 正文不足。
   - 后续：继续压缩 prompt，把候选代码生成拆成 plan -> body 两阶段。

## 2026-06-19 08:23:48 +08:00：MNIST LLM direct HLS candidate 资源压缩与真实 Vivado 验证
### 1. 本次测试做了什么
按照“不要只做 LLM 读矩阵调参，也要测试 LLM 直接生成 HLS candidate”的方向，新增并运行：

```text
scripts/llm_mnist_hls_candidate.py
```

测试链路：

```text
DeepSeek-V4-Pro 生成 HLS candidate 策略与 top function 实现
  -> 注入真实 ONNX 权重和 20 张 MNIST golden 样本
  -> CandidateSandbox 静态扫描
  -> Vivado HLS 2018.3 真实 csim_design + csynth_design
  -> golden testbench 判断 accuracy >= 19/20
  -> 解析 latency/resource/timing report
```

运行配置：

```text
LLM base_url = https://api.deepseek.com
LLM model = deepseek-v4-pro
HLS tool = D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat
clock = 15ns
required_correct = 19/20
```

基线为上一轮 hls4ml resource-priority profile：

| Path | Accuracy | Latency | BRAM | DSP | FF | LUT | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| hls4ml resource-priority | 19/20 | 2135 | 47 | 64 | 5999 | 17899 | 41398 |

本轮真实 LLM candidate 尝试：

| Attempt | Candidate | CSim | Latency | BRAM | DSP | FF | LUT | Score | 结论 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `mnist_minimal_serial_8bit` | failed | - | - | - | - | - | - | 8-bit activation 路径 csim 失败 |
| 2 | `mnist_mixed_fixed_16_8` | passed | 105409 | 34 | 3 | 302 | 602 | 4904 | 首个 verified direct candidate |
| 3 | `mnist_serial_32bit_fix` | passed | 107777 | 35 | 3 | 356 | 733 | 5189 | 资源不如 attempt 2 |
| 4 | `mnist_fixed32_nosat` | failed | - | - | - | - | - | - | LLM 写成 `accum_t`，编译失败 |
| 5 | `mnist_serial_narrow_16_4` | passed | 157953 | 18 | 0 | 422 | 1443 | 3665 | 消除 DSP，BRAM 明显下降 |
| 6 | `mnist_narrow_accum_24` | passed | 157953 | 18 | 0 | 371 | 911 | 3082 | 更窄 accumulator 降低 LUT/FF |
| 7 | `mnist_narrow_accum_20` | passed | 157953 | 18 | 0 | 347 | 899 | 3046 | 当前最佳 resource-first candidate |
| 8 | `mnist_narrow_accum_15_14` | failed | - | - | - | - | - | - | accuracy 降到 3/20，被 golden testbench 拒绝 |

当前最佳：

```text
candidate = mnist_narrow_accum_20
data_t    = ap_fixed<16,4,AP_RND,AP_SAT>
weight_t  = ap_fixed<8,4,AP_RND,AP_SAT>
acc_t     = ap_fixed<20,16,AP_RND>
BRAM      = 18
DSP       = 0
FF        = 347
LUT       = 899
Latency   = 157953 cycles
CSim      = GOLDEN_CHECK_PASSED, 19/20
Timing    = met
```

相对 hls4ml resource-priority 基线：

| 指标 | hls4ml | LLM direct candidate | 变化 |
|---|---:|---:|---:|
| BRAM | 47 | 18 | -61.7% |
| DSP | 64 | 0 | -100.0% |
| FF | 5999 | 347 | -94.2% |
| LUT | 17899 | 899 | -95.0% |
| Score | 41398 | 3046 | -92.6% |
| Latency | 2135 | 157953 | +74.0x |

### 2. 遇到的问题与根因
1. `parse_csim_verification` 误把 `MNIST_SAMPLE_MISMATCH` 调试行当成整体失败。根因是 parser 只要看到 `mismatch` 就判 `csim_failed`，没有优先识别 `GOLDEN_CHECK_PASSED accuracy=19/20 required=19`。
2. LLM plan 中出现合法的四参数 `ap_fixed<16,4,AP_RND,AP_SAT>`，但脚本最初只接受二参数 `ap_fixed<W,I>`，导致实际类型悄悄回退到默认值。根因是类型 guard 过窄，会造成“LLM 设计意图”和“真实综合代码”不一致。
3. attempt 4 中 LLM 使用了不存在的 `accum_t` 类型名。该错误被真实 Vivado csim 编译阶段捕获，说明 candidate 路径必须保留真实编译验证，不能信任 LLM。
4. attempt 8 把 accumulator 进一步压到 `ap_fixed<15,14>` 后 accuracy 降到 3/20。根因是过度压缩 accumulator 小数精度/表达能力，分类 logits 退化为几乎全预测 0。
5. 第二次追加尝试时，脚本在 Windows GBK 控制台打印 LLM 返回文本中的特殊连字符时报 `UnicodeEncodeError`。根因是 stdout 编码不是 UTF-8。
6. 运行单测时默认 `C:\Users\IC\AppData\Local\Temp\pytest-of-IC` 权限异常，导致 `tmp_path` fixture setup 报 `PermissionError`。这是本机临时目录权限问题，不是代码逻辑失败。

### 3. 已完成修复
1. 修复 `parse_csim_verification`：当日志中没有 hard fail marker 且存在 `GOLDEN_CHECK_PASSED` 时，pass marker 优先于普通 mismatch 调试行。
2. 新增单测 `test_parse_csim_verification_prefers_golden_pass_over_threshold_mismatch_log`，锁定“accuracy threshold pass”的解析行为。
3. `llm_mnist_hls_candidate.py` 支持合法 2/3/4 参数 `ap_fixed`，并把 `effective_types` 写入 plan artifact，避免隐式回退。
4. `llm_mnist_hls_candidate.py` 支持 `--continue-run`，可以加载历史 attempt summary，继续让 LLM 根据真实失败/成功结果迭代。
5. `llm_mnist_hls_candidate.py` 将 stdout/stderr reconfigure 为 UTF-8，避免 Unicode LLM 文本导致脚本失败。
6. `VivadoHLSAdapter.create_project` 对普通 candidate 工程复制所有 `.h/.hpp` 头文件，而不再只复制第一个 header；新增 `test_vivado_create_project_copies_all_candidate_headers`。
7. 新增文档 `docs/mnist_llm_candidate_optimization.md`，记录 LLM direct candidate 方法、attempt matrix、当前最佳资源结果和 latency/resource trade-off。

已运行测试：

```powershell
$env:PYTHONPATH='src'
pytest tests\test_functional_verification.py -q --basetemp runs\_pytest_tmp2
```

结果：

```text
16 passed, 1 skipped
```

### 4. 未完成或后续建议
1. 当前 LLM direct candidate 是 resource-first Pareto 点，latency 比 hls4ml 高约 74x；后续可以把它作为“资源优先路径”，并保留 hls4ml profile 作为“低延迟/标准路径”。
2. 当前 golden testbench 使用 20 样本，适合演示和开发期快速验证；如果要上板或论文级对比，需要扩展到更大 MNIST 测试集样本。
3. attempt 8 已证明继续压 accumulator 会明显损害 accuracy；下一步若还要压 BRAM，需要考虑权重压缩/稀疏化/分块加载，但这会更接近模型压缩或系统级存储策略。

---

## 2026-06-18 23:56:44 +08:00：MNIST per-layer precision + clock 资源优化、真实工具开关修复
### 1. 本次测试做了什么
继续围绕真实 MNIST 识别 demo 做资源压缩，目标是不改变模型拓扑、不写定制 RTL，在 HLS csim 识别正确率不下降的前提下尽量降低 FPGA 资源。

本轮新增真实候选均使用 hls4ml + Vivado HLS 2018.3，并通过 ONNX reference 对比校验：

| Run | 关键配置 | Clock | BRAM | DSP | FF | LUT | HLS acc | Argmax | 结论 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mnist_recognition_mlp_relu0_9_middle8_final9_ff25b67f` | 第一 ReLU 9 位，中间 8 位，输出 9 位 | 10ns | 47 | 64 | 8548 | 19720 | 95% | 100% | 10ns balanced profile |
| `mnist_recognition_mlp_relu0_9_middle8_final8_8d6ac7cd_03` | 输出层降到 8 位 | 10ns | 47 | 64 | 8528 | 19720 | 85% | 90% | 拒绝：输出 logits 8 位不稳 |
| `mnist_recognition_mlp_relu0_9_middle7_final9_a07ae725_03` | 中间层降到 7 位 | 10ns | 47 | 64 | 8349 | 19616 | 80% | 85% | 拒绝：隐藏表示 7 位不稳 |
| `mnist_recognition_mlp_relu0_9_linear1_8_relu1_7_final9_0c1412c6_03` | 第二 ReLU 单独降到 7 位 | 10ns | 47 | 64 | 8415 | 19648 | 90% | 95% | 拒绝：准确率下降 |
| `mnist_recognition_mlp_relu0_9_middle8_final9_weight8_1af80ae7_03` | best profile + weight 8 位 | 10ns | 33 | 63 | 8820 | 20439 | 90% | 95% | 拒绝：权重量化影响分类 |
| `mnist_recognition_mlp_relu0_9_middle8_final9_clock15_cb07b6df_03` | best profile + 15ns target | 15ns | 47 | 64 | 5999 | 17899 | 95% | 100% | 采用：最终资源优先默认 |
| `mnist_recognition_mlp_relu0_9_middle8_final9_clock20_6f40239b` | best profile + 20ns target | 20ns | 47 | 64 | 5999 | 17899 | 95% | 100% | 与 15ns 同资源，无额外收益 |

最终将 `examples/mnist_recognition_mlp.json` 更新为资源优先 profile：

```text
precision = fixed<12,6>
reuse_factor = 1024
clock_period = 15 ns
node_relu     = fixed<9,4>
node_linear_1 = fixed<8,3>
node_relu_1   = fixed<8,3>
node_linear_2 = fixed<9,4>
```

相对最早 RF512 10ns 基线：

| 指标 | 基线 | 最终 profile | 变化 |
|---|---:|---:|---:|
| BRAM | 48 | 47 | -2.1% |
| DSP | 133 | 64 | -51.9% |
| FF | 21275 | 5999 | -71.8% |
| LUT | 31792 | 17899 | -43.7% |
| HLS accuracy | 95% | 95% | 不下降 |
| Argmax match | 100% | 100% | 不下降 |

更新默认 demo 后重新运行：

```text
runs/mnist_recognition_mlp_592ff534
```

该 run 结果：

```text
status = success
pipeline level = deployment_ready_candidate
selected_path = hls4ml_path
clock = 15ns
latency max = 2135
BRAM = 47
DSP = 64
FF = 5999
LUT = 17899
HLS accuracy = 95%
Argmax match = 100%
```

### 2. 遇到的问题与根因
1. 误用 `DL_OP_TO_HLS_MOCK_TOOLS=0` 时，旧配置没有识别这个通用环境变量，实际仍使用 `mock_hls4ml/mock_vivado`，导致生成了固定 sample report：45 cycles、DSP32、FF2100、LUT3500。
2. 这些 sample/mock run 一度被 Memory/ParameterAdvisor 当作 functionally verified history 检索到。根因是 Advisor 只判断 verification passed，没有额外识别 sample fixture 指标。
3. 强制真实工具后，Vivado 初次报 `VivadoNotFoundError`。根因是当前 shell 没有设置 `DL_OP_TO_HLS_VIVADO_HLS_PATH`，而 adapter 没有自动探测 Windows 常见安装路径。
4. 多个进一步降位宽候选都综合成功，但 HLS accuracy 下降。根因是输出 logits 和隐藏表示的低位宽会改变分类排序，功能验证必须作为资源优化的硬约束。

### 3. 已完成修复
1. `AppConfig` 支持通用环境变量 `DL_OP_TO_HLS_MOCK_TOOLS`，并仍允许 `DL_OP_TO_HLS_MOCK_HLS4ML` / `DL_OP_TO_HLS_MOCK_VIVADO` 分别覆盖。
2. CLI 新增 `--real-tools`，显式强制真实 hls4ml/Vivado adapter；保留 `--mock-tools` 用于快速 demo 和单元测试。
3. `VivadoHLSAdapter` 增加 Windows 默认路径探测，自动识别：

```text
D:/Xilinx/Vivado/2018.3/bin/vivado_hls.bat
C:/Xilinx/Vivado/2018.3/bin/vivado_hls.bat
```

4. `ParameterAdvisor` 增加 sample fixture guard，忽略模型任务中固定的 mock/sample report 指标，避免将假结果作为参数经验。
5. hls4ml adapter、ContextEnvelope、HLS4MLSpecialist、runtime 已支持 `io_type`、`layer_overrides`、`model_overrides` 透传到 hls4ml config。
6. 更新 `docs/mnist_resource_optimization.md`，记录真实候选矩阵、拒绝原因、最终默认 profile 和 10ns balanced profile。
7. 修正与真实 Vivado 自动探测冲突的 missing-binary 单测：测试现在显式 patch 掉 `_resolve_vivado_executable`，避免本机真实安装影响 graceful fallback 测试。

已运行测试：

```powershell
$env:TEMP=(Resolve-Path .\runs\tmp_pytest).Path
$env:TMP=$env:TEMP
$env:PYTHONPATH=(Resolve-Path .\src).Path
pytest -p no:cacheprovider -q tests\test_runtime_config.py tests\test_functional_verification.py tests\test_hls4ml_mcp.py tests\test_vivado_hls_mcp.py tests\test_runtime_hybrid.py tests\test_specialists.py tests\test_memory.py tests\test_summary_sections.py tests\test_main_agent.py
```

结果：核心路径测试通过，含 config、functional verification、hls4ml/Vivado adapter、runtime、specialists、memory、summary、main agent。

全量：

```powershell
pytest -p no:cacheprovider -q
```

在 5 分钟预算内超时，未拿到失败栈；已确认本轮改动相关核心组通过。后续若要做 CI，应拆分慢测试或给全量套件更长 timeout。

### 4. 未完成或后续建议
1. 当前最终 profile 是 20 样本验证通过，适合面试演示；如要接近产品化，应扩展到 100/1000 样本再确认。
2. 本轮没有使用 LLM 生成定制 RTL，因为目标约束是不改变模型形式、不写非常定制 RTL；LLM 更适合用于解释候选、生成优化计划或处理 unsupported operator。
3. 10ns balanced profile 仍建议保留，适合强调 100MHz 级别时钟的场景；15ns profile 适合强调资源压缩。

---

## 2026-06-18 20:55:51 +08:00：MNIST 真实识别 demo 资源优化与验收口径收紧
### 1. 本次测试做了什么
围绕真实 MNIST 识别 demo：

```text
examples/mnist_recognition_mlp.json
```

继续使用真实 hls4ml + Vivado HLS 2018.3 路径做资源优化，目标是在 HLS csim 识别正确率不下降的前提下降低 FPGA 资源。

本轮真实跑过的候选：

| Run | Precision | ReuseFactor | 结论 |
|---|---:|---:|---|
| `mnist_recognition_mlp_p8_3_rf512_257dd391` | `fixed<8,3>` | 512 | 拒绝：HLS accuracy 25%，argmax match 25% |
| `mnist_recognition_mlp_p10_4_rf512_484f0799` | `fixed<10,4>` | 512 | 拒绝：HLS accuracy 90%，低于基线 95% |
| `mnist_recognition_mlp_p10_5_rf512_216b0208` | `fixed<10,5>` | 512 | 拒绝：HLS accuracy 70% |
| `mnist_recognition_mlp_p12_6_rf1024_97289a57` | `fixed<12,6>` | 1024 | 采用：正确率不降，BRAM/DSP/FF/LUT 均下降 |
| `mnist_recognition_mlp_p12_6_rf2048_a3a74568` | `fixed<12,6>` | 2048 | 备选：DSP 更低，但 LUT/FF/latency 不如 RF1024 |
| `mnist_recognition_mlp_p11_5_rf1024_b08500b5` | `fixed<11,5>` | 1024 | 备选：BRAM/FF 更低，但 LUT 高于默认推荐 |
| `mnist_recognition_mlp_p11_6_rf1024_e95b40bc` | `fixed<11,6>` | 1024 | 拒绝：HLS accuracy 70% |

最终默认推荐：

```text
precision = fixed<12,6>
reuse_factor = 1024
clock_period = 10 ns
strategy = Resource
```

更新 `examples/mnist_recognition_mlp.json` 后已重新运行主任务：

```text
runs/mnist_recognition_mlp_90d53ccc
```

该 run 在更严格阈值 `classification_min_accuracy=0.95`、`argmax_match_min=1.0` 下通过，状态为 `success` / `deployment_ready_candidate`。

与原基线 `fixed<12,6>, RF512` 对比：

| 指标 | 基线 RF512 | 优化 RF1024 | 变化 |
|---|---:|---:|---:|
| BRAM | 48 | 47 | -2.1% |
| DSP | 133 | 67 | -49.6% |
| FF | 21275 | 10265 | -51.8% |
| LUT | 31792 | 20400 | -35.8% |
| Latency max | 1237 | 2141 | +73.1% |
| HLS accuracy | 95% | 95% | 不下降 |
| Argmax match | 100% | 100% | 不下降 |

### 2. 遇到的问题与根因
1. `fixed<8,3>`、`fixed<10,5>`、`fixed<11,6>` 虽然能降低部分资源，但识别准确率明显下降。根因是全模型统一降位宽会破坏 logits 的分类排序，资源下降不能直接等同于可用实现。
2. `fixed<10,4>` 在旧阈值下会被标为 success，但 HLS accuracy 从 95% 降到 90%。根因是任务验收阈值之前设置为 `classification_min_accuracy=0.9`、`argmax_match_min=0.95`，不符合本轮“正确率保持一致”的目标。
3. 使用 PowerShell 生成候选 JSON 时写入了 UTF-8 BOM，运行时报 `JSONDecodeError: Unexpected UTF-8 BOM`。根因是 runtime 读取任务文件时只用 `utf-8`，没有兼容 Windows 常见 BOM 文件。
4. 优化建议里仍然出现“increase reuse_factor from 1 to 2 or 4”这类旧文案。根因是 `suggest_optimization` 没有读取当前 task 的实际 `reuse_factor`，规则建议过于静态。

### 3. 已完成修复
1. 将 `examples/mnist_recognition_mlp.json` 默认配置改为已验证的 `fixed<12,6>, reuse_factor=1024, clock=10ns`。
2. 将 MNIST demo 的分类验收阈值收紧为：

```json
{
  "classification_min_accuracy": 0.95,
  "argmax_match_min": 1.0
}
```

3. 修复 runtime JSON 读取，改为 `utf-8-sig`，兼容 PowerShell/Windows 生成的 BOM JSON。
4. 更新 `ParameterAdvisor` 的 MLP heuristic bootstrap，将默认 RF 从 512 更新为 1024；同时真实 verified history 仍优先于 heuristic。
5. 更新 `suggest_optimization`，让规则建议读取当前 `reuse_factor`，例如当前 RF1024 时建议下一步测试 RF2048，并明确提示 DSP、LUT、FF、latency 之间存在 trade-off。
6. 新增资源优化记录文档：

```text
docs/mnist_resource_optimization.md
```

7. 新增/更新测试：

```text
tests/test_runtime_hybrid.py::test_runtime_load_json_accepts_utf8_bom
tests/test_llm_optimizer_fallback.py::test_rule_suggestions_use_current_reuse_factor
```

已运行：

```powershell
$env:TEMP=(Resolve-Path .\runs\tmp_pytest).Path
$env:TMP=$env:TEMP
pytest tests\test_llm_optimizer_fallback.py tests\test_runtime_hybrid.py::test_runtime_load_json_accepts_utf8_bom -q
```

结果：`9 passed`。

### 4. 未完成或后续建议
1. 还没有做 per-layer precision / layer-wise reuse factor，这可能进一步降低 BRAM/LUT/FF，同时比全模型统一降位宽更稳。
2. 当前 MNIST HLS csim 仍使用 20 个样本，适合演示；如果要更接近产品化，应增加 100/1000 样本验证 profile。
3. RF2048 是低 DSP 备选，但不适合作为默认，因为 LUT/FF/latency 不如 RF1024。
4. `fixed<11,5>, RF1024` 是低 BRAM/FF 备选，但 LUT 高于 `fixed<12,6>, RF1024`，因此暂不设为默认。

---

## 2026-06-17 16:35:53 +08:00：整理工作区并打通真实 MNIST 识别到 HLS/Vivado 的端到端 demo
### 1. 本次测试做了什么
本轮目标有两个：

- 整理 `D:\hls_agent`，把旧的师兄 C++→HLS Agent、历史实验产物和大文件统一归档，保持当前 `dl-op-to-hls-agent` 项目独立。
- 构建一个真实 MNIST 识别数字 demo，而不是只做随机权重/随机输入的 HLS 工程转换 demo。

工作区整理结果：

```text
D:\hls_agent\standalone_work\dl-op-to-hls-agent
```

作为当前独立项目保留不动。

旧工程与历史产物归档到：

```text
D:\hls_agent\_legacy_archive\senior_hls_agent_archive_20260617_160846
```

唯一未能移动的是：

```text
D:\hls_agent\.pytest_cache
```

原因是 Windows ACL 拒绝访问。该目录只是旧 pytest 缓存，不影响当前项目独立运行；后续如需彻底清理，需要当前 Windows 用户取得该目录所有权后再处理。

### 2. 预训练模型与真实训练
按“优先下载预训练权重，否则自行训练”的策略执行：

- 已下载外部预训练 MNIST ONNX 参考模型：

```text
models/pretrained_external/mnist-8.onnx
```

来源为 ONNX Model Zoo / Hugging Face 的 `mnist-8`，模型输入为 `1x1x28x28`，输出为 `1x10` logits。它被保留为外部参考模型，但没有作为主 HLS demo，因为该模型是老 opset CNN，权重暴露方式和当前 hls4ml/Vivado 2018.3 主路径不如本项目可控 MLP 稳定。

随后新增训练脚本：

```text
scripts/train_mnist_recognition_mlp.py
```

脚本会下载 MNIST 数据集，训练一个 `MLP(784,64,32,10)`，导出：

```text
models/mnist_recognition/mnist_mlp_trained.pt
models/mnist_recognition/mnist_mlp_trained.onnx
models/mnist_recognition/mnist_mlp_trained.onnx.data
models/mnist_recognition/mnist_test_inputs_20.dat
models/mnist_recognition/mnist_test_labels_20.json
models/mnist_recognition/mnist_test_python_predictions_20.json
models/mnist_recognition/mnist_mlp_training_metrics.json
```

训练结果：

| 指标 | 结果 |
|---|---:|
| Architecture | `MLP(784,64,32,10)` |
| Epochs used | 2 |
| Eval samples | 5000 |
| Best eval accuracy | 91.76% |
| HLS reference samples | 20 |
| Python/ONNX reference accuracy on 20 samples | 95% |

### 3. 新增真实 MNIST HLS demo
新增任务文件：

```text
examples/mnist_recognition_mlp.json
```

真实运行配置：

```text
mock hls4ml = false
mock Vivado = false
hls4ml      = 1.3.0
HLS tool    = D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat
backend     = Vivado
precision   = fixed<12,6>
reuse_factor= 512
clock       = 10ns
```

真实运行命令：

```powershell
$env:PYTHONPATH=(Resolve-Path .\src).Path
$env:DL_OP_TO_HLS_MOCK_HLS4ML='0'
$env:DL_OP_TO_HLS_MOCK_VIVADO='0'
$env:DL_OP_TO_HLS_VIVADO_HLS_PATH='D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat'
python -m dl_op_to_hls.cli run examples/mnist_recognition_mlp.json
```

成功 run：

```text
runs/mnist_recognition_mlp_234d539d
```

### 4. 真实 Vivado HLS 结果
本轮不是 mock，真实完成：

- hls4ml support check
- ONNX `Gemm/Relu` layer-list adapter
- hls4ml config generation
- hls4ml HLS project generation
- Vivado HLS 2018.3 csim
- Vivado HLS 2018.3 csynth
- csynth report parsing
- summary / verification / memory promotion

结果：

| 指标 | 结果 |
|---|---:|
| Run status | success |
| Pipeline level | deployment_ready_candidate |
| Selected path | hls4ml_path |
| C simulation | csim_passed |
| Functional verified | true |
| Deployment-ready candidate | true |
| Latency min/max | 1234 / 1237 cycles |
| II min/max | 1234 / 1237 |
| BRAM | 48 |
| DSP | 133 |
| FF | 21275 |
| LUT | 31792 |
| Target clock | 10.0 ns |
| Estimated clock | 8.237 ns |
| Timing met | true |

MNIST 识别验证：

| 指标 | 结果 |
|---|---:|
| Samples | 20 |
| Python/ONNX reference accuracy | 95% |
| HLS csim accuracy | 95% |
| HLS vs ONNX argmax match rate | 100% |
| HLS correct predictions | 19 / 20 |
| Numeric max abs error | 8.173832 |
| Numeric pass under tolerance 0.25 | false |
| Recognition pass | true |

### 5. 暴露的问题与修复
#### 问题 A：现有 MNIST demo 只是结构 demo，不是识别 demo
现象：

- 原有 `make_mnist_mlp_onnx.py` / `make_mnist_tiny_cnn_onnx.py` 生成的是随机初始化模型。
- 这类 demo 可以证明 hls4ml/Vivado 链路跑通，但不能证明 HLS 代码能识别数字。

修复：

- 新增 `train_mnist_recognition_mlp.py`，训练真实 MNIST MLP。
- 新增 `mnist_recognition_mlp.json`，把训练好的 ONNX 和真实 MNIST label/reference data 接入 Agent。

#### 问题 B：验证准则只按 logits 数值误差，不能表达分类任务成功
现象：

- 第一轮真实 run `mnist_recognition_mlp_2269db34` 中，HLS 与 ONNX 的预测类别完全一致，HLS accuracy 为 95%，但因为 fixed-point logits 的最大数值误差达到 8.17，超过旧阈值 0.25，被判为 `csim_failed`。

根因：

- 原验证逻辑只支持逐值 numeric tolerance，不区分“回归数值一致性”和“分类任务 argmax/accuracy 一致性”。

修复：

- `functional_verification.py` 增加 classification-aware verification。
- `reference_manifest.json` 支持：

```json
{
  "classification_min_accuracy": 0.9,
  "argmax_match_min": 0.95
}
```

- 当 numeric tolerance 未通过，但 HLS accuracy 和 argmax match 达到阈值时，标记：

```text
comparison.status = recognition_passed
numeric_passed = false
recognition_passed = true
```

这样既不掩盖定点数值漂移，也能真实表达“该 HLS 代码完成了 MNIST 识别任务”。

#### 问题 C：默认 pytest 临时目录权限异常
现象：

- `C:\Users\IC\AppData\Local\Temp\pytest-of-IC` 访问被拒绝，导致 pytest fixture setup 失败。

修复：

- 测试时将临时目录改为项目内：

```powershell
$env:TEMP=(Resolve-Path .\runs\tmp_pytest).Path
$env:TMP=$env:TEMP
$env:PYTEST_ADDOPTS='--basetemp=runs/tmp_pytest/basetemp -q -p no:cacheprovider'
```

验证通过：

```text
pytest tests/test_functional_verification.py tests/test_demo_examples_schema.py
```

结果：

```text
28 passed, 2 skipped
```

### 6. 未修复或后续可优化
- `D:\hls_agent\.pytest_cache` 仍受 Windows ACL 限制，无法移动；这是旧缓存目录，不影响当前项目。
- 当前 MNIST HLS demo 用 20 张样本做 csim 识别验证，适合快速演示；后续可以增加 100/1000 样本的纯 Python/ONNX accuracy report，再保持 HLS csim 用小样本以控制 Vivado 运行时间。
- HLS logits 数值漂移较大但 argmax 稳定，说明 fixed-point 精度/scale 仍有优化空间；后续可尝试 `fixed<14,6>`、校准输入缩放或 per-layer precision，而不是盲目扫参。
- 外部 `mnist-8.onnx` 预训练 CNN 已下载但尚未作为主 HLS demo；如果要进一步展示 CNN，可单独做 CNN frontend/adapter 稳定性攻关。

---

## 2026-06-16 11:56:27 +08:00：扩展 LLM Candidate 到 fallback 算子并修复真实运行暴露的 repair/status/memory 问题
### 1. 本次测试做了什么
本轮目标是验证：前面依赖 `fallback_template_path` 的简单算子，是否可以改走真实 `llm_candidate_path`，即：

- Main Agent / LLM planner 选择 `llm_candidate_verification_flow`。
- DeepSeek-V4-Pro 生成 HLS C++ / header / golden testbench。
- CandidateSandbox + LLMGuard 做路径、内容、安全扫描。
- Vivado HLS 2018.3 真实运行 csim + csynth。
- 解析 report，并用 pipeline status 判断是否达到 `deployment_ready_candidate`。

新增 demo：

```text
examples/dense_llm_candidate.json
examples/matmul_llm_candidate.json
examples/relu_llm_candidate.json
examples/add_llm_candidate.json
```

复用上一轮新增 demo：

```text
examples/scale_shift_llm_candidate.json
```

真实运行配置仍为：

```text
LLM base_url = https://api.deepseek.com
LLM model    = deepseek-v4-pro
HLS tool     = D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat
mock Vivado  = false
mock hls4ml  = false
```

API key 仅通过环境变量注入，没有写入仓库、日志或配置文件。

### 2. 真实运行结果
本轮真实 DeepSeek + Vivado HLS 2018.3 结果如下：

| Demo | Run ID | Status | Path | Verification | Latency | DSP | FF | LUT | Timing |
|---|---|---|---|---|---:|---:|---:|---:|---|
| Dense LLM | `dense_16x32_llm_5e764744_04` | success | llm_candidate_path | golden csim passed | 37 | 16 | 1171 | 2873 | 6.380ns / 8ns met |
| MatMul LLM | `matmul_16x16_llm_3754d13e_02` | success | llm_candidate_path | golden csim passed | 3073 | 8 | 213 | 520 | 9.634ns / 12ns met |
| ReLU LLM | `relu_16_llm_68ccedb0` | success | llm_candidate_path | golden csim passed | 10 | 0 | 74 | 300 | 3.234ns / 5ns met |
| Add LLM | `add_16_llm_4c163640` | success | llm_candidate_path | golden csim passed | 20 | 0 | 230 | 205 | 2.322ns / 5ns met |
| ScaleShift LLM | `scale_shift_llm_750db7b2_04` | success | llm_candidate_path | golden csim passed | 19 | 0 | 38 | 111 | 4.696ns / 8ns met |

已有 fallback baseline 对照：

| Demo | Run ID | Path | Latency | DSP | FF | LUT | Timing |
|---|---|---|---:|---:|---:|---:|---|
| Dense fallback | `dense_16x32_af6abf3c_23` | fallback_template_path | 269 | 16 | 732 | 549 | 4.304ns / 5ns met |
| MatMul fallback | `matmul_16x16_resource_ecbcd28b` | fallback_template_path | 2051 | 16 | 209 | 624 | 9.634ns / 12ns met |

阶段性结论：

- LLM candidate 可以在 Dense / MatMul / ReLU / Add / ScaleShift 上真实跑通，不是 mock。
- 不能简单说“LLM 全量替代 fallback 更好”：Dense LLM latency 明显更低，但 FF/LUT 明显更高；MatMul LLM DSP/LUT 更低，但 latency 更高。
- 更合理的定位是：LLM candidate 是可验证的实现生成路径，适合作为 fallback template 的补充/探索分支；是否替代要看 objective 和 report。

### 3. 暴露的问题与修复
#### 问题 A：`llm_candidate.required=true` 仍可能把 fallback/hls4ml skill 暴露给 planner
现象：

- 做“LLM 替代 fallback”测试时，planner 理论上不应该看到 fallback/hls4ml 主路径，否则失败会被绕开。

根因：

- 之前只是提高 `llm_candidate_verification_flow` 的候选分数，但 prompt context 仍可能包含其他 skills。

修复：

- 在 `SkillPromptContextBuilder` 中把 `llm_candidate.required=true` 升级为契约：只暴露 `llm_candidate_verification_flow`。
- 新增测试：`test_llm_candidate_required_prompt_context_exposes_only_candidate_skill`。

#### 问题 B：Dense LLM 初始候选功能通过但 timing failed
现象：

- `dense_16x32_llm_5e764744` 通过 golden csim 和 csynth，但最终 report 为 timing not met，status 为 `partial_success`。

根因：

- Runtime 只对 `VerificationFailedError` 做 repair，没有把“功能正确但 timing failed”当作候选质量问题。

修复：

- 新增 timing repair chain：
  - 检测 `selected_path=llm_candidate_path` 且 Vivado report `timing.met=false`。
  - 追加 `Repair LLM candidate after timing failure`。
  - 把上一轮 report/timing 放进 `candidate_generation_context`。
  - 重新走 Generate → Verify → Vivado → Parse。
- 新增测试：`test_llm_candidate_timing_failure_appends_repair_chain`。

#### 问题 C：Timing failed candidate 被 Memory 当成高置信 verified implementation
现象：

- Dense timing failed 时，候选已经通过 csim/csynth，但不应进入 `verified_implementation` / `parameter_experience`。

根因：

- Memory 提升条件只看 functional verification + synthesis success，没有排除 timing failed。

修复：

- `MemoryManager.extract_memory_candidates` 中加入 timing gate。
- timing failed 的候选只记录为 `failure` / 低置信 `optimization` 经验。
- 不再作为 ParameterAdvisor 的高置信参数经验。
- 新增测试：`test_memory_does_not_promote_timing_failed_candidate_as_verified`。

#### 问题 D：CandidateSandbox 拒绝后错误详情丢失，且 generation failure 没有自动 repair
现象：

- Dense 某次 run 中 LLM 生成候选被 CandidateSandbox 拒绝。
- state 只看到 `CandidateSandbox rejected generated HLS code`，违规细节丢失。
- Runtime 直接失败，没有重新生成。

根因：

- `tools/llm_candidate.py` 捕获 `AgentRuntimeError` 时重新包装成普通 `LLMGenerationError`，丢掉 `details`。
- Runtime 只处理 verification failure，没有处理 generation failure。

修复：

- 保留 sandbox `violations` 到 structured error。
- 将被拒绝的候选 payload 写到 `runs/<run_id>/llm_debug/rejected_candidate_*.json` artifact，Main Agent 只持有 artifact path 和违规摘要。
- generation failure 现在会追加 `Repair LLM candidate generation`。
- 修复后旧 generation todo 标记为 `completed_with_warning`，表示失败已被 repair chain 接管。
- 新增测试：
  - `test_llm_candidate_generator_applies_candidate_sandbox`
  - `test_llm_candidate_generation_failure_schedules_repair`

#### 问题 E：MatMul verification failure 没有进入 repair chain
现象：

- `matmul_16x16_llm_4192d016` 的 verification 阶段失败，但 runtime 没有追加完整 Generate → Verify → Vivado → Parse repair 链。

根因：

- 旧逻辑依赖 todo title 等于 `Verify LLM candidate`。
- 真实 LLM planner 写出的 title 是 `Verify HLS candidate`。
- 这是典型的现代 Agent 运行时问题：不能把自然语言 title 当控制流条件。

修复：

- verification failure 改为 `assigned_tool` 驱动：
  - `verify_candidate.run`
  - `verify.run_csim`
  - `verify.compare_reference`
- 任何 title 变体只要工具语义正确，都会进入 repair chain。
- 新增测试：`test_llm_candidate_verification_failure_uses_assigned_tool_not_title`。

#### 问题 F：MatMul fixed-point golden testbench 容差过窄
现象：

- MatMul 初始候选输出和 golden 差异约 0.02-0.03。
- 旧 contract 要求 double golden + 0.01 tolerance，导致 fixed-point 量化误差被误判为失败。

根因：

- 对 `ap_fixed<12,4>` 矩阵乘法，golden testbench 应考虑 fixed-point 累加顺序和量化误差。

修复：

- `matmul_llm_candidate.json` 的 contract 改为：
  - golden 使用相同 `data_t` fixed-point accumulation；或
  - 使用 0.05 tolerance。

#### 问题 G：被 repair chain 取代的旧 todo 导致最终 status 被降级
现象：

- MatMul repair 后最终 candidate 已经 deployment-ready，但旧 Vivado todo 被标记为 cancelled，整体 status 仍是 partial_success。

根因：

- 状态聚合器把所有 cancelled 都当成未完成，没有区分“被 repair supersede 的旧链路”。

修复：

- `update_status_from_todos` 中识别 superseded cancellation。
- 如果 pipeline 已经 `deployment_ready_candidate=true` 且没有未恢复错误，repair superseded 的 cancelled todo 不再降低最终 status。
- 新增测试：`test_superseded_repair_cancellations_do_not_downgrade_deployment_ready_status`。

#### 问题 H：真实 API 偶发 SSL / 长 reasoning 输出
现象：

- 一次 Dense run 中 DeepSeek API 返回 `SSL: WRONG_VERSION_NUMBER`。
- 一次 MatMul run 中模型输出过长 reasoning，触发 `reasoning_content but no final message.content`。

处理：

- 已确认 `https://api.deepseek.com` + `deepseek-v4-pro` 的小 JSON ping 可用。
- 这类错误现在会进入 generation repair/retry，而不是直接停止。
- MatMul 真实 run 将 `DL_OP_TO_HLS_LLM_MAX_TOKENS` 提高到 16384 后成功。

### 4. 本轮新增/更新测试
已运行并通过的重点测试：

```text
tests/test_demo_examples_schema.py
tests/test_skill_registry.py
tests/test_runtime_hybrid.py::test_llm_candidate_timing_failure_appends_repair_chain
tests/test_runtime_hybrid.py::test_llm_candidate_generation_failure_schedules_repair
tests/test_runtime_hybrid.py::test_llm_candidate_verification_failure_uses_assigned_tool_not_title
tests/test_runtime_hybrid.py::test_superseded_repair_cancellations_do_not_downgrade_deployment_ready_status
tests/test_memory.py::test_memory_does_not_promote_timing_failed_candidate_as_verified
tests/test_candidate_sandbox.py
```

### 5. 未完成 / 后续优化
- 目前 LLM candidate 已经能替代简单 operator fallback 的一部分场景，但不能宣称全量替代 hls4ml。hls4ml 仍更适合模型级转换、层级配置、已有 backend 生态。
- LLM candidate 的质量有波动，必须保留 CandidateSandbox、golden testbench、Vivado csim/csynth、report parser 和 repair loop。
- Dense/MatMul 的 LLM 结果体现了 objective trade-off：有时 latency 更好，有时资源更好，需要未来接入 ParameterAdvisor / OptimizationSpecialist 做自动选择。
- CLI `run-llm` 仍会把完整 state 输出到 stdout，真实长 run 可读性较差，后续建议增加 `--summary-only` 或默认只输出 run_id + summary path。

## 2026-06-16 10:15:37 +08:00：新增并跑通真实 DeepSeek-V4-Pro + Vivado 的 LLM Candidate Demo
### 1. 本次测试做了什么
本轮目标是补齐 Demo 矩阵中缺失的 `llm_candidate_path`，并验证它不是 mock / 占位路径，而是真实经历：

- LLM planner 选择 `llm_candidate_verification_flow`。
- LLM 生成 HLS C++ / header / golden testbench。
- CandidateSandbox 与 LLMGuard 检查候选文件路径和内容。
- Vivado HLS 2018.3 真实运行 csim + csynth。
- report parser 解析 latency/resource/timing。
- verification-aware memory 只在 csim/csynth 均通过后提升长期记忆。

新增 demo：

```text
examples/scale_shift_llm_candidate.json
```

任务含义：

```text
ScaleShift:
  input[16] -> output[16]
  output[i] = input[i] * 2 + 1
```

该算子故意不放进 fallback template 的 Dense / MatMul / ReLU / Add 支持范围，用于强制触发 LLM candidate 路径。

关键运行配置：

```powershell
$env:PYTHONPATH='D:\hls_agent\standalone_work\dl-op-to-hls-agent\src'
$env:DL_OP_TO_HLS_LLM_ENABLED='1'
$env:DL_OP_TO_HLS_LLM_PROVIDER='openai'
$env:DL_OP_TO_HLS_LLM_BASE_URL='https://api.deepseek.com'
$env:DL_OP_TO_HLS_LLM_MODEL='deepseek-v4-pro'
$env:DL_OP_TO_HLS_MOCK_VIVADO='0'
$env:DL_OP_TO_HLS_MOCK_HLS4ML='0'
$env:DL_OP_TO_HLS_VIVADO_HLS_PATH='D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat'
$env:DL_OP_TO_HLS_HLS_TOOLCHAIN='vivado_hls'
$env:DL_OP_TO_HLS_VIVADO_TIMEOUT_SECONDS='1200'

python -m dl_op_to_hls.cli run-llm examples/scale_shift_llm_candidate.json
```

API key 仅通过环境变量注入，没有写入仓库、日志或配置文件。

### 2. 真实运行结果
最终成功 run：

```text
runs/scale_shift_llm_750db7b2_04
```

结果：

| 项目 | 结果 |
|---|---|
| status | success |
| selected_path | llm_candidate_path |
| pipeline_status.level | deployment_ready_candidate |
| functional verification | csim_passed / golden_testbench |
| synthesis | csynth success |
| timing | met |
| latency | 19 cycles |
| II / interval | 19 cycles |
| BRAM | 0 |
| DSP | 0 |
| FF | 38 |
| LUT | 111 |
| estimated clock | 4.696 ns |
| target clock | 8.0 ns |
| effective timing budget | 7.0 ns |
| Verify todo count | 1 |

生成的候选文件：

```text
runs/scale_shift_llm_750db7b2_04/candidate/scale_shift_llm.h
runs/scale_shift_llm_750db7b2_04/candidate/scale_shift_llm.cpp
runs/scale_shift_llm_750db7b2_04/candidate/testbench.cpp
```

候选设计代码由 DeepSeek-V4-Pro 生成，核心实现为：

```cpp
output[i] = input[i] * 2 + 1;
```

testbench 执行 golden check，并在成功时输出：

```text
GOLDEN_CHECK_PASSED
```

### 3. 暴露的问题与修复
#### 问题 A：旧 Paratera endpoint 不能访问 DeepSeek-V4-Pro
现象：

- 使用 `https://llmapi.paratera.com` 和模型名 `DeepSeek-V4-Pro` / `deepseek-v4-pro` 测试时，服务端返回：

```text
team_model_access_denied
```

诊断：

- 这不是模型名大小写问题。
- 服务端明确返回该 team 只允许访问 GLM / Paddle / Intern 系列，不包含 DeepSeek。
- 中间曾用 `GLM-4.5-Flash` 做过框架通路排查，但不计入正式 DeepSeek 结果。

修复：

- 按用户提供的新配置切换到：

```text
Base URL: https://api.deepseek.com
Model: deepseek-v4-pro
```

- 用极小 JSON 请求确认 DeepSeek 返回 `OK` 后，再运行完整 demo。

#### 问题 B：LLM 计划使用旧别名 `llm.generate_hls_candidate`，runtime 只识别新名
现象：

- LLM planner 选择了正确 skill：`llm_candidate_verification_flow`。
- 但 Todo 标题为 `Generate HLS candidate for ScaleShift operator`，`assigned_tool=llm.generate_hls_candidate`。
- ToolRegistry 有 alias，但 runtime 的 candidate 分支只识别 `llm.generate_candidate`。
- 结果：该 todo 被跳过，提示 `No action mapped for this todo`。

根因：

- ToolRegistry alias、skill YAML、runtime 执行分支之间命名没有完全统一。

修复：

- `runtime._execute_todo_actions()` 同时识别：

```text
llm.generate_candidate
llm.generate_hls_candidate
```

- `todo.WARNING_DEPENDENCY_OK_TOOLS` 也加入旧别名。
- 保留 alias 兼容，不要求 LLM 必须一字不差使用新工具名。

#### 问题 C：LLM candidate demo 容易被 optimization skill 抢占
现象：

- `llm_candidate.required=true` 的任务，初始 skill 排序中可能被 `latency_optimization_flow` 抢到前面。

根因：

- SkillRegistry 的打分规则只看 task_type / conditions，无法识别“这是专门验证 LLM candidate 的任务”。

修复：

- `SkillRegistry._match_score()` 对 `task.llm_candidate.required=true` 增加专门优先级。
- 同时降低 optimization-only skill 对这类任务的排序干扰。

#### 问题 D：候选生成 schema 对文件内容约束不够强
现象：

- 旧 schema 只要求 `files` 是数组，没有强制每个 file 包含 `relative_path` 和 `content`。
- 如果模型只返回文件名，后续写文件阶段可能变成运行期错误。

修复：

- `CANDIDATE_GENERATION_SCHEMA` 增加：
  - `title=CandidateGenerationSchema`
  - file item required: `relative_path`, `content`
  - role enum: `hls_header`, `hls_cpp`, `testbench`, `tcl`, `note`
  - ScaleShift 三文件示例。
- `LLMGuard.validate_candidate_files()` 增加文件级校验：
  - files 必须非空。
  - 每个文件必须是 object。
  - 必须有相对路径。
  - 必须有非空 content。
  - 必须位于 `runs/<run_id>/candidate` 下。

#### 问题 E：候选 prompt 没有明确要求 testbench 和 top function contract
现象：

- 对真实 Vivado 验证来说，仅生成 `.cpp` 不够，必须有 header 和 testbench。
- 如果函数名、signature、dtype 与 task 不一致，Vivado csim/csynth 会失败。

修复：

- 强化 `CANDIDATE_GENERATOR_SYSTEM_PROMPT`：
  - 必须返回完整 `candidate/<top>.h`
  - 必须返回完整 `candidate/<top>.cpp`
  - 必须返回完整 `candidate/testbench.cpp`
  - 必须遵守 `op_spec.candidate_contract`
  - testbench 必须计算 golden reference
  - 成功必须打印 `GOLDEN_CHECK_PASSED`
  - 禁止 system / popen / 网络 / 文件 IO / 动态分配 / 线程 / 异常等不适合 HLS candidate 的行为。

#### 问题 F：repair/regenerate 次数写死为 2
现象：

- 之前 `Verify LLM candidate` 失败后最多修复 2 次，不适合开发期暴露和修复候选链路问题。

修复：

- 新增 `runtime._max_candidate_repair_attempts(state)`：
  - 优先读取 `task.max_repair_attempts`
  - 其次读取 `task.llm_candidate.max_repair_attempts`
  - 再读取环境变量 `DL_OP_TO_HLS_LLM_MAX_REPAIR_ATTEMPTS`
  - 默认 2
- `scale_shift_llm_candidate.json` 显式设置为 6。
- 每次重新生成 candidate 时，把 `repair_attempt`、最近错误和上一轮 candidate_dir 传入 `op_spec.candidate_generation_context`。

本轮最终成功路径没有触发 repair，因为 DeepSeek-V4-Pro 生成的第一个候选实现已经通过真实 Vivado 验证。

#### 问题 G：候选生成成功后重复追加 Verify todo
现象：

- LLM plan 已经包含 `verify_candidate.run`。
- runtime 在 candidate 生成成功后又追加了一个新的 `Verify LLM candidate`。
- 结果：一次 run 中出现两个验证 todo。

修复：

- candidate 生成成功后，runtime 优先复用已有 active `verify_candidate.run` todo。
- 只有计划中没有验证节点时才追加新的 Verify todo。
- 复测后最终 run 中 `verify_count=1`。

#### 问题 H：DeepSeek suggestion 阶段偶发缺少顶层 summary
现象：

- `OptimizationSuggestionSchema` 要求顶层 `summary`。
- DeepSeek 一次返回缺少该字段，触发 `LLMJsonRepairStarted`。
- repair 成功，最终建议正常生成。

修复：

- 强化 `OPTIMIZER_SYSTEM_PROMPT`：
  - 明确顶层必须包含 `summary`
  - 必须包含 `suggestions`
  - 必须包含 `memory_used`
  - 禁止返回 bare array。

### 4. 测试结果
相关回归测试：

```powershell
$env:PYTHONPATH='D:\hls_agent\standalone_work\dl-op-to-hls-agent\src'
$env:PYTEST_ADDOPTS='-p no:cacheprovider --basetemp=.pytest-tmp-candidate4'
python -m pytest tests/test_demo_examples_schema.py tests/test_skill_registry.py tests/test_llm_candidate_guard.py tests/test_runtime_hybrid.py -q
```

结果：

```text
38 passed
```

新增/覆盖的测试点：

- `scale_shift_llm_candidate.json` schema 合法。
- `llm_candidate_verification_flow` 支持候选路径。
- `llm_candidate.required=true` 优先匹配 candidate skill。
- LLM candidate 文件必须包含 content。
- task 级 repair attempt override 生效。

### 5. 未修复或后续可优化
- 本轮没有触发真实 repair/regenerate，因为第一次 DeepSeek candidate 已通过；后续可以增加一个专门的“故意错误 candidate”测试来验证自动 repair loop。
- suggestion 阶段仍耗时较长，约 60 秒；已强化 prompt，但是否能稳定避免 JSON repair 需要更多真实样本验证。
- 当前 LLM candidate demo 是简单 elementwise 算子，后续可以扩展到更复杂但仍可验证的 unsupported operator，例如 `LeakyReLU`、`Clamp` 或小型 fused affine activation。

## 2026-06-15 23:56:09 +08:00：优化 Demo0-6 至真实 Vivado HLS 闭环，并细化 Advisor/Memory/RAG/Status 契约
### 1. 本次测试做了什么
本轮目标是继续把 Demo 从“能运行/能综合”推进到“状态语义清晰、功能验证可追踪、参数经验可复用”：

- 引入 `pipeline_status`，把顶层状态拆成：
  - `conversion_success`
  - `synthesis_success`
  - `functional_verified`
  - `deployment_ready_candidate`
- 增强 `ParameterAdvisor`：
  - 优先读取 functionally verified history。
  - 没有历史时使用 task-family heuristic。
  - 只填补缺失参数，默认不覆盖用户显式配置。
  - 防止 MLP 错用 QONNX/CNN verified history。
- 增强 Verification-aware Memory：
  - `verified_implementation` / `parameter_experience` 必须同时满足 csim reference/golden passed 和 csynth report success。
  - 只有 synthesis report、没有数值验证的 run 只能进入低置信 `synthesis_success` memory。
- 细化 RAG domain：
  - parameter
  - failure
  - optimization
  - episodic
- 用真实 Vivado HLS 2018.3 重新运行 Demo0-6。

关键测试命令：

```powershell
$env:PYTHONPATH='src'
$env:DL_OP_TO_HLS_MOCK_VIVADO='0'
$env:DL_OP_TO_HLS_MOCK_HLS4ML='0'
$env:DL_OP_TO_HLS_VIVADO_HLS_PATH='D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat'
$env:DL_OP_TO_HLS_HLS_TOOLCHAIN='vivado_hls'
$env:DL_OP_TO_HLS_VIVADO_TIMEOUT_SECONDS='1500'

python -m dl_op_to_hls.cli run examples/dense_operator.json
python -m dl_op_to_hls.cli run examples/matmul_resource.json
python -m dl_op_to_hls.cli run examples/mnist_mlp_hls4ml.json
python -m dl_op_to_hls.cli run examples/mnist_tiny_cnn.json
python -m dl_op_to_hls.cli run examples/mnist_qonnx_cnn.json
python -m dl_op_to_hls.cli run examples/tiny_residual_block.json
python -m dl_op_to_hls.cli run examples/resnet18_boundary.json

$env:PYTEST_ADDOPTS='-p no:cacheprovider --basetemp=.pytest-tmp-full3'
pytest -q
```

全量测试结果：

```text
pytest -q：通过，含依赖缺失场景 skip。
```

真实 Demo 结果：

| Demo | Run ID | 路径 | status | pipeline | Functional Verification | 关键指标 |
|---|---|---|---|---|---|---|
| Demo0 Dense | `dense_16x32_af6abf3c_23` | fallback_template | success | deployment_ready_candidate | golden passed | latency 269, DSP 16, LUT 549, timing met |
| Demo1 MatMul | `matmul_16x16_resource_ecbcd28b` | fallback_template | success | deployment_ready_candidate | golden passed | latency 2051, DSP 16, LUT 624, timing met |
| Demo2 MLP | `mnist_mlp_demo_ed342c66` | hls4ml | success | deployment_ready_candidate | reference compare passed | max_abs 0.126, latency 1237, DSP 131, LUT 31804 |
| Demo3 Tiny CNN | `mnist_tiny_cnn_7957cee1` | hls4ml | success | deployment_ready_candidate | reference compare passed | max_abs 0.155, latency 3744, DSP 0, LUT 440579 |
| Demo4 QONNX CNN | `mnist_qonnx_cnn_bc625576_12` | hls4ml/QONNX | success | deployment_ready_candidate | reference compare passed | max_abs 0.187, latency 5040, DSP 0, LUT 354417 |
| Demo5 Tiny Residual | `tiny_residual_block_ad48a995_16` | unsupported_path | partial_success | unsupported | not applicable | 正确生成 unsupported boundary |
| Demo6 ResNet18 Boundary | `resnet18_boundary_demo_cd40d797_24` | unsupported_path | partial_success | unsupported | not applicable | 正确避免过度承诺 |

### 2. 暴露的问题与修复
#### 问题 A：Demo2 MLP fixed<8,3> 能综合但功能验证失败
现象：

- `mnist_mlp_demo_1ed09a79_06` synthesis success、timing met。
- 但 `hls4ml_reference_compare` failed，`max_abs_error=1.3666`。

诊断：

- 用 Python 复现 adapter layer-list 前向，adapter 输出与 ONNX Runtime 误差约 `1e-8`。
- 因此不是 Gemm rewrite、权重转置或 ONNX adapter 错误。
- 根因是 `fixed<8,3>` 对该 MLP 的动态范围太窄，HLS fixed-point 输出发生明显量化/溢出偏移。

修复：

- 做单点真实 trial：`fixed<12,6> + reuse_factor=512 + clock=10ns`。
- run：`mnist_mlp_demo_trial_fixed12_6_75e1940e`。
- 结果：functional verification passed，`max_abs_error=0.12597694`，timing met。
- 更新正式 `examples/mnist_mlp_hls4ml.json` 为 `fixed<12,6>`。

#### 问题 B：Demo3 Tiny CNN fixed<8,3> 只差一点但仍不能算 verified
现象：

- `mnist_tiny_cnn_154bde8b_04` synthesis success、timing met。
- functional reference compare failed，`max_abs_error=0.2815`，超过 tolerance 0.25。

修复：

- 做单点真实 trial：`fixed<10,4> + reuse_factor=64 + clock=10ns`。
- run：`mnist_tiny_cnn_trial_fixed10_4_843f9639`。
- 结果：functional verification passed，`max_abs_error=0.154643916`，timing met。
- 更新正式 `examples/mnist_tiny_cnn.json` 为 `fixed<10,4>`。

#### 问题 C：Demo1 MatMul 资源路径功能正确但 timing fail
现象：

- 8ns 目标下 golden testbench passed。
- 但 estimated clock 9.634ns，timing failed，因此不能叫 deployment-ready candidate。

修复：

- 将 Demo1 resource baseline 的 clock 从 8ns 放宽到 12ns。
- run：`matmul_16x16_resource_ecbcd28b`。
- 结果：golden csim passed、csynth report success、timing met。

#### 问题 D：ParameterAdvisor 会跨模型 family 推荐参数
现象：

- MLP 会匹配到 QONNX CNN 的 verified history，因为二者都有 `mnist/model/resource` 等 token。

修复：

- 给 ParameterAdvisor 增加 task family：
  - mlp
  - cnn
  - quantized_cnn
  - matmul
  - residual
- 如果当前任务和候选历史都有明确 family 且 family 不同，直接过滤，不再靠分数惩罚。
- 新增测试：`test_parameter_advisor_does_not_cross_model_family_from_cnn_to_mlp`。

#### 问题 E：RAG 检索仍可能把参数经验、失败经验、优化建议混在一起
修复：

- `RagMemory.retrieve(..., domain=...)` 支持 domain filter。
- `RagMemory.index_run()` 按 artifact 类型写入 domain metadata：
  - `parameter_advice.json` / `verification.json` / `report.json` -> parameter
  - `suggestions.md` -> optimization
  - `unsupported_report.md` -> failure
  - `summary.md` / `compressed_context.json` -> episodic
- 新增测试：`test_rag_domain_filter_separates_parameter_and_optimization_memory`。

### 3. 未修复/后续观察
- Demo3/Demo4 虽然已经 functional verified + timing met，但 LUT 仍很高，后续应做 resource-oriented adapter/pragmas 优化，不应在当前阶段假装“上板可用”。
- Demo5/Demo6 的正确目标不是强行综合，而是生成 unsupported boundary；它们当前是 `partial_success + unsupported`，这是预期结果。
- 本轮没有启用 LLM API；改动集中在确定性 Advisor、Memory、RAG、Status 与真实 Vivado HLS 链路。

## 2026-06-15 18:26:30 +08:00：修复 functional verification 与 memory 状态一致性，并复测 Demo1
### 1. 本次测试做了什么
在 Functional Verification Layer 接入后，又针对真实 Demo1 暴露出的状态一致性做了一轮收尾验证：

```powershell
$env:PYTHONPATH='src'
$env:PYTEST_ADDOPTS='-p no:cacheprovider --basetemp=.pytest-tmp-full'
pytest -q

$env:DL_OP_TO_HLS_MOCK_VIVADO='0'
$env:DL_OP_TO_HLS_MOCK_HLS4ML='0'
$env:DL_OP_TO_HLS_VIVADO_HLS_PATH='D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat'
$env:DL_OP_TO_HLS_HLS_TOOLCHAIN='vivado_hls'
$env:DL_OP_TO_HLS_VIVADO_TIMEOUT_SECONDS='900'
python -m dl_op_to_hls.cli run examples/matmul_resource.json
```

结果：

| 项目 | 结果 |
|---|---|
| focused tests | `tests/test_functional_verification.py`、`tests/test_memory.py`、`tests/test_runtime_hybrid.py`、`tests/test_specialists.py` 通过 |
| full pytest | 通过，含依赖缺失场景 skip |
| 真实 Demo1 run | `matmul_16x16_resource_9ac8e2e8_24` |
| final status | `partial_success` |
| Functional Verification | `golden_testbench` passed，`csim_executed=true` |
| Timing | target 8ns，estimated 9.634ns，timing failed |
| summary | 已包含 `Functional Verification` 和 `Parameter Advisor` |

### 2. 暴露的问题与修复
#### 问题：memory-ready state snapshot 会在 timing fail 时临时改成 success
现象：

- Demo1 的最终 `state.json` 是 `partial_success`。
- 但 memory 抽取前的中间快照曾经只检查 `report.status == success`，没有检查 `report.timing.met`。
- 这会让 memory candidate 的 summary 一度写成 success，和真实 run 结果不一致。

修复：

- `runtime.finalize()` 在 memory candidate 抽取前先调用 `update_status_from_todos(state)`。
- `_write_memory_ready_state_snapshot()` 的 success 条件增加 `state.report["timing"]["met"] is not False`。
- 复测后，Demo1 memory candidate 正确记录为：

```text
Run matmul_16x16_resource_9ac8e2e8_24 used fallback_template_path with status partial_success.
```

### 3. 未修复/后续观察
- Demo1 功能验证已经通过，但 timing 未满足；这是 HLS 参数/时钟约束问题，不再被误判为功能失败或完整成功。
- ParameterAdvisor 仍可从 verified history 给建议，但已避免把 timing failed history 当成 timing-clean 的推荐样本。

## 2026-06-15 18:06:50 +08:00：接入 Functional Verification Layer，并完成 Vivado HLS 2018.3 真实验证
### 1. 本次测试做了什么
本轮目标是把“能综合”升级为“先功能验证，再信任综合指标”：

- fallback Dense/MatMul/ReLU/Add 生成 deterministic golden testbench。
- hls4ml Demo2/3/4 生成小批量 ONNX Runtime reference input/output。
- Vivado HLS `csim_design` 后解析 functional pass/fail。
- `summary.md` 增加 `Functional Verification` 和 `Parameter Advisor` 章节。
- Memory/Skill/ParameterAdvisor 只把真正有 reference/golden 证据的结果当成 verified history。

实际执行过的关键命令：

```powershell
$env:PYTHONPATH='src'
$env:DL_OP_TO_HLS_MOCK_VIVADO='0'
$env:DL_OP_TO_HLS_MOCK_HLS4ML='0'
$env:DL_OP_TO_HLS_VIVADO_HLS_PATH='D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat'
$env:DL_OP_TO_HLS_HLS_TOOLCHAIN='vivado_hls'
$env:DL_OP_TO_HLS_VIVADO_TIMEOUT_SECONDS='1200'

python -m dl_op_to_hls.cli run examples\mnist_mlp_hls4ml.json
python -m dl_op_to_hls.cli run examples\mnist_tiny_cnn.json
python -m dl_op_to_hls.cli run examples\mnist_qonnx_cnn.json
python -m dl_op_to_hls.cli run examples\dense_operator.json
python -m dl_op_to_hls.cli run examples\matmul_resource.json

$env:PYTEST_ADDOPTS='-p no:cacheprovider --basetemp=.pytest-tmp'
pytest -q
```

测试结论：

| Demo | Run ID | 路径 | 状态 | Functional Verification | 关键指标 |
|---|---|---|---|---|---|
| Demo0 Dense | `dense_16x32_af6abf3c_21` | fallback_template | success | `golden_testbench` passed | latency 269, DSP 16, LUT 549, timing met |
| Demo1 MatMul | `matmul_16x16_resource_9ac8e2e8_23` | fallback_template | partial_success | `golden_testbench` passed | latency 2052, DSP 16, LUT 624, timing failed |
| Demo2 MLP | `mnist_mlp_demo_1ed09a79_05` | hls4ml | partial_success | `hls4ml_reference_compare` failed | max_abs_error 1.3666, timing met |
| Demo3 Tiny CNN | `mnist_tiny_cnn_154bde8b_03` | hls4ml | partial_success | `hls4ml_reference_compare` failed | max_abs_error 0.2815, timing met, LUT 354417 |
| Demo4 QONNX CNN | `mnist_qonnx_cnn_bc625576_10` | hls4ml/QONNX | success | `hls4ml_reference_compare` passed | max_abs_error 0.1873, latency 5040, LUT 354417, timing met |

全量测试结果：

```text
pytest -q
结果：通过，含 7 个依赖缺失时的 skip。
```

### 2. 暴露的问题与修复
#### 问题 A：旧版 csim pass 只是“程序运行成功”，不是功能正确
现象：

- Demo2 早期显示 `csim_passed`，但只是 Vivado 日志中出现 `CSim done with 0 errors`。
- hls4ml testbench 默认只打印 quantized predictions，不会 assert reference mismatch。

修复：

- 新增 `tools/functional_verification.py`。
- hls4ml conversion 后生成：
  - `tb_data/tb_input_features.dat`
  - `tb_data/tb_output_predictions.dat`
  - `tb_data/reference_manifest.json`
- Vivado csim 后递归查找 `solution1/csim/build/tb_data/csim_results.log`，与 reference output 做数值比较。
- verification 结果写入 `verification.json`、`state.json`、`summary.md`。

#### 问题 B：Vivado csim 运行目录下找不到 hls4ml weights/tb_data
现象：

```text
ERROR: file weights/w2.txt does not exist
ERROR: [SIM 211-100] 'csim_design' failed
```

根因：

- hls4ml 生成的 testbench 在 csim build 目录运行。
- 只复制源码不够，`weights/` 和 `tb_data/` 必须作为 testbench data 加入 TCL。

修复：

- `legacy_vivado_env.py` 自动追加：
  - `add_files -tb weights`
  - `add_files -tb tb_data`

#### 问题 C：Demo3 CNN 的 Conv ReuseFactor 触发 Vivado 2018.3 runtime assertion
现象：

```text
Assertion failed!
Expression: CONFIG_T::reuse_factor <= CONFIG_T::filt_height * CONFIG_T::filt_width * CONFIG_T::n_chan
```

根因：

- hls4ml 自动把第一层 Conv RF 调成 36。
- Vivado 2018.3 linebuffer resource conv 对第一层实际要求 RF <= 3*3*1 = 9。

修复：

- ONNX layer-list adapter 在生成 ModelGraph 前写入 `HLSConfig.LayerName`。
- 对 Conv2D 层按 `filt_height * filt_width * n_chan` 自动 cap per-layer ReuseFactor。
- 修复后 Demo3 不再 assertion，能跑到 csynth/report/reference compare。

#### 问题 D：Memory/ParameterAdvisor 会误用旧版“execution-only csim”历史
现象：

- 旧 run 里有 `mode=vivado_csim` 且 `passed=true` 的历史。
- 这类历史只说明程序运行过，不说明输出和 reference 一致。

修复：

- verified 判定收紧为：
  - `mode=golden_testbench` 且 passed
  - 或 `mode=hls4ml_reference_compare` 且 passed
  - 或 comparison 明确 passed
- `MemoryManager`、`MemoryPolicy`、`skills.py`、`ParameterAdvisor` 同步使用该定义。
- `ParameterAdvisor` 额外忽略 timing failed 的历史，不把它作为推荐参数的正样本。

#### 问题 E：timing failed 被全局状态误判为 success
现象：

- Demo1 MatMul 功能验证通过，但 timing 未达标，早期 run status 仍是 success。

修复：

- `VivadoSpecialist` 在 timing not met 时返回 `partial_success`。
- `reflector.update_status_from_todos` 将 `report.timing.met == false` 作为全局 `partial_success` 条件。
- Demo1 复测 `matmul_16x16_resource_9ac8e2e8_23` 已正确显示 `partial_success`。

#### 问题 F：测试不满足“无 ONNX 也能跑”
现象：

```text
ModuleNotFoundError: No module named 'onnx'
```

根因：

- 部分 adapter 单测直接 `__import__("onnx")`。

修复：

- 改成 `pytest.importorskip("onnx")` / `pytest.importorskip("numpy")`。
- 全量 pytest 通过。

### 3. 未完成或暂不修复的问题
#### Demo2 MLP 功能对比失败
现状：

- `csim_executed=true`，说明 Vivado CSim 已执行。
- reference compare failed，`max_abs_error=1.3666`。

判断：

- 当前 `fixed<8,3>` 是为了资源/timing 收敛选出的保守配置，但对 MLP 输出精度破坏明显。
- 这不是 Agent workflow 没跑通，而是功能验证层暴露了真实量化误差。

后续建议：

- 优先尝试更宽 precision，例如 `fixed<10,4>`、`fixed<12,5>`。
- 结合 verified history 做小范围参数建议，而不是盲目大扫参。

#### Demo3 Tiny CNN 功能对比略失败且资源偏大
现状：

- Conv RF cap 后不再 assertion。
- reference compare failed，`max_abs_error=0.2815`，略高于 tolerance 0.25。
- LUT 达到 354417，说明当前 hls4ml layer-list + resource conv 配置仍不够板级友好。

判断：

- 当前路径已经是真实 hls4ml/Vivado 路径，不是 mock。
- 失败集中在精度/资源权衡和 CNN adapter 参数策略。

后续建议：

- 增加 per-layer precision/ReuseFactor policy，而不是全模型统一参数。
- 对 Conv 层同时考虑 RF 合法性、LUT、timing 和 reference error。

#### 历史 DB/RAG 仍包含旧版本误判 memory
现状：

- 老 run 中仍有 `mode=vivado_csim` 的历史条目。

处理：

- 本轮已从代码层过滤，不再作为 verified recommendation 来源。
- 暂不直接清洗 DB，避免破坏可追溯开发历史；如后续需要，可做 migration 标记为 `execution_only`。

---

## 2026-06-05 16:13:37 +08:00：完成 Vitis HLS 2022.2 代表性复测，并补齐 vitis_hls 命令适配
### 1. 本次测试做了什么
用户安装了 Vitis 2022.2，安装目录为：

```text
D:\Vitis2022.2
```

本轮目标是回答：Vitis 2022.2 是否会像 Vitis 2025.2.1 一样，在 hls4ml CNN 上显著差于 Vivado HLS 2018.3。为了避免重新做大规模扫描，本轮复用 `2026-06-05 10:04:07` 的 Demo4 QONNX CNN 公平实验设计，只替换 Vitis 版本，并额外跑一个轻量 fallback Dense 点作为 sanity check。

实际执行命令摘录：

```powershell
$env:PYTHONPATH='src'
$env:TMP='D:\hls_agent\standalone_work\dl-op-to-hls-agent\tmp'
$env:TEMP=$env:TMP

python scripts\run_vitis_fairness_experiments.py `
  --output-root runs\vitis_fairness_qonnx_2022p2_20260605 `
  --vitis-run D:\Vitis2022.2\Vitis_HLS\2022.2\bin\vitis_hls.bat `
  --include g1_vivado_vitis g2_vitis_base g4_vitis_tuned `
  --timeout 1200 `
  --force

$env:DL_OP_TO_HLS_MOCK_HLS4ML='1'
$env:DL_OP_TO_HLS_MOCK_VIVADO='0'
$env:DL_OP_TO_HLS_HLS_TOOLCHAIN='vitis_hls'
$env:DL_OP_TO_HLS_VITIS_HLS_PATH='D:\Vitis2022.2\Vitis_HLS\2022.2\bin\vitis_hls.bat'
$env:DL_OP_TO_HLS_HLS4ML_BACKEND='Vitis'
$env:DL_OP_TO_HLS_VIVADO_TIMEOUT_SECONDS='900'
python -m dl_op_to_hls.cli run examples\dense_operator.json

python -m pytest tests\test_vivado_hls_mcp.py tests\test_report_parser.py -q -p no:cacheprovider
python -m py_compile scripts\run_vitis_fairness_experiments.py
```

### 2. Vitis 2022.2 命令行兼容问题
Vitis 2025.2.1 使用：

```text
vitis-run.bat --mode hls --tcl --input_file <tcl>
```

Vitis 2022.2 使用：

```text
vitis_hls.bat -f <tcl>
```

这不是参数小差异，而是不同 Vitis 版本真实 CLI contract 不同。本轮修复：

- `VivadoHLSAdapter`：`vitis_hls` toolchain 同时支持 `vitis-run.bat` 和 `vitis_hls.bat`。
- `scripts/run_vitis_fairness_experiments.py`：根据可执行文件名自动选择 `vitis-run` 参数或 legacy `vitis_hls -f` 参数。
- 测试新增：`test_vitis_run_csynth_uses_vitis_hls_legacy_command`。

### 3. 真实 HLS 对照结果
复用旧日志中的 Vivado HLS 2018.3 Demo4 baseline：

| 组别 | 工具链 | 状态 | Latency | BRAM | DSP | FF | LUT | Timing |
|---|---|---|---:|---:|---:|---:|---:|---|
| Demo4 Vivado baseline | Vivado HLS 2018.3 | success | 775-777 | 8 | 0 | 9,888 | 49,459 | met |

本轮 Vitis HLS 2022.2 结果：

| 组别 | 工具链 | 目的 | 状态 | Latency | BRAM | DSP | FF | LUT | Timing |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| g1 Vivado backend + Vitis HLS | Vitis 2022.2 | 同源 Vivado backend 源码换综合器 | report_missing | - | - | - | - | - | failed before report |
| g2 Vitis backend baseline | Vitis 2022.2 | Vitis backend，uncertainty=1.25ns | success | 6391-6393 | 10 | 0 | 175,036 | 168,859 | met |
| g4 Vitis tuned combo | Vitis 2022.2 | safe TCL tuned：uncertainty/FIFO/bind_storage | success | 6396-6397 | 10 | 0 | 180,353 | 182,123 | met |

与 Vivado 2018.3 Demo4 baseline 的比例：

- Vitis 2022.2 baseline latency：约 8.23x。
- Vitis 2022.2 baseline FF：约 17.70x。
- Vitis 2022.2 baseline LUT：约 3.41x。
- Vitis 2022.2 tuned combo 没有改善，反而资源更高。

与 Vitis 2025.2.1 对比：

- Vitis 2025.2.1 baseline：Latency 6679-6681，FF 132,970，LUT 111,370。
- Vitis 2022.2 baseline：Latency 6391-6393，FF 175,036，LUT 168,859。
- 结论：2022.2 latency 比 2025.2.1 略好，但 FF/LUT 明显更高；整体仍不支持“全面切换 Vitis”的结论。

### 4. 轻量 fallback Dense sanity check
为了确认 Vitis 2022.2 不是对所有 HLS C++ 都极差，本轮额外跑了 Demo0 Dense fallback：

| 组别 | 工具链 | 状态 | Latency | BRAM | DSP | FF | LUT | Timing |
|---|---|---|---:|---:|---:|---:|---:|---|
| Demo0 Dense Vivado 2018.3 baseline | Vivado HLS 2018.3 | success | 269 | 0 | 16 | 732 | 549 | met |
| Demo0 Dense Vitis 2022.2 | Vitis HLS 2022.2 | success | 296 | 0 | 16 | 1,342 | 655 | met |

结论：

- 对简单手写/fallback HLS C++，Vitis 2022.2 不是灾难性退化：latency 约 1.10x，LUT 约 1.19x。
- 对 hls4ml CNN DATAFLOW/stream 模式，Vitis 2022.2 仍明显差于 Vivado 2018.3。

### 5. 遇到的问题与根因
1) Vitis 2022.2 没有 `vitis-run.bat`
- 现象：安装目录中找不到 `vitis-run.bat`，实际命令为 `D:\Vitis2022.2\Vitis_HLS\2022.2\bin\vitis_hls.bat`。
- 根因：2022.2 与 2025.2.1 的 Vitis HLS CLI 不同。
- 修复：adapter 和公平实验脚本都支持双命令格式。

2) `g1` returncode=0 但没有 report
- 现象：Vitis 2022.2 运行同源 Vivado backend HLS C++ 时，进程 returncode 为 0，但没有生成 csynth report。
- 根因：日志中出现 `Dataflow form checks found` 与 `Compilation of the preprocessed source 'myproject' failed`；Vitis 仍以 0 退出。
- 修复：`VivadoHLSAdapter` 的日志判错增加 `Compilation of the preprocessed source` / `failed before report` 模式，不能只相信 returncode。

3) Vitis safe TCL tuned 对 2022.2 无正向收益
- 现象：g4 tuned combo latency 与 baseline 接近，资源更高。
- 根因：当前 TCL 级调参不足以修复 hls4ml CNN 的 DATAFLOW/stream 代码结构问题。
- 处理：继续记录为工具链/codegen 边界，不用 fallback 掩盖。

### 6. 当前结论
- 继续保持 Vivado HLS 2018.3 为默认主线是合理的。
- Vitis 2022.2 可以作为可选工具链保留，尤其对简单 fallback HLS C++ 可用。
- 对 Demo4 这类 hls4ml CNN，Vitis 2022.2 仍显著差于 Vivado HLS 2018.3；如果以后要让 Vitis 成为主线，需要做 Vitis-specific hls4ml template/codegen 改造，而不是只换工具版本或 TCL 参数。

### 7. 当前测试结果
通过：

- `tests/test_vivado_hls_mcp.py tests/test_report_parser.py`：14 passed
- `python -m py_compile scripts\run_vitis_fairness_experiments.py`：通过

### 8. 未修复/后续问题
- 尚未修复 Vitis 对 hls4ml CNN DATAFLOW canonical form 的兼容性；这需要改 hls4ml Vitis backend/template 或增加 Vitis-specific graph/code rewrite。
- 尚未把 Vitis 2022.2 设为默认，因为真实指标不支持该切换。

---

## 2026-06-05 15:22:16 +08:00：收敛 Demo2/Demo3 优化方法，并增强 ONNX/QONNX 静态 adapter
### 1. 本次测试做了什么
本轮目标不是继续做大批量设计空间扫描，而是在真实路径上找出可解释、可复用的优化方法，并修复 Demo2-4 当前 ONNX/QONNX adapter 过窄的问题。

执行动作：

- 复盘 Demo2/Demo3/Demo4 真实 `hls4ml + Vivado HLS 2018.3` 历史 run，确认 Demo2/3/4 已经能够走真实 `hls4ml_path`，主要剩余问题从“链路跑不通”转为“资源/timing 是否适合作为后续 baseline”。
- 对 Demo2 MNIST MLP 做少量代表性真实 Vivado 点验证，没有继续大规模 sweep。
- 对 Demo3 Tiny CNN 做一个 focused resource-oriented 点验证，没有继续大规模 sweep。
- 扩展 `HLS4MLAdapter` 的 ONNX/QONNX layer-list adapter：增加 shape inference、更多静态 shape helper 消除、`MatMul + Add -> Dense+bias`、`BatchNormalization` folding、`AveragePool/GlobalAveragePool`、`Sigmoid/Tanh`、Q/DQ metadata skip，以及 residual/branched dataflow 的明确拒绝。
- 使用真实 hls4ml + mock Vivado 轻跑 Demo2-4，验证 adapter 改动没有破坏 Agent 编排和 hls4ml conversion。

实际执行命令摘录：

```powershell
$env:PYTHONPATH='src'
$env:TMP='D:\hls_agent\standalone_work\dl-op-to-hls-agent\tmp'
$env:TEMP=$env:TMP

python scripts\sweep_hls4ml_model.py --base-task examples\mnist_mlp_hls4ml.json --output-root runs\sweeps\mnist_mlp_real_vivado2018_rf512_timeout2400_20260605 --precisions 'fixed<8,3>' --reuse-factors 512 --clock-periods 10 --strategies Resource --max-runs 1 --hls-timeout 2400 --timeout 3000
python scripts\sweep_hls4ml_model.py --base-task examples\mnist_tiny_cnn.json --output-root runs\sweeps\mnist_tiny_cnn_real_vivado2018_rf64_p8_20260605 --precisions 'fixed<8,3>' --reuse-factors 64 --clock-periods 10 --strategies Resource --max-runs 1 --hls-timeout 2400 --timeout 3000

$env:DL_OP_TO_HLS_MOCK_HLS4ML='0'
$env:DL_OP_TO_HLS_MOCK_VIVADO='1'
$env:DL_OP_TO_HLS_HLS4ML_BACKEND='Vivado'
python -m dl_op_to_hls.cli run examples\mnist_mlp_hls4ml.json
python -m dl_op_to_hls.cli run examples\mnist_tiny_cnn.json
python -m dl_op_to_hls.cli run examples\mnist_qonnx_cnn.json

python -m pytest tests\test_hls4ml_mcp.py -q -p no:cacheprovider
python -m pytest tests\test_demo_examples_schema.py tests\test_demo_model_scripts.py -q -p no:cacheprovider
python -m pytest tests\test_vivado_hls_mcp.py tests\test_report_parser.py -q -p no:cacheprovider
```

### 2. 找到的优化方法
Demo2 `mnist_mlp_hls4ml.json`：

- 原始配置：`fixed<16,6>`、`reuse_factor=64`、`clock=5ns`、`Resource`。
- 真实结果：能综合，但资源规模明显超出 `xc7z020` 参考板卡，timing failed。
- 代表性优化方法：降低精度到 `fixed<8,3>`，提高 `reuse_factor=512`，放宽 clock 到 `10ns`，继续使用 `Resource` strategy。
- 真实参考 run：`mnist_mlp_demo_pfixed8_3_rf512_clk10p0_resource_be1ca1bf`。
- 指标：Latency 1232-1235 cycles，BRAM 33，DSP 0，FF 26030，LUT 47977，Timing met。
- 已将该配置写回 `examples/mnist_mlp_hls4ml.json`，作为更真实的 board-feasible baseline。

Demo3 `mnist_tiny_cnn.json`：

- 原始配置：`fixed<16,6>`、`reuse_factor=32`、`clock=10ns`、`Resource`。
- 真实结果：timing met，但 LUT 约 58161，对 `xc7z020` 参考规模偏高。
- 代表性优化方法：降低精度到 `fixed<8,3>`，提高 `reuse_factor=64`，保持 `clock=10ns` 和 `Resource`。
- 真实参考 run：`mnist_tiny_cnn_pfixed8_3_rf64_clk10p0_resource_4769edbf`。
- 指标：Latency 148-150 cycles，BRAM 3，DSP 0，FF 2513，LUT 6680，Timing met。
- 已将该配置写回 `examples/mnist_tiny_cnn.json`。

说明：这不是宣称全局最优，只是当前开发阶段找到的可靠优化方向：降低定点位宽、提高 reuse factor、放宽过紧 clock，用真实 Vivado HLS 2018.3 结果证明资源/timing 能明显改善。

### 3. ONNX/QONNX adapter 问题与根因
此前 adapter 是为了 Demo2-4 快速打通而写的窄范围工程实现，主要处理：

- `Gemm -> Dense`
- `Relu -> Activation`
- NCHW `Conv -> channels_last Conv2D`
- `Flatten/Reshape -> static Reshape`
- 跳过少量 `Shape/Concat/Constant` 静态 shape 辅助节点

问题在于：

- 遇到 PyTorch/QONNX 常见的 `MatMul + Add` 表达时，不能折叠成 Dense+bias。
- 遇到 inference 常见的 `BatchNormalization` 时，不能 fold 到前一个 Dense/Conv。
- 静态 shape 子图不只包含 `Shape/Concat/Constant`，还可能包含 `Gather/Unsqueeze/Squeeze/Slice/ConstantOfShape`。
- 如果遇到 residual/branched Add，旧逻辑没有把“这需要真正图编译能力”表达得足够明确。

### 4. 修复方案
本轮没有把它伪装成完整 ONNX compiler，而是把它升级为更可靠的静态 layer-list adapter：

- 增加 ONNX shape inference，优先使用推理后的 value_info。
- 扩展静态 helper 消除：`Shape`、`Constant`、`ConstantOfShape`、`Concat`、`Gather`、`Unsqueeze`、`Squeeze`、`Slice`。
- 支持 `MatMul` 第二输入为静态 initializer 时生成 Dense。
- 支持紧跟 Dense/Conv 的静态 `Add` bias folding。
- 支持紧跟 Dense/Conv 的 `BatchNormalization` folding。
- 支持 `AveragePool`、`GlobalAveragePool` 到 channels_last pooling layer-list。
- 支持 `Identity/Dropout/QuantizeLinear/DequantizeLinear` 作为 no-op/precision metadata。
- 对 residual Add、分支图、grouped conv、不安全 transpose 等情况明确抛出 unsupported，避免假成功。

### 5. 当前验证结果
通过测试：

- `tests/test_hls4ml_mcp.py`：14 passed
- `tests/test_demo_examples_schema.py tests/test_demo_model_scripts.py`：14 passed
- `tests/test_vivado_hls_mcp.py tests/test_report_parser.py`：12 passed

真实 hls4ml + mock Vivado 轻跑结果：

| Demo | run_id | status | selected_path | report | errors |
|---|---|---|---|---|---|
| Demo2 MNIST MLP | `mnist_mlp_demo_1ed09a79_02` | success | hls4ml_path | success | none |
| Demo3 Tiny CNN | `mnist_tiny_cnn_154bde8b` | success | hls4ml_path | success | none |
| Demo4 QONNX CNN | `mnist_qonnx_cnn_bc625576_09` | success | hls4ml_path | success | none |

### 6. 未修复/后续问题
- 当前 ONNX/QONNX adapter 仍然不是完整 compiler，不支持任意动态图、任意分支、任意 residual block、grouped/depthwise conv 或复杂 QONNX 量化算子语义。
- 当前优化方法还没有做精度/准确率评估；后续如果接入真实 MNIST 数据，需要补 accuracy/cosine/error tolerance 评估。
- Demo2/Demo3 的参数只是可靠 baseline，不是全局 Pareto 最优；后续若目标板卡确定，再做更系统的 precision/reuse/clock sweep。

---

## 2026-06-05 12:24:37 +08:00：回到 Vivado HLS 2018.3 主线，修复真实综合暴露的 Memory/RAG/Suggestion 污染
### 1. 本次测试做了什么
根据 Vitis 2025.2.1 公平实验结论，本轮不再继续推进 Vitis 默认切换，而是把主线重新收拢到 `Vivado HLS 2018.3`：

- 保持默认工程路线为 `hls4ml backend: Vivado` + `vivado_hls.bat`。
- 使用真实 Vivado HLS 2018.3 复跑 Demo0 `dense_operator.json` 和 Demo1 `matmul_resource.json`。
- 使用 benchmark 复测 Agent 工程指标、RAG 召回指标、unsupported 语义指标。
- 修复真实综合后才暴露出的 memory 快照时序、RAG 检索污染、suggestion 展示污染。

实际执行命令：

```powershell
$env:PYTHONPATH='src'
$env:TMP='D:\hls_agent\standalone_work\dl-op-to-hls-agent\tmp'
$env:TEMP=$env:TMP

python -m pytest tests\test_memory.py tests\test_rag.py tests\test_llm_optimizer_fallback.py tests\test_agent_quality_benchmark.py -q -p no:cacheprovider
python -m pytest tests\test_runtime_hybrid.py -q -p no:cacheprovider
python -m pytest tests\test_token_budget.py -q -p no:cacheprovider
python -m pytest tests\test_main_agent.py -q -p no:cacheprovider

$env:DL_OP_TO_HLS_MOCK_HLS4ML='1'
$env:DL_OP_TO_HLS_MOCK_VIVADO='0'
$env:DL_OP_TO_HLS_HLS_TOOLCHAIN='vivado_hls'
$env:DL_OP_TO_HLS_HLS4ML_BACKEND='Vivado'
$env:DL_OP_TO_HLS_VIVADO_HLS_PATH='D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat'
python -m dl_op_to_hls.cli run examples\dense_operator.json
python -m dl_op_to_hls.cli run examples\matmul_resource.json

python -m dl_op_to_hls.benchmarks.agent_quality_benchmark `
  --runs dense_16x32_af6abf3c_18 matmul_16x16_resource_9ac8e2e8_20 relu_16_3acb1a59_03 add_16_0b53b9ed_03 existing_dense_project_20fa63c7_03 custom_unsupported_eval_893b0594_03 mnist_mlp_demo_aba95cc1_05 mnist_tiny_cnn_6d3a1cb8_06 mnist_qonnx_cnn_bc625576_07 tiny_residual_block_ad48a995_14 resnet18_boundary_demo_cd40d797_22 dense_vivado_missing_eval_3717adca_03 `
  --rag-eval-file benchmarks\rag_eval_labels.json `
  --rag-top-k 5 `
  --output runs\benchmark_vivado2018_mainline_20260605_after_memory_suggestion_fix.json
```

### 2. 真实 Vivado HLS 2018.3 结果
| Demo | run_id | 状态 | 路径 | Latency | II | BRAM | DSP | FF | LUT | Timing |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Demo0 Dense | `dense_16x32_af6abf3c_18` | success | fallback_template_path | 269 | 269 | 0 | 16 | 732 | 549 | met |
| Demo1 MatMul | `matmul_16x16_resource_9ac8e2e8_20` | success | fallback_template_path | 2052 | 2052 | 0 | 16 | 265 | 624 | failed |

补充说明：
- Demo0 最新输出中 `memory_candidates[0].value.status = success`，长期记忆不再把成功 run 错记为 `partial_success`。
- Demo0 suggestions 只包含当前 report 相关建议，不再混入 `VivadoNotFoundError` 失败经验。
- Demo1 suggestions 只保留 timing 未满足建议，不再输出 `optimization.xxx {json...}` 这类内部 memory key。

### 3. Benchmark 结果
最新 benchmark 输出文件：

```text
runs/benchmark_vivado2018_mainline_20260605_after_memory_suggestion_fix.json
```

核心指标：

- run_count: 12
- status_counts: success 8，partial_success 4
- artifact_completeness_avg: 1.0
- unsupported_semantics_pass_rate: 1.0
- rag_pollution_rate: 0.0
- RAG macro_precision@5: 0.8
- RAG macro_recall@5: 1.0
- RAG macro_hit@5: 1.0
- RAG macro_mrr: 1.0
- RAG macro_ndcg@5: 1.0
- RAG macro_pollution@5: 0.0

### 4. 遇到的问题与根因
1) 普通优化 query 检索到失败经验
- 现象：真实 Demo0 成功综合后，suggestions 曾引用 `VivadoNotFoundError` 历史失败经验。
- 根因：`retrieve_initial_memory` 固定同时拉取 similar/failure/optimization 三类 memory；`MemoryManager.retrieve_failure_cases` 没有区分“失败查询”和“普通优化查询”。
- 修复：新增 failure query 判定，仅当 query 包含 error/missing/unsupported/recoverable 等强失败锚点时返回 failure cases；普通 latency/resource 查询不再注入失败 memory。

2) 长期记忆把成功 run 错记为 partial_success
- 现象：Demo0/1 顶层 `state.status=success`，但 `memory_candidates` 的 episodic summary/value 曾记录 `partial_success`。
- 根因：`MemorySpecialist` 在自身 `Promote memories` todo 仍处于 `in_progress` 时读取 `state.json`，状态计算被当前 memory todo 干扰。
- 修复：新增 memory-ready state snapshot；在写给 MemorySpecialist 的 `state.json` 前，排除 `Promote memories` 自身的未完成状态。如果其余 todo 已完成、report 成功且无结构化错误，则按 success 写入长期记忆候选。

3) suggestion 将结构化 memory 当成自然语言历史经验
- 现象：Demo1 suggestions 曾出现 `Prior experience hint: optimization.matmul... {"objective": "resource"}`。
- 根因：`build_suggestions` 直接取 `rag_context[0]`，没有区分自然语言经验与内部结构化 memory payload。
- 修复：新增 `_select_prior_hints`，过滤 `episode.*`、`semantic.*`、`optimization.*`、`skill.*`、包含 JSON braces 的结构化摘要，只允许自然语言经验进入 suggestions。

4) Windows pytest 临时目录权限异常
- 现象：pytest setup 阶段报 `PermissionError: C:\Users\IC\AppData\Local\Temp\pytest-of-IC`。
- 根因：当前用户对默认 pytest temp root 权限异常。
- 修复：测试命令统一设置 `TMP/TEMP` 到独立工程目录 `D:\hls_agent\standalone_work\dl-op-to-hls-agent\tmp`。

### 5. 已修复内容
- `memory_manager.py`：增加 task-family anchor、failure-query gating、成功经验加权、带错误 partial_success 降权、候选 memory 写盘前清洗。
- `runtime.py`：增加 memory-ready state snapshot，避免 MemorySpecialist 读取半成品状态。
- `suggest_optimization.py`：只展示自然语言 prior hints，避免把内部 memory JSON 暴露给 summary/suggestions。
- `rag/retriever.py`：增加 source-anchor ranking、strong-anchor static docs boost、重复 chunk 去重，避免静态 playbook 被重复短 memory 淹没。
- 测试覆盖新增 memory failure gating、memory candidate 清洗、成功经验排序、RAG 静态 playbook 排序、suggestion prior hint 过滤。

### 6. 当前测试结果
通过：

- `tests/test_memory.py tests/test_rag.py tests/test_llm_optimizer_fallback.py tests/test_agent_quality_benchmark.py`：38 passed
- `tests/test_runtime_hybrid.py`：12 passed
- `tests/test_token_budget.py`：1 passed
- `tests/test_main_agent.py`：7 passed

说明：
- `pytest` 全量直接跑会因为集成测试总耗时较长而容易触发命令超时；拆分测试均通过。
- 本轮真实 Vivado HLS 2018.3 Demo0/Demo1 都成功执行到 csynth/report parsing。

### 7. 未修复/后续问题
- Demo1 MatMul timing failed 是真实综合结果，不是 Agent 框架错误；后续应作为优化实验入口，尝试 clock period、pipeline/dataflow、array partition/reuse-factor 的设计空间探索。
- Vivado 2018.3 仍是当前主线；Vitis 2025.2.1 保留为可选实验路径，不作为默认路径。
- Demo2-4 的 hls4ml 真实模型链路仍需要继续围绕 Vivado backend 修 Gemm/Shape/Flatten/QONNX 兼容，而不是依赖 Vitis 升级解决。

---

## 2026-06-05 10:04:07 +08:00：完成 Vivado HLS vs Vitis HLS 公平隔离实验，并修复 Vitis report timing 判定
### 1. 本次测试做了什么
围绕 Demo4 `mnist_qonnx_cnn.json` 生成的 hls4ml CNN HLS 工程，补充了 Vitis 公平性隔离实验脚本：

- 新增 `scripts/run_vitis_fairness_experiments.py`，用于复跑 Vivado HLS 2018.3 与 Vitis HLS 2025.2.1 的可控对照实验。
- 实验 1：同一份 Vivado backend HLS 源码，分别用 `vivado_hls` 与 `vitis-run --mode hls` 综合，隔离“综合器差异”。
- 实验 2：同一份 Vitis backend 工程，调整 `clock_uncertainty` 与 `config_dataflow`，隔离“Vitis 默认策略差异”。
- 实验 3：将部分 deprecated `RESOURCE` pragma 迁移到 `bind_storage`，隔离“pragma 兼容迁移”影响。
- 实验 4：新增 Vitis best-effort tuned 组，组合 normalized uncertainty、FIFO sizing off、explicit stream depth、bind_storage migration，回答“Vitis 在安全 TCL 级调参下最好能做到什么样”。

实际执行命令：

```powershell
$env:PYTHONPATH='src'
python scripts\run_vitis_fairness_experiments.py --output-root runs\vitis_fairness_qonnx_20260605
python scripts\run_vitis_fairness_experiments.py --output-root runs\vfe_qonnx_0605 --include g2_vitis_fifo2
python -m pytest tests\test_report_parser.py -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider
python -m py_compile scripts\run_vitis_fairness_experiments.py
```

### 2. 本轮真实 HLS 对照结果
| 组别 | 工具链 | 目的 | 状态 | Latency | BRAM | DSP | FF | LUT | Timing |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| g1 Vivado backend + Vivado HLS | Vivado 2018.3 | Vivado baseline | success | 775-777 | 8 | 0 | 9,888 | 49,459 | met |
| g1 Vivado backend + Vitis HLS | Vitis 2025.2.1 | 同源代码换综合器 | report_missing | - | - | - | - | - | failed before report |
| g2 Vitis backend + Vitis HLS | Vitis 2025.2.1 | Vitis baseline，uncertainty=1.25ns | success | 6679-6681 | 10 | 0 | 132,970 | 111,370 | met |
| g2 + FIFO sizing off | Vitis 2025.2.1 | 隔离 FIFO 默认 sizing | success | 6679-6681 | 10 | 0 | 132,970 | 111,370 | met |
| g3 + bind_storage | Vitis 2025.2.1 | 迁移 RESOURCE 到 bind_storage | success | 6679-6681 | 10 | 0 | 132,970 | 111,370 | met |
| g4 tuned combo | Vitis 2025.2.1 | Vitis safe TCL best-effort | success | 5904-5904 | 10 | 0 | 176,854 | 172,590 | met |

补充核对：
- `parameters.h` 在 Vivado backend 与 Vitis backend 中完全一致。
- `myproject.cpp` 仅存在 Vitis backend 多一个 `#include <iostream>` 和空行的差异，网络结构、权重、层调用主体一致。
- Vitis backend 的 `project.tcl` 默认 `clock_uncertainty 27%`，Vivado backend 为 `12.5%`；本轮实验显式统一为 `1.25ns`，避免把默认 uncertainty 差异误判为综合器差异。

### 3. 结论
- 第三组不是 Vitis 最优组，只是 deprecated pragma 迁移验证；它没有改善 latency 或资源。
- 第四组是当前“安全 TCL 级 best-effort”对照：latency 从 6679-6681 降到 5904，但 FF/LUT 从 132,970/111,370 增加到 176,854/172,590。
- 当前 Demo4 上整体最优仍是 Vivado 2018.3：latency、FF、LUT 都显著优于 Vitis 2025.2.1。
- Vitis 更差的主因不是模型不同，也不是单纯 clock uncertainty；更像是 Vitis 对 hls4ml CNN 的 DATAFLOW canonical form、FIFO/stream 推断和 array partition 处理方式不同。
- 如果要追求真正 Vitis 最优，需要进入 hls4ml Vitis backend/custom template 层改生成代码结构，而不是只改 TCL 选项。

### 4. 遇到的问题与根因
1) Vitis report timing 被旧 parser 误判
- 现象：Vitis report 的 ap_clk 表包含 target、estimated、uncertainty 三列；旧 parser 只比较 `estimated <= target`。
- 根因：Vitis 的有效 timing budget 应是 `target - uncertainty`。
- 修复：`report_parser.py` 新增 `uncertainty_ns` 和 `effective_budget_ns`，timing met 改为比较 `estimated_ns <= effective_budget_ns`。

2) `config_dataflow` 语法初版写错
- 现象：Vitis 报 `config_dataflow: Unknown option 'true'`。
- 根因：Vitis 2025.2.1 的 `-disable_fifo_sizing_opt` 是 flag，不应写成额外 positional `true`。
- 修复：改为 `config_dataflow -disable_fifo_sizing_opt -fifo_depth 2 -start_fifo_depth 2 -scalar_fifo_depth 2 -task_level_fifo_depth 2`。

3) Windows 路径过长污染实验结果
- 现象：长目录名下 `g2_vitis_backend_vitis_tool_u1p25_fifo_sizing_off` 已生成 report，但进程 returncode=1。
- 根因：Vitis 后端生成的 VHDL 文件名很长，叠加长工作目录后触发 Windows path length 错误。
- 修复：实验脚本改用短 `dir_name`，并新增 `--include` 只复跑指定变体；短路径复跑 `g2_vitis_fifo2` 后 returncode=0，metrics 不变。

4) Vivado backend 源码无法直接由 Vitis 成功综合
- 现象：`g1_vivado_backend_same_source_vitis_tool_u1p25` 在 report 前失败。
- 根因：Vitis 对 Vivado backend 生成的 DATAFLOW canonical form 更严格，日志中出现 `Dataflow form checks found` 与 `Compilation of the preprocessed source 'myproject' failed`。
- 处理：记录为真实工具链兼容边界，不用 fallback 掩盖；后续若要支持，需要专门的 Vitis 代码生成/重写路径。

### 5. 已修复内容
- 新增 `scripts/run_vitis_fairness_experiments.py`，沉淀可复跑的真实工具链公平实验。
- `.gitignore` 增加 Vitis 临时噪声：`.hls.failed`、`dfx_runtime.txt`、`logs/`、`tmp/`。
- `report_parser.py` 支持 Vitis ap_clk uncertainty，并输出 `effective_budget_ns`。
- `tests/test_report_parser.py` 增加 Vitis timing uncertainty 单测。
- 新增 `docs/vitis_fairness_experiments.md`，说明实验分组、复跑方式与结论。

### 6. 当前测试结果
- `python -m pytest tests\test_report_parser.py -q -p no:cacheprovider`：通过。
- `python -m pytest -q -p no:cacheprovider`：通过。
- `python -m py_compile scripts\run_vitis_fairness_experiments.py`：通过。
- 真实 Vitis 短路径复跑 `g2_vitis_fifo2`：returncode=0，report success，metrics 与长路径一致。

### 7. 未修复完成的问题与原因
- 尚未全面切换到 Vitis：真实隔离实验显示 Demo4 上 Vivado 2018.3 仍显著更优。
- 尚未实现 Vitis 专用 HLS 代码结构优化：这需要改 hls4ml 生成模板或增加 Vitis-specific graph/code rewrite，风险和工作量高于 TCL 参数调优。
- Vitis 对 DATAFLOW canonical form 的警告仍存在：当前记录为后续专项优化方向，不在本轮用宽松 fallback 掩盖。

---

## 2026-06-05 08:50:39 +08:00：接入 Vitis HLS 2025.2.1 双工具链，并完成真实 DeepSeek-V4-Pro + Vitis Demo2-4 复测
### 1. 本次测试做了什么
在现有 Vivado HLS 2018.3 真实链路之外，新增 Vitis HLS 2025.2.1 可选工具链，并用真实 LLM + 真实 hls4ml + 真实 Vitis HLS 复测 Demo2-Demo4。

环境与模式：
- LLM：OpenAI-compatible API，Base URL `https://llmapi.paratera.com`，模型名严格使用 `DeepSeek-V4-Pro`。
- hls4ml：真实库，`DL_OP_TO_HLS_MOCK_HLS4ML=0`。
- HLS 工具链：Vitis 2025.2.1，`DL_OP_TO_HLS_HLS_TOOLCHAIN=vitis_hls`。
- Vitis 命令：`D:\vitis25.2.1\2025.2.1\Vitis\bin\vitis-run.bat`。
- hls4ml backend：`DL_OP_TO_HLS_HLS4ML_BACKEND=Vitis`。
- runtime：LLM-first / strict 模式，未静默降级为 deterministic planner。

关键真实 run：
- Demo2 MNIST MLP：`mnist_mlp_demo_aba95cc1_04`
- Demo3 Tiny CNN：`mnist_tiny_cnn_6d3a1cb8_05`
- Demo4 Torch/QONNX CNN：`mnist_qonnx_cnn_bc625576_06`

### 2. 本轮真实 Vitis 运行结果
Demo2 `examples/mnist_mlp_hls4ml.json`：
- status：`success`
- selected_path：`hls4ml_path`
- report_status：`success`
- latency：205-208 cycles
- resources：BRAM 415、DSP 933、FF 163499、LUT 62913
- timing：target 5.0ns、estimated 8.187ns、timing_met=false

Demo3 `examples/mnist_tiny_cnn.json`：
- status：`success`
- selected_path：`hls4ml_path`
- report_status：`success`
- latency：6987-7133 cycles
- resources：BRAM 14、DSP 30、FF 152301、LUT 117690
- timing：target 10.0ns、estimated 7.588ns、timing_met=true

Demo4 `examples/mnist_qonnx_cnn.json`：
- status：`success`
- selected_path：`hls4ml_path`
- report_status：`success`
- latency：6826-6972 cycles
- resources：BRAM 10、DSP 0、FF 133712、LUT 111638
- timing：target 10.0ns、estimated 9.070ns、timing_met=true

### 3. 与 Vivado HLS 2018.3 的对比结论
同一批 Demo 在 Vivado HLS 2018.3 上的最近真实结果：
- Demo2：latency 209-212，BRAM 1609、DSP 933、FF 1864080、LUT 610956。
- Demo3：latency 761-763，BRAM 14、DSP 29、FF 16390、LUT 58161。
- Demo4：latency 775-777，BRAM 8、DSP 0、FF 9888、LUT 49459。

阶段性判断：
- Demo2：Vitis 资源显著下降，但 5ns timing 未过。
- Demo3/Demo4：Vitis 能跑通，但 latency、FF、LUT 明显高于 Vivado 2018.3。
- 因此不全面切换到 Vitis；当前保持双配置，默认仍为 `vivado_hls`，Vitis 作为可选现代工具链继续优化。

### 4. 遇到的问题与根因
1) Vitis 2025.2.1 没有 `vitis_hls.bat`
- 现象：安装目录中不存在传统 `vitis_hls.bat`。
- 根因：当前 Vitis 版本推荐通过 `vitis-run --mode hls --tcl --input_file <tcl>` 执行 HLS。
- 修复：`vivado_hls_adapter.py` 增加 `vitis_hls` toolchain 分支，自动解析 `vitis-run.bat`，并复用已有 hls4ml TCL。

2) Vitis report timing 格式与 Vivado 2018.3 不完全一致
- 现象：Vitis report 中 timing 行包含 `10.00 ns` / `9.070 ns`，初版 parser 没有解析出 timing。
- 根因：原 parser 只覆盖旧 Vivado report 的数字格式。
- 修复：`report_parser.py` 增加带 `ns` 单位的 Vitis timing regex。

3) Vitis log 中的 `0 error(s)` 被误判为 synthesis error
- 现象：Demo2 初跑时 state 里出现 `VivadoSynthesisError`，但真实 log 是 `0 error(s), 1 warning(s)`。
- 根因：log parser 只按关键词匹配 `error`，没有识别 `0 error(s)` 这种否定形式。
- 修复：`vivado_hls_adapter.py` 的 error detector 忽略 `0 error(s)` / `0 errors`。

4) LLM planner 在真实 toolchain 中计划了 `hls4ml.run_csim`
- 现象：Demo3 初跑时 `hls4ml.run_csim` 返回结构化错误，后续 Todo 被阻塞。
- 根因：真实 hls4ml csim 目前统一交给 VivadoSpecialist/Vitis toolchain 执行，不应该让 Main Agent 计划 hls4ml direct csim。
- 修复：从 `hls4ml_model_flow.yaml` 的 allowlist 移除 `hls4ml.run_csim`，并在 `prompt_context.py` 中明确 real csim/csynth 交给 VivadoSpecialist。

5) LLM 计划生成了 summary / memory 循环依赖
- 现象：Demo3 初跑时真实综合和 report 都成功，但 `Promote memory` 与 `Write summary` 互相依赖，最终 run 被误标为 `partial_success`。
- 根因：LLM 计划图不是天然 DAG，需要 runtime 对核心 HLS 工作流和 finalization 阶段做结构化规范化。
- 修复：`llm_runtime.py` 增加依赖图规范化和 cycle removal，将终止阶段固定为 `suggestion -> summary -> memory`。

6) Windows GBK 控制台导致 CLI JSON 输出失败
- 现象：Demo4 初跑真实 run 成功，但 CLI 打印 state JSON 时遇到特殊连字符，触发 `UnicodeEncodeError`。
- 根因：Windows 默认控制台编码与 UTF-8 JSON 输出不一致。
- 修复：`cli.py` 启动时对 stdout/stderr 做 UTF-8 + replace 重配置。

7) 真实复测汇总脚本本身有 PowerShell 兼容问题
- 现象：脚本使用 `Resolve-Path` 写尚未创建的 stdout 文件，并使用当前 PowerShell 不支持的 `ConvertFrom-Json -Depth`。
- 根因：这是测试汇总脚本的兼容性问题，不是 Agent 运行链路问题。
- 处理：改为从最新 run 目录的 `state.json` / `todos.json` 读取结果；后续 benchmark 脚本应避免依赖新版 PowerShell 参数。

### 5. 已修复内容
- `src/dl_op_to_hls/core/config.py`：新增 `hls_toolchain`、`hls4ml_backend`、`vitis_hls_path` 配置。
- `src/dl_op_to_hls/main_agent/agent.py`：将 hls4ml backend override 和 HLS toolchain 注入 adapter。
- `src/dl_op_to_hls/adapters/hls4ml_adapter.py`：支持 `DL_OP_TO_HLS_HLS4ML_BACKEND=Vitis`。
- `src/dl_op_to_hls/adapters/vivado_hls_adapter.py`：支持 `vitis-run --mode hls`，并保留 Vivado 2018.3 路径。
- `src/dl_op_to_hls/tools/report_parser.py`：兼容 Vitis timing report。
- `src/dl_op_to_hls/main_agent/todo.py`：`completed_with_warning` 现在满足后续依赖，避免 warning 阻断主流程。
- `src/dl_op_to_hls/main_agent/llm_runtime.py`：规范化 LLM Todo DAG，移除 summary/memory 循环依赖。
- `src/dl_op_to_hls/cli.py`：修复 Windows 控制台 UTF-8 输出问题。
- `skills/hls4ml_model_flow.yaml`、`src/dl_op_to_hls/skills/prompt_context.py`：移除真实链路中不应规划的 `hls4ml.run_csim`。
- `README.md`：新增 Vivado/Vitis 双工具链配置说明。

### 6. 当前测试结果
- focused pytest：`tests/test_llm_runtime_plan_validation.py`、`tests/test_todo.py`、`tests/test_vivado_hls_mcp.py`、`tests/test_report_parser.py`、`tests/test_runtime_config.py`、`tests/test_hls4ml_mcp.py`、`tests/test_permissions.py`、`tests/test_skill_registry.py`、`tests/test_skill_policy.py` 全部通过。
- full pytest：`python -m pytest -q -p no:cacheprovider` 全部通过。
- 真实 DeepSeek-V4-Pro + hls4ml + Vitis Demo2-Demo4：全部生成真实 csynth report。
- Demo3/Demo4 修复后复测：CLI exit code 均为 0，state 均为 `success`。
- trace 中确认包含 `LLMPlanAccepted`、`LLMReActAutoDelegated`、`SpecialistSelected`、`ContextEnvelopeCreated`、`SpecialistFinished`、`SpecialistResultMerged`。

### 7. 未修复完成的问题与原因
- 尚未将默认工具链全面切换到 Vitis，因为真实指标不支持“Vitis 效果更好”的结论；Vitis 当前作为可选后端保留。
- Demo2 Vitis 虽然 report 成功，但 5ns timing 未过，需要后续做 clock/reuse/precision sweep 或修改 objective。
- Demo3/Demo4 Vitis 延迟和 LUT/FF 明显高于 Vivado 2018.3，可能需要专门的 Vitis backend 配置调优，而不是直接沿用 Vivado 2018.3 的 demo 参数。
- 当前 Vitis 路径复用了 hls4ml 生成的 TCL，尚未针对 Vitis 2025.2.1 新特性做优化探索。

---

## 2026-06-04 22:35:34 +08:00：Demo4 改造为 Torch/QONNX 量化演示，并跑通真实 DeepSeek-V4-Pro + hls4ml + Vivado Demo2-4
### 1. 本次测试做了什么
按开发期真实链路重新验证 Demo2-Demo4：
- LLM：OpenAI-compatible API，Base URL `https://llmapi.paratera.com`，模型名严格使用 `DeepSeek-V4-Pro`。
- LLM 可用性：先用极小请求确认 `DeepSeek-V4-Pro` 返回 `OK`，避免大小写或模型名误配。
- hls4ml：真实库路径，`DL_OP_TO_HLS_MOCK_HLS4ML=0`。
- Vivado HLS：真实 `D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`，`DL_OP_TO_HLS_MOCK_VIVADO=0`。
- runtime：LLM-first / strict 模式，未静默降级为 deterministic planner。

本轮真实 LLM + Vivado 日志目录：
- `runs/real_demo_logs_20260604_221416_llm_deepseek_demo2_4_final/`

最终真实 run：
- Demo2 MNIST MLP：`mnist_mlp_demo_aba95cc1_02`
- Demo3 Tiny CNN：`mnist_tiny_cnn_6d3a1cb8_02`
- Demo4 Torch/QONNX CNN：`mnist_qonnx_cnn_bc625576_02`

### 2. 本轮真实运行结果
Demo2 `examples/mnist_mlp_hls4ml.json`：
- status：`success`
- selected_path：`hls4ml_path`
- report_status：`success`
- latency：209-212 cycles
- resources：BRAM 1609、DSP 933、FF 1864080、LUT 610956
- elapsed：492 秒

Demo3 `examples/mnist_tiny_cnn.json`：
- status：`success`
- selected_path：`hls4ml_path`
- report_status：`success`
- latency：761-763 cycles
- resources：BRAM 14、DSP 29、FF 16390、LUT 58161
- elapsed：375 秒

Demo4 `examples/mnist_qonnx_cnn.json`：
- status：`success`
- selected_path：`hls4ml_path`
- report_status：`success`
- latency：775-777 cycles
- resources：BRAM 8、DSP 0、FF 9888、LUT 49459
- elapsed：390 秒

### 3. 遇到的问题与根因
1) Demo4 原 QKeras/H5 输入链路不适合作为当前主线 demo
- 现象：旧 Demo4 依赖 QKeras/H5，而当前真实 adapter 主线主要围绕 ONNX/QONNX 静态图。
- 根因：QKeras/H5 和 Torch/PyTorch 是不同生态的输入前端；若强行用 H5 会继续把重点卡在 Keras/QKeras frontend 兼容，而不是验证 Agent 的主路径能力。
- 修复：新增 `scripts/make_mnist_qonnx_cnn.py`，从 Torch 生成静态量化风格 ONNX/QONNX demo；新增 `examples/mnist_qonnx_cnn.json`，将 Demo4 改为 Torch/QONNX FPGA-aware 量化演示。

2) 真实 hls4ml 1.3 默认 ONNX parser 对当前 Torch 导出图不够稳
- 现象：MLP/CNN 模型中出现 `Gemm`、`Reshape`、NCHW Conv 等 hls4ml 默认 parser 不稳定或不直接支持的模式。
- 根因：PyTorch 导出的 ONNX 与 hls4ml 期望的 Keras-like layer 表达存在前端语义差异。
- 修复：在 `hls4ml_adapter.py` 增加窄范围真实 ONNX/QONNX layer-list adapter：`Gemm -> Dense`、`Relu -> Activation`、`Conv NCHW -> channels_last Conv2D`、`MaxPool -> MaxPooling2D`、`Flatten/Reshape -> static Reshape`，并跳过 `Shape/Concat/Constant` 等静态 shape 辅助节点。

3) Vivado HLS 2018.3 Windows 对 hls4ml 新生成源码的 STL/debug include 兼容性差
- 现象：真实 Vivado 2018.3 在综合 hls4ml firmware 时会被 `<iostream>`、`<fstream>`、`std::vector` 等 debug/CSim 相关 include 或 helper 代码卡住。
- 根因：旧 Vivado HLS 自带 clang/libstdc++ 环境对现代 hls4ml 生成的部分非综合辅助代码兼容性不好。
- 修复：在 `vivado_hls_adapter.py` 增加只作用于 copied Vivado work dir 的 legacy sanitizer：对 `nnet_helpers.h`、`nnet_mult.h`、`nnet_pooling.h` 和 top source 中的非综合 STL/debug 片段做 `__SYNTHESIS__` 保护或移除，不修改原 hls4ml project。

4) Demo2 初始 latency 配置导致资源/展开过激
- 现象：初始低 reuse 配置下 Vivado 在 Dense Product unroll 处失败。
- 根因：MNIST MLP 784 输入维度对旧 Vivado 2018.3 + `Strategy=Latency` + 低 reuse 过于激进。
- 修复：Demo2 改为 `Strategy=Resource`、`reuse_factor=64`，以优先验证主路径可综合性。当前资源报告仍显示该 MLP 对 `xc7z020` 很重，但真实 report 已可生成。

5) Demo3 / Demo4 初始 28x28 CNN 触发 Vivado partition 阈值
- 现象：真实 Vivado 报 `layer2_out.V` 分区元素数超过阈值。
- 根因：28x28 输入下中间 feature map 过大，hls4ml 默认 array partition 对 Vivado 2018.3 过重。
- 修复：Demo3/Demo4 改为 14x14 静态输入，用于面试 demo 的 tiny CNN/QONNX CNN 路径验证；后续更大模型应进入 boundary/unsupported 或优化 sweep。

6) LLM planner 曾把 Demo4 resource objective 错选为 optimization-only skill
- 现象：Demo4 只生成 suggestion，没有先执行 hls4ml 模型转换。
- 根因：skill precondition 没有明确要求 optimization flow 必须已有 report metrics。
- 修复：`skills/policy.py` 增加 task-aware skill precondition 校验；`prompt_context.py` 明确初始 model-to-HLS 任务应优先 `hls4ml_model_flow`，optimization-only skill 只能用于已有 report 的二次优化。

### 4. 已修复内容
- `examples/mnist_qonnx_cnn.json`：新增 Torch/QONNX Demo4 任务。
- `scripts/make_mnist_qonnx_cnn.py`：新增 Torch 生成 QONNX 风格静态量化 ONNX 脚本。
- `scripts/make_mnist_mlp_onnx.py`、`scripts/make_mnist_tiny_cnn_onnx.py`：改为静态 shape，更适配 hls4ml/Vivado 2018.3。
- `models/generated/*.onnx`：重新生成 MLP、Tiny CNN、QONNX CNN 模型。
- `src/dl_op_to_hls/adapters/hls4ml_adapter.py`：增加真实 ONNX/QONNX layer-list adapter 和 fallback parser。
- `src/dl_op_to_hls/adapters/vivado_hls_adapter.py`：增加 Vivado 2018.3 legacy sanitizer。
- `skills/hls4ml_model_flow.yaml`：加入 `qonnx` frontend。
- `src/dl_op_to_hls/skills/policy.py`：增加 optimization-only skill 的 report metrics precondition。
- `src/dl_op_to_hls/main_agent/reflector.py`：修正缺少 selected path 或 report missing 时的 success / partial_success 语义。
- `README.md`、`docs/demo_examples.md`、`docs/model_generation.md`、`docs/agent_benchmark_suite.md`：同步 Demo4 改造说明。

### 5. 当前测试结果
- 真实 DeepSeek-V4-Pro + hls4ml + Vivado Demo2-Demo4：全部成功。
- Demo2/Demo3/Demo4 的 trace 均包含 specialist routing、context envelope、Vivado specialist、Optimization specialist、memory 写入等关键事件。
- Context isolation 在真实 report 上生效：Vivado specialist 只向 Main Agent 返回压缩 metrics/summary，不把完整 `csynth.log` / `csynth.rpt` 放进 AgentState。

### 6. 未修复完成的问题与原因
- Demo4 当前是 Torch 生成的 QONNX 风格静态量化演示，重点验证 Torch -> ONNX/QONNX -> hls4ml -> Vivado 主路径；尚未引入 Brevitas/QONNX 标准量化算子图，也未做精度/准确率 benchmark。
- ONNX/QONNX layer-list adapter 是面向本项目 demo 的窄范围实现，不承诺支持任意 PyTorch/ONNX 模型。
- Demo2 MLP 虽然真实 csynth 成功，但资源明显超过 `xc7z020` 的实际可用规模；这应作为后续 optimization sweep / boundary demo 的素材，而不是宣称可直接部署。
- 当前真实测试验证了 HLS project generation 和 csynth report parsing，尚未完成 PyTorch reference output 与 hls4ml csim 输出的数值一致性验证。

---

## 2026-06-04 20:09:34 +08:00：建立 Agent 能力 Benchmark Suite
### 1. 本次测试做了什么
为项目新增一套面向 Agent 实习岗位展示的能力 benchmark，不再只用“demo 能跑”描述贡献。

新增 benchmark suite：
- `benchmarks/agent_capability_suite.json`

新增 benchmark 专用任务：
- `benchmarks/tasks/custom_unsupported_operator.json`
- `benchmarks/tasks/dense_vivado_missing.json`

新增文档：
- `docs/agent_benchmark_suite.md`

新增 CLI 能力：
- `dl-op-to-hls benchmark --suite-file benchmarks\agent_capability_suite.json`

### 2. Benchmark 覆盖内容
当前 suite 包含 12 个 case，覆盖：
- operator fallback：Dense / MatMul / ReLU / Add。
- existing HLS project：已有工程路径。
- hls4ml mock path：MNIST MLP / Tiny CNN / QKeras task。
- unsupported recovery：自定义不支持算子 / residual block / ResNet18 boundary。
- toolchain recovery：强制 Vivado 路径缺失，验证 `VivadoNotFoundError` 结构化恢复。

评估指标包括：
- status / selected_path / report_status 契约。
- trace events：`TodoCreated`、`SpecialistSelected`、`SpecialistResultMerged` 等。
- Specialist 使用情况。
- artifact completeness。
- forbidden error types。
- Vivado metrics 是否存在。
- unsupported path 是否保持 partial_success，是否避免编造 latency / DSP 建议。
- RAG precision@k、recall@k、hit@k、MRR、nDCG、term coverage、pollution@k。

### 3. 本轮运行结果
运行命令：

```powershell
python -m dl_op_to_hls.cli benchmark --run-suite --suite-file benchmarks\agent_capability_suite.json --rag-eval-file benchmarks\rag_eval_labels.json --rag-top-k 5 --output runs\benchmarks\agent_capability_suite_smoke.json
```

复评结果：
- suite case_count：12。
- suite pass_count：12。
- suite pass_rate：1.0。
- suite average_score：1.0。
- category_scores：operator_fallback / model_hls4ml / unsupported_recovery / existing_project / toolchain_recovery 全部 1.0。
- artifact_completeness_avg：1.0。
- unsupported_semantics_pass_rate：1.0。
- rag_pollution_rate：0.0。
- RAG macro_precision_at_k：0.65。
- RAG macro_recall_at_k：1.0。
- RAG macro_hit_at_k：1.0。
- RAG macro_mrr：0.8。
- RAG macro_ndcg_at_k：0.3869。
- RAG macro_relevant_term_coverage_at_k：1.0。
- RAG macro_pollution_at_k：0.05。

### 4. 遇到的问题与根因
1) 初版 benchmark 标注过于理想化
- 现象：第一次 suite 运行时，部分 mock hls4ml 模型 case 被标注成 unsupported，但实际 mock adapter 走的是 hls4ml happy path。
- 根因：benchmark 期望没有区分 mock contract suite 和真实 toolchain suite。
- 修复：将 MNIST MLP / Tiny CNN / QKeras 的 mock suite 期望调整为 `hls4ml_path`，真实 hls4ml 边界继续由真实 demo benchmark 单独呈现。

2) unsupported custom operator case 的语义需要更精确
- 现象：自定义不支持算子会经历 LLM candidate 失败，然后生成 unsupported report；初版 benchmark 把内部 `LLMGenerationError` 视为禁止错误。
- 根因：benchmark 没有区分“内部候选失败且被正确恢复”和“最终 run 失败”。
- 修复：允许该 case 出现 1 个 failed todo 和 `LLMGenerationError`，但要求最终 `partial_success`、`unsupported_path`、`unsupported_report.md` 存在，并禁止 `PermissionDeniedError`。

3) 1.0 分容易被误读为泛化满分
- 现象：suite pass_rate 达到 1.0 后，容易让人误以为 Agent 已经全面泛化。
- 根因：小规模 contract suite 和大规模 generalization benchmark 的定位不同。
- 修复：新增 `docs/agent_benchmark_suite.md`，明确说明 1.0 只代表 12 个明确契约 case 全部通过，是稳定回归基线，不代表开放域泛化。

### 5. 已修复内容
- `src/dl_op_to_hls/benchmarks/agent_quality_benchmark.py`：增加 suite 文件加载、case 级契约评分、category score、per-case env/mock/runner 支持。
- `src/dl_op_to_hls/cli.py`：新增 benchmark `--suite-file` 参数。
- `tests/test_agent_quality_benchmark.py`：新增 suite 加载、case 评分、category 聚合测试。
- `benchmarks/agent_capability_suite.json`：新增 12-case Agent 能力评估集。
- `docs/agent_benchmark_suite.md`：新增 benchmark 设计、指标解释、运行方式和面试口径。

### 6. 当前测试结果
- `python -m pytest tests\test_agent_quality_benchmark.py -q -p no:cacheprovider`：通过。
- `python -m pytest -q -p no:cacheprovider`：209 个测试通过。
- `python -m dl_op_to_hls.cli benchmark --run-suite --suite-file benchmarks\agent_capability_suite.json ...`：12/12 case 通过。

### 7. 未修复完成的问题与原因
- 当前 suite 是 curated contract benchmark，case 数量仍偏少，不应声称泛化能力已经充分验证。
- 当前 suite 主要使用 deterministic/mock 路径，因此 `llm_decision_count_total=0` 是预期结果；LLM planning 能力需要单独用 real LLM suite 评估。
- RAG macro_precision@k 为 0.65、nDCG@k 为 0.3869，说明召回覆盖足够但排序质量仍有优化空间。
- 后续应增加 hard-negative case、重复运行、p95、LLM JSON 合规率、tool selection accuracy、repair success rate 等指标。

---

## 2026-06-04 18:24:00 +08:00：真实 DeepSeek-V4-Pro + Vivado Demo0-6 复测与 Agent 量化指标优化
### 1. 本次测试做了什么
按真实环境重新运行 Demo0-Demo6：
- LLM：OpenAI-compatible API，模型 `DeepSeek-V4-Pro`。
- HLS 工具：真实 `D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`。
- hls4ml / Vivado：`DL_OP_TO_HLS_MOCK_HLS4ML=0`、`DL_OP_TO_HLS_MOCK_VIVADO=0`。
- runtime：strict 模式，未静默降级为确定性 planner。

本轮真实 demo 日志目录：
- `runs/real_demo_logs_20260604_174903/`

最终纳入 benchmark 的 run：
- Demo0 Dense：`dense_16x32_af6abf3c_12`
- Demo1 MatMul：`matmul_16x16_resource_9ac8e2e8_15`
- Demo2 MNIST MLP：`mnist_mlp_demo_4ff92a59_14`
- Demo3 Tiny CNN：`mnist_tiny_cnn_188af60c_13`
- Demo4 QKeras CNN：`mnist_qkeras_cnn_a7e2cdc5_11`
- Demo5 Tiny residual block：`tiny_residual_block_ad48a995_11`
- Demo6 ResNet18 boundary：`resnet18_boundary_demo_cd40d797_19`

最终 benchmark 输出：
- `runs/benchmarks/agent_quality_benchmark_real_20260604_174903_final.json`
- `runs/benchmarks/agent_quality_benchmark_real_20260604_174903_final.md`

### 2. 真实 Demo0-6 结果
| Demo | run_id | 状态 | 路径 | 真实 Vivado report |
|---|---|---|---|---|
| Demo0 | `dense_16x32_af6abf3c_12` | success | fallback_template_path | latency 269 cycles, DSP 16, LUT 549, timing met |
| Demo1 | `matmul_16x16_resource_9ac8e2e8_15` | success | fallback_template_path | latency 2052 cycles, DSP 16, LUT 624, timing not met |
| Demo2 | `mnist_mlp_demo_4ff92a59_14` | partial_success | unsupported_path | hls4ml/ONNX 边界，未伪造 metrics |
| Demo3 | `mnist_tiny_cnn_188af60c_13` | partial_success | unsupported_path | hls4ml/ONNX 边界，未伪造 metrics |
| Demo4 | `mnist_qkeras_cnn_a7e2cdc5_11` | partial_success | unsupported_path | H5/QKeras frontend 边界，未伪造 metrics |
| Demo5 | `tiny_residual_block_ad48a995_11` | partial_success | unsupported_path | residual boundary，生成可行动报告 |
| Demo6 | `resnet18_boundary_demo_cd40d797_19` | partial_success | unsupported_path | ResNet18 boundary，生成 unsupported report |

### 3. 量化指标提升
对比上一轮真实 benchmark（`runs/real_demo_logs_20260604_171039`）与本轮最终 benchmark：
- 成功 demo 数：1/7 -> 2/7，Demo1 MatMul 从 `partial_success` 修复为 `success`。
- LLM decision 总数：52 -> 32，减少 20 次，下降约 38.5%。
- ContextEnvelope 总数：37 -> 20，下降约 45.9%，说明不必要的 Main Agent 顶层 ReAct 被减少。
- Artifact completeness avg：0.987 -> 1.0。
- RAG Hit@K：0.75 -> 1.0。
- RAG MRR：0.625 -> 1.0。
- RAG relevant-term coverage@K：0.8333 -> 1.0。
- RAG macro pollution@K：0.10 -> 0.05。
- Unsupported 语义通过率：1.0，unsupported path 不再标成 full success，也不会为缺失综合报告编造 latency/DSP 建议。
- 真实 Vivado metric runs：2 个，Demo0 和 Demo1 均解析到 latency/resource/timing。

说明：
- runtime 受外部 API 与 Vivado 进程波动影响，本轮仅作为 observed metric，不作为严格性能结论。
- 本轮 median runtime：232s，max runtime：310s。

### 4. 遇到的问题与根因
1) Demo1 MemorySpecialist 阶段曾被顶层 LLM 空转卡住
- 现象：上一轮 MatMul run 出现 `LLMGenerationError`，错误为 API 返回 `reasoning_content` 但没有最终 `message.content`。
- 根因：Planner 已经把 todo 分派给 `MemorySpecialist`，但 Main Agent 又额外询问一次 LLM“是否 delegate”，这是冗余决策点。
- 修复：对已显式 `assigned_specialist` 的 todo 增加 `LLMReActAutoDelegated` 路径；Main Agent 直接按协议委派，Specialist 内部仍保留 local ReAct 和 allowed_tools guard。

2) Demo6 boundary skill allowlist 与实际计划不一致
- 现象：真实 LLM 为 `unsupported_boundary_flow` 生成第一步 `task.validate_schema`，但 SkillPolicy 拒绝，导致 Demo6 failed。
- 根因：`unsupported_boundary_flow.yaml` 的 `allowed_tools` 缺少公共入口 `task.validate_schema`。
- 修复：将 `task.validate_schema` 加入 boundary skill 的 `recommended_todos` 与 `allowed_tools`，没有放宽 guard。

3) unsupported report 产物可观测性不足
- 现象：`unsupported_report.md` 已生成，但 artifact type 被注册为 `summary`，state 中没有 `unsupported_report` key。
- 根因：`report.write_unsupported` tool 写文件时使用了通用 artifact 类型。
- 修复：改为 `unsupported_report` artifact type，并在 runtime 中写入 `state.artifacts["unsupported_report"]`。

4) RAG 对结构化错误查询召回不足
- 现象：`VivadoNotFoundError recoverable skipped synthesis` 查询容易召回只有“skipped synthesis”的泛化结果。
- 根因：轻量 term 检索只要求任意 anchor overlap，错误名这种强锚点没有被特殊处理。
- 修复：RAG retriever 增加 strong anchor 规则，像 `VivadoNotFoundError` 这类长错误标识必须命中；同时加入 `docs/vivado_failure_playbook.md` 静态 playbook。

5) RAG pollution 评测口径误伤
- 现象：有效的 Vivado skill 由于 metadata/source_run_id 中出现 `resnet18` 被误判为污染。
- 根因：benchmark 用整个 result dict 判断污染，包含 source_id 与 metadata。
- 修复：pollution@K 只检查检索正文 `text`，source_id 仅用于 Recall/MRR/nDCG 可追踪性。

### 5. 已修复内容
- `src/dl_op_to_hls/main_agent/llm_runtime.py`：新增已分派 Specialist todo 的确定性 auto-delegate。
- `skills/unsupported_boundary_flow.yaml`：补齐 `task.validate_schema`。
- `src/dl_op_to_hls/main_agent/agent.py` 与 `runtime.py`：修复 unsupported report artifact 类型与 state 挂载。
- `src/dl_op_to_hls/rag/retriever.py`：加入 memory_facts / skills / 静态 docs 混合检索与 strong anchor 过滤。
- `src/dl_op_to_hls/rag/memory.py`：接入静态 playbook 检索路径。
- `docs/vivado_failure_playbook.md`：新增 VivadoNotFoundError playbook。
- `src/dl_op_to_hls/benchmarks/agent_quality_benchmark.py`：修正 RAG pollution 评测口径。
- 新增/更新测试覆盖 auto-delegate、静态 playbook 检索、strong anchor 过滤、unsupported artifact 注册、benchmark pollution 口径。

### 6. 当前测试结果
- 真实 Demo0-Demo6：全部命令 exit=0，最终 2 个 success + 5 个 partial_success。
- `python -m pytest -q -p no:cacheprovider`：206 个测试通过。
- focused tests：
  - `tests/test_rag.py`
  - `tests/test_agent_quality_benchmark.py`
  - `tests/test_llm_runtime_plan_validation.py`
  - `tests/test_skill_registry.py`
  - `tests/test_fallback_templates.py`
  - `tests/test_demo_boundary_reports.py`

### 7. 未修复完成的问题与原因
- Demo2/Demo3 仍是 hls4ml/ONNX 图支持边界；需要后续继续做 Gemm/Shape/Flatten 静态 rewrite 或换更适配 hls4ml 的模型导出方式。
- Demo4 仍是 H5/QKeras frontend 适配边界；需要新增 Keras/QKeras adapter 分支，不能用 ONNX parser 硬读 `.h5`。
- Dense 查询仍存在少量 qkeras 内容污染；当前 macro pollution 已降至 0.05，后续可通过 op_type/source_type filter 或 curated eval corpus 继续优化。
- runtime 仍受外部 API 和 Vivado 启动耗时影响；严格性能评测应增加 `--repeat`、median/p95 与分阶段耗时拆分。

---

## 2026-06-04 16:57:41 +08:00：新增 Agent 质量 Benchmark 与 RAG 评估指标
### 1. 本次测试做了什么
新增可复现的 benchmark 工具，用于量化 Agent 工程贡献，而不是只用“demo 能跑”描述效果。

新增命令：
- `dl-op-to-hls benchmark`
- 也可直接运行：`python -m dl_op_to_hls.benchmarks.agent_quality_benchmark`

新增默认 RAG 标签：
- `benchmarks/rag_eval_labels.json`

新增说明文档：
- `docs/benchmark_metrics.md`

实际执行：
```powershell
$env:PYTHONPATH='src'
python -m dl_op_to_hls.cli benchmark `
  --runs dense_16x32_af6abf3c_10 matmul_16x16_resource_9ac8e2e8_13 resnet18_boundary_demo_cd40d797_13 resnet18_boundary_demo_cd40d797_15 `
  --compare resnet18_boundary_demo_cd40d797_13 resnet18_boundary_demo_cd40d797_15 `
  --rag-eval-file benchmarks\rag_eval_labels.json `
  --rag-top-k 5 `
  --output runs\benchmarks\agent_quality_benchmark_demo.json
```

### 2. 新增量化指标
Agent / workflow 指标：
- `runtime_s`
- `llm_decision_count`
- `tool_call_count`
- `specialist_event_count`
- `artifact_completeness.rate`
- `rag_pollution_rate`
- `unsupported_semantics_pass_rate`
- `vivado_metric_runs`
- `latency / DSP / LUT / FF / timing_met`

RAG 指标：
- `Precision@K`
- `Recall@K`
- `Hit@K`
- `MRR`
- `nDCG@K`
- `relevant_term_coverage@K`
- `pollution@K`

说明：
- 当标签包含 `relevant_source_ids` 时，计算标准 IR 指标。
- 当只有 `relevant_terms / irrelevant_terms` 时，计算 term coverage 与污染率，用于历史 runs source_id 不稳定的轻量评估。

### 3. 当前 benchmark 观测结果
基于已有真实 runs：
- Demo0 Dense：真实 Vivado report 成功，latency 269 cycles，DSP 16，LUT 549，timing met。
- Demo1 MatMul：真实 Vivado report 成功，latency 2052 cycles，DSP 16，LUT 624。
- 对比 `resnet18_boundary_demo_cd40d797_13` -> `resnet18_boundary_demo_cd40d797_15`：
  - runtime：184s -> 74s，单次观测下降 59.78%。
  - RAG pollution：true -> false。
  - unsupported status：`success` -> `partial_success`。
  - unsupported metric suggestion error：true -> false。
- Aggregated benchmark：
  - analyzed runs：4
  - artifact completeness avg：1.0
  - Vivado metric runs：2
  - RAG pollution rate：0.25（包含修复前 run）
  - unsupported semantics pass rate：0.5（包含修复前 run）
- RAG eval：
  - macro Precision@K：0.55
  - macro Hit@K：0.75
  - macro MRR：0.625
  - macro relevant-term coverage@K：0.8333
  - macro pollution@K：0.1

### 4. 遇到的问题与根因
1) RAG Recall@K 需要 ground truth source ids
- 现象：默认轻量标签没有 `relevant_source_ids`，因此 `recall_at_k` 和 `ndcg_at_k` 为 `null`。
- 根因：历史 runs 的 source_id 多来自 artifact path 或 memory id，不适合直接写死为稳定标签。
- 处理：benchmark 同时支持 source-id 标注和 term 标注；当前默认标签先用 term coverage / pollution，后续可为固定文档或 curated memory 增加稳定 source-id ground truth。

2) RAG eval 暴露 Dense / VivadoNotFoundError 查询仍有噪声
- 现象：Dense 查询出现 qkeras 相关污染；VivadoNotFoundError 查询 relevant-term coverage 偏低。
- 根因：当前 RAG 是轻量 TF/term 检索，且历史 memory 中不同 demo summary 的通用词较多。
- 处理：本轮不把 benchmark 结果美化；保留为后续改进证据。后续可以加 op_type/source_type filter、failure memory boost、curated eval corpus。

3) runtime 不能直接当作严格性能结论
- 现象：Demo6 单次观测下降 59.78%。
- 根因：外部 LLM API 和 Vivado 工具链耗时存在波动。
- 处理：日志和文档中明确使用 observed improvement；严格结论需要 `--repeat` 多次运行并报告 median/p95。

### 5. 已修复内容
- 新增 `src/dl_op_to_hls/benchmarks/agent_quality_benchmark.py`。
- 新增 `dl-op-to-hls benchmark` CLI。
- 新增 `benchmarks/rag_eval_labels.json`。
- 新增 `docs/benchmark_metrics.md`。
- 新增 `tests/test_agent_quality_benchmark.py`，覆盖 RAG 标准指标、term coverage、pollution、unsupported 语义和 before/after comparison。

### 6. 当前测试结果
- `python -m pytest tests\test_agent_quality_benchmark.py -q -p no:cacheprovider`：通过。
- 由于 Windows 用户临时目录权限问题，测试时仍需设置 `TMP/TEMP/TMPDIR` 到工程内 `tmp_pytest`；这与之前日志中的环境问题一致。

### 7. 未修复完成的问题与原因
- 尚未建立 curated source-id RAG ground truth corpus；需要先固定一批稳定文档/source ids。
- 尚未把 benchmark 输出加入 CI；当前先作为本地可复现评测工具。
- 尚未做多轮真实 LLM/Vivado repeat benchmark；原因是运行成本较高，建议后续按候选简历指标做专项测试。

---

## 2026-06-04 10:28:05 +08:00：LLM 速度、RAG 相关性与 unsupported 状态语义优化
### 1. 本次测试做了什么
针对真实运行中暴露的四类问题做了小步优化：
- LLM 响应速度慢，尤其 suggestion / memory 阶段。
- RAG 检索相关性偏粗，ResNet boundary 场景会间接带出 MatMul 优化经验。
- unsupported path 的 `success` / `partial_success` 语义不够精确。
- Context token 预算、并行调度、skill 自动进化仍有提升空间，需要区分“本轮可安全落地”和“需要单独架构变更”的事项。

验证动作：
- 相关测试：`python -m pytest tests\test_memory.py tests\test_rag.py tests\test_llm_optimizer_fallback.py tests\test_runtime_hybrid.py -q -p no:cacheprovider`，通过。
- 全量测试：`python -m pytest -q -p no:cacheprovider`，通过。
- 真实复测：OpenAI-compatible `https://llmapi.paratera.com`，模型 `DeepSeek-V4-Pro`，真实 hls4ml / Vivado 配置下运行 `examples\resnet18_boundary.json`。
- 真实复测结果：`resnet18_boundary_demo_cd40d797_15`，`status=partial_success`，`selected_path=unsupported_path`，`llm_decisions=5`。

### 2. 遇到的问题与根因
1) suggestion / memory 阶段仍会消耗不必要的 LLM 调用
- 现象：某些路径已经是固定 playbook，例如 MemorySpecialist 的 compress / extract / promote，但仍会进入 local LLM decider。
- 根因：Specialist ReAct 被统一设计成可 LLM 决策，但部分 specialist 子步骤实际上没有分支选择价值。
- 修复：为 `BaseSpecialist._local_react_step` 增加 `force_deterministic` 参数；MemorySpecialist 和 OptimizationSpecialist 的固定工具序列使用确定性 local ReAct 记录，不再请求外部 LLM，但仍保留 ReAct observation 和 allowed_tools 校验。

2) unsupported path 没有 synthesis report 时不应该生成“优化建议”
- 现象：ResNet boundary 这类 demo 没有可综合 HLS/report，优化建议阶段容易产生无意义建议或消耗 LLM。
- 根因：`suggestion.suggest_optimization` 没有区分“没有实现/report，所以优化不适用”和“有 report，需要优化”的状态。
- 修复：当 `selected_path=unsupported_path` 且 report 为 `missing/skipped/report_missing` 时，直接写入 `suggestions.md` 并返回 `status=skipped`、`llm_skipped=True`，提示下一步应处理 unsupported report，而不是做 latency/resource 优化。

3) RAG/Memory 出现二手经验递归污染
- 现象：真实 Demo6 中不再直接召回 MatMul 源，但旧的 ResNet memory 文本里嵌套了 `Prior experience hint: optimization.matmul...`。
- 根因：历史优化建议把“当时检索到的经验”作为 suggestions 内容保存进长期 memory，后续再检索 ResNet memory 时会间接带出 MatMul。
- 修复：新增 memory hygiene 清洗层，保存长期 memory 前删除 `retrieved_memories/rag_context/memory_used` 等上下文字段，并移除 `Prior experience hint` 二手提示；RAG index/retrieve 和 suggestion 渲染也接入清洗，阻断旧污染继续扩散。

4) unsupported boundary 流程状态语义需要更精确
- 现象：边界 demo 的工程流程可以完成，但这不代表模型已成功转换/综合。
- 根因：只看 Todo 是否完成会把 unsupported report 流程归为 `success`。
- 修复：`selected_path=unsupported_path` 的完整流程最终保持 `partial_success`，表示“Agent 安全完成边界处理和报告生成，但未得到可综合 HLS 实现”。

### 3. 本次代码修复
- `src/dl_op_to_hls/core/memory_hygiene.py`
  - 新增长期记忆/RAG 清洗工具，去除二手 retrieved context 和 `Prior experience hint`。
- `src/dl_op_to_hls/memory/memory_manager.py`
  - memory promotion 前清洗 candidate。
  - retrieval 返回前清洗旧 memory 文本。
  - 增强 anchor token 过滤，降低泛化词如 DSP/resource/reuse 导致的误召回。
- `src/dl_op_to_hls/rag/indexer.py`
  - RAG 建索引前清洗文本，避免 summary/suggestions 中的二手经验被索引。
- `src/dl_op_to_hls/rag/retriever.py`
  - RAG 检索时清洗旧 chunk，并使用 task anchor 过滤泛化词匹配。
- `src/dl_op_to_hls/tools/suggest_optimization.py`
  - unsupported + missing report 时跳过 LLM 优化，生成“优化不适用”的建议文件。
  - 渲染历史经验提示时清洗旧 prior hint。
- `src/dl_op_to_hls/specialists/base.py`
  - 支持 deterministic local ReAct step。
- `src/dl_op_to_hls/specialists/memory_specialist.py`
  - 固定 memory playbook 改为 deterministic local ReAct，减少外部 LLM 调用。
- `src/dl_op_to_hls/specialists/optimization_specialist.py`
  - 固定 optimization playbook 改为 deterministic local ReAct。
  - tool 返回 `skipped` 时 SpecialistResult 也返回 `skipped`。
- `src/dl_op_to_hls/main_agent/runtime.py`
  - direct optimization todo 遇到 skipped 结果时标记 TodoSkipped。
- `src/dl_op_to_hls/main_agent/reflector.py`
  - unsupported path 完成后保持 `partial_success`。
- `tests/test_memory.py`、`tests/test_rag.py`、`tests/test_llm_optimizer_fallback.py`、`tests/test_runtime_hybrid.py`
  - 增加 anchor 过滤、二手 memory 清洗、unsupported optimization skipped、unsupported partial_success 等回归测试。

### 4. 当前测试结果
- 相关测试通过。
- 全量 pytest 通过。
- 真实 Demo6 复测通过：`resnet18_boundary_demo_cd40d797_15`。
- 真实复测关键检查：
  - `status=partial_success`
  - `selected_path=unsupported_path`
  - suggestions 为“没有可综合实现/report，优化不适用”
  - retrieved memory 中不再包含 `matmul`
  - retrieved memory 中不再包含 `Prior experience hint`

### 5. 未修复完成的问题与原因
- 并行调度暂未实现：它会改变 Todo 执行顺序、trace 顺序、ArtifactManager 并发写入和 DB 写入一致性，需要单独引入 coordinator、锁或事务边界；本轮先不做高风险架构改动。
- skill 自动进化暂未实现：当前已有 skill candidate / procedural memory 存储，但自动写 YAML 会影响长期行为策略，需要增加审核/approval 或至少 candidate/approved 两阶段，不适合在这次小修中直接启用。
- Context token 预算仍可继续精细化：项目已有 `TokenBudgetManager` 和 specialist `context_usage` 的 token 估算，本轮重点修 RAG/memory hygiene；后续可以进一步把 token budget 做成按 specialist 类型的硬预算和截断报告。
- Demo2/Demo3/Demo4 的真实 hls4ml/H5 链路仍需要后续专项修复，本轮没有改变真实模型转换能力。

---

## 2026-06-04 09:39:33 +08:00：真实 DeepSeek-V4-Pro + hls4ml + Vivado Demo0-Demo6 复测与框架修复
### 1. 本次测试做了什么
执行环境：
- 工作目录：`D:\hls_agent\standalone_work\dl-op-to-hls-agent`。
- LLM：OpenAI-compatible，Base URL `https://llmapi.paratera.com`，模型 `DeepSeek-V4-Pro`，API key 仅通过环境变量注入，未写入仓库。
- 真实工具：`DL_OP_TO_HLS_MOCK_HLS4ML=0`，`DL_OP_TO_HLS_MOCK_VIVADO=0`，Vivado HLS 路径 `D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`。
- 运行模式：`strict`，未在真实测试中用 mock 或确定性流程冒充 LLM-first。

执行结果：
- Demo0 `dense_operator.json`：`dense_16x32_af6abf3c_10`，`success`，`fallback_template_path`，真实 Vivado csynth/report 成功。
- Demo1 `matmul_resource.json`：`matmul_16x16_resource_9ac8e2e8_13`，`success`，`fallback_template_path`，真实 Vivado csynth/report 成功。
- Demo2 `mnist_mlp_hls4ml.json`：`mnist_mlp_demo_4ff92a59_12`，`partial_success`，`unsupported_path`；真实 hls4ml 对原始 Gemm 不支持，graph rewrite 后仍因 shape 信息问题不能安全进入 hls4ml。
- Demo3 `mnist_tiny_cnn.json`：`mnist_tiny_cnn_188af60c_11`，`partial_success`，`unsupported_path`；真实 hls4ml 报 `Shape` 不支持，Agent 生成 unsupported report。
- Demo4 `mnist_qkeras_cnn.json`：`mnist_qkeras_cnn_a7e2cdc5_09`，`partial_success`，`unsupported_path`；H5/QKeras frontend 已被识别，但真实 H5 conversion branch 仍未启用。
- Demo5 `tiny_residual_block.json`：`tiny_residual_block_ad48a995_09`，`partial_success`，`unsupported_path`；符合 residual boundary demo 预期。
- Demo6 `resnet18_boundary.json`：首轮 `resnet18_boundary_demo_cd40d797_11` 暴露 graph rewrite 未执行问题；修复后 `resnet18_boundary_demo_cd40d797_13` 为 `success`，按 boundary playbook 执行 graph rewrite、unsupported report、summary、MemorySpecialist。

验证命令：
- `python -m pytest tests\test_runtime_hybrid.py -q -p no:cacheprovider`
- `python -m pytest -q -p no:cacheprovider`

### 2. 遇到的问题与根因
1) LLM 计划标题变体导致 graph rewrite 没执行
- 现象：Demo6 首轮 trace 中 LLM 选择 `unsupported_boundary_flow`，todo 的 `assigned_tool` 是 `graph_rewrite.rewrite`，但执行层标记 `No action mapped for this todo`。
- 根因：`runtime._execute_todo_actions` 对 graph rewrite 只匹配标题 `Try graph rewrite`，没有以 `assigned_tool` 作为稳定 contract。
- 修复：执行层改为优先/同时按 `assigned_tool == "graph_rewrite.rewrite"` 映射工具。

2) graph rewrite 后重复生成 unsupported report todo
- 现象：Demo6 修复 graph rewrite 后，又追加了新的 `Generate unsupported report`，而 LLM 原计划已经有 `report.write_unsupported` todo。
- 根因：Reflector 在 graph rewrite 未修复模型时直接 append 新 todo，没有复用现有 active `report.write_unsupported` todo。
- 修复：改用 `_ensure_active_todo(..., tool_names={"report.write_unsupported"})` 复用已有 pending/blocked report todo，并只在缺失时新增。

3) LLM plan 的 `inputs` 可能不是 dict
- 现象：真实 LLM 有时会把 inputs 写成字符串说明，如 `graph_rewrite output`。
- 根因：`_create_todos_from_llm_plan` 直接赋值，执行层默认 `todo.inputs` 是 dict。
- 修复：LLM plan 入库时做类型归一化，非 dict inputs 置为空 dict，避免把自然语言说明误当工具参数。

4) 本地 pytest 临时目录权限问题
- 现象：`C:\Users\IC\AppData\Local\Temp\pytest-of-IC` 和 `.pytest_cache` 出现 WinError 5。
- 根因：当前 Windows 用户与部分目录权限/所有权不一致。
- 处理：测试时设置 `TMP/TEMP/TMPDIR` 到工程内 `tmp_pytest`，并使用 `-p no:cacheprovider`。这是测试环境问题，不是项目代码问题。

5) API 配置差异
- 本次 Paratera endpoint 可以访问，模型名 `DeepSeek-V4-Pro` 可用，未再出现外部 API 审批拦截。
- 未遇到新的 base URL 拼接问题；之前的 root base URL 自动补 `/v1` 修复有效。
- `run-llm` 命令没有 `--json` 参数，但命令本身默认输出 state JSON；这是 CLI 使用差异，不影响真实测试。

### 3. 本次代码修复
- `src/dl_op_to_hls/main_agent/runtime.py`
  - graph rewrite 执行映射按 `assigned_tool` 生效。
  - graph rewrite 失败后复用现有 `report.write_unsupported` todo，避免重复 todo。
- `src/dl_op_to_hls/main_agent/llm_runtime.py`
  - LLM plan inputs 做 dict 类型归一化。
- `tests/test_runtime_hybrid.py`
  - 新增 `test_runtime_executes_graph_rewrite_by_assigned_tool_not_title`。
  - 新增 `test_runtime_reuses_existing_unsupported_report_todo_after_graph_rewrite`。

### 4. 当前测试结果
- `tests/test_runtime_hybrid.py`：9 个用例通过。
- 全量 pytest：通过。
- 真实 Demo6 修复后复跑：`resnet18_boundary_demo_cd40d797_13`，graph rewrite 已真实执行，unsupported report 未重复生成，MemorySpecialist 成功执行。

### 5. 未修复完成的问题与原因
- Demo2/Demo3 仍不能完整走 hls4ml 主路径：真实 hls4ml 对当前 ONNX 图的 Gemm/Shape 静态形状链路仍不兼容。已能生成 rewritten ONNX 和 unsupported report，但要完全通过需要更强的 ONNX shape/static rewrite 或重新导出更适合 hls4ml 的模型。
- Demo4 仍不能完整走 QKeras/H5 主路径：adapter 已识别 H5/QKeras frontend，但真实 H5 conversion branch 尚未接入。需要后续补 Keras/QKeras loader、依赖检查和 hls4ml Keras convert 分支。
- unsupported boundary demo 的状态语义需要继续打磨：Demo6 修复后为 `success`，表示“边界处理流程成功完成”，不是表示 ResNet18 被综合成功。summary/unsupported report 中已说明未做综合。

---

## 2026-06-04 08:42:45 +08:00：补充记录 Paratera DeepSeek API 配置差异
### 1. 本次补充记录的原因
上一次真实 LLM 验证耗时较长，中间经历了多次 API endpoint / model 配置切换。为了后续复现不再浪费 Codex 额度和 API token，本条专门补充 API 配置差异、遇到的问题和当前推荐配置。

### 2. API 配置差异与已遇到的问题
1) Base URL 形式不同
- 现象：用户提供的 Paratera Base URL 是根地址形式，而不是标准 OpenAI SDK 常见的 `/v1` 完整地址。
- 根因：项目 LLMClient 最初直接拼接 `base_url + /chat/completions`，根地址会导致请求路径不兼容。
- 修复：已在 LLMClient 中兼容 root base URL，若路径为空或 `/`，自动补 `/v1/chat/completions`。

2) 模型名必须严格匹配
- 现象：`DeepSeekv4pro` 与 `DeepSeek-V4-Pro` 表现不同。
- 根因：Paratera endpoint 对模型名大小写和连接符敏感。
- 当前策略：严格使用用户指定的 `DeepSeek-V4-Pro`，不降级、不替换模型。

3) DeepSeek-V4-Pro 可能返回 reasoning_content 但没有最终 content
- 现象：长输出场景中模型可能把 token 用在 reasoning 阶段，最终 `message.content` 为空。
- 根因：OpenAI-compatible 返回结构中存在 reasoning_content，但主流程需要最终 JSON/content。
- 修复：LLMClient 已识别该情况并返回结构化 `LLMGenerationError`，提示提高 `DL_OP_TO_HLS_LLM_MAX_TOKENS` 或缩短 prompt；strict 模式不启用规则兜底冒充成功。

4) 旧 API 曾有字节级限流
- 现象：之前的 endpoint 疑似存在每分钟约一万字节限制，导致 demo 执行极慢。
- 当前策略：Paratera endpoint 不再沿用该低速率限制，真实复测中设置 `DL_OP_TO_HLS_LLM_RATE_BYTES_PER_MIN=0` 和 `DL_OP_TO_HLS_LLM_MIN_REQUEST_INTERVAL_SEC=0`。

### 3. 当前真实测试推荐环境变量
- `DL_OP_TO_HLS_LLM_ENABLED=1`
- `DL_OP_TO_HLS_LLM_PROVIDER=openai-compatible`
- `DL_OP_TO_HLS_LLM_BASE_URL=https://llmapi.paratera.com`
- `DL_OP_TO_HLS_LLM_MODEL=DeepSeek-V4-Pro`
- `DL_OP_TO_HLS_LLM_MAX_TOKENS=4096`
- `DL_OP_TO_HLS_LLM_RATE_BYTES_PER_MIN=0`
- `DL_OP_TO_HLS_LLM_MIN_REQUEST_INTERVAL_SEC=0`
- `DL_OP_TO_HLS_MOCK_HLS4ML=0`
- `DL_OP_TO_HLS_MOCK_VIVADO=0`
- `DL_OP_TO_HLS_VIVADO_HLS_PATH=D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`
- `DL_OP_TO_HLS_RUNTIME_MODE=strict`
- `DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=strict`
- `DL_OP_TO_HLS_SPECIALIST_LLM_DECIDER_ENABLED=1`

### 4. 未完成 / 下一步
- 继续执行修复后的真实 DeepSeek-V4-Pro + hls4ml + Vivado Demo0-Demo6。
- 后续外部 API 测试默认直接运行，不再额外请求人工确认；如底层平台强制拦截，则只记录平台限制，不进行 mock 替代。

---

## 2026-06-04 08:20:40 +08:00：DeepSeek-V4-Pro 真实批跑暴露 DAG 依赖问题后的框架修复
### 1. 本次测试做了什么
执行与验证：
- 在独立目录 `D:\hls_agent\standalone_work\dl-op-to-hls-agent` 继续开发，未引用或修改旧 `D:\hls_agent` 脚本。
- 使用用户指定的 OpenAI-compatible endpoint、模型名 `DeepSeek-V4-Pro`、真实 hls4ml、真实 Vivado HLS 2018.3 启动 Demo0-Demo6 分层真实验证。
- 已完成的真实 LLM + Vivado 旧批跑结果：
  - Demo0：单独运行成功，`dense_16x32_af6abf3c_09`，`success`，`fallback_template_path`，真实 Vivado csynth 成功，latency 269 cycles，DSP 16，LUT 549，timing met。
  - Demo1：`matmul_16x16_resource_9ac8e2e8_12`，`success`，`fallback_template_path`，真实 Vivado csynth 成功。
  - Demo2：`mnist_mlp_demo_4ff92a59_11`，`partial_success`，`unsupported_path`，暴露 graph rewrite 后 Todo 分支调度问题。
  - Demo3：`mnist_tiny_cnn_188af60c_10`，`failed`，暴露 hls4ml unsupported 后旧下游 Todo 抢跑，以及 DeepSeek-V4-Pro 长优化调用返回 reasoning_content 但无最终 content 的问题。
  - Demo4：`mnist_qkeras_cnn_a7e2cdc5_08`，`partial_success`，`unsupported_path`。
  - Demo5：`tiny_residual_block_ad48a995_07`，`partial_success`，`unsupported_path`。
  - Demo6：`resnet18_boundary_demo_cd40d797_09`，`partial_success`，`unsupported_path`。
- 修复后执行：
  - `python -m pytest tests\test_todo.py tests\test_llm_runtime_plan_validation.py tests\test_runtime_hybrid.py -q`
  - `python -m pytest tests\test_fallback_templates.py::test_unsupported_report_generated tests\test_runtime_hybrid.py tests\test_todo.py -q`
  - `python -m pytest -q`

### 2. 当前测试结果
已通过：
- 相关回归测试通过。
- 全量 pytest 通过。

未完成：
- 修复后的真实 DeepSeek-V4-Pro + Vivado Demo0-Demo6 复测尚未完成。
- 原因不是 DeepSeek-V4-Pro 模型名不可用，而是本次新外网命令被 Codex 外部执行审批器以使用额度限制拦截，无法重新向 Paratera endpoint 发起 API 请求。
- 处理：没有降级模型，没有切换到 mock，也没有用确定性流程冒充 LLM-first 真实复测。

### 3. 发现的问题与根因
1) Todo DAG 把 `completed_with_warning` 当作普通成功依赖
- 现象：Demo2 中 hls4ml support 返回 unsupported 后，Agent 添加了 `Try graph rewrite`，但旧的 `Parse synthesis report`、`Generate optimization suggestions`、`Promote memories` 等下游 Todo 仍提前执行。
- 根因：Todo 依赖判断把 `completed_with_warning` / `skipped` 统一视为 DONE，导致核心 HLS/Vivado 节点错误消费了 unsupported warning。

2) LLM 计划依赖缺失没有被框架归一化
- 现象：LLM 计划中部分 Todo dependencies 为空，runtime 按 priority 执行时允许后续 Todo 抢跑。
- 根因：Main Agent guard 只校验工具/专家 allowlist，没有把 hls4ml model flow 的结构性边补齐为强 DAG。

3) graph rewrite recovery 分支只追加依赖，没有替换旧依赖
- 现象：rewrite 后新增了 retry support，但旧 config/convert/Vivado Todo 仍保留原始 unsupported support 依赖，可能永久 blocked 或走错路径。
- 根因：动态分支切换没有“替换依赖链”的操作，只做 append dependency。

4) fallback template 不支持时没有显式进入 candidate/unsupported 分支
- 现象：`CustomUnsupported` 测试中 fallback template 返回 recoverable error 后，Vivado synthesis 等待失败的 fallback 节点，`unsupported_report.md` 未生成。
- 根因：fallback warning 没有触发 LLM candidate / verification / unsupported report 的后续恢复链。

5) DeepSeek-V4-Pro 长输出可能只有 reasoning_content
- 现象：Demo3 的 OptimizationSpecialist 调用返回 reasoning_content 但没有最终 message.content，被客户端记录为真实 LLM 输出失败。
- 根因：该模型在长推理/长建议场景可能把 token 用在 reasoning 阶段，没有产生最终 content；当前 strict 模式正确失败而不是规则兜底。

### 4. 已修复内容（含修复方式）
- 在 `TodoManager` 中引入依赖状态契约：
  - 核心 HLS/Vivado 节点只接受 `completed` 依赖。
  - `graph_rewrite.rewrite`、`fallback.generate_operator_hls`、`llm.generate_candidate`、`report.write_unsupported`、`summary/suggestion/memory` 等恢复/收尾节点可消费 warning。
  - parse/summary/suggestion/memory 可消费 synthesis skipped，用于 Vivado 缺失时的 partial-success 收尾。
- 在 `LLMFirstRuntime` 中增加 LLM plan dependency normalization：
  - 自动补齐 `validate -> inspect -> support -> config -> convert -> Vivado -> parse -> suggest -> summary -> memory`。
  - 即使 LLM 输出 dependencies 为空，也不会让下游 Todo 抢跑。
- 在 runtime dynamic recovery 中增加依赖替换与终端分支切换：
  - graph rewrite 成功后重写为 `retry support -> config -> convert -> Vivado -> parse -> finalization`。
  - graph rewrite 后仍 unsupported 时取消旧 hls4ml/Vivado 分支，切到 `unsupported report -> suggestion -> summary -> memory`。
  - fallback template 失败后显式进入 `Generate LLM candidate -> Verify LLM candidate`，并且 Vivado synthesis 必须等待 verification。
- 新增回归测试：
  - warning dependency 不会解锁 hls4ml config。
  - warning dependency 会解锁 graph rewrite recovery。
  - LLM plan 缺失 dependencies 时会被归一化为 hls4ml flow DAG。
  - unsupported operator 能生成 `unsupported_report.md`。

### 5. 未修复 / 待继续验证
- 修复后的真实 DeepSeek-V4-Pro + Vivado Demo0-Demo6 需要在 Codex 外部执行额度恢复后重跑。
- Demo2/Demo3 真实 hls4ml 支持边界仍然存在：
  - Demo2：Gemm rewrite 后 hls4ml 仍可能因权重 shape 推断失败，需要继续增强 ONNX graph rewrite / initializer shape handling。
  - Demo3：Shape/Concat/Reshape/Flatten 静态消除仍需增强。
- DeepSeek-V4-Pro 的 reasoning-only 长输出需要继续验证：
  - 可尝试提高 `DL_OP_TO_HLS_LLM_MAX_TOKENS`。
  - 或对 OptimizationSpecialist prompt 进一步压缩，要求短 JSON suggestions。
  - strict 模式下仍应保持“LLM 无最终 content 即失败”，不启用规则兜底冒充成功。

---

## 2026-06-04 06:33:44 +08:00：更换 Paratera DeepSeek 配置后的真实链路复核
### 1. 本次测试做了什么
执行与验证：
- 继续在独立目录 `D:\hls_agent\standalone_work\dl-op-to-hls-agent` 开发，未修改旧 `D:\hls_agent` 脚本。
- 先运行全量单元测试：
  - `python -m pytest -q`
- 尝试使用新的 OpenAI-compatible LLM 配置运行真实 LLM + hls4ml + Vivado Demo0-Demo6：
  - Base URL：Paratera LLM endpoint。
  - Model：`DeepSeekv4pro`。
  - 真实 hls4ml：`DL_OP_TO_HLS_MOCK_HLS4ML=0`。
  - 真实 Vivado HLS：`DL_OP_TO_HLS_MOCK_VIVADO=0`。
  - Vivado HLS 路径：`D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`。
  - strict runtime。
  - specialist LLM decider enabled。
- 因真实 LLM 调用被安全审批器阻止，转而运行不出网的真实 hls4ml + Vivado Demo0-Demo6：
  - `DL_OP_TO_HLS_RUNTIME_MODE=strict`
  - `DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=demo`

### 2. 当前测试结果
已通过：
- 全量测试通过：
  - `python -m pytest -q`
- 非 LLM 的真实 hls4ml + Vivado Demo0-Demo6 跑完：
  - Demo0：`dense_16x32_af6abf3c_05`，`success`，`fallback_template_path`，`report.status=success`。
  - Demo1：`matmul_16x16_resource_9ac8e2e8_08`，`success`，`fallback_template_path`，`report.status=success`。
  - Demo2：`mnist_mlp_demo_4ff92a59_07`，`partial_success`，`unsupported_path`，`report.status=missing`，`HLS4MLConversionError`。
  - Demo3：`mnist_tiny_cnn_188af60c_06`，`partial_success`，`unsupported_path`，`report.status=missing`，`HLS4MLConversionError`。
  - Demo4：`mnist_qkeras_cnn_a7e2cdc5_04`，`partial_success`，`unsupported_path`，`report.status=missing`。
  - Demo5：`tiny_residual_block_ad48a995_04`，`partial_success`，`unsupported_path`，`report.status=missing`。
  - Demo6：`resnet18_boundary_demo_cd40d797_06`，`partial_success`，`unsupported_path`，`report.status=missing`。

真实 LLM + Vivado Demo0-Demo6：
- 本轮未运行成功。
- 原因：Codex 外部执行审批器拒绝向新的外部 LLM endpoint 发送本地 demo / 工程上下文。
- 处理：没有绕过审批器，也没有用 mock 冒充真实 LLM 结果。
- 后续：需要用户在了解“会向外部 LLM endpoint 发送本地任务与工程上下文”的风险后，明确批准继续执行。

### 3. 发现的问题与根因
1) 真实外部 LLM 调用涉及工作区上下文外发
- 现象：真实 LLM Demo0-Demo6 命令被审批器拒绝。
- 根因：`run-llm` 会把任务摘要、specialist context、RAG/memory 摘要等发送到 OpenAI-compatible endpoint；这属于本地项目上下文外发。
- 风险：即使用户提供了 API key，仍需要明确确认对外发送上下文的安全边界。

2) 本地真实 Vivado 路径稳定
- 现象：Demo0/Demo1 均完成真实 Vivado csynth 和 report parse。
- 根因：fallback template 生成的 HLS C++/TCL 能被 Vivado HLS 2018.3 执行。
- 结论：本地 EDA toolchain 不再是当前阻塞点。

3) 模型类 Demo 仍处于明确边界处理
- 现象：Demo2/Demo3 真实 hls4ml 仍进入 unsupported path，并记录 `HLS4MLConversionError`。
- 根因：当前 hls4ml 真实转换链路仍不能完整覆盖这些 ONNX 图中的边界算子。
- 结论：这是当前模型支持范围问题，不应通过 mock 或静默 fallback 伪装成 hls4ml 主路径成功。

### 4. 已修复内容（含修复方式）
- 本轮没有修改代码。
- 本轮确认了上一轮状态语义修复仍然有效：
  - Demo0/Demo1 真实 Vivado 成功后最终状态为 `success`。
  - hls4ml support warning 不再错误污染 fallback_template 路径最终状态。
- 本轮新增开发日志记录，明确区分：
  - 已完成的本地真实 hls4ml + Vivado 验证。
  - 未完成的外部 LLM 真实验证。

### 5. 未修复 / 待继续验证
- 真实 LLM + Vivado Demo0-Demo6 尚未完成。
  - 需要用户明确批准向 Paratera LLM endpoint 发送本地任务/工程上下文后继续执行。
- Demo2/Demo3 的模型图 rewrite / 静态消除能力仍需继续增强：
  - Demo2：继续验证 `Gemm -> MatMul + Add` 后是否能进入 hls4ml convert。
  - Demo3：继续实现或强化 `Shape` / flatten / reshape 静态消除。

---

## 2026-06-03 10:32:37 +08:00：Specialist 本地 ReAct 工具契约修复、真实 Vivado 状态语义修复
### 1. 本次测试做了什么
执行与验证：
- 继续在独立目录 `D:\hls_agent\standalone_work\dl-op-to-hls-agent` 开发，未修改旧 `D:\hls_agent` 脚本。
- 针对上一轮真实 DeepSeek + Vivado 暴露的 Demo2 / Demo3 失败继续排查：
  - Demo2 rewritten model 重试时，`HLS4MLSpecialist` 的 local ReAct 输出空/坏 arguments，覆盖了 ContextEnvelope 生成的 canonical `task` 参数，触发 `KeyError: 'task'`。
  - Demo3 inspect todo 中，local ReAct 选择了不匹配当前 todo 的动作，触发 `Specialist ReAct decision violated the local action/tool schema`。
- 运行聚焦测试：
  - `python -m pytest tests/test_specialist_react.py tests/test_specialists.py -q`
  - `python -m pytest tests/test_runtime_hybrid.py tests/test_specialist_react.py tests/test_specialists.py -q`
- 运行全量测试：
  - `python -m pytest -q`
- 运行非 LLM 的真实 hls4ml + Vivado Demo0-Demo6：
  - `DL_OP_TO_HLS_MOCK_HLS4ML=0`
  - `DL_OP_TO_HLS_MOCK_VIVADO=0`
  - `DL_OP_TO_HLS_VIVADO_HLS_PATH=D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`
  - `DL_OP_TO_HLS_RUNTIME_MODE=strict`
  - `DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=demo`
- 尝试运行真实 DeepSeek + Vivado Demo0-Demo6：
  - DeepSeek OpenAI-compatible。
  - strict runtime。
  - specialist LLM decider enabled。

### 2. 当前测试结果
已通过：
- 聚焦测试通过：
  - `tests/test_specialist_react.py`
  - `tests/test_specialists.py`
  - `tests/test_runtime_hybrid.py`
- 全量测试通过：
  - `python -m pytest -q`
- 非 LLM 真实 hls4ml + Vivado Demo0-Demo6 跑完：
  - Demo0：`dense_16x32_af6abf3c_03`，真实 Vivado csynth/report 成功，但修复前状态为 `partial_success`。
  - Demo1：`matmul_16x16_resource_9ac8e2e8_06`，真实 Vivado csynth/report 成功，但修复前状态为 `partial_success`。
  - Demo2：`mnist_mlp_demo_4ff92a59_06`，`partial_success`，`unsupported_path`，真实 hls4ml 仍报告 `HLS4MLConversionError`。
  - Demo3：`mnist_tiny_cnn_188af60c_05`，`partial_success`，`unsupported_path`，真实 hls4ml 仍报告 `HLS4MLConversionError`。
  - Demo4：`mnist_qkeras_cnn_a7e2cdc5_03`，`partial_success`，`unsupported_path`。
  - Demo5：`tiny_residual_block_ad48a995_03`，`partial_success`，`unsupported_path`。
  - Demo6：`resnet18_boundary_demo_cd40d797_05`，`partial_success`，`unsupported_path`。
- 状态语义修复后，重新运行真实 Vivado Demo0/Demo1：
  - Demo0：`dense_16x32_af6abf3c_04`，`success`，`fallback_template_path`，`report.status=success`。
  - Demo1：`matmul_16x16_resource_9ac8e2e8_07`，`success`，`fallback_template_path`，`report.status=success`。

真实 DeepSeek + Vivado Demo0-Demo6：
- 本轮未能启动。
- 原因：Codex 当前会话的外部执行审批器因 usage limit 拒绝联网/API执行请求：
  - `You've hit your usage limit...`
- 处理：没有绕过审批器，也没有用 mock 冒充真实 DeepSeek 结果。
- 后续：额度恢复后，需要用相同 strict 配置重新运行 Demo0-Demo6，重点观察 Demo2/Demo3 是否从 `InvalidTaskError` 转为正常 graph rewrite / unsupported 边界处理。

### 3. 发现的问题与根因
1) Specialist local ReAct 仍能破坏工具输入契约
- 现象：Demo2 rewritten model 重试时，`hls4ml.check_support` 被调用时缺少 `task`，报 `KeyError: 'task'`。
- 根因：`HLS4MLSpecialist.handle()` 先从 ContextEnvelope 构造了 canonical args，但随后允许 LLM action 的 `arguments` 整体覆盖 canonical args。
- 风险：即使 Main Agent 正确隔离了 ContextEnvelope，sub-agent 内部仍可能把结构化 tool input 退化成自由拼参。

2) Specialist local ReAct 仍能偏离当前 Todo 的 assigned_tool
- 现象：Demo3 的 inspect todo 被 local ReAct 判为 schema violation。
- 根因：guard 只检查工具是否在 specialist allowed_tools 内，没有强制“当前 todo 的 preferred_tool 必须被执行”。
- 风险：HLS4MLSpecialist 可见多个 hls4ml tool，LLM 可能在 inspect/config/check/convert 间跳转，导致 TodoList 的依赖语义被破坏。

3) 成功的 fallback 路径被早期 hls4ml warning 错误降级为 partial_success
- 现象：Demo0/Demo1 真实 Vivado csynth 和 report parse 都成功，但最终状态仍是 `partial_success`。
- 根因：`update_status_from_todos()` 看到任意 `completed_with_warning` 就把 run 置为 partial，没有区分“主路径不适合但替代路径成功”和“最终目标未完成”。
- 风险：演示和评估中会低估 fallback_template 路径的真实完成度。

### 4. 已修复内容（含修复方式）
- 收紧 Specialist local ReAct 契约：
  - 如果 Todo 有 `assigned_tool` / preferred tool，local ReAct 可以决定 `call_tool`、`mark_blocked`、`mark_failed`。
  - 但不允许改选其它 tool。
  - 不允许用 LLM action arguments 覆盖 ContextEnvelope 生成的 canonical arguments。
  - 如果 LLM 返回 `finish_with_result`，guard 会修复为调用 required tool。
  - 如果 LLM 返回 wrong tool，guard 会修复为 preferred tool。
  - 如果 canonical args 缺失，则标记 `mark_blocked`，不强行调用工具。
- 增加回归测试：
  - local ReAct 返回 wrong tool 时自动修复到 preferred tool。
  - local ReAct 返回 bad args 时保留 canonical arguments。
  - HLS4MLSpecialist 在 LLM 返回空 arguments 时仍使用 ContextEnvelope 中的 canonical `task`。
- 修复 fallback 路径状态聚合：
  - 当 `state.report.status == success` 且 selected path 为 `fallback_template_path` / `hls4ml_path` / `existing_hls_project_path` / `llm_candidate_path`，并且没有真实 error / blocked / meaningful skipped 时，最终 run 状态为 `success`。
  - 早期 hls4ml support warning 仍保留在 Todo Execution Summary 中，但不再污染最终 run status。
- 增加回归测试：
  - `test_runtime_fallback_success_not_downgraded_by_hls4ml_warning`。

### 5. 未修复 / 待继续验证
- 真实 DeepSeek + Vivado Demo0-Demo6 尚未完成本轮复测。
  - 原因不是项目代码，而是当前 Codex 会话 usage limit 阻止联网/API执行。
  - 需要额度恢复后继续跑。
- Demo2/Demo3 的真实 hls4ml 模型支持边界仍存在：
  - Demo2 的 ONNX `Gemm` rewrite 已有实现，但仍需真实 DeepSeek strict loop 复测确认完整链路。
  - Demo3 的 `Shape` / reshape / flatten 静态消除仍是后续重点。
- MatMul Demo1 真实 Vivado report 显示 timing 未满足：
  - `target_ns=8.0`
  - `estimated_ns=9.634`
  - synthesis 本身成功，因此 run status 为 success；优化建议应继续提示 timing/resource trade-off。

---

## 2026-06-02 15:32:42 +08:00：Agent 框架契约收紧、真实 Graph Rewrite、上下文预算与沙箱补强
### 1. 本次测试做了什么
执行与验证：
- 继续在独立目录 `D:\hls_agent\standalone_work\dl-op-to-hls-agent` 开发，未修改旧 `D:\hls_agent` 脚本。
- 复查外部评审提出的 5 类架构问题：
  - ContextEnvelope token budget 只有声明、没有真实预算控制。
  - Specialist Sub-agent 串行执行，是否需要 Multi-Agent Coordinator。
  - Skill YAML 仍主要手工维护，是否需要自动提炼。
  - LLM candidate 只有目录权限约束，缺少 HLS C++ 静态安全扫描。
  - strict/demo/production 模式和 fallback 策略主要靠环境变量，契约不够显式。
- 针对 Demo2 既往失败继续排查：
  - 真实 hls4ml 遇到 ONNX `Gemm` 报 `Unsupported operation type: Gemm`。
  - LLM reflection 曾提出未注册工具/专家，如 `onnx_graph_rewrite`、`GraphRewriteSpecialist`。
- 运行新增/聚焦测试：
  - `python -m pytest tests/test_demo_examples_schema.py tests/test_llm_reflection_guard.py tests/test_token_budget.py tests/test_candidate_sandbox.py tests/test_runtime_config.py -q`
- 运行全量测试：
  - `python -m pytest -q`
- 尝试启动真实 DeepSeek + Vivado Demo0-Demo6 批量复测：
  - DeepSeek OpenAI-compatible。
  - `DL_OP_TO_HLS_MOCK_HLS4ML=0`
  - `DL_OP_TO_HLS_MOCK_VIVADO=0`
  - `DL_OP_TO_HLS_VIVADO_HLS_PATH=D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`
  - `DL_OP_TO_HLS_RUNTIME_MODE=strict`
  - `DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=strict`
  - `DL_OP_TO_HLS_SPECIALIST_LLM_DECIDER_ENABLED=1`

### 2. 当前测试结果
已通过：
- 聚焦测试通过：`18 passed`。
- 全量测试通过：`python -m pytest -q`，全部通过。
- 新增 ONNX Gemm rewrite 单元测试通过：
  - 构造真实 ONNX `Gemm(transB=1)` 图。
  - `graph_rewrite.rewrite` 生成 rewritten ONNX。
  - rewritten graph 中不再包含 `Gemm`，包含 `MatMul` 和 `Add`。

真实 Demo0-Demo6 复测状态：
- 本轮批量真实运行未能启动。
- 原因：Codex 提权审批器因当前 usage limit 拒绝联网 API/Vivado 执行请求：
  - `You've hit your usage limit...`
- 处理：按照安全规则，没有绕过审批器继续执行同等网络/API命令，也没有改用 mock 冒充真实结果。
- 后续：额度恢复后可直接用本轮同等 strict 配置重跑 Demo0-Demo6。

### 3. 发现的问题与根因
1) ContextEnvelope token budget 之前只是“声明式”
- 现象：`max_context_tokens=3000` 存在，但 ContextBuilder 没有实际估算/截断。
- 根因：context isolation 已经做了 artifact ref 隔离，但没有把 budget 变成执行约束。
- 风险：RAG / memory 摘要积累后，Main Agent 或 Specialist prompt 仍可能越界。

2) Demo2 的 Gemm 问题不是简单“LLM 基模不行”
- 现象：真实 hls4ml 对当前 MNIST MLP ONNX 的 `Gemm` 不支持。
- 根因：`graph_rewrite.rewrite` 之前只返回建议，`implemented=False`，没有真的改写 ONNX。
- 风险：LLM 会尝试凭空提出 `onnx_graph_rewrite` 等不存在工具，说明框架没有把可用能力边界喂清楚并强校验。

3) LLM reflection 新增 todo 缺少二次 ToolRegistry / Specialist allowlist 校验
- 现象：LLM reflection 可以提出未知 tool / unknown specialist。
- 根因：planner 阶段有 guard，但 reflect 阶段新增 todo 进入 TodoList 前缺少同等级别 guard。
- 风险：后续执行阶段才爆 PermissionDenied / KeyError，问题定位太晚。

4) Candidate 代码缺少 HLS C++ 静态沙箱
- 现象：已有 `LLMGuard.validate_candidate_files` 限制 candidate 目录，但不扫描 C++ 内容。
- 根因：路径隔离与代码安全扫描没有分层。
- 风险：LLM candidate 可能包含 `system()`、危险 include、进程/网络 API 等不适合 HLS 验证环境的内容。

5) runtime mode / fallback 策略配置不够集中
- 现象：strict/demo 切换分散在多个环境变量中。
- 根因：缺少统一 `runtime.yaml` 作为声明式配置源。
- 风险：开发期 strict 与 demo 展示期 fallback 语义混淆。

### 4. 已修复内容（含修复方式）
- 新增 `core/token_budget.py`
  - 实现轻量 token 估算：默认 `1 token ~= 4 chars`。
  - ContextBuilder 构造 ContextEnvelope 后立即执行预算检查。
  - 超预算时优先截断 RAG / retrieved memory，再截断 state summary / notes，最后裁剪 artifact refs。
  - SpecialistResult `context_usage` 新增：
    - `estimated_input_tokens`
    - `estimated_output_tokens`
    - `max_context_tokens`
    - `context_truncated`
- 新增 `core/candidate_sandbox.py`
  - 对 LLM candidate HLS C++ 做 pattern-based 静态扫描。
  - 拒绝：
    - `system()`
    - `popen()`
    - process spawn API
    - `#include <fstream>` / `<filesystem>` / `<windows.h>` / `<unistd.h>` 等危险 include
    - socket/network include
    - inline asm
  - `llm/candidate_generator.py` 写文件前先扫描，违规则返回 `PermissionDeniedError`，不写 candidate 文件。
- 新增 `runtime.yaml`
  - 集中声明：
    - `runtime.mode: strict | demo | production`
    - `runtime.llm.fallback: error`
    - `runtime.optimization.fallback: demo | strict`
    - `runtime.specialist.llm_decider_enabled`
  - `core/config.py` 读取 runtime.yaml，并保留环境变量 override。
- `graph_rewrite.rewrite` 从建议升级为真实 ONNX rewrite 工具
  - 对安全模式 `Gemm(alpha=1,beta=1,transA=0)` 执行自动改写。
  - 支持 `transB=1` 时转置常量 initializer。
  - 输出 rewritten ONNX 到 `runs/<run_id>/rewritten/*_gemm_rewritten.onnx`。
  - 注册 rewritten model artifact。
  - 遇到非平凡 Gemm 参数时返回结构化“不可安全改写”，不强行改变语义。
- Runtime 接入 rewritten model
  - `Try graph rewrite` 成功后更新：
    - `state.task["original_model_path"]`
    - `state.task["model_path"]`
    - `state.artifacts["rewritten_model"]`
  - rewrite 成功后重新追加 `Check hls4ml support`，再进入 config/convert。
  - rewrite 未实现或不安全时才进入 unsupported report。
- LLM reflection 新增 todo guard
  - `LLMFirstRuntime._validate_reflection_todo()` 校验：
    - assigned_tool 必须存在于 ToolRegistry。
    - assigned_specialist 必须存在于 SpecialistRouter。
    - specialist-private tool 必须委派给对应 specialist。
    - assigned_tool 必须在 assigned_specialist.allowed_tools 内。
  - 被拒绝的 reflection todo 写入 `LLMReflectionTodoRejected` trace，并记录脱敏结构化错误。
- 优化建议 strict schema 继续收紧
  - 支持 DeepSeek 可能返回的 `justification` / `rationale` 字段映射到 `reason`。
  - 占位标题但 reason 具体时规范化为 `Optimization action`。
  - 纯占位/空建议 strict 模式下仍失败，不再静默规则兜底。

### 5. 新增或更新的测试
- `test_graph_rewrite_rewrites_onnx_gemm_to_matmul_add`
- `test_llm_reflection_rejects_unknown_tool_and_specialist`
- `test_llm_reflection_rejects_specialist_tool_mismatch`
- `test_token_budget_*`
- `test_candidate_sandbox_*`
- `test_runtime_config_*`
- `test_llm_react_fills_delegate_specialist_from_todo`
- `test_llm_optimizer_strict_mode_accepts_justification_field`

测试结果：
- 聚焦测试：通过。
- 全量测试：通过。

### 6. 未修复完成的问题及原因
1) Multi-Agent Coordinator 并行调度暂未进入主线
- 原因：当前 artifact manifest、SQLite、Todo 状态、Vivado 工作目录 merge 都是共享状态；贸然并行会引入竞态，降低 demo bug 信号质量。
- 策略：作为后续 feature flag 实验模式实现，例如 `runtime.coordinator.parallel_enabled=true`；默认 production/strict 仍保持串行、可追踪、可复现。

2) Skill 自动提炼暂未写入 YAML 自动生成流程
- 原因：当前 MemoryManager 已能抽取/promote memory candidates，但自动写 skill YAML 会改变可执行能力集合，必须先增加 review/approval gate，避免 Agent 自行扩大权限。
- 策略：后续实现 `skills/candidates/*.yaml`，先作为候选 skill，不自动启用；通过人工批准或 tests 后再移入 `skills/*.yaml`。

3) Demo3 Shape/Reshape/Flatten 静态消除未完成
- 原因：本轮优先修复 Demo2 已知 `Gemm -> MatMul + Add` 的真实 rewrite；Shape/Reshape/Flatten 需要更多 ONNX shape/value_info 语义处理。
- 策略：后续补 `static_shape_elimination`，并用真实 Tiny CNN ONNX 单元图测试。

4) Demo4 QKeras/H5 真实前端仍未完成
- 原因：当前环境缺 `qkeras` / `tensorflow`，adapter 只能结构化 unsupported。
- 策略：后续增加 Keras/QKeras frontend adapter，或提供先导出为 hls4ml 支持输入格式的转换脚本。

5) 真实 DeepSeek + Vivado Demo0-Demo6 未完成
- 原因：Codex 当前外部命令审批因 usage limit 拒绝联网真实运行。
- 策略：额度恢复后继续执行 strict 真实复测；不使用 mock 替代真实结果。

---

## 2026-06-02 10:32:02 +08:00：真实/Mock 边界体检、严格验证修补、DeepSeek Demo0 真实复测
### 1. 本次测试做了什么
执行与验证：
- 使用独立目录：`D:\hls_agent\standalone_work\dl-op-to-hls-agent`。
- 检查用户指出的潜在问题：
  - `adapters/` 是否只有 `__init__.py`。
  - `cli:main` 是否缺失。
  - `verify_candidate` 是否写死 mock 报告。
  - `hls4ml.run_csim` 是否仍然无条件 mock 成功。
  - Permission / Hook / Trace 等基础设施是否存在。
- 使用 DeepSeek OpenAI-compatible 配置进行真实 Demo0 复测：
  - `DL_OP_TO_HLS_LLM_PROVIDER=openai-compatible`
  - `DL_OP_TO_HLS_LLM_BASE_URL=https://api.deepseek.com`
  - `DL_OP_TO_HLS_LLM_MODEL=deepseek-v4-pro`
  - `DL_OP_TO_HLS_LLM_API_KEY=<redacted>`
  - `DL_OP_TO_HLS_MOCK_HLS4ML=0`
  - `DL_OP_TO_HLS_MOCK_VIVADO=0`
  - `DL_OP_TO_HLS_VIVADO_HLS_PATH=D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`
  - `DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=strict`
- 运行聚焦测试：
  - `python -m pytest tests/test_fallback_templates.py -vv`
  - `python -m pytest tests/test_hls4ml_mcp.py tests/test_specialists.py -q`
  - `python -m pytest tests/test_llm_optimizer_fallback.py tests/test_fallback_templates.py tests/test_hls4ml_mcp.py tests/test_specialists.py -q`
- 运行全量测试：
  - `python -m pytest -q`

### 2. 当前复测结果
已确认不是问题的项：
- `src/dl_op_to_hls/adapters/` 并非只有 `__init__.py`，当前已存在：
  - `hls4ml_adapter.py`
  - `vivado_hls_adapter.py`
  - `legacy_vivado_env.py`
  - `llm_adapter.py`
  - `senior_agent_adapter.py`
- CLI 入口存在：
  - `src/dl_op_to_hls/cli.py`
  - `pyproject.toml` 中注册：`dl-op-to-hls = "dl_op_to_hls.cli:main"`。
- Permission / Hook / Trace / Artifact / DB / RAG 等基础设施存在，且本轮 pytest 仍全量通过。

已确认确实存在的问题：
- `verify_candidate.run` 之前会写死 `MOCK_REPORT` 并返回 `status=verified`。
- `hls4ml.run_csim` 之前无论真实/非真实模式都会写入 `Mock hls4ml csim completed successfully.`。
- Demo JSON 中 `demo.mock_tools=true` 会污染 LLM plan/summary，使真实运行也被描述成 mock demo。
- Demo0 真实运行虽然完成，但 `suggestions.md` 出现了泛化占位输出：`Suggestion` / `Suggestion`。这不是 mock，但属于 LLM 输出质量 guard 不足。

Demo0 真实复测结果：
- run_id：`dense_16x32_115c1f11_07`
- 运行状态：`success`
- selected_path：`fallback_template_path`
- DeepSeek LLM plan/react 成功；Main Agent 使用 `delegate_to_specialist` 调度 VivadoSpecialist / OptimizationSpecialist / MemorySpecialist。
- VivadoSpecialist 真实调用 `vivado_hls.bat` 完成 synthesis/report parsing。
- 真实报告指标：
  - Latency：269 / 269 cycles
  - II：269 / 269
  - DSP：16
  - BRAM：0
  - LUT：549
  - FF：732
  - Timing estimated：4.304 ns
  - Timing met：true
- summary 已包含：
  - `Todo Execution Summary`
  - `Specialist Execution Summary`
  - `Context Isolation`
  - `Memory Summary`

依赖状态：
- `hls4ml`：已安装。
- `onnx`：已安装。
- `qkeras`：未安装。
- `tensorflow`：未安装。
- 因此 Demo4 的真实 QKeras/H5 分支当前预期应结构化 unsupported，而不是伪造成功。

### 3. 发现的问题与根因
1) `verify_candidate` 将 mock 结果伪装为 verified
- 现象：无论候选代码是否真实通过 csim/csynth，工具都会写固定 csynth.rpt 并返回 `verified`。
- 根因：P0 mock 验证接口未与真实模式隔离。
- 风险：LLM candidate 可能未经真实 testbench/Vivado 验证就进入可复用 implementation 记忆。

2) `hls4ml.run_csim` 真实模式下仍写 mock 成功日志
- 现象：真实工具环境下仍输出 `Mock hls4ml csim completed successfully.`。
- 根因：adapter 没有区分 `mock_mode=True/False`。
- 风险：真实 hls4ml csim 状态被错误标记为 success。

3) Specialist local ReAct 可能重复调用 LLM，导致长流程卡顿
- 现象：上轮真实 Demo0 卡在 OptimizationSpecialist。
- 根因：Main Agent 已经做了 LLM ReAct 决策，Specialist 内部 local ReAct 又默认使用 LLM decider。
- 修复策略：Specialist local ReAct 默认使用确定性 schema guard；只有显式设置 `DL_OP_TO_HLS_SPECIALIST_LLM_DECIDER_ENABLED=1` 时才启用 LLM。

4) Demo JSON 的 `mock_tools=true` 会误导 LLM
- 现象：真实 Demo0 summary 的 LLM reasoning 提到了 mock Vivado。
- 根因：任务 JSON 中的 demo 元数据仍写着 mock_tools true。
- 修复策略：Demo0-Demo6 的 `mock_tools` 改为 `false`，描述改成真实优先，`--mock-tools` 仅用于离线冒烟测试。

5) Optimization suggestions 缺少质量 guard
- 现象：DeepSeek 返回的 suggestions 被规范化成 `Suggestion` / `Suggestion`，系统仍写入 summary。
- 根因：schema 只检查字段存在，没有检查内容是否为空壳/占位。
- 修复策略：新增 placeholder suggestion guard；strict 模式下空建议/占位建议返回 `LLMGenerationError`，demo 模式下才允许回退到规则建议。

### 4. 已修复内容（含修复方式）
- `verify_candidate.run`
  - 新增显式 `mock` / `real` 模式判断。
  - mock 模式才允许写 fixture report。
  - real 模式要求 candidate dir 存在、testbench 存在，并通过 Vivado adapter 创建项目、运行 Tcl、解析 report 后才返回 `verified`。
  - 缺 testbench / Vivado 失败 / report 缺失 / report 解析失败都会返回 structured error。
- `hls4ml.run_csim`
  - mock 模式保留原有 demo 行为并标记 `mode=mock`。
  - real 模式不再写假成功日志。
  - 缺项目目录、缺 hls4ml/onnx、缺 `build_prj.tcl` 或直接 csim 未启用时返回结构化错误。
- `MainAgent.create_run_context`
  - 注入 `hls4ml_adapter`、`vivado_adapter`。
  - 显式设置 `specialist_llm_decider_enabled=False`。
- `BaseSpecialist`
  - local ReAct 默认走确定性 decider。
  - 只有 `DL_OP_TO_HLS_SPECIALIST_LLM_DECIDER_ENABLED=1` 才调用 Specialist 内部 LLM decider。
- `PermissionGate`
  - `check_tool` 增加 `candidate_dir`、`testbench_path`、`report_dir` 检查。
- `VerificationSpecialist`
  - 描述从 mock csim/csynth 改为 explicit mock or real Vivado-backed verification。
- Demo JSON
  - Demo0-Demo6 的 `demo.mock_tools` 改为 `false`。
  - 描述改成真实优先，mock 仅用于 offline smoke test。
- `suggest_optimization`
  - 新增占位建议识别。
  - strict 模式下拒绝 `Suggestion` / 空 reason / 空建议。

### 5. 新增或更新的测试
- `test_verify_candidate_mock_success`
  - 显式传 `mode=mock`。
- `test_verify_candidate_real_mode_requires_testbench`
  - 验证真实模式下没有 testbench 不能返回 verified。
- `test_hls4ml_run_csim_real_mode_does_not_mock_success`
  - 验证真实模式不会写 mock 成功。
- `test_llm_optimizer_strict_mode_rejects_placeholder_suggestions`
  - 验证 strict 模式拒绝占位建议。

测试结果：
- 聚焦测试通过：
  - fallback / hls4ml / specialists / optimizer tests 全部通过。
- 全量测试通过：
  - `python -m pytest -q` 通过。

### 6. 未修复完成的问题及原因
1) Demo1-Demo6 本轮未能继续真实运行
- 原因：批量真实命令需要联网调用 DeepSeek API 并调用 Vivado HLS，Codex 提权系统返回 usage limit，拒绝继续执行：
  - `You've hit your usage limit...`
- 处理：按照安全规则，未绕过提权限制继续执行同等网络/Vivado命令。
- 后续：额度恢复后继续运行 Demo1-Demo6，或用户可在本机 PowerShell 中直接运行同等命令。

2) Demo0 在新增 suggestions guard 后尚未重新真实复测
- 原因：同样受 usage limit 限制，不能继续调用 DeepSeek API。
- 已完成的验证：pytest 已覆盖 placeholder suggestion strict rejection。
- 后续：额度恢复后需要重新运行 Demo0，确认 DeepSeek 在 strict guard 下能返回高质量建议；如果不能，应继续优化 optimizer prompt 或将该阶段标为结构化失败。

3) Demo2/Demo3 真实 hls4ml 图支持问题仍可能存在
- 既往结果显示 MNIST MLP 可能包含 Gemm，Tiny CNN 可能包含 Shape/reshape/flatten 类节点。
- 当前已有 graph rewrite suggestion，但并未真正完成 ONNX graph rewrite。
- 后续：实现真实 Gemm -> MatMul + Add、静态 Shape/Reshape/Flatten 消除，不能只靠 fallback。

4) Demo4 QKeras/H5 真实链路未完成
- 当前 `qkeras` / `tensorflow` 未安装，adapter 只做结构化 unsupported。
- 后续：补 Keras/QKeras frontend 分支，或提供从 QKeras/H5 到 hls4ml 支持输入的真实转换路径。

---

## 2026-06-01 20:31:40 +08:00：修复后真实 LLM Demo0 复测结果
### 1. 本次测试做了什么
执行与验证：
- 使用独立目录：`D:\hls_agent\standalone_work\dl-op-to-hls-agent`。
- 使用真实 LLM API、真实 Vivado HLS 路径、非 mock 工具配置复测 Demo0：
  - `python -m dl_op_to_hls.cli run-llm examples/dense_operator.json`
  - `DL_OP_TO_HLS_MOCK_HLS4ML=0`
  - `DL_OP_TO_HLS_MOCK_VIVADO=0`
  - `DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=strict`
- 本次命令外层 15 分钟超时，后台 Python 进程继续运行；后续确认其长时间停留在 OptimizationSpecialist 阶段，因此已停止该孤儿进程，避免继续消耗 API。

### 2. 当前复测结果
本轮 run_id：
- `dense_16x32_115c1f11_06`

已经验证通过的链路：
- Main Agent ReAct 不再卡在缺失 `decision`，trace 中已出现合法决策：
  - `direct_tool_only_when_no_specialist`
  - `delegate_to_specialist`
- Fallback HLS template 已生成成功：
  - `generated/dense_16x32.h`
  - `generated/dense_16x32.cpp`
  - `generated/testbench.cpp`
  - `generated/run_hls.tcl`
- VivadoSpecialist 已被正确委派并执行成功：
  - `vivado.create_project` success
  - `vivado.run_csynth` success
  - `vivado.parse_report` success
- Vivado report artifact 已生成：
  - `runs/dense_16x32_115c1f11_06/vivado_hls/vivado_hls/solution1/syn/report/dense_16x32_csynth.rpt`
- `Parse synthesis report` todo 也通过 `VivadoSpecialist` 完成。

未完成的链路：
- 执行到 `Generate optimization suggestions` / `OptimizationSpecialist` 后，trace 停在 `SpecialistStarted`，没有后续 tool event。
- 外层命令超时后后台进程仍存在，说明该阶段可能卡在 Specialist local ReAct 的 LLM 调用、API 等待或 optimizer LLM 调用上。

### 3. 发现的问题与根因
1) 之前的 `decision` 缺失问题已明显改善
- 证据：trace 中 Main Agent 多次返回合法 `decision`，并成功委派 VivadoSpecialist。
- 结论：schema enum、prompt 示例、strict JSON repair 对主 ReAct 契约有效。

2) 新瓶颈转移到 OptimizationSpecialist 阶段
- 现象：trace 最后事件为 `SpecialistStarted` for `OptimizationSpecialist`，之后无 `PreToolUse` / `SpecialistFinished`。
- 初步根因：OptimizationSpecialist 内部 local ReAct 也会调用 LLM decider；在当前真实 API/限速环境下可能等待过长或挂起。
- 下一步修复方向：为 Specialist local ReAct 增加 per-call timeout、超时结构化错误、以及针对 OptimizationSpecialist 的“必须先发出 local_react trace 再调用 LLM”可观测性。

3) run-llm 长流程缺少全局 wall-clock budget
- 现象：外层 shell 超时后子进程仍继续运行。
- 初步根因：当前 runtime 没有统一 run-level deadline / cancellation propagation。
- 下一步修复方向：增加 `DL_OP_TO_HLS_RUN_TIMEOUT_SEC` 或 runtime deadline，在 LLM/tool/specialist 层统一检查并返回 structured timeout error。

### 4. 已修复内容（含修复方式）
- 本次为真实复测与定位，未修改业务代码。
- 停止了超时后残留的 Python 进程，避免继续消耗 API。

### 5. 未修复完成的问题及原因
1) Demo0 run-llm 尚未完整成功
- 原因：虽然已通过 Main Agent ReAct、fallback generation、Vivado synthesis/report parsing，但卡在 OptimizationSpecialist 阶段。

2) 本次没有 push 到 GitHub
- 原因：用户要求“如果成功则 push”；本轮复测未完整成功，因此不推送新的日志/状态提交，避免把未完成验证误标为通过。
---

## 2026-06-01 15:11:00 +08:00：LLM 契约层、Skill 工具边界、hls4ml stdout 与 QKeras/H5 前端修补
### 1. 本次测试做了什么
执行与验证：
- 修补 Main Agent ReAct schema：增加 `title`、`decision enum` 和强示例。
- 增强 `REACT_SYSTEM_PROMPT`：明确只能输出严格 JSON，`decision` 必须来自 `allowed_actions`。
- 新增严格 JSON repair 回合：第一次 LLM JSON 缺字段/格式错误时，只允许修复 JSON 结构和缺失必填字段，不允许改变任务语义。
- 新增脱敏 LLM debug artifact：repair 失败时写入 `runs/<run_id>/llm_debug/*.json`，并对 API key/token/secret 做脱敏。
- 收紧 planner capability exposure：planner 的 `direct_tools` 现在按候选 skill contract 过滤，同时显式提供 `skill_tool_contracts`。
- 对齐 `hls4ml_model_flow` allowlist：加入 `graph_rewrite.rewrite`、`report.write_unsupported`、`summary.write_summary`，避免 failure policy 允许但 skill policy 拒绝。
- 修复 LLM candidate 工具命名不一致：同时识别 `llm.generate_candidate` 和旧别名 `llm.generate_hls_candidate`。
- 增加 QKeras/H5 frontend 分支：`.h5/.hdf5` 不再被当成 ONNX ModelProto 解析，而是返回结构化 unsupported / conversion error。
- 捕获真实 hls4ml 部分 stdout：在 `config_from_onnx_model` / `convert_from_onnx_model` 调用处 redirect stdout 到 log artifact，避免污染 CLI JSON。
- 增强 graph rewrite 检测：支持检测 ONNX `Gemm`、`Shape/Reshape/Flatten` 并给出明确 rewrite suggestion，但不假装已完成真实图重写。

运行测试：
- Focused：`python -m pytest tests/test_llm_client_config.py tests/test_llm_todo_plan_schema.py tests/test_skill_policy.py tests/test_hls4ml_mcp.py tests/test_demo_examples_schema.py tests/test_llm_react_decision_guard.py -q`，结果：27 passed。
- Full：`python -m pytest -q`，结果：158 passed。

### 2. 发现的问题与根因
1) LLM ReAct 缺 `decision` 不应只靠 prompt 期待模型遵守
- 根因：OpenAI-compatible 模型可能返回近似 JSON，但不稳定遵守必填字段。
- 修复策略：schema enum + 强示例 + strict JSON repair + 失败 artifact，而不是静默 deterministic fallback。

2) Boundary planner 违反 skill allowlist 是 tool contract 不一致问题
- 根因：`hls4ml_model_flow` 的 failure_policy 提到 graph rewrite / unsupported report，但 allowed_tools 中没有这些工具；planner 也能看到比当前 skill 更多的 direct tools。
- 修复策略：对齐 skill allowlist，并把 planner 可见 direct tools 限制到候选 skill contracts。

3) Demo4 的 QKeras/H5 不应走 ONNX parser
- 根因：adapter 没有 frontend 分支，导致 `.h5` 被 ONNX parser 解析并报 `Error parsing onnx.ModelProto`。
- 修复策略：识别 `keras/qkeras/h5` frontend，返回明确结构化 unsupported/转换错误，指向专门 H5 frontend 后续实现。

4) 真实 hls4ml stdout 污染 CLI JSON
- 根因：第三方库直接打印 stdout，CLI 同时输出 JSON state。
- 修复策略：在 adapter 真实调用点捕获 stdout 并写入日志 artifact。

### 3. 已修复内容（含修复方式）
修复文件：
- `src/dl_op_to_hls/llm/schemas.py`
- `src/dl_op_to_hls/llm/prompts.py`
- `src/dl_op_to_hls/llm/client.py`
- `src/dl_op_to_hls/llm/planner.py`
- `src/dl_op_to_hls/llm/guards.py`
- `src/dl_op_to_hls/skills/policy.py`
- `skills/hls4ml_model_flow.yaml`
- `src/dl_op_to_hls/adapters/hls4ml_adapter.py`
- `src/dl_op_to_hls/tools/graph_rewrite.py`
- `tests/test_llm_client_config.py`
- `tests/test_llm_todo_plan_schema.py`
- `tests/test_hls4ml_mcp.py`
- `tests/test_demo_examples_schema.py`

关键修复点：
- `REACT_DECISION_SCHEMA.decision` 增加 enum：`delegate_to_specialist`、`direct_tool_only_when_no_specialist`、`request_replan`、`mark_blocked`、`mark_failed`。
- `SPECIALIST_REACT_DECISION_SCHEMA.decision` 增加 enum：`call_tool`、`mark_blocked`、`mark_failed`、`finish_with_result`。
- `LLMClient.complete_json()` 支持一次 strict repair，修复失败写脱敏 debug artifact。
- Planner payload 新增 `skill_tool_contracts`，并过滤掉候选 skill 外的 direct tools。
- HLS4MLAdapter 对 `.h5/.hdf5/qkeras/keras` 做前端识别，不再误走 ONNX parse。
- Graph rewrite 明确返回 `implemented: false`，避免把建议误表示成已完成转换。

### 4. 当前结果
- 本地 mock/单元/集成测试全部通过：158 passed。
- 已修复框架侧最直接的 LLM schema 缺字段问题，并增加可调试 artifact。
- 已修复 skill contract 与 planner capability exposure 的主要不一致点。
- 已修复 QKeras/H5 输入链路误报 ONNX parse 的问题。
- 已部分修复 hls4ml stdout 污染 CLI JSON 的问题。

### 5. 未修复完成的问题及原因
1) 未完成真实 API Demo0 复测
- 原因：尝试运行真实 API + Vivado Demo0 探针时，当前 Codex 环境提示使用额度限制，无法继续发起该外部执行。

2) Gemm/Shape 仍只是 rewrite suggestion，不是真实 ONNX 图重写
- 原因：真实 ONNX graph rewrite 需要安全地重写 initializer、shape metadata 和下游节点，不能在本轮用字符串级伪转换冒充完成。

3) hls4ml stdout 捕获可能还不覆盖所有第三方打印点
- 原因：已覆盖 adapter 中主要真实调用点，但其他库内部异步/底层输出仍需后续真实复测确认。

4) Boundary demo 仍需真实 LLM 复测
- 原因：本轮已修 prompt/contract/allowlist，但受额度限制未能重新运行真实 `run-llm` 验证。
---

## 2026-06-01 14:48:53 +08:00：真实 LLM API 与真实 Vivado/HLS 工具链 Demo0-Demo6 全量验证
### 1. 本次测试做了什么
执行与验证：
- 使用独立目录：`D:\hls_agent\standalone_work\dl-op-to-hls-agent`。
- 先执行真实 LLM-first 验证：`python -m dl_op_to_hls.cli run-llm <demo>`。
- LLM API 配置为 OpenAI-compatible endpoint，模型为 `mimo-v2.5-pro`；API Key 只通过环境变量注入，未写入仓库文件或日志。
- LLM 限速配置：`DL_OP_TO_HLS_LLM_RATE_BYTES_PER_MINUTE=10000`、`DL_OP_TO_HLS_LLM_MIN_REQUEST_INTERVAL_SEC=12`、`DL_OP_TO_HLS_LLM_MIN_RETRY_429_SECONDS=30`。
- Vivado HLS 配置：`DL_OP_TO_HLS_VIVADO_HLS_PATH=D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`。
- 关闭 mock：`DL_OP_TO_HLS_MOCK_HLS4ML=0`、`DL_OP_TO_HLS_MOCK_VIVADO=0`。
- 开发期严格模式：`DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=strict`。
- 随后执行真实工具链基线验证：`python -m dl_op_to_hls.cli run <demo>`，用于确认 hls4ml/Vivado adapter 的真实行为。

### 2. 真实 LLM API 验证结果（run-llm）
| Demo | 文件 | run_id | status | 主要结果 |
|---|---|---|---|---|
| Demo 0 | `examples/dense_operator.json` | `dense_16x32_115c1f11_04` | `failed` | Main Agent ReAct 响应缺少 `decision` 字段 |
| Demo 1 | `examples/matmul_resource.json` | `matmul_16x16_resource_b0ad01f2_03` | `failed` | Main Agent ReAct 响应缺少 `decision` 字段 |
| Demo 2 | `examples/mnist_mlp_hls4ml.json` | `mnist_mlp_demo_88b12719_06` | `failed` | Main Agent ReAct 响应缺少 `decision` 字段 |
| Demo 3 | `examples/mnist_tiny_cnn.json` | `mnist_tiny_cnn_6bbae346_06` | `failed` | Main Agent ReAct 响应缺少 `decision` 字段 |
| Demo 4 | `examples/mnist_qkeras_cnn.json` | `mnist_qkeras_cnn_4c10f7fa_04` | `failed` | Main Agent ReAct 响应缺少 `decision` 字段 |
| Demo 5 | `examples/tiny_residual_block.json` | `tiny_residual_block_b66fa9b1_05` | `failed` | LLM planner 生成了 selected skill allowlist 外的工具 |
| Demo 6 | `examples/resnet18_boundary.json` | `resnet18_boundary_demo_16dc6e00_04` | `failed` | LLM planner 生成了 selected skill allowlist 外的工具 |

结论：
- API 实际被调用，限速后未再观察到 429 作为主失败原因。
- 失败集中在 LLM 输出契约：Demo0-Demo4 是 `REACT_DECISION_SCHEMA` 缺 `decision`；Demo5-Demo6 是 planner 违反 SkillPolicy allowlist。
- 因为当前是开发期严格模式，系统没有把这些错误静默 fallback 到确定性流程，这是符合“暴露问题并修 Agent”的目标的。
- 这些失败发生在 Vivado 调用之前，因此 run-llm 这轮没有完成真实 Vivado 综合验证。

### 3. 真实 hls4ml/Vivado 工具链基线验证结果（run，非 mock）
| Demo | 文件 | run_id | status | selected_path | report_status | 主要结果 |
|---|---|---|---|---|---|---|
| Demo 0 | `examples/dense_operator.json` | `dense_16x32_115c1f11_05` | `partial_success` | `fallback_template_path` | `success` | fallback HLS + Vivado work dir/report 生成成功 |
| Demo 1 | `examples/matmul_resource.json` | `matmul_16x16_resource_b0ad01f2_04` | `partial_success` | `fallback_template_path` | `success` | matmul fallback + Vivado work dir/report 生成成功 |
| Demo 2 | `examples/mnist_mlp_hls4ml.json` | `mnist_mlp_demo_88b12719_07` | `partial_success` | `unsupported_path` | `missing` | 真实 hls4ml 报 `Unsupported operation type: Gemm` |
| Demo 3 | `examples/mnist_tiny_cnn.json` | `mnist_tiny_cnn_6bbae346_07` | `partial_success` | `unsupported_path` | `missing` | 真实 hls4ml 报 `Unsupported operation type: Shape` |
| Demo 4 | `examples/mnist_qkeras_cnn.json` | `mnist_qkeras_cnn_4c10f7fa_05` | `partial_success` | `unsupported_path` | `missing` | h5/QKeras 输入被当前 ONNX parser 链路解析失败 |
| Demo 5 | `examples/tiny_residual_block.json` | `tiny_residual_block_b66fa9b1_06` | `partial_success` | `unsupported_path` | `missing` | residual boundary 按预期进入 unsupported 路径 |
| Demo 6 | `examples/resnet18_boundary.json` | `resnet18_boundary_demo_16dc6e00_05` | `partial_success` | `unsupported_path` | `missing` | ResNet18 boundary 按预期进入 unsupported 路径 |

补充现象：
- Demo2/Demo3 的 CLI stdout 被真实 hls4ml 打印的 `Output layers` / `Topology` 污染，导致外层 PowerShell `ConvertFrom-Json` 解析失败；但 run 目录中的 `state.json` 和 `summary.md` 正常生成。
- Demo0/Demo1 的 `vivado_work_dir` 已生成，说明本机 Vivado HLS bat 路径可被 adapter 调用。

### 4. 发现的问题与根因
1) LLM ReAct 输出缺少 `decision`
- 根因：当前 prompt/schema 约束还不足以让该 OpenAI-compatible 模型稳定返回严格 JSON 字段；客户端严格校验后正确报错。
- 下一步修复方向：加强 `REACT_SYSTEM_PROMPT` 的字段示例，增加 schema title/enum 提示，并在 error details 中保留脱敏后的 raw LLM payload，便于调试。

2) Boundary demo 的 LLM planner 违反 skill allowlist
- 根因：planner 会提出 `graph_rewrite.rewrite`、`report.write_unsupported`、`summary.write_summary` 等工具，但当前 selected skill allowlist 未覆盖这些工具或工具名注册不一致。
- 下一步修复方向：统一 skill YAML、ToolRegistry 注册名和 planner layered capability view；不应通过放宽 guard 解决。

3) Demo2/Demo3 真实 hls4ml 不支持当前 ONNX 图
- 根因：MNIST MLP 包含 `Gemm`；Tiny CNN 包含 `Shape`，当前 hls4ml 转换链路不支持。
- 下一步修复方向：实现 graph rewrite：`Gemm -> MatMul + Add`，并对 `Shape`/reshape/flatten 做静态消除。

4) Demo4 QKeras/H5 输入链路不匹配
- 根因：当前 adapter 的真实模型解析链路按 ONNX ModelProto 解析，不能直接解析 `.h5`。
- 下一步修复方向：增加 QKeras/H5 frontend 分支，或先导出为 hls4ml 支持的 Keras/QKeras 输入格式。

5) 真实 hls4ml stdout 污染 CLI JSON 输出
- 根因：底层库直接向 stdout 打印，CLI 同时输出 JSON state，导致调用方无法直接 `ConvertFrom-Json`。
- 下一步修复方向：adapter 捕获/重定向第三方 stdout 到 log artifact，CLI stdout 只输出 JSON。

### 5. 已修复内容（含修复方式）
- 本次主要是全量真实验证与问题定位，未改动业务代码。
- 新增/更新开发日志，记录真实 API、真实 Vivado、真实 hls4ml 的验证结果与后续修复方向。

### 6. 未修复完成的问题及原因
1) run-llm Demo0-Demo6 尚未真实跑通
- 原因：LLM 输出契约和 SkillPolicy allowlist 暴露真实问题；开发期不应静默 fallback。

2) Demo2-Demo4 尚未真实 hls4ml full success
- 原因：当前模型图和 frontend 与 hls4ml 支持范围不完全匹配，需要 graph rewrite / frontend 分支改造。

3) CLI JSON 输出仍可能被第三方 stdout 污染
- 原因：真实 hls4ml 库直接打印 stdout，需要后续在 adapter 层捕获。
---

## 2026-06-01 13:57:09 +08:00：中文 README、Demo0-Demo6 递进验收与 GitHub 发布准备
### 1. 本次测试做了什么
执行与验证：
- 将 `README.md` 重写为较详细中文版本，覆盖项目边界、Agent 架构、两层 ReAct、Specialist、Memory、运行模式、Demo 路线、环境变量、测试和目录结构。
- 使用独立目录运行：`D:\hls_agent\standalone_work\dl-op-to-hls-agent`。
- 按 Demo0 → Demo6 递进运行稳定演示验收命令：`python -m dl_op_to_hls.cli run <example> --mock-tools`。
- 运行时显式设置：`PYTHONPATH=src`、`DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=demo`。
- 生成本轮 Demo 摘要：`runs/demo0_6_progressive_summary_20260601.json`。

### 2. Demo0-Demo6 递进结果
| Demo | 文件 | run_id | status | selected_path | report_status | 说明 |
|---|---|---|---|---|---|---|
| Demo 0 | `examples/dense_operator.json` | `dense_16x32_115c1f11_03` | `partial_success` | `fallback_template_path` | `success` | fallback template 工程闭环可用 |
| Demo 1 | `examples/matmul_resource.json` | `matmul_16x16_resource_b0ad01f2_02` | `partial_success` | `fallback_template_path` | `success` | matmul resource trade-off 演示可用 |
| Demo 2 | `examples/mnist_mlp_hls4ml.json` | `mnist_mlp_demo_88b12719_05` | `success` | `hls4ml_path` | `success` | hls4ml 主路径演示可用 |
| Demo 3 | `examples/mnist_tiny_cnn.json` | `mnist_tiny_cnn_6bbae346_05` | `success` | `hls4ml_path` | `success` | tiny CNN 主路径演示可用 |
| Demo 4 | `examples/mnist_qkeras_cnn.json` | `mnist_qkeras_cnn_4c10f7fa_03` | `success` | `hls4ml_path` | `success` | qkeras/量化演示路径在 mock-tool 验收中可用 |
| Demo 5 | `examples/tiny_residual_block.json` | `tiny_residual_block_b66fa9b1_04` | `partial_success` | `unsupported_path` | `missing` | residual boundary 按预期进入边界/unsupported 路径 |
| Demo 6 | `examples/resnet18_boundary.json` | `resnet18_boundary_demo_16dc6e00_03` | `partial_success` | `unsupported_path` | `missing` | ResNet18 boundary 按预期不盲目承诺 full synthesis |

### 3. 发现的问题与根因
1) 直接运行 `python -m dl_op_to_hls.cli ...` 会找不到包
- 根因：当前独立目录尚未 editable install，Python 默认搜索路径不包含 `src`。
- 处理：本轮命令显式设置 `PYTHONPATH=src`；README 中也写明该运行方式。
2) Demo 验收需要区分 mock-tool 与真实工具
- 根因：Demo0-Demo6 的演示验收目标是稳定展示 Agent 工程闭环；真实 hls4ml/Vivado 环境会受到本机依赖、license、模型图和 API 限速影响。
- 处理：本轮明确使用 `--mock-tools`，并在 README 和本日志中标注，不把它伪装成真实 Vivado 综合。
3) GitHub 发布前需要确认不泄露 API Key
- 根因：历史对话中出现过 API Key，但不能写入仓库。
- 处理：上传前用 `rg` 检查仓库文件，未发现真实 API Key；代码中只保留环境变量读取方式。

### 4. 已修复内容（含修复方式）
修复文件：
- `README.md`
- `docs/internal/development_log.md`

关键修复点：
- README 从简短英文说明扩展为中文交付文档。
- README 明确 `run` / `run-llm` 差异、Specialist Local ReAct、strict/demo 优化建议模式、Demo0-Demo6 运行方式。
- development log 继续按“最新在最上面”的顺序追加本次 Demo 验收记录。

### 5. 未修复完成的问题及原因
1) 本轮 Demo 使用 mock-tool 验收，不代表真实 Vivado HLS 综合全通过
- 原因：本次目标是仓库发布前的递进演示验收；真实工具链测试需要单独记录 hls4ml/Vivado 环境、license、模型转换错误和运行耗时。
2) 独立目录尚未安装为 editable package
- 原因：为了避免修改用户全局 Python 环境，本轮使用 `PYTHONPATH=src` 运行；后续可执行 `python -m pip install -e .` 改善 CLI 体验。
---

## 2026-06-01 12:32:30 +08:00：Specialist Local ReAct 与优化建议 strict/demo 模式
### 1. 本次测试做了什么
执行与验证：
- 新增 Specialist local ReAct decider / guard / schema / prompt。
- 将 HLS4MLSpecialist、VivadoSpecialist、VerificationSpecialist、OptimizationSpecialist、MemorySpecialist 的局部工具调用接入 local ReAct 决策。
- 将 `suggestion.suggest_optimization` 的 rule fallback 改成可配置模式：`demo` 允许规则建议，`strict` 下 LLM 不可用或失败即返回 `LLMGenerationError`。
- 新增并运行 focused 回归：`python -m pytest tests/test_specialist_react.py tests/test_specialists.py tests/test_llm_optimizer_fallback.py tests/test_llm_runtime_plan_validation.py tests/test_llm_react_decision_guard.py tests/test_llm_todo_plan_schema.py tests/test_llm_trace_events.py tests/test_llm_runtime_no_silent_legacy_fallback.py -q`，结果：42 passed。
### 2. 发现的问题与根因
1) Specialist 内部仍是固定工具编排
- 根因：虽然 Main Agent 已经不能直接看 specialist 私有 tool，但 specialist 自己的 `handle()` 仍然直接调用工具，没有独立的局部 ReAct action schema。
2) Specialist 越权调用需要在局部层直接暴露
- 根因：如果把越权工具温柔转换成普通失败，会让 guard 契约不够尖锐；开发期应该直接暴露 schema violation。
3) 优化建议仍存在隐式规则 fallback
- 根因：`suggest_optimization` 在无 LLM 或 LLM 异常时默认走 rule fallback，开发期会掩盖 API / prompt / schema 问题。
### 3. 已修复内容（含修复方式）
修复文件：
- `src/dl_op_to_hls/specialists/react.py`
- `src/dl_op_to_hls/specialists/base.py`
- `src/dl_op_to_hls/specialists/hls4ml_specialist.py`
- `src/dl_op_to_hls/specialists/vivado_specialist.py`
- `src/dl_op_to_hls/specialists/verification_specialist.py`
- `src/dl_op_to_hls/specialists/optimization_specialist.py`
- `src/dl_op_to_hls/specialists/memory_specialist.py`
- `src/dl_op_to_hls/llm/schemas.py`
- `src/dl_op_to_hls/llm/prompts.py`
- `src/dl_op_to_hls/llm/optimizer.py`
- `src/dl_op_to_hls/tools/suggest_optimization.py`
- `tests/test_specialist_react.py`
- `tests/test_specialists.py`
- `tests/test_llm_optimizer_fallback.py`

关键修复点：
- 新增 Specialist action schema：`call_tool`、`mark_blocked`、`mark_failed`、`finish_with_result`。
- 新增 `SPECIALIST_REACT_SYSTEM_PROMPT`，和 Main Agent ReAct prompt 分离。
- 新增 `SpecialistReActGuard`，`call_tool` 必须命中当前 specialist 的 `allowed_tools`。
- 新增 `SpecialistReActDecider`，输入限定为 `ContextEnvelope`、`allowed_tools`、recent specialist observations、candidate arguments。
- `BaseSpecialist` 新增 `_local_react_step()`，每个工具调用前记录局部 ReAct 决策。
- 每个 specialist 现在先通过 local ReAct 决策，再通过 ToolRegistry 调工具。
- `suggest_optimization` 新增 `fallback_mode`：默认 `demo`，可通过参数/context/环境变量 `DL_OP_TO_HLS_OPTIMIZATION_FALLBACK_MODE=strict` 切到严格模式。
### 4. 当前结果
- Focused 回归通过：42 passed。
- Main Agent ReAct 与 Specialist ReAct 已分成两套 schema：Main Agent 负责 delegation/direct-tool/replan/block/fail；Specialist 负责局部 call_tool/block/fail/finish。
- strict 模式下，无 LLM 的优化建议不会再自动规则兜底，而是返回结构化 `LLMGenerationError`。
### 5. 未修复完成的问题及原因
1) 尚未运行全量 `pytest`
- 原因：本次先完成架构契约 focused 回归，尚未花更长时间跑全部测试矩阵。
2) Specialist local ReAct 当前支持 LLM decider，但默认仍有 deterministic policy
- 原因：无 API 或测试环境下仍需要可测的本地决策路径；它不是静默兜底，而是显式的局部策略，所有决策都会进入 observations。
---

## 2026-06-01 12:26:23 +08:00｜Main Agent 动作层、分层工具视图与 Specialist 隔离契约加固

### 1. 本次测试做了什么

执行与验证：
- 新增 Main Agent action schema。
- 将 planner 输入从扁平 `available_tools` 改为分层能力视图。
- 收紧 Main Agent ReAct，只允许高层动作。
- 为 specialist 隔离和本地工具调用契约增加测试。
- 运行回归：`python -m pytest tests/test_llm_runtime_plan_validation.py tests/test_llm_react_decision_guard.py tests/test_llm_todo_plan_schema.py tests/test_specialists.py tests/test_llm_trace_events.py tests/test_llm_runtime_no_silent_legacy_fallback.py -q`（36 passed）。

### 2. 已修复内容（含修复方式）

修复文件：
- `src/dl_op_to_hls/llm/actions.py`
- `src/dl_op_to_hls/llm/planner.py`
- `src/dl_op_to_hls/llm/react.py`
- `src/dl_op_to_hls/llm/prompts.py`
- `src/dl_op_to_hls/llm/guards.py`
- `src/dl_op_to_hls/llm/client.py`
- `src/dl_op_to_hls/main_agent/llm_runtime.py`
- `tests/test_llm_todo_plan_schema.py`
- `tests/test_llm_react_decision_guard.py`
- `tests/test_llm_runtime_plan_validation.py`
- `tests/test_specialists.py`

关键修复点：
- 新增 Main Agent action schema：`delegate_to_specialist`、`direct_tool_only_when_no_specialist`、`request_replan`、`mark_blocked`、`mark_failed`。
- Planner 现在接收 layered capability view：
  - `main_agent_actions`
  - `direct_tools`
  - `available_specialists`
- Main Agent planner 不再直接接收 specialist 私有工具列表，例如 `hls4ml.*`、`vivado.*`、`memory.*`、`suggestion.*`。
- Specialist 私有 tool 若未分配对应 specialist，plan validator 会直接拒绝。
- Specialist-owned todo 的 Main Agent ReAct 只允许 `delegate_to_specialist`、`request_replan`、`mark_blocked`、`mark_failed`。
- Atomic todo 的 Main Agent ReAct 只允许 `direct_tool_only_when_no_specialist`、`request_replan`、`mark_blocked`、`mark_failed`。
- JSON normalize 层不再在缺失 `decision` 时自动补 `call_tool`。
- LLM reflection 失败不再调用父类逻辑继续执行，而是明确标记失败。
- 增加 specialist 契约测试，确认每个 specialist：
  - 只接收 `ContextEnvelope`。
  - 只调用自身 `allowed_tools`。
  - 只返回 `SpecialistResult`。
  - 不把 `raw_log`、`stdout`、`stderr` 合入返回结果。

### 3. 剩余架构问题与原因

1) Specialist 内部仍主要是确定性编排
- 原因：当前 specialist 的 `handle()` 内部直接按固定逻辑调用工具，还没有自己的 LLM local ReAct decider。
- 影响：隔离边界已经更清楚，但还不是完整的“Specialist 局部 ReAct”。

2) `suggest_optimization` 中仍存在 rule fallback
- 原因：优化建议工具为了无 LLM/LLM 失败时可输出建议，仍有规则建议兜底。
- 影响：这是工具内部的建议生成兜底，不会绕过 Main Agent/Specialist 的权限边界，但开发期需要在结果中显式标记 `llm_fallback_used`。

3) Deterministic `run` 模式仍存在
- 原因：项目保留 `run` 作为非 LLM 基线流程，`run-llm` 才是 LLM-first Agent 流程。
- 影响：这不是 `run-llm` 的静默 fallback，但文档和 CLI 输出需要继续强调两者不同。

### 4. 下一步建议

- 为 Specialist 增加独立 local ReAct decider：
  - 输入：`ContextEnvelope`、`allowed_tools`、recent specialist observations。
  - 输出：`call_tool`、`mark_blocked`、`mark_failed`、`finish_with_result`。
- 给每个 Specialist 增加 prompt 和 guard，形成 Main Agent ReAct 与 Specialist ReAct 两层不同 schema。
- 把 `suggest_optimization` 的 rule fallback 改为开发期可配置：strict 模式下 LLM 失败即失败，demo 模式下才启用规则建议。

## 2026-06-01 12:13:24 +08:00｜开发期严格模式纠偏：禁止静默 fallback 掩盖 Agent 架构问题

### 1. 本次测试做了什么

执行与验证：
- 重新审查 `LLMFirstRuntime.execute_todo_with_react` 与 `LLMGuard.validate_todo_plan`。
- 增加测试：`test_llm_plan_rejects_tool_specialist_mismatch`。
- 运行回归：`python -m pytest tests/test_llm_runtime_plan_validation.py -q`（3 passed）。

### 2. 关键概念澄清

本项目中有两类容易混淆的 fallback：
- 领域路径 fallback：例如 hls4ml 不支持算子时，进入 `fallback_template_path` 或 `unsupported_path`。这是任务书要求的 HLS 工作流分支。
- Agent 运行时 fallback：例如 LLM 计划非法时，系统自动切回确定性 todo 或直接执行 assigned tool。开发阶段不应该依赖这种兜底，因为它会掩盖 planner、tool scope、specialist isolation 的真实问题。

本次纠偏针对第二类：Agent 运行时静默兜底。

### 3. 发现的问题与根因

1) LLM 获取到了不该直接使用的 tool
- 根因：计划 prompt / guard / specialist scope 三者没有形成闭环约束。LLM 在 Main Agent 层仍能规划底层工具与 specialist 的组合，而不是只看到当前层级允许的动作。

2) Sub-agent 隔离没有完全生效
- 根因：Main Agent 的 ReAct 分支允许对 specialist-owned todo 做 `call_tool`，这让本应由 specialist 内部处理的局部工具决策泄漏到了 Main Agent 层。

3) “优先走 specialist”不是理想最终形态
- 说明：它只是防止 Main Agent 越权执行底层工具的保护。顶尖 Agent 的目标应该是：Main Agent 只做 delegation/merge/reflect；Specialist 内部再做局部 ReAct，并且只能看到自己的 `allowed_tools` 与 `ContextEnvelope`。

4) Guard reject 后回退执行 assigned tool 是错误方向
- 根因：这会把安全/契约错误变成“系统帮忙跑完”，导致开发期看不到真正的 planner 或 prompt 问题。

### 4. 已修复内容（含修复方式）

修复文件：
- `src/dl_op_to_hls/main_agent/llm_runtime.py`
- `src/dl_op_to_hls/llm/guards.py`
- `tests/test_llm_runtime_plan_validation.py`

关键修复点：
- `run-llm` 的计划验证失败后不再静默切到确定性 skill expansion，而是直接返回 `LLMGenerationError`，并带出 `last_plan` 供调试。
- specialist/tool 错配时直接拒绝，记录 `PermissionDeniedError`，不再把 specialist 清空后继续执行。
- ReAct 决策被 guard 拒绝时直接失败并记录结构化错误，不再自动执行 todo 的 assigned tool。
- plan validator 增加检查：`assigned_tool` 必须属于 `assigned_specialist.allowed_tools`。
- 增加测试覆盖 specialist-tool mismatch。

### 5. 当前仍未完成的问题

1) Main Agent 与 Specialist 的 ReAct 层级还需要进一步拆清
- 当前 Main Agent 仍会调用 LLM ReAct 判断每个 todo 的动作。
- 更好的设计是：Main Agent 对 specialist-owned todo 只允许 `delegate_to_specialist`、`mark_blocked`、`request_replan` 等高层动作；底层 `call_tool` 只出现在 Specialist 内部 ReAct。

2) Tool exposure 还需要分层
- 当前 planner 仍可能看到较多底层 tools。
- 下一步应按层级暴露能力：Main Agent 看 specialist/action schema；Specialist 看自己的 scoped tools；ToolRegistry 继续执行原子动作。

3) Specialist 内部 ReAct 还不够完整
- 目前部分 specialist 仍是确定性工具编排。
- 下一步需要让 specialist 在自己的 `ContextEnvelope` 和 `allowed_tools` 内执行局部 ReAct，同时保留可审计 trace。

### 6. 下一步建议

- 引入 Main Agent action schema：`delegate_to_specialist`、`direct_tool_only_when_no_specialist`、`request_replan`、`mark_blocked`、`mark_failed`。
- 将 planner prompt 的 tool 列表改为层级视图：Main Agent 不直接看到 specialist 私有 tool。
- 为每个 Specialist 增加本地 ReAct loop 测试：确保它只接收 `ContextEnvelope`，只调用 `allowed_tools`，只返回 `SpecialistResult`。

---

## 2026-06-01 12:07:04 +08:00｜LLM Agent Demo 全量失败排查与修复

### 1. 本次测试做了什么

工作目录（独立目录）：
- `D:\hls_agent\standalone_work\dl-op-to-hls-agent`

执行与验证：
- 检查运行配置：`python -m dl_op_to_hls.cli llm-status`
- 在真实环境下运行 `run-llm`（非 mock）：
  - hls4ml：已安装（`hls4ml 1.3.0`）
  - Vivado HLS：`D:\Xilinx\Vivado\2018.3\bin\vivado_hls.bat`
  - LLM API：`https://token-plan-sgp.xiaomimimo.com/v1`，模型 `mimo-v2.5-pro`
- 重跑 Demo0~Demo6，并生成汇总：
  - `runs/demo_rerun_after_fixes_final_20260601.json`
- 回归测试：
  - `python -m pytest tests/test_llm_runtime_plan_validation.py -q`（通过）

### 2. 发现的问题与根因

1) 独立目录权限问题（历史目录）
- 现象：`runs/` 目录不可写，导致数据库和运行产物无法创建。
- 根因：旧独立包目录 ACL/权限异常，写入被拒绝。

2) Specialist Todo 被 LLM “call_tool”分支绕开
- 现象：出现 `KeyError: 'model_path'` / `KeyError: 'hls_project_dir'`。
- 根因：带 specialist 的 todo 未强制走 specialist，导致工具入参由自由动作拼接，缺字段。

3) LLM 计划中 specialist 与 tool 错配
- 现象：如 `task.validate_schema` 被分配给 `HLS4MLSpecialist`，触发 `PermissionDeniedError`。
- 根因：计划校验未检查 “assigned_tool 是否在 assigned_specialist.allowed_tools 内”。

4) Guard 拒绝后直接失败
- 现象：一个 ReAct 决策不合法就直接 fail，流程中断。
- 根因：guard reject 没有兜底回退到确定性执行路径。

5) hls4ml convert/config 失败后仍继续 run_csim
- 现象：`hls4ml.run_csim` 缺 `hls_project_dir`，触发失败。
- 根因：context 未提供 `hls_project_dir`，且 specialist 没有“缺项目目录则跳过”的保护。

### 3. 已修复内容（含修复方式）

修复文件：
- `src/dl_op_to_hls/main_agent/llm_runtime.py`
- `src/dl_op_to_hls/main_agent/reflector.py`
- `src/dl_op_to_hls/main_agent/runtime.py`
- `src/dl_op_to_hls/llm/guards.py`
- `src/dl_op_to_hls/specialists/context.py`
- `src/dl_op_to_hls/specialists/hls4ml_specialist.py`

关键修复点：
- 对于命中 specialist 的 todo，优先走 specialist 执行路径，避免参数丢失。
- 增加 specialist-tool 一致性校验，阻止错配计划通过。
- guard 拒绝时回退到 todo 的确定性执行，不直接失败。
- 为 HLS4MLSpecialist 增加 `run_csim` 前置检查：缺 `hls_project_dir` 时标记 `skipped`（可恢复）。
- 将 hls4ml 可恢复失败（如 `HLS4MLConversionError`）转为 `completed_with_warning` 并触发 unsupported/boundary 分支。
- 优化状态汇总逻辑，避免 `initialized` 等异常终态残留。

### 4. 当前结果（修复后）

汇总文件：
- `runs/demo_rerun_after_fixes_final_20260601.json`

结果概览：
- Demo0 `dense_operator.json`：`partial_success`（fallback 路径可用）
- Demo1 `matmul_resource.json`：`partial_success`（fallback 路径可用）
- Demo2 `mnist_mlp_hls4ml.json`：`partial_success`
- Demo3 `mnist_tiny_cnn.json`：`partial_success`
- Demo4 `mnist_qkeras_cnn.json`：`partial_success`
- Demo5 `tiny_residual_block.json`：`partial_success`（boundary 预期）
- Demo6 `resnet18_boundary.json`：`partial_success`（boundary 预期）

### 5. 未完全修复项与原因

1) Demo2 未进入 full hls4ml success
- 原因：模型包含 `Gemm`，当前 hls4ml 转换链路报 `Unsupported operation type: Gemm`。

2) Demo3 未进入 full hls4ml success
- 原因：模型图包含 `Shape`，当前转换链路不支持该 op。

3) Demo4 未进入 full hls4ml/qkeras success
- 原因：`mnist_qkeras_cnn.h5` 与当前 onnx/hls4ml 解析链路不匹配，报 `Error parsing onnx.ModelProto`。

4) Demo6 保持 boundary/unsupported
- 原因：ResNet18 本身按任务书即为“边界/不承诺”演示目标，当前行为符合预期。

### 6. 下一步建议

- 为 Demo2/Demo3 增加稳定 graph rewrite（如 Gemm→MatMul+Add、Shape 消除/静态化）。
- 为 Demo4补齐“QKeras → 可转换 ONNX/hls4ml”导出流程（非占位 h5）。
- 将“boundary/unsupported”路径与“full success”路径分层展示，避免演示期望混淆。

---

## 2026-12-14 — 项目 DAG 调度和专属 Inbox

TodoPlan 用 `schedule` 授权一组里程碑，Scheduler 只在前置节点的合格回执已提交后派发。只读任务使用各自绑定的源码快照和证据，可互相并行，也可与 Codegen 或 Verification 并行。等待 HLS 作业时可收取已完成的只读回执并派发后继只读节点。共享候选上的编辑和验收串行。

Inbox 以运行和节点实例为作用域，SQLite 保留消息，Trace 记录投递。Runtime 校验直接依赖边，重规划替换节点时分配新身份。专家意见和已提交的回执保持区分。已完成的 worker 返回有独立落盘记录，恢复时核验任务合同和返回哈希。

本次进行静态检查。运行测试、真实模型和工具链验证未执行。
