# 实验框架说明

本仓库实现 [`proposal_v2.1.md`](proposal_v2.1.md) 的完整实验流程：PINN 执行器与修复库、弱形式物理测量与诊断程序语言、预测头、跨题程序进化、参考解与评分、评估统计与报告。代码基于 PyTorch，全部可在 CPU 上以冒烟规模端到端运行；正式规模需要 GPU（见提案 §6.2）。

## 1. 流程

```
plan → warmup → menu → score → features → evolve → evaluate → report
                                                            （另有 calibrate）
```

| 阶段 | 做什么 | 输出（`runs/<实验>/` 下） |
|---|---|---|
| `plan` | 按配置采样各方程族的参数实例，划分开发、晋级、隐藏集合，生成三种开发顺序，指定反应指纹配置 | `plan.json`、`config.json` |
| `warmup` | 每个（配置, 种子）用基础管线预热，保存可逐位恢复的快照 | `warmup/<case>.pt` |
| `menu` | 从同一快照出发，用公共随机数运行全部合法动作；开发集部分配置另跑重复续训 | `menu/<case>/<动作>_r<重复>.json/.npz` |
| `score` | **唯一读取参考解的阶段**：构建或加载参考解，给每条轨迹的每个检查点打分 | `refs/`、`scores.json` |
| `features` | 对每个快照计算标准日志、原始场、固定程序、反应指纹等特征，并计入诊断成本 | `features/<case>.json` |
| `evolve` | 对每个（投影类型 × 提议器 × 开发顺序）运行程序进化 | `evolution/<臂>_<提议器>/<顺序>/` |
| `evaluate` | 先导检查（节点一）；在隐藏集合上评估全部方法；前向迁移与保持能力；题序敏感性 | `evaluation/results.json` |
| `report` | 汇总统计（主终点、配对比较、二乘二交互作用）并画图 | `evaluation/summary.json`、`report/` |
| `evolve-pilot` | 在公开集合（`dev + promotion`）上执行真实语言模型预检与短阶段进化对比，不触碰隐藏集合 | `evolve_pilot/`、`evaluation/evolve_pilot.json`、`report/evolve_pilot.md` |
| `calibrate` | 在当前硬件上测量每 CU 秒数和诊断残差点的相对成本 | `calibration.json` |

每个阶段都可续跑，并由 `manifest.json` 按阶段管理指纹（训练代码与菜单配置、`refs/_stamp.json`、`features/<case>.json` 的 `_stamp`、各进化运行的 `stamp`）：修改训练求解代码或预热/菜单配置会拒绝沿用旧目录；仅修改 `evolution.head` 或进化阶段数会保留已跑完的 PINN 快照与菜单，只重跑受影响的进化与评估阶段。`warmup`、`menu`、`features` 支持 `--shard i/n`，可以在多张 GPU 或多台机器上并行；`warmup`、`menu`、`score`、`features` 另支持 `--splits dev ...` 仅运行指定集合。

信息边界（提案 §7.3）：在线组件（`pinn`、`repair`、`diagnostics`、`heads`、`evolution`）不能导入 `diagfid.reference`、`diagfid.experiments` 或任何 `exact_solution`，由 `tests/test_information_boundary.py` 静态检查。

## 2. 代码结构

```
src/diagfid/
  pdes/          五类 PDE：强形式残差、线性化伴随、初值数据、无量纲描述符
  reference/     参考解：解析解、Fourier 谱 + ETDRK4（含收敛检查）、评分网格
  pinn/          网络（MLP、ModifiedMLP、Fourier 特征、零初始化修正支路）、损失平衡、
                 采样（均匀、R3、RAD）、时间因果权重、优化器、Trainer（CU 计费、快照、调度）
  repair/        六个修复动作及其合法性规则
  diagnostics/   诊断程序语言（dsl）、求积网格、测试函数与包络、解释器（弱形式投影与计费）、
                 标准日志、原始场、固定测试库与对偶基、反应指纹、恒等式核查工具
  heads/         预测头（岭回归、树、近邻、开发集最强固定动作、决策列表）与分组交叉验证
  evolution/     程序评估器、选择与晋级、上下文构造、提议器（语言模型、数值变异）、进化循环
  experiments/   配置、任务参数空间、划分、存储、流程各阶段、方法注册表、评估
  analysis/      统计（bootstrap、符号翻转检验、Holm、Kaplan–Meier、RMST、方差分量）与报告
  cli.py         命令行入口 `diagfid`
configs/         smoke.yaml（CPU 冒烟）、default.yaml（v2.1 主设计）、v2_original_split.yaml
scripts/         数值核查与算力估算脚本
docs/            提案、评审意见、本文、核查结果
tests/           单元测试与端到端测试
```

## 3. 提案章节与代码的对应

| 提案 | 内容 | 代码 |
|---|---|---|
| §5.1 | 四个组件、在线运行流程 | `pinn/trainer.py`、`pdes/`、`diagnostics/interpreter.py`、`heads/models.py` |
| §5.2 | 弱形式伴随投影、包络、初值项、有效性 | `diagnostics/interpreter.py`、`diagnostics/testfns.py`、`pdes/*.py` 的 `adjoint` |
| §5.2 | 求积、分辨率规则、成本 | `diagnostics/quadrature.py`、`interpreter.py` 的 `CostModel` 与 `static_cost` |
| §5.2 | 离散恒等式消融、恒等式核查 | `diagnostics/verification.py`、`scripts/verify_identity.py` |
| §5.3 | 诊断程序语法与限制 | `diagnostics/dsl.py`（`Limits`、`validate`、`GRAMMAR_SUMMARY`） |
| §5.4 | $\Delta\ell$ 目标、预测头、分组交叉验证、遗憾 | `heads/models.py`、`heads/evaluation.py` |
| §5.5 | 进化循环、矛盾对、晋级规则、提议器 | `evolution/loop.py`、`context.py`、`selection.py`、`proposers.py`、`llm.py`、`prompts/propose_program.md` |
| §6.1 | 修复库、拟牛顿调度、合法性 | `repair/actions.py`、`pinn/trainer.py`（`schedule`、`switch_optimizer`） |
| §6.3 | CU 计费、截断等价、公共随机数 | `pinn/trainer.py`、`pinn/optim.py`（`scheduled_lr`）、`experiments/evaluation.py`（`error_at`） |
| §7.1 | 参数空间、划分、开发顺序 | `experiments/tasks.py`、`experiments/splits.py` |
| §7.2 | 参考解与收敛检查 | `reference/spectral.py`、`reference/references.py` |
| §8.1 | 全部对照方法 | `experiments/methods.py`（方法注册表）、`diagnostics/library.py`、`diagnostics/raw_field.py`、`diagnostics/fingerprint.py`、`evolution/policy.py` |
| §8.2 | 二乘二消融与交互作用 | `evolve` 的 `phys`/`plain` 臂，`analysis/stats.py` 的 `interaction_2x2` |
| §8.3 | 四个阶段状态 | 方法 `fixed_phys_early`、`fixed_phys`、`knn_retrieval`、进化方法 |
| §8.5 | 信息上限（oracle 误差场） | `experiments/pipeline.py` 的 `error_field_features`，方法 `error_oracle` |
| §9 | 主终点、次要终点、统计 | `experiments/evaluation.py`（`summarize`）、`analysis/stats.py`、`analysis/report.py` |
| §10.2 | 算力估算 | `scripts/compute_budget.py` |
| §10.3 | 节点一的先导检查 | `experiments/evaluation.py` 的 `pilot` 部分 |

方法注册表（`experiments/methods.py`）中的方法：

| 名称 | 说明 | 可部署 |
|---|---|---|
| `oracle` | 菜单最优（遗憾为 0） | 否 |
| `keep` | 强固定求解器 | 是 |
| `best_fixed_global`、`best_fixed_family` | 开发集最强固定动作（全局；按已见方程族，未见族回退到全局） | 是 |
| `logs_head` | 标准日志 + 预测头 | 是 |
| `raw_ranker_ridge`、`raw_ranker_trees` | 标准日志 + 原始场 | 是 |
| `fixed_plain`、`fixed_phys` | 固定测试库，普通投影 / 算子归一化 | 是 |
| `fixed_phys_early` | 只用第一个开发前缀训练的预测头（§8.3 状态 1） | 是 |
| `dual_basis` | 近似对偶范数基（16 个测量） | 是 |
| `knn_retrieval` | 历史相似案例检索（§8.3 状态 3） | 是 |
| `policy_evolution` | 固定测量上的决策列表策略进化 | 是 |
| `fingerprint` | VERDI 式反应指纹适配（只在指定配置上评估） | 是 |
| `trial_select` | 付费试跑选择 | 是 |
| `menu_residual_select` | 回顾性：免费看到全部动作最终残差后选最小者 | 否 |
| `error_oracle` | 读取预热时刻真实误差场的预测头（§8.5） | 否 |
| `diagfid` | 完整方法：算子归一化 + 语言模型提议 | 是 |
| `evolved_phys_search` | 算子归一化 + 数值搜索 | 是 |
| `evolved_plain_llm`、`evolved_plain_search` | 普通投影 + 语言模型 / 数值搜索（通用探针进化） | 是 |

未配置语言模型时，`diagfid` 与 `evolved_plain_llm` 被跳过（`evolution/status.json` 中注明），报告以 `evolved_phys_search` 作为主方法。

## 4. 安装与运行

```bash
pip install -e ".[soap,dev]"    # soap 提供 SOAP 优化器（pytorch-optimizer）
```

GPU 环境请先按 PyTorch 官方说明安装对应 CUDA 版本的 torch。

**冒烟测试（CPU，约 2 分钟）：**

```bash
diagfid all --config configs/smoke.yaml      # 结果在 runs/smoke/，报告在 runs/smoke/report/report.md
```

冒烟配置的网络、预算和集合都极小，数字没有意义，只用于检查整条流程能跑通。

正式 GPU 实验的操作顺序、分片和验收条件在 [`HANDOFF.md`](../HANDOFF.md)。对应脚本是 `scripts/formal/run_calibrate.sh`、`run_pilot.sh`、`run_evolve_pilot.sh`、`run_full.sh`。

**正式实验（GPU）：**

```bash
diagfid calibrate --config configs/default.yaml            # 每 CU 秒数与诊断成本比
python scripts/compute_budget.py configs/default.yaml --sec-per-cu <上一步的 seconds_per_cu>
diagfid plan --config configs/default.yaml
diagfid warmup --config configs/default.yaml --shard 0/4   # 4 个进程各跑一份
diagfid menu   --config configs/default.yaml --shard 0/4
diagfid score  --config configs/default.yaml
diagfid features --config configs/default.yaml --shard 0/4
diagfid evolve --config configs/default.yaml               # 可用 --arms/--proposers/--orders 拆分
diagfid evaluate --config configs/default.yaml
diagfid report --config configs/default.yaml
```

先导只用开发集，一条命令即可，不跑隐藏题，也不跑程序进化：

```bash
diagfid pilot --config configs/default.yaml
```

它完成节点一和节点二，报告在 `report/pilot.md`。据此冻结 `budget`、`train.schedule`、`evaluation.tie_tol`、`tasks` 与 `seeds`，再进入上面的正式实验。配置里可以已经写好隐藏题数量；`pilot` 不会去跑它们。

**覆盖配置项：** `--set` 接受 YAML 值，可重复使用，例如

```bash
diagfid all --config configs/smoke.yaml --set "train.schedule=[]" --out runs/smoke_v20_keep
```

同一个输出目录会核对配置指纹（去掉 `--out` 本身）。种子、预算、任务或成本系数变了，命令会退出并列出变了的项，不会沿用旧的 `plan.json`。实质修改配置时换一个新的 `--out`。

## 5. 关键配置项

| 配置 | 含义 |
|---|---|
| `tasks`、`seeds` | 每族开发 / 晋级 / 隐藏配置数，以及各集合的种子数 |
| `param_space` | 覆盖 `experiments/tasks.py` 中的默认参数范围 |
| `train.model` | `arch`（`mlp`、`modified_mlp`）、宽度、深度、Fourier 特征、周期嵌入 |
| `train.optimizer` | `adam`、`soap`、`lbfgs`；学习率按步指数衰减（与总预算无关） |
| `train.weighting` | `fixed`、`gradnorm`、`lra`、`relobralo` |
| `train.sampler` | `uniform`、`r3`、`rad`、`fixed` |
| `train.schedule` | 按绝对 CU 登记的管线事件，目前用于拟牛顿切换 |
| `budget` | 预热与续训 CU、诊断上限比例、检查点、重复续训、探针点数 |
| `actions` | 覆盖各修复动作的默认实现（`repair/actions.py` 的 `DEFAULT_ACTION_CFG`） |
| `diagnostics.residual_cost_ratio` | 唯一的诊断成本系数。投影、训练采样、探针、原始场和反应指纹都用它；`load_config` 会把它抄到训练器上。`diagfid calibrate` 给出目标机器上的值 |
| `diagnostics` 的其余项 | 求积网格、扫描级别、原始场分辨率、指纹配置数 |
| `evolution` | 提议器、投影臂、阶段数、每阶段配置数与候选数、种群大小、晋级规则 |
| `evaluation` | 误差下限、并列容差、试跑比例、各族成功阈值、bootstrap 次数 |

## 6. 接入语言模型

提议器使用 OpenAI 兼容的 Chat Completions 接口，只从环境变量读取配置，密钥不会写入配置或日志：

```bash
export DIAGFID_LLM_API_KEY=...                      # 未设置时回退到 OPENAI_API_KEY
export DIAGFID_LLM_MODEL=<固定的模型版本名>
export DIAGFID_LLM_BASE_URL=https://api.openai.com/v1   # 可换成任何兼容服务
diagfid evolve --config configs/default.yaml --proposers llm
```

- 每次请求按提示内容哈希缓存到 `evolution/llm_cache.jsonl`，重跑时直接复用，进化结果因此可复现；
- 每次进化运行的调用次数、未命中缓存的调用数、prompt/completion token 数与程序评估次数记录在 `evolution/status.json`，计入离线成本；
- 提示模板在 `src/diagfid/evolution/prompts/propose_program.md`，包含语法说明、当前程序、高遗憾案例和矛盾对；
- 模型返回的程序先经 `dsl.validate` 与成本检查，不合法的候选被丢弃，原因写入各阶段 `stage_<k>.json` 的 `rejected` 字段，并作为反馈让模型修正一次（`retries`）。

## 7. 扩展

**新增 PDE 族：** 在 `pdes/` 中继承 `PDEProblem`，实现强形式算子（`operator`，非零源项另实现 `source`）、线性化伴随（`adjoint`，并在 `adjoint_needs` 中声明伴随需要的检验函数导数）、初值数据（`initial_value`；二阶时间的 `initial_velocity` 默认为零）与无量纲描述符（`descriptors`）；在 `pdes/__init__.py` 注册；在 `reference/references.py` 中提供参考解；在 `experiments/tasks.py` 中给出参数空间。然后在 `tests/problems.py` 中加入一个实例，并把族名加入 `tests/test_projection_identity.py` 的参数列表：线性方程检查恒等式精确成立，非线性方程检查余项与误差呈二次关系。

**新增修复动作：** 在 `diagfid/__init__.py` 的 `ACTIONS` 中登记名称，在 `repair/actions.py` 中给出默认配置、合法性条件与 `apply_action` 分支。动作只能修改 Trainer 的状态，不能读取参考解。

**新增预测头：** 在 `heads/models.py` 中实现 `fit(X, L, groups, families)` 与 `choose(X, legal, families)`，加入 `HEADS`，并在 `experiments/methods.py` 中注册方法。

## 8. 测试与核查

```bash
pytest                    # 全部测试（含约 30 秒的端到端测试）
pytest -m "not slow"      # 跳过端到端测试
ruff check src tests scripts
```

| 脚本 | 输出 |
|---|---|
| `scripts/verify_identity.py` | [`verification/identity.md`](verification/identity.md)：弱形式恒等式在五个方程族上的精度、非线性余项、离散恒等式的截断下限 |
| `scripts/analytic_example.py` | [`verification/analytic_example.md`](verification/analytic_example.md)：提案 §2.2 的解析例子 |
| `scripts/compute_budget.py` | 续训次数与 CU 总量（可换算 GPU 小时） |
| `scripts/pilot_stats.py` | 已完成运行的节点一统计表（[`verification/keep_baseline_smoke.md`](verification/keep_baseline_smoke.md)） |

## 9. 验收门槛

`diagfid report` 的开头按 [`proposal_v2.1.md`](proposal_v2.1.md) §10.4 打印三条结论。规则在 `src/diagfid/experiments/gates.py`。

| 门槛 | 在哪看 | 通过是什么 |
|---|---|---|
| 节点一 | 开发集 | 最优动作的误差中位数相对 KEEP 的 log10 差不低于并列容差，超过容差的案例不少于 30%，且没有动作在超过 70% 的案例上最优 |
| 节点二 | 开发集分组交叉验证 | 固定物理测量的选择遗憾低于标准日志，95% 区间整体为负。这是“物理测量是否比普通日志多提供修复信息” |
| 预注册效果目标 | 全部隐藏配置 | 主方法相对 KEEP 和开发集最强固定动作的部署误差都不超过对照的一半，两项 95% 区间整体为负，Holm p ≤ 0.05。这只描述求解收益。程序进化有没有贡献，要看相对固定物理测量、强排序器和同预算数值搜索的增量 |

误差上限（8×8 对数误差摘要 + 岭回归）用同一套区间标准，但未通过只说明这种读法没看到收益，报告里会写明这个限度。节点一和节点二都通过之后，再跑完整的程序进化和隐藏评测。效果目标达到两倍，不自动证明方法贡献；没达到两倍，也不自动否定论文价值。冒烟运行会打印这些句子，不要求通过。

## 10. 已知限制

- PyTorch 中没有成熟的 SSBroyden 实现，拟牛顿阶段用 L-BFGS（强 Wolfe 线搜索）代替。
- 强管线的超参数（网络规模、学习率、切换时刻）和每 CU 秒数需要在目标 GPU 上标定；`diagnostics.residual_cost_ratio` 的开发起点是 0.5，标定后只改这一处。
- 尚未与 PINNpipe（JAX）在相同配置上做精度交叉核对；正式实验前应在每族至少一个配置上完成。
- 原始场排序器使用固定特征化（规范网格上的对数残差与归一化解场图像）加正则化模型，没有学习型场编码器；数据量约为几十个配置，学习型编码器容易过拟合。
- 语言模型提议器的解析、校验、带错误反馈的重试与缓存回放由 `tests/test_llm_proposer.py` 在本地模拟服务上测试；本仓库的测试不调用真实 API，真实模型的提议质量尚未验证。
- Heat 2D 是三维时空问题，求积单元较粗（每维 4 个），高频或窄窗口测量会自动升级级别并按升级后计费。
