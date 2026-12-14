# DiagFid-PINN

用物理测量组成的诊断程序，在 PINN 训练中途决定下一步修复动作。

给定一个训练到一半的 PINN 和剩余算力预算，系统要在 KEEP、BALANCE、SAMPLE、OPT、CAUSAL、REPRESENT 六个修复动作中选一个继续训练。诊断程序由弱形式测量组成：把残差在检验函数 \(z\) 上做弱形式投影，再用连续伴随 \(\mathcal L^* z\) 的范数归一化，线性方程下这等于误差在方向 \(\mathcal L^* z\) 上的分量，不需要参考解。语言模型在一个受限的程序语言里提出新程序，程序在多个方程族之间逐步进化，由预测头把程序特征映射到动作。评估时与固定动作、标准日志、原始场排序器、同预算数值搜索等基线做配对比较。

## 文档

| 文档 | 内容 |
|---|---|
| [`docs/proposal_v2.1.md`](docs/proposal_v2.1.md) | 修订后的研究计划，开头的表格列出相对 v2.0 的 16 项修订（R1–R16） |
| [`docs/proposal_review.md`](docs/proposal_review.md) | v2.0 中不合理之处的分析：问题、原因、修改方式、证据和代码位置 |
| [`docs/framework.md`](docs/framework.md) | 实验框架说明：流程各阶段、代码结构、提案与代码的对应、配置项、接入语言模型、扩展方法 |
| [`docs/verification/`](docs/verification/) | 框架搭建过程中的数值核查结果 |
| [`paper/draft.md`](paper/draft.md) | 论文草稿。中心是 Learning What to Measure for PINN Repair。结果尚未填入 |
| [`paper/tech_report.md`](paper/tech_report.md) | 中文技术报告。对照 MathRSI 的三层结构，未出结果用占位 |
| [`HANDOFF.md`](HANDOFF.md) | 正式 GPU 实验的操作顺序和验收条件 |

## 当前状态

已实现提案的完整流程，并能在 CPU 上以冒烟规模端到端运行：五个方程族（Poisson 2D、Heat 2D、Wave 1D、Burgers 1D、Allen–Cahn 1D）及其参考解，按 CU 计费、可逐位恢复快照的 PINN 训练器，六个修复动作，诊断程序语言与解释器，预测头，程序进化（语言模型提议器与数值变异对照），评估统计与报告。

搭建过程中做过的核查（详见 [`docs/verification/`](docs/verification/)）：

- 弱形式恒等式：线性方程族上，全局模态测量的相对误差在 \(10^{-11}\) 以下，紧支撑窗口不超过 \(10^{-5}\)（来自窗口边缘的求积误差）；非线性方程族上余项与误差呈二次关系。
- v2.0 的离散恒等式有截断下限，偏差约为 \(11h^2/\varepsilon\)：PINN 误差接近网格误差时，离散测量主要反映网格自身的误差。这是改用弱形式连续伴随的原因（R1）。
- 提案 §2.2 解析例子中的四个数值正确。
- 冒烟规模对比显示，基础管线是否含拟牛顿阶段会显著改变 KEEP 与最优动作之间的差距（0.110 对 0.043，log10 尺度），因此 v2.1 把 L-BFGS 切换写进基础管线（R3）。
- 截断等价、快照恢复的确定性和信息边界都有自动测试。
- 评分预测按 float64 保存。部署按实际消耗的 CU 截断，花不起的优化步会退回。改了种子或预算后再用同一个输出目录，会拒绝续跑。诊断成本系数只有 `diagnostics.residual_cost_ratio` 一处。

开发集先导用 `diagfid pilot`，不跑隐藏题，也不跑程序进化。它先确认两件事：动作收益能够区分，以及固定物理测量比标准日志提供更多修复信息。隐藏集上另有一个预注册效果目标：主方法的部署误差不超过 KEEP 的一半，也不超过开发集最强固定动作的一半。这只描述求解收益。程序进化有没有贡献，要看相对固定物理测量、强排序器和同预算数值搜索的增量。规则在提案 §10.4。

尚未完成：在目标 GPU 上标定、节点一先导实验、与 PINNpipe 在相同配置上做精度交叉核对、用真实语言模型运行进化。冒烟配置的数字只用于检查流程，不代表正式规模的结果。

## 快速开始

需要 Python ≥ 3.10。GPU 环境请先按 PyTorch 官方说明安装对应 CUDA 版本的 torch。

```bash
pip install -e ".[soap,dev]"                  # soap 提供 SOAP 优化器
pytest -m "not slow"                          # 单元测试
pytest                                        # 另含约 30 秒的端到端测试
diagfid all --config configs/smoke.yaml       # CPU 冒烟运行，报告在 runs/smoke/report/report.md
```

正式实验的分阶段命令、分片并行、`--set` 覆盖配置项和先导检查，见 [`docs/framework.md`](docs/framework.md) 第 4 节。

核查脚本：

```bash
python scripts/verify_identity.py             # 重新生成 docs/verification/identity.md
python scripts/analytic_example.py            # 重新生成 docs/verification/analytic_example.md
python scripts/compute_budget.py configs/default.yaml --sec-per-cu <秒数>   # 续训次数与 GPU 小时
python scripts/pilot_stats.py runs/smoke      # 先导统计表
```

## 接入语言模型

语言模型通过 OpenAI 兼容接口调用，配置只从环境变量读取，不写入配置文件或日志：

```bash
export DIAGFID_LLM_API_KEY=...                         # 未设置时使用 OPENAI_API_KEY
export DIAGFID_LLM_MODEL=<锁定版本的模型名>
export DIAGFID_LLM_BASE_URL=https://api.openai.com/v1  # 可换成任何兼容服务
diagfid evolve --config configs/default.yaml --proposers llm
```

响应按请求内容的哈希缓存到 `runs/<实验>/evolution/llm_cache.jsonl`，重跑时直接复用。未配置时流程跳过语言模型提议器并在 `evolution/status.json` 中注明，数值搜索照常运行。

## 目录结构

```
src/diagfid/   pdes、reference、pinn、repair、diagnostics、heads、evolution、experiments、analysis、cli.py
configs/       smoke.yaml（CPU 冒烟）、default.yaml（v2.1 主设计）、v2_original_split.yaml（v2.0 的集合与种子数）
scripts/       数值核查与算力估算
docs/          修订后的提案、评审意见、框架说明、核查结果
tests/         单元测试与端到端测试
```
