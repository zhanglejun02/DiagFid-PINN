# 正式实验交接

给接下来在 GPU 上跑 DiagFid-PINN 的 agent。不要改方法，不要加实验条件。协议以 `docs/proposal_v2.1.md` 为准，论文口径以 `paper/draft.md` 为准（若该目录已合并）。

## 现在能不能直接上 GPU

代码侧可以。`main` 上已经有计划、预热、菜单、评分、特征、开发集先导、程序进化、隐藏评估和报告。CPU 冒烟、67 项以上的测试和 ruff 在合并前的 CI 里通过。本仓库的开发机是 CPU 版 PyTorch，`torch.cuda.is_available()` 为 false，所以正式实验不能在这台机器上跑。

正式实验只剩 GPU 上的三步，按顺序做，不要跳：

1. `scripts/formal/run_calibrate.sh`
2. `scripts/formal/run_pilot.sh`
3. 先导退出码为 0 之后，`scripts/formal/run_full.sh`

换机器后先跑：

```bash
pip install -e ".[soap,dev]"
python scripts/formal/check_infra.py --require-gpu
```

`--require-gpu` 在缺少 CUDA 或 SOAP 时退出码为 1。通过之后才启动上面的三个脚本。

## 机器与精度

- 配置是 `configs/default.yaml`：float64、ModifiedMLP 128×4、SOAP，然后在绝对 CU 12000 处切到 L-BFGS。预热 3000 CU，续训 17000 CU。
- 用 A100 或 H100。24–48 GB 的消费级卡 FP64 大约只有 FP32 的 1/64，不要在那种卡上跑这套 float64 主实验。
- 拟牛顿阶段是 L-BFGS，不是 SSBroyden。这是已知替代，不要临时换成别的优化器。
- 每个进程设 `OMP_NUM_THREADS=1`。脚本已经导出。多进程共用全部 CPU 核会把冒烟规模拖慢一个数量级。

## 三个脚本做什么

标定写到 `runs/calibrate/`，不要写进实验目录。`prepare_config.py` 把测到的 `residual_cost_ratio` 写进 `configs/generated/diagfid_v21.yaml`。这个生成文件才是先导和完整实验共用的配置，不要手改 `default.yaml` 之后又用另一份配置续跑。

`run_pilot.sh` 只跑开发集，不进化程序，不碰隐藏题；开发集的预热、菜单和特征按可见 GPU 数自动分片并行。结果在配置里的 `out_dir`（默认 `runs/diagfid_v21/`）下的 `evaluation/pilot.json` 和 `report/pilot.md`。

`run_full.sh` 会先读先导。先导未通过就退出，不启动隐藏集。通过之后按可见 GPU 数（可用 `NGPU` 覆盖；GPU 编号不是 0 到 N-1 时设 `GPU_IDS=2,3,4,5`）分片续跑剩余的预热、菜单和特征，再在一张卡上评分、进化、评估、写报告。

没有 `DIAGFID_LLM_MODEL` 和 API key 时，进化只跑数值搜索，主方法名是 `evolved_phys_search`。这仍然可以回答“学习测量是否优于固定观测”。完整的 `diagfid` 臂需要：

```bash
export DIAGFID_LLM_MODEL=<锁定的模型版本>
export DIAGFID_LLM_API_KEY=...
export DIAGFID_LLM_BASE_URL=...   # 不用 OpenAI 官方接口时才设
```

## 验收

### 先导：决定要不要烧完整实验

`scripts/formal/check_pilot.py` 退出码 0 才算通过，退出码 2 是未通过。两条都要真：

- 节点一：最优动作相对 KEEP 的 log10 差距中位数不低于 `evaluation.tie_tol`，超过容差的案例不少于 30%，且没有一个动作在超过 70% 的案例上最优。
- 节点二：固定物理测量的开发集选择遗憾低于标准日志，95% 区间整体为负。

误差摘要（H0）没通过只写进记录，不单独阻止完整实验，也不能写成“误差信息没有价值”。

先导打印的标签噪声若建议把 `evaluation.tie_tol` 改成约 2 倍标准差，可以改。容差和 bootstrap 次数不在配置指纹里，不需要重跑菜单。种子、预算、任务数、成本系数、网络和 `train.schedule` 一改，就必须换新的 `--out`。

### 完整实验：什么叫方法有贡献

`scripts/formal/check_result.py` 分两句打印，不要混在一起。

- 效果目标：主方法相对 KEEP 和开发集最强固定动作，部署误差的几何平均是否不超过对照的一半，区间是否整体为负，Holm p 是否不超过 0.05。没达到只说明求解收益没到预注册幅度，不单独否定论文。
- 方法贡献：同一历史、同一种预测头、同一预算下，学习到的测量是否优于固定物理测量（`fixed_phys`）、原始场强排序器（`raw_ranker_trees`）和同预算数值搜索（`evolved_phys_search`）。部署对数误差差为负，且区间整体为负，才支持“学会测什么比只更新决策器更有效”。缺任何一行，脚本退出码 1，表示实验没跑完，不是科学结论。

Wave 整族留出单独描述，不并进一个总的显著性声明。诊断开销必须算在总 CU 里。

## 不要做的事

- 不要加新的 PDE、动作或基线。
- 不要为了让节点一通过而拿掉拟牛顿阶段。KEEP 必须包含 `train.schedule` 里的切换。
- 不要在先导未通过时跑 `run_full.sh`。
- 不要把标定目录和实验目录混成一个 `out_dir`。
- 不要在论文里把效果目标写成录用线。贡献看第 4.2 节那张固定观测对学习观测的表，草稿在 `paper/draft.md`。
