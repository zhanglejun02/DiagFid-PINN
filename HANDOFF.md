# 正式实验交接

给接下来在 GPU 上跑 DiagFid-PINN 的 agent。不要改方法，不要加实验条件。协议以 `docs/proposal_v2.1.md` 为准，论文口径以 `paper/draft.md` 为准（若该目录已合并）。

## 现在能不能直接上 GPU

代码侧可以。`main` 上已经有计划、预热、菜单、评分、特征、开发集先导、程序进化、隐藏评估和报告。CPU 冒烟、67 项以上的测试和 ruff 在合并前的 CI 里通过。本仓库的开发机是 CPU 版 PyTorch，`torch.cuda.is_available()` 为 false，所以正式实验不能在这台机器上跑。

正式实验在 GPU 上分四步，严格按顺序做，不要跳：

1. `scripts/formal/run_calibrate.sh`（硬件标定 + 目标 GPU 训练管线验收）
2. `scripts/formal/run_pilot.sh`（开发集先导：节点一、节点二、`特征 × 预测头` 表、基线与参考解核查）
3. 先导退出码为 0 后，`scripts/formal/run_evolve_pilot.sh`（公开集上的真实 LLM 进化预检与短进化先导，不碰隐藏集）
4. 预检退出码为 0、确认预测头与配置冻结后，`scripts/formal/run_full.sh`（先完成全部公开集进化并冻结程序，最后才运行隐藏集与评估报告）

换机器后先跑：

```bash
pip install -e ".[soap,dev]"
python scripts/formal/check_infra.py --require-gpu
```

`--require-gpu` 在缺少 CUDA 或 SOAP 时退出码为 1。通过之后才启动上面的四个脚本。

## 机器与精度

- 配置是 `configs/default.yaml`：float64、ModifiedMLP 128×4、SOAP，然后在绝对 CU 12000 处切到 L-BFGS。预热 3000 CU，续训 17000 CU。
- 用 A100 或 H100。24–48 GB 的消费级卡 FP64 大约只有 FP32 的 1/64，不要在那种卡上跑这套 float64 主实验。
- 拟牛顿阶段是 L-BFGS，不是 SSBroyden。这是已知替代，不要临时换成别的优化器。
- 每个进程设 `OMP_NUM_THREADS=1`。脚本已经导出。多进程共用全部 CPU 核会把冒烟规模拖慢一个数量级。

## 四个脚本做什么

标定写到 `runs/calibrate/`，不要写进实验目录。`prepare_config.py` 把测到的 `residual_cost_ratio` 写进 `configs/generated/diagfid_v21.yaml`，随后 `verify_gpu_pipeline.py` 在目标 GPU 上用独立子进程核验重采样、损失加权、`SOAP → L-BFGS` 切换、预算不足回滚与经典 Burgers 解析参考解一致性。生成的 `configs/generated/diagfid_v21.yaml` 才是后续共用的配置，不要手改 `default.yaml` 之后又用另一份配置续跑。

`run_pilot.sh` 只跑开发集，不进化程序，不碰晋级和隐藏题；开发集的预热、菜单和特征按可见 GPU 数自动分片并行。结果在 `out_dir`（默认 `runs/diagfid_v21/`）下的 `evaluation/pilot.json` 和 `report/pilot.md`，包含 `标准日志 / 原始场 / 固定物理测量 × Ridge / Trees / KNN` 九宫格（对齐 5 组内层分组交叉验证调参，同时报告选择遗憾与计入诊断成本后的部署误差）以及逐方程族的基线误差和参考解精度核查。若据此修改 `evolution.head`，必须保留原 Ridge 的节点二结果作对照（报告已自动保留），绝不能用隐藏集或 Wave 结果选头。

`run_evolve_pilot.sh` 只跑公开集（`dev + promotion`），不碰任何隐藏配置。它在昂贵的隐藏集菜单之前完成两件事：（1）真实语言模型接口、JSON 解析、候选去重、静态诊断成本上限与离线缓存回放的预检；（2）在相同公开历史、同一预测头和同一候选预算下，对比 `fixed_phys`、`evolved_phys_search` 与 `diagfid`。

`run_full.sh` 会先核验 `check_pilot.py` 和 `check_preflight.py` 均通过，然后**先在公开集上跑完完整进化并冻结全部程序，最后才按可见 GPU 数（可用 `NGPU` 或 `GPU_IDS=2,3,4,5` 覆盖）分片计算隐藏集**、评分、评估、写报告。输出目录写入 `manifest.json`，记录产物版本、各模块代码哈希、依赖版本、提示词哈希和语言模型标识：修改训练相关代码或预热/菜单配置会拒绝复用旧目录；仅修改 `evolution.head` 或阶段数只会重跑进化，不会作废已跑完的 PINN 快照与菜单。

正式脚本默认要求完整的 `diagfid` 臂，未配置语言模型时拒绝静默降级为纯数值搜索（仅在显式设置 `DIAGFID_ALLOW_NO_LLM=1` 时允许跑纯数值搜索对照）：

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
- 方法贡献：同一历史、同一种预测头、同一预算下，分两项不同主张报告（负值且 95% 区间整体为负表示支持）：
  - **主张 A（学习测量优于固定观测）**：进化测量相对固定物理测量（`fixed_phys`）和原始场强排序器（`raw_ranker_trees`）的部署对数误差差；
  - **主张 B（语言模型提议器优于数值搜索）**：`diagfid` 相对同预算数值搜索（`evolved_phys_search`）的部署对数误差差。若主张 A 成立而主张 B 持平，仍支持“学习测量本身有效”，只是不额外主张语言模型优于同预算搜索。缺任何必要对照行，脚本退出码 1，表示实验没跑完，不是科学结论。

Wave 整族留出单独描述，不并进一个总的显著性声明。诊断开销必须算在总 CU 里。

## 不要做的事

- 不要加新的 PDE、动作或基线。
- 不要为了让节点一通过而拿掉拟牛顿阶段。KEEP 必须包含 `train.schedule` 里的切换。
- 不要在先导未通过时跑 `run_full.sh`。
- 不要把标定目录和实验目录混成一个 `out_dir`。
- 不要在论文里把效果目标写成录用线。贡献看第 4.2 节那张固定观测对学习观测的表，草稿在 `paper/draft.md`。
