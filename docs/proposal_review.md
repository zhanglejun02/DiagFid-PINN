# v2.0 评审意见与修订依据

本文记录在搭建实验框架和做数值核查时发现的 v2.0 问题。每条给出：问题是什么、为什么不成立或无法执行、v2.1 怎么改、证据，以及框架中对应的位置。修订后的完整提案见 [`proposal_v2.1.md`](proposal_v2.1.md)。

按影响程度分三组：

- **A 组（会使结论无效或实验无法执行）：** R1、R3、R5、R11；
- **B 组（统计与协议，影响结论的可信度）：** R4、R6、R7、R8、R9、R10；
- **C 组（定义不清或可执行性）：** R2、R12、R13、R14、R15、R16。

v2.0 的总体设计（研究问题、对照思路、二乘二消融、信息权限、三个决策节点）是合理的，本文不重复肯定的部分。

---

## A 组

### R1　离散恒等式测的是网格误差，不是 PINN 误差（§5.2）

**问题。** v2.0 的测量基于相容离散问题 $A_hu_h^\star=b_h$：$d_z=z^\top r_h/\lVert A_h^\top z\rVert=\langle q_z,e_h\rangle$，其中 $e_h=v_h-u_h^\star$。它对 **离散解** $u_h^\star$ 精确。PINN 的评分却相对 PDE 真解 $u^\star$。两者之差是格式的截断误差 $\tau_h$，测量值因此多出一项 $z^\top\tau_h/\lVert A_h^\top z\rVert$，与 PINN 误差无关。v2.0 已注意到“两者不能直接等同”，但没有估计这一项的大小。

**为什么不成立。** 强管线的 PINN 误差很小，截断项会压过信号。二维 Poisson、五点差分、误差沿主模态方向时，相对偏差约为 $11h^2/\varepsilon$（$\varepsilon$ 为 PINN 误差幅度）：

| 每维网格点数 | $\varepsilon=10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ |
|---|---|---|---|---|
| 64 | 26% | 263% | 26 倍 | 263 倍 |
| 256 | 1.7% | 17% | 168% | 17 倍 |

PINNpipe 报告的最好 Burgers 误差是 $3.4\times10^{-8}$（float64，SOAP → SSBroyden）。在这个水平上把偏差压到 10% 以下，二阶格式每维约需 $6\times10^4$ 个点。v2.0 又规定“不能把不相容的自动微分残差代入离散恒等式”，等于排除了唯一能绕开截断误差的残差。

**修改。** 改用弱形式（连续伴随）恒等式：$N(z)=\int zr+I_0(z)=\langle\mathcal L^*z,e\rangle$，其中 $r$ 是自动微分得到的精确强形式残差，$I_0$ 是由已知初值数据计算的初值项；测试函数乘以在空间边界上二阶消失、在终端时刻消失的包络，边界项因此全部为零。恒等式相对 PDE 真解成立，误差只来自求积。非线性问题在 $v$ 处线性化，余项为 $O(\lVert e\rVert^2)$。离散形式保留为线性方程族上的消融。

**证据。** [`verification/identity.md`](verification/identity.md)：线性方程族上全局模态的相对误差约 $10^{-12}$，紧支撑窗口 $10^{-8}$–$10^{-5}$；Burgers、Allen–Cahn 的偏差随 $\varepsilon$ 线性缩小（$\varepsilon=10^{-2}$ 时分别为 $1.2\times10^{-3}$、$5.9\times10^{-2}$）；离散恒等式的截断下限如上表。`tests/test_projection_identity.py` 对每个方程族断言这些性质。

**位置。** `src/diagfid/diagnostics/interpreter.py`（测量）、`src/diagfid/pdes/*.py`（各族的 `adjoint` 与初值接口）、`src/diagfid/diagnostics/testfns.py`（包络）、`scripts/verify_identity.py`。

### R3　KEEP 缺少强管线的拟牛顿阶段，决策退化为“总选 OPT”（§6.1）

**问题。** v2.0 的 KEEP“按当前强基线配置继续训练”，OPT“从 SOAP 转入 L-BFGS”。有竞争力的管线（PINNpipe 的最好结果）本身就以 SOAP 加拟牛顿阶段收尾。按 v2.0 的定义，KEEP 永远不进入拟牛顿阶段。

**为什么不成立。** 一，KEEP 不再是 v2.0 §6.2 要求的强基线（“主张不能依赖……人为截断的弱训练”）；二，后期切到拟牛顿几乎总是有利，菜单中 OPT 会系统性占优，所谓修复选择退化为固定动作，诊断无从发挥作用。

**修改。** 基础管线包含按绝对 CU 预先登记的拟牛顿切换（默认在总预算的 60%），KEEP 与 OPT 以外的动作都在该时刻切换；OPT 改为“在决策点立即切换”。切换时冻结配点、损失权重与因果权重（L-BFGS 需要固定目标），之后 SAMPLE 与 BALANCE 不合法。节点一增加主导动作检查（单个动作在 70% 以上案例最优时，应把它并入基础管线、重定义菜单）。

**证据。** 冒烟规模对比（[`verification/keep_baseline_smoke.md`](verification/keep_baseline_smoke.md)）：KEEP 不含拟牛顿阶段时，OPT 在 13/16 个开发案例上最优，KEEP 与最优动作的平均差距 0.110（log10），44% 的案例超过并列容差，触发主导动作警告。含拟牛顿阶段后，差距降到 0.043，比例降到 19%。冒烟配置很小，数字只说明方向。

**位置。** `Trainer` 的 `schedule` 与 `switch_optimizer`（`src/diagfid/pinn/trainer.py`），`legal_actions`（`src/diagfid/repair/actions.py`），`configs/default.yaml` 的 `train.schedule`，测试 `test_scheduled_switch_is_keyed_to_consumed_cost`。

### R5　1120 次部署续训是不必要的，并引入额外噪声（§6.3、§10.2）

**问题。** v2.0 为八种在线方法单独运行等总预算续训（$28\times5\times8=1120$ 次）。

**为什么不合理。** 诊断不改变模型状态，所以某方法的部署结果，就是它所选动作从同一快照出发、续训到“总预算 − 预热 − 诊断成本”处的状态。这个状态已经包含在菜单轨迹里，前提是：(1) 调度不依赖总预算；(2) 各动作使用公共随机数；(3) 诊断不改动模型。单独续训不仅花掉近一半算力，还让各方法使用不同的随机数，配对比较的方差更大。

**修改。** 部署结果取菜单轨迹在剩余预算处的截断；轨迹在预算末端密集保存检查点（90% 到 100% 之间 9 个），方法取不超过其剩余预算的最后一个检查点，取整方向对方法不利。学习率改为按步衰减，拟牛顿切换按绝对 CU 登记，所有动作共享续训种子。

**证据。** `tests/test_trainer_actions.py`：任一检查点处的状态与较短的独立运行逐位相同（`test_checkpoint_equals_shorter_run`，含拟牛顿切换的版本见 `test_scheduled_switch_is_keyed_to_consumed_cost`）。搭建过程中还发现并修复了一个会破坏条件 (2) 的问题：PyTorch 的 `Optimizer.load_state_dict` 会复用 dtype 与设备相同的张量，从同一个内存中的快照依次恢复多个动作时，后面的动作会从被前一个动作原地修改过的优化器状态出发。现在恢复前先深拷贝快照（`test_repeated_restores_share_one_start`）。

**位置。** `src/diagfid/experiments/evaluation.py`（`error_at`），`src/diagfid/repair/actions.py`（`continuation_seed`），`src/diagfid/pinn/optim.py`（`scheduled_lr`）。

### R11　“误差信息更好 → 修复选择更好”是未经检验的前提（§2.1）

**问题。** v2.0 的动机是“部分修复失败来自诊断观测缺少区分能力”。§2.2 的例子证明的是：原始残差会误判 **误差大小**。修复选择需要的是：哪个 **动作** 能最快减小误差。

**为什么需要单独检验。** 误差分量描述误差的样子，不直接说明优化器为什么减不小它。即使测量完美，也可能对动作选择没有帮助，例如收益主要由优化状态（曲率、损失竞争）决定。若前提不成立，所有关于测量进化的实验都会得到零结果，且无法区分“测量没学好”与“测量本来就没用”。

**修改。** 增加 H0 和信息上限检验（§8.5）：在开发集上训练一个读取预热时刻真实误差场的 oracle 预测头，与只读标准日志的预测头比较遗憾。oracle 头不可部署。节点二的第一步改为这一检验。

**位置。** `error_field_features`（`src/diagfid/experiments/pipeline.py`），方法注册表中的 `error_oracle`（`deployable=False`）。

---

## B 组

### R4　墙钟预算不可复现（§6.3）

**问题与理由。** 相同总墙钟时间依赖机器负载、实现效率与硬件，同一实验重跑结果不同；在共享 GPU 上噪声更大。

**修改。** 以确定性成本单位（CU）为预算：1 CU 为基础网络在标准批量上的一次梯度计算，损失平衡的逐项梯度、自适应采样的残差评估、L-BFGS 线搜索的每次函数计算、REPRESENT 之后的更大网络（按计算量之比）、诊断的 PINN 计算都按同一单位计费。诊断残差点相对训练梯度的成本比由 `diagfid calibrate` 在参考硬件上测一次后冻结。墙钟、GPU 时间、峰值内存仍然记录并报告。

**位置。** `Trainer.step` 的计费，`src/diagfid/diagnostics/interpreter.py` 的 `CostModel`，`stage_calibrate`。

### R6　配置太少、种子太多，统计功效不足（§7.1、§9.4）

**问题。** v2.0 以配置为独立单位（正确），但每个已见方程族只有 4 个隐藏配置，开发集 24 个，每个配置 3–5 个种子。

**为什么不合理。** 配置层面的置信区间宽度由配置数决定，增加种子只降低配置内噪声。同样的算力，多配置、少种子的设计给出更窄的区间。预测头也只有约 24 个独立配置可学习，难以迁移到留出的 Wave。

**修改。** 每族 10/3/6 个配置加 Wave 12 个，种子 2/2/3；独立配置 60 → 88，在 R5 的协议下续训 1510 → 1320 次（v2.0 原计数为 2536 次）。最终规模由先导测得的方差分量确定：框架给出 6×3、10×2、12×2、20×1 等设计的置信区间半宽估计。v2.0 的划分保留为 `configs/v2_original_split.yaml`。

**证据。** `python scripts/compute_budget.py configs/default.yaml` 与 `configs/v2_original_split.yaml`。

### R7　晋级规则接近随机且会过拟合晋级集合（§5.5）

**问题。** v2.0：候选在晋级集合上平均对数遗憾低于当前程序即晋级。晋级集合 8 个配置，每阶段最多 8 个候选，共 6 个阶段，最多 48 次比较。

**为什么不合理。** 在 8 个配置上，两个程序的平均遗憾差主要是噪声，“低于”这一判据近似抛硬币；反复查询同一集合，又会让选出的程序适应晋级集合本身（自适应过拟合）。

**修改。** 按配置做配对 bootstrap，改进概率不低于 0.9 才晋级（或使用 Thresholdout 式可重用留出集）；并列时只接受成本不更高、结构不更长且至少一项更优的程序；晋级集合扩大到 12 个配置；记录查询次数。

**位置。** `PromotionRule`（`src/diagfid/evolution/selection.py`），测试见 `tests/test_heads_selection.py`。

### R8　预测绝对误差会把容量浪费在问题难度上（§5.4）

**问题与理由。** 不同问题的绝对误差相差几个数量级，主要由难度决定。直接回归 $\ell_{j,a}$ 时，小数据上的正则化模型主要在拟合难度；而选择动作只需要动作之间的差。另外，预测头若使用方程族编号，Wave 整族留出时无法迁移。

**修改。** 目标改为 $\Delta\ell_{j,a}=\ell_{j,a}-\ell_{j,\mathrm{KEEP}}$（$\arg\min$ 不变）；描述符只用无量纲、不含方程族编号的量；正则强度由按配置分组的交叉验证选择。

**位置。** `src/diagfid/heads/models.py`，`src/diagfid/pdes/*.py` 的 `descriptors`。

### R9　最优动作标签有噪声，但 v2.0 没有测量它的方案（§5.5、§9.2）

**问题与理由。** 同一快照、同一动作，换一个续训种子，最终误差会变化，最优动作可能翻转。并列容差与晋级容差都依赖这一噪声，v2.0 只说“依据重复运行的数值波动固定”。

**修改。** 先导中对每族部分开发配置，用不同续训种子重复整个菜单，估计标签噪声标准差；并列容差取约 2 倍。先导报告直接输出这一估计。

**位置。** 配置 `budget.replicates`，`stage_menu` 的重复运行，`evaluation.py` 的 `pilot` 部分（`label_noise_sd`）。

### R10　没有主终点，多重比较未处理（§9）

**问题与理由。** 八个以上对照、多个指标（最终误差、曲线、成功率、遗憾），再按方程族拆分，总有某个比较显著。

**修改。** 预注册主终点：全部隐藏配置上、相同总 CU 下，相对 KEEP 与开发集最强固定动作的配对对数误差差，按配置 bootstrap 与符号翻转检验，Holm 校正。其余为次要终点。单族结果只作描述。达到阈值的时间按删失数据处理（Kaplan–Meier、限制平均时间）。

**位置。** `src/diagfid/analysis/stats.py`，`summarize`（`src/diagfid/experiments/evaluation.py`）。

---

## C 组

### R2　“紧支撑窗口探测局部区域”需要限定（§5.2–5.3）

被测方向是 $q_z\propto\mathcal L^*z$，不是 $z$。Poisson 上的窗口测到的是误差在 $-\Delta z$ 方向的分量，它的权重集中在窗口曲率大的地方，均值近似为零，并不是误差的局部平均。要测指定方向需要先解伴随问题，成本另计。v2.1 明确“位置、尺度”指测试函数的位置、尺度，并补充：$d_z$ 随 $z$ 变号，特征取 $\log_{10}\lvert d_z\rvert/\lVert v\rVert$（无量纲、与符号无关）；分母过小时标记无效。

### R12　固定物理对照与试跑基线需要具体定义（§8.1）

v2.0 要求“规则化多尺度测试库，以及预算允许的固定残差双范数或近似对偶误差指标”，未给出定义。v2.1 写明：固定物理测试库为 6 个测量加 3 个对比特征；近似对偶范数基为 16 个固定测量；付费试跑为每个动作试跑续训预算的 1%，全部计费，按独立探针点上的残差选择；回顾性菜单残差选择与菜单最优只作不可部署的参照。位置：`src/diagfid/diagnostics/library.py`，`src/diagfid/experiments/methods.py`。

### R13　语言模型提议器需要可复现（§5.5）

托管模型的输出不确定，版本也会变。v2.1 锁定模型版本，按提示哈希缓存响应（重跑直接复用），记录调用次数与 token 用量（据此换算费用）并计入 $C_{\text{offline}}$；两个进化格都配同评估预算的数值搜索。未配置 API 时，框架跳过语言模型提议器并在结果中注明，数值搜索照常运行。位置：`src/diagfid/evolution/llm.py`、`proposers.py`，`evolution/status.json`；测试见 `tests/test_llm_proposer.py`。

### R14　24–48 GB GPU 的 FP64 吞吐不足（§6.2、§10.2）

达到 PINNpipe 量级的精度需要 float64。GA102、AD102 一类的消费级与工作站卡（RTX 4090、RTX A6000、L40S 等）FP64 吞吐只有 FP32 的 1/64，A100/H100 约为 1/2。v2.0 的“1–2 张 24–48 GB GPU”若指前者，float64 训练会慢一个数量级以上，算力估计不成立。v2.1 给出两种方案：A100/H100 上做 float64 主实验；或 float32 主实验加 float64 复核子集。`diagfid calibrate` 给出目标硬件上的每 CU 秒数。

### R15　参数化参考解需要逐实例验证（§7.2）

Burgers、Allen–Cahn 没有解析解，参数一变就需要新的参考解。框架用周期域 Fourier 谱方法加 ETDRK4（float64），并对每个实例做网格与时间步加密检查。两点教训来自 PINNpipe：其原先的 511 模态参考精度（Burgers $4\times10^{-5}$、Allen–Cahn $1.2\times10^{-5}$）与最好的 PINN 误差同量级，后来改为加密参考；Allen–Cahn 经典初值 $x^2\cos(\pi x)$ 在周期接缝处只有 $C^0$（导数从 2 跳到 −2），需要 32704 个模态才能收敛。v2.1 的参数扫描改用光滑周期初值，经典初值作为可选项。位置：`src/diagfid/reference/`，`tests/test_pdes_and_references.py`。

### R16　数字与文献核对

- §2.2 表格的四个数（0.035355、0.348943、0.007071、6.978864）正确；v2.1 补上投影值，表格因此直接展示机制（[`verification/analytic_example.md`](verification/analytic_example.md)）。
- §10.2 的算术（576 + 840 + 1120 = 2536，250–1667 GPU 小时）正确；问题在于计数对象（R5）与 Poisson 只有 5 个合法动作。
- 抽查文献条目：PINNMorph（arXiv:2609.32685）、VERDI（arXiv:2608.09537）、PINNeval（arXiv:2611.08559，代码 `github.com/KevinvonBargen/pinnpipe`）可检索到且与 v2.0 描述一致；PINNfluence 的题目与 ICML 2026（PMLR 306）收录一致。其余条目未逐一复核，投稿前按 v2.0 §13.3 的要求重新检查。
- 实现中用到的 GradNorm、ReLoBRaLo、时间因果训练、SOAP、ETDRK4、Thresholdout 应补入参考文献。
