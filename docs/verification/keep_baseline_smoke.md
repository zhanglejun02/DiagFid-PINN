# KEEP 是否包含拟牛顿阶段：冒烟规模对比

对应修订 R3（[`../proposal_v2.1.md`](../proposal_v2.1.md) §6.1）。

## 复现

```bash
diagfid all --config configs/smoke.yaml                                                # KEEP 含拟牛顿阶段（v2.1）
diagfid all --config configs/smoke.yaml --set "train.schedule=[]" --out runs/smoke_v20_keep   # KEEP 只继续一阶优化（v2.0）
python scripts/pilot_stats.py runs/smoke runs/smoke_v20_keep
```

两次运行只差一项配置：`train.schedule` 是否在 120 CU 处（总预算 180 CU 的 2/3）把基础管线切换到 L-BFGS。OPT 在两次运行中都表示“在决策点（60 CU）立即切换到 L-BFGS”。

## 结果（16 个开发案例）

| 运行 | 各动作为最优的开发案例数 | KEEP 与最优动作的平均差距 (log10) | 超过并列容差的案例比例 | 重复续训标签噪声 SD | 主导动作警告 |
|---|---|---|---|---|---|
| KEEP 含拟牛顿阶段（`runs/smoke`） | KEEP 3, BALANCE 2, SAMPLE 0, OPT 11, CAUSAL 0, REPRESENT 0 | 0.043 | 19% | 0.017 | 否 |
| KEEP 不含拟牛顿阶段（`runs/smoke_v20_keep`） | KEEP 0, BALANCE 2, SAMPLE 1, OPT 13, CAUSAL 0, REPRESENT 0 | 0.110 | 44% | 0.004 | 是 |

“主导动作警告”在单个动作超过 70% 的案例上最优时触发。并列容差取配置中的 `evaluation.tie_tol`（0.05）。

## 解读

- 不含拟牛顿阶段时，KEEP 在任何案例上都不是最优，OPT 在 13/16 个案例上最优。决策问题主要变成“要不要切到 L-BFGS”，而这个问题的答案几乎总是“要”。
- 基础管线自带拟牛顿阶段后，KEEP 与最优动作的平均差距缩小约 60%，有实质改进空间的案例比例从 44% 降到 19%。v2.0 的 KEEP 定义会高估可利用的决策差距。
- 即使如此，提前切换（OPT）仍在 11/16 个案例上最优，接近 70% 的警告线。在正式规模上，若 OPT 仍然占主导，说明预登记的切换时刻太晚，应作为基础管线的超参数在先导中重新标定，再评估节点一。

## 局限

这是 CPU 上的冒烟配置：16×2 的 MLP、Adam、总预算 180 CU。它只说明 KEEP 的定义会显著改变决策差距的大小和方向，不代表正式管线（ModifiedMLP 128×4、SOAP、20000 CU、float64）上的数值。正式结论以节点一的先导报告为准。
