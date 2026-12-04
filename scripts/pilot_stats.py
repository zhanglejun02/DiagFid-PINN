"""Print the decision-node-1 statistics of one or more finished runs as a Markdown table.

Usage: python scripts/pilot_stats.py runs/smoke runs/smoke_v20_keep
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from diagfid import ACTIONS


def main(paths: list[str]) -> None:
    print("| 运行 | 各动作为最优的开发案例数 | KEEP 与最优动作的平均差距 (log10) "
          "| 超过并列容差的案例比例 | 重复续训标签噪声 SD | 主导动作警告 |")
    print("|---|---|---|---|---|---|")
    for p in paths:
        pilot = json.loads((Path(p) / "evaluation" / "results.json").read_text())["pilot"]
        counts = ", ".join(f"{a} {pilot['best_action_counts'][a]}" for a in ACTIONS)
        noise = pilot["label_noise_sd"]
        print(f"| `{p}` | {counts} | {pilot['keep_gap_mean']:.3f} | "
              f"{pilot['frac_cases_beating_keep_by_tie_tol']:.0%} | "
              f"{'-' if noise is None else f'{noise:.3f}'} | "
              f"{'是' if pilot['dominant_action_warning'] else '否'} |")
        gates = pilot.get("gates") or {}
        if gates.get("node1"):
            print()
            print(gates["node1"]["sentence"])
            node2 = gates.get("node2") or {}
            if node2.get("h0"):
                print(node2["h0"]["sentence"])
            if node2.get("physics_vs_logs"):
                print(node2["physics_vs_logs"]["sentence"])
            if gates.get("continue_sentence"):
                print(gates["continue_sentence"])
            print()


if __name__ == "__main__":
    main(sys.argv[1:])
