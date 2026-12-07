"""Print the decision-node-1 statistics of one or more finished runs as a Markdown table.

Usage: python scripts/pilot_stats.py runs/diagfid_v21 [runs/other_run ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from diagfid import ACTIONS


def load_pilot(target: str | Path) -> dict:
    path = Path(target)
    if path.is_file():
        data = json.loads(path.read_text())
        return data["pilot"] if "pilot" in data and "best_action_counts" not in data else data
    pilot_path = path / "evaluation" / "pilot.json"
    if pilot_path.exists():
        return json.loads(pilot_path.read_text())
    results_path = path / "evaluation" / "results.json"
    if results_path.exists():
        return json.loads(results_path.read_text())["pilot"]
    raise FileNotFoundError(
        f"no pilot statistics under {path} (expected {pilot_path} or {results_path})"
    )


def main(paths: list[str] | None = None) -> int:
    args = sys.argv[1:] if paths is None else paths
    print("| 运行 | 各动作为最优的开发案例数 | KEEP 与最优动作的平均差距 (log10) "
          "| 超过并列容差的案例比例 | 重复续训标签噪声 SD | 主导动作警告 |")
    print("|---|---|---|---|---|---|")
    for p in args:
        pilot = load_pilot(p)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
