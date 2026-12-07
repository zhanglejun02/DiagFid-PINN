"""Exit 0 only when the development pilot clears both go / no-go gates.

Node 1: repair actions are distinguishable. Node 2: fixed physics measurements
beat plain logs. A failed error-summary check is printed and does not by itself
fail this command. The factor-of-two hidden-set target is not decided here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pilot_json", nargs="?", default="runs/diagfid_v21/evaluation/pilot.json")
    args = ap.parse_args(argv)
    path = Path(args.pilot_json)
    if not path.exists():
        print(f"没有先导结果：{path}", file=sys.stderr)
        return 1
    pilot = json.loads(path.read_text())
    gates = pilot.get("gates") or {}
    node1 = gates.get("node1") or {}
    node2 = (gates.get("node2") or {}).get("physics_vs_logs") or {}
    h0 = (gates.get("node2") or {}).get("h0") or {}
    for block in (node1, h0, node2):
        if block.get("sentence"):
            print(block["sentence"])
    if gates.get("continue_sentence"):
        print(gates["continue_sentence"])
    noise = pilot.get("label_noise_sd")
    if noise is not None:
        qs = pilot.get("label_noise_quantiles") or [None, None]
        med = qs[0]
        q_note = (f"（中位数={med:.4f}，90% 分位={qs[1]:.4f}）"
                  if med is not None and qs[1] is not None else "")
        suggested = 2 * (med if med is not None and noise > 2.5 * med else noise)
        print(f"标签噪声 RMS SD={noise:.4f}{q_note}。若要改并列容差，参考约 2×SD≈{suggested:.4f}。")
        print("这一项不改变菜单，可以写进同一输出目录的配置后继续。")
    fh = ((pilot.get("information") or {}).get("feature_head_matrix")) or {}
    if fh:
        phead = (pilot.get("information") or {}).get("primary_head", "ridge")
        print(f"开发集特征×预测头分组 CV 遗憾（当前主头={phead}）：")
        for rep in ("logs", "raw", "fixed_phys"):
            if rep not in fh:
                continue
            cells = ", ".join(
                f"{h}: regret={fh[rep][h]['regret']:.3f}"
                + (f" err={fh[rep][h]['deploy_log_err']:.3f}"
                   if "deploy_log_err" in fh[rep][h] else "")
                for h in ("ridge", "trees", "knn") if h in fh[rep]
            )
            print(f"  {rep:<12} {cells}")
    ok = bool(node1.get("pass")) and bool(node2.get("pass"))
    print("先导通过，可以进入公开集进化预检（run_evolve_pilot.sh）。"
          if ok else "先导未通过，不要启动程序进化和隐藏集。")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
