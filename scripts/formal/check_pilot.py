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
        suggested = 2 * noise
        print(f"标签噪声 SD={noise:.4f}。若要改并列容差，可设 evaluation.tie_tol≈{suggested:.4f}。")
        print("这一项不改变菜单，可以写进同一输出目录的配置后继续。")
    ok = bool(node1.get("pass")) and bool(node2.get("pass"))
    print("先导通过，可以进入完整实验。" if ok else "先导未通过，不要启动隐藏集和程序进化。")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
