"""Read the hidden-set summary and print the two different verdicts.

The effect target only compares the main method with KEEP and the best fixed
action. The contribution claim is the learned measurement program against fixed
physics measurements, the raw-field ranker and the same-budget numerical search.
Missing contribution rows mean the run is incomplete. A missed effect target
does not by itself fail the command.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CONTRIBUTION = ("fixed_phys", "raw_ranker_trees", "evolved_phys_search")


def _line(name: str, effect: dict | None) -> str:
    if not effect:
        return f"{name}: 缺少这项比较"
    mean = effect.get("mean")
    ci = effect.get("ci")
    ci_str = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if isinstance(ci, list) and len(ci) == 2 else str(ci)
    return f"{name}: 对数误差差 {mean:.4f}，95% 区间 {ci_str}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summary_json", nargs="?",
                    default="runs/diagfid_v21/evaluation/summary.json")
    ap.add_argument("--require-diagfid", action="store_true",
                    help="fail if the LLM-proposed main arm 'diagfid' did not run")
    args = ap.parse_args(argv)
    path = Path(args.summary_json)
    if not path.exists():
        print(f"没有汇总：{path}", file=sys.stderr)
        return 1
    summary = json.loads(path.read_text())
    target = summary.get("effect_target") or {}
    print(target.get("rule", "没有预注册效果目标。"))
    print(target.get("sentence", ""))
    print("效果目标" + ("达到。" if target.get("met") else "未达到。这不单独否定论文。"))
    comparisons = summary.get("comparisons_vs_main") or {}
    main = summary.get("main_method", "")
    if args.require_diagfid and main != "diagfid":
        print(f"正式实验要求主方法为 diagfid，当前为 {main!r}（缺少语言模型提议器结果）。",
              file=sys.stderr)
        return 1
    missing = []
    print(f"主方法是 {main}。方法贡献看它相对下列对照的部署对数误差差（负值表示主方法更好）：")
    for name in CONTRIBUTION:
        if name == main:
            continue
        block = (comparisons.get(name) or {}).get("deploy_log_err")
        print(_line(name, block))
        if block is None:
            missing.append(name)
    claims = summary.get("contribution_claims") or {}
    if claims.get("sentence"):
        print(claims["sentence"])
    if missing:
        print("实验还不完整，缺比较：" + ", ".join(missing), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
