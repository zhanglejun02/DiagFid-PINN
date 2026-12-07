"""Verify the public-data LLM preflight and print the short-evolution pilot comparisons.

In formal runs (``--require-llm``), exits 1 unless the real LLM proposer ran, produced at
least one valid candidate within the static diagnostic cost cap, and passed offline cache
replay. Statistical significance is NOT required at this preflight stage; the goal is to
confirm that the main method executes cleanly before spending compute on hidden menus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _fmt_effect(label: str, item: dict | None) -> str:
    if not item:
        return f"  - {label}: 未生成"
    r, d = item.get("regret") or {}, item.get("deploy_log_err") or {}
    return (
        f"  - {label}: 遗憾差 {r.get('mean', float('nan')):.4f} {r.get('ci')} | "
        f"部署对数误差差 {d.get('mean', float('nan')):.4f} {d.get('ci')}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("evolve_pilot_json", nargs="?",
                    default="runs/diagfid_v21/evaluation/evolve_pilot.json")
    ap.add_argument("--require-llm", action="store_true",
                    help="fail when the LLM proposer did not run or failed preflight checks")
    args = ap.parse_args(argv)

    path = Path(args.evolve_pilot_json)
    if not path.exists():
        print(f"没有进化预检结果：{path}。请先运行 scripts/formal/run_evolve_pilot.sh。",
              file=sys.stderr)
        return 1

    data = json.loads(path.read_text())
    pf = data.get("preflight") or {}
    print(f"进化预检（阶段数={data.get('n_stages')}，主头={data.get('head')}）：")
    if pf.get("llm_available"):
        print(
            f"  LLM 模型={pf.get('llm_model')} prompt={pf.get('prompt_sha256')} "
            f"调用={pf.get('llm_calls')} 有效候选={pf.get('total_valid_candidates')} "
            f"去重独立={pf.get('unique_candidate_signatures')} "
            f"相对固定库修改={pf.get('unique_modified_signatures')} "
            f"被拒={pf.get('rejected_count')} "
            f"成本上限通过={pf.get('cost_cap_respected')} "
            f"缓存回放通过={pf.get('cache_replay_ok')}"
        )
    else:
        print(f"  LLM 未运行：{pf.get('reason', 'unknown')}")

    claims = data.get("claims") or {}
    lvf = claims.get("learning_vs_fixed") or {}
    print(f"公开集合比较（{claims.get('evaluation_split')}，负值表示前者更优）：")
    print(_fmt_effect("主张 A1 (diagfid vs fixed_phys)", lvf.get("diagfid_vs_fixed_phys")))
    print(_fmt_effect("主张 A2 (evolved_phys_search vs fixed_phys)",
                      lvf.get("search_vs_fixed_phys")))
    print(_fmt_effect("主张 B  (diagfid vs evolved_phys_search)", claims.get("llm_vs_search")))

    if args.require_llm and not pf.get("preflight_ok"):
        print("LLM 进化预检未通过，拒绝启动完整进化与隐藏集评测。", file=sys.stderr)
        return 1
    if "evolved_phys_search" not in (data.get("programs") or {}):
        print("缺少数值搜索对照（evolved_phys_search），预检不完整。", file=sys.stderr)
        return 1
    print("公开集进化预检完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
