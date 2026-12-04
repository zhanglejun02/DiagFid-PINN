"""Count training runs implied by a configuration and convert them to GPU hours.

Usage: python scripts/compute_budget.py configs/default.yaml [--sec-per-cu 0.02]
"""

from __future__ import annotations

import argparse

from diagfid.experiments.config import load_config

ACTIONS_BY_FAMILY = {"poisson2d": 5, "heat2d": 6, "burgers1d": 6, "allen_cahn1d": 6, "wave1d": 6}


def count(cfg: dict) -> dict:
    t, s = cfg["tasks"], cfg["seeds"]
    rep = cfg["budget"]["replicates"]
    out = {"configs": 0, "cases": 0, "menu_runs": 0, "replicate_runs": 0}
    for fam, n in t.items():
        k = ACTIONS_BY_FAMILY[fam]
        for split in ("dev", "promotion", "hidden"):
            cases = n.get(split, 0) * s[split]
            out["configs"] += n.get(split, 0)
            out["cases"] += cases
            out["menu_runs"] += cases * k
        rep_cfgs = min(rep["configs_per_family"], n.get("dev", 0))
        out["replicate_runs"] += rep_cfgs * s["dev"] * k * (rep["n"] - 1)
    b = cfg["budget"]
    out["warmup_cu"] = out["cases"] * b["warmup_cu"]
    out["menu_cu"] = (out["menu_runs"] + out["replicate_runs"]) * b["mechanism_cu"]
    out["total_cu"] = out["warmup_cu"] + out["menu_cu"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--sec-per-cu", type=float, default=None,
                    help="seconds per CU from `diagfid calibrate` on the target GPU")
    args = ap.parse_args()
    c = count(load_config(args.config))
    for k, v in c.items():
        print(f"{k:>16}: {v:,.0f}")
    if args.sec_per_cu:
        print(f"{'GPU hours':>16}: {c['total_cu'] * args.sec_per_cu / 3600:,.0f}")


if __name__ == "__main__":
    main()
