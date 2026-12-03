"""Command line entry point: ``diagfid <stage> --config configs/smoke.yaml``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

STAGES = ("plan", "warmup", "menu", "score", "features", "evolve", "evaluate", "report",
          "calibrate", "all")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="diagfid", description=__doc__)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None, help="YAML experiment configuration")
    ap.add_argument("--out", default=None, help="override out_dir")
    ap.add_argument("--shard", default=None, help="i/n: process every n-th case starting at i")
    ap.add_argument("--arms", nargs="*", default=None, help="evolve: phys and/or plain")
    ap.add_argument("--proposers", nargs="*", default=None, help="evolve: llm and/or mutation")
    ap.add_argument("--orders", nargs="*", default=None, help="evolve: development orders")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    import torch

    from diagfid.experiments import pipeline as P
    from diagfid.experiments.config import load_config
    from diagfid.experiments.store import Store

    cfg = load_config(args.config, {"out_dir": args.out} if args.out else None)
    torch.set_default_dtype(getattr(torch, cfg["train"].get("dtype", "float64")))
    store = Store(cfg["out_dir"])
    todo = STAGES[:8] if args.stage == "all" else (args.stage,)
    for st in todo:
        if st == "plan":
            P.stage_plan(cfg, store)
        elif st == "warmup":
            P.stage_warmup(cfg, store, args.shard)
        elif st == "menu":
            P.stage_menu(cfg, store, args.shard)
        elif st == "score":
            P.stage_score(cfg, store)
        elif st == "features":
            P.stage_features(cfg, store, args.shard)
        elif st == "evolve":
            P.stage_evolve(cfg, store, args.arms, args.proposers, args.orders)
        elif st == "evaluate":
            from diagfid.experiments.evaluation import run_evaluation

            run_evaluation(cfg, store)
        elif st == "report":
            from diagfid.analysis.report import write_report
            from diagfid.experiments.evaluation import summarize

            result = store.load("evaluation/results.json")
            summary = summarize(result, cfg)
            store.save("evaluation/summary.json", summary)
            print(write_report(store, result, summary, cfg))
        elif st == "calibrate":
            print(json.dumps(P.stage_calibrate(cfg, store), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
