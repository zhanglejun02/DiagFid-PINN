"""Command line entry point: ``diagfid <stage> --config configs/smoke.yaml``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

ALL_STAGES = ("plan", "warmup", "menu", "score", "features", "evolve", "evaluate", "report")
STAGES = (*ALL_STAGES, "pilot", "evolve-pilot", "calibrate", "all")


def parse_overrides(items: list[str]) -> dict:
    import yaml

    out: dict = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        node = out
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(value)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="diagfid", description=__doc__)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None, help="YAML experiment configuration")
    ap.add_argument("--out", default=None, help="override out_dir")
    ap.add_argument("--shard", default=None, help="i/n: process every n-th case starting at i")
    ap.add_argument("--splits", nargs="*", default=None, choices=("dev", "promotion", "hidden"),
                    help="restrict warmup, menu, score or features to selected splits")
    ap.add_argument("--arms", nargs="*", default=None, help="evolve: phys and/or plain")
    ap.add_argument("--proposers", nargs="*", default=None, help="evolve: llm and/or mutation")
    ap.add_argument("--orders", nargs="*", default=None, help="evolve: development orders")
    ap.add_argument("--pilot-stages", type=int, default=None,
                    help="evolve-pilot: number of public stages to run (default from config)")
    ap.add_argument("--require-llm", action="store_true",
                    help="fail instead of skipping when an LLM proposer is not configured")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config entry, e.g. --set train.schedule=[] (YAML value)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    import torch

    from diagfid.experiments import pipeline as P
    from diagfid.experiments.config import load_config, require_compatible
    from diagfid.experiments.store import Store

    overrides = parse_overrides(args.set)
    if args.out:
        overrides["out_dir"] = args.out
    cfg = load_config(args.config, overrides)
    torch.set_default_dtype(getattr(torch, cfg["train"].get("dtype", "float64")))
    store = Store(cfg["out_dir"])
    require_compatible(cfg, store.root)
    splits = tuple(args.splits) if args.splits else None
    todo = ALL_STAGES if args.stage == "all" else (args.stage,)
    for st in todo:
        if st == "plan":
            P.stage_plan(cfg, store)
        elif st == "warmup":
            P.stage_warmup(cfg, store, args.shard, splits)
        elif st == "menu":
            P.stage_menu(cfg, store, args.shard, splits)
        elif st == "score":
            P.stage_score(cfg, store, splits)
        elif st == "features":
            P.stage_features(cfg, store, args.shard, splits)
        elif st == "evolve":
            P.stage_evolve(cfg, store, args.arms, args.proposers, args.orders,
                           require_llm=args.require_llm)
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
        elif st == "pilot":
            from diagfid.analysis.report import write_pilot

            pilot = P.stage_pilot(cfg, store, args.shard)
            print(write_pilot(pilot, cfg))
        elif st == "evolve-pilot":
            from diagfid.analysis.report import write_evolve_pilot

            ep = P.stage_evolve_pilot(cfg, store, args.pilot_stages,
                                      require_llm=args.require_llm, shard_spec=args.shard)
            print(write_evolve_pilot(ep, cfg))
        elif st == "calibrate":
            print(json.dumps(P.stage_calibrate(cfg, store), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
