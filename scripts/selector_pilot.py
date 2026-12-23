"""Small candidate-pool pilot for reference-free PINN selection.

For each chosen PDE configuration it trains several deliberately diverse candidates, then records
(1) the true relative L2 error (analysis only -- a selector never sees it),
(2) strong-form residual and probe loss terms on a fixed probe batch,
(3) weak-form measurement values from the fixed diagnostic libraries, with their cost.

One JSON per candidate is written for offline comparison of selectors.  This is a scratch pilot,
not part of the frozen formal protocol.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import (
    STATIC_PROGRAMS,
    cell_grid,
    cost_model,
    predict,
    probe_batch,
    probe_losses,
)
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.reference.references import load_or_build
from diagfid.utils.io import deep_update
from diagfid.utils.seeding import derive_seed

CONFIGS = [
    "poisson2d-dev-00", "poisson2d-dev-05",
    "heat2d-dev-00", "heat2d-dev-07",
    "burgers1d-dev-00", "burgers1d-dev-02",
    "allen_cahn1d-dev-00", "allen_cahn1d-dev-06",
]

# name -> (train overrides, budget in CU)
VARIANTS = {
    "base": ({}, 3000),
    "short": ({}, 1000),
    "long": ({}, 6000),
    "adam": ({"optimizer": {"name": "adam", "lr": 1.0e-3}}, 2000),
    "mlp": ({"model": {"arch": "mlp"}}, 2000),
    "fixedw": ({"weighting": {"scheme": "fixed"}}, 2000),
    "r3": ({"sampler": {"scheme": "r3", "every": 100}}, 2000),
    "relobralo": ({"weighting": {"scheme": "relobralo"}}, 2000),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="runs/diagfid_v21/config.json")
    ap.add_argument("--plan", default="runs/diagfid_v21/plan.json")
    ap.add_argument("--refs", default="runs/diagfid_v21/refs")
    ap.add_argument("--out", default="/data/zhanglejun/selector_pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--cu-scale", type=float, default=1.0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    plan = json.load(open(args.plan))
    by_id = {c["config_id"]: c for c in plan["configs"]}
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    out = Path(args.out)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    refs = Path(args.refs)

    i, n = (int(x) for x in args.shard.split("/"))
    tasks = [(cid, v, VARIANTS[v][1] * args.cu_scale) for cid in configs for v in names]
    # Balance the shards by CU: round-robin over tasks sorted from the most expensive.
    tasks = sorted(tasks, key=lambda t: (-t[2], t[0], t[1]))
    tasks = [t for k, t in enumerate(tasks) if k % n == i]
    print(f"shard {i}/{n}: {len(tasks)} candidate tasks", flush=True)

    for cid, vname, _budget in tasks:
        rec_path = out / "candidates" / f"{cid}__{vname}.json"
        if rec_path.exists():
            continue
        over, budget = VARIANTS[vname]
        budget = budget * args.cu_scale
        c = by_id[cid]
        problem = make_problem(c["family"], c["params"])
        seed0 = int(c["seeds"][0])
        seed = derive_seed(seed0, "selector-candidate", vname)
        train_cfg = deep_update(copy.deepcopy(cfg["train"]), over)
        train_cfg["device"] = cfg["train"].get("device", "cuda")
        t0 = time.time()
        tr = Trainer(problem, train_cfg, seed)
        tr.train(budget)
        wall = time.time() - t0

        ref = load_or_build(c["family"], c["params"], str(refs / f"{cid}.npz"),
                            cfg["reference"]["grids"].get(c["family"]))
        u_ref = ref.values.reshape(-1)
        P = torch.tensor(ref.points(), dtype=tr.dtype, device=tr.device)
        preds = predict(tr.model, P).astype(np.float64)
        err = float(np.linalg.norm(preds - u_ref) / np.linalg.norm(u_ref))

        probe = probe_batch(problem, cfg, seed0, tr.dtype, tr.device)
        terms = probe_losses(tr, probe)

        cache = FieldCache(problem, tr.model, cell_grid(cfg, problem.domain), tr.dtype, tr.device)
        interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"])
        weak = {}
        for prog in ("fixed_phys", "dual_phys"):
            res = interp.run(STATIC_PROGRAMS[prog]())
            weak[prog] = {
                "_cost": res.cost_cu,
                "_features": res.features,
                "measurements": {
                    k: {"value": m.value, "valid": m.valid, "adjoint_norm": m.adjoint_norm,
                        "n_cells": m.n_cells}
                    for k, m in res.measurements.items()
                },
            }

        snap = out / "snapshots" / f"{cid}__{vname}.pt"
        torch.save(tr.snapshot(), snap)

        rec = {
            "config_id": cid, "family": c["family"], "params": c["params"], "variant": vname,
            "overrides": over, "budget_cu": budget, "seed": seed, "trained_cu": tr.cu,
            "steps": tr.step_count, "wall_s": wall,
            "true_err": err,
            "probe_terms": terms, "probe_total": float(sum(terms.values())),
            "weak": weak,
        }
        rec_path.write_text(json.dumps(rec, indent=1))
        print(f"{cid} {vname}: err={err:.3e} res={terms.get('res')} wall={wall:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
