"""Measure the Gram-certified weak-form lower bound on existing candidate snapshots.

For each trained candidate snapshot and each fixed measurement program, compute
  * the certified lower bound E_M / ||v||  (Gram-orthonormalised projection of the error),
  * single-probe and naive-combination effectivities,
  * the true L2 error against the reference (analysis only),
without training anything.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import STATIC_PROGRAMS, cell_grid, cost_model, predict
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.reference.references import load_or_build


def trapezoid_weights(axes) -> np.ndarray:
    w = None
    for ax in axes:
        ww = np.ones_like(ax)
        ww[0] = ww[-1] = 0.5
        w1 = ww * np.gradient(ax)
        w = w1 if w is None else np.multiply.outer(w, w1)
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--plan", default="/data/zhanglejun/pilot_data/plan.json")
    ap.add_argument("--refs", default="/data/zhanglejun/pilot_data/refs")
    ap.add_argument("--snapshots", default="/data/zhanglejun/selector_pilot/snapshots")
    ap.add_argument("--out", default="/data/zhanglejun/certified_pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--programs", default="fixed_phys,dual_phys")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["train"]["device"] = args.device
    plan = json.load(open(args.plan))
    by_id = {c["config_id"]: c for c in plan["configs"]}
    files = sorted(glob.glob(f"{args.snapshots}/*.pt"))
    i, n = (int(x) for x in args.shard.split("/"))
    files = files[i::n]
    out = Path(args.out) / "results"
    out.mkdir(parents=True, exist_ok=True)
    print(f"shard {i}/{n}: {len(files)} snapshots, level={args.level}", flush=True)

    for path in files:
        name = os.path.basename(path)[:-3]
        rec_path = out / f"{name}.json"
        if rec_path.exists():
            continue
        cid, variant = name.split("__", 1)
        c = by_id[cid]
        t0 = __import__("time").time()
        problem = make_problem(c["family"], c["params"])
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(problem, snap, args.device)

        ref = load_or_build(c["family"], c["params"], f"{args.refs}/{cid}.npz",
                            cfg["reference"]["grids"].get(c["family"]))
        u_ref = ref.values.reshape(-1)
        P = torch.tensor(ref.points(), dtype=tr.dtype, device=tr.device)
        pred = predict(tr.model, P).astype(np.float64)
        w = trapezoid_weights(ref.axes).reshape(-1)
        err_l2 = float(np.sqrt(np.sum(w * (pred - u_ref) ** 2)))
        ref_l2 = float(np.sqrt(np.sum(w * u_ref ** 2)))

        cache = FieldCache(problem, tr.model, cell_grid(cfg, problem.domain), tr.dtype, tr.device)
        interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"],
                             certified=True, level_floor=args.level)
        v_norm = float(cache.scan(cfg["diagnostics"]["scan_level"])["v_norm"])
        blocks = {}
        for prog_name in args.programs.split(","):
            prog = STATIC_PROGRAMS[prog_name]()
            res = interp.run(prog)
            b = interp.certified_bound(prog, level=args.level, res=res)
            vals = [abs(m.value) for m in res.measurements.values() if m.valid]
            e_abs = b["E_rel"] * b["v_norm"]
            naive = math.sqrt(sum(v * v for v in vals)) * v_norm
            blocks[prog_name] = {
                "E_rel": b["E_rel"], "E_abs": e_abs, "rank": b["rank"],
                "n_probes": len(b["ids"]),
                "effectivity": e_abs / err_l2,
                "naive_effectivity": naive / err_l2,
                "max_single_effectivity": (max(vals) * v_norm / err_l2) if vals else None,
                "measurements": {k: {"value": m.value, "valid": m.valid,
                                     "adjoint_norm": m.adjoint_norm}
                                 for k, m in res.measurements.items()},
            }
        rec = {"name": name, "config_id": cid, "family": c["family"], "variant": variant,
               "true_rel_L2": err_l2 / ref_l2, "true_err_L2": err_l2, "v_norm": v_norm,
               "level": args.level, "programs": blocks,
               "wall_s": __import__("time").time() - t0}
        rec_path.write_text(json.dumps(rec, indent=1))
        print(f"{name}: rel={err_l2/ref_l2:.3e} " + " ".join(
            f"{k}_eff={v['effectivity']:.3f}" for k, v in blocks.items()), flush=True)


if __name__ == "__main__":
    main()
