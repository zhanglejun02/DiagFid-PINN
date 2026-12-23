"""Zero-training check of the complete-basis certified lower bound on candidate snapshots.

Builds a tensor-product mode basis (const/sin/cos per dimension), computes
d_i = <q_i, e>/||v|| and the Gram matrix G at two quadrature levels, then reports
Tikhonov-safe bounds, a posteriori level-difference safety margins, effectivities and
selection scores.  No model is trained.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.diagnostics.dsl import Measurement, Program
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import cell_grid, cost_model, predict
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


def product_expr(a: dict, b: dict) -> dict:
    if a["op"] == "const":
        return b
    if b["op"] == "const":
        return a
    return {"op": "mul", "args": [a, b]}


def basis_program(problem, k_max: int) -> Program:
    names = problem.domain.names
    per_dim = []
    for name in names:
        factors = [{"op": "const"}]
        for k in range(1, k_max + 1):
            factors.append({"op": "mode", "dim": name, "k": k})
            factors.append({"op": "mode", "dim": name, "k": k, "phase": "cos"})
        per_dim.append(factors)
    ms = []
    for idx, combo in enumerate(itertools.product(*per_dim)):
        e = combo[0]
        for f in combo[1:]:
            e = product_expr(e, f)
        ms.append(Measurement(id=f"b{idx:03d}", test=e, proj="phys", level=1))
    return Program("complete_basis", ms)


def tikh_quadratic(G, d, lam):
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T))
    vals = np.maximum(vals, 0.0)
    c = vecs.T @ d
    return float(np.sum(c * c / (vals + lam)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--plan", default="/data/zhanglejun/pilot_data/plan.json")
    ap.add_argument("--refs", default="/data/zhanglejun/pilot_data/refs")
    ap.add_argument("--snapshots", default="/data/zhanglejun/selector_pilot/snapshots")
    ap.add_argument("--out", default="/data/zhanglejun/complete_basis_pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--levels", default="2,3")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["train"]["device"] = args.device
    plan = json.load(open(args.plan))
    by_id = {c["config_id"]: c for c in plan["configs"]}
    levels = [int(x) for x in args.levels.split(",")]
    top = max(levels)
    files = sorted(glob.glob(f"{args.snapshots}/*.pt"))
    i, n = (int(x) for x in args.shard.split("/"))
    files = files[i::n]
    out = Path(args.out) / "results"
    out.mkdir(parents=True, exist_ok=True)
    print(f"shard {i}/{n}: {len(files)} snapshots, levels={levels}", flush=True)

    for path in files:
        name = os.path.basename(path)[:-3]
        npz_path = out / f"{name}.npz"
        if npz_path.exists():
            continue
        t0 = time.time()
        cid, variant = name.split("__", 1)
        c = by_id[cid]
        problem = make_problem(c["family"], c["params"])
        k_max = 2 if c["family"] == "heat2d" else 4
        program = basis_program(problem, k_max)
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
        scans = {}
        for lev in levels:
            interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"],
                                 certified=True, level_floor=lev)
            res = interp.run(program)
            b = interp.certified_bound(program, level=lev, res=res)
            scans[lev] = b
        def by_id_vec(b):
            return {k: v for k, v in zip(b["ids"], b["d"])}
        top_b = scans[top]
        ids3 = top_b["ids"]
        d3 = np.asarray(top_b["d"], dtype=float)
        G3 = np.asarray(top_b["G"], dtype=float)
        b2 = scans[min(levels)]
        d2 = by_id_vec(b2)
        d2_aligned = np.asarray([d2.get(k, np.nan) for k in ids3], dtype=float)

        np.savez_compressed(npz_path, G=G3, d_top=d3, ids=np.asarray(ids3),
                            d_low=d2_aligned, v_norm=top_b["v_norm"],
                            err_l2=err_l2, ref_l2=ref_l2, levels=np.asarray(levels),
                            k_max=np.asarray(k_max))
        print(f"{name}: n={len(ids3)} rel={err_l2/ref_l2:.3e} t={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
