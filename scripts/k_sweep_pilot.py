"""K-sweep of the certified lower bound on candidate snapshots (level 3, Tikhonov-ready G,d)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import cell_grid, cost_model, predict
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.reference.references import load_or_build
from complete_basis_pilot import basis_program, trapezoid_weights  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--plan", default="/data/zhanglejun/pilot_data/plan.json")
    ap.add_argument("--refs", default="/data/zhanglejun/pilot_data/refs_all")
    ap.add_argument("--snapshots", default="/data/zhanglejun/selector_pilot/snapshots")
    ap.add_argument("--out", default="/data/zhanglejun/k_sweep")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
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
    print(f"shard {i}/{n}: {len(files)}", flush=True)
    for path in files:
        name = os.path.basename(path)[:-3]
        marker = out / f"{name}.npz"
        if marker.exists():
            continue
        cid = name.split("__")[0]
        c = by_id[cid]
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
        ks = [1, 2] if c["family"] == "heat2d" else [1, 2, 3, 4]
        data = {"err_l2": err_l2, "ref_l2": ref_l2}
        for k in ks:
            prog = basis_program(problem, k)
            interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"],
                                 certified=True, level_floor=3)
            res = interp.run(prog)
            b = interp.certified_bound(prog, level=3, res=res)
            data[f"G{k}"] = np.asarray(b["G"], dtype=float)
            data[f"d{k}"] = np.asarray(b["d"], dtype=float)
            data[f"ids{k}"] = np.asarray(b["ids"])
            data[f"vnorm{k}"] = np.asarray(b["v_norm"])
        np.savez_compressed(marker, **data)
        print(name, flush=True)


if __name__ == "__main__":
    main()
