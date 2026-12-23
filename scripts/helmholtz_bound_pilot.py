"""Certified Gram lower bound on Helmholtz candidates (2D, indefinite)."""
from __future__ import annotations
import argparse, glob, json, math, os
from pathlib import Path
import numpy as np, torch

from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import cell_grid, cost_model
from diagfid.pdes.helmholtz2d import Helmholtz2D
from diagfid.pinn.trainer import Trainer
from complete_basis_pilot import basis_program  # type: ignore

def tikh(G, d, lam=1e-8):
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T)); vals = np.maximum(vals, 0.0)
    c = vecs.T @ d
    return float(np.sqrt(np.sum(c * c / (vals + lam))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config_lvl4.json")
    ap.add_argument("--snapshots", default="/data/zhanglejun/helmholtz_pilot/snapshots")
    ap.add_argument("--candidates", default="/data/zhanglejun/helmholtz_pilot/candidates")
    ap.add_argument("--out", default="/data/zhanglejun/helmholtz_block")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--kmax", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    files = sorted(glob.glob(os.path.join(args.snapshots, "*.pt")))
    i, n = (int(x) for x in args.shard.split("/")); files = files[i::n]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for path in files:
        name = os.path.basename(path)[:-3]
        recp = os.path.join(args.candidates, name + ".json")
        if not os.path.exists(recp):
            print("missing", name, flush=True); continue
        crec = json.load(open(recp))
        pb = Helmholtz2D(crec["params"])
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(pb, snap, args.device)
        cache = FieldCache(pb, tr.model, cell_grid(cfg, pb.domain), tr.dtype, tr.device)
        interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"],
                             certified=True, level_floor=4)
        prog = basis_program(pb, args.kmax)
        res = interp.run(prog)
        b = interp.certified_bound(prog, level=4, res=res)
        E = tikh(np.asarray(b["G"], float), np.asarray(b["d"], float)) * abs(float(b["v_norm"]))
        eta = E / crec["true_err_abs"]
        rec = {"name": name, "config_id": crec["config_id"], "variant": crec["variant"],
               "true_err_abs": crec["true_err_abs"], "true_err_rel": crec["true_err_rel"],
               "E": E, "eta": eta, "kmax": args.kmax, "k": crec["params"]["k"],
               "residual": crec["probe_terms"].get("res")}
        json.dump(rec, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
        np.savez_compressed(os.path.join(args.out, name + ".npz"), G=np.asarray(b["G"]),
                            d=np.asarray(b["d"]), v_norm=float(b["v_norm"]))
        print(name, "eta=%.3f" % eta, flush=True)

if __name__ == "__main__":
    main()
