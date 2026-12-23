"""Evaluate certified bound and true error at initialization (cu=0) for selected configs."""
from __future__ import annotations
import argparse, json, os
import numpy as np, torch
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import cell_grid, cost_model, predict
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.reference.references import load_or_build
from complete_basis_pilot import basis_program, trapezoid_weights  # type: ignore

def tikh(G, d, lam=1e-8):
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T)); vals = np.maximum(vals, 0)
    c = vecs.T @ d
    return float(np.sqrt(np.sum(c * c / (vals + lam))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config_lvl4.json")
    ap.add_argument("--plan", default="/data/zhanglejun/pilot_data/plan.json")
    ap.add_argument("--refs", default="/data/zhanglejun/refs_combined")
    ap.add_argument("--out", default="/data/zhanglejun/traj_init")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    plan = json.load(open(args.plan)); by = {c["config_id"]: c for c in plan["configs"]}
    os.makedirs(args.out, exist_ok=True)
    cids = [f"burgers1d-dev-{i:02d}" for i in range(3)] + \
           [f"allen_cahn1d-dev-{i:02d}" for i in range(3)]
    for cid in cids:
        c = by[cid]; pb = make_problem(c["family"], c["params"])
        seed = int(c["seeds"][0]); tr = Trainer(pb, cfg["train"], seed)
        ref = load_or_build(c["family"], c["params"], f"{args.refs}/{cid}.npz",
                            cfg["reference"]["grids"].get(c["family"]))
        u = ref.values.reshape(-1); P = torch.tensor(ref.points(), dtype=tr.dtype, device=tr.device)
        pred = predict(tr.model, P).astype(np.float64)
        w = trapezoid_weights(ref.axes).reshape(-1)
        err = float(np.sqrt(np.sum(w * (pred - u) ** 2))); refn = float(np.sqrt(np.sum(w * u ** 2)))
        cache = FieldCache(pb, tr.model, cell_grid(cfg, pb.domain), tr.dtype, tr.device)
        interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"],
                             certified=True, level_floor=4)
        prog = basis_program(pb, 4); res = interp.run(prog)
        b = interp.certified_bound(prog, level=4, res=res)
        E = tikh(np.asarray(b["G"], float), np.asarray(b["d"], float)) * float(b["v_norm"])
        rec = {"config_id": cid, "family": c["family"], "err_l2": err, "ref_l2": refn,
               "rel_err": err / refn, "E": E, "eta": E / err}
        json.dump(rec, open(os.path.join(args.out, cid + "__cu00000.json"), "w"), indent=1)
        print(cid, "rel=%.3e eta=%.3f" % (err / refn, E / err), flush=True)

if __name__ == "__main__":
    main()
