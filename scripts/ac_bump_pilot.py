"""Allen-Cahn residual-peak local bump test functions added to the K=4 complete basis."""
from __future__ import annotations
import argparse, glob, json, math, os
from pathlib import Path
import numpy as np, torch
from diagfid.diagnostics.dsl import Measurement, Program
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import cell_grid, cost_model
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from complete_basis_pilot import basis_program  # type: ignore

def tikh(G, d, lam=1e-8):
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T)); vals = np.maximum(vals, 0.0)
    c = vecs.T @ d
    return float(np.sqrt(np.sum(c * c / (vals + lam))))

def peaks(problem, model, n=96, npeaks=2):
    x0, x1 = float(problem.domain.lo[0]), float(problem.domain.hi[0])
    t0, t1 = float(problem.domain.lo[1]), float(problem.domain.hi[1])
    xs = np.linspace(x0, x1, n, endpoint=False); ts = np.linspace(t0, t1, n)
    X, T = np.meshgrid(xs, ts, indexing="ij")
    P = torch.tensor(np.stack([X.ravel(), T.ravel()], 1), dtype=torch.float64, device=next(model.parameters()).device)
    with torch.enable_grad():
        r = problem.residual(model, P, create_graph=False).abs().detach().cpu().numpy().reshape(n, n)
    # unit coordinates
    xi = (X - x0) / (x1 - x0); tau = (T - t0) / (t1 - t0)
    flat = np.argsort(r.ravel())[::-1]
    out = []
    for idx in flat:
        i, j = divmod(int(idx), n)
        c = (float(xi[i, j]), float(tau[i, j]))
        if all((c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2 > 0.12 ** 2 for q in out):
            out.append(c)
        if len(out) >= npeaks: break
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config_lvl4.json")
    ap.add_argument("--snapshots", default="/data/zhanglejun/selector_pilot/snapshots")
    ap.add_argument("--candidates", default="/data/zhanglejun/selector_pilot/candidates")
    ap.add_argument("--out", default="/data/zhanglejun/ac_bump")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--npeaks", type=int, default=2)
    ap.add_argument("--width", type=float, default=0.12)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    files = sorted(glob.glob(os.path.join(args.snapshots, "allen_cahn1d-*.pt")))
    i, n = (int(x) for x in args.shard.split("/")); files = files[i::n]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for path in files:
        name = os.path.basename(path)[:-3]
        crec = json.load(open(os.path.join(args.candidates, name + ".json")))
        pb = make_problem(crec["family"], crec["params"])
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(pb, snap, args.device)
        cache = FieldCache(pb, tr.model, cell_grid(cfg, pb.domain), tr.dtype, tr.device)
        centers = peaks(pb, tr.model, npeaks=args.npeaks)
        base = basis_program(pb, 4)
        ms = list(base.measurements)
        for j, (cx, ct) in enumerate(centers):
            ms.append(Measurement(f"bump{j}", {"op": "bump", "c": {"x": cx, "t": ct},
                                              "w": {"x": args.width, "t": args.width}}, "phys", 4))
        interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"],
                             certified=True, level_floor=4)
        prog = Program("ac_bump", ms)
        res = interp.run(prog)
        b = interp.certified_bound(prog, level=4, res=res)
        E = tikh(np.asarray(b["G"], float), np.asarray(b["d"], float)) * abs(float(b["v_norm"]))
        err = float(crec["true_err"])
        rec = {"name": name, "E": E, "eta": E / err, "true_err": err,
               "peaks": centers, "npeaks": args.npeaks, "width": args.width}
        json.dump(rec, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
        print(name, "eta=%.3f centers=%d" % (rec["eta"], len(centers)), flush=True)

if __name__ == "__main__":
    main()
