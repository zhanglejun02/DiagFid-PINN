"""Ensemble disagreement baseline on the existing Poisson 2D candidate pool (CPU/GPU)."""
from __future__ import annotations
import argparse, glob, json, math, os, collections, statistics as st
import numpy as np, torch
from diagfid.experiments.config import load_config
from diagfid.pdes.poisson2d import manufactured_solution
from diagfid.pinn.trainer import Trainer
from diagfid.pdes import make_problem

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", default="/data/zhanglejun/selector_pilot/snapshots")
    ap.add_argument("--candidates", default="/data/zhanglejun/selector_pilot/candidates")
    ap.add_argument("--out", default="/data/zhanglejun/ensemble_control.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--grid", type=int, default=64)
    args = ap.parse_args()
    xs = (np.arange(args.grid) + 0.5) / args.grid
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    P = torch.tensor(np.stack([X.ravel(), Y.ravel()], 1), dtype=torch.float64)
    files = sorted(glob.glob(os.path.join(args.snapshots, "poisson2d-*.pt")))
    by = collections.defaultdict(list)
    for path in files:
        name = os.path.basename(path)[:-3]
        c = json.load(open(os.path.join(args.candidates, name + ".json")))
        by[c["config_id"]].append((path, c))
    rows = []
    for cid, items in sorted(by.items()):
        preds = []; recs = []
        for path, c in items:
            problem = make_problem(c["family"], c["params"])
            snap = torch.load(path, map_location="cpu", weights_only=False)
            tr = Trainer.from_snapshot(problem, snap, args.device)
            with torch.no_grad():
                pred = tr.model(P.to(tr.device)).reshape(-1).cpu().numpy()
            preds.append(pred); recs.append(c)
        A = np.stack(preds, 0)
        mean = A.mean(0)
        spread = float(np.sqrt(np.mean(A.var(0))))
        # ensemble mean and exact reference
        exact = manufactured_solution(recs[0]["params"], P).numpy()
        ens_err = float(np.sqrt(np.mean((mean - exact) ** 2)))
        # individual distance to ensemble mean
        dists = [float(np.sqrt(np.mean((a - mean) ** 2))) for a in A]
        errs = [float(c["true_err"]) for c in recs]
        # Spearman within config
        def rank(v):
            o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
            while i < len(o):
                j = i
                while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
                for k in range(i, j + 1): r[o[k]] = (i + j) / 2
                i = j + 1
            return r
        rx, ry = rank(dists), rank(errs); n = len(dists); mx, my = sum(rx) / n, sum(ry) / n
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        rho = sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den else float('nan')
        rows.append({"config_id": cid, "members": len(items), "spread": spread,
                     "mean_member_err": st.mean(errs), "ensemble_mean_err": ens_err,
                     "spread_over_mean_err": spread / st.mean(errs),
                     "rho_dist_vs_err": rho, "dists": dists, "errs": errs})
        print(cid, "spread %.3e meanErr %.3e ensMeanErr %.3e ratio %.3f rho %.3f" % (
            spread, st.mean(errs), ens_err, spread / st.mean(errs), rho), flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)

if __name__ == "__main__":
    main()
