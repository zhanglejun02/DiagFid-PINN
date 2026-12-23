"""Train 2D steady Navier-Stokes Kovasznay candidates (5 Re configs x 8 variants)."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch

from diagfid.experiments.config import load_config
from diagfid.pdes.navier_stokes2d import NavierStokes2D
from diagfid.pinn.trainer import Trainer
from diagfid.utils.io import deep_update
from diagfid.utils.seeding import derive_seed

RES = [10.0, 20.0, 35.0, 50.0, 70.0]
VARIANTS = {
    "base": ({}, 3000), "short": ({}, 1000), "long": ({}, 6000),
    "adam": ({"optimizer": {"name": "adam", "lr": 1.0e-3}}, 2000),
    "mlp": ({"model": {"arch": "mlp"}}, 2000),
    "fixedw": ({"weighting": {"scheme": "fixed"}}, 2000),
    "r3": ({"sampler": {"scheme": "r3", "every": 100}}, 2000),
    "relobralo": ({"weighting": {"scheme": "relobralo"}}, 2000),
}

def quad(n=128):
    x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2
    # domain x in [-0.5,1.0] (len 1.5), y in [-0.5,1.5] (len 2)
    xs = -0.5 + 1.5 * x; ws = 1.5 * w
    ys = -0.5 + 2.0 * x; wr = 2.0 * w
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    W = np.outer(ws, wr).reshape(-1)
    return torch.tensor(np.stack([X.reshape(-1), Y.reshape(-1)], 1), dtype=torch.float64), torch.tensor(W, dtype=torch.float64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--out", default="/data/zhanglejun/ns_pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only-cid", default="")
    ap.add_argument("--cu-scale", type=float, default=1.0)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    out = Path(args.out); (out / "snapshots").mkdir(parents=True, exist_ok=True)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    configs = {f"ns-dev-{i:02d}": {"Re": re, "seed": 11000 + i} for i, re in enumerate(RES)}
    tasks = [(cid, v, VARIANTS[v][1] * args.cu_scale) for cid in configs for v in VARIANTS]
    tasks = sorted(tasks, key=lambda t: (-t[2], t[0], t[1]))
    i, n = (int(x) for x in args.shard.split("/")); tasks = tasks[i::n]
    if args.only_cid:
        tasks = [t for t in tasks if t[0] == args.only_cid]
    Xq, Wq = quad()
    for cid, vname, budget in tasks:
        cpath = out / "candidates" / f"{cid}__{vname}.json"; spath = out / "snapshots" / f"{cid}__{vname}.pt"
        if cpath.exists() and spath.exists(): continue
        c = configs[cid]; problem = NavierStokes2D({"Re": c["Re"]})
        seed = derive_seed(c["seed"], "ns", vname)
        train_cfg = deep_update(json.loads(json.dumps(cfg["train"])), {"model": {"output_dim": 3}})
        train_cfg = deep_update(train_cfg, VARIANTS[vname][0])
        t0 = time.time(); tr = Trainer(problem, train_cfg, seed); tr.train(budget); wall = time.time() - t0
        torch.save(tr.snapshot(), spath)
        X = Xq.to(tr.device); W = Wq.to(tr.device)
        with torch.no_grad():
            v = tr.model(X); u = problem.exact_fields(X)
        eu = v[:, 0] - u[:, 0]; ev = v[:, 1] - u[:, 1]
        ep = v[:, 2] - u[:, 2]; ep = ep - (W * ep).sum() / W.sum()
        err = float(torch.sqrt((W * (eu * eu + ev * ev + ep * ep)).sum()))
        unorm = float(torch.sqrt((W * (u * u).sum(1)).sum()))
        gen = torch.Generator().manual_seed(seed)
        batch = {"interior": problem.sample_interior(4096, gen, tr.dtype, tr.device),
                 "boundary": problem.sample_boundary(1024, gen, tr.dtype, tr.device),
                 "periodic": None, "initial": None}
        terms, _ = problem.loss_terms(tr.model, batch)
        rec = {"name": f"{cid}__{vname}", "config_id": cid, "variant": vname, "Re": c["Re"],
               "params": {"Re": c["Re"]}, "overrides": VARIANTS[vname][0], "budget_cu": budget,
               "seed": seed, "trained_cu": tr.cu, "steps": tr.step_count, "wall_s": wall,
               "true_err_abs": err, "true_err_rel": err / unorm,
               "probe_terms": {k: float(v.detach()) for k, v in terms.items()}}
        cpath.write_text(json.dumps(rec, indent=1))
        print(f"{cid} {vname}: rel={err/unorm:.3e} t={wall:.0f}s", flush=True)

if __name__ == "__main__":
    main()
