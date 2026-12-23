"""Train 2D high-wavenumber Helmholtz candidates (5 k configs x 8 variants)."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch

from diagfid.experiments.config import load_config
from diagfid.pdes.helmholtz2d import Helmholtz2D
from diagfid.pinn.trainer import Trainer
from diagfid.utils.io import deep_update
from diagfid.utils.seeding import derive_seed

KS = [6.5, 8.3, 10.5, 12.8, 15.2]
VARIANTS = {
    "base": ({}, 3000), "short": ({}, 1000), "long": ({}, 6000),
    "adam": ({"optimizer": {"name": "adam", "lr": 1.0e-3}}, 2000),
    "mlp": ({"model": {"arch": "mlp"}}, 2000),
    "fixedw": ({"weighting": {"scheme": "fixed"}}, 2000),
    "r3": ({"sampler": {"scheme": "r3", "every": 100}}, 2000),
    "relobralo": ({"weighting": {"scheme": "relobralo"}}, 2000),
}

def quad(n=128):
    x, w = np.polynomial.legendre.leggauss(n)
    x = (x + 1) / 2; w = w / 2
    X = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    W = np.outer(w, w).reshape(-1)
    return torch.tensor(X, dtype=torch.float64), torch.tensor(W, dtype=torch.float64)

def eval_model(model, X):
    with torch.no_grad():
        return model(X).reshape(-1).cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--out", default="/data/zhanglejun/helmholtz_pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cu-scale", type=float, default=1.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--sigma", type=float, default=2.0)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    out = Path(args.out); (out / "snapshots").mkdir(parents=True, exist_ok=True)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    only = {x for x in args.only.split(",") if x}
    configs = {f"helmholtz-dev-{i:02d}": {"k": k, "seed": 7000 + i} for i, k in enumerate(KS)}
    tasks = [(cid, v, VARIANTS[v][1] * args.cu_scale) for cid in configs for v in VARIANTS]
    tasks = sorted(tasks, key=lambda t: (-t[2], t[0], t[1]))
    i, n = (int(x) for x in args.shard.split("/"))
    tasks = tasks[i::n]
    if only:
        tasks = [t for t in tasks if t[0] in only]
    Xq, Wq = quad()
    for cid, vname, budget in tasks:
        cpath = out / "candidates" / f"{cid}__{vname}.json"
        spath = out / "snapshots" / f"{cid}__{vname}.pt"
        if cpath.exists() and spath.exists():
            continue
        c = configs[cid]
        problem = Helmholtz2D({"k": c["k"]})
        seed = derive_seed(c["seed"], "helmholtz", vname)
        train_cfg = json.loads(json.dumps(cfg["train"]))
        train_cfg = deep_update(train_cfg, {"model": {"fourier": {"n_features": 64, "sigma": args.sigma}}})
        train_cfg = deep_update(train_cfg, VARIANTS[vname][0])
        t0 = time.time(); tr = Trainer(problem, train_cfg, seed); tr.train(budget); wall = time.time() - t0
        torch.save(tr.snapshot(), spath)
        X = Xq.to(tr.device); W = Wq.to(tr.device)
        v = torch.tensor(eval_model(tr.model, X), dtype=tr.dtype, device=tr.device)
        u = problem.exact_solution(X)
        err = float(torch.sqrt(((W * (v - u) ** 2).sum()).clamp_min(0)))
        unorm = float(torch.sqrt((W * u * u).sum()))
        gen = torch.Generator().manual_seed(seed)
        batch = {"interior": problem.sample_interior(4096, gen, tr.dtype, tr.device),
                 "boundary": problem.sample_boundary(1024, gen, tr.dtype, tr.device),
                 "periodic": None, "initial": None}
        terms, _ = problem.loss_terms(tr.model, batch)
        rec = {"name": f"{cid}__{vname}", "config_id": cid, "variant": vname, "params": {"k": c["k"]},
               "overrides": VARIANTS[vname][0], "budget_cu": budget, "seed": seed,
               "trained_cu": tr.cu, "steps": tr.step_count, "wall_s": wall,
               "true_err_abs": err, "true_err_rel": err / unorm,
               "probe_terms": {k: float(v.detach()) for k, v in terms.items()}}
        cpath.write_text(json.dumps(rec, indent=1))
        print(f"{cid} {vname}: rel={err/unorm:.3e} t={wall:.0f}s", flush=True)

if __name__ == "__main__":
    main()
