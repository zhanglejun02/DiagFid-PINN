"""Train the disk-SDF candidate pool (5 configs x 8 variants) and save snapshots/true errors."""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np, torch

from diagfid.experiments.config import load_config
from diagfid.pdes.disk2d import DiskPoisson
from diagfid.pinn.trainer import Trainer
from diagfid.utils.io import deep_update
from diagfid.utils.seeding import derive_seed

CONFIGS = {
    "disk-dev-00": [(0, 0, 1.0)],
    "disk-dev-01": [(0, 0, 1.0), (1, 0, 0.6), (0, 1, -0.4)],
    "disk-dev-02": [(0, 0, 1.0), (2, 0, 0.5), (0, 2, -0.3), (1, 1, 0.4)],
    "disk-dev-03": [(0, 0, 0.8), (3, 0, 0.3), (0, 3, -0.25), (1, 2, 0.35)],
    "disk-dev-04": [(0, 0, 1.0), (1, 0, -0.5), (2, 1, 0.4), (0, 2, 0.3)],
}
VARIANTS = {
    "base": ({}, 3000), "short": ({}, 1000), "long": ({}, 6000),
    "adam": ({"optimizer": {"name": "adam", "lr": 1.0e-3}}, 2000),
    "mlp": ({"model": {"arch": "mlp"}}, 2000),
    "fixedw": ({"weighting": {"scheme": "fixed"}}, 2000),
    "r3": ({"sampler": {"scheme": "r3", "every": 100}}, 2000),
    "relobralo": ({"weighting": {"scheme": "relobralo"}}, 2000),
}


def eval_model(model, X):
    with torch.no_grad():
        return model(X).reshape(-1).cpu().numpy()


def polar_quadrature(nt=512, nr=128, dtype=torch.float64, device="cpu"):
    xr, wr = np.polynomial.legendre.leggauss(nr)
    r = (xr + 1) / 2; wr = wr / 2 * r
    th = np.arange(nt) * 2 * math.pi / nt
    R, T = np.meshgrid(r, th, indexing="ij")
    X = np.stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()], 1)
    W = (wr[:, None] * (2 * math.pi / nt) * np.ones((1, nt))).ravel()
    return (torch.tensor(X, dtype=dtype, device=device), torch.tensor(W, dtype=dtype, device=device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--out", default="/data/zhanglejun/disk_pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cu-scale", type=float, default=1.0)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    out = Path(args.out); (out / "snapshots").mkdir(parents=True, exist_ok=True)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    tasks = [(cid, v, VARIANTS[v][1] * args.cu_scale) for cid in CONFIGS for v in VARIANTS]
    tasks = sorted(tasks, key=lambda t: (-t[2], t[0], t[1]))
    i, n = (int(x) for x in args.shard.split("/"))
    tasks = tasks[i::n]
    for cid, vname, budget in tasks:
        cpath = out / "candidates" / f"{cid}__{vname}.json"
        spath = out / "snapshots" / f"{cid}__{vname}.pt"
        if cpath.exists() and spath.exists():
            continue
        params = {"terms": CONFIGS[cid]}
        problem = DiskPoisson(params)
        seed = derive_seed(cid, "disk", vname)
        train_cfg = deep_update(json.loads(json.dumps(cfg["train"])), VARIANTS[vname][0])
        t0 = time.time()
        tr = Trainer(problem, train_cfg, seed)
        tr.train(budget)
        wall = time.time() - t0
        torch.save(tr.snapshot(), spath)
        Xq, Wq = polar_quadrature(dtype=tr.dtype, device=tr.device)
        Xq = Xq.to(tr.device); Wq = Wq.to(tr.device)
        v = torch.tensor(eval_model(tr.model, Xq), dtype=tr.dtype, device=tr.device)
        u = problem.exact_solution(Xq)
        err = float(torch.sqrt(((Wq * (v - u) ** 2).sum()).clamp_min(0)))
        unorm = float(torch.sqrt((Wq * u * u).sum()))
        gen = torch.Generator().manual_seed(seed)
        batch = {"interior": problem.sample_interior(4096, gen, tr.dtype, tr.device),
                 "boundary": problem.sample_boundary(1024, gen, tr.dtype, tr.device),
                 "periodic": None, "initial": None}
        terms, _ = problem.loss_terms(tr.model, batch)
        rec = {"name": f"{cid}__{vname}", "config_id": cid, "variant": vname,
               "params": params, "overrides": VARIANTS[vname][0], "budget_cu": budget,
               "seed": seed, "trained_cu": tr.cu, "steps": tr.step_count, "wall_s": wall,
               "true_err_abs": err, "true_err_rel": err / unorm,
               "probe_terms": {k: float(v.detach()) for k, v in terms.items()}}
        cpath.write_text(json.dumps(rec, indent=1))
        print(f"{cid} {vname}: rel={err/unorm:.3e} t={wall:.0f}s", flush=True)


if __name__ == "__main__":
    main()
