"""Train 5D semilinear elliptic candidates (5 gamma configs x 8 variants)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch

from diagfid.experiments.config import load_config
from diagfid.pdes.ball_semilinear import BallSemilinear
from diagfid.pinn.trainer import Trainer
from diagfid.utils.io import deep_update
from diagfid.utils.seeding import derive_seed

VARIANTS = {
    "base": ({}, 3000), "short": ({}, 1000), "long": ({}, 6000),
    "adam": ({"optimizer": {"name": "adam", "lr": 1.0e-3}}, 2000),
    "mlp": ({"model": {"arch": "mlp"}}, 2000),
    "fixedw": ({"weighting": {"scheme": "fixed"}}, 2000),
    "r3": ({"sampler": {"scheme": "r3", "every": 100}}, 2000),
    "relobralo": ({"weighting": {"scheme": "relobralo"}}, 2000),
}
# Polynomial P for u* = (1-||x||^2) P, d=5; one P per configuration.
PS = [
    [[[0, 0, 0, 0, 0], 1.0]],
    [[[0, 0, 0, 0, 0], 1.0], [[1, 0, 0, 0, 0], 0.4]],
    [[[0, 0, 0, 0, 0], 1.0], [[0, 1, 0, 0, 0], 0.4], [[1, 0, 0, 0, 0], -0.3]],
    [[[0, 0, 0, 0, 0], 1.0], [[2, 0, 0, 0, 0], 0.3], [[0, 1, 1, 0, 0], 0.2]],
    [[[0, 0, 0, 0, 0], 1.0], [[1, 0, 0, 0, 0], 0.4], [[0, 0, 0, 1, 0], -0.3],
     [[0, 0, 1, 1, 0], 0.2]],
]

def eval_model(model, X):
    with torch.no_grad():
        return model(X).reshape(-1).cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--out", default="/data/zhanglejun/ball_semilinear")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cu-scale", type=float, default=1.0)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    out = Path(args.out); (out / "snapshots").mkdir(parents=True, exist_ok=True)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    configs = {}
    for i, gamma in enumerate((1.0, 2.0, 3.0, 4.0, 5.0)):
        configs[f"semilinear-dev-{i:02d}"] = {"d": 5, "terms": PS[i], "gamma": gamma,
                                               "seed": 9000 + i}
    tasks = [(cid, v, VARIANTS[v][1] * args.cu_scale) for cid in configs for v in VARIANTS]
    tasks = sorted(tasks, key=lambda t: (-t[2], t[0], t[1]))
    i, n = (int(x) for x in args.shard.split("/"))
    tasks = tasks[i::n]
    for cid, vname, budget in tasks:
        cpath = out / "candidates" / f"{cid}__{vname}.json"
        spath = out / "snapshots" / f"{cid}__{vname}.pt"
        if cpath.exists() and spath.exists():
            continue
        c = configs[cid]
        problem = BallSemilinear({"d": c["d"], "terms": c["terms"], "gamma": c["gamma"]})
        seed = derive_seed(c["seed"], "ball_semilinear", vname)
        train_cfg = json.loads(json.dumps(cfg["train"]))
        train_cfg = deep_update(train_cfg, {"model": {"fourier": {"n_features": 64, "sigma": 0.05}}})
        train_cfg = deep_update(train_cfg, VARIANTS[vname][0])
        t0 = time.time(); tr = Trainer(problem, train_cfg, seed); tr.train(budget); wall = time.time() - t0
        torch.save(tr.snapshot(), spath)
        gen = torch.Generator().manual_seed(777 + c["seed"] % 100000)
        X = problem.sample_interior(131072, gen, tr.dtype, tr.device)
        with torch.no_grad():
            v = tr.model(X).reshape(-1); u = problem.exact_solution(X)
        err = float(torch.sqrt(((v - u) ** 2).mean())); unorm = float(torch.sqrt((u ** 2).mean()))
        gen = torch.Generator().manual_seed(seed)
        batch = {"interior": problem.sample_interior(4096, gen, tr.dtype, tr.device),
                 "boundary": problem.sample_boundary(1024, gen, tr.dtype, tr.device),
                 "periodic": None, "initial": None}
        terms, _ = problem.loss_terms(tr.model, batch)
        rec = {"name": f"{cid}__{vname}", "config_id": cid, "variant": vname, "d": 5,
               "params": {"d": 5, "terms": c["terms"], "gamma": c["gamma"]},
               "overrides": VARIANTS[vname][0], "budget_cu": budget, "seed": seed,
               "trained_cu": tr.cu, "steps": tr.step_count, "wall_s": wall,
               "true_err_rms": err, "true_err_rel": err / unorm,
               "probe_terms": {k: float(v.detach()) for k, v in terms.items()}}
        cpath.write_text(json.dumps(rec, indent=1))
        print(f"{cid} {vname}: rel={err/unorm:.3e} t={wall:.0f}s", flush=True)

if __name__ == "__main__":
    main()
