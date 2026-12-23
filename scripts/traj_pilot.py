"""Full training trajectories with checkpoints for early stopping / large-error analysis."""
from __future__ import annotations
import argparse, glob, json, math, os, time
from pathlib import Path
import numpy as np, torch

from diagfid.experiments.config import load_config
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.utils.seeding import derive_seed


def pick_configs(plan):
    by = {}
    for c in plan["configs"]:
        by.setdefault(c["family"], []).append(c)
    out = []
    for fam in ("poisson2d", "heat2d", "burgers1d", "allen_cahn1d", "wave1d"):
        cs = sorted(by[fam], key=lambda c: c["config_id"])
        if fam == "wave1d":
            cs = [c for c in cs if c["config_id"].startswith("wave1d-hid-")]
        out += cs[:3]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--plan", default="/data/zhanglejun/pilot_data/plan.json")
    ap.add_argument("--out", default="/data/zhanglejun/traj_pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--total-cu", type=float, default=20000.0)
    ap.add_argument("--every", type=float, default=500.0)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    plan = json.load(open(args.plan))
    configs = pick_configs(plan)
    i, n = (int(x) for x in args.shard.split("/")); configs = configs[i::n]
    out = Path(args.out); (out / "snapshots").mkdir(parents=True, exist_ok=True)
    (out / "trajectories").mkdir(parents=True, exist_ok=True)
    for c in configs:
        cid = c["config_id"]
        cpath = out / "trajectories" / f"{cid}.json"
        if cpath.exists():
            continue
        problem = make_problem(c["family"], c["params"])
        seed = int(c["seeds"][0])
        gen = torch.Generator().manual_seed(derive_seed(seed, "traj-probe"))
        dtype = getattr(torch, cfg["train"].get("dtype", "float64"))
        batch = {"interior": problem.sample_interior(4096, gen, dtype, args.device),
                 "boundary": problem.sample_boundary(1024, gen, dtype, args.device),
                 "periodic": problem.sample_periodic(512, gen, dtype, args.device),
                 "initial": problem.sample_initial(1024, gen, dtype, args.device)}
        tr = Trainer(problem, cfg["train"], seed)
        records = []
        cps = list(np.arange(args.every, args.total_cu + 1e-9, args.every))
        def cb(t, consumed):
            name = f"{cid}__cu{int(round(consumed)):05d}"
            torch.save(t.snapshot(), out / "snapshots" / f"{name}.pt")
            terms, _ = t.problem.loss_terms(t.model, batch)
            records.append({"cu": float(consumed), "wall": float(t.wall), "steps": t.step_count,
                            "terms": {k: float(v.detach()) for k, v in terms.items()}})
        t0 = time.time()
        tr.train(args.total_cu, checkpoints=cps, on_checkpoint=cb)
        res = {"config_id": cid, "family": c["family"], "params": c["params"], "seed": seed,
               "records": records, "wall"
               : time.time() - t0, "final_cu": tr.cu}
        cpath.write_text(json.dumps(res, indent=1))
        print(cid, "done", len(records), "ckpts", flush=True)


if __name__ == "__main__":
    main()
