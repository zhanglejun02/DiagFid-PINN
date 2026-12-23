"""FD-adjoint vs continuous-adjoint on Poisson snapshots (envelope test functions).

For each snapshot and each grid size N we record
  * the continuous projection d_cont = <q_z, e> (from the certified interpreter),
  * the discrete components: d_h/N = (z^T r)/(N ||A_h z||) = (a + s b)/N for an error
    v_s - u* = s*(v - u*), where a comes from the discrete truncation of u* and b from e.
This lets the analysis show the h^2/eps floor for scaled errors without retraining.
"""
from __future__ import annotations
import argparse, glob, json, math, os
import numpy as np, torch
import scipy.sparse as sp

from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import cell_grid, cost_model
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.diagnostics.dsl import Measurement, Program
from diagfid.pdes import make_problem, poisson2d
from diagfid.pinn.trainer import Trainer

def eval_model(model, xs, ys, dtype):
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")
    P = torch.tensor(np.stack([X.reshape(-1), Y.reshape(-1)], axis=1), dtype=dtype, device=dev)
    with torch.no_grad():
        return model(P).reshape(-1).cpu().numpy(), X, Y

def operator(N):
    h = 1.0 / (N + 1)
    T = sp.diags([-np.ones(N - 1), 2 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1]) / h**2
    I = sp.identity(N, format="csr")
    return (sp.kron(T, I) + sp.kron(I, T)).tocsr(), h

def interior_terms(N, params, vfun):
    h = 1.0 / (N + 1)
    A, _ = operator(N)
    xs = np.arange(1, N + 1) * h
    vh, X, Y = vfun(xs, xs)
    P = torch.tensor(np.stack([X.reshape(-1), Y.reshape(-1)], axis=1), dtype=torch.float64)
    ustar = poisson2d.manufactured_solution(params, P).numpy()
    f = poisson2d.manufactured_source(params, P).numpy()
    xb = np.concatenate([[0.0], xs, [1.0]])
    Xb, Yb = np.meshgrid(xb, xb, indexing="ij")
    Pb = torch.tensor(np.stack([Xb.reshape(-1), Yb.reshape(-1)], axis=1), dtype=torch.float64)
    G = poisson2d.manufactured_solution(params, Pb).numpy().reshape(N + 2, N + 2)
    G[1:-1, 1:-1] = 0.0
    bc = (G[:-2, 1:-1] + G[2:, 1:-1] + G[1:-1, :-2] + G[1:-1, 2:]) / h**2
    b = f + bc.reshape(-1)
    e0 = vh - ustar
    const = A @ ustar - b
    return A, const, A @ e0, X, Y, e0, ustar

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config_lvl4.json")
    ap.add_argument("--plan", default="/data/zhanglejun/pilot_data/plan.json")
    ap.add_argument("--snapshots", default="/data/zhanglejun/selector_pilot/snapshots")
    ap.add_argument("--out", default="/data/zhanglejun/fd_adjoint")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ns", default="32,64,128,256")
    ap.add_argument("--modes", default="1,1;2,2;4,3")
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    plan = json.load(open(args.plan)); by = {c["config_id"]: c for c in plan["configs"]}
    Ns = [int(x) for x in args.ns.split(",")]
    modes = [tuple(int(t) for t in m.split(",")) for m in args.modes.split(";")]
    files = sorted(f for f in glob.glob(os.path.join(args.snapshots, "*.pt"))
                   if os.path.basename(f).startswith("poisson2d-"))
    i, n = (int(x) for x in args.shard.split("/")); files = files[i::n]
    os.makedirs(args.out, exist_ok=True)
    print("shard", args.shard, len(files), flush=True)
    for path in files:
        name = os.path.basename(path)[:-3]; cid = name.split("__")[0]; c = by[cid]
        pb = make_problem(c["family"], c["params"])
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(pb, snap, args.device)
        cache = FieldCache(pb, tr.model, cell_grid(cfg, pb.domain), tr.dtype, tr.device)
        interp = Interpreter(cache, cost_model(cfg), cfg["diagnostics"]["scan_level"],
                             certified=True, level_floor=4)
        prog = Program("fdtest", [Measurement(f"m{k}{l}", {"op": "mul", "args": [
            {"op": "mode", "dim": "x", "k": k}, {"op": "mode", "dim": "y", "k": l}]},
            "phys", 4) for k, l in modes])
        res = interp.run(prog)
        vn = cache.scan(cfg["diagnostics"]["scan_level"])["v_norm"]
        dcont = {f"{k},{l}": res.measurements[f"m{k}{l}"].value * vn for k, l in modes}
        # fine L2 norms of e0 and u*
        xf = np.linspace(0, 1, 401); Xf, Yf = np.meshgrid(xf, xf, indexing="ij")
        vf, _, _ = eval_model(tr.model, xf, xf, tr.dtype)
        P = torch.tensor(np.stack([Xf.reshape(-1), Yf.reshape(-1)], axis=1), dtype=torch.float64)
        uf = poisson2d.manufactured_solution(c["params"], P).numpy()
        ww = np.ones_like(xf); ww[0] = ww[-1] = 0.5
        W = np.multiply.outer(ww * np.gradient(xf), ww * np.gradient(xf)).reshape(-1)
        e0f = vf - uf
        l2e = float(np.sqrt(np.sum(W * e0f ** 2))); l2u = float(np.sqrt(np.sum(W * uf ** 2)))
        def vfun(xs, ys):
            out, X, Y = eval_model(tr.model, xs, ys, tr.dtype)
            return out, X, Y
        rec = {"name": name, "config_id": cid, "v_norm": vn, "rel_err": l2e / l2u,
               "abs_err": l2e, "d_cont": dcont, "terms": {}}
        for N in Ns:
            A, const, Ae0, X, Y, e0, ustar = interior_terms(N, c["params"], vfun)
            for (k, l) in modes:
                env = 4 * X * (1 - X) * 4 * Y * (1 - Y)
                z = (env * np.sin(k * math.pi * X) * np.sin(l * math.pi * Y)).reshape(-1)
                Az = A.T @ z; nrm = float(np.linalg.norm(Az))
                rec["terms"][f"{N}:{k},{l}"] = {
                    "const": float(z @ const / nrm / N),
                    "slope": float(z @ Ae0 / nrm / N),
                }
        json.dump(rec, open(os.path.join(args.out, f"{name}.json"), "w"), indent=1)
        print(name, "rel_err %.3e" % (l2e / l2u), flush=True)

if __name__ == "__main__":
    main()
