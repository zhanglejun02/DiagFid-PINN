"""Controlled nonlinear epsilon sweep for Burgers / Allen-Cahn manufactured problems."""
from __future__ import annotations
import argparse, json, math
import numpy as np, torch
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import CostModel, Interpreter
from diagfid.diagnostics.quadrature import CellGrid
from diagfid.diagnostics.verification import ManufacturedProblem, identity_errors
from diagfid.pdes import make_problem
from diagfid.experiments.config import load_config
from complete_basis_pilot import basis_program  # type: ignore

torch.set_default_dtype(torch.float64)

def gauss_domain(domain):
    n = 64
    x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2
    axes, wts = [], []
    for d in range(domain.dim):
        lo, hi = domain.lo[d], domain.hi[d]
        axes.append(lo + (hi - lo) * x)
        wts.append(w * (hi - lo))
    mesh = np.meshgrid(*axes, indexing="ij")
    X = torch.tensor(np.stack([m.reshape(-1) for m in mesh], 1))
    wm = np.meshgrid(*wts, indexing="ij")
    W = torch.tensor(np.prod(np.stack([m.reshape(-1) for m in wm], 1), 1))
    return X, W

def tikh(G, d, lam=1e-8):
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T)); vals = np.maximum(vals, 0)
    c = vecs.T @ d
    return math.sqrt(float(np.sum(c * c / (vals + lam))))

def make_cases():
    burgers = dict(nu=0.05, T=0.5)
    ac = dict(D=1e-3, gamma=3.0, T=0.5, ic_shape="cos", scale=0.8)
    def u_b(X):
        x, t = X[:, 0], X[:, 1]
        return 0.5 * torch.cos(math.pi * x + 0.3) * torch.cos(0.4 * t + 1.0) + 0.15 * torch.sin(2 * math.pi * x)
    def phi_b(X):
        x, t = X[:, 0], X[:, 1]
        return 0.8 * torch.sin(math.pi * x + 0.4) * torch.sin(0.6 * t + 0.2) + 0.3 * torch.cos(2 * math.pi * x) * (0.5 + 0.5 * t)
    def u_a(X):
        x, t = X[:, 0], X[:, 1]
        return 0.4 * torch.cos(math.pi * x + 0.2) * (1.0 + 0.2 * t) + 0.1 * torch.sin(2 * math.pi * x)
    def phi_a(X):
        x, t = X[:, 0], X[:, 1]
        return 0.7 * torch.sin(math.pi * x + 0.4) * torch.sin(0.6 * t + 0.2) + 0.25 * torch.cos(2 * math.pi * x) * (0.5 + 0.5 * t)
    return [("burgers1d", burgers, u_b, phi_b), ("allen_cahn1d", ac, u_a, phi_a)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../jumpserver/pilotdata/config.json")
    ap.add_argument("--out", default="../jumpserver/nonlinear_epsilon.json")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--kmax", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    eps_list = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    out = []
    for fam, params, um, phi in make_cases():
        base = make_problem(fam, params)
        pb = ManufacturedProblem(base, um)
        Xq, Wq = gauss_domain(pb.domain)
        true_phi = float(torch.sqrt((Wq * phi(Xq).detach() ** 2).sum()))
        print(f"=== {fam} ||phi||={true_phi:.4e}", flush=True)
        # use four checks from the complete K=2 basis for the remainder
        ms = basis_program(pb, 2).measurements[:4]
        for eps in eps_list:
            def v(X, eps=eps):
                return um(X) + eps * phi(X)
            def err(X, eps=eps):
                return eps * phi(X)
            rows = identity_errors(pb, v, err, ms, level=args.level, certified=True)
            # full Gram bound for comparison
            cache = FieldCache(pb, v, CellGrid(pb.domain))
            interp = Interpreter(cache, CostModel(batch_points=1024), cfg["diagnostics"]["scan_level"],
                                 certified=True, level_floor=args.level)
            prog = basis_program(pb, args.kmax)
            res = interp.run(prog)
            b = interp.certified_bound(prog, level=args.level, res=res)
            E = tikh(np.asarray(b["G"], float), np.asarray(b["d"], float)) * abs(float(b["v_norm"]))
            true_err = eps * true_phi
            rec = {"family": fam, "eps": eps, "true_err": true_err, "E": E, "eta": E / true_err if true_err else None,
                   "checks": [{"id": r["id"], "est": r["estimate"], "truth": r["truth"],
                               "abs_diff": abs(r["estimate"] - r["truth"]),
                               "rel_diff": r["rel_err"]} for r in rows]}
            out.append(rec)
            print(f"  eps={eps:.0e} true={true_err:.3e} E={E:.3e} eta={E/true_err:.3f} "
                  f"rel_diff0={rows[0]['rel_err']:.2e}", flush=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)

if __name__ == "__main__":
    main()
