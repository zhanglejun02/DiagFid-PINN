"""Vector continuous-adjoint Gram bound for steady Navier-Stokes (Kovasznay)."""
from __future__ import annotations
import argparse, glob, json, math, os
from pathlib import Path
import numpy as np, torch
from diagfid.experiments.config import load_config
from diagfid.pdes.navier_stokes2d import NavierStokes2D
from diagfid.pinn.trainer import Trainer
from diagfid.utils.autodiff import partials

torch.set_default_dtype(torch.float64)

def gauss_box(problem, n):
    x0, x1 = float(problem.domain.lo[0]), float(problem.domain.hi[0])
    y0, y1 = float(problem.domain.lo[1]), float(problem.domain.hi[1])
    s, w = np.polynomial.legendre.leggauss(n); s = (s + 1) / 2; w = w / 2
    xs = x0 + (x1 - x0) * s; wx = (x1 - x0) * w
    ys = y0 + (y1 - y0) * s; wy = (y1 - y0) * w
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    W = np.outer(wx, wy).ravel()
    return torch.tensor(np.stack([X.ravel(), Y.ravel()], 1)), torch.tensor(W)

def edges(problem, n):
    x0, x1 = float(problem.domain.lo[0]), float(problem.domain.hi[0])
    y0, y1 = float(problem.domain.lo[1]), float(problem.domain.hi[1])
    s, w = np.polynomial.legendre.leggauss(n); s = (s + 1) / 2; w = w / 2
    out = []
    for xval, nx in ((x0, -1.0), (x1, 1.0)):
        ys = y0 + (y1 - y0) * s
        X = torch.tensor(np.stack([np.full_like(ys, xval), ys], 1))
        W = torch.tensor((y1 - y0) * w)
        out.append((X, W, (nx, 0.0)))
    for yval, ny in ((y0, -1.0), (y1, 1.0)):
        xs = x0 + (x1 - x0) * s
        X = torch.tensor(np.stack([xs, np.full_like(xs, yval)], 1))
        W = torch.tensor((x1 - x0) * w)
        out.append((X, W, (0.0, ny)))
    return out

def scalar_factors(K):
    fs = [(0.0, "const")]
    for k in range(1, K + 1):
        fs += [(float(k), "sin"), (float(k), "cos")]
    return fs

def make_z(problem, fx, fy):
    x0, x1 = float(problem.domain.lo[0]), float(problem.domain.hi[0])
    y0, y1 = float(problem.domain.lo[1]), float(problem.domain.hi[1])
    def factor(X, lo, hi, spec, dim):
        k, typ = spec
        if typ == "const":
            return torch.ones(X.shape[0], dtype=X.dtype, device=X.device)
        xi = (X[:, dim] - lo) / (hi - lo)
        arg = k * math.pi * xi
        return torch.sin(arg) if typ == "sin" else torch.cos(arg)
    def z(X):
        x0v, x1v = x0, x1; y0v, y1v = y0, y1
        xi = (X[:, 0] - x0v) / (x1v - x0v); yi = (X[:, 1] - y0v) / (y1v - y0v)
        env = 16.0 * xi * (1.0 - xi) * yi * (1.0 - yi)
        fx_v = factor(X, x0v, x1v, fx, 0)
        fy_v = factor(X, y0v, y1v, fy, 1)
        return env * fx_v * fy_v
    return z

def tikh(G, d, lam=1e-8):
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T)); vals = np.maximum(vals, 0.0)
    c = vecs.T @ d
    return math.sqrt(float(np.sum(c * c / (vals + lam))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--snapshots", default="/data/zhanglejun/ns_pilot/snapshots")
    ap.add_argument("--candidates", default="/data/zhanglejun/ns_pilot/candidates")
    ap.add_argument("--out", default="/data/zhanglejun/ns_bound")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--nq", type=int, default=64)
    ap.add_argument("--lam", type=float, default=1e-8)
    ap.add_argument("--synthetic-eps", type=float, default=0.0)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    Path(args.out).mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.snapshots, "*.pt")))
    _i, _n = (int(x) for x in args.shard.split("/")); files = files[_i::_n]
    # synthetic mode: optional single exact+eps field for identity check (no snapshot needed)
    for path in files:
        name = os.path.basename(path)[:-3]
        crec = json.load(open(os.path.join(args.candidates, name + ".json")))
        problem = NavierStokes2D({"Re": crec["params"]["Re"]})
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(problem, snap, args.device)
        X, W = gauss_box(problem, args.nq); X = X.to(tr.device); W = W.to(tr.device)
        Xg = X.detach().clone().requires_grad_(True)
        du, dv, dp = problem._parts(tr.model, Xg, create_graph=False)
        u, v = du["u"].detach(), dv["u"].detach()
        ux, uy, uxx, uyy = du["u_x"].detach(), du["u_y"].detach(), du["u_xx"].detach(), du["u_yy"].detach()
        vx, vy, vxx, vyy = dv["u_x"].detach(), dv["u_y"].detach(), dv["u_xx"].detach(), dv["u_yy"].detach()
        px, py = dp["u_x"].detach(), dp["u_y"].detach()
        nu = problem.nu
        r1 = u * ux + v * uy + px - nu * (uxx + uyy)
        r2 = u * vx + v * vy + py - nu * (vxx + vyy)
        r3 = ux + vy
        # exact error and boundary errors
        with torch.no_grad():
            Vb = tr.model(torch.cat([e[0].to(tr.device) for e in edges(problem, 32)], 0))
            exactb = problem.exact_fields(torch.cat([e[0].to(tr.device) for e in edges(problem, 32)], 0))
        # true error (gauge-corrected pressure)
        with torch.no_grad():
            V = tr.model(X)
            U = problem.exact_fields(X)
            eu = V[:, 0] - U[:, 0]; ev = V[:, 1] - U[:, 1]
            ep = V[:, 2] - U[:, 2]; ep = ep - (W * ep).sum() / W.sum()
            true_err = float(torch.sqrt((W * (eu * eu + ev * ev + ep * ep)).sum()))
        # scalar basis and derivatives
        fs = scalar_factors(args.K)
        tests = [(fx, fy) for fx in fs for fy in fs]
        Nq = X.shape[0]
        zs, zxs, zys, zxxs, zyys = [], [], [], [], []
        for fx, fy in tests:
            zfn = make_z(problem, fx, fy)
            d = partials(zfn, X, problem.domain.names, {"u_x", "u_y", "u_xx", "u_yy"}, create_graph=False)
            zs.append(d["u"]); zxs.append(d["u_x"]); zys.append(d["u_y"])
            zxxs.append(d["u_xx"]); zyys.append(d["u_yy"])
        # boundary normal derivatives per scalar test, per edge
        b_edges = edges(problem, args.nq)
        b_z = [[None] * len(b_edges) for _ in tests]
        b_dn = [[None] * len(b_edges) for _ in tests]
        b_eu = []; b_ev = []
        for (Xb, wb, (nx, ny)) in b_edges:
            Xb = Xb.to(tr.device); wb = wb.to(tr.device)
            with torch.no_grad():
                Vb = tr.model(Xb); Eb = problem.exact_fields(Xb)
            b_eu.append((Vb[:, 0] - Eb[:, 0]).detach()); b_ev.append((Vb[:, 1] - Eb[:, 1]).detach())
            for ai, (fx, fy) in enumerate(tests):
                zfn = make_z(problem, fx, fy)
                d = partials(zfn, Xb, problem.domain.names, {"u_x", "u_y"}, create_graph=False)
                b_z[ai][len(b_eu) - 1] = d["u"]
                b_dn[ai][len(b_eu) - 1] = nx * d["u_x"] + ny * d["u_y"]
        # build component tests and q/d
        Ms = []
        qs = []
        ds = []
        nb = len(b_edges)
        for ai, (fx, fy) in enumerate(tests):
            z = zs[ai]; zx = zxs[ai]; zy = zys[ai]; zxx = zxxs[ai]; zyy = zyys[ai]
            dz = zxx + zyy
            # component u: z1=z, z2=z3=0
            qu = -nu * dz - u * zx - v * zy - vy * z
            qv = uy * z
            qp = -zx
            q = torch.stack([qu, qv, qp], 0)
            den = float(torch.sqrt((W * (qu * qu + qv * qv + qp * qp)).sum()))
            N = float((W * z * r1).sum()) - nu * sum(
                float((b_edges[j][1].to(tr.device) * b_eu[j] * b_dn[ai][j]).sum()) for j in range(nb))
            qs.append(q / den); ds.append(N / den)
            # component v
            qu = vx * z; qv = -nu * dz - u * zx - v * zy - ux * z; qp = -zy
            q = torch.stack([qu, qv, qp], 0)
            den = float(torch.sqrt((W * (qu * qu + qv * qv + qp * qp)).sum()))
            N = float((W * z * r2).sum()) - nu * sum(
                float((b_edges[j][1].to(tr.device) * b_ev[j] * b_dn[ai][j]).sum()) for j in range(nb))
            qs.append(q / den); ds.append(N / den)
            # component p
            qu = -zx; qv = -zy; qp = torch.zeros_like(z)
            q = torch.stack([qu, qv, qp], 0)
            den = float(torch.sqrt((W * (qu * qu + qv * qv)).sum()))
            N = float((W * z * r3).sum())
            qs.append(q / den); ds.append(N / den)
        Q = torch.stack(qs, 0)  # M x 3 x Nq
        G = torch.einsum("mcn,n,kcn->mk", Q, W, Q)
        d = torch.tensor(ds, dtype=tr.dtype, device=tr.device)
        E = tikh(G.detach().cpu().numpy(), d.detach().cpu().numpy(), args.lam)
        rec = {"name": name, "config_id": crec["config_id"], "variant": crec["variant"],
               "Re": crec["Re"], "true_err_abs": true_err, "E": E, "eta": E / true_err,
               "residual": crec["probe_terms"].get("res"), "K": args.K, "nq": args.nq}
        json.dump(rec, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
        print(name, "eta=%.3f E=%.3e err=%.3e" % (rec["eta"], E, true_err), flush=True)

if __name__ == "__main__":
    main()
