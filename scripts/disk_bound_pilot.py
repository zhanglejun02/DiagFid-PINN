"""Certified weak-form lower bound on trained disk candidates (SDF envelope, polar quadrature)."""
from __future__ import annotations
import argparse, glob, json, math, os
from pathlib import Path
import numpy as np, torch

from diagfid.diagnostics.fields import FieldCache
from diagfid.experiments.config import load_config
from diagfid.pdes.disk2d import DiskPoisson
from diagfid.pinn.trainer import Trainer

def polar(nt=256, nr=128, dtype=torch.float64, device="cpu"):
    xr, wr = np.polynomial.legendre.leggauss(nr)
    r = (xr + 1) / 2; wr = wr / 2 * r
    th = np.arange(nt) * 2 * math.pi / nt
    R, T = np.meshgrid(r, th, indexing="ij")
    X = np.stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()], 1)
    W = (wr[:, None] * (2 * math.pi / nt) * np.ones((1, nt))).ravel()
    return (torch.tensor(X, dtype=dtype, device=device),
            torch.tensor(W, dtype=dtype, device=device),
            np.cos(th), np.sin(th), 2 * math.pi / nt)

def monomial_terms(maxdeg=5):
    return [(a, b) for a in range(maxdeg + 1) for b in range(maxdeg + 1 - a)]

def launch_basis(X, pairs, dtype):
    x, y = X[:, 0], X[:, 1]
    eta = 1 - x * x - y * y
    rows = []
    for a, b in pairs:
        psi = (x ** a) * (y ** b)
        psi_x = (a * x ** (a - 1) * y ** b) if a else torch.zeros_like(x)
        psi_y = (b * x ** a * y ** (b - 1)) if b else torch.zeros_like(x)
        lap_psi = torch.zeros_like(x)
        if a >= 2: lap_psi = lap_psi + a * (a - 1) * x ** (a - 2) * y ** b
        if b >= 2: lap_psi = lap_psi + b * (b - 1) * x ** a * y ** (b - 2)
        z = eta * psi
        Lz = 4 * psi + 4 * (x * psi_x + y * psi_y) - eta * lap_psi
        rows.append((psi, z, Lz))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--snapshots", default="/data/zhanglejun/disk_pilot/snapshots")
    ap.add_argument("--candidates", default="/data/zhanglejun/disk_pilot/candidates")
    ap.add_argument("--out", default="/data/zhanglejun/disk_block")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lam", type=float, default=1e-8)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    files = sorted(glob.glob(os.path.join(args.snapshots, "*.pt")))
    i, n = (int(x) for x in args.shard.split("/")); files = files[i::n]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    pairs = monomial_terms(5)
    for path in files:
        name = os.path.basename(path)[:-3]
        recp = os.path.join(args.candidates, name + ".json")
        if not os.path.exists(recp):
            print("missing candidate json", name, flush=True); continue
        crec = json.load(open(recp))
        params = crec["params"]
        problem = DiskPoisson(params)
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(problem, snap, args.device)
        X, W, cth, sth, wt = polar(dtype=tr.dtype, device=tr.device)
        Xb = torch.stack([torch.tensor(cth, dtype=tr.dtype, device=tr.device),
                          torch.tensor(sth, dtype=tr.dtype, device=tr.device)], 1)
        with torch.no_grad():
            vb = tr.model(Xb).reshape(-1)
        r, _ = problem.residual_and_value(tr.model, X, create_graph=False)
        r = r.detach()
        rows = launch_basis(X, pairs, tr.dtype)
        qs, ds, dens = [], [], []
        ct = torch.tensor(cth, dtype=tr.dtype, device=tr.device)
        st = torch.tensor(sth, dtype=tr.dtype, device=tr.device)
        for (a, b), (psi, z, Lz) in zip(pairs, rows):
            den = float(torch.sqrt((W * Lz * Lz).sum()))
            psi_b = (ct ** a) * (st ** b)
            num = float((W * z * r).sum()) + 2.0 * float((psi_b * vb).sum()) * wt
            qs.append(Lz / max(den, 1e-30)); dens.append(den); ds.append(num / max(den, 1e-30))
            del psi, z, Lz
        Q = torch.stack(qs, 1)
        G = (Q * W[:, None]).T @ Q
        d = torch.tensor(ds, dtype=tr.dtype, device=tr.device)
        lam = args.lam
        vals, vecs = torch.linalg.eigh(G)
        vals = vals.clamp_min(0)
        c = vecs.T @ d
        E2 = (c * c / (vals + lam)).sum()
        E = float(torch.sqrt(E2.clamp_min(0)))
        eta = E / crec["true_err_abs"]
        out = {"name": name, "config_id": crec["config_id"], "variant": crec["variant"],
               "true_err_abs": crec["true_err_abs"], "true_err_rel": crec["true_err_rel"],
               "E": E, "eta": eta, "lam": lam, "n_tests": len(pairs),
               "residual": crec["probe_terms"].get("res"),
               "quadrature": {"nr": 128, "nt": 256}}
        json.dump(out, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
        np.savez_compressed(os.path.join(args.out, name + ".npz"), G=G.detach().cpu().numpy(),
                            d=d.detach().cpu().numpy(), v_norm=float(torch.tensor(0.0)))
        print(name, "eta=%.3f E=%.3e err=%.3e" % (eta, E, crec["true_err_abs"]), flush=True)

if __name__ == "__main__":
    main()
