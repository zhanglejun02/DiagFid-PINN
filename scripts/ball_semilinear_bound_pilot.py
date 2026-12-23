"""Split-sample MC certified bound for high-dimensional ball Poisson candidates."""
from __future__ import annotations
import argparse, glob, json, math, os
from pathlib import Path
import numpy as np, torch

from diagfid.experiments.config import load_config
from diagfid.pdes.ballnd import BallPoisson
from diagfid.pdes.ball_semilinear import BallSemilinear
from diagfid.pinn.trainer import Trainer


def make_samples(problem, n_int, n_b, seed, device, dtype):
    gen = torch.Generator().manual_seed(seed)
    return (problem.sample_interior(n_int, gen, dtype, device),
            problem.sample_boundary(n_b, gen, dtype, device))


def residual_of(problem, model, X, chunk=8192):
    outs = []
    for i in range(0, X.shape[0], chunk):
        r, _ = problem.residual_and_value(model, X[i:i + chunk], create_graph=False)
        outs.append(r.detach())
    return torch.cat(outs)


def basis_values(problem, X, r, e_bc, Xb, omega, phase, lam, v=None, gamma=0.0):
    """Return d and the Gram-projected Tikh bound for test functions z=eta*sin(omega.x+phase)."""
    d = problem.d
    eta = 1.0 - (X ** 2).sum(1)
    eta_b = 1.0 - (Xb ** 2).sum(1)
    proj = X @ omega.T                       # N x M
    psi = torch.sin(proj + phase[None, :])
    cos = torch.cos(proj + phase[None, :])
    w2 = (omega ** 2).sum(1)[None, :]
    Lz = 2.0 * d * psi + 4.0 * proj * cos + eta[:, None] * w2 * psi
    z = eta[:, None] * psi
    if gamma:
        Lz = Lz + 3.0 * gamma * v[:, None] ** 2 * z
    psi_b = torch.sin(Xb @ omega.T + phase[None, :])
    N = (z * r[:, None]).mean(0) + (2.0 * d) * (psi_b * e_bc[:, None]).mean(0)
    D2 = (Lz * Lz).mean(0)
    den = torch.sqrt(D2.clamp_min(1e-300))
    dvec = N / den
    q = Lz / den[None, :]
    G = (q.T @ q) / X.shape[0]
    vals, vecs = torch.linalg.eigh(G)
    c = vecs.T @ dvec
    E2 = (c * c / (vals.clamp_min(0) + lam)).sum()
    return E2, dvec, G


def single_stats(problem, X, r, e_bc, Xb, omega, phase, v=None, gamma=0.0):
    d = problem.d
    eta = 1.0 - (X ** 2).sum(1)
    proj = X @ omega.T
    psi = torch.sin(proj + phase[None, :])
    cos = torch.cos(proj + phase[None, :])
    w2 = (omega ** 2).sum(1)[None, :]
    Lz = 2.0 * d * psi + 4.0 * proj * cos + eta[:, None] * w2 * psi
    z = eta[:, None] * psi
    if gamma:
        Lz = Lz + 3.0 * gamma * v[:, None] ** 2 * z
    psi_b = torch.sin(Xb @ omega.T + phase[None, :])
    A = z * r[:, None]
    B = (2.0 * d) * psi_b * e_bc[:, None]
    N = A.mean(0) + B.mean(0)
    SE_N = torch.sqrt(A.var(0, unbiased=True) / X.shape[0]
                      + B.var(0, unbiased=True) / Xb.shape[0])
    L2 = Lz * Lz
    D2 = L2.mean(0)
    SE_D2 = L2.var(0, unbiased=True).sqrt() / math.sqrt(X.shape[0])
    return N, SE_N, D2, SE_D2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--ball-configs", default="/data/zhanglejun/ball_pilot/configs.json")
    ap.add_argument("--snapshots", default="/data/zhanglejun/ball_pilot/snapshots")
    ap.add_argument("--candidates", default="/data/zhanglejun/ball_pilot/candidates")
    ap.add_argument("--out", default="/data/zhanglejun/ball_bound")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n1", type=int, default=16384)
    ap.add_argument("--n2", type=int, default=65536)
    ap.add_argument("--n2-bd", type=int, default=None)
    ap.add_argument("--m-fixed", type=int, default=32)
    ap.add_argument("--m-learn", type=int, default=16)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=1e-8)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    files = sorted(glob.glob(os.path.join(args.snapshots, "*.pt")))
    i, n = (int(x) for x in args.shard.split("/")); files = files[i::n]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for path in files:
        name = os.path.basename(path)[:-3]; cid = name.split("__")[0]
        cfg_rec = json.load(open(os.path.join(args.candidates, name + ".json")))
        params = cfg_rec["params"]; gamma = float(params["gamma"])
        problem = BallSemilinear(params)
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(problem, snap, args.device)
        d = int(params["d"]); seed = int(cfg_rec["seed"])
        X1, Xb1 = make_samples(problem, args.n1, args.n1, seed + 11, tr.device, tr.dtype)
        n2bd = args.n2_bd if args.n2_bd else args.n2
        X2, Xb2 = make_samples(problem, args.n2, n2bd, seed + 22, tr.device, tr.dtype)
        r1 = residual_of(problem, tr.model, X1); r2 = residual_of(problem, tr.model, X2)
        with torch.no_grad():
            v1 = tr.model(X1).reshape(-1); v2 = tr.model(X2).reshape(-1)
            e1 = tr.model(Xb1).reshape(-1); e2 = tr.model(Xb2).reshape(-1)
        # fixed random Fourier basis
        rng = np.random.default_rng(20261223 + d)
        om0 = torch.tensor(rng.normal(0, 1.0 / math.sqrt(d), (args.m_fixed, d)),
                           dtype=tr.dtype, device=tr.device)
        ph0 = torch.tensor(rng.uniform(0, 2 * math.pi, args.m_fixed), dtype=tr.dtype,
                           device=tr.device)
        with torch.no_grad():
            Ef2, _, _ = basis_values(problem, X2, r2, e2, Xb2, om0, ph0, args.lam, v2, gamma)
        # learned test functions: optimize frequencies/phases on S1
        om = torch.tensor(rng.normal(0, 1.0 / math.sqrt(d), (args.m_learn, d)),
                          dtype=tr.dtype, device=tr.device).requires_grad_(True)
        ph = torch.tensor(rng.uniform(0, 2 * math.pi, args.m_learn), dtype=tr.dtype,
                          device=tr.device).requires_grad_(True)
        opt = torch.optim.Adam([om, ph], lr=args.lr)
        for step in range(args.steps):
            opt.zero_grad()
            E2, _, _ = basis_values(problem, X1, r1, e1, Xb1, om, ph, args.lam, v1, gamma)
            (-E2).backward()
            opt.step()
        with torch.no_grad():
            El2, _, _ = basis_values(problem, X2, r2, e2, Xb2, om, ph, args.lam, v2, gamma)
            # single-test 95% lower bounds: select one test function on S1, evaluate on S2
            N1, SN1, D21, SD21 = single_stats(problem, X1, r1, e1, Xb1, om, ph, v1, gamma)
            idx_l = int(torch.argmax(N1.abs() / torch.sqrt(D21.clamp_min(1e-30))))
            N2, SN2, D22, SD22 = single_stats(problem, X2, r2, e2, Xb2, om, ph, v2, gamma)
            mc95_l = float(torch.clamp(N2[idx_l].abs() - 1.96 * SN2[idx_l], min=0.0)
                           / torch.sqrt(D22[idx_l] + 1.96 * SD22[idx_l]))
            Nf1, SNf1, D22f, SD22f = single_stats(problem, X1, r1, e1, Xb1, om0, ph0, v1, gamma)
            idx_f = int(torch.argmax(Nf1.abs() / torch.sqrt(D22f.clamp_min(1e-30))))
            Nf2, SNf2, D2f2, SD2f2 = single_stats(problem, X2, r2, e2, Xb2, om0, ph0, v2, gamma)
            mc95_f = float(torch.clamp(Nf2[idx_f].abs() - 1.96 * SNf2[idx_f], min=0.0)
                           / torch.sqrt(D2f2[idx_f] + 1.96 * SD2f2[idx_f]))
        out = {"name": name, "config_id": cid, "variant": cfg_rec["variant"], "d": d, "gamma": gamma,
               "mc95_learned": mc95_l, "mc95_fixed": mc95_f,
               "true_err_rms": cfg_rec["true_err_rms"], "true_err_rel": cfg_rec["true_err_rel"],
               "residual": cfg_rec["probe_terms"].get("res"),
               "fixed_E": float(torch.sqrt(Ef2.clamp_min(0))),
               "learned_E": float(torch.sqrt(El2.clamp_min(0))),
               "m_fixed": args.m_fixed, "m_learn": args.m_learn,
               "n1": args.n1, "n2": args.n2, "n2_bd": n2bd}
        out["fixed_eta"] = out["fixed_E"] / out["true_err_rms"]
        out["learned_eta"] = out["learned_E"] / out["true_err_rms"]
        json.dump(out, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
        print(name, "fixed_eta=%.3f learned_eta=%.3f rel=%.3e" % (
            out["fixed_eta"], out["learned_eta"], out["true_err_rel"]), flush=True)


if __name__ == "__main__":
    main()
