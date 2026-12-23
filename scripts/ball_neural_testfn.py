"""Learn a lightweight 2-hidden-layer tanh MLP test function on S1 and certify on S2."""
from __future__ import annotations
import argparse, json, math, os, glob
from pathlib import Path
import numpy as np, torch
import torch.nn as nn
from diagfid.experiments.config import load_config
from diagfid.pdes.ballnd import BallPoisson
from diagfid.pinn.trainer import Trainer
from ball_bound_pilot import make_samples, residual_of  # type: ignore

class TestMLP(nn.Module):
    def __init__(self, d, width=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, width), nn.Tanh(), nn.Linear(width, width),
                                 nn.Tanh(), nn.Linear(width, 1))
    def forward(self, X):
        return self.net(X).reshape(-1)

def psi_lz(net, X, d, retain=True):
    Xg = X.detach().clone().requires_grad_(True)
    psi = net(Xg)
    g = torch.autograd.grad(psi.sum(), Xg, create_graph=retain, retain_graph=retain)[0]
    lap = torch.zeros_like(psi)
    for j in range(d):
        gj = torch.autograd.grad(g[:, j].sum(), Xg, create_graph=retain,
                                 retain_graph=retain)[0][:, j]
        lap = lap + gj
    eta = 1.0 - (Xg ** 2).sum(1)
    Lz = 2.0 * d * psi + 4.0 * (Xg * g).sum(1) - eta * lap
    return psi, eta, Lz

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/data/zhanglejun/pilot_data/config.json")
    ap.add_argument("--snapshots", default="/data/zhanglejun/ball_pilot/snapshots")
    ap.add_argument("--candidates", default="/data/zhanglejun/ball_pilot/candidates")
    ap.add_argument("--out", default="/data/zhanglejun/ball_neural")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n1", type=int, default=16384)
    ap.add_argument("--n2", type=int, default=65536)
    ap.add_argument("--n2-bd", type=int, default=65536)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    cfg = load_config(args.config); cfg["train"]["device"] = args.device
    files = sorted(glob.glob(os.path.join(args.snapshots, "*.pt")))
    i, n = (int(x) for x in args.shard.split("/")); files = files[i::n]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for path in files:
        name = os.path.basename(path)[:-3]
        crec = json.load(open(os.path.join(args.candidates, name + ".json")))
        params = crec["params"]; d = int(params["d"])
        problem = BallPoisson(params)
        snap = torch.load(path, map_location="cpu", weights_only=False)
        tr = Trainer.from_snapshot(problem, snap, args.device)
        seed = int(crec["seed"])
        X1, Xb1 = make_samples(problem, args.n1, args.n1, seed + 101, tr.device, tr.dtype)
        X2, Xb2 = make_samples(problem, args.n2, args.n2_bd, seed + 202, tr.device, tr.dtype)
        r1 = residual_of(problem, tr.model, X1); r2 = residual_of(problem, tr.model, X2)
        with torch.no_grad():
            e1 = tr.model(Xb1).reshape(-1); e2 = tr.model(Xb2).reshape(-1)
        torch.manual_seed(args.seed)
        net = TestMLP(d, args.width).to(device=tr.device, dtype=tr.dtype)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        for step in range(args.steps):
            opt.zero_grad()
            psi, eta, Lz = psi_lz(net, X1, d, retain=True)
            z = eta * psi
            psi_b = net(Xb1)
            N = (z * r1).mean() + 2.0 * d * (psi_b * e1).mean()
            D2 = (Lz * Lz).mean()
            obj = N * N / (D2 + 1e-30)
            loss = -obj + 1e-8 * (psi * psi).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            psi2 = net(X2); psi2b = net(Xb2)
        # second derivatives on S2 without parameter graph (use X2 requires_grad)
        Xg = X2.detach().clone().requires_grad_(True)
        psi = net(Xg)
        g = torch.autograd.grad(psi.sum(), Xg, create_graph=True)[0]
        lap = torch.zeros_like(psi)
        for j in range(d):
            lap = lap + torch.autograd.grad(g[:, j].sum(), Xg, create_graph=False,
                                            retain_graph=(j < d - 1))[0][:, j]
        eta2 = 1.0 - (Xg ** 2).sum(1)
        Lz2 = 2.0 * d * psi + 4.0 * (Xg * g).sum(1) - eta2 * lap
        z2 = eta2 * psi
        A = z2 * r2
        B = (2.0 * d) * psi2b * e2
        N = (A.mean() + B.mean()).detach()
        SE_N = torch.sqrt(A.var(unbiased=True) / X2.shape[0]
                          + B.var(unbiased=True) / Xb2.shape[0])
        L22 = Lz2 * Lz2
        D2 = L22.mean()
        SE_D2 = L22.var(unbiased=True).sqrt() / math.sqrt(X2.shape[0])
        Epoint = float((N.abs() / torch.sqrt(D2)).detach())
        mc95 = float(torch.clamp(N.abs() - 1.96 * SE_N, min=0.0) / torch.sqrt(D2 + 1.96 * SE_D2))
        rec = {"name": name, "config_id": crec["config_id"], "variant": crec["variant"], "d": d,
               "true_err_rms": crec["true_err_rms"], "neural_E": Epoint, "neural_mc95": mc95,
               "neural_eta": Epoint / crec["true_err_rms"],
               "neural_mc95_eta": mc95 / crec["true_err_rms"],
               "n1": args.n1, "n2": args.n2, "n2_bd": args.n2_bd, "steps": args.steps,
               "width": args.width, "seed": args.seed}
        json.dump(rec, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
        print(name, "E %.3e mc95 %.3e eta %.3f rel %.3e" % (
            Epoint, mc95, rec["neural_eta"], crec["true_err_rel"]), flush=True)

if __name__ == "__main__":
    main()
