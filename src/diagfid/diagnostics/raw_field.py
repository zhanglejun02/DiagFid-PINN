"""Raw residual/value fields on a canonical grid, for the strong supervised-ranker baseline.

Every family is mapped to one (axis A, axis B) image: A is the first spatial coordinate, B is
time for evolution problems and the second spatial coordinate otherwise; remaining coordinates
are averaged over a few slices. All images therefore share a feature layout across families.
"""

from __future__ import annotations

import math

import torch

from diagfid.pinn.trainer import Trainer


def canonical_points(domain, n: int, n_avg: int = 4) -> tuple[torch.Tensor, int]:
    sp = list(domain.spatial_indices)
    a = sp[0]
    b = domain.time_index if domain.time_index is not None else sp[1]
    rest = [d for d in range(domain.dim) if d not in (a, b)]
    c = (torch.arange(n) + 0.5) / n
    s = (torch.arange(n_avg) + 0.5) / n_avg
    grids = [c, c] + [s] * len(rest)
    mesh = torch.meshgrid(*grids, indexing="ij")
    xi = torch.zeros(mesh[0].numel(), domain.dim)
    xi[:, a], xi[:, b] = mesh[0].reshape(-1), mesh[1].reshape(-1)
    for j, d in enumerate(rest):
        xi[:, d] = mesh[2 + j].reshape(-1)
    return xi, (n_avg ** len(rest))


def raw_field_features(trainer: Trainer, n: int = 16) -> tuple[dict[str, float], float]:
    pb = trainer.problem
    xi, rep = canonical_points(pb.domain, n)
    X = pb.domain.from_unit(xi.to(trainer.dtype)).to(trainer.device)
    r, v = pb.residual_and_value(trainer.model, X, create_graph=False)
    r = r.detach().abs().reshape(n, n, rep).mean(-1)
    v = v.detach().reshape(n, n, rep).mean(-1)
    tiny = torch.finfo(r.dtype).tiny
    rr = r / (r**2).mean().sqrt().clamp(min=tiny)
    vv = v / (v**2).mean().sqrt().clamp(min=tiny)
    feats = {}
    for i in range(n):
        for j in range(n):
            feats[f"raw_r_{i}_{j}"] = math.log10(float(rr[i, j]) + 1e-6)
            feats[f"raw_v_{i}_{j}"] = float(vv[i, j])
    # residual_cost_ratio is the calibrated diagnostics coefficient, copied onto the trainer.
    cost = X.shape[0] / trainer.cfg["batch"]["interior"] * trainer.cfg["residual_cost_ratio"]
    return feats, cost * trainer.flops_ratio
