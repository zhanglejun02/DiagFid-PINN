"""Poisson on the unit disk with a manufactured polynomial solution u* = (1-r^2) P(x,y)."""

from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem


def _poly(terms, X):
    x, y = X[:, 0], X[:, 1]
    p = torch.zeros_like(x)
    px = torch.zeros_like(x)
    py = torch.zeros_like(x)
    lap = torch.zeros_like(x)
    for i, j, c in terms:
        p = p + c * x**i * y**j
        if i:
            px = px + c * i * x ** (i - 1) * y**j
        if j:
            py = py + c * j * x**i * y ** (j - 1)
        if i >= 2:
            lap = lap + c * i * (i - 1) * x ** (i - 2) * y**j
        if j >= 2:
            lap = lap + c * j * (j - 1) * x**i * y ** (j - 2)
    return p, px, py, lap


class DiskPoisson(PDEProblem):
    family = "disk2d"
    time_order = 0
    nonlinear = False
    residual_needs = frozenset({"u_xx", "u_yy"})
    adjoint_needs = frozenset({"u_xx", "u_yy"})

    def __init__(self, params: dict):
        super().__init__(Domain(("x", "y"), (-1.0, -1.0), (1.0, 1.0), (False, False)), params)
        self.terms = params["terms"]

    def exact_solution(self, X):
        p, _, _, _ = _poly(self.terms, X)
        return (1.0 - X[:, 0] ** 2 - X[:, 1] ** 2) * p

    def operator(self, d, X):
        return -(d["u_xx"] + d["u_yy"])

    def source(self, X):
        p, px, py, lap = _poly(self.terms, X)
        q = 1.0 - X[:, 0] ** 2 - X[:, 1] ** 2
        return 4.0 * p - q * lap + 4.0 * (X[:, 0] * px + X[:, 1] * py)

    def dirichlet_value(self, X):
        return torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)

    def adjoint(self, zd, v, X):
        return -(zd["u_xx"] + zd["u_yy"])

    def dirichlet_flux(self, dim):
        return 1.0

    def sample_interior(self, n, gen, dtype, device):
        u = torch.rand(n, 2, generator=gen, dtype=dtype)
        r = torch.sqrt(u[:, 0])
        th = 2.0 * math.pi * u[:, 1]
        return torch.stack([r * torch.cos(th), r * torch.sin(th)], 1).to(device)

    def sample_boundary(self, n, gen, dtype, device):
        th = 2.0 * math.pi * torch.rand(n, generator=gen, dtype=dtype)
        return torch.stack([torch.cos(th), torch.sin(th)], 1).to(device)

    def sample_initial(self, n, gen, dtype, device):
        return None

    def descriptors(self):
        freq = max(i + j for i, j, _ in self.terms)
        return {**super().descriptors(), "desc_freq": float(freq),
                "desc_stiff": 0.0, "desc_horizon": 0.0}
