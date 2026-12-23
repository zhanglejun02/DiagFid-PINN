from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem


def exact_solution(params: dict, X: torch.Tensor) -> torch.Tensor:
    x, y, t = X[:, 0], X[:, 1], X[:, 2]
    kx, ky = params["kx"], params["ky"]
    u = torch.zeros_like(x)
    for m, n, a in params["modes"]:
        lam = math.pi**2 * (kx * m**2 + ky * n**2)
        u = u + a * torch.exp(-lam * t) * torch.sin(m * math.pi * x) * torch.sin(n * math.pi * y)
    return u


class Heat2D(PDEProblem):
    """u_t = kx u_xx + ky u_yy on [0,1]^2 x [0,T], homogeneous Dirichlet, sine-series data."""

    family = "heat2d"
    time_order = 1
    nonlinear = False
    residual_needs = frozenset({"u_t", "u_xx", "u_yy"})
    adjoint_needs = frozenset({"u_t", "u_xx", "u_yy"})

    def __init__(self, params: dict):
        T = float(params["T"])
        super().__init__(
            Domain(("x", "y", "t"), (0.0, 0.0, 0.0), (1.0, 1.0, T), (False, False, False)), params
        )

    def operator(self, d, X):
        return d["u_t"] - self.params["kx"] * d["u_xx"] - self.params["ky"] * d["u_yy"]

    def adjoint(self, zd, v, X):
        return -zd["u_t"] - self.params["kx"] * zd["u_xx"] - self.params["ky"] * zd["u_yy"]

    def dirichlet_flux(self, dim):
        return self.params["kx"] if dim == 0 else self.params["ky"]

    def initial_value(self, X):
        x, y = X[:, 0], X[:, 1]
        u = torch.zeros_like(x)
        for m, n, a in self.params["modes"]:
            u = u + a * torch.sin(m * math.pi * x) * torch.sin(n * math.pi * y)
        return u

    def descriptors(self):
        kx, ky, T = self.params["kx"], self.params["ky"], self.params["T"]
        freq = max(math.hypot(m, n) for m, n, _ in self.params["modes"])
        return {
            **super().descriptors(),
            "desc_freq": math.log2(freq),
            "desc_stiff": abs(math.log10(ky / kx)),
            "desc_horizon": math.log10(math.pi**2 * max(kx, ky) * T),
        }
