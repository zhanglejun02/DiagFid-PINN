from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem


def exact_solution(params: dict, X: torch.Tensor) -> torch.Tensor:
    x, t = X[:, 0], X[:, 1]
    c = params["c"]
    u = torch.zeros_like(x)
    for k, a in params["modes"]:
        u = u + a * torch.sin(k * math.pi * x) * torch.cos(k * math.pi * c * t)
    return u


class Wave1D(PDEProblem):
    """u_tt = c^2 u_xx on [0,1] x [0,T], u = 0 at x = 0, 1, u_t(x, 0) = 0."""

    family = "wave1d"
    time_order = 2
    nonlinear = False
    residual_needs = frozenset({"u_tt", "u_xx"})
    adjoint_needs = frozenset({"u_tt", "u_xx"})

    def __init__(self, params: dict):
        T = float(params["T"])
        super().__init__(Domain(("x", "t"), (0.0, 0.0), (1.0, T), (False, False)), params)

    def operator(self, d, X):
        return d["u_tt"] - self.params["c"] ** 2 * d["u_xx"]

    def adjoint(self, zd, v, X):
        return zd["u_tt"] - self.params["c"] ** 2 * zd["u_xx"]

    def dirichlet_flux(self, dim):
        return self.params["c"] ** 2 if dim == 0 else 0.0

    def initial_value(self, X):
        x = X[:, 0]
        u = torch.zeros_like(x)
        for k, a in self.params["modes"]:
            u = u + a * torch.sin(k * math.pi * x)
        return u

    def descriptors(self):
        kmax = max(k for k, _ in self.params["modes"])
        return {
            **super().descriptors(),
            "desc_freq": math.log2(kmax),
            "desc_stiff": 0.0,
            "desc_horizon": math.log10(self.params["c"] * self.params["T"]),
        }
