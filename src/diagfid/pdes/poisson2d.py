from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem


def manufactured_solution(params: dict, X: torch.Tensor) -> torch.Tensor:
    """u* = sum_k a_k sin(m_k pi x) sin(n_k pi y) + b exp(-|x - x0|^2 / (2 s^2))."""
    x, y = X[:, 0], X[:, 1]
    u = torch.zeros_like(x)
    for m, n, a in params["modes"]:
        u = u + a * torch.sin(m * math.pi * x) * torch.sin(n * math.pi * y)
    bump = params.get("bump")
    if bump:
        rho2 = (x - bump["x0"]) ** 2 + (y - bump["y0"]) ** 2
        u = u + bump["b"] * torch.exp(-rho2 / (2 * bump["s"] ** 2))
    return u


def manufactured_source(params: dict, X: torch.Tensor) -> torch.Tensor:
    x, y = X[:, 0], X[:, 1]
    f = torch.zeros_like(x)
    for m, n, a in params["modes"]:
        f = f + a * math.pi**2 * (m**2 + n**2) * torch.sin(m * math.pi * x) * torch.sin(
            n * math.pi * y
        )
    bump = params.get("bump")
    if bump:
        s2 = bump["s"] ** 2
        rho2 = (x - bump["x0"]) ** 2 + (y - bump["y0"]) ** 2
        f = f + bump["b"] * torch.exp(-rho2 / (2 * s2)) * (2 / s2 - rho2 / s2**2)
    return f


class Poisson2D(PDEProblem):
    """-Δu = f on [0,1]^2 with Dirichlet data from a manufactured solution."""

    family = "poisson2d"
    time_order = 0
    nonlinear = False
    residual_needs = frozenset({"u_xx", "u_yy"})
    adjoint_needs = frozenset({"u_xx", "u_yy"})

    def __init__(self, params: dict):
        super().__init__(Domain(("x", "y"), (0.0, 0.0), (1.0, 1.0), (False, False)), params)

    def operator(self, d, X):
        return -(d["u_xx"] + d["u_yy"])

    def source(self, X):
        return manufactured_source(self.params, X)

    def dirichlet_value(self, X):
        return manufactured_solution(self.params, X)

    def dirichlet_flux(self, dim):
        return 1.0

    def adjoint(self, zd, v, X):
        return -(zd["u_xx"] + zd["u_yy"])

    def descriptors(self):
        freq = max(math.hypot(m, n) for m, n, _ in self.params["modes"])
        bump = self.params.get("bump")
        if bump:
            freq = max(freq, 1.0 / (math.pi * bump["s"]))
        return {
            **super().descriptors(),
            "desc_freq": math.log2(freq),
            "desc_stiff": 0.0,
            "desc_horizon": 0.0,
        }
