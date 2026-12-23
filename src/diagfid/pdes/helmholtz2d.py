"""2D indefinite Helmholtz: -Delta u - k^2 u = f on [0,1]^2, Dirichlet data from u*."""

from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem


def manufactured_solution(params: dict, X: torch.Tensor) -> torch.Tensor:
    x, y = X[:, 0], X[:, 1]
    return (torch.sin(3.0 * math.pi * x) * torch.sin(4.0 * math.pi * y)
            + 0.5 * torch.cos(2.0 * math.pi * x + math.pi * y))

def manufactured_source(params: dict, X: torch.Tensor) -> torch.Tensor:
    k2 = float(params["k"]) ** 2
    x, y = X[:, 0], X[:, 1]
    s = torch.sin(3.0 * math.pi * x) * torch.sin(4.0 * math.pi * y)
    c = torch.cos(2.0 * math.pi * x + math.pi * y)
    return (25.0 * math.pi**2 - k2) * s + 0.5 * (5.0 * math.pi**2 - k2) * c


class Helmholtz2D(PDEProblem):
    family = "helmholtz2d"
    time_order = 0
    nonlinear = False
    residual_needs = frozenset({"u", "u_xx", "u_yy"})
    adjoint_needs = frozenset({"u", "u_xx", "u_yy"})

    def __init__(self, params: dict):
        super().__init__(Domain(("x", "y"), (0.0, 0.0), (1.0, 1.0), (False, False)), params)

    def operator(self, d, X):
        return -(d["u_xx"] + d["u_yy"]) - float(self.params["k"]) ** 2 * d["u"]

    def source(self, X):
        return manufactured_source(self.params, X)

    def exact_solution(self, X):
        return manufactured_solution(self.params, X)

    def dirichlet_value(self, X):
        return manufactured_solution(self.params, X)

    def dirichlet_flux(self, dim):
        return 1.0

    def adjoint(self, zd, v, X):
        return -(zd["u_xx"] + zd["u_yy"]) - float(self.params["k"]) ** 2 * zd["u"]

    def descriptors(self):
        return {**super().descriptors(), "desc_freq": float(self.params["k"]),
                "desc_stiff": float(self.params["k"] ** 2), "desc_horizon": 0.0}
