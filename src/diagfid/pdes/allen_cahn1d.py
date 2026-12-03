from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem


def initial_condition(params: dict, x: torch.Tensor) -> torch.Tensor:
    s = params.get("scale", 1.0)
    shape = params.get("ic_shape", "classic")
    if shape == "classic":
        # Only C^0 across the periodic seam; references need many modes (see docs).
        return s * x**2 * torch.cos(math.pi * x)
    if shape == "cos":
        return s * torch.cos(math.pi * x) * (1.0 + 0.25 * torch.sin(2 * math.pi * x))
    raise ValueError(f"unknown Allen-Cahn initial shape {shape!r}")


class AllenCahn1D(PDEProblem):
    """u_t = D u_xx + gamma (u - u^3) on x in [-1,1) (periodic), t in [0,T]."""

    family = "allen_cahn1d"
    time_order = 1
    nonlinear = True
    residual_needs = frozenset({"u_t", "u_xx"})
    adjoint_needs = frozenset({"u_t", "u_xx"})

    def __init__(self, params: dict):
        T = float(params["T"])
        super().__init__(Domain(("x", "t"), (-1.0, 0.0), (1.0, T), (True, False)), params)

    def operator(self, d, X):
        u = d["u"]
        return d["u_t"] - self.params["D"] * d["u_xx"] - self.params["gamma"] * (u - u**3)

    def adjoint(self, zd, v, X):
        g = self.params["gamma"]
        return -zd["u_t"] - self.params["D"] * zd["u_xx"] - g * (1.0 - 3.0 * v**2) * zd["u"]

    def initial_value(self, X):
        return initial_condition(self.params, X[:, 0])

    def descriptors(self):
        D, g, T = self.params["D"], self.params["gamma"], self.params["T"]
        return {
            **super().descriptors(),
            "desc_freq": 1.0,
            "desc_stiff": math.log10(g / D),
            "desc_horizon": math.log10(g * T),
        }
