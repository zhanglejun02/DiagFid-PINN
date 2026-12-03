from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem


def initial_condition(params: dict, x: torch.Tensor) -> torch.Tensor:
    ic = params.get("ic", {})
    u = -ic.get("a1", 1.0) * torch.sin(math.pi * x)
    a2 = ic.get("a2", 0.0)
    if a2:
        u = u + a2 * torch.sin(ic.get("k2", 2) * math.pi * x + ic.get("phase", 0.0))
    return u


class Burgers1D(PDEProblem):
    """u_t + u u_x = nu u_xx on x in [-1,1) (periodic), t in [0,T]."""

    family = "burgers1d"
    time_order = 1
    nonlinear = True
    residual_needs = frozenset({"u_t", "u_x", "u_xx"})
    adjoint_needs = frozenset({"u_t", "u_x", "u_xx"})

    def __init__(self, params: dict):
        T = float(params["T"])
        super().__init__(Domain(("x", "t"), (-1.0, 0.0), (1.0, T), (True, False)), params)

    def operator(self, d, X):
        return d["u_t"] + d["u"] * d["u_x"] - self.params["nu"] * d["u_xx"]

    def adjoint(self, zd, v, X):
        return -zd["u_t"] - v * zd["u_x"] - self.params["nu"] * zd["u_xx"]

    def initial_value(self, X):
        return initial_condition(self.params, X[:, 0])

    def descriptors(self):
        ic = self.params.get("ic", {})
        amp = abs(ic.get("a1", 1.0)) + abs(ic.get("a2", 0.0))
        freq = max(1, ic.get("k2", 1) if ic.get("a2", 0.0) else 1)
        return {
            **super().descriptors(),
            "desc_freq": math.log2(freq),
            "desc_stiff": math.log10(amp / self.params["nu"]),
            "desc_horizon": math.log10(amp * self.params["T"]),
        }
