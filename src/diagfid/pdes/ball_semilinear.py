"""5D (or d-dimensional) semilinear elliptic -Delta u + gamma u^3 = f on the unit ball."""

from __future__ import annotations

import torch

from diagfid.pdes.ballnd import BallPoisson


class BallSemilinear(BallPoisson):
    family = "ball_semilinear"
    nonlinear = True

    def __init__(self, params: dict):
        super().__init__(params)
        self.gamma = float(params["gamma"])
        self.residual_needs = frozenset({"u"} | set(self.residual_needs))
        self.adjoint_needs = self.residual_needs

    def operator(self, d, X):
        return super().operator(d, X) + self.gamma * d["u"] ** 3

    def source(self, X):
        u = self.exact_solution(X)
        return super().source(X) + self.gamma * u**3

    def adjoint(self, zd, v, X):
        return super().adjoint(zd, v, X) + 3.0 * self.gamma * v**2 * zd["u"]

    def descriptors(self):
        return {**super().descriptors(), "desc_stiff": float(self.gamma)}
