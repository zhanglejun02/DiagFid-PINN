"""Poisson on the unit ball in d dimensions (arbitrary d) with u* = (1-||x||^2) P(x)."""

from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem

_NAMES = tuple("abcdefghijklmnopqrstuvwxyz")


def _poly(terms, X, d):
    """P = sum c * x_0^i0 * ... ; returns P, gradient (n,d), Laplacian."""
    p = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
    grad = torch.zeros_like(X)
    lap = torch.zeros_like(p)
    for exps, c in terms:
        term = torch.full_like(p, float(c))
        for k, e in enumerate(exps):
            if e:
                term = term * X[:, k] ** e
        p = p + term
        for k, e in enumerate(exps):
            if e:
                gk = torch.full_like(p, float(c * e))
                for j, e2 in enumerate(exps):
                    ee = e2 - (1 if j == k else 0)
                    if ee:
                        gk = gk * X[:, j] ** ee
                grad[:, k] = grad[:, k] + gk
            if e >= 2:
                lk = torch.full_like(p, float(c * e * (e - 1)))
                for j, e2 in enumerate(exps):
                    ee = e2 - (2 if j == k else 0)
                    if ee:
                        lk = lk * X[:, j] ** ee
                lap = lap + lk
    return p, grad, lap


class BallPoisson(PDEProblem):
    family = "ballnd"
    time_order = 0
    nonlinear = False

    def __init__(self, params: dict):
        self.d = int(params["d"])
        names = _NAMES[: self.d]
        self.residual_needs = frozenset({f"u_{n}{n}" for n in names})
        self.adjoint_needs = self.residual_needs
        self.terms = params["terms"]
        super().__init__(Domain(names, (-1.0,) * self.d, (1.0,) * self.d, (False,) * self.d),
                         params)

    def exact_solution(self, X):
        p, _, _ = _poly(self.terms, X, self.d)
        return (1.0 - (X**2).sum(1)) * p

    def operator(self, d, X):
        out = torch.zeros_like(d["u"])
        for n in self.domain.names:
            out = out + d[f"u_{n}{n}"]
        return -out

    def source(self, X):
        p, grad, lap = _poly(self.terms, X, self.d)
        q = 1.0 - (X**2).sum(1)
        # -Delta(q P) = 2d P - q Delta P + 4 x.grad P
        return 2.0 * self.d * p - q * lap + 4.0 * (X * grad).sum(1)

    def dirichlet_value(self, X):
        return torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)

    def adjoint(self, zd, v, X):
        out = torch.zeros_like(zd["u"])
        for n in self.domain.names:
            out = out + zd[f"u_{n}{n}"]
        return -out

    def dirichlet_flux(self, dim):
        return 1.0

    def sample_interior(self, n, gen, dtype, device):
        u = torch.rand(n, self.d, generator=gen, dtype=dtype)
        g = torch.randn(n, self.d, generator=gen, dtype=dtype)
        g = g / g.norm(dim=1, keepdim=True)
        r = torch.rand(n, generator=gen, dtype=dtype) ** (1.0 / self.d)
        return (g * r[:, None]).to(device)

    def sample_boundary(self, n, gen, dtype, device):
        g = torch.randn(n, self.d, generator=gen, dtype=dtype)
        return (g / g.norm(dim=1, keepdim=True)).to(device)

    def sample_initial(self, n, gen, dtype, device):
        return None

    def descriptors(self):
        return {**super().descriptors(), "desc_freq": 1.0, "desc_stiff": 0.0,
                "desc_horizon": 0.0}
