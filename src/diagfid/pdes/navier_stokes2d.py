"""2D steady incompressible Navier-Stokes (Kovasznay flow) on a rectangle."""

from __future__ import annotations

import math

import torch

from diagfid.pdes.base import Domain, PDEProblem
from diagfid.utils.autodiff import partials


class NavierStokes2D(PDEProblem):
    family = "navier_stokes2d"
    time_order = 0
    nonlinear = True
    residual_needs = frozenset({"u", "u_x", "u_y", "u_xx", "u_yy"})

    def __init__(self, params: dict):
        super().__init__(Domain(("x", "y"), (-0.5, -0.5), (1.0, 1.5), (False, False)), params)
        self.nu = 1.0 / float(params["Re"])

    def exact_fields(self, X):
        x, y = X[:, 0], X[:, 1]
        lam = 0.5 / self.nu - math.sqrt(0.25 / self.nu**2 + 4.0 * math.pi**2)
        u = 1.0 - torch.exp(lam * x) * torch.cos(2.0 * math.pi * y)
        v = (lam / (2.0 * math.pi)) * torch.exp(lam * x) * torch.sin(2.0 * math.pi * y)
        p = 0.5 * (1.0 - torch.exp(2.0 * lam * x))
        return torch.stack([u, v, p], 1)

    def _parts(self, model, X, create_graph=True):
        names = self.domain.names
        need = {"u", "u_x", "u_y", "u_xx", "u_yy"}
        def comp(i):
            return lambda Xi: model(Xi)[:, i]
        return (partials(comp(0), X, names, need, create_graph=create_graph),
                partials(comp(1), X, names, need, create_graph=create_graph),
                partials(comp(2), X, names, need, create_graph=create_graph))

    def _components(self, model, X, create_graph=True):
        du, dv, dp = self._parts(model, X, create_graph)
        u, v = du["u"], dv["u"]
        r1 = u * du["u_x"] + v * du["u_y"] + dp["u_x"] - self.nu * (du["u_xx"] + du["u_yy"])
        r2 = u * dv["u_x"] + v * dv["u_y"] + dp["u_y"] - self.nu * (dv["u_xx"] + dv["u_yy"])
        r3 = du["u_x"] + dv["u_y"]
        return r1, r2, r3

    def residual(self, model, X, create_graph=False):
        r1, r2, r3 = self._components(model, X, create_graph)
        return torch.sqrt(r1 * r1 + r2 * r2 + r3 * r3)

    def loss_terms(self, model, batch, exact_periodic=False):
        r1, r2, r3 = self._components(model, batch["interior"], True)
        terms = {"res": (r1 * r1 + r2 * r2 + r3 * r3).mean()}
        if batch.get("boundary") is not None:
            Xb = batch["boundary"]
            Vb = model(Xb)
            eb = self.exact_fields(Xb)
            terms["bc"] = (((Vb[:, 0] - eb[:, 0]) ** 2 + (Vb[:, 1] - eb[:, 1]) ** 2).mean())
        return terms, r1

    # not used by the vector loss, kept for the generic interface
    def source(self, X):
        return torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)

    def operator(self, d, X):
        return torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)

    def adjoint(self, zd, v, X):
        raise NotImplementedError("vector Navier-Stokes uses the vector weak form, not the scalar interpreter")

    def descriptors(self):
        return {**super().descriptors(), "desc_freq": 1.0, "desc_stiff": float(self.params["Re"]),
                "desc_horizon": 0.0}
