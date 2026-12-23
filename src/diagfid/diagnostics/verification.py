"""Numerical checks of the projection identity d_z = <q_z, e> (used by tests and scripts)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import torch

from diagfid.diagnostics.dsl import Measurement, Program
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import CostModel, Interpreter
from diagfid.diagnostics.quadrature import CellGrid
from diagfid.diagnostics.testfns import resolution_needs, test_function
from diagfid.pdes.base import PDEProblem
from diagfid.utils.autodiff import partials

Fn = Callable[[torch.Tensor], torch.Tensor]


class ManufacturedProblem(PDEProblem):
    """Wraps a family so that a chosen smooth u_m is the exact solution (forcing F(u_m))."""

    def __init__(self, base: PDEProblem, u_m: Fn):
        super().__init__(base.domain, base.params)
        self.base, self.u_m = base, u_m
        self.family = base.family
        self.time_order = base.time_order
        self.nonlinear = base.nonlinear
        self.residual_needs = base.residual_needs
        self.adjoint_needs = base.adjoint_needs

    def operator(self, d, X):
        return self.base.operator(d, X)

    def source(self, X):
        d = partials(self.u_m, X, self.domain.names, self.residual_needs, create_graph=False)
        return self.base.operator(d, X).detach()

    def adjoint(self, zd, v, X):
        return self.base.adjoint(zd, v, X)

    def initial_value(self, X):
        return self.u_m(X).reshape(-1)

    def initial_velocity(self, X):
        return partials(self.u_m, X, self.domain.names, {"u_t"}, create_graph=False)["u_t"]

    def dirichlet_value(self, X):
        return self.u_m(X).reshape(-1)


def exact_projection(problem: PDEProblem, measurement: Measurement, v: Fn, err: Fn,
                     grid: CellGrid, level: int, v_norm: float, peak_unit=None,
                     certified: bool = False) -> float:
    """<L* z, e> / ||L* z|| / ||v|| computed with the *known* error field (test oracle)."""
    names = problem.domain.names
    z_fn, box = test_function(measurement.test, problem.domain, peak_unit,
                              spatial_order=1 if certified else 2,
                              periodic_modes=certified)
    num = den = 0.0
    for idx in grid.cells_for_box(box):
        X, w = grid.cell_points(idx, level)
        zd = partials(z_fn, X, names, problem.adjoint_needs, create_graph=False)
        Lz = problem.adjoint(zd, v(X).reshape(-1).detach(), X)
        num += float((w * Lz * err(X).reshape(-1)).sum())
        den += float((w * Lz * Lz).sum())
    return num / math.sqrt(den) / v_norm


def identity_errors(problem: PDEProblem, v: Fn, err: Fn, measurements: list[Measurement],
                    level: int, oracle_level: int | None = None,
                    certified: bool = False) -> list[dict]:
    """Compare interpreter estimates (no reference access) with the oracle projection."""
    grid = CellGrid(problem.domain)
    cache = FieldCache(problem, v, grid)
    interp = Interpreter(cache, CostModel(batch_points=1024), certified=certified)
    prog = Program("check", [Measurement(m.id, m.test, "phys", level) for m in measurements])
    res = interp.run(prog)
    scan = cache.scan()
    rows = []
    for m in measurements:
        est = res.measurements[m.id].value
        eff = grid.effective_level(oracle_level or level,
                                   *resolution_needs(m.test, problem.domain, certified))
        truth = exact_projection(problem, m, v, err, grid, eff, scan["v_norm"],
                                 scan["peak_unit"], certified=certified)
        rows.append({"id": m.id, "estimate": est, "truth": truth, "abs_err": abs(est - truth),
                     "rel_err": abs(est - truth) / max(abs(truth), 1e-300)})
    return rows


# --------------------------------------------------------------------------- discrete variant
def poisson_fd_projection(N: int, u_exact: Callable, f: Callable, v: Callable,
                          tests: list[tuple[int, int]]) -> list[dict]:
    """Discrete identity d = z^T r_h / ||A_h^T z|| on an N x N interior 5-point grid.

    The discrete identity is exact for e_h = v_h - u_h* (discrete solution). Comparing with the
    error against the *continuous* solution exposes the truncation floor z^T tau_h / ||A^T z||.
    """
    h = 1.0 / (N + 1)
    xs = np.arange(1, N + 1) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    I = sp.identity(N, format="csr")
    T = sp.diags([-np.ones(N - 1), 2 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1]) / h**2
    A = (sp.kron(T, I) + sp.kron(I, T)).tocsr()
    # boundary values move to the right-hand side
    xb = np.concatenate([[0.0], xs, [1.0]])
    Xb, Yb = np.meshgrid(xb, xb, indexing="ij")
    G = u_exact(Xb, Yb)
    G[1:-1, 1:-1] = 0.0
    bc = (G[:-2, 1:-1] + G[2:, 1:-1] + G[1:-1, :-2] + G[1:-1, 2:]) / h**2
    b = (f(X, Y) + bc).reshape(-1)
    vh = v(X, Y).reshape(-1)
    r = A @ vh - b
    e_cont = vh - u_exact(X, Y).reshape(-1)
    e_disc = vh - sp.linalg.spsolve(A.tocsc(), b)
    rows = []
    for k, l in tests:
        z = (np.sin(k * np.pi * X) * np.sin(l * np.pi * Y)).reshape(-1)
        ATz = A.T @ z
        nrm = np.linalg.norm(ATz)
        q = ATz / nrm
        d = z @ r / nrm
        rows.append({"k": k, "l": l, "estimate": d, "truth_discrete": q @ e_disc,
                     "truth_continuous": q @ e_cont})
    return rows
