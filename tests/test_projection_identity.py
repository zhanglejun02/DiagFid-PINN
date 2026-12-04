import math

import numpy as np
import pytest
import torch
from problems import ALLEN_CAHN, BURGERS, HEAT, POISSON, WAVE

from diagfid.diagnostics.dsl import Measurement
from diagfid.diagnostics.verification import (
    ManufacturedProblem,
    identity_errors,
    poisson_fd_projection,
)
from diagfid.pdes import heat2d, make_problem, poisson2d, wave1d

MEAS_2D = [
    Measurement("lo", {"op": "mode", "dim": "x", "k": 1}),
    Measurement("hi", {"op": "mul", "args": [{"op": "mode", "dim": "x", "k": 5},
                                             {"op": "mode", "dim": "y", "k": 2, "phase": "cos"}]}),
    Measurement("loc", {"op": "bump", "c": {"x": 0.3, "y": 0.6}, "w": 0.2}),
    Measurement("peak", {"op": "bump", "c": "peak", "w": 0.25}),
]
MEAS_T = [
    Measurement("lo", {"op": "mode", "dim": "x", "k": 1}),
    Measurement("early", {"op": "mul", "args": [{"op": "mode", "dim": "x", "k": 2},
                                                {"op": "twin", "c": 0.0, "w": 0.3}]}),
    Measurement("late", {"op": "mul", "args": [{"op": "bump", "c": {"x": 0.4}, "w": 0.3},
                                               {"op": "twin", "c": 0.7, "w": 0.25}]}),
    Measurement("tmode", {"op": "mode", "dim": "t", "k": 2, "phase": "cos"}),
]


def _perturbed(u, phi, eps):
    return (lambda X: u(X) + eps * phi(X)), (lambda X: eps * phi(X))


def _linear_case(family):
    if family == "poisson2d":
        pb = make_problem(family, POISSON)

        def u(X):
            return poisson2d.manufactured_solution(POISSON, X)

        def phi(X):
            return torch.cos(3 * X[:, 0] + 1) * torch.sin(2 * X[:, 1]) + 0.5 * X[:, 0] * X[:, 1]

        return pb, u, phi, MEAS_2D
    if family == "heat2d":
        pb = make_problem(family, HEAT)

        def u(X):
            return heat2d.exact_solution(HEAT, X)

        def phi(X):
            return (1 + X[:, 2]) * torch.cos(2 * X[:, 0]) * torch.sin(3 * X[:, 1] + 0.3)

        return pb, u, phi, MEAS_T
    pb = make_problem(family, WAVE)

    def u(X):
        return wave1d.exact_solution(WAVE, X)

    def phi(X):
        return torch.cos(2 * X[:, 1] + 0.5) * torch.sin(3 * X[:, 0]) * (1 + X[:, 0])

    return pb, u, phi, MEAS_T


@pytest.mark.parametrize("family", ["poisson2d", "heat2d", "wave1d"])
def test_identity_exact_for_linear_problems(family):
    pb, u, phi, meas = _linear_case(family)
    v, err = _perturbed(u, phi, 1e-3)
    rows = identity_errors(pb, v, err, meas, level=3)
    # global modes are smooth integrands; compact bumps have a kink inside quadrature cells
    tol = {"lo": 1e-8, "hi": 1e-8, "tmode": 1e-8}
    for row in rows:
        assert row["rel_err"] < tol.get(row["id"], 1e-4), row


def _nonlinear_case(family):
    if family == "burgers1d":
        base = make_problem(family, BURGERS)

        def u_m(X):
            return -torch.sin(math.pi * X[:, 0]) * torch.exp(-X[:, 1]) + 0.3 * torch.cos(
                math.pi * X[:, 0])
    else:
        base = make_problem(family, ALLEN_CAHN)

        def u_m(X):
            return 0.6 * torch.cos(math.pi * X[:, 0]) * torch.exp(-0.5 * X[:, 1]) + 0.2

    def phi(X):
        return torch.sin(2 * math.pi * X[:, 0] + 1.0) * (1 + X[:, 1] ** 2)

    return ManufacturedProblem(base, u_m), u_m, phi


@pytest.mark.parametrize("family", ["burgers1d", "allen_cahn1d"])
def test_identity_has_quadratic_remainder_for_nonlinear_problems(family):
    pb, u_m, phi = _nonlinear_case(family)
    errs = {}
    for eps, tol in ((1e-2, 0.1), (1e-3, 0.01)):
        v, err = _perturbed(u_m, phi, eps)
        rows = identity_errors(pb, v, err, MEAS_T, level=3)
        errs[eps] = np.array([r["abs_err"] for r in rows])
        assert np.all(np.array([r["rel_err"] for r in rows]) < tol), rows
    ratio = errs[1e-2] / np.maximum(errs[1e-3], 1e-300)
    # remainder is O(eps^2): shrinking eps by 10 shrinks the absolute mismatch by ~100
    assert np.all(ratio > 50), ratio


def test_discrete_identity_has_truncation_floor():
    """Discrete projections are exact w.r.t. the discrete solution but not the PDE solution."""

    def u(X, Y):
        return np.sin(4 * np.pi * X) * np.sin(3 * np.pi * Y) + 0.2 * X * Y

    def f(X, Y):
        return 25 * np.pi**2 * np.sin(4 * np.pi * X) * np.sin(3 * np.pi * Y)

    eps = 1e-4

    def v(X, Y):
        # a PINN-sized error along the solution's dominant mode, probed in that same direction
        return u(X, Y) + eps * np.sin(4 * np.pi * X) * np.sin(3 * np.pi * Y)

    (r,) = poisson_fd_projection(64, u, f, v, [(4, 3)])
    assert abs(r["estimate"] - r["truth_discrete"]) < 1e-9 * max(1.0, abs(r["estimate"]))
    assert abs(r["truth_continuous"]) > 0.5 * eps
    floor = abs(r["estimate"] - r["truth_continuous"]) / abs(r["truth_continuous"])
    assert floor > 1.0  # the grid's own O(h^2) error swamps a 1e-4 error at N = 64
