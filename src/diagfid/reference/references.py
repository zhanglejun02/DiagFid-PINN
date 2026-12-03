"""Reference solutions on fixed scoring grids.

Only the scoring stage (:mod:`diagfid.experiments.scoring`) may import this module: online
diagnostics and training never see reference values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from diagfid.pdes import heat2d, poisson2d, wave1d
from diagfid.pdes.allen_cahn1d import initial_condition as ac_ic
from diagfid.pdes.burgers1d import initial_condition as burgers_ic
from diagfid.reference.spectral import allen_cahn_operators, burgers_operators, solve_periodic

DEFAULT_GRIDS = {
    "poisson2d": {"nx": 129, "ny": 129},
    "heat2d": {"nx": 49, "ny": 49, "nt": 33},
    "wave1d": {"nx": 129, "nt": 129},
    "burgers1d": {"nx": 256, "nt": 101, "N": None, "dt": 2e-5, "check": True},
    "allen_cahn1d": {"nx": 256, "nt": 101, "N": 2048, "dt": 2e-5, "check": True},
}


@dataclass
class GridReference:
    names: tuple[str, ...]
    axes: list[np.ndarray]
    values: np.ndarray
    accuracy: float
    method: str
    meta: dict = field(default_factory=dict)

    def points(self) -> np.ndarray:
        mesh = np.meshgrid(*self.axes, indexing="ij")
        return np.stack([m.reshape(-1) for m in mesh], axis=1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            names=np.array(self.names),
            values=self.values,
            accuracy=self.accuracy,
            method=self.method,
            **{f"axis_{i}": a for i, a in enumerate(self.axes)},
        )

    @classmethod
    def load(cls, path: str | Path) -> GridReference:
        d = np.load(path, allow_pickle=False)
        names = tuple(str(n) for n in d["names"])
        axes = [d[f"axis_{i}"] for i in range(len(names))]
        return cls(names, axes, d["values"], float(d["accuracy"]), str(d["method"]))


def _analytic(names, axes, fn, params) -> GridReference:
    mesh = np.meshgrid(*axes, indexing="ij")
    X = torch.tensor(np.stack([m.reshape(-1) for m in mesh], axis=1), dtype=torch.float64)
    vals = fn(params, X).numpy().reshape(mesh[0].shape)
    return GridReference(tuple(names), list(axes), vals, 1e-15, "analytic")


def _spectral(family: str, params: dict, grid: dict) -> GridReference:
    T = float(params["T"])
    if family == "burgers1d":
        ic = params.get("ic", {})
        amp = abs(ic.get("a1", 1.0)) + abs(ic.get("a2", 0.0))
        N = grid.get("N") or int(2 ** math.ceil(math.log2(max(256.0, 6.0 * amp / params["nu"]))))
        ops = burgers_operators(params["nu"])

        def u0(x):
            return burgers_ic(params, torch.tensor(x)).numpy()

    else:
        N = grid.get("N") or 2048
        ops = allen_cahn_operators(params["D"], params["gamma"])

        def u0(x):
            return ac_ic(params, torch.tensor(x)).numpy()

    nx, nt, dt = grid["nx"], grid["nt"], grid["dt"]
    if N % nx:
        raise ValueError(f"spectral modes N={N} must be a multiple of the output nx={nx}")
    sol = solve_periodic(u0, *ops, x0=-1.0, length=2.0, N=N, T=T, dt=dt, n_out=nt - 1)
    U = sol.u[:, :: N // nx]
    accuracy = float("nan")
    if grid.get("check", True):
        fine = solve_periodic(u0, *ops, x0=-1.0, length=2.0, N=2 * N, T=T, dt=dt / 2, n_out=nt - 1)
        Uf = fine.u[:, :: 2 * N // nx]
        accuracy = float(np.linalg.norm(U - Uf) / np.linalg.norm(Uf))
    x = sol.x[:: N // nx]
    # stored in domain column order (x, t)
    return GridReference(
        ("x", "t"),
        [x, sol.t],
        U.T.copy(),
        accuracy,
        "fourier-etdrk4",
        {"N": N, "dt": dt},
    )


def scoring_axes(family: str, params: dict, grid: dict | None = None) -> list[np.ndarray]:
    """Coordinates of the scoring grid, known before (and without) computing reference values."""
    g = {**DEFAULT_GRIDS[family], **(grid or {})}
    if family == "poisson2d":
        return [np.linspace(0, 1, g["nx"]), np.linspace(0, 1, g["ny"])]
    if family == "heat2d":
        return [np.linspace(0, 1, g["nx"]), np.linspace(0, 1, g["ny"]),
                np.linspace(0, params["T"], g["nt"])]
    if family == "wave1d":
        return [np.linspace(0, 1, g["nx"]), np.linspace(0, params["T"], g["nt"])]
    return [-1.0 + 2.0 * np.arange(g["nx"]) / g["nx"], np.linspace(0, params["T"], g["nt"])]


def build_reference(family: str, params: dict, grid: dict | None = None) -> GridReference:
    g = {**DEFAULT_GRIDS[family], **(grid or {})}
    if family == "poisson2d":
        axes = [np.linspace(0, 1, g["nx"]), np.linspace(0, 1, g["ny"])]
        return _analytic(("x", "y"), axes, poisson2d.manufactured_solution, params)
    if family == "heat2d":
        axes = [
            np.linspace(0, 1, g["nx"]),
            np.linspace(0, 1, g["ny"]),
            np.linspace(0, params["T"], g["nt"]),
        ]
        return _analytic(("x", "y", "t"), axes, heat2d.exact_solution, params)
    if family == "wave1d":
        axes = [np.linspace(0, 1, g["nx"]), np.linspace(0, params["T"], g["nt"])]
        return _analytic(("x", "t"), axes, wave1d.exact_solution, params)
    if family in ("burgers1d", "allen_cahn1d"):
        return _spectral(family, params, g)
    raise ValueError(f"no reference builder for family {family!r}")


def load_or_build(
    family: str, params: dict, path: str | Path | None, grid: dict | None = None
) -> GridReference:
    if path is not None and Path(path).exists():
        return GridReference.load(path)
    ref = build_reference(family, params, grid)
    if path is not None:
        ref.save(path)
    return ref
