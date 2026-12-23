from __future__ import annotations

from diagfid.pdes.allen_cahn1d import AllenCahn1D
from diagfid.pdes.ballnd import BallPoisson
from diagfid.pdes.ball_semilinear import BallSemilinear
from diagfid.pdes.base import Domain, PDEProblem
from diagfid.pdes.burgers1d import Burgers1D
from diagfid.pdes.disk2d import DiskPoisson
from diagfid.pdes.heat2d import Heat2D
from diagfid.pdes.helmholtz2d import Helmholtz2D
from diagfid.pdes.navier_stokes2d import NavierStokes2D
from diagfid.pdes.poisson2d import Poisson2D
from diagfid.pdes.wave1d import Wave1D

FAMILIES: dict[str, type[PDEProblem]] = {
    cls.family: cls for cls in (Poisson2D, Heat2D, Burgers1D, AllenCahn1D, Wave1D,
                                       Helmholtz2D, DiskPoisson, BallPoisson, BallSemilinear, NavierStokes2D)
}


def make_problem(family: str, params: dict) -> PDEProblem:
    try:
        return FAMILIES[family](params)
    except KeyError as exc:
        raise ValueError(f"unknown PDE family {family!r}; known: {sorted(FAMILIES)}") from exc


__all__ = ["Domain", "PDEProblem", "FAMILIES", "make_problem"]
