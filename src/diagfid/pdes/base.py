from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import torch

from diagfid.utils.autodiff import partials

Field = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Domain:
    """Axis-aligned space(-time) box. Columns of every point tensor follow ``names``."""

    names: tuple[str, ...]
    lo: tuple[float, ...]
    hi: tuple[float, ...]
    periodic: tuple[bool, ...]

    @property
    def dim(self) -> int:
        return len(self.names)

    @property
    def time_index(self) -> int | None:
        return self.names.index("t") if "t" in self.names else None

    @property
    def spatial_indices(self) -> tuple[int, ...]:
        return tuple(i for i, n in enumerate(self.names) if n != "t")

    @property
    def spatial_names(self) -> tuple[str, ...]:
        return tuple(self.names[i] for i in self.spatial_indices)

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(h - l for l, h in zip(self.lo, self.hi))

    @property
    def volume(self) -> float:
        return math.prod(self.lengths)

    def _t(self, values, like: torch.Tensor) -> torch.Tensor:
        return torch.tensor(values, dtype=like.dtype, device=like.device)

    def to_unit(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self._t(self.lo, X)) / self._t(self.lengths, X)

    def from_unit(self, xi: torch.Tensor) -> torch.Tensor:
        return self._t(self.lo, xi) + xi * self._t(self.lengths, xi)


class PDEProblem(ABC):
    """A forward PDE problem: strong residual, data, and the formal adjoint used by diagnostics.

    The reference solution is deliberately *not* part of this interface; it lives in
    :mod:`diagfid.reference` and is only reachable from the scoring stage.
    """

    family: str = ""
    time_order: int = 0
    nonlinear: bool = False
    residual_needs: frozenset[str] = frozenset()
    adjoint_needs: frozenset[str] = frozenset()

    def __init__(self, domain: Domain, params: dict):
        self.domain = domain
        self.params = dict(params)

    # ------------------------------------------------------------------ physics
    @property
    def time_dependent(self) -> bool:
        return self.time_order > 0

    @abstractmethod
    def operator(self, d: dict[str, torch.Tensor], X: torch.Tensor) -> torch.Tensor:
        """PDE operator F(u) evaluated from the derivative dictionary of u (no source term)."""

    def source(self, X: torch.Tensor) -> torch.Tensor:
        return torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)

    def residual(self, fn: Field, X: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
        return self.residual_and_value(fn, X, create_graph)[0]

    def residual_and_value(
        self, fn: Field, X: torch.Tensor, create_graph: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d = partials(fn, X, self.domain.names, self.residual_needs, create_graph=create_graph)
        r = self.operator(d, X) - self.source(X)
        if not create_graph:
            r = r.detach()
        return r, d["u"]

    @abstractmethod
    def adjoint(self, zd: dict[str, torch.Tensor], v: torch.Tensor,
                X: torch.Tensor) -> torch.Tensor:
        """Formal adjoint of the operator linearised at ``v`` applied to a test function z.

        ``zd`` holds z and its derivatives (keys as in :func:`partials`). For linear problems
        ``v`` is ignored.
        """

    def initial_value(self, X: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def initial_velocity(self, X: torch.Tensor) -> torch.Tensor:
        return torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)

    def dirichlet_value(self, X: torch.Tensor) -> torch.Tensor:
        return torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)

    def dirichlet_flux(self, dim: int) -> float:
        """Flux coefficient of the Dirichlet boundary term for coordinate ``dim``.

        For a spatial operator ``-a u_xx`` (Poisson a=1, heat a=k, wave a=c^2), integrating by
        parts a test function that vanishes on the boundary leaves ``+a * integral(e * dn z)``.
        Periodic directions have no Dirichlet boundary and return zero.
        """
        return 0.0

    @property
    def dirichlet_dims(self) -> tuple[int, ...]:
        return tuple(i for i in self.domain.spatial_indices if not self.domain.periodic[i])

    @property
    def periodic_dims(self) -> tuple[int, ...]:
        return tuple(i for i in self.domain.spatial_indices if self.domain.periodic[i])

    def descriptors(self) -> dict[str, float]:
        """Dimensionless, family-agnostic descriptors visible to every method."""
        return {
            "time_order": float(self.time_order),
            "nonlinear": float(self.nonlinear),
            "spatial_dim": float(len(self.domain.spatial_indices)),
        }

    # ----------------------------------------------------------------- sampling
    def _uniform(self, n: int, gen: torch.Generator, dtype, device) -> torch.Tensor:
        # sampled on the CPU generator so runs are reproducible across devices
        u = torch.rand(n, self.domain.dim, generator=gen, dtype=dtype)
        return self.domain.from_unit(u).to(device)

    def sample_interior(self, n: int, gen: torch.Generator, dtype, device) -> torch.Tensor:
        return self._uniform(n, gen, dtype, device)

    def sample_boundary(self, n: int, gen: torch.Generator, dtype, device) -> torch.Tensor | None:
        dims = self.dirichlet_dims
        if not dims or n == 0:
            return None
        X = self._uniform(n, gen, dtype, "cpu")
        face = torch.randint(0, 2 * len(dims), (n,), generator=gen)
        for j, d in enumerate(dims):
            X[face == 2 * j, d] = self.domain.lo[d]
            X[face == 2 * j + 1, d] = self.domain.hi[d]
        return X.to(device)

    def sample_periodic(
        self, n: int, gen: torch.Generator, dtype, device
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        pairs = []
        for d in self.periodic_dims:
            X = self._uniform(n, gen, dtype, device)
            Xlo, Xhi = X.clone(), X.clone()
            Xlo[:, d] = self.domain.lo[d]
            Xhi[:, d] = self.domain.hi[d]
            pairs.append((d, Xlo, Xhi))
        return pairs

    def sample_initial(self, n: int, gen: torch.Generator, dtype, device) -> torch.Tensor | None:
        ti = self.domain.time_index
        if ti is None or n == 0:
            return None
        X = self._uniform(n, gen, dtype, device)
        X[:, ti] = self.domain.lo[ti]
        return X

    # ------------------------------------------------------------------- losses
    def loss_terms(
        self, model: Field, batch: dict, exact_periodic: bool = False
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Unweighted loss terms and the interior residual vector (for causal weights/samplers)."""
        r = self.residual(model, batch["interior"])
        terms = {"res": (r**2).mean()}
        if batch.get("boundary") is not None:
            Xb = batch["boundary"]
            terms["bc"] = ((model(Xb).reshape(-1) - self.dirichlet_value(Xb)) ** 2).mean()
        if batch.get("periodic") and not exact_periodic:
            per = 0.0
            for d, Xlo, Xhi in batch["periodic"]:
                nm = self.domain.names[d]
                dlo = partials(model, Xlo, self.domain.names, {f"u_{nm}"})
                dhi = partials(model, Xhi, self.domain.names, {f"u_{nm}"})
                per = per + ((dlo["u"] - dhi["u"]) ** 2).mean()
                per = per + ((dlo[f"u_{nm}"] - dhi[f"u_{nm}"]) ** 2).mean()
            terms["per"] = per
        if self.time_order >= 1 and batch.get("initial") is not None:
            X0 = batch["initial"]
            if self.time_order == 2:
                d0 = partials(model, X0, self.domain.names, {"u_t"})
                terms["ic"] = ((d0["u"] - self.initial_value(X0)) ** 2).mean()
                terms["ict"] = ((d0["u_t"] - self.initial_velocity(X0)) ** 2).mean()
            else:
                terms["ic"] = ((model(X0).reshape(-1) - self.initial_value(X0)) ** 2).mean()
        return terms, r


def canonical_term_group(name: str) -> str:
    """Map loss-term names onto family-agnostic groups used by standard logs."""
    return {"res": "res", "bc": "bc", "per": "bc", "ic": "ic", "ict": "ic"}[name]
