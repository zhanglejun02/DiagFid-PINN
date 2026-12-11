"""Composite Gauss-Legendre quadrature on a dyadic cell partition of the unit box.

Measurements integrate over unions of cells, so two measurements whose supports overlap share
PINN evaluations, and the cost of a program is the number of distinct (cell, level) pairs.
"""

from __future__ import annotations

import itertools
import math
from functools import cache

import numpy as np
import torch

from diagfid.pdes.base import Domain

Box = list[tuple[float, float]]
CellIndex = tuple[int, ...]


@cache
def gauss_legendre_unit(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) / 2.0, w / 2.0


class CellGrid:
    def __init__(
        self,
        domain: Domain,
        cells_per_dim: int | None = None,
        nodes: dict[int, int] | None = None,
    ):
        self.domain = domain
        low_dim = domain.dim <= 2
        self.C = cells_per_dim or (8 if low_dim else 4)
        default_nodes = {1: 4, 2: 8, 3: 16} if low_dim else {1: 3, 2: 6, 3: 10}
        self.nodes = {int(k): int(v) for k, v in (nodes or default_nodes).items()}
        self._points: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def levels(self) -> tuple[int, ...]:
        return tuple(sorted(self.nodes))

    def points_per_cell(self, level: int) -> int:
        return self.nodes[level] ** self.domain.dim

    def points_per_initial_cell(self, level: int) -> int:
        return self.nodes[level] ** len(self.domain.spatial_indices)

    def all_cells(self) -> list[CellIndex]:
        return list(itertools.product(range(self.C), repeat=self.domain.dim))

    def cells_for_box(self, box: Box) -> list[CellIndex]:
        ranges = []
        for a, b in box:
            i0 = min(self.C - 1, max(0, math.floor(a * self.C + 1e-12)))
            i1 = min(self.C - 1, max(i0, math.ceil(b * self.C - 1e-12) - 1))
            ranges.append(range(i0, i1 + 1))
        return list(itertools.product(*ranges))

    def max_cells_for_width(self, width: float) -> int:
        per_dim = min(self.C, math.ceil(2 * width * self.C) + 1)
        return per_dim**self.domain.dim

    def nodes_per_unit(self, level: int) -> int:
        return self.C * self.nodes[level]

    def effective_level(self, requested: int, max_k: float, min_width: float) -> int | None:
        """Smallest level >= requested resolving the test function, or None if none does.

        Rule of thumb for composite Gauss-Legendre with smooth integrands: at least 6 nodes per
        wavelength of the highest mode and 12 nodes across the narrowest bump support.
        """
        for level in self.levels:
            if level < requested:
                continue
            n = self.nodes_per_unit(level)
            if max_k <= n / 3.0 and 2.0 * min_width * n >= 12.0:
                return level
        return None

    def cell_points(
        self, idx: CellIndex, level: int, dtype=torch.float64, device="cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = ("cell", tuple(idx), int(level), dtype, str(device))
        hit = self._points.get(key)
        if hit is None:
            s, w = gauss_legendre_unit(self.nodes[level])
            h = 1.0 / self.C
            axes = [(i + s) * h for i in idx]
            wts = [w * h * L for L in self.domain.lengths]
            hit = self._tensor_product(axes, wts, dtype, device)
            self._points[key] = hit
        return hit

    def initial_points(
        self, sidx: CellIndex, level: int, dtype=torch.float64, device="cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quadrature on the initial-time face restricted to the spatial cell ``sidx``."""
        key = ("init", tuple(sidx), int(level), dtype, str(device))
        hit = self._points.get(key)
        if hit is not None:
            return hit
        s, w = gauss_legendre_unit(self.nodes[level])
        h = 1.0 / self.C
        sp = self.domain.spatial_indices
        axes, wts = [], []
        for d in range(self.domain.dim):
            if d in sp:
                axes.append((sidx[sp.index(d)] + s) * h)
                wts.append(w * h * self.domain.lengths[d])
            else:
                axes.append(np.zeros(1))
                wts.append(np.ones(1))
        hit = self._tensor_product(axes, wts, dtype, device)
        self._points[key] = hit
        return hit

    def _tensor_product(self, axes, wts, dtype, device):
        mesh = np.meshgrid(*axes, indexing="ij")
        xi = np.stack([m.reshape(-1) for m in mesh], axis=1)
        wmesh = np.meshgrid(*wts, indexing="ij")
        w = np.prod(np.stack([m.reshape(-1) for m in wmesh], axis=1), axis=1)
        xi_t = torch.tensor(xi, dtype=dtype, device=device)
        return self.domain.from_unit(xi_t), torch.tensor(w, dtype=dtype, device=device)

    def spatial_part(self, idx: CellIndex) -> CellIndex:
        return tuple(idx[d] for d in self.domain.spatial_indices)

    def touches_initial_face(self, idx: CellIndex) -> bool:
        ti = self.domain.time_index
        return ti is not None and idx[ti] == 0

    def cell_center_unit(self, idx: CellIndex) -> list[float]:
        return [(i + 0.5) / self.C for i in idx]
