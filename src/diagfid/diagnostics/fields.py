"""Lazily evaluated PINN fields (value, strong residual, initial-data error) on quadrature cells."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import torch

from diagfid.diagnostics.quadrature import CellGrid, CellIndex
from diagfid.pdes.base import PDEProblem
from diagfid.utils.autodiff import partials

_CHUNK = 16384


class FieldCache:
    """Caches PINN quantities per (cell, level). Cost accounting is done by callers from the set
    of keys a program touches, so a pre-filled cache never makes a program look cheaper."""

    def __init__(
        self,
        problem: PDEProblem,
        model: Callable[[torch.Tensor], torch.Tensor] | None,
        grid: CellGrid,
        dtype=torch.float64,
        device="cpu",
    ):
        self.problem = problem
        self.model = model
        self.grid = grid
        self.dtype = dtype
        self.device = device
        self.cells: dict[tuple[CellIndex, int], dict[str, torch.Tensor]] = {}
        self.initial: dict[tuple[CellIndex, int], dict[str, torch.Tensor]] = {}
        self._scan: dict | None = None

    # ----------------------------------------------------------------- interior
    def cell(self, idx: CellIndex, level: int) -> dict[str, torch.Tensor]:
        key = (tuple(idx), int(level))
        if key not in self.cells:
            X, w = self.grid.cell_points(idx, level, self.dtype, self.device)
            r, v = self._residual(X)
            self.cells[key] = {"X": X, "w": w, "v": v, "r": r}
        return self.cells[key]

    def _residual(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("field cache is read-only (no model attached) and misses a cell")
        rs, vs = [], []
        for i in range(0, X.shape[0], _CHUNK):
            r, v = self.problem.residual_and_value(self.model, X[i : i + _CHUNK],
                                                   create_graph=False)
            rs.append(r.detach())
            vs.append(v.detach())
        return torch.cat(rs), torch.cat(vs)

    # ------------------------------------------------------------- initial face
    def initial_cell(self, sidx: CellIndex, level: int) -> dict[str, torch.Tensor]:
        key = (tuple(sidx), int(level))
        if key not in self.initial:
            if self.model is None:
                raise RuntimeError("field cache is read-only and misses an initial cell")
            X0, w0 = self.grid.initial_points(sidx, level, self.dtype, self.device)
            pb = self.problem
            if pb.time_order == 2:
                d0 = partials(self.model, X0, pb.domain.names, {"u_t"}, create_graph=False)
                e0 = d0["u"] - pb.initial_value(X0)
                e1 = d0["u_t"] - pb.initial_velocity(X0)
                entry = {"X": X0, "w": w0, "e0": e0.detach(), "e1": e1.detach()}
            else:
                with torch.no_grad():
                    v0 = self.model(X0).reshape(-1)
                entry = {"X": X0, "w": w0, "e0": (v0 - pb.initial_value(X0)).detach()}
            self.initial[key] = entry
        return self.initial[key]

    # ------------------------------------------------------------------- scans
    def scan(self, level: int = 1) -> dict:
        """Global level-1 scan: solution/residual norms and the peak-residual cell."""
        if self._scan is None or self._scan["level"] != level:
            energies, v2, r2 = {}, 0.0, 0.0
            for idx in self.grid.all_cells():
                c = self.cell(idx, level)
                e = float((c["w"] * c["r"] ** 2).sum())
                energies[idx] = e
                r2 += e
                v2 += float((c["w"] * c["v"] ** 2).sum())
            peak = max(energies, key=energies.get)
            self._scan = {
                "level": level,
                "v_norm": math.sqrt(v2),
                "r_norm": math.sqrt(r2),
                "peak_cell": peak,
                "peak_unit": self.grid.cell_center_unit(peak),
                "cell_energy": energies,
            }
        return self._scan

    def scan_keys(self, level: int = 1) -> set[tuple[CellIndex, int]]:
        return {(idx, level) for idx in self.grid.all_cells()}

    # ------------------------------------------------------------- persistence
    def state_dict(self) -> dict:
        return {
            "cells": {k: v for k, v in self.cells.items()},
            "initial": {k: v for k, v in self.initial.items()},
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load_state(self, state: dict) -> None:
        self.cells.update(state.get("cells", {}))
        self.initial.update(state.get("initial", {}))
        self._scan = None

    def prefill(self, levels: tuple[int, ...]) -> None:
        for level in levels:
            for idx in self.grid.all_cells():
                self.cell(idx, level)
                if self.grid.touches_initial_face(idx):
                    self.initial_cell(self.grid.spatial_part(idx), level)
