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
        self.ensure_cells([(idx, level)])
        return self.cells[(tuple(idx), int(level))]

    def ensure_cells(self, pairs) -> None:
        """Evaluate every missing cell in one residual call per quadrature level.

        A separate autodiff launch per cell spends most of its time entering the graph,
        not on the network. The stored points and residual values are the same tensors
        the per-cell path would have produced.
        """
        missing: dict[int, list[CellIndex]] = {}
        for idx, level in pairs:
            level = int(level)
            if (tuple(idx), level) not in self.cells:
                missing.setdefault(level, []).append(tuple(idx))
        for level, idxs in missing.items():
            packed = []
            for idx in idxs:
                X, w = self.grid.cell_points(idx, level, self.dtype, self.device)
                packed.append((idx, X, w))
            r, v = self._residual(torch.cat([item[1] for item in packed]))
            off = 0
            for idx, X, w in packed:
                n = X.shape[0]
                self.cells[(idx, level)] = {
                    "X": X, "w": w, "v": v[off:off + n], "r": r[off:off + n],
                }
                off += n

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
        self.ensure_initial([sidx], level)
        return self.initial[(tuple(sidx), int(level))]

    def ensure_initial(self, spatial_indices, level: int) -> None:
        level = int(level)
        missing = [tuple(s) for s in spatial_indices if (tuple(s), level) not in self.initial]
        if not missing:
            return
        if self.model is None:
            raise RuntimeError("field cache is read-only and misses an initial cell")
        packed = []
        for sidx in missing:
            X0, w0 = self.grid.initial_points(sidx, level, self.dtype, self.device)
            packed.append((sidx, X0, w0))
        Xcat = torch.cat([item[1] for item in packed])
        pb = self.problem
        if pb.time_order == 2:
            d0 = partials(self.model, Xcat, pb.domain.names, {"u_t"}, create_graph=False)
            e0 = (d0["u"] - pb.initial_value(Xcat)).detach()
            e1 = (d0["u_t"] - pb.initial_velocity(Xcat)).detach()
        else:
            with torch.no_grad():
                v0 = self.model(Xcat).reshape(-1)
            e0 = (v0 - pb.initial_value(Xcat)).detach()
            e1 = None
        off = 0
        for sidx, X0, w0 in packed:
            n = X0.shape[0]
            entry = {"X": X0, "w": w0, "e0": e0[off:off + n]}
            if e1 is not None:
                entry["e1"] = e1[off:off + n]
            self.initial[(sidx, level)] = entry
            off += n

    # ------------------------------------------------------------------- scans
    def scan(self, level: int = 1) -> dict:
        """Global level-1 scan: solution/residual norms and the peak-residual cell."""
        if self._scan is None or self._scan["level"] != level:
            cells = self.grid.all_cells()
            self.ensure_cells([(idx, level) for idx in cells])
            energies, v2, r2 = {}, 0.0, 0.0
            for idx in cells:
                c = self.cells[(tuple(idx), int(level))]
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
        cells = self.grid.all_cells()
        for level in levels:
            self.ensure_cells([(idx, level) for idx in cells])
            spatial = [self.grid.spatial_part(idx) for idx in cells
                       if self.grid.touches_initial_face(idx)]
            if spatial:
                self.ensure_initial(spatial, level)
