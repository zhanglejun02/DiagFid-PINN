"""Executes diagnostic programs on a frozen PINN snapshot.

For a test function z (admissible by construction, see :mod:`testfns`) the physics projection

    d_z = ( <z, r> + I_0(z) ) / ||L* z||

equals <q_z, e> with q_z = L* z / ||L* z|| and e = v - u*, exactly for linear problems and up to
an O(||e||^2) remainder for nonlinear ones (L* is then the adjoint of the operator linearised at
the PINN state v). I_0 collects the initial-data terms, which are computable because the initial
error e(x, 0) = v(x, 0) - u_0(x) is known. Only the PINN, the PDE and z are used; no reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from diagfid.diagnostics.dsl import Measurement, Program
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.quadrature import CellGrid
from diagfid.diagnostics.testfns import (
    compile_expr,
    resolution_needs,
    test_function,
    uses_peak,
)
from diagfid.utils.autodiff import partials

_TINY = 1e-300


@dataclass(frozen=True)
class CostModel:
    """Converts PINN point evaluations into training cost units (CU).

    One CU is one gradient evaluation of the training loss on the standard interior batch.
    ``residual_cost_ratio`` is the cost of one diagnostic residual point relative to one point of
    a training step (no parameter backward pass); calibrate it per machine with
    ``diagfid calibrate``.
    """

    batch_points: int
    residual_cost_ratio: float = 0.5
    initial_cost_ratio: float = 0.25

    def to_cu(self, residual_points: int, initial_points: int = 0) -> float:
        return (
            residual_points * self.residual_cost_ratio + initial_points * self.initial_cost_ratio
        ) / self.batch_points


@dataclass
class MeasurementResult:
    id: str
    value: float
    valid: bool
    n_cells: int
    adjoint_norm: float = float("nan")


@dataclass
class DiagnosticResult:
    features: dict[str, float]
    measurements: dict[str, MeasurementResult]
    residual_points: int
    initial_points: int
    cost_cu: float
    executed: list[str] = field(default_factory=list)


class Interpreter:
    def __init__(self, cache: FieldCache, cost_model: CostModel, scan_level: int = 1):
        self.cache = cache
        self.problem = cache.problem
        self.grid: CellGrid = cache.grid
        self.cost_model = cost_model
        self.scan_level = scan_level

    def run(self, program: Program) -> DiagnosticResult:
        scan = self.cache.scan(self.scan_level)
        keys = set(self.cache.scan_keys(self.scan_level))
        init_keys: set = set()
        by_id = {m.id: m for m in program.measurements}
        results: dict[str, MeasurementResult] = {}
        conditional = program.conditional_ids()
        for m in program.measurements:
            if m.id not in conditional:
                results[m.id] = self.measure(m, scan, keys, init_keys)
        feats = compute_features(program, results)
        for b in program.branches:
            val = feats.get(b.feature, float("nan"))
            chosen = b.then if (math.isfinite(val) and val > b.gt) else b.otherwise
            for mid in chosen:
                results[mid] = self.measure(by_id[mid], scan, keys, init_keys)
            feats = compute_features(program, results)
        g = self.grid
        rp = sum(g.points_per_cell(level) for _, level in keys)
        ip = sum(g.points_per_initial_cell(level) for _, level in init_keys)
        return DiagnosticResult(
            features=feats,
            measurements=results,
            residual_points=rp,
            initial_points=ip,
            cost_cu=self.cost_model.to_cu(rp, ip),
            executed=list(results),
        )

    # ------------------------------------------------------------------ measure
    def measure(self, m: Measurement, scan: dict, keys: set, init_keys: set) -> MeasurementResult:
        pb, g = self.problem, self.grid
        names = pb.domain.names
        z_fn, box = test_function(m.test, pb.domain, peak_unit=scan["peak_unit"])
        level = g.effective_level(m.level, *resolution_needs(m.test))
        if box is None or level is None:
            return MeasurementResult(m.id, float("nan"), False, 0)
        cells = g.cells_for_box(box)
        self.cache.ensure_cells([(c, level) for c in cells])
        data = [self.cache.cell(c, level) for c in cells]
        keys.update((c, level) for c in cells)
        X = torch.cat([d["X"] for d in data])
        w = torch.cat([d["w"] for d in data])
        v = torch.cat([d["v"] for d in data])
        r = torch.cat([d["r"] for d in data])
        need = pb.adjoint_needs if m.proj == "phys" else set()
        zd = partials(z_fn, X, names, need, create_graph=False)
        z = zd["u"]
        z_norm = float(torch.sqrt((w * z * z).sum()))
        if m.proj == "plain":
            r_norm = float(torch.sqrt((w * r * r).sum()))
            if z_norm < 1e-12 or r_norm < _TINY:
                return MeasurementResult(m.id, float("nan"), False, len(cells))
            val = float((w * z * r).sum()) / (z_norm * r_norm)
            return MeasurementResult(m.id, val, math.isfinite(val), len(cells))

        Lz = pb.adjoint(zd, v, X)
        den = float(torch.sqrt((w * Lz * Lz).sum()))
        num = float((w * z * r).sum())
        if pb.time_dependent:
            init_cells = sorted({g.spatial_part(c) for c in cells if g.touches_initial_face(c)})
            self.cache.ensure_initial(init_cells, level)
            for s in init_cells:
                d0 = self.cache.initial_cell(s, level)
                init_keys.add((s, level))
                need0 = {"u_t"} if pb.time_order == 2 else set()
                z0 = partials(z_fn, d0["X"], names, need0, create_graph=False)
                if pb.time_order == 1:
                    num += float((d0["w"] * z0["u"] * d0["e0"]).sum())
                else:
                    num += float((d0["w"] * z0["u"] * d0["e1"]).sum())
                    num -= float((d0["w"] * z0["u_t"] * d0["e0"]).sum())
        if not (den > 1e-8 * max(z_norm, _TINY)) or z_norm < 1e-12:
            return MeasurementResult(m.id, float("nan"), False, len(cells), den)
        val = num / den / max(scan["v_norm"], _TINY)
        return MeasurementResult(m.id, val, math.isfinite(val), len(cells), den)


def compute_features(program: Program, results: dict[str, MeasurementResult]) -> dict[str, float]:
    feats: dict[str, float] = {}
    for m in program.measurements:
        res = results.get(m.id)
        ok = res is not None and res.valid
        feats[f"{m.id}.logabs"] = math.log10(abs(res.value) + 1e-14) if ok else float("nan")
    for f in program.features:
        a = results.get(f.args[0])
        if f.op == "valid":
            feats[f.id] = 1.0 if (a is not None and a.valid) else 0.0
            continue
        b = results.get(f.args[1])
        if not (a is not None and b is not None and a.valid and b.valid):
            feats[f.id] = float("nan")
        elif f.op == "logratio":
            feats[f.id] = feats[f"{a.id}.logabs"] - feats[f"{b.id}.logabs"]
        else:
            feats[f.id] = a.value - b.value
    return feats


def static_cost(program: Program, grid: CellGrid, cost_model: CostModel, scan_level: int = 1):
    """Upper bound on the CU a program can spend (all branches taken, worst-case peak cell)."""
    all_cells = grid.all_cells()
    base_keys = {(c, scan_level) for c in all_cells}
    peaks = ([grid.cell_center_unit(c) for c in all_cells]
             if any(uses_peak(m.test) for m in program.measurements) else [None])
    worst_cu = 0.0
    for peak_unit in peaks:
        keys = set(base_keys)
        init_keys: set = set()
        for m in program.measurements:
            level = grid.effective_level(m.level, *resolution_needs(m.test))
            if level is None:
                continue
            _, box = compile_expr(m.test, grid.domain, peak_unit=peak_unit)
            if box is None:
                continue
            for c in grid.cells_for_box(box):
                keys.add((c, level))
                if m.proj != "plain" and grid.touches_initial_face(c):
                    init_keys.add((grid.spatial_part(c), level))
        rp = sum(grid.points_per_cell(level) for _, level in keys)
        ip = sum(grid.points_per_initial_cell(level) for _, level in init_keys)
        worst_cu = max(worst_cu, cost_model.to_cu(rp, ip))
    return worst_cu
