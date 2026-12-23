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

import numpy as np
import torch

from diagfid.diagnostics.dsl import Measurement, Program
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.quadrature import CellGrid, gauss_legendre_unit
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
    def __init__(self, cache: FieldCache, cost_model: CostModel, scan_level: int = 1,
                 certified: bool = False, level_floor: int = 1):
        self.cache = cache
        self.problem = cache.problem
        self.grid: CellGrid = cache.grid
        self.cost_model = cost_model
        self.scan_level = scan_level
        # certified: first-order spatial envelope on Dirichlet directions + the known boundary
        # error term + periodic modes on periodic directions (reference-free lower bound setup)
        self.certified = certified
        # lower bound on the quadrature level; a PINN residual can be rougher than its test
        # function, so the wavelength rule alone is not enough for certified measurements
        self.level_floor = int(level_floor)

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
        z_fn, box = test_function(
            m.test, pb.domain, peak_unit=scan["peak_unit"],
            spatial_order=1 if self.certified else 2, periodic_modes=self.certified)
        level = g.effective_level(max(m.level, self.level_floor),
                                  *resolution_needs(m.test, pb.domain, self.certified))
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
        if self.certified and m.proj == "phys":
            num -= self._boundary_term(z_fn, box, level)
        if not (den > 1e-8 * max(z_norm, _TINY)) or z_norm < 1e-12:
            return MeasurementResult(m.id, float("nan"), False, len(cells), den)
        val = num / den / max(scan["v_norm"], _TINY)
        return MeasurementResult(m.id, val, math.isfinite(val), len(cells), den)


    # ------------------------------------------------------- boundary / Gram
    def _face_quadrature(self, dim: int, side: int, level: int):
        """Gauss-Legendre points on one face (other dims) in physical coordinates."""
        g, dom = self.grid, self.problem.domain
        s, w1 = gauss_legendre_unit(g.nodes[level])
        h = 1.0 / g.C
        axes, wts = [], []
        for k in range(dom.dim):
            if k == dim:
                axes.append(np.array([0.0 if side == 0 else 1.0]))
                wts.append(np.array([1.0]))
            else:
                axes.append(((np.arange(g.C)[:, None] + s[None, :]) * h).reshape(-1))
                wts.append((np.tile(w1[None, :], (g.C, 1)) * h * dom.lengths[k]).reshape(-1))
        mesh = np.meshgrid(*axes, indexing="ij")
        xi = np.stack([m.reshape(-1) for m in mesh], axis=1)
        wmesh = np.meshgrid(*wts, indexing="ij")
        w = np.prod(np.stack([m.reshape(-1) for m in wmesh], axis=1), axis=1)
        dtype, device = self.cache.dtype, self.cache.device
        X = dom.from_unit(torch.tensor(xi, dtype=dtype, device=device))
        return X, torch.tensor(w, dtype=dtype, device=device)

    def _boundary_term(self, z_fn, box, level: int) -> float:
        """Known Dirichlet boundary error: coefficient * integral e_bc * dn z."""
        pb = self.problem
        if box is None or self.cache.model is None:
            return 0.0
        names = pb.domain.names
        total = 0.0
        for d in pb.dirichlet_dims:
            coef = pb.dirichlet_flux(d)
            if coef == 0.0:
                continue
            if box[d][0] > 1e-12 or box[d][1] < 1.0 - 1e-12:
                continue
            for side in (0, 1):
                X, w = self._face_quadrature(d, side, level)
                with torch.no_grad():
                    v = self.cache.model(X).reshape(-1)
                e_bc = v - pb.dirichlet_value(X).reshape(-1)
                zd = partials(z_fn, X, names, {f"u_{names[d]}"}, create_graph=False)
                normal = -1.0 if side == 0 else 1.0
                total += coef * float((w * e_bc * normal * zd[f"u_{names[d]}"]).sum())
        return total

    def certified_bound(self, program: Program, level: int = 2, res=None) -> dict:
        """Gram-orthonormalised lower bound E_M = ||P_span(q) e|| / ||v|| from phys probes.

        q_i = L* z_i / ||L* z_i||.  All probes are evaluated on one common quadrature so the
        Gram matrix and the measurement values refer to the same functions; rank-deficient Gram
        matrices are pseudo-inverted (periodic/missing-direction probes can be duplicates).
        """
        if res is None:
            res = self.run(program)
        pb, g = self.problem, self.grid
        scan = self.cache.scan(self.scan_level)
        idxs = g.all_cells()
        self.cache.ensure_cells([(tuple(i), level) for i in idxs])
        cells = [self.cache.cell(i, level) for i in idxs]
        X = torch.cat([c["X"] for c in cells])
        w = torch.cat([c["w"] for c in cells])
        v = torch.cat([c["v"] for c in cells])
        names = pb.domain.names
        ids, rows, ds = [], [], []
        for m in program.measurements:
            if m.proj != "phys":
                continue
            out = res.measurements.get(m.id)
            if out is None or not out.valid or not (out.adjoint_norm > 0):
                continue
            z_fn, _ = test_function(m.test, pb.domain, peak_unit=scan["peak_unit"],
                                    spatial_order=1, periodic_modes=True)
            zd = partials(z_fn, X, names, pb.adjoint_needs, create_graph=False)
            Lz = pb.adjoint(zd, v, X)
            den = float(torch.sqrt((w * Lz * Lz).sum()))
            if not (den > 0.0):
                continue
            ids.append(m.id)
            rows.append(Lz / den)
            ds.append(out.value * out.adjoint_norm / den)
        if not ids:
            return {"ids": [], "d": [], "G": [], "E_rel": 0.0, "rank": 0}
        Q = torch.stack(rows, dim=1)
        G = (Q * w[:, None]).T @ Q
        d = torch.tensor(ds, dtype=G.dtype)
        gnp = G.double().cpu().numpy()
        dnp = d.double().cpu().numpy()
        vals, vecs = np.linalg.eigh(0.5 * (gnp + gnp.T))
        keep = vals > 1e-10 * max(float(vals.max()), 1e-30)
        inv = vecs[:, keep] @ np.diag(1.0 / vals[keep]) @ vecs[:, keep].T
        e2 = float(dnp @ inv @ dnp)
        return {"ids": ids, "d": [float(x) for x in dnp], "G": gnp.tolist(),
                "E_rel": math.sqrt(max(e2, 0.0)), "rank": int(keep.sum()),
                "v_norm": float(scan["v_norm"])}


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


def static_cost(program: Program, grid: CellGrid, cost_model: CostModel, scan_level: int = 1,
                certified: bool = False):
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
            level = grid.effective_level(m.level,
                                         *resolution_needs(m.test, grid.domain, certified))
            if level is None:
                continue
            _, box = compile_expr(m.test, grid.domain, peak_unit=peak_unit,
                                  periodic_modes=certified)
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
