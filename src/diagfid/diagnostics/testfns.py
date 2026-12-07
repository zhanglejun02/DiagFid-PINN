"""Test functions of the diagnostic DSL, compiled to torch closures on unit coordinates.

Every compiled test function is multiplied by an admissibility envelope that vanishes to second
order on spatial boundaries and at the terminal time. Integration by parts then produces no
unknown boundary terms, and the only extra terms come from the (known) initial-data error.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from diagfid.diagnostics.quadrature import Box
from diagfid.pdes.base import Domain

UnitFn = Callable[[torch.Tensor], torch.Tensor]


def _phi(s: torch.Tensor) -> torch.Tensor:
    """C^7 compact bump (1 - s^2)^8 on |s| < 1.

    L* z loses two derivatives; with lower powers the kink at the support edge, which generally
    falls inside a quadrature cell, limits composite Gauss-Legendre accuracy to ~1e-3.
    """
    return torch.clamp(1.0 - s * s, min=0.0) ** 8


def envelope(domain: Domain) -> UnitFn:
    sp = domain.spatial_indices
    ti = domain.time_index

    def E(xi: torch.Tensor) -> torch.Tensor:
        out = torch.ones(xi.shape[0], dtype=xi.dtype, device=xi.device)
        for d in sp:
            out = out * (4.0 * xi[:, d] * (1.0 - xi[:, d])) ** 2
        if ti is not None:
            out = out * (1.0 - xi[:, ti]) ** 2
        return out

    return E


def _full_box(domain: Domain) -> Box:
    return [(0.0, 1.0)] * domain.dim


def _intersect(a: Box | None, b: Box | None) -> Box | None:
    if a is None or b is None:
        return None
    out = []
    for (a0, a1), (b0, b1) in zip(a, b):
        lo, hi = max(a0, b0), min(a1, b1)
        if hi <= lo:
            return None
        out.append((lo, hi))
    return out


def _hull(a: Box | None, b: Box | None) -> Box | None:
    if a is None:
        return b
    if b is None:
        return a
    return [(min(a0, b0), max(a1, b1)) for (a0, a1), (b0, b1) in zip(a, b)]


def compile_expr(
    expr: dict, domain: Domain, peak_unit: list[float] | None = None
) -> tuple[UnitFn, Box | None]:
    """Compile an expression tree into (f(xi), support box in unit coordinates).

    Dimensions a problem does not have (``t`` for steady problems, ``y`` in 1-D) make the
    corresponding factor constant, so one program runs unchanged on every family.
    """
    op = expr["op"]
    names = domain.names
    full = _full_box(domain)

    if op == "const":
        return (lambda xi: torch.ones(xi.shape[0], dtype=xi.dtype, device=xi.device)), full

    if op == "mode":
        dim = expr["dim"]
        if dim not in names:
            return compile_expr({"op": "const"}, domain)
        d, k = names.index(dim), float(expr["k"])
        trig = torch.cos if expr.get("phase", "sin") == "cos" else torch.sin
        return (lambda xi: trig(k * math.pi * xi[:, d])), full

    if op in ("bump", "twin", "band"):
        centers, widths = _bump_spec(expr, domain, peak_unit)
        if not centers:
            return compile_expr({"op": "const"}, domain)
        box = list(full)
        for d, c in centers.items():
            w = widths[d]
            lo, hi = max(0.0, c - w), min(1.0, c + w)
            if hi <= lo:
                return (lambda xi: torch.zeros(xi.shape[0], dtype=xi.dtype, device=xi.device)), None
            box[d] = (lo, hi)
        items = [(d, centers[d], widths[d]) for d in centers]

        def f(xi):
            out = torch.ones(xi.shape[0], dtype=xi.dtype, device=xi.device)
            for d, c, w in items:
                out = out * _phi((xi[:, d] - c) / w)
            return out

        return f, box

    if op in ("add", "mul"):
        (fa, ba), (fb, bb) = (compile_expr(a, domain, peak_unit) for a in expr["args"])
        if op == "add":
            return (lambda xi: fa(xi) + fb(xi)), _hull(ba, bb)
        return (lambda xi: fa(xi) * fb(xi)), _intersect(ba, bb)

    if op == "scale":
        fa, ba = compile_expr(expr["arg"], domain, peak_unit)
        s = float(expr["s"])
        return (lambda xi: s * fa(xi)), ba

    raise ValueError(f"unknown test-function op {op!r}")


def _bump_spec(expr: dict, domain: Domain, peak_unit) -> tuple[dict[int, float], dict[int, float]]:
    names = domain.names
    op = expr["op"]
    if op == "twin":
        if "t" not in names:
            return {}, {}
        d = names.index("t")
        return {d: float(expr["c"])}, {d: float(expr["w"])}
    if op == "band":
        dim = expr["dim"]
        if dim not in names or dim == "t":
            return {}, {}
        d = names.index(dim)
        return {d: 0.0 if expr.get("side", "lo") == "lo" else 1.0}, {d: float(expr["w"])}
    c, w = expr["c"], expr["w"]
    if c == "peak":
        if peak_unit is None:
            raise ValueError("peak-centred bump needs the runtime peak location")
        centers = {d: float(peak_unit[d]) for d in range(domain.dim)}
    else:
        centers = {names.index(k): float(v) for k, v in c.items() if k in names}
    if isinstance(w, dict):
        widths = {names.index(k): float(v) for k, v in w.items() if k in names}
    else:
        widths = {d: float(w) for d in centers}
    centers = {d: c for d, c in centers.items() if d in widths}
    return centers, widths


def test_function(expr: dict, domain: Domain, peak_unit=None) -> tuple[UnitFn, Box | None]:
    """Admissible test function z(X) on physical points, and its support box."""
    f, box = compile_expr(expr, domain, peak_unit)
    E = envelope(domain)

    def z(X: torch.Tensor) -> torch.Tensor:
        xi = domain.to_unit(X)
        return E(xi) * f(xi)

    return z, box


def resolution_needs(expr: dict) -> tuple[float, float]:
    """(largest mode number, smallest bump half-width) appearing in an expression."""
    op = expr["op"]
    if op in ("add", "mul"):
        parts = [resolution_needs(a) for a in expr["args"]]
        return max(p[0] for p in parts), min(p[1] for p in parts)
    if op == "scale":
        return resolution_needs(expr["arg"])
    if op == "mode":
        return float(expr["k"]), 1.0
    if op in ("twin", "band"):
        return 0.0, float(expr["w"])
    if op == "bump":
        w = expr["w"]
        return 0.0, float(min(w.values()) if isinstance(w, dict) else w)
    return 0.0, 1.0


def expr_depth(expr: dict) -> int:
    op = expr["op"]
    if op in ("add", "mul"):
        return 1 + max(expr_depth(a) for a in expr["args"])
    if op == "scale":
        return 1 + expr_depth(expr["arg"])
    return 1


def expr_nodes(expr: dict) -> int:
    op = expr["op"]
    if op in ("add", "mul"):
        return 1 + sum(expr_nodes(a) for a in expr["args"])
    if op == "scale":
        return 1 + expr_nodes(expr["arg"])
    return 1


def uses_peak(expr: dict) -> bool:
    op = expr["op"]
    if op in ("add", "mul"):
        return any(uses_peak(a) for a in expr["args"])
    if op == "scale":
        return uses_peak(expr["arg"])
    return op == "bump" and expr.get("c") == "peak"


def peak_width(expr: dict) -> float:
    op = expr["op"]
    if op in ("add", "mul"):
        return max(peak_width(a) for a in expr["args"])
    if op == "scale":
        return peak_width(expr["arg"])
    if op == "bump" and expr.get("c") == "peak":
        w = expr["w"]
        return max(w.values()) if isinstance(w, dict) else float(w)
    return 0.0
