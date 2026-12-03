"""Fixed measurement programs: the evolution starting points and the fixed-library baselines."""

from __future__ import annotations

from diagfid.diagnostics.dsl import Feature, Limits, Measurement, Program, validate


def _mode(dim, k, phase="sin"):
    return {"op": "mode", "dim": dim, "k": k, "phase": phase}


def _mul(a, b):
    return {"op": "mul", "args": [a, b]}


def fixed_library(proj: str = "phys") -> Program:
    """Multi-scale library: three spatial scales, a mixed mode, and an early/late time contrast."""
    ms = [
        Measurement("m1", _mode("x", 1), proj, 1),
        Measurement("m2", _mode("x", 4), proj, 2),
        Measurement("m3", _mode("x", 12), proj, 3),
        Measurement("m4", _mul(_mode("x", 2), _mode("y", 2)), proj, 2),
        Measurement("m5", _mul(_mode("x", 2), {"op": "twin", "c": 0.0, "w": 0.35}), proj, 2),
        Measurement("m6", _mul(_mode("x", 2), {"op": "twin", "c": 0.65, "w": 0.35}), proj, 2),
    ]
    fs = [
        Feature("f_mid_low", "logratio", ["m2", "m1"]),
        Feature("f_high_mid", "logratio", ["m3", "m2"]),
        Feature("f_late_early", "logratio", ["m6", "m5"]),
    ]
    p = Program(f"fixed_{proj}", ms, fs, meta={"origin": "fixed library"})
    validate(p)
    return p


DUAL_LIMITS = Limits(max_measurements=16, max_features=0)


def dual_basis(proj: str = "phys") -> Program:
    """Larger fixed basis approximating a residual dual norm on low modes (costed baseline)."""
    ms = []
    for kx in (1, 2, 4, 8):
        for ky in (1, 3):
            ms.append(Measurement(f"d{kx}_{ky}", _mul(_mode("x", kx), _mode("y", ky)), proj, 2))
    for kx in (1, 2, 4, 8):
        for c in (0.0, 0.6):
            tw = {"op": "twin", "c": c, "w": 0.4}
            ms.append(Measurement(f"t{kx}_{int(c * 10)}", _mul(_mode("x", kx), tw), proj, 2))
    p = Program(f"dual_{proj}", ms, meta={"origin": "dual basis"})
    validate(p, DUAL_LIMITS)
    return p
