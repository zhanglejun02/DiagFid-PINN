"""Parameter spaces for configuration generation (the varied dimensions of proposal §7.1)."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_SPACES: dict = {
    "poisson2d": {"n_modes": [1, 3], "max_mode": 6, "amp": [0.2, 1.0], "bump_prob": 0.6,
                  "bump_s": [0.05, 0.2], "bump_b": [0.3, 1.0]},
    "heat2d": {"k": [0.005, 0.1], "n_modes": [1, 2], "max_mode": 4, "amp": [0.5, 1.5],
               "T": [0.5, 2.0], "max_decay": 6.0},
    "burgers1d": {"nu": [0.0025, 0.03], "T": [0.5, 1.0], "a1": [0.7, 1.2], "second_prob": 0.5,
                  "a2": [0.1, 0.4], "k2": [2, 3]},
    "allen_cahn1d": {"D": [5e-4, 5e-3], "gamma": [2.0, 5.0], "scale": [0.6, 1.2],
                     "T": [0.5, 1.0], "ic_shape": "cos"},
    "wave1d": {"c": [0.8, 2.0], "T": [0.5, 1.0], "n_modes": [1, 2], "max_mode": 4,
               "amp": [0.3, 1.0]},
}


def _logu(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _u(rng, lo, hi, nd=4):
    return round(float(rng.uniform(lo, hi)), nd)


def sample_params(family: str, rng: np.random.Generator, space: dict | None = None) -> dict:
    s = {**DEFAULT_SPACES[family], **(space or {})}
    if family == "poisson2d":
        modes = []
        for _ in range(int(rng.integers(s["n_modes"][0], s["n_modes"][1] + 1))):
            m, n = (int(v) for v in rng.integers(1, s["max_mode"] + 1, 2))
            modes.append([m, n, round(float(rng.choice([-1, 1]) * rng.uniform(*s["amp"])), 4)])
        p = {"modes": modes}
        if rng.random() < s["bump_prob"]:
            p["bump"] = {"x0": _u(rng, 0.3, 0.7), "y0": _u(rng, 0.3, 0.7),
                         "s": round(_logu(rng, *s["bump_s"]), 4), "b": _u(rng, *s["bump_b"])}
        return p
    if family == "heat2d":
        while True:
            kx, ky = round(_logu(rng, *s["k"]), 5), round(_logu(rng, *s["k"]), 5)
            T = _u(rng, *s["T"], nd=3)
            amp = _u(rng, *s["amp"])
            modes = []
            for j in range(int(rng.integers(s["n_modes"][0], s["n_modes"][1] + 1))):
                m, n = (int(v) for v in rng.integers(1, s["max_mode"] + 1, 2))
                modes.append([m, n, round(amp * (1.0 if j == 0 else rng.uniform(0.2, 0.6)), 4)])
            decay = math.pi**2 * (kx * modes[0][0] ** 2 + ky * modes[0][1] ** 2) * T
            if decay <= s["max_decay"]:
                return {"kx": kx, "ky": ky, "T": T, "modes": modes}
    if family == "burgers1d":
        ic = {"a1": _u(rng, *s["a1"])}
        if rng.random() < s["second_prob"]:
            ic.update(a2=_u(rng, *s["a2"]), k2=int(rng.choice(s["k2"])),
                      phase=_u(rng, 0, 2 * math.pi))
        return {"nu": round(_logu(rng, *s["nu"]), 6), "T": _u(rng, *s["T"], nd=3), "ic": ic}
    if family == "allen_cahn1d":
        return {"D": round(_logu(rng, *s["D"]), 6), "gamma": _u(rng, *s["gamma"], nd=3),
                "scale": _u(rng, *s["scale"]), "T": _u(rng, *s["T"], nd=3),
                "ic_shape": s["ic_shape"]}
    if family == "wave1d":
        ks = rng.choice(np.arange(1, s["max_mode"] + 1),
                        int(rng.integers(s["n_modes"][0], s["n_modes"][1] + 1)), replace=False)
        modes = [[int(k), _u(rng, *s["amp"])] for k in sorted(ks)]
        return {"c": _u(rng, *s["c"], nd=3), "T": _u(rng, *s["T"], nd=3), "modes": modes}
    raise ValueError(family)
