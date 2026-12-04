"""Small, fixed problem instances shared by the tests."""

POISSON = {"modes": [[1, 1, 1.0], [2, 3, 0.3]], "bump": {"x0": 0.4, "y0": 0.6, "s": 0.15, "b": 0.5}}
HEAT = {"kx": 0.1, "ky": 0.02, "T": 1.0, "modes": [[1, 1, 1.0], [3, 2, 0.4]]}
BURGERS = {"nu": 0.05, "T": 0.5, "ic": {"a1": 1.0, "a2": 0.3, "k2": 2, "phase": 0.5}}
ALLEN_CAHN = {"D": 1e-3, "gamma": 3.0, "T": 0.5, "ic_shape": "cos", "scale": 0.8}
WAVE = {"c": 1.0, "T": 1.0, "modes": [[1, 1.0], [3, 0.4]]}

ALL = {
    "poisson2d": POISSON,
    "heat2d": HEAT,
    "burgers1d": BURGERS,
    "allen_cahn1d": ALLEN_CAHN,
    "wave1d": WAVE,
}
