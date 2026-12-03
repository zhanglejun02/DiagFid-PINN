from __future__ import annotations

import copy
from pathlib import Path

from diagfid.utils.io import deep_update, load_yaml

FINE_TAIL = [0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 1.0]

DEFAULT_CONFIG: dict = {
    "experiment": "default",
    "out_dir": "runs/default",
    "seed": 20261204,
    "tasks": {
        "poisson2d": {"dev": 10, "promotion": 3, "hidden": 6},
        "heat2d": {"dev": 10, "promotion": 3, "hidden": 6},
        "burgers1d": {"dev": 10, "promotion": 3, "hidden": 6},
        "allen_cahn1d": {"dev": 10, "promotion": 3, "hidden": 6},
        "wave1d": {"dev": 0, "promotion": 0, "hidden": 12},
    },
    "seeds": {"dev": 2, "promotion": 2, "hidden": 3},
    "held_out_families": ["wave1d"],
    "family_order": ["poisson2d", "heat2d", "burgers1d", "allen_cahn1d"],
    "dev_orders": ["stratified", "blocked", "blocked_reverse"],
    "param_space": {},
    "train": {},
    "budget": {
        "warmup_cu": 3000,
        "mechanism_cu": 17000,
        "diag_cap_frac": 0.10,
        "checkpoints": [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, *FINE_TAIL],
        "replicates": {"configs_per_family": 2, "n": 2},
        "probe": {"interior": 1024, "boundary": 256, "initial": 256, "periodic": 128},
    },
    "actions": {},
    "diagnostics": {
        "grid": {},
        "scan_level": 1,
        "residual_cost_ratio": 0.5,
        "initial_cost_ratio": 0.25,
        "probe_n": 1024,
        "raw_field_n": 16,
        "fingerprint_configs": 12,
    },
    "reference": {"grids": {}},
    "evolution": {
        "proposers": ["llm", "mutation"],
        "arms": ["phys", "plain"],
        "llm": {"model": None, "temperature": 0.7},
        "n_stages": 6,
        "configs_per_stage": 4,
        "candidates_per_stage": 8,
        "population": 4,
        "head": "ridge",
        "promotion": {"kind": "bootstrap", "min_prob": 0.9, "min_effect": 0.0, "tie_tol": 0.02},
    },
    "evaluation": {
        "error_floor": 1e-10,
        "tie_tol": 0.05,
        "trial_frac": 0.01,
        "thresholds": {
            "poisson2d": 1e-3, "heat2d": 1e-3, "burgers1d": 1e-3, "allen_cahn1d": 1e-2,
            "wave1d": 1e-2,
        },
        "n_boot": 10000,
    },
}


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        cfg = deep_update(cfg, load_yaml(path))
    if overrides:
        cfg = deep_update(cfg, overrides)
    b = cfg["budget"]
    b["total_cu"] = b["warmup_cu"] + b["mechanism_cu"]
    b["diag_cap_cu"] = b["diag_cap_frac"] * b["total_cu"]
    return cfg
