from __future__ import annotations

import copy
import json
from pathlib import Path

from diagfid.experiments.provenance import (
    ARTIFACT_SCHEMA_VERSION,
    code_hashes,
    training_comparable_config,
)
from diagfid.utils.io import deep_update, load_yaml, stable_hash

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
        "pilot_stages": 3,
        "configs_per_stage": 4,
        "candidates_per_stage": 8,
        "population": 4,
        "head": "ridge",
        "head_kw": {},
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
    # One calibrated coefficient. Training-step accounting, raw fields, probes and fingerprints
    # read it from the trainer; projections read it from diagnostics. Copying here keeps them
    # from drifting when only the diagnostics entry is edited.
    cfg["train"]["residual_cost_ratio"] = cfg["diagnostics"]["residual_cost_ratio"]
    return cfg


class ConfigConflict(RuntimeError):
    """A resume would mix a new configuration with artifacts from a different one."""


def comparable_config(cfg: dict) -> dict:
    """Configuration subset that governs plan, warm-up snapshots and continuation menus.

    Downstream settings (``evolution.*``, ``evaluation.*``, ``budget.diag_cap_frac``) have their
    own stage stamps so changing ``evolution.head`` after the pilot does not discard PINN runs.
    """
    return training_comparable_config(cfg)


def config_fingerprint(cfg: dict) -> str:
    return stable_hash(comparable_config(cfg), n=16)


def differing_paths(a, b, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        paths = []
        for key in sorted(set(a) | set(b), key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in a or key not in b:
                paths.append(path)
            else:
                paths.extend(differing_paths(a[key], b[key], path))
        return paths
    if a != b:
        return [prefix or "<root>"]
    return []


def require_compatible(cfg: dict, root: str | Path) -> None:
    """Refuse to resume a directory whose training configuration or code version differs.

    Pre-fix directories without ``manifest.json``, directories with a different schema version,
    and directories whose training-code hash changed are rejected so bug fixes never silently
    reuse stale snapshots or menus. Downstream stage changes (features, evolution head, LLM
    model, prompt) are tracked by stage-specific stamps without discarding PINN runs.
    """
    root = Path(root)
    cfg_path = root / "config.json"
    plan_path = root / "plan.json"
    manifest_path = root / "manifest.json"
    if not cfg_path.exists() and not plan_path.exists() and not manifest_path.exists():
        return
    if not cfg_path.exists():
        raise ConfigConflict(
            f"{root} 里已经有 plan.json，但没有 config.json，无法核对这次配置是不是同一次实验。"
            "请换一个新的 --out 目录。")
    if not manifest_path.exists():
        raise ConfigConflict(
            f"{root} 缺少 manifest.json（由旧版代码生成），无法保证快照和菜单未受历史问题影响。"
            "请换一个新的 --out 目录。")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ConfigConflict(
            f"{root} 的产物版本为 {manifest.get('schema_version')}，当前要求 "
            f"{ARTIFACT_SCHEMA_VERSION}。请换一个新的 --out 目录。")
    saved_train_code = (manifest.get("code_hashes") or {}).get("training")
    current_train_code = code_hashes()["training"]
    if saved_train_code != current_train_code:
        raise ConfigConflict(
            f"{root} 的训练代码指纹 ({saved_train_code}) 与当前代码 ({current_train_code}) 不一致 "
            "(code_hashes.training)。训练/求解相关代码已更新，请换一个新的 --out 目录。")
    stored = json.loads(cfg_path.read_text())
    if config_fingerprint(stored) == config_fingerprint(cfg):
        return
    keys = differing_paths(comparable_config(stored), comparable_config(cfg))
    shown = ", ".join(keys[:20])
    extra = "" if len(keys) <= 20 else f" 等 {len(keys)} 项"
    raise ConfigConflict(
        f"{root} 是用另一份配置生成的，不能在这个目录上续跑。不一致的项: {shown}{extra}。"
        "请换一个新的 --out 目录。修改种子、预算或任务后继续用原目录会复用旧计划。")
