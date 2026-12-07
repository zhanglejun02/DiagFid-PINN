"""Run provenance, code/prompt hashing and stage-scoped cache stamps.

Training snapshots and continuation menus depend on the PDEs, network, optimisers, repair
actions, budgets and scoring grids — not on which prediction head or proposer is later used
during program evolution. Separating the stamps prevents two opposite mistakes:

1. silently reusing pre-fix snapshots, features or evolved programs after source-code changes;
2. throwing away expensive PINN runs when only ``evolution.head`` or ``evolution.n_stages``
   is updated after the development-set pilot.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import subprocess
import sys
from functools import cache
from pathlib import Path

import diagfid
from diagfid.evolution.proposers import load_prompt
from diagfid.utils.io import load_json, save_json, stable_hash

# Increment whenever the on-disk layout or numerical semantics of stored artifacts change.
ARTIFACT_SCHEMA_VERSION = 2

_TRACKED_PACKAGES = (
    "diagfid",
    "torch",
    "numpy",
    "scipy",
    "scikit-learn",
    "pyyaml",
    "pytorch-optimizer",
)

_CODE_GROUPS: dict[str, tuple[str, ...]] = {
    "training": (
        "pdes",
        "pinn",
        "repair",
        "experiments/tasks.py",
        "experiments/splits.py",
        "utils/autodiff.py",
        "utils/seeding.py",
    ),
    "reference": ("reference",),
    "diagnostics": ("diagnostics",),
    "evolution": ("heads", "evolution"),
    "evaluation": (
        "experiments/evaluation.py",
        "experiments/gates.py",
        "experiments/methods.py",
        "analysis/stats.py",
    ),
}


def _pkg_root() -> Path:
    return Path(diagfid.__file__).resolve().parent


def _hash_paths(root: Path, rels: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    files: list[Path] = []
    for rel in rels:
        target = root / rel
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            files.extend(
                p for p in target.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".md")
            )
    for f in sorted(set(files)):
        h.update(str(f.relative_to(root)).replace("\\", "/").encode())
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


@cache
def code_hashes() -> dict[str, str]:
    root = _pkg_root()
    return {group: _hash_paths(root, rels) for group, rels in _CODE_GROUPS.items()}


@cache
def prompt_sha256(name: str = "propose_program.md") -> str:
    return hashlib.sha256(load_prompt(name).encode()).hexdigest()[:16]


def git_info() -> dict[str, object]:
    repo = _pkg_root().parent.parent
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=3,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain", "--", "src", "scripts", "configs"],
            stderr=subprocess.DEVNULL, text=True, timeout=3,
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def package_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in _TRACKED_PACKAGES:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "missing"
    return out


def training_comparable_config(cfg: dict) -> dict:
    """Subset of configuration that governs plan, warm-up snapshots and continuation menus."""
    budget = {
        k: v for k, v in (cfg.get("budget") or {}).items()
        if k not in ("diag_cap_frac", "diag_cap_cu")
    }
    diag = cfg.get("diagnostics") or {}
    return {
        "seed": cfg.get("seed"),
        "tasks": cfg.get("tasks"),
        "seeds": cfg.get("seeds"),
        "held_out_families": cfg.get("held_out_families"),
        "family_order": cfg.get("family_order"),
        "dev_orders": cfg.get("dev_orders"),
        "param_space": cfg.get("param_space"),
        "train": cfg.get("train"),
        "budget": budget,
        "actions": cfg.get("actions"),
        "reference": cfg.get("reference"),
        "diagnostics": {
            "residual_cost_ratio": diag.get("residual_cost_ratio"),
            "probe_n": diag.get("probe_n"),
            "fingerprint_configs": diag.get("fingerprint_configs"),
        },
    }


def score_stamp(cfg: dict) -> str:
    ch = code_hashes()
    return stable_hash({
        "schema": ARTIFACT_SCHEMA_VERSION,
        "training_cfg": training_comparable_config(cfg),
        "reference_cfg": cfg.get("reference"),
        "code": {"training": ch["training"], "reference": ch["reference"]},
    }, n=16)


def features_stamp(cfg: dict) -> str:
    ch = code_hashes()
    return stable_hash({
        "schema": ARTIFACT_SCHEMA_VERSION,
        "training_cfg": training_comparable_config(cfg),
        "diagnostics_cfg": cfg.get("diagnostics"),
        "code": {"training": ch["training"], "diagnostics": ch["diagnostics"]},
    }, n=16)


def evolution_stamp(
    cfg: dict,
    arm: str,
    kind: str,
    n_stages: int | None = None,
    llm_model: str | None = None,
    prompt_hash: str | None = None,
) -> str:
    ch = code_hashes()
    evo = cfg.get("evolution") or {}
    diag = cfg.get("diagnostics") or {}
    payload = {
        "schema": ARTIFACT_SCHEMA_VERSION,
        "training_cfg": training_comparable_config(cfg),
        "diagnostics": {
            "grid": diag.get("grid"),
            "scan_level": diag.get("scan_level"),
            "residual_cost_ratio": diag.get("residual_cost_ratio"),
            "initial_cost_ratio": diag.get("initial_cost_ratio"),
        },
        "diag_cap_cu": (cfg.get("budget") or {}).get("diag_cap_cu"),
        "error_floor": (cfg.get("evaluation") or {}).get("error_floor"),
        "evolution": {
            "n_stages": evo.get("n_stages") if n_stages is None else int(n_stages),
            "configs_per_stage": evo.get("configs_per_stage"),
            "candidates_per_stage": evo.get("candidates_per_stage"),
            "population": evo.get("population"),
            "head": evo.get("head", "ridge"),
            "head_kw": evo.get("head_kw") or {},
            "promotion": evo.get("promotion"),
        },
        "arm": arm,
        "proposer": kind,
        "code": {
            "training": ch["training"],
            "reference": ch["reference"],
            "diagnostics": ch["diagnostics"],
            "evolution": ch["evolution"],
        },
    }
    if kind == "llm":
        llm_cfg = evo.get("llm") or {}
        payload["llm"] = {
            "model": llm_model,
            "temperature": llm_cfg.get("temperature", 0.7),
            "prompt_sha256": prompt_hash or prompt_sha256(),
        }
    return stable_hash(payload, n=16)


def build_manifest(cfg: dict, existing: dict | None = None) -> dict:
    ch = code_hashes()
    prev = dict(existing or {})
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "experiment": cfg.get("experiment"),
        "git": git_info(),
        "packages": package_versions(),
        "code_hashes": ch,
        "prompt_sha256": prompt_sha256(),
        "stamps": {
            "training": stable_hash(training_comparable_config(cfg), n=16),
            "score": score_stamp(cfg),
            "features": features_stamp(cfg),
        },
        "evolution_head": {
            "head": (cfg.get("evolution") or {}).get("head", "ridge"),
            "head_kw": (cfg.get("evolution") or {}).get("head_kw") or {},
        },
        "llm_runs": prev.get("llm_runs", {}),
    }


def write_manifest(root: str | Path, cfg: dict, llm_update: dict | None = None) -> dict:
    root = Path(root)
    mpath = root / "manifest.json"
    existing = load_json(mpath) if mpath.exists() else None
    manifest = build_manifest(cfg, existing)
    if llm_update:
        manifest["llm_runs"].update(llm_update)
    save_json(manifest, mpath)
    return manifest
