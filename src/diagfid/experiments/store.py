from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from diagfid.utils.io import load_json, save_json


class Store:
    """File layout of one experiment directory. Every stage is resumable: finished items are
    detected from their output files and skipped."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, *parts) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # plan / config
    def plan(self) -> dict:
        return load_json(self.root / "plan.json")

    # warm-up
    def snapshot_path(self, case_id: str) -> Path:
        return self.path("warmup", f"{case_id}.pt")

    def save_snapshot(self, case_id: str, snap: dict) -> None:
        tmp = self.snapshot_path(case_id).with_suffix(".tmp")
        torch.save(snap, tmp)
        tmp.replace(self.snapshot_path(case_id))

    def load_snapshot(self, case_id: str) -> dict:
        return torch.load(self.snapshot_path(case_id), weights_only=False)

    def warmup_info(self, case_id: str) -> dict:
        return load_json(self.path("warmup", f"{case_id}.json"))

    # menu
    def menu_paths(self, case_id: str, action: str, rep: int) -> tuple[Path, Path]:
        base = self.path("menu", case_id, f"{action}_r{rep}")
        return base.with_suffix(".json"), base.with_suffix(".npz")

    def save_menu(self, case_id, action, rep, meta: dict, preds: np.ndarray) -> None:
        jp, npz = self.menu_paths(case_id, action, rep)
        np.savez_compressed(npz.with_suffix(".tmp.npz"), preds=preds.astype(np.float32))
        npz.with_suffix(".tmp.npz").replace(npz)
        save_json(meta, jp)

    def menu_done(self, case_id, action, rep) -> bool:
        jp, npz = self.menu_paths(case_id, action, rep)
        return jp.exists() and npz.exists()

    def menu_runs(self, case_id: str) -> list[tuple[str, int]]:
        d = self.root / "menu" / case_id
        if not d.exists():
            return []
        out = []
        for p in sorted(d.glob("*_r*.json")):
            a, r = p.stem.rsplit("_r", 1)
            out.append((a, int(r)))
        return out

    # generic json helpers
    def save(self, rel: str, obj) -> None:
        save_json(obj, self.path(rel))

    def load(self, rel: str):
        return load_json(self.root / rel)

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def write_text(self, rel: str, text: str) -> None:
        self.path(rel).write_text(text)

    def dump_config(self, cfg: dict) -> None:
        self.path("config.json").write_text(json.dumps(cfg, indent=1))
