"""Evaluates diagnostic programs on stored decision-point snapshots."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from diagfid import ACTIONS
from diagfid.diagnostics.dsl import Program
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import CostModel, Interpreter
from diagfid.diagnostics.quadrature import CellGrid
from diagfid.heads.evaluation import grouped_cv
from diagfid.heads.models import RidgeHead, make_head


@dataclass
class Case:
    """One decision point: a (configuration, training seed) pair after warm-up."""

    case_id: str
    config_id: str
    family: str
    split: str
    seed: int
    base: dict[str, float]
    losses: dict[str, float]
    extra: dict = field(default_factory=dict)

    def loss_vector(self) -> np.ndarray:
        return np.array([self.losses.get(a, np.nan) for a in ACTIONS], float)


def base_matrix(cases: Sequence[Case], keys: list[str] | None = None) -> tuple[np.ndarray, list]:
    keys = keys or sorted({k for c in cases for k in c.base})
    X = np.array([[c.base.get(k, np.nan) for k in keys] for c in cases], float)
    return X, keys


def loss_matrix(cases: Sequence[Case]) -> np.ndarray:
    return np.stack([c.loss_vector() for c in cases])


class ProgramEvaluator:
    """Runs programs on cases. Field values are cached per case, but each program is charged
    for every (cell, level) block it touches, so caching never makes a program cheaper."""

    def __init__(self, cases: Sequence[Case], model_loader: Callable[[Case], tuple],
                 cost_model: CostModel, grid_cfg: dict | None = None, scan_level: int = 1):
        self.cases = {c.case_id: c for c in cases}
        self.loader = model_loader
        self.cost_model = cost_model
        self.grid_cfg = grid_cfg or {}
        self.scan_level = scan_level
        self._caches: dict[str, FieldCache] = {}
        self._memo: dict[tuple[str, str], tuple[dict, float]] = {}
        self.n_program_runs = 0

    def add_cases(self, cases: Sequence[Case]) -> None:
        for c in cases:
            self.cases[c.case_id] = c

    def _cache(self, cid: str) -> FieldCache:
        if cid not in self._caches:
            problem, model, dtype, device = self.loader(self.cases[cid])
            grid = CellGrid(problem.domain, self.grid_cfg.get("cells_per_dim"),
                            self.grid_cfg.get("nodes"))
            self._caches[cid] = FieldCache(problem, model, grid, dtype, device)
        return self._caches[cid]

    def run_case(self, program: Program, cid: str) -> tuple[dict[str, float], float]:
        key = (program.signature(), cid)
        if key not in self._memo:
            res = Interpreter(self._cache(cid), self.cost_model, self.scan_level).run(program)
            self._memo[key] = (res.features, res.cost_cu)
            self.n_program_runs += 1
        return self._memo[key]

    def features(self, program: Program, case_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        names = program.feature_names()
        F = np.full((len(case_ids), len(names)), np.nan)
        cost = np.zeros(len(case_ids))
        for i, cid in enumerate(case_ids):
            feats, c = self.run_case(program, cid)
            F[i] = [feats.get(n, np.nan) for n in names]
            cost[i] = c
        return F, cost


@dataclass
class Fitness:
    regret: float
    regret_by_config: dict[str, float]
    cost: float
    n_cases: int


def program_fitness(evaluator: ProgramEvaluator, program: Program, cases: Sequence[Case],
                    base_keys: list[str], head: str = "ridge", head_kw: dict | None = None,
                    n_splits: int = 5) -> Fitness:
    ids = [c.case_id for c in cases]
    F, cost = evaluator.features(program, ids)
    Xb, _ = base_matrix(cases, base_keys)
    X = np.hstack([Xb, F])
    L = loss_matrix(cases)
    groups = np.array([c.config_id for c in cases])
    fams = np.array([c.family for c in cases])

    def make():
        return make_head(head, **(head_kw or {})) if head != "ridge" else RidgeHead(**(head_kw
                                                                                        or {}))

    res = grouped_cv(make, X, L, groups, fams, n_splits)
    by_cfg = {g: float(res.regret[groups == g].mean()) for g in np.unique(groups)}
    return Fitness(float(np.mean(list(by_cfg.values()))), by_cfg, float(cost.mean()), len(ids))


def transfer_regret(evaluator: ProgramEvaluator, program: Program, train: Sequence[Case],
                    test: Sequence[Case], base_keys: list[str], head: str = "ridge") -> dict:
    """Fit the head on ``train`` and report per-configuration regret on ``test``."""
    from diagfid.heads.evaluation import fit_and_evaluate

    def feats(cases):
        F, cost = evaluator.features(program, [c.case_id for c in cases])
        return np.hstack([base_matrix(cases, base_keys)[0], F]), cost

    Xtr, _ = feats(train)
    Xte, cost = feats(test)
    res = fit_and_evaluate(lambda: make_head(head), Xtr, loss_matrix(train),
                           [c.config_id for c in train], [c.family for c in train], Xte,
                           loss_matrix(test), [c.family for c in test])
    groups = np.array([c.config_id for c in test])
    by_cfg = {g: float(res.regret[groups == g].mean()) for g in np.unique(groups)}
    return {"regret": float(np.mean(list(by_cfg.values()))), "by_config": by_cfg,
            "cost": float(cost.mean()), "choice": res.choice.tolist()}
