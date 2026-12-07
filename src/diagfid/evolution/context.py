"""Evidence shown to the program proposer: high-regret cases and contradictions.

Only revealed development cases are used, and only through their decision-point features and
action labels (log10 errors relative to KEEP). Reference solutions never appear.
"""

from __future__ import annotations

import json

import numpy as np

from diagfid import ACTIONS
from diagfid.evolution.evaluator import Case, ProgramEvaluator, base_matrix, loss_matrix
from diagfid.heads.evaluation import grouped_cv
from diagfid.heads.models import Preprocessor, deltas, make_head


def _fmt(x: float) -> str:
    return "nan" if not np.isfinite(x) else f"{x:+.2f}"


def build_context(evaluator: ProgramEvaluator, program, cases: list[Case], base_keys: list[str],
                  n_high: int = 6, n_pairs: int = 4, margin: float = 0.3,
                  head: str = "ridge", head_kw: dict | None = None) -> dict:
    ids = [c.case_id for c in cases]
    F, cost = evaluator.features(program, ids)
    Xb, _ = base_matrix(cases, base_keys)
    X = np.hstack([Xb, F])
    L = loss_matrix(cases)
    groups = np.array([c.config_id for c in cases])
    res = grouped_cv(lambda: make_head(head, **(head_kw or {})), X, L, groups,
                     np.array([c.family for c in cases]))
    D = deltas(L)
    best = np.nanargmin(L, axis=1)
    names = program.feature_names()

    def case_view(i):
        c = cases[i]
        return {
            "case": c.case_id, "family": c.family,
            "descriptors": {k: round(v, 3) for k, v in c.base.items() if k.startswith("desc_")},
            "program_features": {n: round(float(F[i, j]), 3) if np.isfinite(F[i, j]) else None
                                 for j, n in enumerate(names)},
            "delta_vs_keep": {a: _fmt(D[i, k]) for k, a in enumerate(ACTIONS)
                              if np.isfinite(D[i, k])},
            "best": ACTIONS[best[i]], "chosen": ACTIONS[res.choice[i]],
            "regret": round(float(res.regret[i]), 3),
        }

    order = np.argsort(-res.regret)
    high = [case_view(i) for i in order[:n_high] if res.regret[i] > 0]
    Z = Preprocessor().fit(F).transform(F) if F.shape[1] else np.zeros((len(F), 0))
    pairs = []
    if Z.shape[1]:
        dist = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
        cand = []
        for i in range(len(cases)):
            for j in range(i + 1, len(cases)):
                if groups[i] == groups[j] or best[i] == best[j]:
                    continue
                gap_i = L[i, best[j]] - L[i, best[i]]
                gap_j = L[j, best[i]] - L[j, best[j]]
                if np.isfinite(gap_i) and np.isfinite(gap_j) and min(gap_i, gap_j) > margin:
                    cand.append((dist[i, j], i, j))
        for _, i, j in sorted(cand)[:n_pairs]:
            pairs.append({"a": case_view(i), "b": case_view(j),
                          "feature_distance": round(float(dist[i, j]), 3)})
    return {
        "head": head,
        "program": program.to_dict(),
        "cv_regret": float(res.by_group_mean(groups)),
        "mean_cost_cu": float(cost.mean()),
        "high_regret_cases": high,
        "contradictions": pairs,
    }


def context_text(ctx: dict) -> str:
    return json.dumps(ctx, indent=1, ensure_ascii=False)
