from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold

from diagfid.heads.models import Head


def regrets(L: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """l_{j, a_hat} - min over legal actions (illegal actions carry NaN losses)."""
    best = np.nanmin(L, axis=1)
    return L[np.arange(len(L)), choice] - best


def random_regret(L: np.ndarray) -> np.ndarray:
    best = np.nanmin(L, axis=1)
    return np.nanmean(L, axis=1) - best


@dataclass
class CVResult:
    regret: np.ndarray
    choice: np.ndarray

    @property
    def mean(self) -> float:
        return float(np.mean(self.regret))

    def by_group_mean(self, groups) -> float:
        """Average over configurations first so configs with more seeds do not dominate."""
        groups = np.asarray(groups)
        return float(np.mean([self.regret[groups == g].mean() for g in np.unique(groups)]))


def grouped_cv(make: callable, X: np.ndarray, L: np.ndarray, groups, families=None,
               n_splits: int = 5) -> CVResult:
    groups = np.asarray(groups)
    families = np.asarray(families) if families is not None else np.zeros(len(L), dtype=object)
    legal = ~np.isnan(L)
    k = min(n_splits, len(np.unique(groups)))
    choice = np.zeros(len(L), dtype=int)
    if k < 2:
        return CVResult(regrets(L, choice), choice)
    for tr, te in GroupKFold(k).split(X, groups=groups):
        h: Head = make().fit(X[tr], L[tr], groups[tr], families[tr])
        choice[te] = h.choose(X[te], legal[te], families[te])
    return CVResult(regrets(L, choice), choice)


def fit_and_evaluate(make: callable, Xtr, Ltr, gtr, ftr, Xte, Lte, fte) -> CVResult:
    h: Head = make().fit(Xtr, Ltr, np.asarray(gtr), np.asarray(ftr))
    choice = h.choose(Xte, ~np.isnan(Lte), np.asarray(fte))
    return CVResult(regrets(Lte, choice), choice)
