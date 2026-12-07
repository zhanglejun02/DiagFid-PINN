"""Repair-prediction heads.

Every head predicts, for each action, the change in final log10 error relative to KEEP
(Delta l_a = l_a - l_KEEP). Differencing removes the configuration's overall difficulty, which
dominates raw log errors and is irrelevant to the decision. Decisions take the arg-min over the
legal actions of the case.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor

from diagfid import ACTIONS

KEEP = ACTIONS.index("KEEP")


def deltas(L: np.ndarray) -> np.ndarray:
    return L - L[:, [KEEP]]


class Preprocessor:
    """Median imputation + missing indicators + standardisation, fitted on training rows only."""

    def fit(self, X: np.ndarray) -> Preprocessor:
        X = np.asarray(X, float)
        bad = ~np.isfinite(X)
        clean = np.where(bad, np.nan, X)
        all_bad = bad.all(0)
        self.med = np.where(all_bad, 0.0, np.nanmedian(np.where(all_bad, 0.0, clean), axis=0))
        self.ind = np.where(bad.any(0) & ~all_bad)[0]
        Z = self._impute(X)
        self.mu, self.sd = Z.mean(0), Z.std(0)
        self.keep = self.sd > 1e-12
        return self

    def _impute(self, X):
        X = np.asarray(X, float)
        bad = ~np.isfinite(X)
        Z = np.where(bad, self.med, X)
        return np.hstack([Z, bad[:, self.ind].astype(float)])

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self._impute(X)
        return ((Z - self.mu) / np.where(self.keep, self.sd, 1.0))[:, self.keep]


class Head:
    name = "head"
    uses_features = True

    def fit(self, X, L, groups, families=None) -> Head:
        raise NotImplementedError

    def predict(self, X, families=None) -> np.ndarray:
        raise NotImplementedError

    def choose(self, X, legal: np.ndarray, families=None) -> np.ndarray:
        P = np.where(legal, self.predict(X, families), np.inf)
        return np.argmin(P, axis=1)


def _masked_targets(L):
    D = deltas(L)
    return D, ~np.isnan(D)


class _PerActionRegressor(Head):
    def _make(self):
        raise NotImplementedError

    def fit(self, X, L, groups, families=None):
        self.pre = Preprocessor().fit(X)
        Z = self.pre.transform(X)
        D, ok = _masked_targets(L)
        self.models = {}
        self.fallback = np.zeros(L.shape[1])
        for a in range(L.shape[1]):
            if a == KEEP or ok[:, a].sum() == 0:
                continue
            self.fallback[a] = D[ok[:, a], a].mean()
            if ok[:, a].sum() >= 3 and Z.shape[1] > 0:
                self.models[a] = self._make().fit(Z[ok[:, a]], D[ok[:, a], a])
        return self

    def predict(self, X, families=None):
        Z = self.pre.transform(X)
        out = np.tile(self.fallback, (len(Z), 1))
        for a, m in self.models.items():
            out[:, a] = m.predict(Z)
        return out


class RidgeHead(_PerActionRegressor):
    """Ridge per action; the penalty is chosen by inner grouped CV on the training rows."""

    name = "ridge"
    alphas = (0.1, 1.0, 10.0, 100.0, 1000.0)

    def __init__(self, alpha: float | None = None):
        self.alpha = alpha

    def _make(self):
        return Ridge(alpha=self.alpha_)

    def fit(self, X, L, groups, families=None):
        if self.alpha is not None:
            self.alpha_ = self.alpha
        else:
            self.alpha_ = self._select_alpha(X, L, groups)
        return super().fit(X, L, groups, families)

    def _select_alpha(self, X, L, groups):
        groups = np.asarray(groups)
        k = min(4, len(np.unique(groups)))
        if k < 2:
            return 10.0
        D, ok = _masked_targets(L)
        best, best_err = None, np.inf
        for alpha in self.alphas:
            err, n = 0.0, 0
            for tr, te in GroupKFold(k).split(X, groups=groups):
                h = RidgeHead(alpha).fit(X[tr], L[tr], groups[tr])
                P = h.predict(X[te])
                m = ok[te]
                err += float(np.sum((P[m] - D[te][m]) ** 2))
                n += int(m.sum())
            err /= max(n, 1)
            if err < best_err - 1e-12:
                best, best_err = alpha, err
        return best


class TreeHead(_PerActionRegressor):
    """Extra-trees per action; leaf size and feature subsample are chosen by inner grouped CV."""

    name = "trees"
    candidates = ((1, 0.3), (2, 0.5), (3, 0.5), (5, 0.5), (8, 1.0))

    def __init__(
        self,
        n_estimators: int = 300,
        min_samples_leaf: int | None = None,
        max_features: float | str | None = None,
        cv_estimators: int = 24,
        seed: int = 0,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.cv_estimators = cv_estimators
        self.seed = seed

    def _make(self):
        return ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf_,
            max_features=self.max_features_,
            random_state=self.seed,
        )

    def fit(self, X, L, groups, families=None):
        if self.min_samples_leaf is not None or self.max_features is not None:
            self.min_samples_leaf_ = 3 if self.min_samples_leaf is None else self.min_samples_leaf
            self.max_features_ = 0.5 if self.max_features is None else self.max_features
        else:
            self.min_samples_leaf_, self.max_features_ = self._select_params(X, L, groups)
        return super().fit(X, L, groups, families)

    def _select_params(self, X, L, groups) -> tuple[int, float | str]:
        groups = np.asarray(groups)
        k = min(4, len(np.unique(groups)))
        if k < 2:
            return 3, 0.5
        D, ok = _masked_targets(L)
        best, best_err = (3, 0.5), np.inf
        for leaf, mf in self.candidates:
            err, n = 0.0, 0
            for tr, te in GroupKFold(k).split(X, groups=groups):
                h = TreeHead(
                    n_estimators=self.cv_estimators,
                    min_samples_leaf=leaf,
                    max_features=mf,
                    seed=self.seed,
                ).fit(X[tr], L[tr], groups[tr])
                P = h.predict(X[te])
                m = ok[te]
                err += float(np.sum((P[m] - D[te][m]) ** 2))
                n += int(m.sum())
            err /= max(n, 1)
            if err < best_err - 1e-12:
                best, best_err = (leaf, mf), err
        return best


class KNNHead(_PerActionRegressor):
    """Retrieval head: distance-weighted average Delta of k nearest training cases (CV-tuned k)."""

    name = "knn"
    ks = (1, 3, 5, 9, 15)

    def __init__(self, k: int | None = None):
        self.k = k

    def _make(self):
        return _KNN(self.k_)

    def fit(self, X, L, groups, families=None):
        self.k_ = self.k if self.k is not None else self._select_k(X, L, groups)
        return super().fit(X, L, groups, families)

    def _select_k(self, X, L, groups) -> int:
        groups = np.asarray(groups)
        folds = min(4, len(np.unique(groups)))
        if folds < 2:
            return 5
        D, ok = _masked_targets(L)
        best, best_err = 5, np.inf
        for k in self.ks:
            err, n = 0.0, 0
            for tr, te in GroupKFold(folds).split(X, groups=groups):
                h = KNNHead(k=k).fit(X[tr], L[tr], groups[tr])
                P = h.predict(X[te])
                m = ok[te]
                err += float(np.sum((P[m] - D[te][m]) ** 2))
                n += int(m.sum())
            err /= max(n, 1)
            if err < best_err - 1e-12:
                best, best_err = k, err
        return best


class _KNN:
    def __init__(self, k):
        self.k = k

    def fit(self, Z, y):
        self.m = KNeighborsRegressor(n_neighbors=min(self.k, len(y)), weights="distance").fit(Z, y)
        return self

    def predict(self, Z):
        return self.m.predict(Z)


class BestFixed(Head):
    name = "best_fixed"
    uses_features = False

    def fit(self, X, L, groups, families=None):
        D, ok = _masked_targets(L)
        self.mean = np.array([D[ok[:, a], a].mean() if ok[:, a].any() else np.inf
                              for a in range(L.shape[1])])
        return self

    def predict(self, X, families=None):
        return np.tile(self.mean, (len(X), 1))


class PerFamilyBestFixed(Head):
    """Best action per training family; unseen families fall back to the global best."""

    name = "family_best_fixed"
    uses_features = False

    def fit(self, X, L, groups, families=None):
        self.globl = BestFixed().fit(X, L, groups)
        self.by_family = {}
        fam = np.asarray(families)
        for f in np.unique(fam):
            self.by_family[f] = BestFixed().fit(X[fam == f], L[fam == f], None).mean
        return self

    def predict(self, X, families=None):
        out = self.globl.predict(X)
        for i, f in enumerate(families):
            if f in self.by_family:
                out[i] = self.by_family[f]
        return out


class Fixed(Head):
    name = "fixed"
    uses_features = False

    def __init__(self, action: str):
        self.a = ACTIONS.index(action)
        self.name = f"always_{action}"

    def fit(self, X, L, groups, families=None):
        return self

    def predict(self, X, families=None):
        out = np.full((len(X), len(ACTIONS)), np.inf)
        out[:, self.a] = 0.0
        out[:, KEEP] = np.where(self.a == KEEP, 0.0, 1.0)
        return out


HEADS = {
    "ridge": RidgeHead,
    "trees": TreeHead,
    "knn": KNNHead,
    "best_fixed": BestFixed,
    "family_best_fixed": PerFamilyBestFixed,
}


def make_head(name: str = "ridge", **kw) -> Head:
    if name == "policy":
        from diagfid.evolution.policy import DecisionListLearner

        return DecisionListLearner(**kw)
    if name not in HEADS:
        raise ValueError(f"unknown head {name!r}; known: {sorted([*HEADS, 'policy'])}")
    return HEADS[name](**kw)
