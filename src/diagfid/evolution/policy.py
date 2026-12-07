"""Policy evolution over fixed measurements (control for "does the gain come from measuring
differently?"). The evolved object is a decision list mapping fixed features to an action."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from diagfid import ACTIONS
from diagfid.heads.models import Head, Preprocessor, deltas


@dataclass
class Rule:
    feature: int
    gt: bool
    threshold: float
    action: int


@dataclass
class DecisionList(Head):
    rules: list[Rule] = field(default_factory=list)
    default: int = 0
    name: str = "decision_list"

    def _act(self, Z, legal):
        out = np.full(len(Z), self.default)
        done = np.zeros(len(Z), bool)
        for r in self.rules:
            hit = ~done & ((Z[:, r.feature] > r.threshold) if r.gt else (Z[:, r.feature]
                                                                          <= r.threshold))
            hit &= legal[:, r.action]
            out[hit] = r.action
            done |= hit
        bad = ~legal[np.arange(len(Z)), out]
        out[bad] = ACTIONS.index("KEEP")
        return out

    def choose(self, X, legal, families=None):
        return self._act(self.pre.transform(X), legal)


def _regret(L, choice):
    return L[np.arange(len(L)), choice] - np.nanmin(L, axis=1)


class DecisionListLearner(Head):
    """Greedy rule induction followed by mutation search on training regret, with the same
    candidate budget as program evolution. Fitted per training fold like any other head."""

    name = "policy_evolution"
    uses_features = True

    def __init__(self, max_rules: int = 4, n_mutations: int = 64, seed: int = 0):
        self.max_rules, self.n_mutations, self.seed = max_rules, n_mutations, seed

    def fit(self, X, L, groups, families=None):
        pre = Preprocessor().fit(X)
        Z = pre.transform(X)
        legal = ~np.isnan(L)
        Lf = np.where(legal, L, np.inf)
        D = deltas(L)
        ok = ~np.isnan(D)
        cnt = ok.sum(0)
        mean = np.where(cnt > 0, np.where(ok, D, 0.0).sum(0) / np.maximum(cnt, 1), np.inf)
        dl = DecisionList(default=int(np.argmin(mean)))
        dl.pre = pre
        best = float(np.mean(_regret(Lf, dl._act(Z, legal))))
        qs = np.linspace(0.1, 0.9, 9)
        for _ in range(self.max_rules):
            cand_best = None
            for f in range(Z.shape[1]):
                for t in np.quantile(Z[:, f], qs):
                    for gt in (True, False):
                        for a in range(L.shape[1]):
                            dl.rules.append(Rule(f, gt, float(t), a))
                            r = float(np.mean(_regret(Lf, dl._act(Z, legal))))
                            dl.rules.pop()
                            if cand_best is None or r < cand_best[0]:
                                cand_best = (r, Rule(f, gt, float(t), a))
            if cand_best is None or cand_best[0] > best - 1e-6:
                break
            best = cand_best[0]
            dl.rules.append(cand_best[1])
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_mutations if dl.rules else 0):
            trial = DecisionList([Rule(**vars(r)) for r in dl.rules], dl.default)
            trial.pre = pre
            r = trial.rules[int(rng.integers(len(trial.rules)))]
            r.threshold += float(rng.normal(0, 0.3))
            if rng.random() < 0.2:
                r.action = int(rng.integers(L.shape[1]))
            score = float(np.mean(_regret(Lf, trial._act(Z, legal))))
            if score < best - 1e-9:
                best, dl = score, trial
        self.policy = dl
        return self

    def predict(self, X, families=None):
        raise NotImplementedError("decision lists choose actions directly")

    def choose(self, X, legal, families=None):
        return self.policy.choose(X, legal)
