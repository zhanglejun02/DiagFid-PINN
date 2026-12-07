import numpy as np

from diagfid import ACTIONS
from diagfid.diagnostics.library import fixed_library
from diagfid.evolution.policy import DecisionListLearner
from diagfid.evolution.selection import (
    PromotionRule,
    Scored,
    pareto_front,
    promotion_decision,
    update_population,
)
from diagfid.heads.evaluation import grouped_cv, random_regret
from diagfid.heads.models import BestFixed, KNNHead, PerFamilyBestFixed, RidgeHead, TreeHead


def synthetic(n_cfg=40, seeds=3, noise=0.05, seed=0):
    """Best action is decided by the sign pattern of two informative features."""
    rng = np.random.default_rng(seed)
    rows, L, groups, fams = [], [], [], []
    for g in range(n_cfg):
        latent = rng.normal(size=2)
        difficulty = rng.normal(scale=2.0)
        for _ in range(seeds):
            x = np.concatenate([latent + 0.1 * rng.normal(size=2), rng.normal(size=4)])
            ell = difficulty + np.array([0.0, 0.5, 0.5, 0.5, np.nan, 0.5])
            ell[1] -= 1.0 * (latent[0] > 0)
            ell[3] -= 1.0 * (latent[1] > 0) * (latent[0] <= 0)
            ell = ell + noise * rng.normal(size=6)
            rows.append(x)
            L.append(ell)
            groups.append(f"c{g}")
            fams.append("A" if g % 2 else "B")
    return np.array(rows), np.array(L), np.array(groups), np.array(fams)


def test_heads_beat_fixed_baselines_on_learnable_signal():
    X, L, g, f = synthetic()
    best_fixed = grouped_cv(BestFixed, X, L, g, f).mean
    for head in (RidgeHead, TreeHead, KNNHead):
        r = grouped_cv(head, X, L, g, f).mean
        assert r < best_fixed, (head.name, r, best_fixed)
    assert grouped_cv(TreeHead, X, L, g, f).mean < 0.5 * best_fixed
    assert grouped_cv(PerFamilyBestFixed, X, L, g, f).mean <= random_regret(L).mean() + 1e-9


def test_illegal_actions_are_never_chosen():
    X, L, g, f = synthetic()
    res = grouped_cv(RidgeHead, X, L, g, f)
    assert not np.any(res.choice == ACTIONS.index("CAUSAL"))
    assert np.all(res.regret >= -1e-12)


def test_decision_list_policy_learns_rules():
    X, L, g, f = synthetic()
    pol = grouped_cv(lambda: DecisionListLearner(max_rules=3, n_mutations=16), X, L, g, f).mean
    assert pol < grouped_cv(BestFixed, X, L, g, f).mean


def test_pareto_population_and_promotion():
    p = fixed_library()
    q = p.copy()
    q.measurements = q.measurements[:3]
    q.features = q.features[:1]
    a, b, c = Scored(p, 0.30, 2.0), Scored(q, 0.35, 1.0), Scored(q.copy(), 0.40, 3.0)
    assert {id(s) for s in pareto_front([a, b, c])} == {id(a), id(b)}
    pop = update_population([a, b, c], max_size=2)
    assert len(pop) == 2 and pop[0] is a
    rule = PromotionRule(min_prob=0.9, tie_tol=0.01)
    inc = {f"c{i}": 0.5 for i in range(12)}
    better = {k: v - 0.2 + 0.01 * i for i, (k, v) in enumerate(inc.items())}
    ok, stats = promotion_decision(rule, inc, better, p, q, 2.0, 1.0)
    assert ok and stats["p_improve"] > 0.99
    noisy = {k: v - 0.05 + (0.3 if i % 2 else -0.3) for i, (k, v) in enumerate(inc.items())}
    ok, stats = promotion_decision(rule, inc, noisy, p, q, 2.0, 1.0)
    assert not ok and stats["reason"] == "insufficient evidence"
    tied = {k: v + (0.004 if i % 2 else -0.004) for i, (k, v) in enumerate(inc.items())}
    assert promotion_decision(rule, inc, tied, p, q, 2.0, 1.0)[0]
    assert not promotion_decision(rule, inc, tied, q, p, 1.0, 2.0)[0]
    assert not promotion_decision(rule, {}, {}, p, q, 2.0, 1.0)[0]


def test_decision_list_default_uses_deltas_and_preprocessor_handles_inf():
    # Steady-state rows have huge negative raw L (-3.0) and illegal CAUSAL (nan);
    # time-dependent rows have raw L around 0.0 where CAUSAL beats KEEP by -0.4.
    # Averaging raw L instead of deltas(L) wrongly penalises CAUSAL.
    X = np.zeros((6, 2))
    L = np.array([
        [-3.0, -2.9, -2.9, -2.9, np.nan, -2.9],
        [-3.0, -2.9, -2.9, -2.9, np.nan, -2.9],
        [0.0, 0.2, 0.2, 0.2, -0.4, 0.2],
        [0.0, 0.2, 0.2, 0.2, -0.4, 0.2],
        [0.0, 0.2, 0.2, 0.2, -0.4, 0.2],
        [0.0, 0.2, 0.2, 0.2, -0.4, 0.2],
    ])
    dl = DecisionListLearner(max_rules=0).fit(X, L, np.arange(6))
    assert dl.policy.default == ACTIONS.index("CAUSAL")

    X_inf, L_syn, g_syn, f_syn = synthetic(n_cfg=10, seeds=2)
    X_inf[0, 0] = np.inf
    X_inf[1, 1] = -np.inf
    for head in (RidgeHead, TreeHead, KNNHead):
        res = grouped_cv(head, X_inf, L_syn, g_syn, f_syn)
        assert np.all(np.isfinite(res.regret))
