"""Configuration-level statistics (proposal §9.4): configurations are the independent units."""

from __future__ import annotations

import numpy as np


def per_config(values, groups) -> tuple[np.ndarray, np.ndarray]:
    values, groups = np.asarray(values, float), np.asarray(groups)
    keys = np.unique(groups)
    return keys, np.array([np.nanmean(values[groups == g]) for g in keys])


def bootstrap_ci(x, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float,
                                                                                       float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def sign_flip_pvalue(d, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided paired permutation test of mean(d) = 0 over configurations."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], (n_perm, len(d)))
    return float(((np.abs((flips * d).mean(1)) >= obs - 1e-15).sum() + 1) / (n_perm + 1))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: (not np.isfinite(kv[1]), kv[1]))
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        if not np.isfinite(p):
            out[k] = float("nan")
            continue
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def paired_effect(a, b, groups, n_boot: int = 10000) -> dict:
    """Mean over configurations of (a - b), each configuration first averaged over seeds."""
    keys, ma = per_config(a, groups)
    _, mb = per_config(b, groups)
    d = ma - mb
    finite = d[np.isfinite(d)]
    lo, hi = bootstrap_ci(finite, n_boot)
    return {"mean": float(np.mean(finite)) if len(finite) else float("nan"),
            "ci": [lo, hi], "p": sign_flip_pvalue(finite),
            "n_configs": int(len(finite)),
            "win_rate": float(np.mean(finite < 0)) if len(finite) else float("nan")}


def interaction_2x2(fixed_plain, fixed_phys, evo_plain, evo_phys, groups, n_boot=10000) -> dict:
    """Main effects and interaction of (physics normalisation) x (measurement evolution)."""
    k, fp = per_config(fixed_plain, groups)
    _, fy = per_config(fixed_phys, groups)
    _, ep = per_config(evo_plain, groups)
    _, ey = per_config(evo_phys, groups)
    parts = {
        "physics_effect": 0.5 * ((fy - fp) + (ey - ep)),
        "evolution_effect": 0.5 * ((ep - fp) + (ey - fy)),
        "interaction": (ey - ep) - (fy - fp),
        "full_vs_fixed_phys": ey - fy,
        "full_vs_evolved_plain": ey - ep,
    }
    return {name: {"mean": float(np.nanmean(v)), "ci": list(bootstrap_ci(v, n_boot)),
                   "p": sign_flip_pvalue(v)} for name, v in parts.items()}


def kaplan_meier(times, events) -> tuple[np.ndarray, np.ndarray]:
    """Survival S(t) of 'not yet reached the threshold'. events=1 if reached, 0 if censored."""
    t, e = np.asarray(times, float), np.asarray(events, int)
    order = np.argsort(t)
    t, e = t[order], e[order]
    uniq = np.unique(t[e == 1])
    surv, s = [], 1.0
    for u in uniq:
        at_risk = np.sum(t >= u)
        d = np.sum((t == u) & (e == 1))
        s *= 1 - d / at_risk
        surv.append(s)
    return uniq, np.array(surv)


def rmst(times, events, tau: float) -> float:
    """Restricted mean time-to-threshold up to tau (area under the KM curve)."""
    ts, ss = kaplan_meier(times, events)
    grid = np.concatenate([[0.0], ts[ts < tau], [tau]])
    vals = np.concatenate([[1.0], ss[ts < tau]])
    return float(np.sum(np.diff(grid) * vals))


def variance_components(values, groups) -> dict:
    """One-way random-effects decomposition: between-configuration vs within (seed) variance.
    Used on pilot data to decide how to trade seeds for configurations."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    keys = np.unique(groups)
    ns = np.array([np.sum(groups == g) for g in keys])
    means = np.array([values[groups == g].mean() for g in keys])
    grand = values.mean()
    k, N = len(keys), len(values)
    if k < 2 or N <= k:
        return {"between": float("nan"), "within": float("nan"), "icc": float("nan")}
    msb = np.sum(ns * (means - grand) ** 2) / (k - 1)
    msw = sum(np.sum((values[groups == g] - m) ** 2) for g, m in zip(keys, means)) / (N - k)
    n0 = (N - np.sum(ns**2) / N) / (k - 1)
    between = max((msb - msw) / n0, 0.0)
    return {"between": float(between), "within": float(msw),
            "icc": float(between / (between + msw)) if between + msw > 0 else float("nan")}


def ci_halfwidth(between: float, within: float, n_configs: int, n_seeds: int) -> float:
    """Approximate 95% half-width of a configuration-level mean."""
    return float(1.96 * np.sqrt((between + within / n_seeds) / n_configs))


def break_even(offline_cost: float, saving_per_task: float) -> float:
    return float("inf") if saving_per_task <= 0 else float(offline_cost / saving_per_task)
