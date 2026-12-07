from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from diagfid.diagnostics.dsl import Program


@dataclass
class Scored:
    program: Program
    regret: float
    cost: float
    regret_by_config: dict[str, float] = field(default_factory=dict)
    origin: str = ""

    def to_dict(self) -> dict:
        return {"program": self.program.to_dict(), "regret": self.regret, "cost": self.cost,
                "size": self.program.size(), "origin": self.origin}


def dominates(a: Scored, b: Scored) -> bool:
    return (a.regret <= b.regret and a.cost <= b.cost) and (a.regret < b.regret or a.cost < b.cost)


def pareto_front(items: list[Scored]) -> list[Scored]:
    return [a for a in items if not any(dominates(b, a) for b in items if b is not a)]


def update_population(items: list[Scored], max_size: int = 4) -> list[Scored]:
    """Keep distinct programs: the regret/cost Pareto front first, then the best of the rest."""
    uniq: dict[str, Scored] = {}
    for s in items:
        sig = s.program.signature()
        if sig not in uniq or s.regret < uniq[sig].regret:
            uniq[sig] = s
    pool = sorted(uniq.values(), key=lambda s: (s.regret, s.cost, s.program.size()))
    front = pareto_front(pool)
    out = sorted(front, key=lambda s: (s.regret, s.cost))[:max_size]
    for s in pool:
        if len(out) >= max_size:
            break
        if s not in out:
            out.append(s)
    return sorted(out, key=lambda s: (s.regret, s.cost, s.program.size()))


@dataclass
class PromotionRule:
    """Pre-registered promotion test on the promotion configurations.

    ``bootstrap``: promote when the configuration-level paired mean improvement exceeds
    ``min_effect`` and the bootstrap probability of improvement is at least ``min_prob``.
    Near-ties (|mean diff| <= tie_tol) promote only a cheaper-and-shorter program.
    ``thresholdout`` additionally answers through the Thresholdout mechanism (Dwork et al. 2015)
    to slow adaptive overfitting of the reused promotion set.
    """

    kind: str = "bootstrap"
    min_prob: float = 0.9
    min_effect: float = 0.0
    tie_tol: float = 0.02
    n_boot: int = 2000
    threshold: float = 0.05
    sigma: float = 0.01
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict | None) -> PromotionRule:
        return cls(**(d or {}))


def promotion_decision(rule: PromotionRule, inc: dict[str, float], cand: dict[str, float],
                       inc_prog: Program, cand_prog: Program, inc_cost: float, cand_cost: float,
                       dev_diff: float | None = None) -> tuple[bool, dict]:
    keys = sorted(set(inc) & set(cand))
    if not keys:
        return False, {"mean_diff": float("nan"), "p_improve": 0.0, "n_configs": 0,
                       "reason": "no promotion configurations"}
    diff = np.array([cand[k] - inc[k] for k in keys])
    rng = np.random.default_rng(rule.seed)
    mean = float(diff.mean()) if len(diff) else 0.0
    if rule.kind == "thresholdout" and dev_diff is not None:
        if abs(mean - dev_diff) < rule.threshold + rng.laplace(0, 2 * rule.sigma):
            mean = dev_diff
        else:
            mean = mean + float(rng.laplace(0, rule.sigma))
    boots = diff[rng.integers(0, len(diff), (rule.n_boot, len(diff)))].mean(1) if len(diff) else \
        np.zeros(1)
    p_improve = float((boots < 0).mean())
    simpler = cand_cost <= inc_cost and cand_prog.size() <= inc_prog.size()
    if abs(mean) <= rule.tie_tol:
        ok, reason = simpler and (cand_cost < inc_cost or cand_prog.size() < inc_prog.size()), "tie"
    else:
        ok = mean < -rule.min_effect and p_improve >= rule.min_prob
        reason = "improvement" if ok else "insufficient evidence"
    return ok, {"mean_diff": mean, "p_improve": p_improve, "n_configs": len(keys),
                "reason": reason}
