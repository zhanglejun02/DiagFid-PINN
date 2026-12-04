"""Method registry for the hidden-set evaluation (proposal §8).

Every learned method is trained on the same public labels (dev + promotion, full menu) and
pays for the diagnostics it reads. ``deployable=False`` marks analysis-only references.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Method:
    name: str
    kind: str  # oracle | fixed | head | trial | residual_menu
    features: list[str] = field(default_factory=list)
    head: str = "ridge"
    action: str = "KEEP"
    deployable: bool = True
    subset: str | None = None  # "fingerprint": evaluated only on the fingerprint configurations
    train_prefix: int | None = None
    note: str = ""


def method_registry(evolved: dict[str, str]) -> list[Method]:
    """``evolved`` maps tags like 'phys_llm' to their availability note."""
    ms = [
        Method("oracle", "oracle", deployable=False, note="best menu action (regret 0)"),
        Method("keep", "fixed", action="KEEP", note="strong fixed solver"),
        Method("best_fixed_global", "head", head="best_fixed"),
        Method("best_fixed_family", "head", head="family_best_fixed",
               note="unseen families fall back to the global best"),
        Method("logs_head", "head", ["base"]),
        Method("raw_ranker_ridge", "head", ["base", "raw"]),
        Method("raw_ranker_trees", "head", ["base", "raw"], head="trees"),
        Method("fixed_plain", "head", ["base", "prog:fixed_plain"]),
        Method("fixed_phys", "head", ["base", "prog:fixed_phys"]),
        Method("fixed_phys_early", "head", ["base", "prog:fixed_phys"], train_prefix=1,
               note="head trained on the first development prefix only (§8.3 state 1)"),
        Method("dual_basis", "head", ["base", "prog:dual_phys"]),
        Method("knn_retrieval", "head", ["base", "prog:fixed_phys"], head="knn",
               note="retrieval of similar historical cases (§8.3 state 3)"),
        Method("policy_evolution", "head", ["base", "prog:fixed_phys"], head="policy",
               note="decision-list policy evolved over fixed measurements"),
        Method("fingerprint", "head", ["base", "fingerprint"], subset="fingerprint",
               note="VERDI-style reaction fingerprint (adaptation)"),
        Method("trial_select", "trial", note="short paid trials of every legal action"),
        Method("menu_residual_select", "residual_menu", deployable=False,
               note="retrospective: lowest final residual among the full menu, free"),
        Method("error_oracle", "head", ["base", "oracle_err"], deployable=False,
               note="head reading the true warm-up error field"),
    ]
    names = {"phys_llm": "diagfid", "phys_mutation": "evolved_phys_search",
             "plain_llm": "evolved_plain_llm", "plain_mutation": "evolved_plain_search"}
    for tag, note in evolved.items():
        ms.append(Method(names.get(tag, f"evolved_{tag}"), "head", ["base", f"evo:{tag}"],
                         note=note))
    return ms
