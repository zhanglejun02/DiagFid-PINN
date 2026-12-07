"""Staged cross-problem evolution of a diagnostic program (proposal §5.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from diagfid.diagnostics.dsl import Program
from diagfid.evolution.context import build_context
from diagfid.evolution.evaluator import Case, ProgramEvaluator, program_fitness, transfer_regret
from diagfid.evolution.proposers import Proposer
from diagfid.evolution.selection import PromotionRule, Scored, promotion_decision, update_population
from diagfid.utils.io import save_json


@dataclass
class EvolutionConfig:
    n_stages: int = 6
    configs_per_stage: int = 4
    candidates_per_stage: int = 8
    population: int = 4
    head: str = "ridge"
    head_kw: dict = field(default_factory=dict)
    promotion: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> EvolutionConfig:
        return cls(**(d or {}))


def prefix_cases(dev_cases: list[Case], config_order: list[str], n_configs: int) -> list[Case]:
    keep = set(config_order[:n_configs])
    return [c for c in dev_cases if c.config_id in keep]


def evolve(evaluator: ProgramEvaluator, dev_cases: list[Case], config_order: list[str],
           promo_cases: list[Case], initial: Program, proposer: Proposer, base_keys: list[str],
           cfg: EvolutionConfig, out_dir: str | Path | None = None,
           meta: dict | None = None) -> dict:
    rule = PromotionRule.from_dict(cfg.promotion)
    out = Path(out_dir) if out_dir else None
    incumbent = initial
    population: list[Scored] = []
    versions = []
    for stage in range(1, cfg.n_stages + 1):
        n_cfg = min(len(config_order), stage * cfg.configs_per_stage)
        cases = prefix_cases(dev_cases, config_order, n_cfg)

        def score(p: Program, origin: str, cases=cases) -> Scored:
            f = program_fitness(evaluator, p, cases, base_keys, cfg.head, cfg.head_kw)
            return Scored(p, f.regret, f.cost, f.regret_by_config, origin)

        population = [score(s.program, s.origin) for s in population] or [score(initial, "init")]
        if incumbent.signature() not in {s.program.signature() for s in population}:
            population.append(score(incumbent, "incumbent"))
        ctx = build_context(evaluator, incumbent, cases, base_keys,
                            head=cfg.head, head_kw=cfg.head_kw)
        proposals = proposer.propose(population, ctx, cfg.candidates_per_stage, stage)
        scored = [score(p, origin) for p, origin in proposals]
        population = update_population(population + scored, cfg.population)
        best = population[0]
        decision = {"promoted": False, "reason": "incumbent is best on development CV"}
        if best.program.signature() != incumbent.signature():
            inc_t = transfer_regret(evaluator, incumbent, cases, promo_cases, base_keys,
                                    cfg.head, cfg.head_kw)
            cand_t = transfer_regret(evaluator, best.program, cases, promo_cases, base_keys,
                                     cfg.head, cfg.head_kw)
            inc_dev = next((s for s in population if s.program.signature()
                            == incumbent.signature()), None)
            dev_diff = best.regret - inc_dev.regret if inc_dev else None
            ok, stats = promotion_decision(rule, inc_t["by_config"], cand_t["by_config"],
                                           incumbent, best.program, inc_t["cost"], cand_t["cost"],
                                           dev_diff)
            decision = {"promoted": ok, **stats, "incumbent_promo_regret": inc_t["regret"],
                        "candidate_promo_regret": cand_t["regret"]}
            if ok:
                incumbent = best.program
        version = {
            "stage": stage,
            "n_dev_configs": n_cfg,
            "n_dev_cases": len(cases),
            "incumbent": incumbent.to_dict(),
            "population": [s.to_dict() for s in population],
            "candidates": [s.to_dict() for s in scored],
            "n_proposed": len(proposals),
            "rejected": list(proposer.rejected),
            "promotion": decision,
            "program_runs": evaluator.n_program_runs,
        }
        proposer.rejected.clear()
        versions.append(version)
        if out:
            save_json(version, out / f"stage_{stage}.json")
    result = {
        "final": incumbent.to_dict(),
        "versions": versions,
        "head": cfg.head,
        "head_kw": dict(cfg.head_kw or {}),
        **(meta or {}),
    }
    if out:
        save_json(result, out / "evolution.json")
    return result
