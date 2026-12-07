"""Candidate generators that share one grammar and one validation path.

``LLMProposer`` is the method's proposer. ``MutationProposer`` is the numerical-search
control over the same grammar with the same candidate budget (§8.1). It also lets the
pipeline run end to end without any LLM access.
"""

from __future__ import annotations

import copy
import json
from importlib import resources

import numpy as np

from diagfid.diagnostics.dsl import (
    GRAMMAR_SUMMARY,
    Feature,
    Limits,
    Program,
    ProgramError,
    validate,
)
from diagfid.diagnostics.interpreter import static_cost
from diagfid.evolution.llm import LLMClient, extract_json
from diagfid.evolution.selection import Scored


class Proposer:
    name = "proposer"

    def __init__(self, limits: Limits, cost_check=None):
        self.limits = limits
        self.cost_check = cost_check or (lambda p: True)
        self.rejected: list[dict] = []

    def accept(self, prog: Program, origin: str) -> bool:
        try:
            validate(prog, self.limits)
        except ProgramError as e:
            self.rejected.append({"origin": origin, "reason": str(e)})
            return False
        if not self.cost_check(prog):
            self.rejected.append({"origin": origin, "reason": "over diagnostic cost cap"})
            return False
        return True

    def propose(self, population: list[Scored], context: dict, k: int, stage: int) -> list[
            tuple[Program, str]]:
        raise NotImplementedError


# ---------------------------------------------------------------------------------- mutation
class MutationProposer(Proposer):
    name = "mutation"

    def __init__(self, limits: Limits, seed: int = 0, cost_check=None, max_tries: int = 50):
        super().__init__(limits, cost_check)
        self.rng = np.random.default_rng(seed)
        self.max_tries = max_tries
        self._counter = 0

    def _proj(self):
        return self.limits.projections[int(self.rng.integers(len(self.limits.projections)))]

    def random_leaf(self) -> dict:
        r = self.rng
        kind = r.choice(["mode", "mode", "twin", "bump", "band", "peak"])
        if kind == "mode":
            return {"op": "mode", "dim": str(r.choice(["x", "y", "t"])),
                    "k": int(r.choice([1, 2, 3, 4, 6, 8, 12, 16])),
                    "phase": str(r.choice(["sin", "cos"]))}
        if kind == "twin":
            return {"op": "twin", "c": round(float(r.uniform(0, 0.8)), 2),
                    "w": round(float(r.uniform(0.15, 0.5)), 2)}
        if kind == "band":
            return {"op": "band", "dim": str(r.choice(["x", "y"])),
                    "side": str(r.choice(["lo", "hi"])),
                    "w": round(float(r.uniform(0.1, 0.4)), 2)}
        if kind == "peak":
            return {"op": "bump", "c": "peak", "w": round(float(r.uniform(0.1, 0.35)), 2)}
        return {"op": "bump", "c": {"x": round(float(r.uniform(0.1, 0.9)), 2),
                                    "t": round(float(r.uniform(0.1, 0.9)), 2)},
                "w": round(float(r.uniform(0.1, 0.4)), 2)}

    def random_test(self) -> dict:
        a = self.random_leaf()
        if self.rng.random() < 0.6:
            return {"op": "mul", "args": [a, self.random_leaf()]}
        return a

    def _tweak_leaf(self, e: dict) -> dict:
        e = copy.deepcopy(e)
        r = self.rng
        if e["op"] == "mode":
            e["k"] = int(np.clip(round(e["k"] * float(r.choice([0.5, 0.75, 1.5, 2.0]))) or 1, 1,
                                 min(self.limits.max_k, 32)))
        elif e["op"] in ("twin", "band", "bump") and isinstance(e.get("w"), (int, float)):
            e["w"] = round(float(np.clip(e["w"] * r.choice([0.7, 1.4]), self.limits.min_width,
                                         0.5)), 2)
            if e["op"] == "twin":
                e["c"] = round(float(np.clip(e["c"] + r.choice([-0.15, 0.15]), 0, 0.9)), 2)
        return e

    def _tweak_expr(self, e: dict) -> dict:
        if e["op"] in ("add", "mul"):
            e = copy.deepcopy(e)
            i = int(self.rng.integers(2))
            e["args"][i] = self._tweak_expr(e["args"][i])
            return e
        if e["op"] == "scale":
            return {**e, "arg": self._tweak_expr(e["arg"])}
        return self._tweak_leaf(e)

    def mutate(self, prog: Program) -> Program:
        p = prog.copy()
        r = self.rng
        ms = p.measurements
        op = r.choice(["tweak", "tweak", "replace", "add", "remove", "level", "feature"])
        i = int(r.integers(len(ms)))
        if op == "tweak":
            ms[i].test = self._tweak_expr(ms[i].test)
        elif op == "replace":
            ms[i].test = self.random_test()
        elif op == "add" and len(ms) < self.limits.max_measurements:
            from diagfid.diagnostics.dsl import Measurement

            used = {m.id for m in ms}
            mid = next(f"m{j}" for j in range(1, 100) if f"m{j}" not in used)
            ms.append(Measurement(mid, self.random_test(), self._proj(), int(r.choice([1, 2, 3]))))
        elif op == "remove" and len(ms) > 1:
            gone = ms.pop(i).id
            p.features = [f for f in p.features if gone not in f.args]
            p.branches = [b for b in p.branches if gone not in b.then + b.otherwise
                          and b.feature.split(".")[0] != gone
                          and b.feature in {f.id for f in p.features} | {
                              f"{m.id}.logabs" for m in ms}]
        elif op == "level":
            ms[i].level = int(np.clip(ms[i].level + r.choice([-1, 1]), 1, 3))
        elif op == "feature" and len(ms) >= 2:
            a, b = r.choice(len(ms), 2, replace=False)
            fid = f"f{self._counter}"
            self._counter += 1
            if len(p.features) >= self.limits.max_features:
                p.features.pop(int(r.integers(len(p.features))))
            p.features.append(Feature(fid, str(r.choice(["logratio", "diff"])),
                                      [ms[a].id, ms[b].id]))
        return p

    def propose(self, population, context, k, stage):
        out: list[tuple[Program, str]] = []
        tries = 0
        while len(out) < k and tries < self.max_tries * k:
            tries += 1
            parent = population[int(self.rng.integers(len(population)))].program
            child = self.mutate(parent)
            child.name = f"mut_s{stage}_{len(out)}"
            child.meta = {"origin": "mutation", "parent": parent.name}
            if child.signature() in {p.signature() for p, _ in out}:
                continue
            if self.accept(child, "mutation"):
                out.append((child, "mutation"))
        return out


# --------------------------------------------------------------------------------------- LLM
def load_prompt(name: str = "propose_program.md") -> str:
    return resources.files("diagfid.evolution").joinpath("prompts", name).read_text()


def _extract_candidates(obj) -> tuple[list, list[str]]:
    if isinstance(obj, list):
        return obj, []
    if isinstance(obj, dict):
        if "candidates" in obj:
            cands = obj["candidates"]
            if isinstance(cands, list):
                return cands, []
            return [], ["'candidates' must be a JSON list"]
        if "program" in obj or "measurements" in obj:
            return [obj], []
        return [], ["reply JSON object must contain a 'candidates' list"]
    return [], ["reply JSON must be an object or list"]


class LLMProposer(Proposer):
    name = "llm"

    def __init__(self, limits: Limits, client: LLMClient, cost_cap: float, seed: int = 0,
                 cost_check=None, retries: int = 1):
        super().__init__(limits, cost_check)
        self.client, self.cost_cap, self.seed, self.retries = client, cost_cap, seed, retries
        self.template = load_prompt()

    def prompt(self, population, context, k) -> str:
        pop = [{"regret": round(s.regret, 4), "cost_cu": round(s.cost, 3),
                "program": s.program.to_dict()} for s in population]
        return self.template.format(
            grammar=GRAMMAR_SUMMARY, projection="/".join(self.limits.projections),
            max_measurements=self.limits.max_measurements, max_depth=self.limits.max_depth,
            cost_cap=self.cost_cap, population=json.dumps(pop, indent=1),
            context=json.dumps(context, indent=1, ensure_ascii=False), k=k)

    def propose(self, population, context, k, stage):
        out: list[tuple[Program, str]] = []
        msgs = [{"role": "user", "content": self.prompt(population, context, k)}]
        for attempt in range(1 + self.retries):
            reply = self.client.complete(msgs, seed=self.seed * 1000 + stage * 10 + attempt)
            try:
                obj = extract_json(reply)
                cands, errors = _extract_candidates(obj)
            except (ValueError, json.JSONDecodeError) as e:
                cands, errors = [], [f"unparseable reply: {e}"]
            for j, c in enumerate(cands):
                if not isinstance(c, dict):
                    reason = "candidate must be a JSON object"
                    self.rejected.append({"origin": "llm", "reason": reason})
                    errors.append(f"candidate {j}: malformed ({reason})")
                    continue
                try:
                    prog = Program.from_dict(c["program"] if "program" in c else c)
                except (ProgramError, KeyError, TypeError, ValueError) as e:
                    self.rejected.append({"origin": "llm", "reason": str(e)})
                    errors.append(f"candidate {j}: malformed ({e})")
                    continue
                prog.name = f"llm_s{stage}_{len(out)}"
                rationale = c.get("rationale")
                prog.meta = {"origin": "llm",
                             "rationale": "" if rationale is None else str(rationale)}
                n_rej = len(self.rejected)
                if self.accept(prog, "llm"):
                    out.append((prog, "llm"))
                else:
                    errors.append(f"candidate {j}: {self.rejected[n_rej]['reason']}")
                if len(out) >= k:
                    return out
            if not errors or len(out) >= k:
                break
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": "Some candidates were rejected:\n"
                            + "\n".join(errors) + f"\nReturn {k - len(out)} corrected "
                            "candidates in the same JSON format."}]
        return out


def make_cost_check(grid_for_family: dict, cost_model, cap: float, scan_level: int = 1):
    """A program must respect the cap on every family's grid (static worst case)."""

    def check(prog: Program) -> bool:
        return all(static_cost(prog, g, cost_model, scan_level) <= cap
                   for g in grid_for_family.values())

    return check
