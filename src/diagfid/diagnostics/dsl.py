"""Restricted diagnostic-program language.

A program is plain JSON: a few measurements (test function + projection type + quadrature
level), optional contrast features, and at most a couple of conditional branches that decide
whether extra measurements run. Programs cannot read files, references, or problem identifiers;
they only see what the interpreter passes them.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field

from diagfid.diagnostics.testfns import expr_depth, expr_nodes

LEAF_OPS = {"const", "mode", "bump", "twin", "band"}
NODE_OPS = {"add", "mul", "scale"}
DIMS = {"x", "y", "t"}
PROJECTIONS = {"phys", "plain"}
FEATURE_OPS = {"logratio", "diff", "valid"}


@dataclass(frozen=True)
class Limits:
    max_measurements: int = 6
    max_depth: int = 3
    max_nodes: int = 15
    max_features: int = 8
    max_branches: int = 2
    max_k: int = 64
    min_width: float = 0.05
    levels: tuple[int, ...] = (1, 2, 3)
    projections: tuple[str, ...] = ("phys", "plain")


@dataclass
class Measurement:
    id: str
    test: dict
    proj: str = "phys"
    level: int = 2


@dataclass
class Feature:
    id: str
    op: str
    args: list[str]


@dataclass
class Branch:
    feature: str
    gt: float
    then: list[str] = field(default_factory=list)
    otherwise: list[str] = field(default_factory=list)


@dataclass
class Program:
    name: str
    measurements: list[Measurement]
    features: list[Feature] = field(default_factory=list)
    branches: list[Branch] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict) -> Program:
        return cls(
            name=str(d.get("name", "program")),
            measurements=[Measurement(**m) for m in d["measurements"]],
            features=[Feature(**f) for f in d.get("features", [])],
            branches=[
                Branch(
                    feature=b["feature"],
                    gt=float(b["gt"]),
                    then=list(b.get("then", [])),
                    otherwise=list(b.get("otherwise", b.get("else", []))),
                )
                for b in d.get("branches", [])
            ],
            meta=dict(d.get("meta", {})),
        )

    def copy(self) -> Program:
        return Program.from_dict(copy.deepcopy(self.to_dict()))

    def signature(self) -> str:
        """Identity of the measurement behaviour (ignores name and metadata)."""
        d = self.to_dict()
        d.pop("name", None)
        d.pop("meta", None)
        return json.dumps(d, sort_keys=True)

    # ---------------------------------------------------------------- structure
    @property
    def measurement_ids(self) -> list[str]:
        return [m.id for m in self.measurements]

    def conditional_ids(self) -> set[str]:
        out: set[str] = set()
        for b in self.branches:
            out |= set(b.then) | set(b.otherwise)
        return out

    def feature_names(self) -> list[str]:
        return [f"{m.id}.logabs" for m in self.measurements] + [f.id for f in self.features]

    def size(self) -> int:
        return sum(expr_nodes(m.test) for m in self.measurements) + len(self.features) + len(
            self.branches
        )


class ProgramError(ValueError):
    pass


def validate(program: Program, limits: Limits = Limits()) -> None:
    ms = program.measurements
    if not 1 <= len(ms) <= limits.max_measurements:
        raise ProgramError(f"needs 1..{limits.max_measurements} measurements, got {len(ms)}")
    ids = [m.id for m in ms]
    if len(set(ids)) != len(ids):
        raise ProgramError("measurement ids must be unique")
    for m in ms:
        if m.proj not in limits.projections:
            raise ProgramError(f"{m.id}: projection {m.proj!r} not allowed here")
        if m.level not in limits.levels:
            raise ProgramError(f"{m.id}: level must be one of {limits.levels}")
        _validate_expr(m.test, limits, m.id)
        if expr_depth(m.test) > limits.max_depth:
            raise ProgramError(f"{m.id}: expression deeper than {limits.max_depth}")
        if expr_nodes(m.test) > limits.max_nodes:
            raise ProgramError(f"{m.id}: expression has more than {limits.max_nodes} nodes")
    if len(program.features) > limits.max_features:
        raise ProgramError(f"at most {limits.max_features} explicit features")
    known = set(ids)
    fids = set()
    for f in program.features:
        if f.op not in FEATURE_OPS:
            raise ProgramError(f"feature {f.id}: unknown op {f.op!r}")
        need = 1 if f.op == "valid" else 2
        if len(f.args) != need or any(a not in known for a in f.args):
            raise ProgramError(f"feature {f.id}: needs {need} measurement ids")
        if f.id in fids or f.id in known or "." in f.id:
            raise ProgramError(f"feature id {f.id!r} clashes or is malformed")
        fids.add(f.id)
    if len(program.branches) > limits.max_branches:
        raise ProgramError(f"at most {limits.max_branches} branches")
    seen: set[str] = set()
    available = set(program.feature_names())
    for b in program.branches:
        targets = list(b.then) + list(b.otherwise)
        if any(t not in known for t in targets):
            raise ProgramError("branch targets must be measurement ids")
        if seen & set(targets):
            raise ProgramError("a measurement may belong to at most one branch")
        seen |= set(targets)
        if b.feature not in available:
            raise ProgramError(f"branch condition {b.feature!r} is not a program feature")
        cond_meas = b.feature.split(".")[0]
        if cond_meas in targets:
            raise ProgramError("branch condition cannot depend on its own targets")
    if not set(ids) - seen:
        raise ProgramError("at least one measurement must run unconditionally")


def _validate_expr(e: dict, limits: Limits, where: str) -> None:
    if not isinstance(e, dict) or "op" not in e:
        raise ProgramError(f"{where}: malformed expression")
    op = e["op"]
    if op in NODE_OPS:
        if op == "scale":
            s = float(e.get("s", 0.0))
            if not (0 < abs(s) <= 10):
                raise ProgramError(f"{where}: scale must be in [-10,10] \\ {{0}}")
            _validate_expr(e["arg"], limits, where)
        else:
            args = e.get("args", [])
            if len(args) != 2:
                raise ProgramError(f"{where}: {op} takes exactly two arguments")
            for a in args:
                _validate_expr(a, limits, where)
        return
    if op not in LEAF_OPS:
        raise ProgramError(f"{where}: unknown op {op!r}")
    if op == "mode":
        if e.get("dim") not in DIMS:
            raise ProgramError(f"{where}: mode dim must be one of {sorted(DIMS)}")
        k = e.get("k")
        if not isinstance(k, int) or not 1 <= k <= limits.max_k:
            raise ProgramError(f"{where}: mode k must be an integer in [1, {limits.max_k}]")
        if e.get("phase", "sin") not in ("sin", "cos"):
            raise ProgramError(f"{where}: phase must be sin or cos")
    elif op == "twin":
        _check_cw(float(e["c"]), float(e["w"]), limits, where)
    elif op == "band":
        if e.get("dim") not in DIMS - {"t"} or e.get("side", "lo") not in ("lo", "hi"):
            raise ProgramError(f"{where}: band needs a spatial dim and side lo|hi")
        _check_cw(0.5, float(e["w"]), limits, where)
    elif op == "bump":
        c, w = e.get("c"), e.get("w")
        if c == "peak":
            ws = w.values() if isinstance(w, dict) else [w]
            for wi in ws:
                _check_cw(0.5, float(wi), limits, where)
        else:
            if not isinstance(c, dict) or not c or any(k not in DIMS for k in c):
                raise ProgramError(f"{where}: bump centre must map dims to [0,1] or be 'peak'")
            wd = w if isinstance(w, dict) else {k: w for k in c}
            if set(wd) != set(c):
                raise ProgramError(f"{where}: bump widths must cover the centre dims")
            for k in c:
                _check_cw(float(c[k]), float(wd[k]), limits, where)


def _check_cw(c: float, w: float, limits: Limits, where: str) -> None:
    if not 0.0 <= c <= 1.0:
        raise ProgramError(f"{where}: centre {c} outside [0,1]")
    if not limits.min_width <= w <= 1.0:
        raise ProgramError(f"{where}: width {w} outside [{limits.min_width}, 1]")


GRAMMAR_SUMMARY = """\
Program JSON: {"name", "measurements": [...<=6], "features": [...<=8], "branches": [...<=2]}
Measurement: {"id", "test": EXPR, "proj": "phys"|"plain", "level": 1|2|3}
EXPR leaves (coordinates are normalised to [0,1]; missing dims act as constant 1):
  {"op":"const"}
  {"op":"mode","dim":"x"|"y"|"t","k":1..64,"phase":"sin"|"cos"}
  {"op":"bump","c":{"x":cx,...}|"peak","w":{"x":wx,...}|w}   compact (1-s^2)^8 bump
                                                            (half-width w >= 0.05)
  {"op":"twin","c":tc,"w":tw}                               time window (bump in t)
  {"op":"band","dim":"x"|"y","side":"lo"|"hi","w":w}         near-boundary band
EXPR nodes: {"op":"add"|"mul","args":[E1,E2]}, {"op":"scale","s":s,"arg":E}; depth<=3
Every test function is multiplied by an envelope vanishing on spatial boundaries and at t=T.
phys: d = (<z, r> + initial-data terms) / ||L* z||  -> error component along L*z/||L*z||
plain: cosine between z and the residual r on the support
Default features: "<id>.logabs" = log10|value|. Extra features:
  {"id","op":"logratio","args":[m1,m2]}, {"id","op":"diff","args":[m1,m2]},
  {"id","op":"valid","args":[m1]}
Branch: {"feature": <feature name>, "gt": threshold, "then": [ids], "otherwise": [ids]}
"""
