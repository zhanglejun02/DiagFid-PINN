"""Restricted diagnostic-program language.

A program is plain JSON: a few measurements (test function + projection type + quadrature
level), optional contrast features, and at most a couple of conditional branches that decide
whether extra measurements run. Programs cannot read files, references, or problem identifiers;
they only see what the interpreter passes them.
"""

from __future__ import annotations

import copy
import json
import math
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
        if not isinstance(d, dict):
            raise ProgramError("program must be a JSON object")
        raw_ms = d.get("measurements")
        if not isinstance(raw_ms, (list, tuple)):
            raise ProgramError("program requires a 'measurements' list")
        measurements = []
        for i, m in enumerate(raw_ms):
            if not isinstance(m, dict) or "id" not in m or "test" not in m:
                raise ProgramError(f"measurement {i}: requires 'id' and 'test'")
            mid = m["id"]
            if not isinstance(mid, str) or not mid or "." in mid:
                raise ProgramError(f"measurement {i}: id must be a non-empty string without '.'")
            proj = m.get("proj", "phys")
            if not isinstance(proj, str):
                raise ProgramError(f"{mid}: proj must be a string")
            level = m.get("level", 2)
            if isinstance(level, bool) or not isinstance(level, int):
                raise ProgramError(f"{mid}: level must be an integer")
            measurements.append(Measurement(id=mid, test=m["test"], proj=proj, level=level))
        raw_fs = d.get("features")
        raw_fs = [] if raw_fs is None else raw_fs
        if not isinstance(raw_fs, (list, tuple)):
            raise ProgramError("'features' must be a list")
        features = []
        for i, f in enumerate(raw_fs):
            if not isinstance(f, dict) or "id" not in f or "op" not in f or "args" not in f:
                raise ProgramError(f"feature {i}: requires 'id', 'op' and 'args'")
            if not isinstance(f["id"], str) or not isinstance(f["op"], str):
                raise ProgramError(f"feature {i}: 'id' and 'op' must be strings")
            args = f["args"]
            if not isinstance(args, (list, tuple)) or any(not isinstance(a, str) for a in args):
                raise ProgramError(f"feature {f['id']}: 'args' must be a list of measurement ids")
            features.append(Feature(id=f["id"], op=f["op"], args=list(args)))
        raw_bs = d.get("branches")
        raw_bs = [] if raw_bs is None else raw_bs
        if not isinstance(raw_bs, (list, tuple)):
            raise ProgramError("'branches' must be a list")
        branches = []
        for i, b in enumerate(raw_bs):
            if not isinstance(b, dict) or "feature" not in b or "gt" not in b:
                raise ProgramError(f"branch {i}: requires 'feature' and 'gt'")
            if not isinstance(b["feature"], str):
                raise ProgramError(f"branch {i}: 'feature' must be a string")
            gt = _num(b["gt"], f"branch {i}", "gt")
            then = b.get("then")
            otherwise = b.get("otherwise", b.get("else"))
            then = [] if then is None else then
            otherwise = [] if otherwise is None else otherwise
            if not isinstance(then, (list, tuple)) or not isinstance(otherwise, (list, tuple)):
                raise ProgramError(f"branch {i}: 'then' and 'otherwise' must be lists")
            if any(not isinstance(t, str) for t in (*then, *otherwise)):
                raise ProgramError(f"branch {i}: targets must be measurement ids")
            branches.append(Branch(feature=b["feature"], gt=gt, then=list(then),
                                   otherwise=list(otherwise)))
        meta = d.get("meta")
        name = d.get("name")
        return cls(
            name=str(name) if name is not None else "program",
            measurements=measurements,
            features=features,
            branches=branches,
            meta=dict(meta) if isinstance(meta, dict) else {},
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


def _num(value, where: str, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProgramError(f"{where}: {field} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ProgramError(f"{where}: {field} must be a finite number")
    return out


def validate(program: Program, limits: Limits = Limits()) -> None:
    ms = program.measurements
    if not isinstance(ms, (list, tuple)) or not 1 <= len(ms) <= limits.max_measurements:
        n = len(ms) if isinstance(ms, (list, tuple)) else "non-list"
        raise ProgramError(f"needs 1..{limits.max_measurements} measurements, got {n}")
    ids = [m.id for m in ms]
    if any(not isinstance(i, str) or not i or "." in i for i in ids):
        raise ProgramError("measurement ids must be non-empty strings without '.'")
    if len(set(ids)) != len(ids):
        raise ProgramError("measurement ids must be unique")
    for m in ms:
        if not isinstance(m.proj, str) or m.proj not in limits.projections:
            raise ProgramError(f"{m.id}: projection {m.proj!r} not allowed here")
        if (isinstance(m.level, bool) or not isinstance(m.level, int)
                or m.level not in limits.levels):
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
        if not isinstance(f.id, str) or not f.id or f.id in fids or f.id in known or "." in f.id:
            raise ProgramError(f"feature id {f.id!r} clashes or is malformed")
        if not isinstance(f.op, str) or f.op not in FEATURE_OPS:
            raise ProgramError(f"feature {f.id}: unknown op {f.op!r}")
        need = 1 if f.op == "valid" else 2
        if (not isinstance(f.args, (list, tuple)) or len(f.args) != need
                or any(not isinstance(a, str) or a not in known for a in f.args)):
            raise ProgramError(f"feature {f.id}: needs {need} measurement ids")
        fids.add(f.id)
    if len(program.branches) > limits.max_branches:
        raise ProgramError(f"at most {limits.max_branches} branches")
    seen: set[str] = set()
    available = set(program.feature_names())
    for i, b in enumerate(program.branches):
        _num(b.gt, f"branch {i}", "gt")
        if not isinstance(b.then, (list, tuple)) or not isinstance(b.otherwise, (list, tuple)):
            raise ProgramError("branch targets must be lists of measurement ids")
        targets = list(b.then) + list(b.otherwise)
        if any(not isinstance(t, str) or t not in known for t in targets):
            raise ProgramError("branch targets must be measurement ids")
        if seen & set(targets):
            raise ProgramError("a measurement may belong to at most one branch")
        seen |= set(targets)
        if not isinstance(b.feature, str) or b.feature not in available:
            raise ProgramError(f"branch condition {b.feature!r} is not a program feature")
        cond_meas = b.feature.split(".")[0]
        if cond_meas in targets:
            raise ProgramError("branch condition cannot depend on its own targets")
    if not set(ids) - seen:
        raise ProgramError("at least one measurement must run unconditionally")


def _validate_expr(e: dict, limits: Limits, where: str) -> None:
    if not isinstance(e, dict) or not isinstance(e.get("op"), str):
        raise ProgramError(f"{where}: malformed expression")
    op = e["op"]
    if op in NODE_OPS:
        if op == "scale":
            s = _num(e.get("s"), where, "s")
            if not (0 < abs(s) <= 10):
                raise ProgramError(f"{where}: scale must be in [-10,10] \\ {{0}}")
            if "arg" not in e:
                raise ProgramError(f"{where}: scale requires 'arg'")
            _validate_expr(e["arg"], limits, where)
        else:
            args = e.get("args")
            if not isinstance(args, (list, tuple)) or len(args) != 2:
                raise ProgramError(f"{where}: {op} takes exactly two arguments")
            for a in args:
                _validate_expr(a, limits, where)
        return
    if op not in LEAF_OPS:
        raise ProgramError(f"{where}: unknown op {op!r}")
    if op == "mode":
        dim = e.get("dim")
        if not isinstance(dim, str) or dim not in DIMS:
            raise ProgramError(f"{where}: mode dim must be one of {sorted(DIMS)}")
        k = e.get("k")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= limits.max_k:
            raise ProgramError(f"{where}: mode k must be an integer in [1, {limits.max_k}]")
        phase = e.get("phase", "sin")
        if not isinstance(phase, str) or phase not in ("sin", "cos"):
            raise ProgramError(f"{where}: phase must be sin or cos")
    elif op == "twin":
        _check_cw(_num(e.get("c"), where, "c"), _num(e.get("w"), where, "w"), limits, where)
    elif op == "band":
        dim, side = e.get("dim"), e.get("side", "lo")
        if (not isinstance(dim, str) or dim not in DIMS - {"t"}
                or not isinstance(side, str) or side not in ("lo", "hi")):
            raise ProgramError(f"{where}: band needs a spatial dim and side lo|hi")
        _check_cw(0.5, _num(e.get("w"), where, "w"), limits, where)
    elif op == "bump":
        c, w = e.get("c"), e.get("w")
        if c == "peak":
            if isinstance(w, dict):
                if not w or any(not isinstance(k, str) or k not in DIMS for k in w):
                    raise ProgramError(f"{where}: bump widths must map dims in {sorted(DIMS)}")
                ws = list(w.values())
            else:
                ws = [w]
            for wi in ws:
                _check_cw(0.5, _num(wi, where, "w"), limits, where)
        else:
            if (not isinstance(c, dict) or not c
                    or any(not isinstance(k, str) or k not in DIMS for k in c)):
                raise ProgramError(f"{where}: bump centre must map dims to [0,1] or be 'peak'")
            wd = w if isinstance(w, dict) else {k: w for k in c}
            if set(wd) != set(c):
                raise ProgramError(f"{where}: bump widths must cover the centre dims")
            for k in c:
                _check_cw(_num(c[k], where, f"c.{k}"), _num(wd[k], where, f"w.{k}"), limits, where)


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
