import math

import pytest
import torch
from problems import ALL
from test_trainer_actions import TINY

from diagfid.diagnostics.dsl import Measurement, Program, validate
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.fingerprint import fingerprint_features
from diagfid.diagnostics.interpreter import CostModel, Interpreter, static_cost
from diagfid.diagnostics.library import DUAL_LIMITS, dual_basis, fixed_library
from diagfid.diagnostics.quadrature import CellGrid
from diagfid.diagnostics.raw_field import raw_field_features
from diagfid.diagnostics.standard_logs import standard_features
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer


@pytest.fixture(scope="module", params=sorted(ALL))
def trained(request):
    tr = Trainer(make_problem(request.param, ALL[request.param]), TINY, 0)
    tr.train(10)
    return tr


def test_standard_and_raw_features(trained):
    feats, cost = standard_features(trained, probe_n=256)
    assert cost > 0
    assert math.isfinite(feats["log_loss_res"]) and math.isfinite(feats["log_res_rel"])
    assert "desc_freq" in feats
    raw, rcost = raw_field_features(trained, n=8)
    assert len(raw) == 128 and rcost > 0
    assert all(math.isfinite(v) for v in raw.values())


def test_fingerprint_restores_model(trained):
    before = [p.detach().clone() for p in trained.model.parameters()]
    buf = trained.model.input_map.len.clone()
    feats, cost = fingerprint_features(trained)
    assert cost > 0 and any(math.isfinite(v) for v in feats.values())
    assert all(torch.equal(a, b) for a, b in zip(before, trained.model.parameters()))
    assert torch.equal(buf, trained.model.input_map.len)


@pytest.mark.parametrize("proj", ["phys", "plain"])
def test_fixed_programs_run_on_every_family(trained, proj):
    cache = FieldCache(trained.problem, trained.model, CellGrid(trained.problem.domain))
    interp = Interpreter(cache, CostModel(batch_points=4096))
    for prog in (fixed_library(proj), dual_basis(proj)):
        validate(prog, DUAL_LIMITS if prog.name.startswith("dual") else prog_limits())
        res = interp.run(prog)
        assert res.cost_cu > 0
        assert sum(math.isfinite(v) for v in res.features.values()) >= len(prog.measurements) // 2


def prog_limits():
    from diagfid.diagnostics.dsl import Limits

    return Limits()


def test_static_cost_bounds_actual_cost_with_peak_expressions():
    cm = CostModel(batch_points=1024, residual_cost_ratio=0.5, initial_cost_ratio=0.25)
    pb_p = make_problem("poisson2d", ALL["poisson2d"])
    g_p = CellGrid(pb_p.domain)
    p1 = Program("p1", [Measurement("m1", {
        "op": "add",
        "args": [{"op": "mode", "dim": "x", "k": 1},
                 {"op": "bump", "c": "peak", "w": 0.1}],
    }, "phys", 3)])
    validate(p1)
    r1 = Interpreter(FieldCache(pb_p, lambda X: X[:, 0], g_p), cm).run(p1)
    assert static_cost(p1, g_p, cm) >= r1.cost_cu - 1e-12

    pb_h = make_problem("heat2d", ALL["heat2d"])
    g_h = CellGrid(pb_h.domain)
    p2 = Program("p2", [Measurement("m1", {"op": "bump", "c": "peak", "w": {"x": 0.16}},
                                    "phys", 3)])
    validate(p2)
    r2 = Interpreter(FieldCache(pb_h, lambda X: X[:, 0], g_h), cm).run(p2)
    assert static_cost(p2, g_h, cm) >= r2.cost_cu - 1e-12


def test_float32_zero_field_features_do_not_underflow_to_nan():
    pb = make_problem("heat2d", ALL["heat2d"])
    tr = Trainer(pb, {**TINY, "dtype": "float32"}, 0)
    tr.train(4)
    with torch.no_grad():
        for p in tr.model.parameters():
            p.zero_()
    std, _ = standard_features(tr, probe_n=64)
    raw, _ = raw_field_features(tr, n=4)
    assert math.isfinite(std["res_top10"]) and math.isfinite(std["res_kurt"])
    assert all(math.isfinite(v) for v in raw.values())
