import math

import pytest
import torch
from problems import ALL

from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.repair.actions import apply_action, legal_actions

TINY = {
    "model": {"width": 16, "depth": 2, "fourier": {"n_features": 8, "sigma": 1.0}},
    "batch": {"interior": 128, "boundary": 32, "initial": 32, "periodic": 16},
    "weighting": {"scheme": "gradnorm", "every": 5},
    "log_every": 2,
}


def _trainer(family, seed=0):
    return Trainer(make_problem(family, ALL[family]), TINY, seed)


def _params(tr):
    return torch.cat([p.detach().reshape(-1) for p in tr.model.parameters()])


@pytest.mark.parametrize("family", sorted(ALL))
def test_training_runs_and_charges_cost(family):
    tr = _trainer(family)
    tr.train(12)
    assert tr.cu >= 12
    assert tr.history and all(math.isfinite(h["loss"]) for h in tr.history)
    # gradnorm with every=5 charges one extra gradient per loss term at steps 0, 5, 10
    n_terms = len(tr.loss_term_names())
    assert abs(tr.cu - (tr.step_count + n_terms * len(range(0, tr.step_count, 5)))) < 1e-9


@pytest.mark.parametrize("family", ["burgers1d", "heat2d"])
def test_snapshot_restore_is_deterministic(family):
    tr = _trainer(family)
    tr.train(8)
    snap = tr.snapshot()
    tr.train(8)
    a = _params(tr)
    tr2 = Trainer.from_snapshot(make_problem(family, ALL[family]), snap)
    tr2.train(8)
    assert torch.equal(a, _params(tr2))


def test_repeated_restores_share_one_start():
    problem = make_problem("burgers1d", ALL["burgers1d"])
    tr = _trainer("burgers1d")
    tr.train(6)
    snap = tr.snapshot()
    runs = []
    for _ in range(2):
        t = Trainer.from_snapshot(problem, snap)
        t.train(6)
        runs.append(_params(t))
    assert torch.equal(*runs)


def test_checkpoint_equals_shorter_run():
    tr = _trainer("wave1d")
    snap = tr.snapshot()
    seen = {}
    tr.train(10, checkpoints=[5], on_checkpoint=lambda t, c: seen.setdefault(c, _params(t)))
    short = Trainer.from_snapshot(make_problem("wave1d", ALL["wave1d"]), snap)
    short.train(5)
    assert torch.equal(seen[5], _params(short))


def test_represent_preserves_function():
    tr = _trainer("poisson2d")
    tr.train(4)
    X = tr.problem.sample_interior(64, tr.gen, torch.float64, "cpu")
    before = tr.model(X).detach()
    apply_action(tr, "REPRESENT")
    assert torch.allclose(before, tr.model(X).detach(), atol=0, rtol=0)
    assert tr.flops_ratio > 1.0
    tr.train(4)


@pytest.mark.parametrize("family", sorted(ALL))
def test_every_legal_action_applies(family):
    base = _trainer(family)
    base.train(6)
    snap = base.snapshot()
    actions = legal_actions(base)
    assert actions[0] == "KEEP"
    assert ("CAUSAL" in actions) == make_problem(family, ALL[family]).time_dependent
    for a in actions:
        tr = Trainer.from_snapshot(make_problem(family, ALL[family]), snap)
        apply_action(tr, a, continuation_seed=123)
        cu0 = tr.cu
        tr.train(6)
        assert tr.cu - cu0 >= 6
        assert all(math.isfinite(v) for v in tr.last_terms.values()), (a, tr.last_terms)
        assert tr.actions[-1] == a


SWITCH = {"schedule": [{"at_cu": 10, "optimizer": {"name": "lbfgs", "max_iter": 3}}]}


def test_scheduled_switch_is_keyed_to_consumed_cost():
    problem = make_problem("allen_cahn1d", ALL["allen_cahn1d"])
    tr = Trainer(problem, {**TINY, **SWITCH}, 0)
    tr.train(6)
    assert tr.opt_cfg["name"] == "adam"
    assert set(legal_actions(tr)) >= {"BALANCE", "SAMPLE", "OPT"}
    apply_action(tr, "CAUSAL")
    snap = tr.snapshot()
    tr.train(30)
    assert tr.opt_cfg["name"] == "lbfgs" and tr.schedule_done == 1
    assert tr.frozen_points and tr.weighting.frozen and tr.causal.frozen
    # the quasi-Newton phase has a fixed objective, so sampling and balancing are closed
    assert not {"BALANCE", "SAMPLE", "OPT"} & set(legal_actions(tr))
    tr2 = Trainer.from_snapshot(problem, snap)
    seen = {}
    tr2.train(30, checkpoints=[12], on_checkpoint=lambda t, c: seen.setdefault(c, _params(t)))
    assert torch.equal(_params(tr), _params(tr2))
    short = Trainer.from_snapshot(problem, snap)
    short.train(12)
    assert torch.equal(seen[12], _params(short))
