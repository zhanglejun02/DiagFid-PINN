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
    assert tr.cu <= 12 + 1e-9
    nxt = tr._predict_step_cost()
    assert nxt is None or tr.cu + nxt > 12 - 1e-9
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
    problem = make_problem("wave1d", ALL["wave1d"])
    tr = _trainer("wave1d")
    snap = tr.snapshot()
    seen = {}
    tr.train(10, checkpoints=[5], on_checkpoint=lambda t, c: seen.setdefault(c, _params(t)))
    assert tr.cu <= 10 + 1e-9
    for consumed, params in seen.items():
        assert 5 - 1e-9 <= consumed <= 10 + 1e-9
        short = Trainer.from_snapshot(problem, snap)
        short.train(consumed)
        assert abs(short.cu - consumed) < 1e-9
        assert torch.equal(params, _params(short))
    full = Trainer.from_snapshot(problem, snap)
    full.train(10)
    assert abs(full.cu - tr.cu) < 1e-9
    assert torch.equal(_params(full), _params(tr))


def test_requested_budget_is_not_exceeded():
    # Poisson has residual and boundary terms. GradNorm at step 0 charges one extra gradient
    # per term, so the first step costs 3 CU. A request of 1 CU used to keep that step.
    tr = _trainer("poisson2d")
    first = tr._predict_step_cost()
    assert first == 1 + len(tr.loss_term_names())
    assert first > 1
    tr.train(1)
    assert tr.step_count == 0 and tr.cu == 0

    tr = _trainer("poisson2d")
    tr.train(10.8)
    assert tr.cu <= 10.8 + 1e-9
    assert tr.cu + tr._predict_step_cost() > 10.8


def _count_losses(tr):
    calls = {"n": 0}
    original = tr.losses

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    tr.losses = wrapped
    return calls


def test_lbfgs_shortfall_keeps_spent_compute_and_stops_before_the_next_closure():
    cfg = {**TINY, "optimizer": {"name": "lbfgs", "max_iter": 4, "history_size": 5},
           "weighting": {"scheme": "fixed"}}
    problem = make_problem("poisson2d", ALL["poisson2d"])
    # One closure costs 1 CU. A budget of 0.5 must not run it.
    tr = Trainer(problem, cfg, 0)
    before = _params(tr)
    calls = _count_losses(tr)
    tr.train(0.5)
    assert calls["n"] == 0
    assert tr.cu == 0 and tr.step_count == 0
    assert torch.equal(before, _params(tr))
    # A budget of 1 used to run several closures and then roll the ledger back to 0.
    # The closure that fits is charged; the next one is refused before it runs; the model
    # returns to the pre-step state.
    tr = Trainer(problem, cfg, 1)
    before = _params(tr)
    calls = _count_losses(tr)
    tr.train(1.0)
    assert calls["n"] >= 1
    assert tr.cu == pytest.approx(calls["n"])
    assert tr.cu <= 1.0 + 1e-9
    assert tr.step_count == 0
    assert torch.equal(before, _params(tr))
    assert tr.wall > 0
    tr.train(8)
    assert tr.cu <= 1.0 + 8 + 1e-9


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
        cu0, step0 = tr.cu, tr.step_count
        # OPT's first L-BFGS step can cost more than a few CU; the budget has to fit that step
        # or the trainer correctly refuses to take it.
        tr.train(80)
        assert step0 < tr.step_count
        assert cu0 < tr.cu <= cu0 + 80 + 1e-9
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
    assert tr.cu - snap["cu"] <= 30 + 1e-9 and tr2.cu - snap["cu"] <= 30 + 1e-9
    assert torch.equal(_params(tr), _params(tr2))
    for consumed, params in seen.items():
        assert consumed <= 30 + 1e-9
        short = Trainer.from_snapshot(problem, snap)
        short.train(consumed)
        assert abs((short.cu - snap["cu"]) - consumed) < 1e-9
        assert torch.equal(params, _params(short))


def test_snapshot_restore_preserves_float64_and_rng_under_soap_and_resampling():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        cfg = {
            **TINY,
            "dtype": "float64",
            "model": {"arch": "modified_mlp", "width": 16, "depth": 2,
                      "fourier": {"n_features": 4, "sigma": 1.0}},
            "optimizer": {"name": "soap", "lr": 3e-3},
            "weighting": {"scheme": "relobralo"},
            "sampler": {"scheme": "uniform", "every": 3},
            "resample_bc_every": 3,
        }
        problem = make_problem("burgers1d", ALL["burgers1d"])
        tr = Trainer(problem, cfg, seed=5)
        assert next(tr.model.parameters()).dtype == torch.float64
        tr.train(6)
        snap = tr.snapshot()
        tr2 = Trainer.from_snapshot(problem, snap)
        assert torch.equal(_params(tr), _params(tr2))
        assert torch.equal(tr.gen.get_state(), tr2.gen.get_state())
        tr.train(6)
        tr2.train(6)
        assert torch.equal(_params(tr), _params(tr2))

        # Common random numbers: SAMPLE must not consume generator draws during setup.
        a = Trainer.from_snapshot(problem, snap)
        b = Trainer.from_snapshot(problem, snap)
        apply_action(a, "KEEP", continuation_seed=99)
        apply_action(b, "SAMPLE", continuation_seed=99)
        assert torch.equal(a.gen.get_state(), b.gen.get_state())
    finally:
        torch.set_default_dtype(prev)
