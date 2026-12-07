"""Budget compliance, float64 scores, config resume, cost propagation and acceptance gates."""

import numpy as np
import pytest
from problems import ALL

from diagfid.diagnostics.fingerprint import fingerprint_features
from diagfid.diagnostics.raw_field import raw_field_features
from diagfid.diagnostics.standard_logs import standard_features
from diagfid.evolution.evaluator import Case
from diagfid.experiments.config import (
    ConfigConflict,
    config_fingerprint,
    load_config,
    require_compatible,
)
from diagfid.experiments.evaluation import choose, error_at, run_evaluation, time_to_threshold
from diagfid.experiments.gates import effect_target, node1_gate
from diagfid.experiments.methods import Method
from diagfid.experiments.pipeline import cost_model, index_within_budget, label, stage_plan
from diagfid.experiments.store import Store
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer


def _flip_example():
    """Two predictions whose true relative errors rank A ahead of B.

    Float32 storage reverses them. The construction is the n=1, seed=2 case found by
    searching Gaussian references: true errors 2.5e-8 and 6.0e-8.
    """
    rng = np.random.default_rng(2)
    ref = rng.normal(size=1) * float(rng.choice([1.0, 10.0, 0.1, np.pi]))
    norm = np.linalg.norm(ref)

    def prediction(relative, seed):
        direction = np.random.default_rng(seed).normal(size=ref.shape)
        direction /= np.linalg.norm(direction)
        return ref + direction * (relative * norm)

    preds = np.stack([prediction(2.5e-8, 5), prediction(6.0e-8, 11)])
    return ref, preds


def _relative(preds, ref):
    return np.linalg.norm(preds - ref, axis=1) / np.linalg.norm(ref)


def test_menu_predictions_keep_float64_and_the_ranking(tmp_path):
    ref, preds = _flip_example()
    before = _relative(preds, ref)
    assert before[0] < before[1]
    rounded = _relative(preds.astype(np.float32).astype(np.float64), ref)
    assert rounded[0] > rounded[1]

    store = Store(tmp_path)
    store.save_menu("case", "KEEP", 0, {"records": []}, preds)
    loaded = np.load(store.menu_paths("case", "KEEP", 0)[1])["preds"]
    assert loaded.dtype == np.float64
    after = _relative(loaded, ref)
    assert np.allclose(after, before, rtol=0, atol=0)
    assert after[0] < after[1]


def test_deployment_selects_by_actual_cu_not_nominal_fraction():
    # The nominal fraction says the middle state is at 10% and the last state is at 100%,
    # but the real spend is 3 CU and 12 CU. A 10.8 CU budget must not read the 12 CU state.
    traj = {"frac": [0.0, 0.1, 1.0], "cu": [0.0, 3.0, 12.0],
            "err": [9e-2, 2e-2, 1e-4], "probe": [4.0, 3.0, 1.0]}
    assert index_within_budget(traj, 1.0) == 0
    assert error_at(traj, 1.0) == pytest.approx(9e-2)
    assert error_at(traj, 10.8) == pytest.approx(2e-2)
    assert error_at(traj, 12.0) == pytest.approx(1e-4)
    censored, hit = time_to_threshold(traj, 10.8, tau=1e-3)
    assert hit == 0 and censored == pytest.approx(10.8)
    reached, hit = time_to_threshold(traj, 12.0, tau=1e-3)
    assert hit == 1 and reached == pytest.approx(12.0)
    scores = {"KEEP": {"0": traj}}
    assert label(scores, "KEEP", 0.0, 10.8) == pytest.approx(np.log10(2e-2))


def test_resume_refuses_a_changed_seed_and_warmup(tmp_path):
    first = load_config(overrides={"out_dir": str(tmp_path), "seed": 1,
                                   "budget": {"warmup_cu": 60}})
    store = Store(tmp_path)
    plan = stage_plan(first, store)
    assert plan["config_fingerprint"] == config_fingerprint(first)
    changed = load_config(overrides={"out_dir": str(tmp_path), "seed": 2,
                                     "budget": {"warmup_cu": 777}})
    with pytest.raises(ConfigConflict) as caught:
        stage_plan(changed, store)
    text = str(caught.value)
    assert "seed" in text and "warmup_cu" in text
    # the original directory is unchanged and still resumes under the original config
    again = stage_plan(first, store)
    assert again["configs"][0]["params"] == plan["configs"][0]["params"]
    # spelling the directory differently is not a config change
    moved = dict(first)
    moved["out_dir"] = str(tmp_path / "elsewhere")
    assert config_fingerprint(moved) == config_fingerprint(first)
    require_compatible(first, tmp_path)
    # the tie tolerance is fixed from the pilot noise after the menu exists
    tuned = load_config(overrides={"out_dir": str(tmp_path), "seed": 1,
                                   "budget": {"warmup_cu": 60},
                                   "evaluation": {"tie_tol": 0.02}})
    assert config_fingerprint(tuned) == config_fingerprint(first)
    assert stage_plan(tuned, store)["configs"][0]["params"] == plan["configs"][0]["params"]


def test_calibrated_cost_ratio_reaches_every_consumer():
    cfg = load_config(overrides={
        "diagnostics": {"residual_cost_ratio": 0.123},
        "train": {
            "residual_cost_ratio": 0.5,  # a stale trainer-side value must not win
            "weighting": {"scheme": "fixed"},
            "sampler": {"scheme": "rad", "every": 1, "pool_factor": 4},
            "batch": {"interior": 32, "boundary": 8, "initial": 8, "periodic": 4},
            "model": {"width": 8, "depth": 2, "fourier": {"n_features": 4, "sigma": 1.0}},
            "log_every": 1,
        },
    })
    assert cfg["train"]["residual_cost_ratio"] == pytest.approx(0.123)
    assert cost_model(cfg).to_cu(32) == pytest.approx(0.123)
    tr = Trainer(make_problem("poisson2d", ALL["poisson2d"]), cfg["train"], 0)
    tr.step()  # step 0 does not resample
    assert tr.cu == pytest.approx(tr.flops_ratio)
    expected = (1 + 4 * 0.123) * tr.flops_ratio
    assert tr._predict_step_cost() == pytest.approx(expected)
    before = tr.cu
    tr.step()
    assert tr.cu - before == pytest.approx(expected)

    _, raw_cost = raw_field_features(tr, n=4)
    assert raw_cost == pytest.approx(16 / 32 * 0.123 * tr.flops_ratio)
    _, probe_cost = standard_features(tr, probe_n=16)
    n_terms = len(tr.loss_term_names())
    assert probe_cost == pytest.approx((16 / 32 * 0.123 + n_terms) * tr.flops_ratio)
    _, fp_cost = fingerprint_features(tr)
    assert fp_cost == pytest.approx(13 * 0.123 * tr.flops_ratio)


def test_acceptance_gates_use_a_factor_of_two_and_the_pilot_gap():
    pilot = {"keep_gap_quantiles": [0.02, 0.40, 0.5, 0.6],
             "frac_cases_beating_keep_by_tie_tol": 0.5,
             "dominant_action_warning": False}
    node1 = node1_gate(pilot, tie_tol=0.05)
    assert node1["pass"]
    assert node1["error_ratio_best_over_keep"] == pytest.approx(10 ** -0.40)
    assert "通过" in node1["sentence"]

    weak = node1_gate({**pilot, "keep_gap_quantiles": [0.0, 0.01, 0.02, 0.03]}, 0.05)
    assert not weak["pass"]

    half = {"mean": -np.log10(2), "ci": [-0.5, -0.1], "p": 0.01, "p_holm": 0.02,
            "n_configs": 18}
    short = {"mean": -0.05, "ci": [-0.1, -0.01], "p": 0.01, "p_holm": 0.02, "n_configs": 18}
    reached = effect_target({"keep": half, "best_fixed_global": half}, "diagfid")
    assert reached["met"]
    assert "预注册效果目标达到" in reached["sentence"]
    assert "不证明" in reached["rule"]
    assert reached["comparisons"]["keep"]["error_ratio"] == pytest.approx(0.5)
    missed = effect_target({"keep": half, "best_fixed_global": short}, "diagfid")
    assert not missed["met"]
    assert "未达到" in missed["sentence"]


def test_trial_charges_the_sum_of_the_unselected_actions():
    # Three legal actions spend 2, 3 and 8 CU. The cheapest probe is the 8 CU action.
    # Extra training cost is 2 + 3, not (3 - 1) * 8.
    actions = ("KEEP", "BALANCE", "SAMPLE")
    spent = {"KEEP": 2.0, "BALANCE": 3.0, "SAMPLE": 8.0}
    probes = {"KEEP": 0.5, "BALANCE": 0.4, "SAMPLE": 0.1}
    scores = {"c0": {a: {"0": {"cu": [0.0, spent[a]], "frac": [0.0, 1.0],
                               "err": [1.0, 1.0], "probe": [1.0, probes[a]]}}
                     for a in actions}}
    case = Case("c0", "c0", "poisson2d", "dev", 0, {}, {a: 0.0 for a in actions}, {})
    cfg = load_config(overrides={
        "budget": {"mechanism_cu": 100, "probe": {"interior": 0, "boundary": 0,
                                                  "initial": 0, "periodic": 0}},
        "evaluation": {"trial_frac": 1.0},
        "diagnostics": {"residual_cost_ratio": 0.5},
    })
    choice, cost = choose(Method("trial_select", "trial"), None, [], [case], scores, cfg)
    assert choice.tolist() == [2]
    assert cost.tolist() == pytest.approx([5.0])


def test_evaluate_without_hidden_cases_writes_the_pilot_slot(tmp_path):
    families = ["poisson2d", "heat2d", "burgers1d", "allen_cahn1d", "wave1d"]
    cfg = load_config(overrides={
        "out_dir": str(tmp_path),
        "seed": 1,
        "held_out_families": [],
        "dev_orders": ["stratified"],
        "tasks": {fam: {"dev": 2 if fam != "wave1d" else 0, "promotion": 0, "hidden": 0}
                  for fam in families},
    })
    store = Store(tmp_path)
    stage_plan(cfg, store)
    store.save("scores.json", {})
    result = run_evaluation(cfg, store)
    assert result["rows"] == []
    assert result["hidden_cases"] == 0
    assert result["pilot"] == {}


def test_manifest_and_training_code_hash_reject_stale_run_directory(tmp_path, monkeypatch):
    from diagfid.experiments import config as cfg_mod

    cfg = load_config(overrides={"out_dir": str(tmp_path), "seed": 7})
    store = Store(tmp_path)
    stage_plan(cfg, store)
    assert (tmp_path / "manifest.json").exists()

    # Changing training code hash invalidates stored snapshots/menus
    fake_hashes = {**cfg_mod.code_hashes(), "training": "deadbeef00000000"}
    monkeypatch.setattr(cfg_mod, "code_hashes", lambda: fake_hashes)
    with pytest.raises(ConfigConflict, match="code_hashes.training"):
        require_compatible(cfg, tmp_path)

    # Pre-fix directories without manifest.json are also rejected
    monkeypatch.undo()
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(ConfigConflict, match="manifest.json"):
        require_compatible(cfg, tmp_path)
