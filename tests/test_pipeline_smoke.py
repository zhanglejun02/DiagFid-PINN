import json

import numpy as np
import pytest

from diagfid.cli import main
from diagfid.utils.io import load_yaml

TINY = """
experiment: pytest
seed: 3
tasks:
  poisson2d: {dev: 2, promotion: 1, hidden: 1}
  heat2d: {dev: 2, promotion: 1, hidden: 0}
  burgers1d: {dev: 2, promotion: 1, hidden: 1}
  allen_cahn1d: {dev: 2, promotion: 1, hidden: 0}
  wave1d: {dev: 0, promotion: 0, hidden: 1}
seeds: {dev: 1, promotion: 1, hidden: 1}
dev_orders: [stratified, blocked]
param_space:
  burgers1d: {nu: [0.01, 0.03]}
  allen_cahn1d: {D: [0.001, 0.005]}
train:
  model: {width: 8, depth: 2, fourier: {n_features: 4, sigma: 1.0}}
  optimizer: {name: adam, lr: 3.0e-3}
  weighting: {scheme: gradnorm, every: 10}
  batch: {interior: 512, boundary: 64, initial: 64, periodic: 32}
  log_every: 5
  schedule:
    - {at_cu: 40, optimizer: {name: lbfgs, history_size: 10, max_iter: 3}}
budget:
  warmup_cu: 20
  mechanism_cu: 30
  diag_cap_frac: 0.5
  checkpoints: [0.05, 0.5, 0.9, 0.99, 1.0]
  replicates: {configs_per_family: 1, n: 2}
  probe: {interior: 128, boundary: 32, initial: 32, periodic: 16}
diagnostics:
  grid: {cells_per_dim: 4}
  probe_n: 128
  raw_field_n: 4
  fingerprint_configs: 1
reference:
  grids:
    poisson2d: {nx: 17, ny: 17}
    heat2d: {nx: 9, ny: 9, nt: 5}
    wave1d: {nx: 17, nt: 17}
    burgers1d: {nx: 32, nt: 11, N: 512, dt: 2.0e-4, check: false}
    allen_cahn1d: {nx: 32, nt: 11, N: 256, dt: 2.0e-4, check: false}
evolution:
  proposers: [mutation, llm]
  arms: [phys, plain]
  n_stages: 2
  configs_per_stage: 4
  candidates_per_stage: 2
  population: 2
evaluation:
  n_boot: 200
"""


@pytest.mark.slow
def test_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv("DIAGFID_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(TINY)
    out = tmp_path / "run"
    assert load_yaml(cfg)["experiment"] == "pytest"
    assert main(["all", "--config", str(cfg), "--out", str(out)]) == 0
    assert main(["report", "--config", str(cfg), "--out", str(out)]) == 0
    summary = json.loads((out / "evaluation" / "summary.json").read_text())
    methods = summary["methods"]
    for m in ("oracle", "keep", "best_fixed_global", "logs_head", "raw_ranker_ridge",
              "fixed_phys", "fixed_plain", "dual_basis", "policy_evolution", "trial_select",
              "evolved_phys_search", "evolved_plain_search"):
        assert m in methods, m
    assert methods["oracle"]["regret"] == 0.0
    assert all(s["regret"] >= 0 for s in methods.values())
    status = json.loads((out / "evolution" / "status.json").read_text())
    assert status["phys_llm/stratified"].startswith("skipped")
    assert summary["main_method"] == "evolved_phys_search"
    assert set(summary["primary_endpoint"]) == {"keep", "best_fixed_global"}
    assert all(0.0 <= d["p_holm"] <= 1.0 for d in summary["primary_endpoint"].values())
    assert "met" in summary["effect_target"]
    assert "预注册效果目标" in summary["effect_target"]["rule"]
    assert "不证明" in summary["effect_target"]["rule"]
    result = json.loads((out / "evaluation" / "results.json").read_text())
    gates = result["pilot"]["gates"]
    assert "sentence" in gates["node1"] and "sentence" in gates["node2"]["h0"]
    assert "sentence" in gates["node2"]["physics_vs_logs"]
    assert gates["node2"]["representation"].startswith("8×8")
    report = (out / "report" / "report.md").read_text()
    assert "先导与效果目标" in report and gates["continue_sentence"] in report
    assert main(["pilot", "--config", str(cfg), "--out", str(out)]) == 0
    pilot = json.loads((out / "evaluation" / "pilot.json").read_text())
    assert pilot["gates"]["node1"]["sentence"]
    assert pilot["gates"]["node2"]["physics_vs_logs"]["sentence"]
    assert (out / "report" / "pilot.md").exists()
    scores = json.loads((out / "scores.json").read_text())
    for case in scores.values():
        for action in case.values():
            for rep in action.values():
                cu = rep["cu"]
                assert cu[0] == 0
                assert cu == sorted(cu)
                assert cu[-1] <= 30 + 1e-9
    sample = next((out / "menu").glob("*/*.npz"))
    assert np.load(sample)["preds"].dtype == np.float64
    # resumable: a second run finds every stage complete
    assert main(["all", "--config", str(cfg), "--out", str(out)]) == 0
