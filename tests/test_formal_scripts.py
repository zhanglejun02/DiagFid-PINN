"""CPU-side checks for the formal-experiment launch scripts."""

import json
import subprocess

import pytest
import yaml

from diagfid.experiments.config import load_config
from scripts.formal.check_infra import main as check_infra
from scripts.formal.check_pilot import main as check_pilot
from scripts.formal.check_result import main as check_result
from scripts.formal.prepare_config import main as prepare_config


def test_check_infra_does_not_require_cuda_unless_asked():
    assert check_infra([]) == 0
    if not __import__("torch").cuda.is_available():
        assert check_infra(["--require-gpu"]) == 1


def test_prepare_config_copies_the_measured_ratio(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({
        "seconds_per_cu": 0.02, "residual_cost_ratio": 0.123,
        "device": "cuda", "dtype": "torch.float64",
    }))
    out = tmp_path / "run.yaml"
    assert prepare_config(["--base", "configs/default.yaml", "--calibration", str(calibration),
                           "--out", str(out)]) == 0
    raw = yaml.safe_load(out.read_text())
    assert raw["diagnostics"]["residual_cost_ratio"] == pytest.approx(0.123)
    assert raw["calibration"]["seconds_per_cu"] == pytest.approx(0.02)
    loaded = load_config(out)
    assert loaded["train"]["residual_cost_ratio"] == pytest.approx(0.123)


def _pilot(path, node1, node2):
    path.write_text(json.dumps({
        "label_noise_sd": 0.01,
        "gates": {
            "node1": {"pass": node1, "sentence": "节点一"},
            "node2": {"physics_vs_logs": {"pass": node2, "sentence": "节点二"},
                      "h0": {"pass": False, "sentence": "误差摘要未通过"}},
            "continue_sentence": "继续" if node1 and node2 else "停止",
        },
    }))


def test_pilot_gate_blocks_the_full_run(tmp_path):
    path = tmp_path / "pilot.json"
    _pilot(path, True, False)
    assert check_pilot([str(path)]) == 2
    _pilot(path, True, True)
    assert check_pilot([str(path)]) == 0


def test_result_check_requires_the_contribution_rows(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({
        "main_method": "diagfid",
        "effect_target": {"met": False, "rule": "目标", "sentence": "未达到"},
        "comparisons_vs_main": {
            "fixed_phys": {"deploy_log_err": {"mean": -0.1, "ci": [-0.2, -0.01]}},
        },
    }))
    assert check_result([str(path)]) == 1
    summary = json.loads(path.read_text())
    for name in ("raw_ranker_trees", "evolved_phys_search"):
        summary["comparisons_vs_main"][name] = {
            "deploy_log_err": {"mean": -0.2, "ci": [-0.3, -0.05]}}
    path.write_text(json.dumps(summary))
    assert check_result([str(path)]) == 0


def test_shell_scripts_parse():
    for name in ("run_calibrate.sh", "run_pilot.sh", "run_full.sh"):
        script = f"scripts/formal/{name}"
        subprocess.run(["bash", "-n", script], check=True)
