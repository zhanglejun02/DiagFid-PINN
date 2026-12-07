"""CPU-side checks for the formal-experiment launch scripts."""

import json
import subprocess

import pytest
import yaml

from diagfid.cli import main as cli_main
from diagfid.experiments.config import load_config
from scripts.formal.check_infra import main as check_infra
from scripts.formal.check_pilot import main as check_pilot
from scripts.formal.check_result import main as check_result
from scripts.formal.prepare_config import main as prepare_config
from scripts.pilot_stats import main as pilot_stats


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


def test_pilot_stats_reads_pilot_only_and_results_fallback(tmp_path, capsys):
    pilot_payload = {
        "best_action_counts": {"KEEP": 2, "BALANCE": 1, "SAMPLE": 0, "OPT": 1, "CAUSAL": 0,
                               "REPRESENT": 0},
        "keep_gap_mean": 0.05,
        "frac_cases_beating_keep_by_tie_tol": 0.5,
        "label_noise_sd": 0.012,
        "dominant_action_warning": False,
        "gates": {
            "node1": {"pass": True, "sentence": "节点一通过"},
            "node2": {"physics_vs_logs": {"pass": True, "sentence": "节点二通过"},
                      "h0": {"pass": False, "sentence": "H0 说明"}},
            "continue_sentence": "可以继续",
        },
    }
    pilot_only = tmp_path / "pilot_run"
    (pilot_only / "evaluation").mkdir(parents=True)
    pilot_file = pilot_only / "evaluation" / "pilot.json"
    pilot_file.write_text(json.dumps(pilot_payload))

    results_only = tmp_path / "full_run"
    (results_only / "evaluation").mkdir(parents=True)
    (results_only / "evaluation" / "results.json").write_text(json.dumps({"pilot": pilot_payload}))

    assert pilot_stats([str(pilot_only), str(pilot_file), str(results_only)]) == 0
    out = capsys.readouterr().out
    assert "KEEP 2, BALANCE 1" in out
    assert "节点一通过" in out


def test_common_sh_resolves_gpu_ids_and_forwards_args(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "calls.log"
    fake = bin_dir / "diagfid"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        f"echo \"gpu=$CUDA_VISIBLE_DEVICES args=$*\" >> {str(log_file)!r}\n"
    )
    fake.chmod(0o755)
    cmd = (
        f"export PATH={str(bin_dir)!r}:\"$PATH\" DIAGFID_CONFIG=/tmp/cfg.yaml; "
        "source scripts/formal/common.sh; "
        "GPU_IDS=2,5 run_sharded warmup --splits dev; "
        "unset GPU_IDS; CUDA_VISIBLE_DEVICES=3,7 run_sharded features --splits dev"
    )
    subprocess.run(["bash", "-c", cmd], check=True)
    lines = sorted(log_file.read_text().splitlines())
    assert "gpu=2 args=warmup --config /tmp/cfg.yaml --shard 0/2 --splits dev" in lines
    assert "gpu=5 args=warmup --config /tmp/cfg.yaml --shard 1/2 --splits dev" in lines
    assert "gpu=3 args=features --config /tmp/cfg.yaml --shard 0/2 --splits dev" in lines
    assert "gpu=7 args=features --config /tmp/cfg.yaml --shard 1/2 --splits dev" in lines


def test_sharded_dev_splits_pilot_does_not_touch_hidden_or_promotion(tmp_path):
    cfg = tmp_path / "mini.yaml"
    out = tmp_path / "out"
    cfg.write_text(yaml.safe_dump({
        "experiment": "mini_pilot",
        "out_dir": str(out),
        "seed": 11,
        "tasks": {
            "poisson2d": {"dev": 2, "promotion": 1, "hidden": 1},
            "heat2d": {"dev": 0, "promotion": 0, "hidden": 0},
            "burgers1d": {"dev": 0, "promotion": 0, "hidden": 0},
            "allen_cahn1d": {"dev": 0, "promotion": 0, "hidden": 0},
            "wave1d": {"dev": 0, "promotion": 0, "hidden": 1},
        },
        "seeds": {"dev": 1, "promotion": 1, "hidden": 1},
        "train": {
            "device": "cpu",
            "model": {"width": 8, "depth": 2, "fourier": {"n_features": 4, "sigma": 1.0}},
            "optimizer": {"name": "adam", "lr": 3e-3},
            "weighting": {"scheme": "fixed"},
            "batch": {"interior": 128, "boundary": 32, "initial": 32, "periodic": 16},
            "schedule": [],
        },
        "budget": {
            "warmup_cu": 3, "mechanism_cu": 5, "diag_cap_frac": 0.5,
            "checkpoints": [0.5, 1.0],
            "replicates": {"configs_per_family": 1, "n": 2},
            "probe": {"interior": 64, "boundary": 16, "initial": 16, "periodic": 8},
        },
        "diagnostics": {"grid": {"cells_per_dim": 2}, "probe_n": 64, "raw_field_n": 4,
                        "fingerprint_configs": 1},
        "reference": {"grids": {"poisson2d": {"nx": 17, "ny": 17},
                                "wave1d": {"nx": 17, "nt": 17}}},
        "evaluation": {"n_boot": 50},
    }))
    assert cli_main(["plan", "--config", str(cfg)]) == 0
    for shard in ("0/2", "1/2"):
        assert cli_main(["warmup", "--config", str(cfg), "--shard", shard,
                         "--splits", "dev"]) == 0
    for shard in ("0/2", "1/2"):
        assert cli_main(["menu", "--config", str(cfg), "--shard", shard,
                         "--splits", "dev"]) == 0
    assert cli_main(["score", "--config", str(cfg), "--splits", "dev"]) == 0
    for shard in ("0/2", "1/2"):
        assert cli_main(["features", "--config", str(cfg), "--shard", shard,
                         "--splits", "dev"]) == 0
    assert cli_main(["pilot", "--config", str(cfg)]) == 0

    assert (out / "evaluation" / "pilot.json").exists()
    warmups = {p.stem for p in (out / "warmup").glob("*.json")}
    assert warmups == {"poisson2d-dev-00_s0", "poisson2d-dev-01_s0"}
    scores = json.loads((out / "scores.json").read_text())
    assert set(scores) == {"poisson2d-dev-00_s0", "poisson2d-dev-01_s0"}
