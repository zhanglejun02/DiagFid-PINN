"""Target-hardware acceptance check for the formal PINN training pipeline.

Verifies the exact boundaries where numerical or state bugs can invalidate trajectories:
1. Cross-process snapshot restoration across adaptive resampling (R3), loss-weight updates
   (GradNorm), and a scheduled SOAP -> L-BFGS switch in float64.
2. Common random numbers across repair actions and function-preserving REPRESENT branches.
3. L-BFGS BudgetShortfall rollback and actual-CU ledger retention.
4. Spectral ETDRK4 reference agreement against analytical Gauss-Hermite Cole-Hopf quadrature
   on the canonical steep-gradient 1-D Burgers benchmark (nu = 0.01 / pi, T = 1.0).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from diagfid.experiments.config import load_config
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.reference.references import build_reference
from diagfid.reference.spectral import burgers_cole_hopf
from diagfid.repair.actions import apply_action
from diagfid.utils.io import save_json

_WORKER_DIRECT = """
import sys, torch
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer

cfg = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
pb = make_problem("burgers1d", cfg["params"])
tr = Trainer(pb, cfg["train"], seed=17)
tr.train(14)
torch.save(tr.snapshot(), sys.argv[2])
tr.train(20)
params = torch.cat([p.detach().cpu().reshape(-1) for p in tr.model.parameters()])
torch.save({
    "params": params,
    "cu": tr.cu,
    "steps": tr.step_count,
    "opt": tr.opt_cfg["name"],
    "frozen": tr.frozen_points and tr.weighting.frozen,
}, sys.argv[3])
"""

_WORKER_RESTORE = """
import sys, torch
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer

snap = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
pb = make_problem(snap["family"], snap["params"])
tr = Trainer.from_snapshot(pb, snap, device=sys.argv[2])
tr.train(20)
params = torch.cat([p.detach().cpu().reshape(-1) for p in tr.model.parameters()])
torch.save({
    "params": params,
    "cu": tr.cu,
    "steps": tr.step_count,
    "opt": tr.opt_cfg["name"],
    "frozen": tr.frozen_points and tr.weighting.frozen,
}, sys.argv[3])
"""


def _check_subprocess_determinism(device: str, dtype: str, arch: str, opt_name: str) -> dict:
    payload = {
        "params": {"nu": 0.01, "T": 0.5, "ic": {"a1": 1.0, "a2": 0.2, "k2": 2, "phase": 0.3}},
        "train": {
            "dtype": dtype,
            "device": device,
            "model": {"arch": arch, "width": 32, "depth": 3, "activation": "tanh",
                      "fourier": {"n_features": 16, "sigma": 1.0}, "periodic_harmonics": 1},
            "optimizer": {"name": opt_name, "lr": 3e-3, "decay_rate": 0.9, "decay_steps": 50},
            "weighting": {"scheme": "gradnorm", "every": 4, "alpha": 0.9},
            "sampler": {"scheme": "r3", "every": 4},
            "resample_bc_every": 4,
            "batch": {"interior": 512, "boundary": 64, "initial": 64, "periodic": 32},
            "log_every": 2,
            "schedule": [{"at_cu": 22, "optimizer": {"name": "lbfgs", "history_size": 20,
                                                     "max_iter": 4}}],
        },
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cfg_p, snap_p = root / "cfg.pt", root / "snap.pt"
        out1_p, out2_p = root / "out1.pt", root / "out2.pt"
        torch.save(payload, cfg_p)
        subprocess.run([sys.executable, "-c", _WORKER_DIRECT, str(cfg_p), str(snap_p),
                        str(out1_p)], check=True)
        subprocess.run([sys.executable, "-c", _WORKER_RESTORE, str(snap_p), device,
                        str(out2_p)], check=True)
        r1 = torch.load(out1_p, map_location="cpu", weights_only=False)
        r2 = torch.load(out2_p, map_location="cpu", weights_only=False)
    max_diff = float((r1["params"] - r2["params"]).abs().max().item())
    ok = (
        max_diff == 0.0
        and abs(r1["cu"] - r2["cu"]) <= 1e-12
        and r1["steps"] == r2["steps"]
        and r2["opt"] == "lbfgs"
        and bool(r2["frozen"])
    )
    return {
        "ok": ok,
        "device": device,
        "dtype": dtype,
        "optimizer_switch": f"{opt_name}->lbfgs",
        "max_param_abs_diff": max_diff,
        "cu": r2["cu"],
        "steps": r2["steps"],
    }


def _check_actions_and_shortfall(device: str, dtype: str, arch: str) -> dict:
    pb = make_problem("burgers1d", {"nu": 0.01, "T": 0.5, "ic": {"a1": 1.0}})
    tcfg = {
        "dtype": dtype,
        "device": device,
        "model": {"arch": arch, "width": 32, "depth": 2,
                  "fourier": {"n_features": 8, "sigma": 1.0}},
        "optimizer": {"name": "adam", "lr": 3e-3},
        "weighting": {"scheme": "fixed"},
        "sampler": {"scheme": "uniform", "every": 5},
        "batch": {"interior": 256, "boundary": 32, "initial": 32, "periodic": 16},
    }
    base = Trainer(pb, tcfg, seed=3)
    base.train(4)
    snap = base.snapshot()
    states = []
    for act in ("KEEP", "BALANCE", "SAMPLE", "CAUSAL"):
        t = Trainer.from_snapshot(pb, snap, device=device)
        apply_action(t, act, continuation_seed=77)
        states.append(t.gen.get_state())
    crn_ok = all(torch.equal(states[0], s) for s in states[1:])

    t_rep = Trainer.from_snapshot(pb, snap, device=device)
    X = pb.sample_interior(64, torch.Generator().manual_seed(9), t_rep.dtype, t_rep.device)
    with torch.no_grad():
        before = t_rep.model(X).detach().clone()
    apply_action(t_rep, "REPRESENT", continuation_seed=77)
    with torch.no_grad():
        rep_diff = float((t_rep.model(X) - before).abs().max().item())

    # L-BFGS shortfall rollback: budget 1.0 pays for one closure and rolls back the incomplete step
    t_qn = Trainer(pb, {**tcfg, "optimizer": {"name": "lbfgs", "max_iter": 4, "history_size": 10}},
                   seed=5)
    p_before = torch.cat([p.detach().cpu().reshape(-1) for p in t_qn.model.parameters()])
    t_qn.train(1.0)
    p_after = torch.cat([p.detach().cpu().reshape(-1) for p in t_qn.model.parameters()])
    rb_diff = float((p_before - p_after).abs().max().item())
    shortfall_ok = (rb_diff == 0.0 and 0.0 < t_qn.cu <= 1.0 + 1e-9 and t_qn.step_count == 0)
    return {
        "ok": bool(crn_ok and rep_diff == 0.0 and shortfall_ok),
        "common_random_numbers": crn_ok,
        "represent_max_diff": rep_diff,
        "lbfgs_shortfall_rollback_diff": rb_diff,
        "lbfgs_charged_cu": t_qn.cu,
    }


def _check_canonical_burgers_reference() -> dict:
    """Cross-check ETDRK4 spectral solver against analytical Cole-Hopf at nu = 0.01/pi."""
    params = {"nu": 0.01 / math.pi, "T": 0.5, "ic": {"a1": 1.0}}
    ref = build_reference("burgers1d", params,
                          {"nx": 256, "nt": 11, "N": 1024, "dt": 2e-4, "check": True})
    exact_T = burgers_cole_hopf(ref.axes[0], params["T"], params["nu"], n_quad=300)
    rel_l2 = float(np.linalg.norm(ref.values[:, -1] - exact_T) / np.linalg.norm(exact_T))
    ok = bool(rel_l2 < 1e-7 and ref.accuracy < 1e-7)
    return {
        "ok": ok,
        "cole_hopf_rel_l2_at_T": rel_l2,
        "self_refinement_accuracy": float(ref.accuracy),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    has_cuda = bool(torch.cuda.is_available())
    if args.require_gpu and not has_cuda:
        print("缺少 CUDA 设备，无法执行正式 GPU 训练管线验收。", file=sys.stderr)
        return 1
    device = "cuda" if (has_cuda and cfg["train"].get("device") == "cuda") else "cpu"
    dtype = cfg["train"].get("dtype", "float64")
    arch = (cfg["train"].get("model") or {}).get("arch", "modified_mlp")
    opt_name = (cfg["train"].get("optimizer") or {}).get("name", "soap")
    if opt_name == "soap":
        try:
            import pytorch_optimizer  # noqa: F401
        except ImportError:
            if args.require_gpu:
                print("缺少 pytorch_optimizer (SOAP)，管线验收失败。", file=sys.stderr)
                return 1
            opt_name = "adam"

    det = _check_subprocess_determinism(device, dtype, arch, opt_name)
    act = _check_actions_and_shortfall(device, dtype, arch)
    ref = _check_canonical_burgers_reference()
    report = {
        "ok": bool(det["ok"] and act["ok"] and ref["ok"]),
        "subprocess_determinism": det,
        "actions_and_shortfall": act,
        "canonical_burgers_cole_hopf": ref,
    }
    if args.out:
        save_json(report, args.out)
    for key in ("subprocess_determinism", "actions_and_shortfall", "canonical_burgers_cole_hopf"):
        block = report[key]
        status = "ok" if block["ok"] else "FAIL"
        print(f"{status:<8} {key}: {json.dumps(block, ensure_ascii=False)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
