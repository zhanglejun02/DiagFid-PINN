"""Fixed training-log features available to every learned method at the decision point."""

from __future__ import annotations

import math

import numpy as np
import torch

from diagfid.pdes.base import canonical_term_group
from diagfid.pinn.trainer import Trainer
from diagfid.utils.seeding import derive_seed, torch_generator

GROUPS = ("res", "bc", "ic")


def _log10(x: float) -> float:
    return math.log10(max(float(x), 1e-30))


def history_features(trainer: Trainer) -> dict[str, float]:
    hist = trainer.history
    feats: dict[str, float] = {}
    last = hist[-1]
    for g in GROUPS:
        vals = [v for t, v in last["terms"].items() if canonical_term_group(t) == g]
        feats[f"log_loss_{g}"] = _log10(sum(vals)) if vals else float("nan")
    feats["log_loss_total"] = _log10(last["loss"])
    w = last["weights"]
    for g in ("bc", "ic"):
        ws = [v for t, v in w.items() if canonical_term_group(t) == g]
        feats[f"log_weight_{g}"] = _log10(sum(ws) / max(w.get("res", 1.0), 1e-30)) if ws else float(
            "nan")
    tail = hist[len(hist) // 2:]
    if len(tail) >= 3:
        steps = np.log10(np.array([h["step"] + 1.0 for h in tail]))
        loss = np.log10(np.maximum([h["loss"] for h in tail], 1e-30))
        feats["loss_slope"] = float(np.polyfit(steps, loss, 1)[0])
        feats["loss_noise"] = float(np.std(np.diff(loss)))
        res = np.log10(np.maximum([h["terms"]["res"] for h in tail], 1e-30))
        feats["res_slope"] = float(np.polyfit(steps, res, 1)[0])
    else:
        feats.update(loss_slope=float("nan"), loss_noise=float("nan"), res_slope=float("nan"))
    return feats


def probe_features(trainer: Trainer, n: int) -> dict[str, float]:
    pb = trainer.problem
    gen = torch_generator(derive_seed(trainer.seed, "probe"))
    X = pb.sample_interior(n, gen, trainer.dtype, trainer.device)
    r, v = pb.residual_and_value(trainer.model, X, create_graph=False)
    r2 = (r**2).detach()
    tiny = torch.finfo(r2.dtype).tiny
    rms_r = float(r2.mean().sqrt())
    rms_v = float((v**2).mean().sqrt())
    feats = {"log_res_rel": _log10(rms_r / max(rms_v, 1e-30))}
    top = torch.sort(r2, descending=True).values
    feats["res_top10"] = float(top[: max(1, n // 10)].sum() / r2.sum().clamp(min=tiny))
    r2_mean = r2.mean().clamp(min=tiny)
    feats["res_kurt"] = _log10(float((r2 / r2_mean).square().mean()))
    ti = pb.domain.time_index
    if ti is not None:
        tau = pb.domain.to_unit(X)[:, ti]
        early, late = r2[tau < 0.5], r2[tau >= 0.5]
        feats["res_late_early"] = 0.5 * (_log10(float(late.mean())) - _log10(float(early.mean())))
    else:
        feats["res_late_early"] = float("nan")
    return feats


def gradient_features(trainer: Trainer) -> dict[str, float]:
    gs = trainer.grad_stats(keep_vectors=True)
    vecs: dict[str, torch.Tensor] = {}
    for t, g in gs.items():
        grp = canonical_term_group(t)
        vecs[grp] = vecs[grp] + g["vec"] if grp in vecs else g["vec"]
    feats: dict[str, float] = {}
    gres = vecs["res"]
    tiny = torch.finfo(gres.dtype).tiny
    for g in ("bc", "ic"):
        if g in vecs:
            feats[f"log_grad_ratio_{g}"] = _log10(float(vecs[g].norm() / gres.norm().clamp(
                min=tiny)))
            feats[f"grad_cos_{g}"] = float(torch.dot(vecs[g], gres) / (
                vecs[g].norm() * gres.norm()).clamp(min=tiny))
        else:
            feats[f"log_grad_ratio_{g}"] = float("nan")
            feats[f"grad_cos_{g}"] = float("nan")
    return feats


def standard_features(trainer: Trainer, probe_n: int = 1024) -> tuple[dict[str, float], float]:
    """Returns (features, cost in CU)."""
    feats = history_features(trainer)
    feats.update(probe_features(trainer, probe_n))
    feats.update(gradient_features(trainer))
    feats.update({f"pde_{k}" if not k.startswith("desc_") else k: float(v)
                  for k, v in trainer.problem.descriptors().items()})
    cost = probe_n / trainer.cfg["batch"]["interior"] * trainer.cfg["residual_cost_ratio"]
    cost += len(trainer.loss_term_names())
    return feats, cost * trainer.flops_ratio


def descriptor_features(problem) -> dict[str, float]:
    return {f"pde_{k}" if not k.startswith("desc_") else k: float(v)
            for k, v in problem.descriptors().items()}
