"""Reaction fingerprints adapted from VERDI to PINNs (an adaptation, not the original method).

Small reversible perturbations are applied to the frozen network and the paired change of each
loss term is recorded at two doses. All evaluations are charged in CU.
"""

from __future__ import annotations

import contextlib
import math

import torch

from diagfid.pdes.base import canonical_term_group
from diagfid.pinn.trainer import Trainer

PERTURBATIONS = ("out_scale", "last_layer", "input_stretch")


@contextlib.contextmanager
def _perturbed(trainer: Trainer, kind: str, dose: float):
    m = trainer.model
    if kind == "out_scale":
        w, b = m.body.out.weight, m.body.out.bias
        saved = (w.detach().clone(), b.detach().clone())
        with torch.no_grad():
            w.mul_(1 + dose)
            b.mul_(1 + dose)
    elif kind == "last_layer":
        w = m.body.out.weight
        saved = (w.detach().clone(),)
        g = torch.Generator().manual_seed(17)
        noise = torch.randn(w.shape, generator=g).to(w)
        with torch.no_grad():
            w.add_(dose * w.norm() / math.sqrt(w.numel()) * noise)
    elif kind == "input_stretch":
        ln = m.input_map.len
        saved = (ln.detach().clone(),)
        with torch.no_grad():
            ln.mul_(1 + dose)
    else:
        raise ValueError(kind)
    try:
        yield
    finally:
        with torch.no_grad():
            if kind == "out_scale":
                m.body.out.weight.copy_(saved[0])
                m.body.out.bias.copy_(saved[1])
            elif kind == "last_layer":
                m.body.out.weight.copy_(saved[0])
            else:
                m.input_map.len.copy_(saved[0])


def _group_losses(trainer: Trainer) -> dict[str, float]:
    out: dict[str, float] = {}
    for t, v in trainer.losses().items():
        g = canonical_term_group(t)
        out[g] = out.get(g, 0.0) + float(v.detach())
    return out


def fingerprint_features(trainer: Trainer, doses=(1e-3, 1e-2)) -> tuple[dict[str, float], float]:
    base = _group_losses(trainer)
    feats: dict[str, float] = {}
    n_eval = 1
    for kind in PERTURBATIONS:
        for dose in doses:
            for sign in (1.0, -1.0):
                with _perturbed(trainer, kind, sign * dose):
                    pert = _group_losses(trainer)
                n_eval += 1
                for g in ("res", "bc", "ic"):
                    key = f"fp_{kind}_{dose:g}_{'p' if sign > 0 else 'm'}_{g}"
                    if g in base:
                        feats[key] = math.log10(max(pert[g], 1e-30)) - math.log10(max(base[g],
                                                                                        1e-30))
                    else:
                        feats[key] = float("nan")
    # One grouped-loss evaluation charges the calibrated residual-point coefficient, the same
    # number projections, probes and adaptive sampling use (diagnostics.residual_cost_ratio).
    ratio = float(trainer.cfg["residual_cost_ratio"])
    return feats, ratio * n_eval * trainer.flops_ratio
