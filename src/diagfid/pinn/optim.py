from __future__ import annotations

import torch


def soap_available() -> bool:
    try:
        from pytorch_optimizer import SOAP  # noqa: F401
    except ImportError:
        return False
    return True


def build_optimizer(params, cfg: dict) -> torch.optim.Optimizer:
    name = cfg.get("name", "adam")
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.get("lr", 1e-3), betas=tuple(cfg.get("betas",
                                                                                     (0.9, 0.999))))
    if name == "soap":
        from pytorch_optimizer import SOAP

        return SOAP(params, lr=cfg.get("lr", 3e-3), betas=tuple(cfg.get("betas", (0.95, 0.95))),
                    weight_decay=cfg.get("weight_decay", 0.0),
                    precondition_frequency=cfg.get("precondition_frequency", 10))
    if name == "lbfgs":
        return torch.optim.LBFGS(
            params,
            lr=cfg.get("lr", 1.0),
            max_iter=cfg.get("max_iter", 1),
            history_size=cfg.get("history_size", 50),
            line_search_fn="strong_wolfe",
            tolerance_grad=cfg.get("tolerance_grad", 1e-12),
            tolerance_change=cfg.get("tolerance_change", 1e-15),
        )
    raise ValueError(f"unknown optimizer {name!r}")


def scheduled_lr(cfg: dict, step: int) -> float | None:
    """Exponential decay per step. It depends only on the step count, never on the total budget,
    so a long continuation truncated at any checkpoint equals a shorter run."""
    if cfg.get("name", "adam") == "lbfgs":
        return None
    lr0 = cfg.get("lr", 1e-3)
    rate, every = cfg.get("decay_rate", 1.0), cfg.get("decay_steps", 1000)
    return lr0 * rate ** (step / every)
