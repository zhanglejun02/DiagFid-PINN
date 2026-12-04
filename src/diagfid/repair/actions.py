"""Fixed repair library. Every action starts from the same warm-up snapshot."""

from __future__ import annotations

from diagfid import ACTIONS
from diagfid.pinn.trainer import Trainer
from diagfid.utils.io import deep_update

DEFAULT_ACTION_CFG: dict = {
    "BALANCE": {"weighting": {"scheme": "relobralo"}},
    "SAMPLE": {"sampler": {"scheme": "r3", "every": 100}},
    "OPT": {"optimizer": {"name": "lbfgs", "history_size": 50, "max_iter": 5}},
    "CAUSAL": {"causal": {"n_chunks": 16, "epsilon": 1.0}},
    "REPRESENT": {"branch": {"n_features": 64, "sigma": 4.0, "width": 64, "depth": 2}},
}


def action_config(overrides: dict | None = None) -> dict:
    return deep_update(DEFAULT_ACTION_CFG, overrides or {})


def legal_actions(trainer: Trainer, cfg: dict | None = None) -> list[str]:
    cfg = action_config(cfg)
    out = ["KEEP"]
    # a quasi-Newton phase has frozen points and loss weights; re-opening them breaks its objective
    if (len(trainer.loss_term_names()) >= 2 and not trainer.weighting.frozen
            and trainer.w_cfg.get("scheme") != cfg["BALANCE"]["weighting"]["scheme"]):
        out.append("BALANCE")
    if not trainer.frozen_points and trainer.s_cfg.get("scheme") != cfg["SAMPLE"]["sampler"][
            "scheme"]:
        out.append("SAMPLE")
    if trainer.opt_cfg.get("name") != cfg["OPT"]["optimizer"]["name"]:
        out.append("OPT")
    if trainer.problem.time_dependent and trainer.causal is None:
        out.append("CAUSAL")
    if not trainer.model.branches:
        out.append("REPRESENT")
    return [a for a in ACTIONS if a in out]


def apply_action(trainer: Trainer, action: str, cfg: dict | None = None,
                 continuation_seed: int | None = None) -> None:
    """Modify the trainer in place. Reseeding with a shared continuation seed gives every action
    the same random stream after the decision point (common random numbers)."""
    cfg = action_config(cfg)
    if action not in legal_actions(trainer, cfg):
        raise ValueError(f"action {action} is not legal for this run")
    if continuation_seed is not None:
        trainer.gen.manual_seed(continuation_seed)
    if action == "BALANCE":
        trainer.set_weighting(cfg["BALANCE"]["weighting"])
    elif action == "SAMPLE":
        trainer.set_sampler(cfg["SAMPLE"]["sampler"])
    elif action == "OPT":
        trainer.switch_optimizer(cfg["OPT"]["optimizer"])
    elif action == "CAUSAL":
        trainer.set_causal(cfg["CAUSAL"]["causal"])
    elif action == "REPRESENT":
        trainer.add_branch(cfg["REPRESENT"]["branch"])
    trainer.actions.append(action)
