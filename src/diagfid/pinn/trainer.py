"""PINN executor with deterministic cost accounting, checkpoints and full-state snapshots.

Budgets are measured in cost units (CU): one CU is one gradient evaluation of the training loss
on the standard batch with the base network. Extra work (per-term gradients for loss balancing,
residual evaluations for adaptive sampling, L-BFGS line-search evaluations, a larger network
after REPRESENT) is charged in the same unit, so equal CU budgets are comparable across actions
and do not depend on machine load. Wall-clock time is recorded alongside.

``schedule`` lists pipeline events at absolute CU (e.g. the first-order -> quasi-Newton switch of
a competitive pipeline). Events are keyed to consumed CU, never to the total budget, so a run
truncated at any checkpoint still equals a shorter run.

``train`` never keeps a step whose cost would finish above the requested budget. A quasi-Newton
step does not know its line-search count in advance; if that step lands past the budget it is
rolled back. Checkpoints therefore always observe a state whose consumed CU is inside the budget.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable

import torch

from diagfid.pdes.base import PDEProblem
from diagfid.pinn.causal import CausalWeights
from diagfid.pinn.models import build_model
from diagfid.pinn.optim import build_optimizer, scheduled_lr
from diagfid.pinn.sampling import build_sampler
from diagfid.pinn.weighting import build_weighting
from diagfid.utils.io import deep_update
from diagfid.utils.seeding import derive_seed, torch_generator


class BudgetShortfall(Exception):
    """Raised before a loss or gradient evaluation the remaining CU cannot pay for."""


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)

DEFAULT_TRAIN_CFG: dict = {
    "dtype": "float64",
    "device": "cpu",
    "model": {
        "arch": "mlp",
        "width": 64,
        "depth": 4,
        "activation": "tanh",
        "fourier": {"n_features": 32, "sigma": 1.0},
        "periodic_harmonics": 1,
    },
    "optimizer": {"name": "adam", "lr": 1e-3, "decay_rate": 0.9, "decay_steps": 2000},
    "weighting": {"scheme": "gradnorm", "every": 500, "alpha": 0.9},
    "sampler": {"scheme": "uniform", "every": 100},
    "batch": {"interior": 4096, "boundary": 512, "initial": 512, "periodic": 256},
    "resample_bc_every": 100,
    "residual_cost_ratio": 0.5,
    "log_every": 50,
    "schedule": [],
}


class Trainer:
    def __init__(self, problem: PDEProblem, cfg: dict, seed: int):
        self.problem = problem
        self.cfg = deep_update(DEFAULT_TRAIN_CFG, cfg or {})
        self.seed = int(seed)
        self.dtype = getattr(torch, self.cfg["dtype"])
        self.device = self.cfg["device"]
        self.gen = torch_generator(derive_seed(seed, "train"))
        self.model = build_model(problem.domain, self.cfg["model"], derive_seed(seed, "init"),
                                 dtype=self.dtype)
        self.model.to(dtype=self.dtype, device=self.device)
        self.flops_base = self.model.flops()
        self.opt_cfg = dict(self.cfg["optimizer"])
        self.opt_start_step = 0
        self.optimizer = build_optimizer(self._param_groups(), self.opt_cfg)
        self.w_cfg = dict(self.cfg["weighting"])
        self.weighting = build_weighting(self.loss_term_names(), self.w_cfg)
        self.s_cfg = dict(self.cfg["sampler"])
        b = self.cfg["batch"]
        self.sampler = build_sampler(problem, b["interior"], self.s_cfg, self.gen, self.dtype,
                                     self.device)
        self.causal: CausalWeights | None = None
        self.causal_cfg: dict | None = None
        self.frozen_points = False
        self._resample_boundary()
        self.step_count = 0
        self.cu = 0.0
        self.wall = 0.0
        self.history: list[dict] = []
        self.actions: list[str] = []
        self.last_terms: dict[str, float] = {}
        self.schedule = sorted(self.cfg["schedule"], key=lambda e: e["at_cu"])
        self.schedule_done = 0

    # ------------------------------------------------------------------ helpers
    def loss_term_names(self) -> list[str]:
        pb = self.problem
        names = ["res"]
        if pb.dirichlet_dims:
            names.append("bc")
        if pb.periodic_dims and not self.model.exact_periodic:
            names.append("per")
        if pb.time_order >= 1:
            names.append("ic")
        if pb.time_order == 2:
            names.append("ict")
        return names

    def _param_groups(self) -> list[dict]:
        base = [p for n, p in self.model.named_parameters() if not n.startswith("branches.")]
        groups = [{"params": base}]
        for b in self.model.branches:
            groups.append({"params": list(b.parameters())})
        if self.opt_cfg.get("name") == "lbfgs":
            return [{"params": [p for g in groups for p in g["params"]]}]
        return groups

    @property
    def flops_ratio(self) -> float:
        return self.model.flops() / self.flops_base

    def _resample_boundary(self) -> None:
        b, pb, g = self.cfg["batch"], self.problem, self.gen
        self.Xb = pb.sample_boundary(b["boundary"], g, self.dtype, self.device)
        self.Xp = pb.sample_periodic(b["periodic"], g, self.dtype, self.device)
        self.X0 = pb.sample_initial(b["initial"], g, self.dtype, self.device)

    def batch(self) -> dict:
        return {"interior": self.sampler.X, "boundary": self.Xb, "periodic": self.Xp,
                "initial": self.X0}

    def losses(self, batch: dict | None = None) -> dict[str, torch.Tensor]:
        batch = batch or self.batch()
        terms, r = self.problem.loss_terms(self.model, batch, self.model.exact_periodic)
        if self.causal is not None:
            terms["res"] = self.causal.loss(r, batch["interior"])
        return terms

    def total_loss(self, terms: dict[str, torch.Tensor]) -> torch.Tensor:
        return sum(self.weighting.weights[t] * terms[t] for t in terms)

    def grad_stats(self, batch: dict | None = None, keep_vectors: bool = False) -> dict:
        terms = self.losses(batch)
        params = [p for p in self.model.parameters() if p.requires_grad]
        out = {}
        for t, L in terms.items():
            gs = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
            flat = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                              for g, p in zip(gs, params)])
            out[t] = {"norm": float(flat.norm()), "max": float(flat.abs().max()),
                      "mean": float(flat.abs().mean()), "loss": float(L.detach())}
            if keep_vectors:
                out[t]["vec"] = flat.detach()
        return out

    def residual_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda X: self.problem.residual(self.model, X, create_graph=False)

    # ----------------------------------------------------------------- training
    def _apply_schedule(self) -> None:
        while (self.schedule_done < len(self.schedule)
               and self.cu >= self.schedule[self.schedule_done]["at_cu"] - 1e-9):
            ev = self.schedule[self.schedule_done]
            if "optimizer" in ev and ev["optimizer"].get("name") != self.opt_cfg.get("name"):
                self.switch_optimizer(ev["optimizer"])
            self.schedule_done += 1

    def _can_pay(self, cost: float, ceiling: float | None) -> bool:
        return ceiling is None or self.cu + cost <= ceiling + 1e-9

    def step(self, ceiling: float | None = None) -> None:
        """One optimizer step. Each loss or gradient evaluation is charged when it runs.

        ``ceiling`` is an absolute CU limit. A closure that would pass it raises
        ``BudgetShortfall`` before the evaluation, so the compute does not happen.
        Evaluations that already ran stay on ``cu`` and ``wall`` even if the caller
        then restores the model.
        """
        t0 = time.perf_counter()
        try:
            self._apply_schedule()
            s = self.step_count
            every = self.cfg["resample_bc_every"]
            if not self.frozen_points and every and s > 0 and s % every == 0:
                self._resample_boundary()
            if not self.frozen_points:
                pts = self.sampler.residual_points(s)
                sample_cost = (pts / self.cfg["batch"]["interior"]
                               * self.cfg["residual_cost_ratio"] * self.flops_ratio)
                if not self._can_pay(sample_cost, ceiling):
                    raise BudgetShortfall()
                spent = self.sampler.update(s, self.residual_fn())
                if spent != pts:
                    raise RuntimeError(f"sampler spent {spent} points, predicted {pts}")
                self.cu += sample_cost
            grads = None
            if self.weighting.due(s):
                grad_cost = len(self.loss_term_names()) * self.flops_ratio
                if not self._can_pay(grad_cost, ceiling):
                    raise BudgetShortfall()
                grads = self.grad_stats()
                self.cu += grad_cost
            lr = scheduled_lr(self.opt_cfg, s - self.opt_start_step)
            if lr is not None:
                for g in self.optimizer.param_groups:
                    g["lr"] = lr
            terms_out: dict[str, float] = {}
            closure_cost = self.flops_ratio

            def closure():
                nonlocal terms_out
                if not self._can_pay(closure_cost, ceiling):
                    raise BudgetShortfall()
                self.optimizer.zero_grad(set_to_none=True)
                terms = self.losses()
                loss = self.total_loss(terms)
                loss.backward()
                terms_out = {k: float(v.detach()) for k, v in terms.items()}
                self.cu += closure_cost
                return loss

            if isinstance(self.optimizer, torch.optim.LBFGS):
                self.optimizer.step(closure)
            else:
                closure()
                self.optimizer.step()
            self.weighting.update(s, terms_out, grads, self.gen)
            self.last_terms = terms_out
            self.step_count += 1
            self.wall += time.perf_counter() - t0
            t0 = time.perf_counter()
            if s % self.cfg["log_every"] == 0:
                self.history.append({
                    "step": s, "cu": self.cu, "wall": self.wall, "terms": terms_out,
                    "loss": sum(self.weighting.weights[t] * v for t, v in terms_out.items()),
                    "weights": dict(self.weighting.weights), "lr": lr,
                })
        finally:
            self.wall += time.perf_counter() - t0

    def _optimizer_name_for_next_step(self) -> str:
        """Optimizer ``step`` will run under, including a schedule event due at the current CU."""
        name = self.opt_cfg.get("name")
        i = self.schedule_done
        while i < len(self.schedule) and self.cu >= self.schedule[i]["at_cu"] - 1e-9:
            ev = self.schedule[i]
            if "optimizer" in ev:
                name = ev["optimizer"].get("name", name)
            i += 1
        return name

    def _predict_step_cost(self) -> float | None:
        """CU the next Adam-like step will add, or None when a line search makes it unknowable."""
        if self._optimizer_name_for_next_step() == "lbfgs":
            return None
        cost = 1.0  # the parameter update itself
        if not self.frozen_points:
            pts = self.sampler.residual_points(self.step_count)
            cost += pts / self.cfg["batch"]["interior"] * self.cfg["residual_cost_ratio"]
        if self.weighting.due(self.step_count):
            cost += len(self.loss_term_names())
        return cost * self.flops_ratio

    def _restore(self, snap: dict) -> None:
        fresh = type(self).from_snapshot(self.problem, snap, self.device)
        self.__dict__.clear()
        self.__dict__.update(fresh.__dict__)

    def train(self, budget_cu: float, checkpoints: list[float] | None = None,
              on_checkpoint: Callable[[Trainer, float], None] | None = None) -> None:
        """Train until another full step would exceed ``budget_cu`` more cost units.

        Adam-like steps have a known cost and are not started when they do not fit.
        A quasi-Newton step checks the balance before every loss closure. Closures that
        already ran stay on the CU and wall-clock ledgers if the model is restored; the
        two are not the same record. ``on_checkpoint`` receives the CU consumed since this
        call, which is the state's real spend rather than the nominal request.
        """
        start = self.cu
        ceiling = start + budget_cu
        pending = sorted(c for c in (checkpoints or []) if 0 <= c <= budget_cu + 1e-9)
        while self.cu - start < budget_cu - 1e-9:
            predicted = self._predict_step_cost()
            if predicted is not None and self.cu + predicted > ceiling + 1e-9:
                break
            snap = self.snapshot() if predicted is None else None
            before = self.cu
            try:
                self.step(None if predicted is not None else ceiling)
            except BudgetShortfall:
                spent_cu, spent_wall = self.cu, self.wall
                if snap is None:
                    raise RuntimeError("a step with a known cost stopped mid-evaluation") from None
                self._restore(snap)
                self.cu, self.wall = spent_cu, spent_wall
                break
            spent = self.cu - before
            if predicted is not None and abs(spent - predicted) > 1e-6:
                raise RuntimeError(f"predicted step cost {predicted}, measured {spent}")
            if self.cu > ceiling + 1e-6:
                raise RuntimeError(f"consumed {self.cu - start} CU, budget was {budget_cu}")
            consumed = self.cu - start
            while pending and consumed >= pending[0] - 1e-9:
                if on_checkpoint:
                    on_checkpoint(self, consumed)
                pending.pop(0)

    # ------------------------------------------------------------ modifications
    def set_weighting(self, cfg: dict) -> None:
        self.w_cfg = dict(cfg)
        self.weighting = build_weighting(self.loss_term_names(), self.w_cfg,
                                         weights=self.weighting.weights)

    def set_sampler(self, cfg: dict) -> None:
        self.s_cfg = dict(cfg)
        self.sampler = build_sampler(self.problem, self.cfg["batch"]["interior"], self.s_cfg,
                                     self.gen, self.dtype, self.device, X=self.sampler.X)

    def set_optimizer(self, cfg: dict) -> None:
        self.opt_cfg = dict(cfg)
        self.opt_start_step = self.step_count
        self.optimizer = build_optimizer(self._param_groups(), self.opt_cfg)

    def freeze_points(self) -> None:
        self.frozen_points = True
        self.set_sampler({"scheme": "fixed"})

    def switch_optimizer(self, cfg: dict) -> None:
        """Switch optimizer; a quasi-Newton phase needs a fixed objective, so points, loss
        weights and causal weights are frozen at the switch."""
        self.set_optimizer(cfg)
        if cfg.get("name") == "lbfgs":
            self.freeze_points()
            self.weighting.frozen = True
            if self.causal is not None:
                self.causal.frozen = True

    def set_causal(self, cfg: dict) -> None:
        ti = self.problem.domain.time_index
        if ti is None:
            raise ValueError("causal weighting needs a time-dependent problem")
        d = self.problem.domain
        self.causal_cfg = dict(cfg)
        self.causal = CausalWeights(cfg.get("n_chunks", 16), cfg.get("epsilon", 1.0), ti,
                                    d.lo[ti], d.hi[ti])
        self.causal.frozen = self.opt_cfg.get("name") == "lbfgs"

    def add_branch(self, spec: dict) -> None:
        new = self.model.add_branch(spec)
        if isinstance(self.optimizer, torch.optim.LBFGS):
            self.optimizer = build_optimizer(self._param_groups(), self.opt_cfg)
        else:
            self.optimizer.add_param_group({"params": new})

    # ---------------------------------------------------------------- snapshots
    def snapshot(self) -> dict:
        return {
            "family": self.problem.family,
            "params": copy.deepcopy(self.problem.params),
            "seed": self.seed,
            "cfg": copy.deepcopy(self.cfg),
            "branch_specs": copy.deepcopy(self.model.branch_specs),
            "model_state": {k: v.detach().cpu().clone()
                            for k, v in self.model.state_dict().items()},
            "opt_cfg": dict(self.opt_cfg),
            "opt_start_step": self.opt_start_step,
            "optimizer_state": _to_cpu(self.optimizer.state_dict()),
            "w_cfg": dict(self.w_cfg),
            "weighting_state": copy.deepcopy(self.weighting.state_dict()),
            "s_cfg": dict(self.s_cfg),
            "sampler_state": copy.deepcopy(self.sampler.state_dict()),
            "bc_points": copy.deepcopy({
                "Xb": None if self.Xb is None else self.Xb.cpu(),
                "Xp": [(d, a.cpu(), b.cpu()) for d, a, b in self.Xp],
                "X0": None if self.X0 is None else self.X0.cpu(),
            }),
            "causal_cfg": copy.deepcopy(self.causal_cfg),
            "causal_state": (None if self.causal is None
                             else copy.deepcopy(self.causal.state_dict())),
            "frozen_points": self.frozen_points,
            "schedule_done": self.schedule_done,
            "step": self.step_count,
            "cu": self.cu,
            "wall": self.wall,
            "history": copy.deepcopy(self.history),
            "actions": list(self.actions),
            "flops_base": self.flops_base,
            "gen_state": self.gen.get_state(),
        }

    @classmethod
    def from_snapshot(cls, problem: PDEProblem, snap: dict, device: str | None = None) -> Trainer:
        # load_state_dict keeps tensors that already match dtype/device, so without a copy the
        # restored optimizer would update the snapshot in place and corrupt later restores
        snap = copy.deepcopy(snap)
        cfg = snap["cfg"]
        if device is not None:
            cfg["device"] = device
        tr = cls.__new__(cls)
        tr.problem, tr.cfg, tr.seed = problem, cfg, snap["seed"]
        tr.dtype, tr.device = getattr(torch, cfg["dtype"]), cfg["device"]
        tr.gen = torch.Generator()
        tr.gen.set_state(snap["gen_state"])
        tr.model = build_model(problem.domain, cfg["model"], derive_seed(tr.seed, "init"),
                               snap["branch_specs"], dtype=tr.dtype)
        tr.model.to(dtype=tr.dtype, device=tr.device)
        tr.model.load_state_dict(snap["model_state"])
        tr.flops_base = snap["flops_base"]
        tr.opt_cfg, tr.opt_start_step = dict(snap["opt_cfg"]), snap["opt_start_step"]
        tr.optimizer = build_optimizer(tr._param_groups(), tr.opt_cfg)
        tr.optimizer.load_state_dict(snap["optimizer_state"])
        tr.w_cfg = dict(snap["w_cfg"])
        tr.weighting = build_weighting(tr.loss_term_names(), tr.w_cfg)
        tr.weighting.load_state_dict(snap["weighting_state"])
        tr.s_cfg = dict(snap["s_cfg"])
        st = snap["sampler_state"]
        tr.sampler = build_sampler(problem, cfg["batch"]["interior"], tr.s_cfg, tr.gen, tr.dtype,
                                   tr.device, X=st["X"])
        bp = snap["bc_points"]
        dev = tr.device
        tr.Xb = None if bp["Xb"] is None else bp["Xb"].to(dtype=tr.dtype, device=dev)
        tr.Xp = [(d, a.to(dtype=tr.dtype, device=dev), b.to(dtype=tr.dtype, device=dev))
                 for d, a, b in bp["Xp"]]
        tr.X0 = None if bp["X0"] is None else bp["X0"].to(dtype=tr.dtype, device=dev)
        tr.causal, tr.causal_cfg = None, None
        if snap["causal_cfg"]:
            tr.set_causal(snap["causal_cfg"])
            if snap.get("causal_state"):
                tr.causal.load_state_dict(snap["causal_state"])
        tr.frozen_points = snap["frozen_points"]
        tr.schedule = sorted(cfg.get("schedule", []), key=lambda e: e["at_cu"])
        tr.schedule_done = snap.get("schedule_done", 0)
        tr.step_count, tr.cu, tr.wall = snap["step"], snap["cu"], snap["wall"]
        tr.history = copy.deepcopy(snap["history"])
        tr.actions = list(snap["actions"])
        tr.last_terms = {}
        return tr
