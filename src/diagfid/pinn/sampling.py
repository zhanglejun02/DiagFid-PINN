"""Interior collocation samplers: uniform, R3 (Daw et al. 2023) and RAD (Wu et al. 2023)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from diagfid.pdes.base import PDEProblem

ResidualFn = Callable[[torch.Tensor], torch.Tensor]


class Sampler:
    scheme = "uniform"

    def __init__(self, problem: PDEProblem, n: int, cfg: dict, gen, dtype, device, X=None):
        self.problem, self.n, self.gen = problem, int(n), gen
        self.dtype, self.device = dtype, device
        self.every = int(cfg.get("every", cfg.get("resample_every", 0)))
        if X is None:
            self.X = problem.sample_interior(self.n, gen, dtype, device)
        else:
            self.X = X.to(dtype=dtype, device=device)

    def residual_points(self, step: int) -> int:
        """Residual evaluations ``update`` will spend at this step, without touching the points."""
        return 0

    def update(self, step: int, residual: ResidualFn) -> int:
        """Possibly refresh the points; returns the number of residual evaluations spent."""
        if self.every and step > 0 and step % self.every == 0:
            self.X = self.problem.sample_interior(self.n, self.gen, self.dtype, self.device)
        return self.residual_points(step)

    def state_dict(self) -> dict:
        return {"scheme": self.scheme, "X": self.X.detach().cpu(), "every": self.every}

    def load_state_dict(self, state: dict) -> None:
        self.X = state["X"].to(dtype=self.dtype, device=self.device)


class FixedSampler(Sampler):
    scheme = "fixed"

    def update(self, step, residual):
        return 0


class R3Sampler(Sampler):
    """Retain points whose |r| exceeds the mean, resample the rest uniformly."""

    scheme = "r3"

    def residual_points(self, step: int) -> int:
        if not (self.every and step > 0 and step % self.every == 0):
            return 0
        return self.n

    def update(self, step, residual):
        if self.residual_points(step) == 0:
            return 0
        r = residual(self.X).detach().abs()
        keep = self.X[r > r.mean()]
        fresh = self.problem.sample_interior(self.n - keep.shape[0], self.gen, self.dtype,
                                             self.device)
        self.X = torch.cat([keep, fresh])
        return self.n


class RADSampler(Sampler):
    """Resample N of a 4N candidate pool with probability proportional to |r|^k/mean + c."""

    scheme = "rad"

    def __init__(self, problem, n, cfg, gen, dtype, device, X=None):
        super().__init__(problem, n, cfg, gen, dtype, device, X=X)
        self.k, self.c = float(cfg.get("k", 1.0)), float(cfg.get("c", 1.0))
        self.pool = int(cfg.get("pool_factor", 4))

    def residual_points(self, step: int) -> int:
        if not (self.every and step > 0 and step % self.every == 0):
            return 0
        return self.pool * self.n

    def update(self, step, residual):
        n = self.residual_points(step)
        if n == 0:
            return 0
        cand = self.problem.sample_interior(n, self.gen, self.dtype, self.device)
        r = residual(cand).detach().abs() ** self.k
        p = r / r.mean() + self.c
        idx = torch.multinomial((p / p.sum()).cpu(), self.n, replacement=False, generator=self.gen)
        self.X = cand[idx.to(cand.device)]
        return n


SAMPLERS = {c.scheme: c for c in (Sampler, FixedSampler, R3Sampler, RADSampler)}


def build_sampler(problem, n, cfg, gen, dtype, device, X=None) -> Sampler:
    return SAMPLERS[cfg.get("scheme", "uniform")](problem, n, cfg, gen, dtype, device, X=X)
