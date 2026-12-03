"""Loss-balancing schemes (names follow PINNpipe's loss_balancing module)."""

from __future__ import annotations

import math

import torch


class LossWeighting:
    scheme = "fixed"
    needs_grads = False

    def __init__(self, terms: list[str], cfg: dict):
        self.terms = list(terms)
        init = cfg.get("init", {})
        self.weights = {t: float(init.get(t, 1.0)) for t in self.terms}
        self.every = int(cfg.get("every", 100))
        self.frozen = False

    def due(self, step: int) -> bool:
        return self.needs_grads and not self.frozen and step % self.every == 0

    def update(self, step: int, losses: dict[str, float], grads: dict | None, gen) -> None:
        pass

    def state_dict(self) -> dict:
        return {"scheme": self.scheme, "weights": dict(self.weights), "frozen": self.frozen}

    def load_state_dict(self, state: dict) -> None:
        self.weights.update(state["weights"])
        self.frozen = state.get("frozen", False)


class GradNormWeighting(LossWeighting):
    """lambda_i <- a lambda_i + (1-a) sum_j ||g_j|| / ||g_i||  (Wang et al., expert's guide)."""

    scheme = "gradnorm"
    needs_grads = True

    def __init__(self, terms, cfg):
        super().__init__(terms, cfg)
        self.alpha = float(cfg.get("alpha", 0.9))

    def update(self, step, losses, grads, gen):
        if grads is None:
            return
        total = sum(g["norm"] for g in grads.values())
        for t, g in grads.items():
            target = total / max(g["norm"], 1e-30)
            self.weights[t] = self.alpha * self.weights[t] + (1 - self.alpha) * target


class LRAWeighting(LossWeighting):
    """Learning-rate annealing: lambda_i = max|grad L_res| / mean|grad L_i| (Wang et al. 2021)."""

    scheme = "lra"
    needs_grads = True

    def __init__(self, terms, cfg):
        super().__init__(terms, cfg)
        self.alpha = float(cfg.get("alpha", 0.9))

    def update(self, step, losses, grads, gen):
        if grads is None or "res" not in grads:
            return
        gmax = grads["res"]["max"]
        for t, g in grads.items():
            if t == "res":
                continue
            target = gmax / max(g["mean"], 1e-30)
            self.weights[t] = self.alpha * self.weights[t] + (1 - self.alpha) * target


class ReLoBRaLoWeighting(LossWeighting):
    """Relative loss balancing with random lookback (Bischof & Kraus 2022); no extra gradients."""

    scheme = "relobralo"

    def __init__(self, terms, cfg):
        super().__init__(terms, cfg)
        self.alpha = float(cfg.get("alpha", 0.999))
        self.temperature = float(cfg.get("temperature", 0.1))
        self.rho_mean = float(cfg.get("rho", 0.9999))
        self.first: dict[str, float] | None = None
        self.prev: dict[str, float] | None = None

    def _balance(self, cur, ref):
        z = [cur[t] / (self.temperature * ref[t] + 1e-30) for t in self.terms]
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e)
        return {t: len(self.terms) * ei / s for t, ei in zip(self.terms, e)}

    def update(self, step, losses, grads, gen):
        if self.frozen:
            return
        cur = {t: float(losses[t]) for t in self.terms}
        if self.first is None:
            self.first, self.prev = dict(cur), dict(cur)
            return
        rho = float(torch.rand(1, generator=gen) < self.rho_mean)
        bal0, balp = self._balance(cur, self.first), self._balance(cur, self.prev)
        for t in self.terms:
            hist = rho * self.weights[t] + (1 - rho) * bal0[t]
            self.weights[t] = self.alpha * hist + (1 - self.alpha) * balp[t]
        self.prev = cur

    def state_dict(self):
        return {**super().state_dict(), "first": self.first, "prev": self.prev}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.first, self.prev = state.get("first"), state.get("prev")


SCHEMES = {
    c.scheme: c for c in (LossWeighting, GradNormWeighting, LRAWeighting, ReLoBRaLoWeighting)
}


def build_weighting(terms: list[str], cfg: dict, weights: dict | None = None) -> LossWeighting:
    scheme = cfg.get("scheme", "fixed")
    w = SCHEMES[scheme](terms, cfg)
    if weights:
        w.weights.update({t: v for t, v in weights.items() if t in w.weights})
    return w
