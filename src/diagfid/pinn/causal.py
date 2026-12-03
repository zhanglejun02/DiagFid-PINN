"""Causal residual weighting (Wang, Sankaran & Perdikaris 2022)."""

from __future__ import annotations

import torch


class CausalWeights:
    def __init__(self, n_chunks: int, epsilon: float, t_index: int, t_lo: float, t_hi: float):
        self.M, self.eps = int(n_chunks), float(epsilon)
        self.ti, self.t_lo, self.t_hi = t_index, float(t_lo), float(t_hi)
        self.last_min_weight = 1.0

    def loss(self, r: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        tau = (X[:, self.ti] - self.t_lo) / (self.t_hi - self.t_lo)
        chunk = torch.clamp((tau * self.M).long(), 0, self.M - 1)
        sq = r**2
        sums = torch.zeros(self.M, dtype=r.dtype, device=r.device).index_add(0, chunk, sq)
        counts = torch.zeros(self.M, dtype=r.dtype, device=r.device).index_add(
            0, chunk, torch.ones_like(sq))
        L = sums / counts.clamp(min=1.0)
        cum = torch.cat([torch.zeros(1, dtype=r.dtype, device=r.device), torch.cumsum(L, 0)[:-1]])
        w = torch.exp(-self.eps * cum).detach()
        self.last_min_weight = float(w.min())
        return (w * L).mean()

    def state_dict(self) -> dict:
        return {"n_chunks": self.M, "epsilon": self.eps}
