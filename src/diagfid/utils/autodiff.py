from __future__ import annotations

from collections.abc import Callable, Iterable

import torch


def partials(
    fn: Callable[[torch.Tensor], torch.Tensor],
    X: torch.Tensor,
    names: tuple[str, ...],
    need: Iterable[str],
    create_graph: bool = True,
) -> dict[str, torch.Tensor]:
    """Value and requested partial derivatives of a scalar field ``fn`` at points ``X``.

    Keys follow ``u``, ``u_<n>`` (first derivative w.r.t. coordinate ``n``) and ``u_<n><n>``
    (pure second derivative). Only pure second derivatives are supported because every
    operator in this project is built from them.
    """
    need = set(need) | {"u"}
    with torch.enable_grad():
        X = X.detach().requires_grad_(True)
        u = fn(X).reshape(-1)
        out = {"u": u}
        first = {k[2:] for k in need if k.startswith("u_") and len(k) == 3}
        second = {k[2] for k in need if k.startswith("u_") and len(k) == 4}
        dims = first | second
        if dims:
            g = _grad(u, X, create_graph=True)
            for nm in dims:
                out[f"u_{nm}"] = g[:, names.index(nm)]
            for nm in second:
                gi = out[f"u_{nm}"]
                out[f"u_{nm}{nm}"] = _grad(gi, X, create_graph=create_graph)[:, names.index(nm)]
        if not create_graph:
            out = {k: v.detach() for k, v in out.items()}
    return out


def _grad(y: torch.Tensor, X: torch.Tensor, create_graph: bool) -> torch.Tensor:
    if not y.requires_grad:
        return torch.zeros_like(X)
    (g,) = torch.autograd.grad(
        y, X, torch.ones_like(y), create_graph=create_graph, retain_graph=True, allow_unused=True
    )
    return torch.zeros_like(X) if g is None else g
