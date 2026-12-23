from __future__ import annotations

import math

import torch
from torch import nn

from diagfid.pdes.base import Domain

ACTIVATIONS = {"tanh": nn.Tanh, "sin": None, "gelu": nn.GELU, "silu": nn.SiLU}


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


def _act(name: str) -> nn.Module:
    if name == "sin":
        return Sine()
    return ACTIVATIONS[name]()


class InputMap(nn.Module):
    """Maps physical points to [-1, 1]; periodic coordinates become (cos, sin) harmonics so the
    network is exactly periodic in them."""

    def __init__(self, domain: Domain, periodic_harmonics: int = 1,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        self.register_buffer("lo", torch.tensor(domain.lo, dtype=dtype))
        self.register_buffer("len", torch.tensor(domain.lengths, dtype=dtype))
        self.periodic = [i for i in domain.spatial_indices if domain.periodic[i]]
        self.harmonics = periodic_harmonics if self.periodic else 0
        self.plain = [i for i in range(domain.dim) if i not in self.periodic or not self.harmonics]
        self.out_dim = len(self.plain) + 2 * self.harmonics * len(self.periodic)

    @property
    def exact_periodic(self) -> bool:
        return bool(self.periodic) and self.harmonics > 0

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        xi = (X - self.lo.to(X.dtype)) / self.len.to(X.dtype)
        parts = [2.0 * xi[:, self.plain] - 1.0]
        if self.harmonics:
            for i in self.periodic:
                for m in range(1, self.harmonics + 1):
                    ang = 2.0 * math.pi * m * xi[:, i : i + 1]
                    parts += [torch.cos(ang), torch.sin(ang)]
        return torch.cat(parts, dim=1)


class FourierFeatures(nn.Module):
    def __init__(self, in_dim: int, n_features: int, sigma: float, seed: int,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(in_dim, n_features, generator=g, dtype=dtype) * sigma)
        self.out_dim = 2 * n_features

    def forward(self, h):
        proj = 2.0 * math.pi * h @ self.B.to(h.dtype)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=1)


def _linear(i: int, o: int, gen: torch.Generator, zero: bool = False,
            dtype: torch.dtype = torch.float64) -> nn.Linear:
    layer = nn.Linear(i, o, dtype=dtype)
    with torch.no_grad():
        if zero:
            layer.weight.zero_()
        else:
            std = math.sqrt(2.0 / (i + o))
            layer.weight.copy_(torch.randn(o, i, generator=gen, dtype=dtype) * std)
        layer.bias.zero_()
    return layer


class MLP(nn.Module):
    def __init__(self, in_dim, width, depth, activation, gen, zero_last=False,
                 dtype: torch.dtype = torch.float64, out_dim=1):
        super().__init__()
        dims = [in_dim] + [width] * depth
        self.hidden = nn.ModuleList(
            _linear(a, b, gen, dtype=dtype) for a, b in zip(dims[:-1], dims[1:])
        )
        self.act = _act(activation)
        self.out = _linear(dims[-1], out_dim, gen, zero=zero_last, dtype=dtype)

    def forward(self, h):
        for layer in self.hidden:
            h = self.act(layer(h))
        return self.out(h)

    def flops(self) -> int:
        return sum(l.in_features * l.out_features for l in [*self.hidden, self.out])


class ModifiedMLP(nn.Module):
    """Gated MLP of Wang, Teng & Perdikaris (2021), used by PINNpipe/jaxpi."""

    def __init__(self, in_dim, width, depth, activation, gen, zero_last=False,
                 dtype: torch.dtype = torch.float64, out_dim=1):
        super().__init__()
        self.U = _linear(in_dim, width, gen, dtype=dtype)
        self.V = _linear(in_dim, width, gen, dtype=dtype)
        dims = [in_dim] + [width] * depth
        self.hidden = nn.ModuleList(
            _linear(a, b, gen, dtype=dtype) for a, b in zip(dims[:-1], dims[1:])
        )
        self.act = _act(activation)
        self.out = _linear(width, out_dim, gen, zero=zero_last, dtype=dtype)

    def forward(self, h):
        U, V = self.act(self.U(h)), self.act(self.V(h))
        for layer in self.hidden:
            Z = self.act(layer(h))
            h = (1 - Z) * U + Z * V
        return self.out(h)

    def flops(self) -> int:
        layers = [self.U, self.V, *self.hidden, self.out]
        return sum(l.in_features * l.out_features for l in layers)


ARCHS = {"mlp": MLP, "modified_mlp": ModifiedMLP}


class Branch(nn.Module):
    """Zero-initialised additive correction with its own Fourier embedding (REPRESENT)."""

    def __init__(self, in_dim: int, spec: dict, seed: int, dtype: torch.dtype = torch.float64):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.ff = FourierFeatures(in_dim, spec["n_features"], spec["sigma"], seed + 1, dtype=dtype)
        act = spec.get("activation", "tanh")
        self.net = MLP(self.ff.out_dim, spec["width"], spec["depth"], act,
                       gen, zero_last=True, dtype=dtype)

    def forward(self, h):
        return self.net(self.ff(h))

    def flops(self) -> int:
        return self.ff.B.numel() + self.net.flops()


class PINN(nn.Module):
    def __init__(self, domain: Domain, spec: dict, seed: int, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.spec = dict(spec)
        self.seed = seed
        self.input_map = InputMap(domain, spec.get("periodic_harmonics", 1), dtype=dtype)
        gen = torch.Generator().manual_seed(seed)
        in_dim = self.input_map.out_dim
        ff = spec.get("fourier")
        self.ff = (FourierFeatures(in_dim, ff["n_features"], ff["sigma"], seed + 7, dtype=dtype)
                   if ff else None)
        body_in = self.ff.out_dim if self.ff else in_dim
        arch = ARCHS[spec.get("arch", "mlp")]
        self.output_dim = int(spec.get("output_dim", 1))
        self.body = arch(body_in, spec["width"], spec["depth"], spec.get("activation", "tanh"),
                         gen, dtype=dtype, out_dim=self.output_dim)
        self.branches = nn.ModuleList()
        self.branch_specs: list[dict] = []

    @property
    def exact_periodic(self) -> bool:
        return self.input_map.exact_periodic

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = self.input_map(X)
        u = self.body(self.ff(h) if self.ff else h)
        if self.output_dim == 1:
            for b in self.branches:
                u = u + b(h)
            return u.squeeze(-1)
        return u

    def add_branch(self, spec: dict) -> list[nn.Parameter]:
        seed = self.seed + 1000 * (len(self.branches) + 1)
        p = next(self.parameters())
        b = Branch(self.input_map.out_dim, spec, seed, dtype=p.dtype).to(dtype=p.dtype,
                                                                         device=p.device)
        self.branches.append(b)
        self.branch_specs.append(dict(spec))
        return list(b.parameters())

    def flops(self) -> int:
        f = self.body.flops() + (self.ff.B.numel() if self.ff else 0)
        return f + sum(b.flops() for b in self.branches)


def build_model(domain: Domain, spec: dict, seed: int, branch_specs=(),
                dtype: torch.dtype | None = None) -> PINN:
    if dtype is None:
        dtype = torch.get_default_dtype()
    model = PINN(domain, spec, seed, dtype=dtype)
    for bs in branch_specs:
        model.add_branch(bs)
    return model
