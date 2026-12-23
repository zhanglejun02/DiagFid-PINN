"""Numerical check of the Neumann boundary term for the certified weak form.

L=-Delta, z with dn z=0, so <Lz,e> = int z r + int_boundary z (dn v - h_N).
Also runs a mixed Dirichlet/Neumann case with z vanishing on Gamma_D.
"""
from __future__ import annotations
import math
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

def grid(n=64):
    x, w = np.polynomial.legendre.leggauss(n)
    x = (x + 1) / 2; w = w / 2
    X, Y = np.meshgrid(x, x, indexing="ij")
    X = torch.tensor(X.reshape(-1)); Y = torch.tensor(Y.reshape(-1))
    W = torch.tensor(np.outer(w, w).reshape(-1))
    return X, Y, W

def g1(y, x):
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]

def lap(f, X):
    g = g1(f, X)
    return g1(g[:, 0], X)[:, 0] + g1(g[:, 1], X)[:, 1]

def main():
    X, Y, W = grid(64)
    P = torch.stack([X, Y], 1).requires_grad_(True)
    X, Y = P[:, 0], P[:, 1]
    # pure Neumann: u* = sin(pi x) sin(pi y), f = 2 pi^2 u*
    ustar = torch.sin(math.pi * X) * torch.sin(math.pi * Y)
    f = 2 * math.pi**2 * ustar
    z = torch.cos(math.pi * X) * torch.cos(math.pi * Y)
    Lz = -lap(z, P)  # 2 pi^2 z
    # boundary edges with outward normals
    edges = []
    for coord, val, normal in (("x", 0.0, (-1.0, 0.0)), ("x", 1.0, (1.0, 0.0)),
                               ("y", 0.0, (0.0, -1.0)), ("y", 1.0, (0.0, 1.0))):
        # parameterize boundary with Gauss points
        s, w = np.polynomial.legendre.leggauss(64); s = (s + 1) / 2; w = w / 2
        sx = torch.tensor(s); sw = torch.tensor(w)
        if coord == "x":
            bx = torch.full_like(sx, val); by = sx
        else:
            bx = sx; by = torch.full_like(sx, val)
        bp = torch.stack([bx, by], 1).requires_grad_(True)
        edges.append((bp, sw, normal))
    # perturbations
    phi = torch.sin(2 * math.pi * X) * torch.cos(math.pi * Y) + 0.3 * torch.cos(3 * math.pi * Y)
    for eps in (1e-2, 1e-3, 1e-4):
        v = ustar + eps * phi
        e = eps * phi
        r = -lap(v, P) - f
        # Normal flux error of v at each edge (use grad wrt local edge coords)
        bterm = 0.0
        for bp, sw, (nx, ny) in edges:
            vv = torch.sin(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1]) + eps * (
                torch.sin(2 * math.pi * bp[:, 0]) * torch.cos(math.pi * bp[:, 1])
                + 0.3 * torch.cos(3 * math.pi * bp[:, 1]))
            gb = g1(vv, bp)
            dnv = nx * gb[:, 0] + ny * gb[:, 1]
            # h_N = dn u* at the same points
            ub = torch.sin(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1])
            gu = g1(ub, bp)
            dnu = nx * gu[:, 0] + ny * gu[:, 1]
            zb = torch.cos(math.pi * bp[:, 0]) * torch.cos(math.pi * bp[:, 1])
            bterm = bterm + (sw * zb * (dnv - dnu)).sum()
        lhs = (W * e * Lz).sum()
        rhs = (W * z * r).sum() + bterm
        print("pure-Neumann eps=%.0e lhs=%.12e rhs=%.12e rel=%.2e" % (
            eps, float(lhs), float(rhs), abs(float(lhs - rhs)) / max(abs(float(lhs)), 1e-300)))
    # mixed: Neumann on x=0,1; Dirichlet on y=0,1.
    # z = cos(pi x) sin(pi y): dn z=0 on x-faces, z=0 on y-faces.
    z3 = torch.cos(math.pi * X) * torch.sin(math.pi * Y)
    Lz3 = -lap(z3, P)
    phi3 = torch.cos(math.pi * X) * torch.sin(math.pi * Y) + 0.3 * X * (1 - X)
    for eps in (1e-2, 1e-3, 1e-4):
        v = ustar + eps * phi3
        e = eps * phi3
        r = -lap(v, P) - f
        flux_term = 0.0
        dirichlet_term = 0.0
        # x faces: Neumann (z nonzero, dn z=0)
        for val, normal in ((0.0, (-1.0, 0.0)), (1.0, (1.0, 0.0))):
            s, w = np.polynomial.legendre.leggauss(64); s = (s + 1) / 2; w = w / 2
            sy = torch.tensor(s); sw = torch.tensor(w)
            bx = torch.full_like(sy, val); by = sy
            bp = torch.stack([bx, by], 1).requires_grad_(True)
            vv = torch.sin(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1]) + eps * (
                torch.cos(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1])
                + 0.3 * bp[:, 0] * (1 - bp[:, 0]))
            gb = g1(vv, bp); dnv = normal[0] * gb[:, 0] + normal[1] * gb[:, 1]
            ub = torch.sin(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1])
            gu = g1(ub, bp); dnu = normal[0] * gu[:, 0] + normal[1] * gu[:, 1]
            zb = torch.cos(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1])
            flux_term = flux_term + (sw * zb * (dnv - dnu)).sum()
        # y faces: Dirichlet, subtract e_bc * dn z
        for val, normal in ((0.0, (0.0, -1.0)), (1.0, (0.0, 1.0))):
            s, w = np.polynomial.legendre.leggauss(64); s = (s + 1) / 2; w = w / 2
            sx = torch.tensor(s); sw = torch.tensor(w)
            bx = sx; by = torch.full_like(sx, val)
            bp = torch.stack([bx, by], 1).requires_grad_(True)
            vv = torch.sin(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1]) + eps * (
                torch.cos(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1])
                + 0.3 * bp[:, 0] * (1 - bp[:, 0]))
            gb = g1(vv, bp); dnv = normal[0] * gb[:, 0] + normal[1] * gb[:, 1]
            ub = torch.sin(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1])
            gu = g1(ub, bp); dnu = normal[0] * gu[:, 0] + normal[1] * gu[:, 1]
            eb = vv - ub
            zb = torch.cos(math.pi * bp[:, 0]) * torch.sin(math.pi * bp[:, 1])
            gz = g1(zb, bp); dnz = normal[0] * gz[:, 0] + normal[1] * gz[:, 1]
            dirichlet_term = dirichlet_term + (sw * eb * dnz).sum()
        lhs = (W * e * Lz3).sum()
        rhs = (W * z3 * r).sum() + flux_term - dirichlet_term
        print("mixed eps=%.0e lhs=%.12e rhs=%.12e rel=%.2e" % (
            eps, float(lhs), float(rhs), abs(float(lhs - rhs)) / max(abs(float(lhs)), 1e-300)))

if __name__ == "__main__":
    main()
