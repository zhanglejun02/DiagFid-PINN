"""Fourier-spectral ETDRK4 solver for periodic 1-D problems u_t = L u + N(u).

Follows Kassam & Trefethen, SIAM J. Sci. Comput. 26 (2005), the same scheme PINNpipe uses for
its certified Burgers and Allen-Cahn references.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class SpectralSolution:
    x: np.ndarray  # (N,) periodic grid, left endpoint included, right excluded
    t: np.ndarray  # (n_out + 1,)
    u: np.ndarray  # (n_out + 1, N)


def etdrk4_coefficients(L: np.ndarray, dt: float, M: int = 32):
    E = np.exp(dt * L)
    E2 = np.exp(dt * L / 2.0)
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * L[:, None].astype(complex) + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / LR**3, axis=1))
    return E, E2, Q, f1, f2, f3


def solve_periodic(
    u0: Callable[[np.ndarray], np.ndarray],
    linear: Callable[[np.ndarray], np.ndarray],
    nonlinear: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x0: float,
    length: float,
    N: int,
    T: float,
    dt: float,
    n_out: int,
    dealias: bool = False,
) -> SpectralSolution:
    """Integrate on an N-point periodic grid and return n_out + 1 equally spaced snapshots.

    ``linear(k)`` gives the Fourier symbol of L, ``nonlinear(u, ik)`` returns the rfft of N(u).
    The time step is reduced so that it divides the output interval exactly.
    """
    x = x0 + length * np.arange(N) / N
    k = 2.0 * np.pi / length * np.arange(N // 2 + 1)
    ik = 1j * k
    if N % 2 == 0:
        ik[-1] = 0.0
    keep = np.ones_like(k)
    if dealias:
        keep[k > (2.0 / 3.0) * k.max()] = 0.0
    steps_per_out = max(1, math.ceil(T / n_out / dt))
    dt = T / (n_out * steps_per_out)
    E, E2, Q, f1, f2, f3 = etdrk4_coefficients(linear(k), dt)

    def nl(v_hat):
        u = np.fft.irfft(v_hat, n=N)
        return keep * nonlinear(u, ik)

    v = np.fft.rfft(u0(x))
    out = [np.fft.irfft(v, n=N)]
    for _ in range(n_out):
        for _ in range(steps_per_out):
            Nv = nl(v)
            a = E2 * v + Q * Nv
            Na = nl(a)
            b = E2 * v + Q * Na
            Nb = nl(b)
            c = E2 * a + Q * (2.0 * Nb - Nv)
            Nc = nl(c)
            v = E * v + Nv * f1 + 2.0 * (Na + Nb) * f2 + Nc * f3
        out.append(np.fft.irfft(v, n=N))
    return SpectralSolution(x=x, t=np.linspace(0.0, T, n_out + 1), u=np.array(out))


def burgers_operators(nu: float):
    def linear(k):
        return -nu * k**2

    def nonlinear(u, ik):
        return -0.5 * ik * np.fft.rfft(u * u)

    return linear, nonlinear


def allen_cahn_operators(D: float, gamma: float):
    def linear(k):
        return gamma - D * k**2

    def nonlinear(u, ik):
        return np.fft.rfft(-gamma * u**3)

    return linear, nonlinear


def burgers_cole_hopf(x: np.ndarray, t: float, nu: float, n_quad: int = 200) -> np.ndarray:
    """Exact solution of u_t + u u_x = nu u_xx with u(x, 0) = -sin(pi x) (Cole-Hopf)."""
    if t == 0:
        return -np.sin(np.pi * x)
    if n_quad <= 300:
        s, w = np.polynomial.hermite.hermgauss(n_quad)
        gauss_term = 0.0
    else:
        # NumPy's hermgauss overflows float64 above ~360 nodes; composite Gauss-Legendre does not.
        xg, wg = np.polynomial.legendre.leggauss(16)
        n_cells = max(16, math.ceil(n_quad / 16))
        edges = np.linspace(-16.0, 16.0, n_cells + 1)
        s = np.concatenate([0.5 * (b - a) * xg + 0.5 * (a + b)
                            for a, b in zip(edges[:-1], edges[1:])])
        w = np.concatenate([0.5 * (b - a) * wg for a, b in zip(edges[:-1], edges[1:])])
        gauss_term = -(s[None, :] ** 2)
    eta = 2.0 * np.sqrt(nu * t) * s
    y = x[:, None] - eta[None, :]
    expo = gauss_term - np.cos(np.pi * y) / (2.0 * np.pi * nu)
    expo -= expo.max(axis=1, keepdims=True)
    f = w[None, :] * np.exp(expo)
    return -(np.sin(np.pi * y) * f).sum(axis=1) / f.sum(axis=1)
