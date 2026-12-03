"""Numerical evidence for the measurement identity used by the diagnostic programs.

1. Weak-form (continuous adjoint) identity on the linear families: d_z = <q_z, e> up to
   quadrature error, with e the error with respect to the *PDE* solution.
2. Nonlinear families: the mismatch is a quadratic remainder (relative error ~ eps).
3. Discrete identity of proposal v2.0 (A_h^T z): exact for the discrete solution, but its
   distance to the continuous error has a truncation floor ~ h^2 / eps that swamps PINN-sized
   errors.

Usage: python scripts/verify_identity.py [--out docs/verification]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from diagfid.diagnostics.dsl import Measurement
from diagfid.diagnostics.verification import (
    ManufacturedProblem,
    identity_errors,
    poisson_fd_projection,
)
from diagfid.pdes import heat2d, make_problem, poisson2d, wave1d
from diagfid.utils.io import save_json

torch.set_default_dtype(torch.float64)

POISSON = {"modes": [[1, 1, 1.0], [2, 3, 0.3]], "bump": {"x0": 0.4, "y0": 0.6, "s": 0.15, "b": 0.5}}
HEAT = {"kx": 0.1, "ky": 0.02, "T": 1.0, "modes": [[1, 1, 1.0], [3, 2, 0.4]]}
WAVE = {"c": 1.0, "T": 1.0, "modes": [[1, 1.0], [3, 0.4]]}
BURGERS = {"nu": 0.05, "T": 0.5, "ic": {"a1": 1.0, "a2": 0.3, "k2": 2, "phase": 0.5}}
ALLEN_CAHN = {"D": 1e-3, "gamma": 3.0, "T": 0.5, "ic_shape": "cos", "scale": 0.8}

MEAS_2D = [
    Measurement("global k=1", {"op": "mode", "dim": "x", "k": 1}),
    Measurement("global k=(5,2)", {"op": "mul", "args": [
        {"op": "mode", "dim": "x", "k": 5}, {"op": "mode", "dim": "y", "k": 2, "phase": "cos"}]}),
    Measurement("local bump", {"op": "bump", "c": {"x": 0.3, "y": 0.6}, "w": 0.2}),
    Measurement("peak bump", {"op": "bump", "c": "peak", "w": 0.25}),
]
MEAS_T = [
    Measurement("global k=1", {"op": "mode", "dim": "x", "k": 1}),
    Measurement("early window", {"op": "mul", "args": [
        {"op": "mode", "dim": "x", "k": 2}, {"op": "twin", "c": 0.0, "w": 0.3}]}),
    Measurement("late local", {"op": "mul", "args": [
        {"op": "bump", "c": {"x": 0.4}, "w": 0.3}, {"op": "twin", "c": 0.7, "w": 0.25}]}),
    Measurement("time mode", {"op": "mode", "dim": "t", "k": 2, "phase": "cos"}),
]


def linear_cases():
    yield ("poisson2d", make_problem("poisson2d", POISSON),
           lambda X: poisson2d.manufactured_solution(POISSON, X),
           lambda X: torch.cos(3 * X[:, 0] + 1) * torch.sin(2 * X[:, 1]) + 0.5 * X[:, 0] * X[:, 1],
           MEAS_2D)
    yield ("heat2d", make_problem("heat2d", HEAT), lambda X: heat2d.exact_solution(HEAT, X),
           lambda X: (1 + X[:, 2]) * torch.cos(2 * X[:, 0]) * torch.sin(3 * X[:, 1] + 0.3),
           MEAS_T)
    yield ("wave1d", make_problem("wave1d", WAVE), lambda X: wave1d.exact_solution(WAVE, X),
           lambda X: torch.cos(2 * X[:, 1] + 0.5) * torch.sin(3 * X[:, 0]) * (1 + X[:, 0]),
           MEAS_T)


def nonlinear_cases():
    def burgers_um(X):
        return -torch.sin(math.pi * X[:, 0]) * torch.exp(-X[:, 1]) + 0.3 * torch.cos(
            math.pi * X[:, 0])

    def ac_um(X):
        return 0.6 * torch.cos(math.pi * X[:, 0]) * torch.exp(-0.5 * X[:, 1]) + 0.2

    def phi(X):
        return torch.sin(2 * math.pi * X[:, 0] + 1.0) * (1 + X[:, 1] ** 2)

    yield "burgers1d", ManufacturedProblem(make_problem("burgers1d", BURGERS), burgers_um), \
        burgers_um, phi
    yield "allen_cahn1d", ManufacturedProblem(make_problem("allen_cahn1d", ALLEN_CAHN), ac_um), \
        ac_um, phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/verification")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# 投影恒等式数值核查", "",
          "由 `python scripts/verify_identity.py` 生成。全部在 float64、CPU 上计算。", ""]
    data = {"linear": {}, "nonlinear": {}, "discrete": []}

    md += ["## 1. 线性方程族：弱形式恒等式（ε = 1e-3，quadrature level 3）", "",
           "| 方程族 | 测量 | 估计值 d_z | 真值 ⟨q_z, e⟩ | 相对误差 |", "|---|---|---|---|---|"]
    for fam, pb, u, phi, meas in linear_cases():
        eps = 1e-3
        rows = identity_errors(pb, lambda X, u=u, phi=phi: u(X) + eps * phi(X),
                               lambda X, phi=phi: eps * phi(X), meas, level=3)
        data["linear"][fam] = rows
        for r in rows:
            md.append(f"| {fam} | {r['id']} | {r['estimate']:.6e} | {r['truth']:.6e} | "
                      f"{r['rel_err']:.1e} |")
    md += ["", "全局模态的误差在 1e-10 量级，紧支撑窗口在 1e-8 到 1e-5 量级。后者来自窗口"
           "边缘处的求积误差，对 log 尺度特征可以忽略。", ""]

    md += ["## 2. 非线性方程族：二次余项", "",
           "表中为全部测量的最大相对误差。ε 每缩小 10 倍，相对误差也缩小约 10 倍，"
           "即绝对误差为 O(ε²)。", "",
           "| 方程族 | ε = 1e-2 | ε = 1e-3 | ε = 1e-4 |", "|---|---|---|---|"]
    for fam, pb, u, phi in nonlinear_cases():
        vals = {}
        for eps in (1e-2, 1e-3, 1e-4):
            rows = identity_errors(pb, lambda X, u=u, phi=phi, eps=eps: u(X) + eps * phi(X),
                                   lambda X, phi=phi, eps=eps: eps * phi(X), MEAS_T, level=3)
            vals[eps] = max(r["rel_err"] for r in rows)
        data["nonlinear"][fam] = vals
        md.append(f"| {fam} | {vals[1e-2]:.2e} | {vals[1e-3]:.2e} | {vals[1e-4]:.2e} |")

    md += ["", "## 3. v2.0 的离散恒等式：截断误差下限", "",
           "二维 Poisson：u* = sin(4πx)sin(3πy) + 0.2xy，五点差分，N×N 内点。PINN 误差取"
           "主模态方向 e = ε·sin(4πx)sin(3πy)，测试函数 z 取同一方向。离散投影对离散解 u_h* "
           "精确成立（偏差 < 1e-9），但相对连续误差 ⟨q_z, e⟩ 的偏差如下表。偏差约为"
           " 11·h²/ε：PINN 误差一旦接近 h²，离散测量反映的主要是网格自身的误差。", "",
           "| N | ε = 1e-2 | ε = 1e-3 | ε = 1e-4 | ε = 1e-5 |", "|---|---|---|---|---|"]

    def u(X, Y):
        return np.sin(4 * np.pi * X) * np.sin(3 * np.pi * Y) + 0.2 * X * Y

    def f(X, Y):
        return 25 * np.pi**2 * np.sin(4 * np.pi * X) * np.sin(3 * np.pi * Y)

    for N in (32, 64, 128, 256):
        cells = []
        for eps in (1e-2, 1e-3, 1e-4, 1e-5):
            rows = poisson_fd_projection(
                N, u, f, lambda X, Y, eps=eps: u(X, Y) + eps * np.sin(4 * np.pi * X) * np.sin(
                    3 * np.pi * Y), [(4, 3)])
            r = rows[0]
            rel = abs(r["estimate"] - r["truth_continuous"]) / abs(r["truth_continuous"])
            data["discrete"].append({"N": N, "eps": eps, "rel_dev": rel,
                                     "exact_for_discrete": abs(r["estimate"]
                                                               - r["truth_discrete"])})
            cells.append(f"{rel:.1%}" if rel < 10 else f"{rel:.0f}×")
        md.append(f"| {N} | " + " | ".join(cells) + " |")
    md += ["", "量级外推：PINNpipe 在 float64 下报告的 Burgers 最佳相对 L2 误差为 3.4e-8。"
           "按本例 11·h² 的估计，要在这个误差水平上把偏差压到 10% 以下，"
           "二阶格式每维约需 6×10⁴ 个网格点。"]
    md += ["", "结论：v2.1 采用弱形式（连续伴随）测量。它直接使用自动微分残差，"
           "测得的是相对 PDE 真解的误差分量；线性问题上只受求积误差限制，"
           "且不需要额外离散格式或嵌套网格检查。", ""]
    (out / "identity.md").write_text("\n".join(md))
    save_json(data, out / "identity.json")
    print("\n".join(md))


if __name__ == "__main__":
    main()
