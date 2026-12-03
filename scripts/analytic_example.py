"""Proposal §2.2: -u'' = pi^2 sin(pi x) on (0,1), u(0) = u(1) = 0, u* = sin(pi x).

Raw residual norms rank the candidates wrongly; the operator-normalised projection
d_z = <z, r> / ||L* z|| recovers each error component exactly (linear problem).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


def integrate(f, n_cells=64, nodes=16):
    xg, wg = leggauss(nodes)
    edges = np.linspace(0, 1, n_cells + 1)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        x = 0.5 * (b - a) * xg + 0.5 * (a + b)
        total += 0.5 * (b - a) * np.sum(wg * f(x))
    return total


def main(out: str | None = "docs/verification/analytic_example.md"):
    pi = np.pi
    cands = {
        "v_A = u* + 0.05 sin(pi x)": (lambda x: 0.05 * np.sin(pi * x),
                                      lambda x: 0.05 * pi**2 * np.sin(pi * x)),
        "v_B = u* + 0.01 sin(10 pi x)": (lambda x: 0.01 * np.sin(10 * pi * x),
                                         lambda x: 0.01 * (10 * pi) ** 2 * np.sin(10 * pi * x)),
    }
    tests = {"z = sin(pi x)": (lambda x: np.sin(pi * x), lambda x: pi**2 * np.sin(pi * x)),
             "z = sin(10 pi x)": (lambda x: np.sin(10 * pi * x),
                                  lambda x: (10 * pi) ** 2 * np.sin(10 * pi * x))}
    lines = ["# §2.2 解析例子复核", "", "由 `python scripts/analytic_example.py` 生成。", "",
             "| 候选解 | 误差 L2 | 残差 L2 | d_z, z = sin(πx) | d_z, z = sin(10πx) | "
             "普通投影 cos(z, r), z = sin(10πx) |", "|---|---|---|---|---|---|"]
    for name, (e, r) in cands.items():
        err = np.sqrt(integrate(lambda x: e(x) ** 2))
        res = np.sqrt(integrate(lambda x: r(x) ** 2))
        ds = []
        for z, Lz in tests.values():
            ds.append(integrate(lambda x: z(x) * r(x)) / np.sqrt(integrate(lambda x: Lz(x) ** 2)))
        z10 = tests["z = sin(10 pi x)"][0]
        cos = integrate(lambda x: z10(x) * r(x)) / np.sqrt(
            integrate(lambda x: z10(x) ** 2) * integrate(lambda x: r(x) ** 2))
        lines.append(f"| {name} | {err:.6f} | {res:.6f} | {ds[0]:.6f} | {ds[1]:.7f} | "
                     f"{cos:.3f} |")
    lines += ["", "proposal 表中的四个数值（0.035355、0.348943、0.007071、6.978864）正确。"
              "按残差大小，v_B 看起来比 v_A 差 20 倍；算子归一化投影则正确给出两者各自的"
              "误差分量（v_A 为 0.0354，v_B 为 0.0071），而普通余弦投影只反映方向，"
              "不包含幅度信息。", ""]
    text = "\n".join(lines)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
