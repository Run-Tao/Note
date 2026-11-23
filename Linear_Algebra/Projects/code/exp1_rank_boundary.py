#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实验 1：秩的数值判定边界

数学问题：矩阵的秩是精确的整数，但浮点计算只能给出「在某个容差下」的秩。
本实验量化三件事：
    1. Hilbert 矩阵：符号秩满秩，数值秩随容差变化；
    2. 秩 r 矩阵加噪：奇异值谱的「断层」决定可辨识的秩；
    3. 近线性相关列：扰动 epsilon 与判定阈值谁在起作用。

运行：
    python exp1_rank_boundary.py
输出：
    Projects/figures/exp1_rank_boundary.png
    stdout 的表格（可直接粘进笔记）

依赖：numpy / sympy / matplotlib
"""

from __future__ import annotations

import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover
        pass

import numpy as np

try:
    import sympy as sp
except ImportError:  # pragma: no cover
    print("需要 sympy", file=sys.stderr)
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]      # Projects/
FIG = ROOT / "figures" / "exp1_rank_boundary.png"
rng = np.random.default_rng(20261111)


def hilbert(n: int) -> np.ndarray:
    i = np.arange(1, n + 1)[:, None]
    j = np.arange(1, n + 1)[None, :]
    return 1.0 / (i + j - 1)


def rank_default(A: np.ndarray) -> int:
    """numpy 默认：tol = S.max() * max(m,n) * eps。"""
    return int(np.linalg.matrix_rank(A))


def rank_at(A: np.ndarray, rtol: float) -> int:
    return int(np.linalg.matrix_rank(A, rtol=rtol))


print("=" * 88)
print("表 1  Hilbert 矩阵：符号秩 / 数值秩 / 条件数")
print("=" * 88)
print(f"{'n':>3} {'符号秩':>7} {'数值秩(默认)':>13} {'数值秩(rtol=1e-10)':>19} "
      f"{'最小奇异值':>12} {'cond':>10} {'|det|':>10}")
hilbert_rows = []
for n in range(2, 13):
    H = hilbert(n)
    Hs = sp.Matrix(n, n, lambda i, j: sp.Rational(1, i + j + 1))
    exact = int(Hs.rank())
    r_def, r_tol = rank_default(H), rank_at(H, 1e-10)
    sv = np.linalg.svd(H, compute_uv=False)
    cond = float(sv[0] / sv[-1])
    det = float(abs(np.linalg.det(H)))
    hilbert_rows.append((n, exact, r_def, r_tol, float(sv[-1]), cond, det))
    print(f"{n:>3} {exact:>7} {r_def:>13} {r_tol:>19} {sv[-1]:>12.3e} "
          f"{cond:>10.3e} {det:>10.3e}")

print()
print("=" * 88)
print("表 2  秩 r 矩阵 + 噪声：奇异值断层与可辨识的数值秩（m=n=40, r=5）")
print("=" * 88)
m = n = 40
r = 5
U = rng.standard_normal((m, r))
V = rng.standard_normal((r, n))
core = U @ V
sigma_clean = np.linalg.svd(core, compute_uv=False)
print(f"{'噪声 σ':>9} {'数值秩(默认)':>13} {'rtol=1e-6':>10} {'rtol=1e-3':>10} "
      f"{'σ_5':>10} {'σ_6':>10} {'断层 σ5/σ6':>11}")
rank_rows = []
for noise in (0.0, 1e-12, 1e-8, 1e-4, 1e-2):
    A = core + noise * rng.standard_normal((m, n))
    sv = np.linalg.svd(A, compute_uv=False)
    gap = float(sv[4] / sv[5]) if len(sv) > 5 else float("inf")
    rank_rows.append((noise, rank_default(A), rank_at(A, 1e-6), rank_at(A, 1e-3),
                      float(sv[4]), float(sv[5]), gap))
    print(f"{noise:>9.0e} {rank_default(A):>13} {rank_at(A, 1e-6):>10} "
          f"{rank_at(A, 1e-3):>10} {sv[4]:>10.3e} {sv[5]:>10.3e} {gap:>11.2e}")

print()
print("=" * 88)
print("表 3  近线性相关列：c3 = c1 + c2 + ε·随机（3×3，精确秩 2，扰动后？）")
print("=" * 88)
c1 = np.array([1.0, 2.0, 3.0])
c2 = np.array([0.5, -1.0, 2.0])
print(f"{'ε':>9} {'数值秩(默认)':>13} {'rtol=1e-12':>11} {'rtol=1e-8':>10} "
      f"{'σ_min':>10} {'|det|':>10}")
eps_rows = []
for eps in (0.0, 1e-14, 1e-12, 1e-9, 1e-6, 1e-3):
    c3 = c1 + c2 + eps * rng.standard_normal(3)
    A = np.column_stack([c1, c2, c3])
    sv = np.linalg.svd(A, compute_uv=False)
    eps_rows.append((eps, rank_default(A), rank_at(A, 1e-12), rank_at(A, 1e-8),
                     float(sv[-1]), float(abs(np.linalg.det(A)))))
    print(f"{eps:>9.0e} {rank_default(A):>13} {rank_at(A, 1e-12):>11} "
          f"{rank_at(A, 1e-8):>10} {sv[-1]:>10.3e} {abs(np.linalg.det(A)):>10.3e}")

# ---------------- 可视化 ----------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    print("\n未安装 matplotlib，跳过作图", file=sys.stderr)
    sys.exit(0)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

ax = axes[0]
for nn in (6, 8, 10, 12):
    sv = np.linalg.svd(hilbert(nn), compute_uv=False)
    ax.semilogy(np.arange(1, nn + 1), sv / sv[0], "o-", ms=3.5, lw=1.2, label=f"n={nn}")
ax.axhline(np.finfo(float).eps, color="#999", ls="--", lw=1, label=r"$\varepsilon_{mach}$")
ax.axhline(1e-10, color="#c44", ls=":", lw=1.2, label="rtol=1e-10")
ax.set_xlabel("index i")
ax.set_ylabel(r"$\sigma_i / \sigma_1$")
ax.set_title("Hilbert matrix: singular value decay")
ax.set_ylim(1e-20, 2)
ax.grid(alpha=0.25, which="both")
ax.legend(fontsize=8, loc="lower left")

ax = axes[1]
sv_core = np.linalg.svd(core, compute_uv=False)
ax.semilogy(np.arange(1, len(sv_core) + 1), sv_core / sv_core[0], "o-", ms=3.5,
            lw=1.2, color="#2b6cb0", label="clean rank-5")
A_noisy = core + 1e-4 * rng.standard_normal((m, n))
sv_n = np.linalg.svd(A_noisy, compute_uv=False)
ax.semilogy(np.arange(1, len(sv_n) + 1), sv_n / sv_n[0], "s--", ms=3, lw=1.1,
            color="#c05621", label=r"$+10^{-4}$ noise")
ax.axvline(5.5, color="#555", ls=":", lw=1)
ax.annotate("rank gap", xy=(5.5, 1e-4), xytext=(8, 3e-5), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#555"))
ax.set_xlabel("index i")
ax.set_ylabel(r"$\sigma_i / \sigma_1$")
ax.set_title("Rank-r signal + noise: where is the cut?")
ax.grid(alpha=0.25, which="both")
ax.legend(fontsize=8)

fig.tight_layout()
FIG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG)
print(f"\n图已保存：{FIG}")
print(f"图尺寸：{FIG.stat().st_size / 1024:.1f} KB")
