#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Day108 独立裁判（不 import 主脚本、常量重抄一遍、不复用任何函数）

路线：**直接解 SBM 的非线性原式**（不 Charnes-Cooper，用 SLSQP）——
  主脚本走的是「分式 → 线性（Charnes-Cooper）→ HiGHS」，
  裁判走的是「分式原样 → 序列二次规划」，两条路线数值互不共享。

检查四件事：
  1. 阶段1 / 阶段2 / 总体 的 SBM ρ 对签（差 < 1e-6）；
  2. 网络 SBM ρ 对签（独立解原式：additive 线性规划，另一套约束写法）；
  3. Spearman(阶段1, 总体) / Spearman(阶段2, 总体) / Spearman(网络, 总体) 复算；
  4. 乘积 ρ1·ρ2 与 总体 ρ 的最大差 > 0.1（「乘积≠总体」是真结论，非数值噪声）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
J = json.loads((HERE / "day108_result.json").read_text(encoding="utf-8"))

NAMES = ["城关", "石桥", "云岭", "坳上", "柳湾", "河湾", "黄泥", "高岭", "新坝", "北岭", "云顶"]
N = len(NAMES)

X = np.array([
    [52, 186, 120], [38, 141, 88], [30, 118, 74], [24, 101, 64], [43, 158, 96],
    [19, 78, 48], [27, 116, 70], [22, 93, 58], [16, 71, 42], [33, 122, 80],
    [12, 65, 36]], dtype=float)
Y = np.array([
    [268, 174], [176, 150], [138, 140], [104, 84], [230, 96], [110, 80],
    [126, 84], [100, 66], [68, 48], [178, 100], [44, 30]], dtype=float)
X[0] = 0.5 * X[4] + 0.5 * X[9]
Y[0] = 0.5 * Y[4] + 0.5 * Y[9]
X[0, 0] *= 1.10

Z = np.array([
    [240., 120.], [150., 170.], [130., 150.], [100., 90.], [230., 110.],
    [100., 85.], [120., 90.], [95., 70.], [60., 50.], [175., 110.],
    [40., 30.]], dtype=float)


# ── 路线 1：SBM 非线性原式（SLSQP） ──────────────────────────────────────
def sbm_nl(A: np.ndarray, B: np.ndarray, k: int) -> float:
    """min (1-(1/m)Σs⁻/x)/(1+(1/s)Σs⁺/y)  s.t. Σλx+s⁻=x_k, Σλy-s⁺=y_k, λ,s≥0."""
    m, s = A.shape[1], B.shape[1]

    def obj(v):
        lam, sm, sp = v[:N], v[N:N + m], v[N + m:]
        return (1.0 - (1.0 / m) * np.sum(sm / A[k])) / (1.0 + (1.0 / s) * np.sum(sp / B[k]))

    cons = [
        {"type": "eq", "fun": lambda v: v[:N] @ A + v[N:N + m] - A[k]},
        {"type": "eq", "fun": lambda v: v[:N] @ B - v[N + m:] - B[k]},
    ]
    x0 = np.zeros(N + m + s)
    x0[k] = 1.0
    r = minimize(obj, x0, constraints=cons, bounds=[(0, None)] * (N + m + s),
                 method="SLSQP", options={"maxiter": 800, "ftol": 1e-12})
    if not r.success:
        raise RuntimeError(f"SLSQP 失败 {NAMES[k]}: {r.message}")
    return float(r.fun)


# ── 路线 2：网络 SBM（additive 目标，另一套约束写法：不等式+松弛） ─────────
def net_sbm_direct(A, Mid, B, k, maxiter=500) -> float:
    """直接解非线性原式：
       ρ = 1 - (1/m)Σs⁻/x - (1/s)Σs⁺/y
       s.t. Σλx + s⁻ = x_k ; Σλz = z̃ ; Σμz = z̃ ; Σμy = y_k + s⁺
    """
    m, h, s = A.shape[1], Mid.shape[1], B.shape[1]
    nv = 2 * N + h + m + s

    def unpack(v):
        lam, mu, zt = v[:N], v[N:2 * N], v[2 * N:2 * N + h]
        sm, sp = v[2 * N + h:2 * N + h + m], v[2 * N + h + m:]
        return lam, mu, zt, sm, sp

    def obj(v):
        _, _, _, sm, sp = unpack(v)
        return 1.0 - np.sum(sm / A[k]) / m - np.sum(sp / B[k]) / s

    cons = [
        {"type": "eq", "fun": lambda v: unpack(v)[0] @ A + unpack(v)[3] - A[k]},
        {"type": "eq", "fun": lambda v: unpack(v)[0] @ Mid - unpack(v)[2]},
        {"type": "eq", "fun": lambda v: unpack(v)[1] @ Mid - unpack(v)[2]},
        {"type": "eq", "fun": lambda v: unpack(v)[1] @ B - unpack(v)[4] - B[k]},
    ]
    x0 = np.zeros(nv)
    x0[k] = 1.0
    x0[2 * N:2 * N + h] = Mid[k]
    r = minimize(obj, x0, constraints=cons, bounds=[(0, None)] * nv,
                 method="SLSQP", options={"maxiter": maxiter, "ftol": 1e-12})
    if not r.success:
        raise RuntimeError(f"网络 SLSQP 失败 {NAMES[k]}: {r.message}")
    return float(r.fun)


# ── 对签 ──
F1 = np.array([sbm_nl(X, Z, k) for k in range(N)])
F2 = np.array([sbm_nl(Z, Y, k) for k in range(N)])
FT = np.array([sbm_nl(X, Y, k) for k in range(N)])
FN = np.array([net_sbm_direct(X, Z, Y, k) for k in range(N)])

J1 = np.array([r["s1"] for r in J["dmu"]])
J2 = np.array([r["s2"] for r in J["dmu"]])
JT = np.array([r["tot_sbm"] for r in J["dmu"]])
JN = np.array([r["rho"] for r in J["net_sbm"]])

print("=" * 70)
print("Day108 独立裁判（SLSQP 路线，与主脚本 Charnes-Cooper + HiGHS 互不共享）")
print("=" * 70)
ok = True
for tag, a, b in [("阶段1 SBM", F1, J1), ("阶段2 SBM", F2, J2),
                  ("总体  SBM", FT, JT), ("网络  SBM", FN, JN)]:
    d = float(np.max(np.abs(a - b)))
    flag = "✅" if d < 1e-6 else "❌"
    print(f"  {flag} {tag}: 最大差 {d:.2e}")
    ok &= d < 1e-6

sp1 = spearmanr(J1, JT).statistic
sp2 = spearmanr(J2, JT).statistic
spn = spearmanr(JN, JT).statistic
print(f"  Spearman 阶段1 vs 总体: {sp1:.4f}（主脚本 {J['spearman']['s1_vs_tot']:.4f}）")
print(f"  Spearman 阶段2 vs 总体: {sp2:.4f}（主脚本 {J['spearman']['s2_vs_tot']:.4f}）")
print(f"  Spearman 网络 vs 总体:  {spn:.4f}（主脚本 {J['spearman']['net_vs_tot']:.4f}）")
for a, b in [(sp1, J['spearman']['s1_vs_tot']), (sp2, J['spearman']['s2_vs_tot']),
             (spn, J['spearman']['net_vs_tot'])]:
    ok &= abs(a - b) < 1e-6

prod = J1 * J2
print(f"  乘积范围 [{prod.min():.4f}, {prod.max():.4f}]  （应 ⊂ (0,1]）")
print(f"  乘积 vs 总体 最大差 {float(np.max(np.abs(prod - JT))):.4f}")
ok &= float(np.max(np.abs(prod - JT))) > 0.1
ok &= prod.min() > 0 and prod.max() <= 1.0 + 1e-9

if not ok:
    print("\n❌ 裁判不通过")
    sys.exit(1)
print("\n✅ 裁判通过（4 组对签 + 3 个 Spearman + 乘积≠总体）")
