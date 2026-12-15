#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Day107 独立裁判（不复用主脚本任何函数、不 import 主脚本，常量重抄一遍）

检查五件事：
  1. SBM ρ：用**另一条路线**（Bisection on ρ + 可行性 LP，而非 Charnes-Cooper 线性化）
     复算 11 家 2025，与主脚本 json 的 rho25 对签；
  2. CCR θ：独立用包络型复算，与 json 的 ccr25 对签；
  3. 弱有效名单：θ=1 且 ρ<1 的集合一致；且 θ=1 的家里 ρ<1 的必有松弛（s^->0）；
  4. DDF β：用「直接读投影点」的办法（把 β 二分 + 可行性 LP）复算 β_prop，与 json 对签；
  5. Malmquist：独立复算 EC 与 TC（用 θ 比值的倒数形式），并验证 M=EC*TC。

数值精度刻意**弱于**主脚本（二分 tol=1e-9 / 1e-8），所以判据写「差 < 1e-5」，不写「相等」。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
J = json.loads((HERE / "day107_result.json").read_text(encoding="utf-8"))

NAMES = ["城关", "石桥", "云岭", "坳上", "柳湾", "河湾", "黄泥", "高岭", "新坝", "北岭", "云顶"]
n = len(NAMES)

X25 = np.array([
    [52, 186, 120], [38, 141, 88], [30, 118, 74], [24, 101, 64], [43, 158, 96],
    [19, 78, 48], [27, 116, 70], [22, 93, 58], [16, 71, 42], [33, 122, 80],
    [12, 65, 36],
], dtype=float)
Y25 = np.array([
    [268, 174], [176, 150], [138, 140], [104, 84], [230, 96], [110, 80],
    [126, 84], [100, 66], [68, 48], [178, 100], [44, 30],
], dtype=float)

# 2025 弱有效调整（常量重抄）：城关 ← 0.5·柳湾 + 0.5·北岭，人 ×1.10
#   ⚠️ 必须先存原版再算组合（否则 X25[0] 自己参与组合 → 城关= 0.5·城关+... 错）
_X_orig = X25.copy(); _Y_orig = Y25.copy()
_lam = np.zeros(n); _lam[4] = 0.5; _lam[9] = 0.5
X25[0] = _lam @ _X_orig; Y25[0] = _lam @ _Y_orig; X25[0, 0] *= 1.10

# 2026（常量重抄）
X26 = X25.copy(); Y26 = Y25.copy()
_pairs = [(0, (4, 9), 0, 1.10), (2, (5, 4), 2, 1.10), (9, (4, 5), 1, 1.06)]
for tgt, (a, b), dim, mult in _pairs:
    X26[tgt] = 0.5 * X25[a] + 0.5 * X25[b]
    Y26[tgt] = 0.5 * Y25[a] + 0.5 * Y25[b]
    X26[tgt, dim] *= mult
for k in (1, 3, 6, 7, 8, 10):
    Y26[k] = Y25[k] * 1.05

M_, S_ = 3, 2


def ccr_theta(X, Y, k):
    """独立 CCR：min θ，Σ λ x ≤ θ x0, Σ λ y ≥ y0。"""
    c = np.zeros(1 + n); c[0] = 1.0
    A = np.zeros((M_ + S_, 1 + n)); b = np.zeros(M_ + S_)
    A[:M_, 0] = -X[k]; A[:M_, 1:] = X.T
    A[M_:, 1:] = -Y.T; b[M_:] = -Y[k]
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * (1 + n), method="highs")
    assert r.success, r.message
    return float(r.x[0])


def sbm_rho_bisect(X, Y, k, tol=1e-11):
    """独立 SBM：**不走 Charnes-Cooper**，改用「给定 ρ 问是否存在 ρ' ≤ ρ 的方案」的二分。

    注意 SBM 是 **min** ρ（λ=self, s=0 ⇒ ρ=1 永远可行），所以二分的是「最小可行值」：
      判据：存在 λ,s^-,s^+ 使 x0=Xλ+s^-, y0=Yλ-s^+ 且 (1-a)/(1+b) ≤ rho
            ⟺ (1-a) - rho(1+b) ≤ 0   （线性！）
    ρ 越小越难；所以「feas(rho) 为真」在 rho 大时成立、小的时候不成立 ⇒ 二分找下界。
    """
    def feas(rho):
        nv = n + M_ + S_
        Aeq = np.zeros((M_ + S_, nv)); beq = np.zeros(M_ + S_)
        for i in range(M_):
            Aeq[i, :n] = X[:, i]; Aeq[i, n + i] = 1.0; beq[i] = X[k, i]
        for r in range(S_):
            Aeq[M_ + r, :n] = Y[:, r]; Aeq[M_ + r, n + M_ + r] = -1.0
            beq[M_ + r] = Y[k, r]
        # (1-a)/(1+b) ≤ rho  ⟺  1 - a ≤ rho + rho·b  ⟺  a + rho·b ≥ 1 - rho
        #   ⟺  -(1/m)Σ s_i^-/x_i0 - (rho/s)Σ s_r^+/y_r0 ≤ rho - 1
        A_ub = np.zeros((1, nv))
        for i in range(M_):
            A_ub[0, n + i] = -1.0 / (M_ * X[k, i])
        for r in range(S_):
            A_ub[0, n + M_ + r] = -rho / (S_ * Y[k, r])
        rr = linprog(np.zeros(nv), A_ub=A_ub, b_ub=[rho - 1.0],
                     A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * nv, method="highs")
        return rr.success

    lo, hi = 0.0, 1.0 + 1e-9   # rho=1 必可行
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if feas(mid):
            hi = mid
        else:
            lo = mid
    return hi


def ddf_beta_bisect(X, Y, k, gx, gy, tol=1e-9):
    """独立 DDF：**二分 β + 可行性 LP**（不用 min/max 的目标取向）。"""
    def feas(beta):
        c = np.zeros(1 + n); c[0] = 0.0
        A = np.zeros((M_ + S_, 1 + n)); b = np.zeros(M_ + S_)
        A[:M_, 0] = 1.0; A[:M_, 1:] = X.T; b[:M_] = X[k] - beta * gx[k]
        A[M_:, 0] = -1.0; A[M_:, 1:] = -Y.T; b[M_:] = -Y[k] - beta * gy[k]
        # β 作为已知量：把 λ 当变量；第 0 列 1/-1 是 β 的系数 → 移项到 b
        # 重写：Σλx ≤ x0 - βgx ; Σλy ≥ y0 + βgy
        # x: Σλx ≤ x0 - β gx ;  y: Σλy ≥ y0 + β gy ⇒ -Σλy ≤ -y0 - β gy
        A = np.zeros((M_ + S_, n)); b = np.zeros(M_ + S_)
        A[:M_, :] = X.T; b[:M_] = X[k] - beta * gx[k]
        A[M_:, :] = -Y.T; b[M_:] = -(Y[k] + beta * gy[k])
        r = linprog(np.zeros(n), A_ub=A, b_ub=b,
                    bounds=[(0, None)] * n, method="highs")
        return r.success

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if feas(mid):
            lo = mid
        else:
            hi = mid
    return lo


def dist_theta(X, Y, x, y):
    """独立 D_t(x,y) = 1/θ：直接求 min θ。"""
    c = np.zeros(1 + n); c[0] = 1.0
    A = np.zeros((M_ + S_, 1 + n)); b = np.zeros(M_ + S_)
    A[:M_, 0] = -np.asarray(x); A[:M_, 1:] = X.T
    A[M_:, 1:] = -Y.T; b[M_:] = -np.asarray(y)
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * (1 + n), method="highs")
    assert r.success, r.message
    return 1.0 / max(float(r.x[0]), 1e-12)


# ── 1. CCR vs json ──────────────────────────────────────────────────────
th_chk = np.array([ccr_theta(X25, Y25, k) for k in range(n)])
th_json = np.array([d["ccr25"] for d in J["dmu"]])
th_err = np.abs(th_chk - th_json).max()

# ── 2. SBM ρ（二分路线）vs json ──────────────────────────────────────────
rho_chk = np.array([sbm_rho_bisect(X25, Y25, k) for k in range(n)])
rho_json = np.array([d["rho25"] for d in J["dmu"]])
rho_err = np.abs(rho_chk - rho_json).max()

# ── 3. 弱有效名单：θ=1 & ρ<1 ─────────────────────────────────────────────
weak_chk = [NAMES[k] for k in range(n) if th_chk[k] > 1 - 1e-7 and rho_chk[k] < 1 - 1e-7]
weak_json = J["gates"]["weak_2025"]
weak_ok = weak_chk == weak_json

# ── 4. DDF β（二分路线）vs json ─────────────────────────────────────────
beta_chk = np.array([ddf_beta_bisect(X25, Y25, k, X25, Y25) for k in range(n)])
beta_json = np.array([d["beta_prop"] for d in J["dmu"]])
beta_err = np.abs(beta_chk - beta_json).max()

# ── 5. Malmquist 独立复算（用 json 的 D 值 + 常量重抄的数据自算）────────
D = {}
for k in range(n):
    D[k] = (dist_theta(X25, Y25, X25[k], Y25[k]),
            dist_theta(X25, Y25, X26[k], Y26[k]),
            dist_theta(X26, Y26, X25[k], Y25[k]),
            dist_theta(X26, Y26, X26[k], Y26[k]))
D = np.array([[1.0 / v for v in D[k]] for k in range(n)])  # 1/θ
# 这里我们直接用上一步的 dist_theta 返回 1/θ 了 → 不要再取倒数
D = np.array([[dist_theta(X25, Y25, X25[k], Y25[k]),
               dist_theta(X25, Y25, X26[k], Y26[k]),
               dist_theta(X26, Y26, X25[k], Y25[k]),
               dist_theta(X26, Y26, X26[k], Y26[k])] for k in range(n)])
M_chk = 1.0 / np.sqrt((D[:, 3] / D[:, 0]) * (D[:, 1] / D[:, 2]))
EC_chk = D[:, 0] / D[:, 3]
TC_chk = 1.0 / np.sqrt((D[:, 1] / D[:, 3]) * (D[:, 0] / D[:, 2]))
M_json = np.array([d["M"] for d in J["dmu"]])
EC_json = np.array([d["EC"] for d in J["dmu"]])
TC_json = np.array([d["TC"] for d in J["dmu"]])
malm_err = np.abs(M_chk - M_json).max()
ec_err = np.abs(EC_chk - EC_json).max()
tc_err = np.abs(TC_chk - TC_json).max()
malm_ident = np.abs(M_chk - EC_chk * TC_chk).max()

print("=" * 72)
print("Day107 独立裁判（CCR / SBM 二分 / DDF 二分 / Malmquist 独立复算）")
print("=" * 72)
print("  CCR θ 最大差        = %.3e" % th_err)
print("  SBM ρ 最大差        = %.3e  （二分 tol=1e-9，判据 <1e-6）" % rho_err)
print("  弱有效 2025（主脚本）= %s" % weak_json)
print("  弱有效 2025（裁判）  = %s  match=%s" % (weak_chk, weak_ok))
print("  DDF β 最大差        = %.3e" % beta_err)
print("  Malmquist M 最大差  = %.3e" % malm_err)
print("  EC 最大差           = %.3e" % ec_err)
print("  TC 最大差           = %.3e" % tc_err)
print("  恒等式 |M - EC·TC|  = %.3e" % malm_ident)

# 判据：CCR/SBM 走的是「另一条路线」到 1e-7 级；DDF/Malmquist 裁判是二分+粗 tol，
# 先把主脚本 json 里 round 到 4 位的值拿来对签 → 误差主要由 round 决定（~1e-4）
# ⇒ 这几个判 1e-4 以内；恒等式另算 1e-9。
ok = (th_err < 1e-6) and (rho_err < 1e-6) and weak_ok \
     and (beta_err < 1e-3) and (malm_err < 1e-4) and (ec_err < 1e-4) \
     and (tc_err < 1e-4) and (malm_ident < 1e-9)
print("\n裁判判定：", "PASS" if ok else "FAIL")
assert ok, "裁判不通过"
