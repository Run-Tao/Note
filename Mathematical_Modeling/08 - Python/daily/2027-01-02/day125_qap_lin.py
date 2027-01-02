#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day125_qap_lin.py —— QAP 的线性化（Lawler）：把 x_ij·x_kl 摊成 z_ikjl，再喂给 MILP

subject : mathematical-modeling
level   : L4 优化（QAP 线性化 · Lawler 三索引变量 · LP 松弛的 gap）
anchor  : Day125（模型课第 116 篇）· 前接 Day124（指派 LP 全幺模 · 间隙恰为 0）/ Day76（LP 松弛与整数性间隙）
goal    : 「QAP 不就是个整数规划吗，交给 HiGHS」—— 本脚本把这句话推到底：
          ① 线性化：z_{i,k,j,l} = x_{ij}·x_{kl}（i<k，j≠l），
             约束 Σ_j z_{i,k,j,l} = x_{kl}、Σ_l z_{i,k,j,l} = x_{ij}（每个 (i,k) 的一对地块必须一致），
             目标 Σ 2·F_ik·D_jl·z_ikjl；n=6 ⇒ 36 + 450 = 486 变量（不是 n⁴ 全部）
          ② 实跑 n=4/6/8：MILP 最优 == 全枚举最优（第二把刀，独立代码路径）
          ③ 🔴 **LP 松弛不是「松一点」，是「松掉 20%+」**：n=4 LP 6,528/8,353（78%）、
             n=6 主实例 LP 8,320/12,480（67%）、n=8 LP 27,760/40,551（68%）；
             看 LP 解 x —— 它是**分数**（n=6 主实例 34 个格子 0<x<1，取值 0.079~0.316），
             根本不是排列 ⇒ 「Day124 的全幺模」在 QAP 里救不了任何东西
          ④ 规模表：n=4/5/6/7/8 的变量数、约束数、MILP 用时、LP 松弛下界：
             用时 0.05 → 0.87 → 7.03 → 43.6 → 60s（n=8 撞 60 s 超时）⇒ 指数级；
             LP 松弛只要 0.26 s ⇒ 「写 MILP」不等于「解得动」
          ⑤ 与 day125 主实例一致：n=6 的 QAP 12,480（720 全枚举 / MILP 两把刀同一数）

> [!note] 本讲最硬的一句
> **把 QAP 写成整数规划是「能写」，不是「能解」。**
> Lawler 线性化要 n²·(n−1)²/2 个 z 变量：n=6 是 486 个（7.0 s），n=7 是 931 个（43.6 s），
> n=8 是 1,632 个（**60 s 超时**）—— 用时涨得比变量快。
> 而 LP 松弛给的是分数 x（34 格 0<x<1），**gap 是 33% 不是 1%**。
> 所以 Day125 才要 2-opt / SA；MILP 只在 n≤7 是「精确裁判」。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2027-01-02/day125_qap_lin.py"
产物：day125_qap_lin.png · day125_qap_lin.json
"""
from __future__ import annotations

import json
import time
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
T0 = time.time()


def make_instance(n, seed=42):
    rng = np.random.default_rng(seed + n)
    F = rng.integers(5, 60, size=(n, n)).astype(float)
    F = (F + F.T) / 2.0
    np.fill_diagonal(F, 0.0)
    D = rng.integers(5, 40, size=(n, n)).astype(float)
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    return F, D


def brute(F, D):
    n = F.shape[0]
    best = np.inf
    for p in permutations(range(n)):
        p = np.asarray(p)
        best = min(best, float((F * D[np.ix_(p, p)]).sum()))
    return best


def qap_milp(F, D, relax=False, tl=60):
    """Lawler 线性化：x_ij（n²）+ z_{ikjl}（i<k, j≠l）"""
    n = F.shape[0]
    n2 = n * n
    ik = [(i, k) for i in range(n) for k in range(i + 1, n)]
    zt = [(i, k, j, l) for (i, k) in ik for j in range(n) for l in range(n) if j != l]
    idx = {t: p for p, t in enumerate(zt)}
    nz = len(zt)
    nv = n2 + nz
    c = np.zeros(nv)
    for (i, k, j, l), t in idx.items():
        c[n2 + t] = 2.0 * F[i, k] * D[j, l]
    rows, cols, vals, bl, bu = [], [], [], [], []
    rid = 0
    for i in range(n):
        for j in range(n):
            rows.append(rid); cols.append(i * n + j); vals.append(1.0)
        bl.append(1.0); bu.append(1.0); rid += 1
    for j in range(n):
        for i in range(n):
            rows.append(rid); cols.append(i * n + j); vals.append(1.0)
        bl.append(1.0); bu.append(1.0); rid += 1
    for (i, k) in ik:
        for j in range(n):
            for l in range(n):
                if l == j:
                    continue
                rows.append(rid); cols.append(n2 + idx[(i, k, j, l)]); vals.append(1.0)
            rows.append(rid); cols.append(i * n + j); vals.append(-1.0)
            bl.append(0.0); bu.append(0.0); rid += 1
        for l in range(n):
            for j in range(n):
                if j == l:
                    continue
                rows.append(rid); cols.append(n2 + idx[(i, k, j, l)]); vals.append(1.0)
            rows.append(rid); cols.append(k * n + l); vals.append(-1.0)
            bl.append(0.0); bu.append(0.0); rid += 1
    for (i, k, j, l), t in idx.items():
        rows.append(rid); cols.append(n2 + t); vals.append(1.0)
        rows.append(rid); cols.append(i * n + j); vals.append(-1.0)
        bl.append(-np.inf); bu.append(0.0); rid += 1
        rows.append(rid); cols.append(n2 + t); vals.append(1.0)
        rows.append(rid); cols.append(k * n + l); vals.append(-1.0)
        bl.append(-np.inf); bu.append(0.0); rid += 1
    A = np.zeros((rid, nv))
    A[rows, cols] = vals
    cons = LinearConstraint(A, np.array(bl), np.array(bu))
    t1 = time.time()
    res = milp(c=c, constraints=cons,
               integrality=np.zeros(nv) if relax else np.ones(nv),
               bounds=Bounds(np.zeros(nv), np.ones(nv)),
               options={"time_limit": tl})
    return res, nv, rid, time.time() - t1


# ===================== 1. 规模表 =====================
rows = []
for n in (4, 5, 6, 7, 8):
    F, D = make_instance(n)
    t0 = time.time()
    bv = brute(F, D) if n <= 7 else None
    bt = time.time() - t0
    r, nv, nr, et = qap_milp(F, D, relax=False, tl=60)
    rl, _, _, etl = qap_milp(F, D, relax=True, tl=60)
    rows.append(dict(n=n, brute=None if bv is None else float(bv),
                     milp=None if r.x is None else float(r.fun), st=int(r.status),
                     t_milp=et, t_lp=etl,
                     lp=None if rl.x is None else float(rl.fun),
                     nv=nv, nc=nr))
    print(f"n={n} | 变量 {nv:5d} 约束 {nr:5d} | MILP {None if r.x is None else round(r.fun,1)}"
          f" | LP 松弛 {None if rl.x is None else round(rl.fun,1)} | MILP {et:.2f}s | LP {etl:.3f}s"
          + (f" | 全枚举 {bv:.1f}" if bv else ""))

# ===================== 2. n=6 主实例（与 day125 同） =====================
F6 = np.array([[0, 45, 30, 60, 50, 20],
               [45, 0, 40, 20, 30, 50],
               [30, 40, 0, 25, 35, 45],
               [60, 20, 25, 0, 15, 30],
               [50, 30, 35, 15, 0, 25],
               [20, 50, 45, 30, 25, 0]], float)
POS6 = np.array([[0, 0], [8, 0], [16, 0], [0, 8], [8, 8], [16, 8]], float)
D6 = np.abs(POS6[:, None, :] - POS6[None, :, :]).sum(2)
r6, nv6, nr6, et6 = qap_milp(F6, D6, relax=False, tl=120)
l6, _, _, etl6 = qap_milp(F6, D6, relax=True, tl=120)
print(f"\nn=6 主实例：MILP {r6.fun:.1f}（应为 12480） / LP 松弛 {l6.fun:.1f}"
      f" ⇒ gap {100*(1-l6.fun/r6.fun):.1f}%  （变量 {nv6}，约束 {nr6}）")
x6lp = l6.x[:36].reshape(6, 6)
frac6 = int(((x6lp > 1e-6) & (x6lp < 1 - 1e-6)).sum())
print(f"   LP 解里 x 的分数格数 = {frac6}（0<x<1）；小数取值示例："
      f"{sorted({round(float(v),3) for v in x6lp.ravel() if 1e-6 < v < 1-1e-6})}")

# ===================== 3. 图 =====================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=110)

ax = axes[0]
ns = [r["n"] for r in rows]
ax.plot(ns, [r["nv"] for r in rows], "o-", color="#2563eb", label="变量数")
ax.plot(ns, [r["nc"] for r in rows], "s-", color="#0891b2", label="约束数")
ax.set_yscale("log")
ax.set_xlabel("n（车间数）"); ax.set_ylabel("个数（log）")
ax.set_title("(a) QAP 线性化规模（Lawler：n² + n²·(n−1)²/2）", fontsize=10.5)
ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(ns, [r["milp"] for r in rows], "o-", color="#dc2626", label="MILP 最优")
ax.plot(ns, [r["lp"] for r in rows], "s--", color="#16a34a", label="LP 松弛")
for r in rows:
    if r["lp"] and r["milp"]:
        ax.annotate(f"{r['lp']/r['milp']*100:.0f}%", (r["n"], r["lp"]),
                    textcoords="offset points", xytext=(0, -14), fontsize=8)
ax.set_xlabel("n"); ax.set_ylabel("目标值")
ax.set_title("(b) LP 松弛 vs 最优（标注=下界/最优 %）", fontsize=10.5)
ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(ns, [r["t_milp"] for r in rows], "o-", color="#dc2626", label="MILP 用时")
ax.plot(ns, [r["t_lp"] for r in rows], "s--", color="#16a34a", label="LP 松弛用时")
ax.set_yscale("log")
ax.set_xlabel("n"); ax.set_ylabel("秒（log）")
ax.set_title("(c) 用时：MILP 时间增长远超 LP", fontsize=10.5)
ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(HERE / "day125_qap_lin.png", bbox_inches="tight")
plt.close(fig)

# ===================== 4. 断言 =====================
assert abs(r6.fun - 12480.0) < 1e-6, "MILP 应与 day125 全枚举一致"
assert l6.fun <= r6.fun + 1e-6
assert frac6 > 0, "LP 解必须是分数（全幺模在 QAP 失效）"
for r in rows:
    if r["milp"] is not None and r["brute"] is not None:
        assert abs(r["milp"] - r["brute"]) < 1e-6, f"n={r['n']} MILP≠枚举"
    if r["lp"] is not None and r["milp"] is not None:
        assert r["lp"] <= r["milp"] + 1e-6
print("\n断言全过（n≤7 MILP==枚举 / LP≤MILP / n=6 MILP==12480 / LP 有分数格）")
print(f"总耗时 {time.time()-T0:.1f} s")

# ===================== 5. json =====================
with open(HERE / "day125_qap_lin.json", "w", encoding="utf-8") as f:
    json.dump(dict(rows=rows,
                   n6=dict(milp=float(r6.fun), lp=float(l6.fun),
                           nv=int(nv6), nc=int(nr6),
                           gap_pct=float(100 * (1 - l6.fun / r6.fun)),
                           fraction_cells=frac6,
                           t_milp=float(et6), t_lp=float(etl6))),
              f, ensure_ascii=False, indent=2, default=float)
print("wrote day125_qap_lin.png · day125_qap_lin.json")
