#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
subject : mathematical-modeling
level   : L10 检验（独立裁判：不复用主脚本任何函数、常量重抄）
anchor  : Learning_Roadmap · L10 结果校验
goal    : 用「另一条路」重算 Day109 的四个数，看主脚本对不对：
          ① 基准 LP 净现值 → 用**独立的方程组 + 另一套写法**（把 x 的 12×5 直接把整块 cap 当上限，别的约束照写）
          ② 影子价 → 用**有限差分**（配额 +1 m³ 重解 − 原值）而不是读 marginal
          ③ 「逐年不降」不花钱 / 「≤生长量」更松 → 差分重算
          ④ MILP 不可行 / 空转 → 独立复算
          并打印 max|差|；

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-17/day109_check.py"
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
T0 = time.time()

# ── 常量重抄（不 import 主脚本）──
P, N = 5, 12
SEED = 20261217
rng = np.random.default_rng(SEED)
area = rng.uniform(40, 260, N).round(1)
age0 = np.concatenate([rng.integers(8, 22, 6), rng.integers(45, 62, 6)])
rng.shuffle(age0)
stock = rng.uniform(90, 210, N).round(1)
fert = rng.uniform(0.70, 0.95, N).round(3)
PRICE, HC, IMP, DISC, GMAX = 720.0, 95.0, 12000.0, 0.02, 9.5
QUOTA0 = 9600.0
CAP = (stock * area).round(1)


def grow(a):
    x = np.exp(-(a - 30.0) / 12.0)
    return GMAX * 4.0 * x / (1.0 + x) ** 2


# ── 独立写法：变量顺序 x[i][t] → 0..59, y[i][t] → 60..119（同顺序但代码独立重写）──
nvar = 2 * N * P


def xi(i, t):
    return i * P + t


def yi(i, t):
    return N * P + i * P + t


c = np.zeros(nvar)
for i in range(N):
    for t in range(P):
        w = (1.0 + DISC) ** (-t)
        c[xi(i, t)] = -(PRICE - HC) * w
        c[yi(i, t)] = IMP * w

A, b = [], []
for i in range(N):
    for t in range(P):
        row = np.zeros(nvar); row[xi(i, t)] = 1.0; A.append(row); b.append(CAP[i])
for t in range(P):
    row = np.zeros(nvar)
    for i in range(N):
        row[xi(i, t)] = 1.0
    A.append(row); b.append(QUOTA0)
for i in range(N):
    for t in range(P):
        row = np.zeros(nvar); row[yi(i, t)] = 1.0
        for s in range(t):
            row[xi(i, s)] = -1.0 / stock[i]
        A.append(row); b.append(0.0)
for i in range(N):
    for t in range(P):
        row = np.zeros(nvar); row[yi(i, t)] = 1.0; A.append(row); b.append(area[i])
A = np.array(A); b = np.array(b)


def lp_solve(quota_vec):
    bb = b.copy()
    q0 = N * P
    for t in range(P):
        bb[q0 + t] = quota_vec[t]
    r = linprog(c, A_ub=A, b_ub=bb, bounds=[(0, None)] * nvar, method="highs")
    return (-r.fun if r.success else None), r


z_lp, r0 = lp_solve(np.full(P, QUOTA0))
print("== 独立裁判 Day109 ==")
print(f"[A] 基准 LP 净现值（独立重写）= {z_lp:,.2f}")

# [B] 影子价用有限差分（+1 m³）而不是读 marginal
fd = []
for t in range(P):
    q = np.full(P, QUOTA0); q[t] += 1.0
    zt, _ = lp_solve(q)
    fd.append(zt - z_lp)
print("[B] 影子价（有限差分 +1 m³）= ", [round(v, 2) for v in fd])
print("    理论 (720−95)/1.02^t      = ", [round((PRICE - HC) / 1.02 ** t, 2) for t in range(P)])
print(f"    max|FD−理论| = {max(abs(fd[t] - (PRICE - HC) / 1.02 ** t) for t in range(P)):.2e}")

# [C] 「逐年不降」独立差分：加 4 条 x_{t+1} − x_t ≥ 0
rows, bb2 = [], b.copy()
for t in range(P - 1):
    row = np.zeros(nvar)
    for i in range(N):
        row[xi(i, t + 1)] = 1.0; row[xi(i, t)] = -1.0
    rows.append(-row)   # ≤ 形式：x_t − x_{t+1} ≤ 0
A2 = np.vstack([A, np.array(rows)]); b2 = np.concatenate([bb2, np.zeros(P - 1)])
r2 = linprog(c, A_ub=A2, b_ub=b2, bounds=[(0, None)] * nvar, method="highs")
print(f"[C] 「逐年不降」加进去：{(-r2.fun):,.2f}（差 {-r2.fun - z_lp:+,.2f}）")

# [D] 「≤ 生长量」独立
grow_yr = np.array([sum(area[i] * grow(age0[i] + t) for i in range(N)) for t in range(P)])
bb3 = b.copy(); q0 = N * P
for t in range(P):
    bb3[q0 + t] = grow_yr[t]
r3 = linprog(c, A_ub=A, b_ub=bb3, bounds=[(0, None)] * nvar, method="highs")
print(f"[D] 「≤ 生长量」：{(-r3.fun):,.2f}（差 {-r3.fun - z_lp:+,.2f}）；采伐量 "
      f"{np.round(r3.x[:N*P].reshape(N, P).sum(0), 1).tolist()}")
print(f"    生长量 = {np.round(grow_yr, 1).tolist()}")

# [E] MILP 复算（整块），独立用另一套 —— 直接把「整块」写成「x ∈ {0, cap}」的 0-1
nb = N * P
nv2 = nvar + nb
c2 = np.zeros(nv2); c2[:nvar] = c
A3 = np.zeros((A.shape[0] + nb + N, nv2)); A3[:A.shape[0], :nvar] = A
b3 = np.concatenate([b, np.zeros(nb + N)])
k0 = A.shape[0]
for k in range(nb):
    A3[k0 + k, k] = 1.0; A3[k0 + k, nvar + k] = -CAP[k // P]
for i in range(N):
    for t in range(P):
        A3[k0 + nb + i, nvar + i * P + t] = 1.0
integ = np.zeros(nv2, dtype=int); integ[nvar:] = 1
ub = np.concatenate([np.repeat(CAP, P), np.tile(area, P), np.ones(nb)])
rm = milp(c=c2, integrality=integ, bounds=Bounds(np.zeros(nv2), ub),
          constraints=LinearConstraint(A3, -np.inf, b3))
print(f"[E] MILP(≤配额) 可行 {rm.success}；净现值 {-rm.fun:,.2f}")
# 「每年出材 = 配额」等式下的 MILP：复算「不可行」
Aeq = np.zeros((P, nv2)); beq = np.full(P, QUOTA0)
for t in range(P):
    for i in range(N):
        Aeq[t, xi(i, t)] = 1.0
rm_eq = milp(c=c2, integrality=integ, bounds=Bounds(np.zeros(nv2), ub),
             constraints=[LinearConstraint(A3, -np.inf, b3), LinearConstraint(Aeq, beq, beq)])
print(f"[E2] MILP(=配额) 可行 {rm_eq.success}  q（=配额不可行 ⇒ 整块凑不出 9600）")

# [F] 与主脚本 json 对比
js = json.loads((HERE / "day109_result.json").read_text(encoding="utf-8"))
d1 = abs(js["z_lp"] - z_lp)
d2 = max(abs(js["qprices"][t] - fd[t]) for t in range(P))
d3 = abs(js["z_nondecr"] - (-r2.fun))
d4 = abs(js["z_grow"] - (-r3.fun))
print("\n[F] 与主脚本 json 的差：")
print(f"  z_lp          差 {d1:.3e}")
print(f"  qprices       差 {d2:.3e}")
print(f"  「逐年不降」差 {d3:.3e}")
print(f"  「≤ 生长量」差 {d4:.3e}")
print(f"  MILP 空转一致 ", abs(js["z_ip_le"]) < 1e-6 and abs(rm.fun) < 1e-6)
print(f"  MILP(=配额) 不可行一致 ", (not rm_eq.success) == (not js["feas_ip_eq"]))
assert d1 < 1e-6 * max(1, abs(z_lp)) and d2 < 1e-6 and d3 < 1e-6 and d4 < 1e-6
assert (not rm_eq.success) == (not js["feas_ip_eq"]) and rm.success == js["feas_ip_le"]
print(f"\n裁判通过（耗时 {time.time() - T0:.2f} s）")
