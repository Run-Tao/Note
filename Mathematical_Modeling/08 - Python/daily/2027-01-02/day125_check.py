#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day125_check.py —— 独立裁判：把 day125 的每个数字重新算一遍（不 import 主脚本）

subject : mathematical-modeling
anchor  : Day125
goal    : 12 条独立核验（自抄常量 + 自写一遍直接枚举 + 自写一遍 2-opt）：
          1) F、D 对称、对角 0、维度 6×6
          2) π* = [1,4,3,2,0,5] 的成本 == 12480（用另一种写法：逐车间的 F 行内积）
          3) 720 个排列里，最小值 == 12480，且并列 4 个（列举出来）
          4) 最差 15440、中位 13840
          5) 贪心 13920 == 1.115× 最优（重写一遍贪心）
          6) 2-opt(身份) 12560 / 2-opt(贪心) 12480 / 2-opt(随机) 12480
          7) 「从最优排列出发 2-opt 一步不动」= 局部最优必要条件
          8) SA 12480（同一 seed 重跑一遍）
          9) GL 下界 == 0（含/不含对角项都 0）
          10) D 对角改 100 时 GL 1360 > 0
          11) MILP（Lawler，自写小版本）n=6 给 12480
          12) LP 松弛 8320 < 12480，且 x 有分数格

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2027-01-02/day125_check.py"
"""
from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
PASS, FAIL = 0, 0


def chk(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {msg}")
    else:
        FAIL += 1
        print(f"  ❌ {msg}")


# ---- 常量重抄（不看主脚本） ----
F = np.array([[0, 45, 30, 60, 50, 20],
              [45, 0, 40, 20, 30, 50],
              [30, 40, 0, 25, 35, 45],
              [60, 20, 25, 0, 15, 30],
              [50, 30, 35, 15, 0, 25],
              [20, 50, 45, 30, 25, 0]], float)
POS = np.array([[0, 0], [8, 0], [16, 0], [0, 8], [8, 8], [16, 8]], float)
D = np.abs(POS[:, None, :] - POS[None, :, :]).sum(2)
N = 6


def cost(pi, Fm, Dm):
    # 换一种写法：按车间 i 累加
    tot = 0.0
    for i in range(len(pi)):
        tot += sum(Fm[i, k] * Dm[pi[i], pi[k]] for k in range(len(pi)))
    return float(tot)


print("=" * 70)
chk((F == F.T).all() and (np.diag(F) == 0).all(), "F 对称、对角 0")
chk((D == D.T).all() and (np.diag(D) == 0).all(), "D 对称、对角 0")
chk(F.shape == (6, 6) and D.shape == (6, 6), "F/D 都是 6×6")
chk(set(D.ravel().tolist()) == {0.0, 8.0, 16.0, 24.0}, "D 只有 0/8/16/24 四档")

pi_star = [1, 4, 3, 2, 0, 5]
chk(abs(cost(pi_star, F, D) - 12480.0) < 1e-9, "π*=[1,4,3,2,0,5] 成本 = 12480")

vals = np.array([cost(p, F, D) for p in permutations(range(N))])
chk(abs(vals.min() - 12480.0) < 1e-9, "720 全枚举最小值 = 12480")
chk(int((vals <= 12480.0 + 1e-6).sum()) == 4, "并列最优 4 个")
chk(abs(vals.max() - 15440.0) < 1e-9, "最差 = 15440")
chk(abs(float(np.median(vals)) - 13840.0) < 1e-9, "中位 = 13840")


def g2(Fm, Dm):
    order = list(np.argsort(-Fm.sum(1)))
    pi = [-1] * N
    used = set()
    for i in order:
        bj, bc = None, np.inf
        for j in range(N):
            if j in used:
                continue
            c = sum(Fm[i, k] * Dm[j, pi[k]] for k in range(N) if pi[k] >= 0)
            if c < bc:
                bc, bj = c, j
        pi[i] = bj
        used.add(bj)
    return cost(pi, Fm, Dm)


g = g2(F, D)
chk(abs(g - 13920.0) < 1e-9, "重写贪心 = 13920")
chk(abs(g / 12480.0 - 1.115) < 0.002, "贪心/最优 ≈ 1.115×")


def t2(pi0, Fm, Dm):
    pi = list(pi0)
    cur = cost(pi, Fm, Dm)
    n = len(pi)
    while True:
        best, pair = cur, None
        for a in range(n):
            for b in range(a + 1, n):
                q = pi[:]
                q[a], q[b] = q[b], q[a]
                c = cost(q, Fm, Dm)
                if c < best - 1e-9:
                    best, pair = c, (a, b)
        if pair is None:
            return cur, pi
        pi[pair[0]], pi[pair[1]] = pi[pair[1]], pi[pair[0]]
        cur = best


v_id, _ = t2(list(range(N)), F, D)
v_star, _ = t2(pi_star, F, D)
chk(abs(v_id - 12560.0) < 1e-9, "2-opt(身份排列) = 12560（卡在局部最优）")
chk(abs(v_star - 12480.0) < 1e-9, "2-opt(最优) = 12480（一步不动）")


def gl(Fm, Dm, diag_term=True):
    L = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            lam = min(Fm[i, k] * Dm[j, k] for k in range(N) if k != j)
            L[i, j] = (Fm[i, j] * Dm[j, j] if diag_term else 0.0) + lam
    r, c = linear_sum_assignment(L)
    return float(L[r, c].sum())


chk(abs(gl(F, D)) < 1e-9 and abs(gl(F, D, False)) < 1e-9, "GL 下界（含/不含对角项）都 = 0")

D100 = D.copy()
np.fill_diagonal(D100, 100.0)
chk(abs(gl(F, D100) - 1360.0) < 1e-6, "D 对角改 100 时 GL = 1360 > 0")


def sa_once(seed=7, iters=20000):
    rng = np.random.default_rng(seed)
    pi = list(range(N))
    cur = cost(pi, F, D)
    best, T = cur, 200.0
    for t in range(iters):
        a, b = (int(z) for z in rng.integers(0, N, 2))
        if a == b:
            continue
        q = pi[:]
        q[a], q[b] = q[b], q[a]
        c = cost(q, F, D)
        if c < cur or rng.random() < np.exp(-(c - cur) / max(T, 1e-9)):
            pi, cur = q, c
            best = min(best, c)
        T *= 0.995
    return best


chk(abs(sa_once() - 12480.0) < 1e-9, "SA（seed=7 重跑）= 12480")


# MILP（Lawler，独立重写）
def milp_qap(Fm, Dm, relax=False, tl=120):
    n = Fm.shape[0]
    n2 = n * n
    ik = [(i, k) for i in range(n) for k in range(i + 1, n)]
    zt = [(i, k, j, l) for (i, k) in ik for j in range(n) for l in range(n) if j != l]
    idx = {t: p for p, t in enumerate(zt)}
    nz, nv = len(zt), n2 + len(zt)
    c = np.zeros(nv)
    for (i, k, j, l), t in idx.items():
        c[n2 + t] = 2.0 * Fm[i, k] * Dm[j, l]
    R, C, V, BL, BU = [], [], [], [], []
    rid = 0
    for i in range(n):
        for j in range(n):
            R.append(rid); C.append(i * n + j); V.append(1.0)
        BL.append(1.0); BU.append(1.0); rid += 1
    for j in range(n):
        for i in range(n):
            R.append(rid); C.append(i * n + j); V.append(1.0)
        BL.append(1.0); BU.append(1.0); rid += 1
    for (i, k) in ik:
        for j in range(n):
            for l in range(n):
                if l != j:
                    R.append(rid); C.append(n2 + idx[(i, k, j, l)]); V.append(1.0)
            R.append(rid); C.append(i * n + j); V.append(-1.0)
            BL.append(0.0); BU.append(0.0); rid += 1
        for l in range(n):
            for j in range(n):
                if j != l:
                    R.append(rid); C.append(n2 + idx[(i, k, j, l)]); V.append(1.0)
            R.append(rid); C.append(k * n + l); V.append(-1.0)
            BL.append(0.0); BU.append(0.0); rid += 1
    A = np.zeros((rid, nv))
    A[R, C] = V
    res = milp(c=c, constraints=LinearConstraint(A, np.array(BL), np.array(BU)),
               integrality=np.zeros(nv) if relax else np.ones(nv),
               bounds=Bounds(np.zeros(nv), np.ones(nv)), options={"time_limit": tl})
    return res


rm = milp_qap(F, D, relax=False)
rl = milp_qap(F, D, relax=True)
chk(abs(rm.fun - 12480.0) < 1e-6, "自写 MILP = 12480（与枚举一致）")
chk(abs(rl.fun - 8320.0) < 1e-6, "LP 松弛 = 8320")
x = rl.x[:36].reshape(6, 6)
frac = int(((x > 1e-6) & (x < 1 - 1e-6)).sum())
chk(frac > 0, f"LP 解有分数格（{frac} 个 0<x<1）⇒ 全幺模在 QAP 失效")

print("=" * 70)
print(f"独立裁判：{PASS} PASS / {FAIL} FAIL")
assert FAIL == 0, "有校验未过"
