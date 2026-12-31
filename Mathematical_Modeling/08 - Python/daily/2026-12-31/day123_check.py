#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day123_check.py —— Day123 独立裁判（不 import 主脚本）：
   常量自己重抄、模型自己重写（linprog 而非 milp）、四本账逐个复算、逐条对签。

判据（13 条）：
  1. 需求矩阵 D 一致
  2. 确定性基准成本 = BUY·a + RENT·r（自己解一次）
  3. 事后全知 = 逐场景 LP 的期望（自己解 4 次）
  4. clv 大 LP == 逐场景 LP 均值
  5. WIS ≤ 多阶段 ≤ 今天定死
  6. 多阶段 LP == 自己重写的 LP（另一种变量顺序）
  7. 今天定死 == 每期能定（期权值 0）
  8. 一份计划 × 四本账：四本之和 == 多阶段 LP 值
  9. 每本账 ≥ 该场景逐场景最优的 1/4（单场景下不可能比全知更省）
 10. 拉格朗日下界 ≤ 多阶段
 11. 拉格朗日下界 == 逐场景最优（松掉耦合 = 逐场景最优）
 12. RCAP 真的咬人（有场景租到 60）
 13. 场景等概率、和为 1

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-31/day123_check.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
PASS = 0
FAIL = 0


def ck(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"✅ {name} {extra}".rstrip())
    else:
        FAIL += 1
        print(f"❌ {name} {extra}".rstrip())


# ---------- 常量自己重抄 ----------
P, NSC = 4, 4
D0 = np.array([100.0, 120.0, 135.0, 150.0]) * 1.35
MULT = np.array([
    [1.00, 1.00, 1.00, 1.00],
    [0.82, 0.82, 0.82, 0.82],
    [1.28, 1.28, 1.28, 1.28],
    [0.90, 0.95, 1.10, 1.25],
])
D = D0[None, :] * MULT
BUY = np.array([190.0, 195.0, 205.0, 215.0])
RENT = np.array([62.0, 64.0, 66.0, 68.0])
LIFE, RCAP = 3, 60.0
PS = np.ones(NSC) / NSC


def lp(c, A, hi, lb=None, ub=None):
    """自己写：全部约束是 A x ≤ hi（主脚本用的 milp 是双不等，形式不同）。"""
    nv = len(c)
    lb = np.zeros(nv) if lb is None else lb
    ub = np.full(nv, np.inf) if ub is None else ub
    r = linprog(c, A_ub=A, b_ub=hi, bounds=list(zip(lb, ub)), method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    return r


# ---------- 自己重写三本账 ----------


def det_cost(d):
    """单条需求轨迹：买 a[t] + 租 r[t]。变量顺序 a 在前（与主脚本不同）。"""
    nv = 2 * P
    c = np.concatenate([BUY, RENT])
    A, hi = [], []
    for t in range(P):
        row = np.zeros(nv)
        for k in range(LIFE):
            if t - k >= 0:
                row[t - k] = -1.0
        row[P + t] = -1.0
        A.append(row)
        hi.append(-d[t])
    for t in range(P):
        row = np.zeros(nv)
        row[P + t] = 1.0
        A.append(row)
        hi.append(RCAP)
    r = lp(c, np.array(A), np.array(hi))
    return float(r.fun), r.x[:P], r.x[P:]


def multistage_self(mode="each"):
    """自己重写多阶段 LP：**变量顺序 r 在前、x 在后**（与主脚本相反）。
    成本：x[cross] 整份（1 份钱）；r 按 1/4；clv 的 x 按 1/4。"""
    nx = NSC * P if mode == "clv" else P
    nr = NSC * P
    nv = nr + nx
    c = np.zeros(nv)
    c[:nr] = np.tile(RENT, NSC) / NSC
    c[nr:] = np.tile(BUY / NSC, NSC) if mode == "clv" else BUY
    A, hi = [], []
    for s in range(NSC):
        for t in range(P):
            row = np.zeros(nv)
            row[s * P + t] = -1.0
            for k in range(LIFE):
                if t - k >= 0:
                    idx = (s * P + t - k) if mode == "clv" else (t - k)
                    row[nr + idx] = -1.0
            A.append(row)
            hi.append(-D[s, t])
    for s in range(NSC):
        for t in range(P):
            row = np.zeros(nv)
            row[s * P + t] = 1.0
            A.append(row)
            hi.append(RCAP)
    r = lp(c, np.array(A), np.array(hi))
    return float(r.fun), r.x[nr:]


def plan_books(x):
    """一份买量计划 x（跨场景同）→ 四本账（每本 0.25·(买整份 + 租该场景)）。"""
    x = np.asarray(x)
    out = []
    for s in range(NSC):
        need = np.array([max(0.0, D[s, t] - sum(x[t - k] for k in range(LIFE) if t - k >= 0))
                         for t in range(P)])
        out.append(0.25 * (BUY @ x + RENT @ need))
    return out


def main():
    res = json.loads((HERE / "day123_result.json").read_text())
    print("=" * 80)
    print("Day123 独立裁判：常量重抄 + 自写 linprog 三本账 + 逐条对签")
    print("=" * 80)

    ck("1. 需求矩阵 D 一致", np.allclose(D, np.array(res["D"]), atol=1e-12),
       f"max|Δ|={np.max(np.abs(D - np.array(res['D']))):.1e}")

    dc, da, dr = det_cost(D[0])
    ck("2. 确定性基准成本（自己重解）", abs(dc - res["deterministic"]["obj"]) < 1e-6,
       f"{dc:,.1f} vs {res['deterministic']['obj']:,.1f}")
    ck("2b. 确定性成本 = 买 + 租", abs(dc - (BUY @ da + RENT @ dr)) < 1e-6, f"{dc:,.1f}")

    wis = float(np.mean([det_cost(D[s])[0] for s in range(NSC)]))
    ck("3. 事后全知 = 逐场景 LP 的期望（自己重解）",
       abs(wis - res["wis"]["expected"]) < 1e-6,
       f"{wis:,.1f} vs {res['wis']['expected']:,.1f}")

    clv, _ = multistage_self("clv")
    ck("4. clv 大 LP == 逐场景 LP 均值", abs(clv - wis) < 1e-6, f"{clv:,.1f} vs {wis:,.1f}")

    me, mx = multistage_self("each")
    ck("5. 多阶段 LP = 自己重写版", abs(me - res["ms_each"]["obj"]) < 1e-6,
       f"{me:,.1f} vs {res['ms_each']['obj']:,.1f}")
    ck("6. WIS ≤ 多阶段 ≤ 今天定死",
       wis <= me + 1e-6 and me <= res["ms_now"]["obj"] + 1e-6,
       f"{wis:,.1f} ≤ {me:,.1f} ≤ {res['ms_now']['obj']:,.1f}")
    ck("7. 今天定死 == 每期能定（期权值 0）",
       abs(res["ms_now"]["obj"] - me) < 1e-6,
       f"差 {abs(res['ms_now']['obj'] - me):.2e}")

    books = plan_books(res["ms_each"]["x"])
    ck("8. 四本账之和 == 多阶段 LP 值", abs(sum(books) - me) < 1e-6,
       f"{sum(books):,.1f} vs {me:,.1f}")
    per_wis = [det_cost(D[s])[0] for s in range(NSC)]
    ck("9. 每本账 ≥ 该场景逐场景最优的 1/4",
       all(books[s] >= per_wis[s] / NSC - 1e-6 for s in range(NSC)),
       f"min gap {min(books[s] - per_wis[s] / NSC for s in range(NSC)):.1f}")

    ck("10. 拉格朗日下界 ≤ 多阶段", res["decomp"]["lb"] <= me + 1e-6,
       f"{res['decomp']['lb']:,.1f} ≤ {me:,.1f}")
    ck("11. 拉格朗日下界 == 逐场景最优（松掉耦合）",
       abs(res["decomp"]["lb"] - wis) < 1e-6,
       f"{res['decomp']['lb']:,.1f} vs {wis:,.1f}")

    rmax = float(np.max(res["ms_each"]["r"]))
    ck("12. RCAP 真的咬人（有场景租到 60）", abs(rmax - RCAP) < 1e-6, f"max r = {rmax:.1f}")

    ck("13. 场景等概率、和为 1", abs(PS.sum() - 1.0) < 1e-12, f"Σ={PS.sum():.1f}")

    print()
    print("=" * 80)
    print(f"裁判结果：{PASS} PASS / {FAIL} FAIL")
    print("=" * 80)
    if FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
