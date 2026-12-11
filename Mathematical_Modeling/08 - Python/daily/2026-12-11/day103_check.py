# -*- coding: utf-8 -*-
"""
【裁判 · 独立复核】Day103 双层规划 + 整数下层 —— 云溪县 30 个林班

【subject】mathematical-modeling
【level】L8 算法（裁判：不复用主脚本任何函数，用另一种算法重算）
【anchor】Day103 主脚本 day103_bilevel_ilp.py
【goal】用**位掩码暴力**独立重算三件事，与主脚本对签：
        ① 29,791 个额度格点里，F 的最大值究竟是哪一个数、平台有多大；
        ② 主脚本报的方案，用它自己算的 NTU 复核 F；
        ③ 下层 LP 间隙的「性价比切一刀」解释是否正确。
        主脚本用「前缀最大」，这里用「排序后逐档 max(C[:, :a+1])」；两者算错了会差很远。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-11/day103_check.py"
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
T0 = time.time()

# ---- 常数：从主脚本 json 的 meta 读不出来 ⇒ 这里**重新抄一遍**，抄错就对不上，这本身就是检验
SEED, NB, STEP, AMAX = 20261211, 10, 100.0, 30
RED_S, RED_M, TR_UP, TAU = 1.05, 1.45, 0.80, 0.25
FEE, DOSE, PEN_RED = 0.05, 0.25, 120.0
NAT = np.array([0.45, 0.85, 0.60])

rng = np.random.default_rng(SEED)
area = np.round(rng.uniform(80, 320, 3 * NB), 0)
price = np.round(rng.uniform(0.30, 0.90, 3 * NB), 2)
sed = np.round(rng.uniform(1.5, 6.0, 3 * NB), 2)
src = np.repeat([0, 1, 2], NB)
profit = np.round(area * price, 3)
silt = np.round(area * sed / 1000.0, 4)


def table(k):
    """水源 k 的 1024 个方案：(面积, 利润, 泥沙, 掩码)。"""
    idx = np.where(src == k)[0]
    rows = []
    for m in range(1 << NB):
        sel = np.array([(m >> b) & 1 for b in range(NB)], dtype=float)
        rows.append((area[idx] @ sel, profit[idx] @ sel, silt[idx] @ sel, m))
    A = np.array([r[0] for r in rows])
    P = np.array([r[1] for r in rows])
    D = np.array([r[2] for r in rows])
    return A, P, D, np.arange(1 << NB)


def best_at(A, P, D, a):
    """额度 a 档下的最大利润（暴力：先筛可行、再取 max），返回 (利润, 掩码, 面积, 泥沙)。"""
    ok = A <= a * STEP + 1e-9
    if not ok.any():
        return 0.0, -1, 0.0, 0.0
    i = int(np.argmax(np.where(ok, P, -np.inf)))
    return float(P[i]), int(i), float(A[i]), float(D[i])


def main():
    T = [table(k) for k in range(3)]
    lv = [[best_at(T[k][0], T[k][1], T[k][2], a) for a in range(AMAX + 1)] for k in range(3)]

    best = (-np.inf, None)
    n_opt, plat = 0, []
    for a0 in range(AMAX + 1):
        for a1 in range(AMAX + 1):
            for a2 in range(AMAX + 1):
                p0, m0, _, d0 = lv[0][a0]
                p1, m1, _, d1 = lv[1][a1]
                p2, m2, _, d2 = lv[2][a2]
                s = NAT[0] + TAU * d0
                mm = NAT[1] + TAU * d1 + TR_UP * TAU * d0
                y = NAT[2] + TAU * d2 + TR_UP * TAU * d1
                inc2 = (s - NAT[0]) ** 2 + (mm - NAT[1]) ** 2 + (y - NAT[2]) ** 2
                pen = max(0.0, s - RED_S) + max(0.0, mm - RED_M)
                F = FEE * (p0 + p1 + p2) - DOSE * inc2 - PEN_RED * pen
                if F > best[0] + 1e-9:
                    best = (F, (a0, a1, a2, p0 + p1 + p2, s, mm, y))
                    n_opt = 1
                    plat = [(a0, a1, a2)]
                elif abs(F - best[0]) <= 1e-4:
                    n_opt += 1
                    plat.append((a0, a1, a2))
    Fmax, info = best
    a0, a1, a2, wood, s, mm, y = info
    print(f"[裁判] 暴力 31³ 网格：F* = {Fmax:.6f} @ A=({a0 * STEP:.0f},{a1 * STEP:.0f},{a2 * STEP:.0f})，"
          f"最优平台 {n_opt} 格；wood={wood:.3f}；NTU=({s:.4f},{mm:.4f},{y:.4f})")

    # 用掩码方案独立复算 F（不用 lv 里缓存的利润）
    sel = []
    for k in range(3):
        m = lv[k][[a0, a1, a2][k]][1]
        sel.append([(m >> b) & 1 for b in range(NB)])
    x = np.concatenate([np.array(v, float) for v in sel])
    wood2 = float(profit @ x)
    dd = np.array([silt[src == k] @ x[src == k] for k in range(3)])
    s2 = NAT[0] + TAU * dd[0]
    m2 = NAT[1] + TAU * dd[1] + TR_UP * TAU * dd[0]
    y2 = NAT[2] + TAU * dd[2] + TR_UP * TAU * dd[1]
    inc2 = (s2 - NAT[0]) ** 2 + (m2 - NAT[1]) ** 2 + (y2 - NAT[2]) ** 2
    pen = max(0.0, s2 - RED_S) + max(0.0, m2 - RED_M)
    F2 = FEE * wood2 - DOSE * inc2 - PEN_RED * pen
    print(f"[裁判] 掩码复算：F = {F2:.6f}（差 {abs(F2 - Fmax):.2e}），wood = {wood2:.3f}，"
          f"省额度角总额度 = {(a0 + a1 + a2) * STEP:.0f} 公顷")
    assert abs(F2 - Fmax) < 1e-9

    # 下层 LP 间隙：「性价比切一刀」的解释
    A_star = np.array([a0, a1, a2]) * STEP
    cuts, lp_val, ip = [], 0.0, 0.0
    for k in range(3):
        idx = np.where(src == k)[0]
        r = linprog(-profit[idx], A_ub=area[idx].reshape(1, -1), b_ub=[A_star[k]],
                    bounds=(0, 1), method="highs")
        lp_val += -r.fun
        ip += lv[k][[a0, a1, a2][k]][0]          # 整数侧由暴力背包给（不走贪心，贪心不是最优算法）
        cuts.append((int(np.sum(r.x > 1 - 1e-6)), int(np.sum((r.x > 1e-6) & (r.x < 1 - 1e-6)))))
    print(f"[裁判] 下层：LP 松弛 = {lp_val:.3f}，整数（暴力背包）= {ip:.3f} ⇒ 间隙 {lp_val - ip:.3f}"
          f"（{(lp_val - ip) / ip * 100:.1f}%）；LP 解（全砍, 砍一部分）林班数 = {cuts}")

    # 与主脚本 json 对签
    with open(HERE / "day103_result.json", encoding="utf-8") as f:
        ref = json.load(f)
    print(f"[对签] 主脚本 F* = {ref['best']['F']:.6f}，裁判 {Fmax:.6f}，差 {abs(ref['best']['F'] - Fmax):.2e}")
    print(f"[对签] 主脚本平台 {ref['plateau']['n_opt']} 格，裁判 {n_opt} 格")
    print(f"[对签] 主脚本最小总额度 {ref['plateau']['quota_min']} 档，裁判 {(a0 + a1 + a2)} 档")
    assert abs(ref["best"]["F"] - Fmax) < 1e-4
    assert ref["plateau"]["n_opt"] == n_opt
    assert ref["plateau"]["quota_min"] == a0 + a1 + a2
    assert abs(ref["best"]["wood"] - wood2) < 1e-6
    print(f"[耗时] {time.time() - T0:.2f} s —— 裁判与主脚本逐项一致")


if __name__ == "__main__":
    main()
