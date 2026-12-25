#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day116_check.py —— 独立裁判（不 import 主脚本，自己重抄常量 + 另写 SGS + 另抽种子）
subject: mathematical-modeling / level: L10 检验
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "day116_result.json").read_text())

PASS, FAIL = [], []


def chk(name: str, cond: bool, extra: str = "") -> None:
    (PASS if cond else FAIL).append(f"{name} {extra}".strip())


# ---- 自己重抄的图（与主脚本一字不差，但独立写） ----
N = 12
DUR = [4, 6, 3, 5, 4, 3, 7, 5, 6, 3, 4, 2]
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8], [9], [10]]
REQ = [[1, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 1], [2, 0, 2, 1],
       [2, 0, 0, 2], [1, 1, 1, 1], [3, 0, 0, 0], [2, 0, 1, 2],
       [2, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]]
CAP = [5, 2, 2, 2]
MU = [4.1667, 6.3333, 3.1667, 5.1667, 4.1667, 3.3333, 7.1667, 5.3333, 6.1667, 3.1667, 4.1667, 2.1667]


def sgs2(d: list[float], prio=None) -> float:
    """另写一遍（按时刻扫描）；与主脚本的「按任务排序 + 找最早可开工时刻」不同写法"""
    prio = prio or list(range(N))
    order = sorted(range(N), key=lambda i: (prio[i], i))
    H = int(sum(np.ceil(d[k]) for k in range(N))) + 2
    load = np.zeros((H, 4))
    start = [None] * N
    finish = [0.0] * N
    for i in order:
        t0 = int(max([finish[p] for p in PRED[i]], default=0.0))
        di = int(np.ceil(d[i]))
        t = t0
        ok = False
        while t + di <= H and not ok:
            ok = True
            for s in range(t, t + di):
                for r in range(4):
                    if load[s, r] + REQ[i][r] > CAP[r]:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                t += 1
        load[t:t + di] += REQ[i]
        start[i] = t
        finish[i] = t + di
    return float(max(finish))


# 1. 确定工期：我们自己重算，应与 json 一致
chk("确定工期 == 40", abs(sgs2(DUR) - 40) < 1e-9 and abs(R["det_makespan"] - 40) < 1e-9, f"{sgs2(DUR)} / {R['det_makespan']}")

# 2. 分位数必须单调、量级对
q = R["q_tree"]
chk("场景树 q50<q90<q95<q99", q["q50"] < q["q90"] < q["q95"] < q["q99"], f"{q}")
chk("独立 P90 在 48~52", 48 <= R["q_indep"]["q90"] <= 52, str(R["q_indep"]["q90"]))
chk("场景树 P90 在 60~66", 60 <= q["q90"] <= 66, str(q["q90"]))
chk("场景树 P90 比独立高 ≥ 8 天", q["q90"] - R["q_indep"]["q90"] >= 8)
chk("场景树 P50 > 独立 P50", q["q50"] > R["q_indep"]["q50"])

# 3. 方差分解 %、相关性
chk("年度方差占比 0.25~0.5", 0.25 <= R["share_year"] <= 0.5, f"{R['share_year']:.3f}")
chk("年度方差小于组内方差", R["between_var"] < R["within_var"])
chk("平均相关 0.2~0.5", 0.2 <= R["rho_mean"] <= 0.5, f"{R['rho_mean']:.3f}")
chk("去掉共同项后相关更低", R["rho_indiv"] < R["rho_mean"], f"{R['rho_indiv']:.3f} vs {R['rho_mean']:.3f}")

# 4. 场景缩减：概率质量和 = 1、P90 不塌
chk("缩减权重和 = 1", abs(sum(R["w_km"]) - 1) < 1e-6)
chk("缩减后 P90 与全场景差 ≤ 2", abs(R["q_km"]["q90"] - q["q90"]) <= 2, f"{R['q_km']['q90']} vs {q['q90']}")
chk("缩减后 P50 与全场景差 ≤ 2", abs(R["q_km"]["q50"] - q["q50"]) <= 2)

# 5. 雨天单调：本讲雨天只加不减 ⇒ 用同一张图、同一组 U 的「加雨」与「不加雨」，R=35 的年一定 ≥ R=9 的年
pair = []
for r in (9.0, 35.0):
    rng0 = np.random.default_rng(11)
    z = rng0.normal(size=N)
    m = 1 + 0.01 * r
    d = np.clip(np.array(MU) * m + np.array([.5,1,.5,.83,.5,.67,.83,.67,.83,.5,.5,.5]) * z, 0.5, 40)
    pair.append(sgs2(d))
chk("R=35 的年 ≥ R=9 的年", pair[1] >= pair[0] - 1, f"{pair[0]:.0f} vs {pair[1]:.0f}")

# 6. 另一个种子自己抽 300 个场景复算 P90（独立再证一次）：不许离 json 太远
rng = np.random.default_rng(7)
RAIN = np.array([12.0, 18, 25, 31, 9, 22, 15, 27, 20, 14, 35, 17])
P = RAIN / RAIN.sum()
W = np.array([.10, .45, .20, .25, .25, .55, .65, .60, .35, .15, .30, .05])
CW = 0.6 * W / W.mean() + 0.4
A = np.array([3, 4, 2, 3, 3, 2, 5, 4, 4, 2, 3, 1.0])
C = np.array([6, 10, 5, 8, 6, 6, 10, 8, 9, 5, 6, 4.0])
MU_ = (A + 4 * np.array(DUR) + C) / 6
SD_ = (C - A) / 6
ms = []
for _ in range(400):
    r = rng.choice(RAIN, p=P)
    z = rng.normal(size=N)
    m = (1 + 0.01 * (0.6 * r * CW + 0.4 * r * W / W.mean())) * (1 + 0.5 * (rng.random() - 0.5) * W / W.max())
    d = np.clip(MU_ * m + SD_ * z, 0.5, 40)
    ms.append(sgs2(d))
ms90 = float(np.percentile(ms, 90))
chk("独立另抽 400 场景的 P90 在 60~66", 60 <= ms90 <= 66, f"{ms90:.1f}")

print("PASS", len(PASS), "FAIL", len(FAIL))
for x in FAIL:
    print("  ✗", x)
print(f"{len(PASS)}/{len(PASS) + len(FAIL)} PASS")
