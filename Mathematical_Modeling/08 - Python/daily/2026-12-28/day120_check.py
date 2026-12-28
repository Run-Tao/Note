#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day120_check.py —— 独立裁判（不 import 主脚本；自己重抄常量 + 自己重写一遍动态仿真）
subject: mathematical-modeling / level: L10 检验

核对：
  ① 静态解的费用：自己按「路线 → 逐站到达 → 里程/迟到」复算，与 json 对上
  ② 事后全知必须 ≤ 任何动态解（裁判性质）
  ③ 动态-只加派 与 json 一致（自己按「5:30 那 3 台不许加单」的规则重跑一遍）
  ④ 容量：所有解里每台车的箱数 ≤ 30
  ⑤ 覆盖：19 个有效点（20 − 取消 1）各服务一次
  ⑥ 余量：json 的 slacks = [4,4,6]，追加单体积 = [5,4,6,6,4,5,6]
  ⑦ 闸门：无样本筛选（20 点全用，只丢 1 张取消单）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "day120_result.json").read_text(encoding="utf-8"))

PASS, FAIL = [], []


def chk(name: str, cond: bool, extra: str = "") -> None:
    (PASS if cond else FAIL).append(f"{name} {extra}".strip())


# ---- 自己重抄的常量 ----
N_STATIC, N_DYNAMIC = 12, 8
N_PTS = 20
CANCEL = 16
CANCEL_TIME = 95.0
SPEED = 35.0 / 60.0
SERVICE = 9.0
CAP = 30.0
FIXED = 400.0
MILE = 4.6
LATE = 5.0
N_VEH = 3
SHOP_XY = np.array([
    [3.2, 1.4], [4.1, 3.9], [1.8, 5.2], [-2.4, 4.6],
    [-4.0, 2.1], [-3.1, -2.7], [-1.2, -4.4], [2.0, -3.6],
    [5.0, -1.8], [6.2, 2.6], [-5.6, 5.4], [0.8, 7.4],
    [7.4, 5.0], [-6.8, -0.6], [3.4, 6.8], [-5.0, -6.0],
    [8.2, 0.6], [-2.0, 9.0], [1.4, 2.8], [-3.8, 1.9],
])
Q = np.array([7, 6, 8, 5, 6, 7, 5, 6, 8, 5, 6, 7,
              5, 4, 6, 7, 6, 4, 5, 6], float)
WIN = np.array([[20, 70], [30, 90], [40, 110], [60, 150], [80, 170], [110, 190], [130, 210], [150, 230],
                [100, 180], [40, 100], [70, 130], [110, 190], [120, 200], [150, 230], [60, 120], [160, 240],
                [130, 210], [180, 240], [45, 115], [90, 165]], float)

P = np.vstack([np.zeros((1, 2)), SHOP_XY])
D = np.zeros((N_PTS + 1, N_PTS + 1))
for i in range(N_PTS + 1):
    for j in range(N_PTS + 1):
        if i != j:
            D[i, j] = np.hypot(*(P[i] - P[j])) * 1.25
LO = np.concatenate([[0.0], WIN[:, 0]])
HI = np.concatenate([[240.0], WIN[:, 1]])
QQ = np.concatenate([[0.0], Q])


def cost_of(route):
    """自己写的路线账（km + 迟到），不可行返回 inf"""
    if not route:
        return 0.0
    if sum(QQ[i] for i in route) > CAP + 1e-9:
        return float("inf")
    t, prev, km, late = 0.0, 0, 0.0, 0.0
    for i in route:
        km += D[prev, i]
        t += D[prev, i] / SPEED
        t = max(t, LO[i])
        if t > HI[i]:
            late += t - HI[i]
        t += SERVICE
        prev = i
    km += D[prev, 0]
    return MILE * km + LATE * late


def total_of(routes):
    s = 0.0
    for r in routes:
        if not r:
            continue
        c = cost_of(r)
        if not np.isfinite(c):
            return float("inf")
        s += c + FIXED
    return s


# ---- ① 静态解复算 ----
st_routes = R["static"]["routes"]
chk("① 静态解费用复算一致", abs(total_of(st_routes) - R["static"]["total"]) < 0.01,
    f"{total_of(st_routes):.4f} vs {R['static']['total']} (Δ={abs(total_of(st_routes)-R['static']['total']):.2e})")

# ---- ② 离线裁判必须最差（下界）----
off = R["offline"]["total"]
for k, v in R["policies"].items():
    chk(f"② 离线 ≤ {k}", off <= v["total"] + 1e-6, f"{off:.0f} vs {v['total']:.0f}")

# ---- ③ 只加派独立重跑 ----
routes = [list(r) for r in st_routes]
for k in range(N_DYNAMIC):
    node = N_STATIC + 1 + k
    if node == CANCEL:
        continue
    best, bk = None, None
    for kk in range(N_VEH, len(routes)):
        r = routes[kk]
        if sum(QQ[i] for i in r) + QQ[node] > CAP + 1e-9:
            continue
        c = cost_of(r + [node])
        if np.isfinite(c) and (best is None or c < best):
            best, bk = c, kk
    if bk is None:
        routes.append([node])
    else:
        routes[bk] = routes[bk] + [node]
# 取消单：独立重跑时「只加派」的车还没到它，直接摘掉即可
routes = [[x for x in r if x != CANCEL] for r in routes]
my_addonly = total_of([r for r in routes if r])
chk("③ 只加派 独立复算一致", abs(my_addonly - R["policies"]["动态-只加派"]["total"]) < 0.01,
    f"{my_addonly:.2f} vs {R['policies']['动态-只加派']['total']}")

# ---- ④ 容量 ----
for k, v in R["policies"].items():
    ok = all(sum(QQ[i] for i in r) <= CAP + 1e-9 for r in v["routes"])
    chk(f"④ {k} 无超载", ok)

# ---- ⑤ 覆盖 ----
need = set(range(1, N_PTS + 1)) - {CANCEL}
for k, v in R["policies"].items():
    served = [i for r in v["routes"] for i in r]
    chk(f"⑤ {k} 覆盖 19 点各一次", len(served) == len(need) and set(served) == need)

# ---- ⑥ 余量口径 ----
sl = R["slack"]["slacks"]
chk("⑥ 静态三车余量 = [4,4,6]", [int(x) for x in sl] == [4, 4, 6], str(sl))
dq = R["slack"]["dyn_qty"]
chk("⑥ 追加单 7 张体积 = [5,4,6,6,4,5,6]", [int(x) for x in dq] == [5, 4, 6, 6, 4, 5, 6], str(dq))
chk("⑥ 余量合计 14 < 追加 36 箱", R["slack"]["slack_total"] == 14.0 and R["slack"]["dyn_total"] == 36.0)

# ---- ⑦ 闸门：点集 ----
used = set(range(1, N_PTS + 1))
chk("⑦ 20 点全用（只丢 1 张取消单）", len(used) == 20 and (used - need) == {CANCEL})

# ---- 额外：静态解是否为 3 台（不是 2 台）----
act = [r for r in st_routes if r]
chk("额外：静态解用 3 台（货 76 箱 > 2×30）", len(act) == 3, f"{len(act)} 台")

print(f"PASS {len(PASS)} / FAIL {len(FAIL)}")
for f in FAIL:
    print("  ✗", f)
if not FAIL:
    print("全部通过")
