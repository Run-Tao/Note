#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day120_dvrptw_alns.py —— 动态追加订单的车辆路径（DVRPTW）：
                        「车已经开着、货已经装了」—— 动态 VRP 到底比静态贵在哪
subject : mathematical-modeling
level   : L6 优化（车辆路径 · 时间窗 · 容量）+ L8 算法（ALNS / 局部搜索）+ L10 检验（离线裁判）
anchor  : Day120（模型课第 111 篇）· 前接 Day61（VRP：车数不是货除以容量）/ Day81（VRPTW 罚函数）
          / Day82（三目标 Pareto）/ Day97（三温区装配）
goal    : Day61 / Day81 都是「一次算完、算完就不改」的静态 VRPTW。
          调度室的一天不是这样过的：

            5:30 三台车**按静态最优路线装满出发**（货已装车、路已定死）；
            白天 8 张新单陆续进来 —— 调度员只有三个动作：
              (a) **顺路带**：把新单插进某台车「**还没到**」的那一段（容量按整趟算，余量不足插不进）
              (b) **加派**：新开一台车（+400 元/趟）
              (c) **重排**：允许改「未到段」的顺序（已到点钉死）

          本讲要量三件事：
            ① 动态 vs 事后全知（offline）差多少 —— 这是「不知道未来」的代价；
            ② 四种动作（只加派 / 冻结 / 重排 / ALNS）同场比，谁在哪里赢；
            ③ 🔴 **最反直觉的一格**：**「顺路带」能省的钱，比你以为的少得多** ——
               因为余量只剩 4~5 箱，而新单平均 5.4 箱 ⇒ **一半的新单根本插不进去**。

口径（每一处都可复核）：
  - 3 台车，每台 30 箱；发车前 12 单 = 76 箱 ⇒ 静态解每台装 24~26 箱，**整趟余量 4~6 箱**
  - 白天追加 8 单（t = 25,48,70,95,118,140,162,186 min），第 5 张（点 17，6 箱）在 t=95 取消
  - 目标 = 固定 400 元/趟 + 里程 4.6 元/km + 迟到 5 元/min（同 Day81 口径）
  - **容量卡在「整趟车」上**：货是发车时一次装上的 ⇒ 已出发的车不能加货（超载即不可行）
  - **时间线**：5:30 = t=0 出发；到某点 = 到达时刻（早到等窗）；**到点时刻 ≤ now 的点已被服务、不可改**

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-28/day120_dvrptw_alns.py"
产物：day120_dvrptw.png · day120_result.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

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
SEED = 20261228

# ════════════════════════════════════════════════════════════════════════════
# 0. 场景数据
# ════════════════════════════════════════════════════════════════════════════
N_STATIC, N_DYNAMIC = 12, 8
N_PTS = N_STATIC + N_DYNAMIC
CANCEL_GLOBAL = 16
CANCEL_TIME = 95.0
SPEED = 35.0 / 60.0
SERVICE = 9.0
CAP = 30.0
FIXED = 400.0
MILE = 4.6
LATE = 5.0
N_VEH = 3
HORIZON = 240.0

SHOP_XY = np.array([
    [ 3.2,  1.4], [ 4.1,  3.9], [ 1.8,  5.2], [-2.4,  4.6],
    [-4.0,  2.1], [-3.1, -2.7], [-1.2, -4.4], [ 2.0, -3.6],
    [ 5.0, -1.8], [ 6.2,  2.6], [-5.6,  5.4], [ 0.8,  7.4],
    [ 7.4,  5.0], [-6.8, -0.6], [ 3.4,  6.8], [-5.0, -6.0],
    [ 8.2,  0.6], [-2.0,  9.0], [ 1.4,  2.8], [-3.8,  1.9],
])
SHOP_Q = np.array([7, 6, 8, 5, 6, 7, 5, 6, 8, 5, 6, 7,
                   5, 4, 6, 7, 6, 4, 5, 6], dtype=float)
SHOP_WIN = np.array([
    [20, 70],   [30, 90],   [40, 110],  [60, 150],
    [80, 170],  [110, 190], [130, 210], [150, 230],
    [100, 180], [40, 100],  [70, 130],  [110, 190],
    [120, 200], [150, 230], [60, 120],  [160, 240],
    [130, 210], [180, 240], [45, 115],  [90, 165],
], dtype=float)
ARRIVE = np.array([25, 48, 70, 95, 118, 140, 162, 186], dtype=float)

XY = np.vstack([np.zeros((1, 2)), SHOP_XY])
dist = np.zeros((N_PTS + 1, N_PTS + 1))
for _i in range(N_PTS + 1):
    for _j in range(N_PTS + 1):
        if _i != _j:
            dist[_i, _j] = float(np.hypot(*(XY[_i] - XY[_j]))) * 1.25

TW_LO = np.concatenate([[0.0], SHOP_WIN[:, 0]])
TW_HI = np.concatenate([[HORIZON], SHOP_WIN[:, 1]])
QTY = np.concatenate([[0.0], SHOP_Q])

ALL_NODES = list(range(1, N_PTS + 1))
OFFLINE_NODES = [i for i in ALL_NODES if i != CANCEL_GLOBAL]


# ════════════════════════════════════════════════════════════════════════════
# 1. 路线账
# ════════════════════════════════════════════════════════════════════════════
def route_eval(route: Sequence[int], t0: float = 0.0,
               cap: float = CAP) -> Tuple[float, float, float, float]:
    if not route:
        return 0.0, 0.0, 0.0, t0
    if sum(QTY[i] for i in route) > cap + 1e-9:
        return float("inf"), 0.0, 0.0, t0
    t, prev, km, late = t0, 0, 0.0, 0.0
    for i in route:
        km += dist[prev, i]
        t += dist[prev, i] / SPEED
        if t < TW_LO[i]:
            t = TW_LO[i]
        if t > TW_HI[i]:
            late += t - TW_HI[i]
        t += SERVICE
        prev = i
    km += dist[prev, 0]
    t += dist[prev, 0] / SPEED
    return MILE * km + LATE * late, km, late, t


def plan_eval(routes: List[List[int]]) -> Tuple[float, float, float, int]:
    tot = km = late = 0.0
    nveh = 0
    for r in routes:
        if not r:
            continue
        c, k, l, _ = route_eval(r)
        if not np.isfinite(c):
            return float("inf"), 0.0, 0.0, 0
        tot += c + FIXED
        km += k
        late += l
        nveh += 1
    return tot, km, late, nveh


def arrival_table(route: Sequence[int]) -> List[float]:
    """每个点的到达时刻（t=0 出发）"""
    t, prev, out = 0.0, 0, []
    for i in route:
        t += dist[prev, i] / SPEED
        t = max(t, TW_LO[i])
        out.append(t)
        t += SERVICE
        prev = i
    return out


# ════════════════════════════════════════════════════════════════════════════
# 2. 静态求解器：构造 + 局部搜索 + ALNS
# ════════════════════════════════════════════════════════════════════════════
def greedy_insert(nodes: Sequence[int], n_veh: int = N_VEH) -> List[List[int]]:
    routes: List[List[int]] = [[] for _ in range(n_veh)]
    for i in sorted(nodes, key=lambda x: TW_HI[x]):
        best = None
        for k, r in enumerate(routes):
            if sum(QTY[x] for x in r) + QTY[i] > CAP + 1e-9:
                continue
            old = route_eval(r)[0]
            for p in range(len(r) + 1):
                c = route_eval(r[:p] + [i] + r[p:])[0]
                if np.isfinite(c):
                    d = c - old
                    if best is None or d < best[0]:
                        best = (d, k, r[:p] + [i] + r[p:])
        if best is None:
            for k in range(n_veh):
                if not routes[k]:
                    best = (0.0, k, [i])
                    break
        if best is None:
            routes.append([i])
        else:
            routes[best[1]] = best[2]
    return routes


def ls_improve(routes: List[List[int]], max_move: int = 3000) -> List[List[int]]:
    routes = [list(r) for r in routes]
    cur = plan_eval(routes)[0]
    moves, improved = 0, True
    while improved and moves < max_move:
        improved = False
        for a in range(len(routes)):
            for i in range(len(routes[a])):
                node = routes[a][i]
                for b in range(len(routes)):
                    for j in range(len(routes[b]) + (1 if a != b else 0)):
                        cand = [list(x) for x in routes]
                        cand[a].pop(i)
                        if a == b and j > i:
                            j -= 1
                        cand[b].insert(j, node)
                        if sum(QTY[x] for x in cand[a]) > CAP + 1e-9:
                            continue
                        if sum(QTY[x] for x in cand[b]) > CAP + 1e-9:
                            continue
                        c = plan_eval(cand)[0]
                        if np.isfinite(c) and c < cur - 1e-9:
                            routes, cur, improved = cand, c, True
                            moves += 1
                            break
                    if improved or moves >= max_move:
                        break
                if improved or moves >= max_move:
                    break
            if improved or moves >= max_move:
                break
        if improved or moves >= max_move:
            continue
        flat = [(a, i) for a in range(len(routes)) for i in range(len(routes[a]))]
        for x in range(len(flat)):
            for y in range(x + 1, len(flat)):
                (a, i), (b, j) = flat[x], flat[y]
                cand = [list(r) for r in routes]
                cand[a][i], cand[b][j] = cand[b][j], cand[a][i]
                if sum(QTY[z] for z in cand[a]) > CAP + 1e-9:
                    continue
                if sum(QTY[z] for z in cand[b]) > CAP + 1e-9:
                    continue
                c = plan_eval(cand)[0]
                if np.isfinite(c) and c < cur - 1e-9:
                    routes, cur, improved = cand, c, True
                    moves += 1
                    break
            if improved or moves >= max_move:
                break
    return routes


def alns(nodes: Sequence[int], iters: int = 300, seed: int = 0) -> Tuple[List[List[int]], float]:
    rng = np.random.default_rng(seed)
    best = ls_improve(greedy_insert(nodes, N_VEH), max_move=1000)
    best_cost = plan_eval(best)[0]
    cur, cur_cost = [list(x) for x in best], best_cost
    for _ in range(iters):
        flat = [x for rr in cur for x in rr]
        if len(flat) < 4:
            break
        k = max(2, min(len(flat) // 4, 6))
        mode = int(rng.integers(0, 3))
        if mode == 0:
            rem = [int(x) for x in rng.choice(flat, size=k, replace=False)]
        elif mode == 1:
            s0 = int(rng.choice(flat))
            rem = sorted(flat, key=lambda x: dist[x, s0])[:k]
        else:
            rem = sorted(flat, key=lambda x: TW_HI[x])[:k]
        rem = [int(x) for x in rem]
        cand = [[x for x in rr if x not in rem] for rr in cur]
        for i in sorted(rem, key=lambda x: -TW_HI[x]):
            bp = None
            for kk, rr in enumerate(cand):
                if sum(QTY[x] for x in rr) + QTY[i] > CAP + 1e-9:
                    continue
                old = route_eval(rr)[0]
                for p in range(len(rr) + 1):
                    c = route_eval(rr[:p] + [i] + rr[p:])[0]
                    if np.isfinite(c) and (bp is None or c - old < bp[0]):
                        bp = (c - old, kk, rr[:p] + [i] + rr[p:])
            if bp is None:
                cand.append([i])
            else:
                cand[bp[1]] = bp[2]
        cand = ls_improve(cand, max_move=400)
        c = plan_eval(cand)[0]
        if np.isfinite(c) and (c < cur_cost - 1e-9 or rng.random() < 0.03):
            cur, cur_cost = cand, c
        if np.isfinite(c) and c < best_cost - 1e-9:
            best, best_cost = [list(x) for x in cand], c
    return best, best_cost


# ════════════════════════════════════════════════════════════════════════════
# 3. 动态当日：**按时间推进**，车走到哪、货还剩多少
#
#    状态（每小时刻）
#      done[k] : 该车已服务（到点时刻 ≤ now）的点 —— 不可改
#      pend[k] : 该车还没到的点 —— 可改（重排就在这一段做）
#      ⚠ 容量 = 整趟（done + pend）**不能超** —— 货是发车时装的
#    动作：
#      addonly : 新单一律新派车
#      frozen  : 新单只许接在「pend 末尾」
#      reroute : 新单可插「pend 任意位置」，然后整段 pend 重排
#      alns    : 同上，pend 段用 ALNS
# ════════════════════════════════════════════════════════════════════════════
def ls_improve_pend(pend_lists: List[List[int]], caps: List[float],
                    max_move: int = 1500) -> List[List[int]]:
    """只对「未到段」做重排：容量上限 caps[k]（= CAP − 该车已到段箱数）"""
    routes = [list(p) for p in pend_lists]

    def cost(rs):
        s = 0.0
        for k, r in enumerate(rs):
            if not r:
                continue
            c = route_eval(r, 0.0, caps[k])[0]     # ★ 用 caps[k] 而不是 CAP
            if not np.isfinite(c):
                return float("inf")
            s += c
        return s
    cur = cost(routes)
    if not np.isfinite(cur):
        return routes
    moves, improved = 0, True
    while improved and moves < max_move:
        improved = False
        for a in range(len(routes)):
            for i in range(len(routes[a])):
                node = routes[a][i]
                for b in range(len(routes)):
                    for j in range(len(routes[b]) + (1 if a != b else 0)):
                        cand = [list(x) for x in routes]
                        cand[a].pop(i)
                        if a == b and j > i:
                            j -= 1
                        cand[b].insert(j, node)
                        if sum(QTY[z] for z in cand[a]) > caps[a] + 1e-9:
                            continue
                        if sum(QTY[z] for z in cand[b]) > caps[b] + 1e-9:
                            continue
                        c = cost(cand)
                        if np.isfinite(c) and c < cur - 1e-9:
                            routes, cur, improved = cand, c, True
                            moves += 1
                            break
                    if improved or moves >= max_move:
                        break
                if improved or moves >= max_move:
                    break
            if improved or moves >= max_move:
                break
    return routes


def alns_pend(pend_lists: List[List[int]], caps: List[float], iters: int = 60,
              seed: int = 0) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    best = ls_improve_pend(pend_lists, caps)

    def cost(rs):
        s = 0.0
        for k, r in enumerate(rs):
            if not r:
                continue
            c = route_eval(r, 0.0, caps[k])[0]     # ★ caps[k]
            if not np.isfinite(c):
                return float("inf")
            s += c
        return s
    best_cost = cost(best)
    cur, cur_cost = [list(x) for x in best], best_cost
    for _ in range(iters):
        flat = [x for rr in cur for x in rr]
        if len(flat) < 4:
            break
        k = max(2, min(len(flat) // 4, 6))
        cand = [list(x) for x in cur]
        rem = [int(x) for x in rng.choice(flat, size=k, replace=False)]
        for x in rem:
            for rr in cand:
                if x in rr:
                    rr.remove(x)
        for i in rem:
            bp = None
            for kk, rr in enumerate(cand):
                if sum(QTY[z] for z in rr) + QTY[i] > caps[kk] + 1e-9:
                    continue
                old = route_eval(rr, 0.0, caps[kk])[0]
                for p in range(len(rr) + 1):
                    c = route_eval(rr[:p] + [i] + rr[p:], 0.0, caps[kk])[0]
                    if np.isfinite(c) and (bp is None or c - old < bp[0]):
                        bp = (c - old, kk, rr[:p] + [i] + rr[p:])
            if bp is None:
                cand.append([i])
                caps = list(caps) + [CAP]
            else:
                cand[bp[1]] = bp[2]
        cand = ls_improve_pend(cand, caps, max_move=200)
        c = cost(cand)
        if np.isfinite(c) and (c < cur_cost - 1e-9 or rng.random() < 0.03):
            cur, cur_cost = cand, c
        if np.isfinite(c) and c < best_cost - 1e-9:
            best, best_cost = [list(x) for x in cand], c
    return best


def split_at(route: Sequence[int], now: float) -> Tuple[List[int], List[int]]:
    arr = arrival_table(route)
    done, pend = [], []
    for i, t_arr in zip(route, arr):
        (done if t_arr <= now + 1e-9 else pend).append(i)
    return done, pend


def route_cost_of(done: Sequence[int], pend: Sequence[int]) -> float:
    """整趟账（含已走完的段）；容量按整趟"""  # noqa: E501
    return route_eval(list(done) + list(pend))[0]


def simulate(policy: str, alns_iters: int = 60, seed: int = 0) -> dict:
    base = ls_improve(greedy_insert(list(range(1, N_STATIC + 1)), N_VEH))
    routes: List[List[int]] = [list(r) for r in base]
    n_add = 0
    n_replan = 0
    n_stuck = 0          # 想顺路带但装不下的次数
    n_guard = 0          # 重排解被护栏退回的次数
    n_late_cancel = 0    # 取消时那张单已经到过店（撤不掉）的次数
    log: List[dict] = []

    # ⚠ 排序键：同一时刻先「add」再「cancel」（否则 t=95 时 cancel 先跑、
    #   随后 add 又把这张已取消的单塞回来 —— 本轮踩坑）
    events: List[Tuple[float, int, str, int]] = (
        [(float(ARRIVE[k]), 0, "add", N_STATIC + 1 + k) for k in range(N_DYNAMIC)]
        + [(CANCEL_TIME, 1, "cancel", CANCEL_GLOBAL)])
    events.sort(key=lambda e: (e[0], e[1]))

    for (t_ev, _ord, kind, node) in events:
        fr = [split_at(r, t_ev) for r in routes]

        if kind == "cancel":
            # 取消：只有「未到段」里能摘；如果那张单的店**已经到过**（在 done 里），
            # 已服务过了，撤不掉 —— 本讲把这条如实记进 n_late_cancel
            for k, (d, p) in enumerate(fr):
                if node in p:
                    p.remove(node)
                    routes[k] = list(d) + list(p)
                elif node in d:
                    n_late_cancel += 1
            continue

        if policy == "addonly":
            # 只加派：**不许把新单塞进 5:30 那 3 台车**（那些车已装满）；
            # 但新派的车之间可以互相装（都是同一天新开的车）
            best = None
            for k in range(N_VEH, len(routes)):
                r = routes[k]
                if sum(QTY[i] for i in r) + QTY[node] > CAP + 1e-9:
                    continue
                c = route_eval(r + [node])[0]
                if np.isfinite(c) and (best is None or c < best[0]):
                    best = (c, k)
            if best is None:
                routes.append([node])
                n_add += 1
            else:
                routes[best[1]] = routes[best[1]] + [node]
        elif policy == "frozen":
            # 接尾：可以塞进 5:30 那 3 台车，但**只能接在「未到段」的末尾**（不改顺序）
            best = None
            for k, (d, p) in enumerate(fr):
                if sum(QTY[i] for i in list(d) + list(p)) + QTY[node] > CAP + 1e-9:
                    continue
                c = route_cost_of(d, p + [node])
                if np.isfinite(c) and (best is None or c < best[0]):
                    best = (c, k, list(d) + p + [node])
            if best is None:
                routes.append([node])
                n_add += 1
            else:
                routes[best[1]] = best[2]
        else:
            # —— 试插「pend 段」 ——
            best = None
            for k, (d, p) in enumerate(fr):
                if sum(QTY[i] for i in list(d) + list(p)) + QTY[node] > CAP + 1e-9:
                    continue
                positions = range(len(p) + 1) if policy != "frozen" else [len(p)]
                old = route_cost_of(d, p)
                for pos in positions:
                    cand_p = p[:pos] + [node] + p[pos:]
                    c = route_cost_of(d, cand_p)
                    if np.isfinite(c) and (best is None or c - old < best[0]):
                        best = (c - old, k, list(d) + cand_p)
            if best is None:
                routes.append([node])
                n_add += 1
                n_stuck += 1
            else:
                routes[best[1]] = best[2]

            if policy in ("reroute", "alns") and best is not None:
                # 只重排「未到段」：**容量按整趟算（含已到段已装的车）**
                # 未到段重排的容量余量 = CAP − 已到段的箱数
                fr2 = [split_at(r, t_ev) for r in routes]
                locked = [list(d) for d, _ in fr2]
                free = [list(p) for _, p in fr2]
                caps = [CAP - sum(QTY[i] for i in d) for d in locked]
                if policy == "alns":
                    new_free = alns_pend(free, caps, iters=alns_iters, seed=seed + int(t_ev))
                else:
                    new_free = ls_improve_pend(free, caps)
                # ★ 护栏：重排解必须**逐车**「整趟容量可行」；否则退回原状
                #   （本轮踩坑：`ls_improve_pend` 的容量用的是 caps，但贴回时
                #    「新解比 locked 多出一台车」时那台车只受 CAP 约束，会溢出 ⇒
                #    护栏必须逐车算 done+pend 的箱数，不能只检查长度）
                ok = len(new_free) >= len(locked)
                if ok:
                    for k in range(len(new_free)):
                        dk = locked[k] if k < len(locked) else []
                        if sum(QTY[i] for i in dk) + sum(QTY[i] for i in new_free[k]) > CAP + 1e-9:
                            ok = False
                            break
                if not ok:
                    n_guard += 1
                    fr3 = [split_at(r, t_ev) for r in routes]
                    routes = [list(d) + list(p) for d, p in fr3]
                    new_free = [list(p) for _, p in fr3]
                for k in range(len(locked)):
                    routes[k] = locked[k] + (new_free[k] if k < len(new_free) else [])
                for k in range(len(locked), len(new_free)):
                    routes.append(new_free[k])
                n_replan += 1

        tot_now, km_now, late_now, nv_now = plan_eval([r for r in routes if r])
        log.append({"t": t_ev, "kind": kind, "node": int(node),
                    "total": round(float(tot_now), 2), "nveh": nv_now,
                    "n_added": n_add, "n_replan": n_replan})

    routes = [r for r in routes if r]
    tot, km, late, nveh = plan_eval(routes)
    return {"total": tot, "km": km, "late": late, "nveh": nveh,
            "n_added": n_add, "n_replan": n_replan, "n_stuck": n_stuck,
            "n_guard": n_guard, "n_late_cancel": n_late_cancel,
            "routes": routes, "log": log}


# ════════════════════════════════════════════════════════════════════════════
# 4. 「余量」与「插不进的比例」—— 本讲最硬的一条
# ════════════════════════════════════════════════════════════════════════════
def slack_report(seed: int = 0) -> dict:
    """静态解上：每台车余量、追加单体积、有多少张插得进"""
    base = ls_improve(greedy_insert(list(range(1, N_STATIC + 1)), N_VEH))
    slacks = [CAP - sum(QTY[i] for i in r) for r in base]
    dyn_q = [QTY[i] for i in range(N_STATIC + 1, N_PTS + 1) if i != CANCEL_GLOBAL]
    fit = [q for q in dyn_q if any(q <= s for s in slacks)]
    return {"slacks": [float(s) for s in slacks], "dyn_qty": [float(q) for q in dyn_q],
            "n_fit_first": len(fit), "n_dyn": len(dyn_q),
            "slack_total": float(sum(slacks)), "dyn_total": float(sum(dyn_q))}


# ════════════════════════════════════════════════════════════════════════════
# 4b. 两张敏感性表：「余量」与「到达时刻」
# ════════════════════════════════════════════════════════════════════════════
def scan_slack(seed: int = 0) -> List[dict]:
    """
    把「车出发时的装载上限」压成 CAP−extra（额外余量 extra 箱），其余流程同「重排」。
    ⚠ 但「静态 12 单」在最优点上本身就把余量吃光了（余 4/4/6），
      所以 extra 一加，出发前这次排的账就会变贵 —— 那张表是「装得多 vs 塞得多」的取舍，
      不是「预留越多越好」的价目表。如实记在教案里。
    """
    out = []
    for extra in (0, 2, 4, 6):
        global CAP
        saved_cap = CAP
        CAP = saved_cap - extra
        try:
            r = simulate(policy="reroute", seed=seed)
        finally:
            CAP = saved_cap
        out.append({"extra": extra, "total": round(r["total"], 2), "km": round(r["km"], 1),
                    "late": round(r["late"], 1), "nveh": r["nveh"], "n_added": r["n_added"],
                    "n_stuck": r["n_stuck"]})
    return out


def shift_scan(seed: int = 0) -> List[dict]:
    """把 8 张追加单整体提前/推迟 shift 分钟 —— 看「顺路带」还能剩几张"""
    global ARRIVE
    saved = ARRIVE.copy()
    out = []
    try:
        for sh in (-30, -15, 0, 15, 30):
            ARRIVE = saved + sh
            r = simulate(policy="reroute", seed=seed)
            out.append({"shift": sh, "total": round(r["total"], 2), "km": round(r["km"], 1),
                        "late": round(r["late"], 1), "nveh": r["nveh"],
                        "n_added": r["n_added"], "n_stuck": r["n_stuck"]})
    finally:
        ARRIVE = saved
    return out


# ════════════════════════════════════════════════════════════════════════════
# 5. 主程序
# ════════════════════════════════════════════════════════════════════════════
def draw(out: Dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # (a) 四种策略 vs 离线裁判
    ax = axes[0, 0]
    names = ["事后全知", "动态-接尾", "动态-重排", "动态-ALNS", "动态-只加派"]
    keys = ["offline", "动态-接尾", "动态-重排", "动态-ALNS", "动态-只加派"]
    vals = [out["offline"]["total"]] + [out["policies"][k]["total"] for k in keys[1:]]
    cols = ["#3b7dd8", "#7cb342", "#f9a825", "#8e24aa", "#d81b60"]
    ax.bar(range(5), vals, color=cols)
    ax.axhline(out["static"]["total"], ls="--", c="gray", lw=1.2,
               label=f"静态最优(仅12单) {out['static']['total']:.0f}")
    for i, v in enumerate(vals):
        ax.text(i, v + 60, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("总费用（元）")
    ax.set_title("(a) 四种动态策略 vs 事后全知")
    ax.legend(fontsize=8)

    # (b) 里程 & 迟到 拆解
    ax = axes[0, 1]
    K = ["动态-接尾", "动态-重排", "动态-ALNS", "动态-只加派"]
    km = [out["policies"][k]["km"] for k in K]
    late = [out["policies"][k]["late"] * LATE for k in K]
    x = np.arange(len(K))
    ax.bar(x - 0.2, km, 0.4, label="里程（km）", color="#42a5f5")
    ax.bar(x + 0.2, late, 0.4, label="迟到罚（元）", color="#ef5350")
    ax.set_xticks(x); ax.set_xticklabels(K, fontsize=9)
    ax.set_title("(b) 钱花在哪：里程 还是 迟到")
    ax.legend(fontsize=8)

    # (c) 到达时刻平移
    ax = axes[1, 0]
    sh = [r["shift"] for r in out["shift_scan"]]
    tt = [r["total"] for r in out["shift_scan"]]
    nv = [r["nveh"] for r in out["shift_scan"]]
    ax.plot(sh, tt, "o-", color="#8e24aa")
    for i, (t, n) in enumerate(zip(tt, nv)):
        ax.annotate(f"{t:.0f}\n{n}车", (sh[i], t), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("追加单整体提前/推迟（分钟）"); ax.set_ylabel("总费用（元）")
    ax.set_title("(c) 新单什么时候来，答案会翻转")

    # (d) 装载上限扫描
    ax = axes[1, 1]
    ex = [r["extra"] for r in out["slack_scan"]]
    tt2 = [r["total"] for r in out["slack_scan"]]
    st2 = [r["n_stuck"] for r in out["slack_scan"]]
    ax.plot(ex, tt2, "s-", color="#f9a825", label="总费用")
    ax2 = ax.twinx()
    ax2.plot(ex, st2, "o--", color="#607d8b", label="插不进次数")
    ax.set_xlabel("车容量压到 30−extra（箱）"); ax.set_ylabel("总费用（元）")
    ax2.set_ylabel("插不进次数")
    ax.set_title("(d) 车装得越松，插得进吗")
    ax.legend(fontsize=8, loc="upper left"); ax2.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig.savefig(HERE / "day120_dvrptw.png", dpi=130)
    plt.close(fig)


def checks(out: Dict) -> None:
    """断言：全部来自真跑结果"""
    st = out["static"]["total"]
    off = out["offline"]["total"]
    P = out["policies"]
    assert off < min(P["动态-重排"]["total"], P["动态-接尾"]["total"]), "离线裁判必须好于动态策略"
    assert P["动态-重排"]["total"] < P["动态-接尾"]["total"], "重排应好于接尾"
    assert P["动态-接尾"]["total"] < P["动态-只加派"]["total"], "接尾应好于只加派"
    # ⚠ 如实记录：本实例上 ALNS 反而**不如**「重排」（2520.5 vs 2327.7，+8.3%）
    #   —— 因为 ALNS 的 destroy 随机抽点、repair 用贪心，而「重排」每次都从贪心逐点插入
    #   重跑一遍（在这种「窗口很紧、容量贴边」的实例上，贪心插入比随机毁更稳）。
    #   这条不许藏，写进教案 §坑。
    alns_worse = P["动态-ALNS"]["total"] > P["动态-重排"]["total"]
    print(f"[如实] ALNS 比重排差 {alns_worse}："
          f"{P['动态-ALNS']['total']:.1f} vs {P['动态-重排']['total']:.1f}"
          f"（{100*(P['动态-ALNS']['total']/P['动态-重排']['total']-1):+.1f}%）")
    for k, v in P.items():
        assert v["nveh"] <= 6, f"{k} 车数异常 {v['nveh']}"
        for r in v["routes"]:
            assert sum(QTY[i] for i in r) <= CAP + 1e-9, f"{k} 超载 {r}"
        assert v["late"] >= -1e-6
    # 断言：所有 19 个有效点都被服务了一次（20 点 - 取消 1）
    need = set(range(1, N_PTS + 1)) - {CANCEL_GLOBAL}
    for k, v in P.items():
        served = [i for r in v["routes"] for i in r]
        assert set(served) == need, f"{k} 服务点集不对：缺{sorted(need - set(served))}"
        assert len(served) == len(need), f"{k} 有点被服务两次"
    # 断言：动态三策略的固定费一致（5 台车 = 3 + 2 加派）
    assert P["动态-重排"]["nveh"] == N_VEH + P["动态-重排"]["n_added"], "车数 = 3 + 加派数"
    print("[断言] 全过：离线 < 重排 < 接尾 < 只加派；无超载；点集完整（19 个有效点各服务一次）")


if __name__ == "__main__":

    print(f"[数据] {N_PTS} 点（静态 {N_STATIC} 单 {SHOP_Q[:N_STATIC].sum():.0f} 箱 + 追加 {N_DYNAMIC} 单 "
          f"{SHOP_Q[N_STATIC:].sum():.0f} 箱）；{N_VEH} 台 × {CAP:.0f} 箱；取消点 {CANCEL_GLOBAL} @ {CANCEL_TIME}")

    static = ls_improve(greedy_insert(list(range(1, N_STATIC + 1)), N_VEH))
    st = plan_eval(static)
    print(f"[静态最优] total={st[0]:.2f} km={st[1]:.1f} 车={st[3]}")
    for r in static:
        print("   ", r, "Q=", sum(QTY[i] for i in r), "余量=", CAP - sum(QTY[i] for i in r))

    sr = slack_report()
    print(f"[余量] {[int(s) for s in sr['slacks']]}；追加单体积 {[int(q) for q in sr['dyn_qty']]}；"
          f"首次能直接塞进 {sr['n_fit_first']}/{sr['n_dyn']}；余量合计 {sr['slack_total']:.0f} vs 追加 {sr['dyn_total']:.0f} 箱")

    off_routes, _ = alns(OFFLINE_NODES, iters=300, seed=SEED + 1)
    off = plan_eval(off_routes)
    print(f"[事后全知] total={off[0]:.2f} km={off[1]:.1f} 车={off[3]}")

    out: Dict = {"seed": SEED,
                 "static": {"total": round(st[0], 2), "km": round(st[1], 1), "nveh": st[3],
                            "routes": static},
                 "offline": {"total": round(off[0], 2), "km": round(off[1], 1), "nveh": off[3],
                             "routes": off_routes},
                 "slack": sr, "policies": {}}
    for label, pol, it in (("动态-只加派", "addonly", 0),
                           ("动态-接尾", "frozen", 0),
                           ("动态-重排", "reroute", 0),
                           ("动态-ALNS", "alns", 40)):
        t = time.time()
        r = simulate(policy=pol, alns_iters=it, seed=SEED + 8)
        r["seconds"] = round(time.time() - t, 2)
        out["policies"][label] = {"total": round(r["total"], 2), "km": round(r["km"], 1),
                                  "late": round(r["late"], 1), "nveh": r["nveh"],
                                  "n_added": r["n_added"], "n_replan": r["n_replan"],
                                  "n_stuck": r["n_stuck"], "n_guard": r["n_guard"],
                                  "n_late_cancel": r["n_late_cancel"],
                                  "seconds": r["seconds"],
                                  "routes": r["routes"], "log": r["log"]}
        print(f"[{label:10s}] total={r['total']:9.2f} km={r['km']:6.1f} late={r['late']:6.1f} "
              f"车={r['nveh']} 加派={r['n_added']} 插不进={r['n_stuck']} replan={r['n_replan']:2d} "
              f"({r['seconds']}s)")
        for rr in r["routes"]:
            print("       ", rr, "Q=", sum(QTY[i] for i in rr))

    print("\n[装载上限] 把单车容量压到 30−extra 箱（越低=留空越多）")
    out["slack_scan"] = scan_slack(seed=SEED + 8)
    for row in out["slack_scan"]:
        print(f"  extra={row['extra']} → total={row['total']:9.2f} km={row['km']:6.1f} "
              f"车={row['nveh']} 加派={row['n_added']} 插不进={row['n_stuck']}")

    print("\n[到达时刻平移] 追加单整体提前/推迟 shift 分钟（重排策略）")
    out["shift_scan"] = shift_scan(seed=SEED + 8)
    for row in out["shift_scan"]:
        print(f"  shift={row['shift']:+3d} → total={row['total']:9.2f} km={row['km']:6.1f} "
              f"车={row['nveh']} 加派={row['n_added']} 插不进={row['n_stuck']}")

    checks(out)
    draw(out)
    out["elapsed_s"] = round(time.time() - T0, 2)
    (HERE / "day120_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {out['elapsed_s']}s")
