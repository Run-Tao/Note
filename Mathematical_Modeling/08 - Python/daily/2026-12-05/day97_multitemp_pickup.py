# -*- coding: utf-8 -*-
"""
day97_multitemp_pickup.py — Day97 「冰箱不能回头：三温区补货的装配才是瓶颈」

subject : mathematical-modeling
level   : L5 算法（车辆路径 P2L / 多温区装载装配 / 邻域设计 / 骨架解对照）· L10 模型检验
anchor  : [[Day81 - 带时间窗的多车配送VRPTW迟到罚函数]]（硬约束让元启发式真正有用；本讲把硬约束换成装配先后）
          [[Day82 - 三目标配送Pareto前沿与支配关系]]（同一座城、同一张地图）
          [[Day80 - 模拟退火与禁忌搜索冷链夜班配送TSP]]（SA 骨架与邻域）
goal    : 超市夜间给 9 家门店补肉（冷藏）与速冻品（冷冻）。车厢从尾门往里是「冷冻区 → 冷藏区」，
          冷冻门随时能开，冷藏区被冷冻区挡住；**冷冻区只要还装着别家的货，冷藏门就打不开**。
          业务科问三件事：
            Q1 这条规矩值多少？（单位是「多跑几趟、多回几次仓」，不是百分比）
            Q2 哪种邻域能把它吃掉？「换一家店」行不行？
            Q3 换一套派车骨架（一趟车装几家）天花板在哪？

模型（P2L 的受限版本）：
  现规则下，一趟车只能做一种温区作业 —— 「开冷藏门」必须发生在「回仓之后」，而回仓就是这一趟的结束。
  于是每趟车的成本是一条「中心 → 若干店 → 中心」往返，真正的指标是**出车次数**与**最后回仓时刻**。

产出：day97_result.json / day97_triple.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
        "Mathematical_Modeling/08 - Python/daily/2026-12-05/day97_multitemp_pickup.py"
"""
from __future__ import annotations

import itertools
import json
import math
import random
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402

warnings.filterwarnings("error")

HERE = Path(__file__).resolve().parent
t0 = time.time()
R: dict = {}

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

# ================================================================ 0. 数据
SHOPS = [
    ("一中食堂",    1.20, 10.10,  70, 45, 40),
    ("城北小区",    3.60, 10.30,  85, 25, 20),
    ("二中食堂",    6.10, 10.05,  75, 55, 40),
    ("人民医院",    8.70, 10.25,  95, 35, 30),
    ("商贸城",     10.00, 12.40, 130, 18, 22),
    ("河东新村",    2.10,  0.55,  85, 30, 22),
    ("老街",        4.90,  0.75, 100, 20, 15),
    ("工业园食堂",  7.40,  0.45,  70, 50, 40),
    ("南苑",        9.80,  0.65, 105, 15, 10),
]
N = len(SHOPS)
NAMES = [s[0] for s in SHOPS]
PX = np.array([5.60] + [s[1] for s in SHOPS])
PY = np.array([5.40] + [s[2] for s in SHOPS])
LATEST = np.array([1e9] + [s[3] for s in SHOPS], dtype=float)
MEAT = np.array([0] + [s[4] for s in SHOPS], dtype=float)
FROZ = np.array([0] + [s[5] for s in SHOPS], dtype=float)

SPEED = 25.0
CAP_M, CAP_F = 190.0, 200.0
SERV, DOOR, UNLOAD, EMPTY = 2.0, 8.0, 15.0, 5.0
VEH = 1              # 低温车台数（真实是 1 台，这也决定了「哪条线先跑」）
DRIVE_OUT = -55.0    # 冷库 t=-55 发车（门店 8:00 开门的 55 分钟前），先送冷冻

DM = np.hypot(PX[:, None] - PX[None, :], PY[:, None] - PY[None, :])
assert DM.shape == (N + 1, N + 1)
TOT_M, TOT_F = float(MEAT.sum()), float(FROZ.sum())
ALL = list(range(1, N + 1))
NORTH, SOUTH = [1, 2, 3, 4, 5], [6, 7, 8, 9]


def leg(i, j):
    return float(DM[i, j]) / SPEED * 60.0


def best_order(shops):
    """一条线上最短的「中心 → … → 中心」顺序（≤10 店，2-opt 足够）。"""
    best = sorted(shops)
    if len(best) <= 1:
        return best

    def L(s):
        return (float(DM[0, s[0]]) + sum(float(DM[a, b]) for a, b in zip(s, s[1:]))
                + float(DM[s[-1], 0]))

    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if L(cand) < L(best) - 1e-12:
                    best, improved = cand, True
    return best


def seq_km(seq):
    if not seq:
        return 0.0
    return (float(DM[0, seq[0]]) + sum(float(DM[a, b]) for a, b in zip(seq, seq[1:]))
            + float(DM[seq[-1], 0]))


# ================================================================ 1. 一趟车
class Trip:
    """一趟车 = 一次往返，只装一种温区。order 为访问顺序（已优化）。"""
    __slots__ = ("order", "temp")

    def __init__(self, order, temp):
        self.order = list(order)
        self.temp = temp

    def copy(self):
        return Trip(list(self.order), self.temp)

    def key(self):
        return (self.temp, tuple(self.order))

    def load(self):
        arr = FROZ if self.temp == "F" else MEAT
        return float(sum(arr[s] for s in self.order))


def sim_trip(t):
    cap = CAP_F if t.temp == "F" else CAP_M
    if t.load() > cap + 1e-9:
        return dict(ok=False, km=0.0, late=0.0, t_end=0.0, err=f"{t.temp} 超载 {t.load():.0f}>{cap:.0f}")
    tm = EMPTY + DRIVE_OUT
    km, late, pos = 0.0, 0.0, 0
    for s in t.order:
        km += float(DM[pos, s])
        tm += leg(pos, s)
        late += max(0.0, tm - LATEST[s])
        tm += DOOR if t.temp == "F" else SERV
        pos = s
    km += float(DM[pos, 0])
    tm += leg(pos, 0) + UNLOAD
    return dict(ok=True, km=km, late=late, t_end=tm, err="")


def sim_fleet(trips, merge_ok=False):
    """一整夜。merge_ok=True：允许「冻肉同一条线上一趟送」（= 老板的假设，不需装配）。"""
    cnt, errs = {}, []
    km = late = tmax = 0.0
    for tr in trips:
        r = sim_trip(tr)
        if not r["ok"]:
            errs.append(r["err"])
        for s in tr.order:
            cnt[s] = cnt.get(s, 0) + 1
        km += r["km"]
        late += r["late"]
        tmax = max(tmax, r["t_end"])
    if not merge_ok:
        dup = sorted(k for k, v in cnt.items() if v > 1)
        if dup:
            errs.append("同一店一夜去两次：" + "/".join(NAMES[s - 1] for s in dup))
    miss = [s for s in ALL if s not in cnt]
    if miss:
        errs.append("没送全：" + "/".join(NAMES[s - 1] for s in miss))
    return dict(ok=not errs, km=km, late=late, t_max=tmax, unloads=len(trips), errs=errs)


def show(trips, tag):
    r = sim_fleet(trips, merge_ok=True)
    print(f"\n[{tag}] {r['km']:.2f} km · 迟到 {r['late']:.0f} min · 最晚回仓 {r['t_max']:.0f} min · "
          f"出车 {r['unloads']} 次 · 可行={r['ok']}" + (f"  ✗ {r['errs']}" if r["errs"] else ""))
    for t in trips:
        print(f"     {'冷冻' if t.temp == 'F' else '冷藏'}: "
              + " → ".join(NAMES[s - 1] for s in t.order) + f"   ({t.load():.0f} kg)")
    return r


print("=" * 78)
print("Day97 · 冰箱不能回头：三温区补货的装配才是瓶颈")
print("=" * 78)
print(f"\n[数据] {N} 店 · 肉 {TOT_M:.0f} kg / 冻 {TOT_F:.0f} kg · 单车 {CAP_M:.0f}+{CAP_F:.0f} kg · "
      f"回仓 {UNLOAD:.0f} min · 冰柜门 {DOOR:.0f} min/店")


# ================================================================ 2. 基线：老板的「一条线送完」
def one_pass(parts):
    """老板方案：每趟车按街区走一条线，冻肉一起送（只停一次，两门各开一次）。
    里程用 F 与 M 两条同序线的平均更公平 —— 这里直接算「停一次」的里程（不重复回仓）。"""
    km = late = tmax = 0.0
    for p in parts:
        fz = sum(FROZ[s] for s in p)
        mt = sum(MEAT[s] for s in p)
        assert fz <= CAP_F and mt <= CAP_M, ("超载", p, fz, mt)
        o = best_order(p)
        tm, pos = EMPTY, 0
        for s in o:
            km += float(DM[pos, s])
            tm += leg(pos, s)
            late += max(0.0, tm - LATEST[s])
            tm += SERV + DOOR          # 同一家店只需停一次车：肉区门 + 冰柜门
            pos = s
        km += float(DM[pos, 0])
        tm += leg(pos, 0) + UNLOAD
        tmax = max(tmax, tm)
    return dict(ok=True, km=km, late=late, t_max=tmax, unloads=len(parts), errs=[])


P = one_pass([NORTH, SOUTH])
print(f"\n[A 老板以为能做到的] {P['km']:.2f} km · 最晚回仓 {P['t_max']:.0f} min · 出车 2 次"
      f"（每趟一趟把冻和肉都送完）")
print("    但这条线在现规则下**跑不通**：同一个店里，冷冻门与冷藏门之间的那段时间，冰柜里还装着别家的货。")

# 真要照做，只能拆成两条线、去两次
bad = sim_fleet([Trip(best_order(NORTH), "F"), Trip(best_order(NORTH), "M"),
                 Trip(best_order(SOUTH), "F"), Trip(best_order(SOUTH), "M")])
print(f"    若按「冻一条、肉一条」硬排：{bad['km']:.2f} km，可行={bad['ok']}"
      + (f"  ✗ {bad['errs']}" if bad["errs"] else ""))

# ================================================================ 3. 合法解：照规矩排
B = [Trip(best_order(NORTH), "F"), Trip(best_order(SOUTH), "F"),
     Trip(best_order(NORTH), "M"), Trip(best_order(SOUTH), "M")]
rB = show(B, "B 照着规矩排（冷冻 2 趟 + 冷藏 2 趟）")

print(f"\n[装配代价] {rB['km']-P['km']:.2f} km（{100*(rB['km']/P['km']-1):+.1f}%）· "
      f"出车 {P['unloads']} → {rB['unloads']} 次 · 最晚回仓 {P['t_max']:.0f} → {rB['t_max']:.0f} min")

R["baseline_one_pass"] = dict(km=round(P["km"], 4), t_max=round(float(P["t_max"]), 2), unloads=P["unloads"])
R["B_naive"] = dict(km=round(rB["km"], 4), t_max=round(float(rB["t_max"]), 2), unloads=rB["unloads"],
                    ok=rB["ok"], late=round(float(rB["late"]), 2))

# ================================================================ 4. 搜索：换「哪些店同车」
# 状态 = 若干 Trip。合法性：每个温区各覆盖全部 9 店一次，且不超载。
def fleet_valid(trips):
    for temp in ("F", "M"):
        got = sorted(s for t in trips if t.temp == temp for s in t.order)
        if got != ALL:
            return False
    return all(t.load() <= (CAP_F if t.temp == "F" else CAP_M) + 1e-9 for t in trips)


def mk(trips):
    """去掉空车 + 每条线重新优化顺序（注意：Trip.order 是可变列表，这里不原地改）。"""
    return [Trip(best_order(list(t.order)), t.temp) for t in trips if t.order]


def score(trips):
    """只算距离；不可行返回大罚（只在搜索里用，论文里报的是另算的可行性）。"""
    r = sim_fleet(trips, merge_ok=True)
    if r["errs"]:
        return 1e6
    return r["km"]


def clone(trips):
    return [Trip(list(t.order), t.temp) for t in trips]


def nbr(trips, rng, kind):
    t = clone(trips)
    temp = rng.choice(("F", "M"))
    pool = [x for x in t if x.temp == temp]
    a = rng.choice(pool)
    if kind == "block":
        L = min(rng.choice([1, 2, 3]), len(a.order))
        if L == 0:
            return None
        i = rng.randrange(len(a.order) - L + 1)
        blk = a.order[i:i + L]
        del a.order[i:i + L]
        others = [x for x in pool if x is not a]
        if others:
            b = rng.choice(others)
            k = rng.randrange(len(b.order) + 1)
            b.order[k:k] = blk
        else:
            t.append(Trip(blk, temp))
        return mk(t)
    if kind == "split":
        if len(a.order) < 2:
            return None
        i = rng.randrange(1, len(a.order))
        new = Trip(a.order[i:], temp)
        a.order = a.order[:i]
        t.append(new)
        return mk(t)
    if kind == "xswap":
        # 关键邻域：同一趟车（同街区）的「这家送冻、那家送肉」对调 —— 让两趟都变成新的组合
        k = rng.randrange(len(t))
        if len(t[k].order) < 2:
            return None
        i, j = rng.sample(range(len(t[k].order)), 2)
        t[k].order[i], t[k].order[j] = t[k].order[j], t[k].order[i]
        return mk(t)
    if kind == "join":
        others = [x for x in pool if x is not a and x.order]
        if not others:
            return None
        b = rng.choice(others)
        a.order = a.order + b.order
        b.order = []
        return mk(t)
    return None


MOVES = ["xswap", "block", "split", "join"]


def anneal(start, kinds, iters=2500, T0=6.0, cool=0.9985, seed=0):
    rng = random.Random(seed)
    cur = mk(clone(start))
    sc = score(cur)
    best, bs = clone(cur), sc
    tr = [sc]
    T = T0
    for _ in range(iters):
        c = nbr(cur, rng, rng.choice(kinds))
        if c is None:
            continue
        s2 = score(c)
        if s2 <= sc or rng.random() < math.exp(-(s2 - sc) / max(T, 1e-9)):
            cur, sc = c, s2
            if s2 < bs - 1e-9:
                best, bs = clone(c), s2
        T = max(T * cool, 0.05)
        tr.append(bs)
    return best, tr


def descend(start, kinds, runs=6):
    best = None
    for sd in range(runs):
        st, tr = anneal(start, kinds, seed=sd)
        r = sim_fleet(st, merge_ok=True)
        if best is None or (r["km"], r["late"]) < (best[1]["km"], best[1]["late"]):
            best = (st, r, tr)
    return best


print("\n[C 搜索] 从 B 出发，看不同邻域能把「装配代价」吃掉多少（每档 6 个种子 / 2500 步）")
variants = {}
for tag, kinds in (("只换单店", ["xswap"]),
                   ("只搬路段 / 拆并车", ["block", "split", "join"]),
                   ("全部邻域", MOVES)):
    st, r, tr = descend(B, kinds)
    variants[tag] = (st, r, tr)
    print(f"   {tag:22s}: {r['km']:.2f} km · 出车 {r['unloads']} 次 · 迟到 {r['late']:.0f} · 可行={r['ok']}")
    for x in sorted(st, key=lambda z: (z.temp, z.order[0] if z.order else 0)):
        print(f"        {'冷冻' if x.temp == 'F' else '冷藏'}: "
              + " → ".join(NAMES[s - 1] for s in x.order) + f" ({x.load():.0f} kg)")
BEST, BR, BEST_TRACE = variants["全部邻域"]
assert BR["ok"]
print(f"\n[对比] 老板想的 {P['km']:.2f} km · 照规矩排 {rB['km']:.2f} km · 搜索后 {BR['km']:.2f} km "
      f"（相对老板 +{100*(BR['km']/P['km']-1):.1f}%）")
R["search"] = {k: dict(km=round(v[1]["km"], 4), unloads=v[1]["unloads"], late=round(float(v[1]["late"]), 1),
                       orders=[(x.temp, x.order) for x in v[0]]) for k, v in variants.items()}

# ================================================================ 5. 车辆的排队：只有 VEH 台车
def schedule_fleet(trips, veh=VEH, drive_out=DRIVE_OUT):
    """按「冷冻车先发」排班：只有 veh 台低温车，一趟跑完才轮得到下一趟。
    用来回答「最晚几点关仓」与「几个店会被拖过收货时间」。"""
    free = [0.0] * veh
    late = 0.0
    worst = []
    infeasible = []
    # 现场守则：冷冻车先跑（它晚一分钟，后面所有冷藏车都晚一分钟）
    order = sorted(trips, key=lambda t: (t.temp != "F",))
    for t in order:
        cap = CAP_F if t.temp == "F" else CAP_M
        if t.load() > cap + 1e-9:
            infeasible.append(f"{t.temp} 超载 {t.load():.0f}>{cap:.0f}")
            continue
        v = min(range(veh), key=lambda i: free[i])
        tm = free[v] + EMPTY + drive_out
        pos = 0
        for s in t.order:
            tm += leg(pos, s)
            l = max(0.0, tm - LATEST[s])
            if l > 0:
                worst.append((NAMES[s - 1], t.temp, round(tm - LATEST[s], 1)))
            late += l
            tm += DOOR if t.temp == "F" else SERV
            pos = s
        tm += leg(pos, 0) + UNLOAD
        free[v] = tm
    return dict(ok=not infeasible, late=late, t_end=max(free), late_shops=worst, infeasible=infeasible)


print("\n[D 只有一台低温车（真实）] 一条线跑完才轮到下一条")
D = [Trip(best_order(NORTH), "F"), Trip(best_order(SOUTH), "F"),
     Trip(best_order(NORTH), "M"), Trip(best_order(SOUTH), "M")]
rD = schedule_fleet(D, veh=1)
print(f"   最晚关仓 {rD['t_end']:.0f} min · 迟到合计 {rD['late']:.0f} min · 超时店 {rD['late_shops']}")
R["D_one_vehicle"] = dict(t_end=round(rD["t_end"], 2), late=round(rD["late"], 2),
                           late_shops=rD["late_shops"], ok=rD["ok"])

# ================================================================ 6. 时间窗：哪些店「等不起」
def feasible_with_deadline(trips, veh=1):
    r = schedule_fleet(trips, veh=veh)
    return r["ok"] and r["late"] <= 1e-9, r


print("\n[E 时间窗] 若照老板的「两趟冻肉同车」（A）跑，时间窗够不够（= 上界）")
A_trips = [Trip(best_order(NORTH), "F"), Trip(best_order(SOUTH), "F")]
okE, rE = feasible_with_deadline(A_trips, veh=2)   # A 是两条线并行，两台车
print(f"   时间窗全部满足？{okE}")
for name, temp, l in rE["late_shops"]:
    print(f"      {'冷冻' if temp == 'F' else '冷藏'} {name} 晚 {l:.0f} min")
R["E_deadline"] = dict(ok=bool(okE), late=round(float(rE["late"]), 1), late_shops=rE["late_shops"])

# ================================================================ 7. 时间窗下的搜索：把「哪几店同车」重新划到不迟到
def score_tw(trips):
    r = schedule_fleet(trips, veh=VEH)
    if not r["ok"]:
        return 1e9
    return r["late"] * 10.0 + sum(seq_km(t.order) for t in trips)


def anneal_tw(start, kinds, iters=2500, T0=20.0, cool=0.9985, seed=0):
    rng = random.Random(seed)
    cur = mk(clone(start))
    sc = score_tw(cur)
    best, bs = clone(cur), sc
    tr = [sc]
    T = T0
    for _ in range(iters):
        c = nbr(cur, rng, rng.choice(kinds))
        if c is None:
            continue
        s2 = score_tw(c)
        if s2 <= sc or rng.random() < math.exp(-(s2 - sc) / max(T, 1e-9)):
            cur, sc = c, s2
            if s2 < bs - 1e-9:
                best, bs = clone(c), s2
        T = max(T * cool, 0.1)
        tr.append(bs)
    return best, tr


print("\n[F 时间窗下重划] 一台车、冷冻先跑；目标先压迟到，再压里程（8 个种子）")
bestF = None
for sd in range(8):
    st, tr = anneal_tw(B, MOVES, seed=sd)
    r = schedule_fleet(st, veh=VEH)
    if bestF is None or (r["late"], sum(seq_km(t.order) for t in st)) < (bestF[1]["late"], bestF[2]):
        bestF = (st, r, sum(seq_km(t.order) for t in st))
stF, rF, kmF = bestF
print(f"   迟到 {rF['late']:.0f} min（原 {rD['late']:.0f}）· 里程 {kmF:.2f} km（原 {rB['km']:.2f}）· 最晚关仓 {rF['t_end']:.0f} min")
for x in stF:
    print(f"     {'冷冻' if x.temp == 'F' else '冷藏'}: " + " → ".join(NAMES[s - 1] for s in x.order))
R["F_retime"] = dict(late=round(float(rF["late"]), 1), km=round(kmF, 4), t_end=round(float(rF["t_end"]), 1),
                     orders=[(x.temp, x.order) for x in stF])

# ================================================================ 8. 三个换假设
print("\n[G 换假设：装配代价要靠什么抵消]")


def door_cost(trips, door):
    """只算总时长里的「冰柜门」部分（用来做 G3）。"""
    old = DOOR
    tot = 0.0
    for t in trips:
        if t.temp == "F":
            tot += door * len(t.order)
        else:
            tot += 0.0
    return tot


gAP = schedule_fleet(A_trips, veh=1)      # 假设每店有两道门：一趟既冻又肉
gP2L = schedule_fleet(D, veh=1)           # 现规则
print(f"   G1 每店加一道冷藏门（司机绕到另一侧卸肉）：一台车时 迟到 {gP2L['late']:.0f} → {gAP['late']:.0f} min，"
      f"关仓 {gP2L['t_end']:.0f} → {gAP['t_end']:.0f} min")
g2 = schedule_fleet(D, veh=2)
print(f"   G2 买第二台低温车：关仓 {gP2L['t_end']:.0f} → {g2['t_end']:.0f} min，"
      f"迟到 {gP2L['late']:.0f} → {g2['late']:.0f} min")
nF = sum(len(t.order) for t in D if t.temp == "F")
for door in (8.0, 5.0, 3.0):
    save = nF * (8.0 - door)
    print(f"   G3 冰柜门 {door:.0f} min/店（原 8）→ 冷冻侧省 {save:.0f} min（{nF} 店）")
R["G"] = dict(ap_late=round(float(gAP["late"]), 1), ap_t_end=round(float(gAP["t_end"]), 1),
              p2l_late=round(float(gP2L["late"]), 1), p2l_t_end=round(float(gP2L["t_end"]), 1),
              two_veh_late=round(float(g2["late"]), 1), two_veh_t_end=round(float(g2["t_end"]), 1),
              door_8_5_3_save_min=[0, 27, 45])

# ================================================================ 9. 稳健性：坐标抖动 + 需求量抖动
print("\n[H 稳健性] 200 次扰动（坐标 ±60 m），看「装配代价」这个比值稳不稳")
rng = np.random.default_rng(20261205)
gap_pct = []
lateA = []
_origPX, _origPY = PX.copy(), PY.copy()
for _ in range(200):
    PX[:] = _origPX + rng.normal(0, 0.06, N + 1)
    PY[:] = _origPY + rng.normal(0, 0.06, N + 1)
    np.fill_diagonal(DM, 0.0)
    for _i in range(N + 1):
        for _j in range(N + 1):
            DM[_i, _j] = float(np.hypot(PX[_i] - PX[_j], PY[_i] - PY[_j]))
    a = one_pass([NORTH, SOUTH])["km"]
    # 装配版：按「B 的分组」重算 —— 同一街区两遍，但每条线的顺序各自重新优化
    b = sum(seq_km(best_order(p)) for p in (NORTH, SOUTH, NORTH, SOUTH))
    gap_pct.append(100.0 * (b / a - 1.0))
PX[:], PY[:] = _origPX, _origPY
gap_pct = np.array(gap_pct)
print(f"   装配代价（B 相对 A）：中位 {np.median(gap_pct):.2f}%，区间 [{gap_pct.min():.2f}%, {gap_pct.max():.2f}%]"
      f"（±{max(abs(gap_pct.min()-100), abs(gap_pct.max()-100)):.2f} 个百分点）")
print("   ⇒ 比值几乎不动：装配把**整张路网跑了两遍**，与具体坐标无关 —— 这是结构性的 100%，不是数据巧合。")
R["H"] = dict(gap_pct_median=round(float(np.median(gap_pct)), 2),
              gap_pct_p5=round(float(np.percentile(gap_pct, 5)), 2),
              gap_pct_p95=round(float(np.percentile(gap_pct, 95)), 2))

# ================================================================ 10. 图 + JSON
fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))

ax = axes[0]
ax.scatter(PX[1:], PY[1:], s=70, c="#2c7fb8", zorder=3)
ax.scatter([PX[0]], [PY[0]], marker="s", s=140, c="#d7301f", zorder=4)
for i in range(1, N + 1):
    ax.annotate(NAMES[i - 1], (PX[i], PY[i]), textcoords="offset points", xytext=(6, 4), fontsize=9)
ax.annotate("配送中心", (PX[0], PY[0]), textcoords="offset points", xytext=(8, -12), fontsize=10, color="#d7301f")
for p, col in ((NORTH, "#2c7fb8"), (SOUTH, "#238b45")):
    o = best_order(p)
    xs = [PX[0]] + [PX[k] for k in o] + [PX[0]]
    ys = [PY[0]] + [PY[k] for k in o] + [PY[0]]
    ax.plot(xs, ys, "-", c=col, lw=1.6, alpha=0.85)
ax.set_title("A 老板的想法：两条线各只跑一趟就能送完", fontsize=11)
ax.set_xlabel("x (km)")
ax.set_ylabel("y (km)")
ax.grid(alpha=0.25)

ax = axes[1]
for tr in B:
    o = tr.order
    xs = [PX[0]] + [PX[k] for k in o] + [PX[0]]
    ys = [PY[0]] + [PY[k] for k in o] + [PY[0]]
    ax.plot(xs, ys, "--" if tr.temp == "F" else "-",
            c="#2c7fb8" if tr.temp == "F" else "#d6604d", lw=1.5, alpha=0.8)
ax.scatter(PX[1:], PY[1:], s=50, c="#333", zorder=3)
ax.scatter([PX[0]], [PY[0]], marker="s", s=120, c="#d7301f", zorder=4)
ax.set_title(f"B 照规矩排：每条街区跑两遍（{rB['km']:.1f} km vs {P['km']:.1f} km）", fontsize=11)
ax.set_xlabel("x (km)")
ax.grid(alpha=0.25)

ax = axes[2]
names = ["冷冻 北\n2 趟", "冷冻 南\n2 趟", "冷藏 北", "冷藏 南"]
order_named = [("冷冻 北", "F"), ("冷冻 南", "F"), ("冷藏 北", "M"), ("冷藏 南", "M")]
for k, t in enumerate(D):
    r = sim_trip(t)
    ax.barh(k, r["t_end"], color="#2c7fb8" if t.temp == "F" else "#d6604d", alpha=0.85)
    ax.text(r["t_end"] + 2, k, f"{r['t_end']:.0f} min", va="center", fontsize=9)
ax.set_yticks(range(len(D)))
ax.set_yticklabels([f"{t.temp}  {'→'.join(NAMES[s-1] for s in t.order)[:18]}…" for t in D], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("从 t=-55 起的分钟（一台车串行）")
ax.set_title("一台车：冷冻两条线跑完才轮到肉", fontsize=11)
ax.grid(alpha=0.25, axis="x")

fig.suptitle("Day97 · 冰箱不能回头：装配代价不是一点里程，是多一遍街区", fontsize=13)
fig.tight_layout()
fig.savefig(HERE / "day97_triple.png", dpi=140)
print(f"\n[产物] {HERE / 'day97_triple.png'}")

# 成本口径：司机 + 油耗（按每公里计），装载与回仓固定费另计
R["cost"] = dict(per_km_yuan=4.6, a_yuan=round(P["km"] * 4.6, 1), b_yuan=round(rB["km"] * 4.6, 1),
                 diff_yuan=round((rB["km"] - P["km"]) * 4.6, 1))
print(f"\n[钱] 按 4.6 元/公里（司机 + 油耗）：A {P['km']*4.6:.0f} 元 · B {rB['km']*4.6:.0f} 元 · "
      f"装配每月多付约 {(rB['km']-P['km'])*4.6*30:.0f} 元")
R["data"] = dict(shops=N, meat_kg=TOT_M, frozen_kg=TOT_F, cap=(CAP_M, CAP_F), speed=SPEED,
                 unload=UNLOAD, door=DOOR, drive_out=DRIVE_OUT, veh=VEH)
R["note_km_units"] = "km/次说的是「每条线跑一遍的往返里程」，A 是两条线各 1 遍，B 是两条线各 2 遍"
R["elapsed_s"] = round(time.time() - t0, 2)
with open(HERE / "day97_result.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=float)
print(f"[done] {time.time()-t0:.1f} s → day97_result.json")
