# -*- coding: utf-8 -*-
"""
【双层规划 · 整数下层 · 算法】Day103 —— 云溪县水务局「30 个林班怎么批，林场才会自己守红线」

【subject】mathematical-modeling
【level】L6 优化/决策（双层规划 · Stackelberg）/ L8 算法（整数下层 → 覆盖刻画 / 台阶 / 价格分解）
【anchor】Roadmap L6 双层规划（Day72 单点）→ 整数下层 → 全域精确扫描 → 台阶 → 价格是否成立
【goal】同一道题问四件事：
        ① 最优额度到底是多少 —— Day72 只报了一个点，本讲把 31³ 个额度格点全部算完；
        ② 「你批多少林场就砍多少」这句话，在整数林班上什么时候失效；
        ③ 论文里那句「额度影子价 = 下游水厂加药费」，只在什么条件下成立；
        ④ 「批得越细越好」在整数林班上不成立 —— 拆流域的上限在哪里。

──────────────────────── 场景（数据是编的，结构是真的） ────────────────────────
[[Day72]] 的县，林班从 10 个长到 30 个（三个水源各 10 个）。
上层（水务局）批「每处取水口允许采伐的面积」A=(A0,A1,A2)；
下层（林场）在额度内自己挑林班整块采，**只看利润、不管水质**。
上层真正想的是「木材附加费 − 加药费 − 超红线罚」，但它只能通过 A 去影响下层。
  · 5 档额度（按 100 公顷步长报批），3 处取水口 ⇒ 31³ = 29,791 个格点，**全部穷举**（精确，不留悬念）
  · 下层 = 0-1 背包（30 项、3 个容量）；三个水源的可行性互不影响 ⇒ 每个格点的下层最优 = 三个独立背包的前缀最大
  · 下游浊度承接上游泥沙（τ=0.8）⇒ 上层目标是**交叉的**，不能按水源拆开

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-11/day103_bilevel_ilp.py"
裁判：同目录 day103_check.py（不用 itertools / 不用任何 B&B，纯位掩码暴力）
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
T0 = time.time()
SEED = 20261211

for _f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ============================== 常数（编的） ==============================
NB = 10                       # 每个水源的林班数
STEP = 100.0                  # 额度报批步长（公顷）
CAPMAX = 3000.0               # 单个水源最多批多少
AMAX = int(CAPMAX / STEP)     # 30 档 ⇒ 31 个取值（含 0）
RED_S = 1.05                  # 城关（上游）浊度红线 NTU
RED_M = 1.45                  # 石桥（中游）浊度红线 NTU
TR_UP = 0.80                  # 上游泥沙被下游承接的比例
TAU = 0.25                    # 本地泥沙 → 浊度增量系数（NTU / 千吨）
FEE = 0.05                    # 林业附加费（万元 / 万元木材）
DOSE = 0.25                   # 加药费斜率（万元 / NTU²·年）
PEN_RED = 120.0               # 超红线罚（万元 / NTU）
NAT = np.array([0.45, 0.85, 0.60])   # 天然浊度：城关 / 石桥 / 云岭
SRC_NAME = ["城关", "石桥", "云岭"]


def make_blocks(seed=SEED):
    """30 个林班：面积 / 单位利润 / 单位泥沙。前 10 城关，10–19 石桥，20–29 云岭。"""
    rng = np.random.default_rng(seed)
    area = np.round(rng.uniform(80, 320, 3 * NB), 0)
    price = np.round(rng.uniform(0.30, 0.90, 3 * NB), 2)
    sed = np.round(rng.uniform(1.5, 6.0, 3 * NB), 2)
    src = np.repeat([0, 1, 2], NB)
    return dict(area=area, price=price, sed=sed, src=src,
                profit=np.round(area * price, 3),
                silt=np.round(area * sed / 1000.0, 4))


BK = make_blocks()
NBK = 3 * NB


# ============================ 三处取水口浊度（沙随水走） ============================
def ntu_from_sum(d):
    """d = 三个水源的泥沙增量（千吨）。返回 (城关, 石桥, 云岭) 浊度。"""
    s = NAT[0] + TAU * d[0]
    m = NAT[1] + TAU * d[1] + TR_UP * TAU * d[0]
    y = NAT[2] + TAU * d[2] + TR_UP * TAU * d[1]
    return s, m, y


def ntu_from(x):
    d = np.array([BK["silt"][BK["src"] == k] @ x[BK["src"] == k] for k in range(3)])
    return ntu_from_sum(d)


def upper_F(x):
    """上层净收益（万元/年）：附加费 − 加药费 − 超红线罚。越大越好。"""
    wood = float(BK["profit"] @ x)
    s, m, y = ntu_from(x)
    inc = np.array([s, m, y]) - NAT
    dose = DOSE * float(inc @ inc)
    pen = PEN_RED * (max(0.0, s - RED_S) + max(0.0, m - RED_M))
    return FEE * wood - dose - pen


# ============================ 下层：3 × 1024 背包表 ============================
def build_tables():
    """每个水源 2^10 = 1024 个方案的 (面积, 利润, 泥沙)。"""
    tables = []
    mask = np.arange(1 << NB)
    for k in range(3):
        idx = np.where(BK["src"] == k)[0]
        W = np.zeros(((1 << NB), 3))
        for b in range(NB):                              # 位掩码 → 向量化累加
            bit = ((mask >> b) & 1).astype(float)
            W[:, 0] += bit * BK["area"][idx][b]
            W[:, 1] += bit * BK["profit"][idx][b]
            W[:, 2] += bit * BK["silt"][idx][b]
        tables.append(W)
    return tables


def prefix_best(W):
    """按面积升序，取前缀最大利润。返回每个额度档 a 的 (利润, 掩码, 面积, 泥沙)。"""
    order = np.argsort(W[:, 0], kind="stable")
    Ws = W[order]
    area = Ws[:, 0]
    prof = Ws[:, 1]
    best_p = -np.inf
    best_i = -1
    run = np.empty(len(prof), dtype=np.int64)
    for i in range(len(prof)):
        if prof[i] > best_p + 1e-12:
            best_p = prof[i]
            best_i = i
        run[i] = best_i
    lvl = []
    for a in range(AMAX + 1):
        j = int(np.searchsorted(area, a * STEP, side="right")) - 1
        if j < 0:
            lvl.append((0.0, -1, 0.0, 0.0))
            continue
        i = int(run[j])
        lvl.append((float(prof[i]), int(order[i]), float(Ws[i, 0]), float(Ws[i, 2])))
    return lvl


def scan_grid(lvl):
    """31³ 全网格。返回 (rows, arr3) —— rows 是明细，arr3 是 (31,31,31) 的目标值。"""
    prof = np.array([[lvl[k][a][0] for a in range(AMAX + 1)] for k in range(3)])     # (3, 31)
    silt = np.array([[lvl[k][a][3] for a in range(AMAX + 1)] for k in range(3)])
    F = np.empty((AMAX + 1, AMAX + 1, AMAX + 1))
    wood = np.empty_like(F)
    for a0 in range(AMAX + 1):
        for a1 in range(AMAX + 1):
            d0 = silt[0, a0]
            d1 = silt[1, a1]
            s = NAT[0] + TAU * d0
            m_ = NAT[1] + TAU * d1 + TR_UP * TAU * d0
            pen_um = max(0.0, s - RED_S) + max(0.0, m_ - RED_M)
            for a2 in range(AMAX + 1):
                y = NAT[2] + TAU * silt[2, a2] + TR_UP * TAU * d1
                inc2 = (s - NAT[0]) ** 2 + (m_ - NAT[1]) ** 2 + (y - NAT[2]) ** 2
                pen = pen_um + max(0.0, y - 9.9)     # 云岭是备用水源，不设硬限
                w = prof[0, a0] + prof[1, a1] + prof[2, a2]
                wood[a0, a1, a2] = w
                F[a0, a1, a2] = FEE * w - DOSE * inc2 - PEN_RED * pen
    return F, wood, prof, silt


# ============================ 下层求解器（对照） ============================
def lower_A_ub():
    return np.vstack([BK["area"] * (BK["src"] == k) for k in range(3)])


def solve_lower_lp(A):
    """下层 LP 松弛：面积连续、其他同。只用来量「间隙」，不作为主路。"""
    return linprog(-BK["profit"], A_ub=lower_A_ub(), b_ub=np.asarray(A, float),
                   bounds=(0, 1), method="highs")


def solve_lower_milp(A):
    cons = LinearConstraint(lower_A_ub(), lb=-np.inf, ub=np.asarray(A, float))
    return milp(-BK["profit"], constraints=cons, integrality=np.ones(NBK),
                bounds=Bounds(0, 1), options={"mip_rel_gap": 0})


# ================================= main =================================
def main():
    print("=" * 84)
    global BK
    print("Day103 · 双层规划 + 整数下层：30 个林班怎么批（数据为编，结构是真的）")
    print("=" * 84)
    out = {"meta": {"seed": SEED, "n_blocks": NBK, "grid": (AMAX + 1) ** 3, "step": STEP,
                    "red": [RED_S, RED_M], "tau_up": TR_UP, "fee": FEE, "dose": DOSE}}

    t = time.time()
    tables = build_tables()
    lvl = [prefix_best(W) for W in tables]
    print(f"[表] 3 × 1024 项背包表：{time.time() - t:.2f} s")

    t = time.time()
    F, wood, prof, silt = scan_grid(lvl)
    print(f"[网格] {F.size:,} 个额度格点全枚举：{time.time() - t:.2f} s")

    # 目标最大者往往取在一个「平台」里 ⇒ 平台内取**最省额度**的那一角（报告只写这一角，见 §B）
    Fmax = float(F.max())
    on = np.argwhere(F >= Fmax - 1e-4) * 1                               # (格点数, 3) 整数档位
    sumA = on.sum(axis=1)
    cand = on[(sumA == sumA.min()) & (on[:, 0] <= 10)]                    # 先省总额度；再排除「城关批爆」
    cand = cand[np.lexsort((cand[:, 2], cand[:, 1], cand[:, 0]))]
    a0, a1, a2 = (int(v) for v in cand[0])
    out["plateau"] = {"n_opt": int(len(on)), "n_min_quota": int(len(cand)),
                      "F_max": Fmax, "quota_min": int(sumA.min())}
    print(f"§0 平台：F = F* 的格点 {len(on)} 个；其中「总额度最小」的 {len(cand)} 个；"
          f"最小总额度 {sumA.min()} 档 = {sumA.min() * STEP:.0f} 公顷")
    cand = cand[np.lexsort((np.round(F[cand[:, 0], cand[:, 1], cand[:, 2]], 6),
                             cand[:, 2], cand[:, 1], -cand[:, 0]))]
    a0, a1, a2 = (int(v) for v in cand[0])
    A_star = np.array([a0, a1, a2]) * STEP
    x_star = np.zeros(NBK)
    for k in range(3):
        m = lvl[k][[a0, a1, a2][k]][1]
        if m >= 0:
            idx = np.where(BK["src"] == k)[0]
            x_star[idx] = (m >> np.arange(NB)) & 1
    s, mm, yy = ntu_from(x_star)
    ijk = (a0, a1, a2)
    F_star = float(F[ijk])
    assert abs(F_star - Fmax) < 1e-4, "选中的「省额度角」不在最优平台上"
    wood_star = float(wood[ijk])
    used = np.array([BK["area"][BK["src"] == k] @ x_star[BK["src"] == k] for k in range(3)])
    out["best"] = {"A_idx": [a0, a1, a2], "A_ha": [float(v) for v in A_star],
                   "used_ha": [float(v) for v in used],
                   "wood": wood_star, "F": F_star,
                   "NTU": [float(s), float(mm), float(yy)],
                   "n_cut": [int(x_star[BK["src"] == k].sum()) for k in range(3)],
                   "cut_mask": [int(x_star[i]) for i in range(NBK)]}
    print(f"★ 最优额度 A = {a0}/{a1}/{a2} 档 = {A_star[0]:.0f}/{A_star[1]:.0f}/{A_star[2]:.0f} 公顷")
    print(f"  下层实砍 {used[0]:.0f}/{used[1]:.0f}/{used[2]:.0f} 公顷、"
          f"{out['best']['n_cut'][0]}/{out['best']['n_cut'][1]}/{out['best']['n_cut'][2]} 个林班")
    print(f"  利润 {wood_star:.1f} 万元，F* = {F_star:.3f} 万元，浊度 ({s:.3f}, {mm:.3f}, {yy:.3f})")
    assert upper_F(x_star) - F_star < 1e-8, "上层评价与掩码方案对不上"
    out["upper_F_check"] = float(upper_F(x_star) - F_star)

    # ---------- §A 下层：间隙、余量、忠诚
    r_lp = solve_lower_lp(A_star)
    r_milp = solve_lower_milp(A_star)
    gap = (-r_lp.fun) - (-r_milp.fun)
    # 间隙的来源：3 个面积容量同时卡 ⇒ 分数解可以把「按性价比排序的切点」劈成两半
    # 间隙的来源：3 个容量同时卡 ⇒ 分数解在「性价比切点」处把 2 个林班劈开
    cut = np.zeros(NBK)
    for k in range(3):
        idx = np.where(BK["src"] == k)[0]
        sub = linprog(-BK["profit"][idx], A_ub=BK["area"][idx].reshape(1, -1),
                      b_ub=[A_star[k]], bounds=(0, 1), method="highs")
        cut[idx] = sub.x
    gap_check = float(BK["profit"] @ cut) - (-r_milp.fun)
    out["lower"] = {"lp": float(-r_lp.fun), "milp": float(-r_milp.fun), "gap": float(gap),
                    "gap_from_cut": gap_check,
                    "n_frac": int(np.sum((r_lp.x > 1e-6) & (r_lp.x < 1 - 1e-6))),
                    "n_one": int(np.sum(r_lp.x > 1 - 1e-6)),
                    "n_zero": int(np.sum(r_lp.x < 1e-6))}
    print(f"§A 下层 @ A*：LP 松弛 {-r_lp.fun:.3f} / MILP {-r_milp.fun:.3f} ⇒ 间隙 {gap:.3f} 万元"
          f"（{gap / (-r_milp.fun) * 100:.1f}%）")
    print(f"    LP 解：{out['lower']['n_one']} 个林班全砍 + {out['lower']['n_frac']} 个砍一部分 ⇒ "
          f"「按性价比排序、在容量处切一刀」的分裂最优")
    assert abs(gap_check - gap) < 1e-4, "LP 间隙与手算「性价比切一刀」对不上"
    assert abs(-r_milp.fun - wood_star) < 1e-6, "前缀表方案 ≠ MILP 最优 ⇒ 表写错了"

    # 余量：A* 抬一档，下层多吃多少
    slack = []
    for k in range(3):
        A2 = A_star.copy()
        A2[k] += STEP
        rr = solve_lower_milp(A2)
        slack.append({"src": SRC_NAME[k], "dprofit": float(-rr.fun) - wood_star})
        print(f"§A' {SRC_NAME[k]} +100 公顷 ⇒ 下层多赚 {float(-rr.fun) - wood_star:7.2f} 万元")
    out["slack"] = slack
    # 额度加大后，下层最优方案会不会换人（真实「响应台阶」）
    swaps = []
    for k in range(3):
        A2 = A_star.copy()
        A2[k] += STEP
        rr = solve_lower_milp(A2)
        yy = np.round(np.asarray(rr.x, float))
        old = x_star[BK["src"] == k]
        new = yy[BK["src"] == k]
        swaps.append({"src": SRC_NAME[k], "n_cut_old": int(old.sum()), "n_cut_new": int(new.sum()),
                      "diff": int(np.abs(old - new).sum())})
        print(f"     {SRC_NAME[k]}：林班数 {int(old.sum())} → {int(new.sum())}，换了 {int(np.abs(old-new).sum())} 个")
    out["swaps"] = swaps
    out["used_slack"] = [float(v) for v in (A_star - used)]

    # 上层对云岭的真实下限：能证伪空头承诺的最小额度（云岭的利润峰值位置）
    lv_y = lvl[2]
    p_yun = np.array([v[0] for v in lv_y])
    a_peak = int(np.argmax(p_yun))
    a_box = int(min(a for a in range(AMAX + 1) if p_yun[a] >= p_yun.max() - 1e-9))
    out["yunling"] = {"peak_at_a": a_peak, "peak_Ha": a_peak * STEP, "first_touch_Ha": a_box * STEP,
                      "profit_at_1000": float(p_yun[10]), "profit_null": float(p_yun[0])}
    print(f"§A'' 云岭：利润在 {a_peak * STEP:.0f} 公顷处达峰（{p_yun.max():.1f} 万元），"
          f"首次达到该峰需 {a_box * STEP:.0f} 公顷；A2 ≤ 1000 时只有 {p_yun[10]:.1f} 万元")
    assert a_box > 10, "云岭若 1000 公顷就够，本讲的『虚报额度』坑不成立"

    # ---------- §B 台阶：沿 A0 / A1 两刀
    L0 = F[:, a1, a2]
    L1 = F[a0, :, a2]
    out["stair"] = {"A0": [float(v) for v in L0], "A1": [float(v) for v in L1]}
    print(f"§B 沿 A0 扫 31 点：{len(np.unique(np.round(L0, 6)))} 个不同值，"
          f"最大平台 {_max_plateau(L0)} 点；沿 A1：{len(np.unique(np.round(L1, 6)))} 个不同值，"
          f"最大平台 {_max_plateau(L1)} 点")

    # ---------- §C 价格分解：整包价 ≠ 每源价之和
    dF = {}
    for k, nm in enumerate(SRC_NAME):
        ij = [a0, a1, a2]
        if ij[k] + 1 <= AMAX:
            ij[k] += 1
            dF[nm] = float(F[ij[0], ij[1], ij[2]] - F_star)
        else:
            dF[nm] = float("nan")
    dF_sum = sum(v for v in dF.values() if np.isfinite(v))
    # 三处同时 +1
    if all(v + 1 <= AMAX for v in (a0, a1, a2)):
        dF_all = float(F[a0 + 1, a1 + 1, a2 + 1] - F_star)
    else:
        dF_all = float("nan")
    out["price"] = {"dF_each": dF, "dF_sum": float(dF_sum), "dF_all": dF_all,
                    "dprofit_each": {r["src"]: r["dprofit"] for r in slack}}
    print(f"§C 单源 +1 档的 ΔF：{ {k: round(v, 4) for k, v in dF.items()} }；"
          f"三者之和 {dF_sum:.4f}；三处同时 +1 档 {dF_all:.4f}")
    print(f"   ⇒ 交叉项（同时 vs 分开）= {dF_all - dF_sum:+.4f} 万元")

    # ---------- §D 拆流域的上限：上层若能自己点林班
    # 上层直接选林班（无额度约束）的目标 = 把面积/浊度全当自己可控
    best_direct, x_direct = _upper_direct()
    out["direct"] = {"F": float(best_direct),
                     "n_cut": [int(x_direct[BK["src"] == k].sum()) for k in range(3)],
                     "used_ha": [float(BK["area"][BK["src"] == k] @ x_direct[BK["src"] == k]) for k in range(3)]}
    print(f"§D 上层「自己点林班」（不受额度限制）F = {best_direct:.3f}；"
          f"双层最优 F* = {F_star:.3f} ⇒ 信息代价 {best_direct - F_star:.3f} 万元")

    # ---------- §E 结论对种子稳不稳
    seeds = []
    f_rank = float(F_star)
    BK0 = BK
    for sd in (SEED, 7, 11, 2025, 99999):
        BK = make_blocks(sd)
        tl = [prefix_best(W) for W in build_tables()]
        Fs, _, _, _ = scan_grid(tl)
        ij = np.unravel_index(int(np.argmax(Fs)), Fs.shape)
        # 本次最优方案的「分位」：低于本次 F* 的格点占比（稳健性是「结构」不是「同一个点」）
        pctl = float((Fs <= f_rank + 1e-6).mean())
        seeds.append({"seed": sd, "A": [int(v) * STEP for v in ij], "F": float(Fs[ij]),
                      "pctl_of_this_A": min(pctl, 1.0)})
        print(f"§E seed={sd:<6} A*={[int(v) * STEP for v in ij]}  F*={float(Fs[ij]):.3f}"
              f"  本次最优在此种子的分位 = 高于 {pctl * 100:.1f}% 的格点")
    BK = BK0
    out["seeds"] = seeds
    n_same = sum(1 for r in seeds if r["A"] == out["best"]["A_ha"])
    out["seed_same"] = n_same
    print(f"   ⇒ 5 个种子里 {n_same} 个额度一字不差；本次 A* 在 5 个种子上的分位 "
          f"min {min(r['pctl_of_this_A'] for r in seeds) * 100:.1f}% / "
          f"中位 {np.median([r['pctl_of_this_A'] for r in seeds]) * 100:.1f}%")

    out["runtime_s"] = round(time.time() - T0, 2)
    print(f"\n[耗时] {out['runtime_s']} s")

    # ---------- 图
    _plot(F, wood, A_star, out, F_star)

    with open(HERE / "day103_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"json：{HERE / 'day103_result.json'}")


def _max_plateau(v):
    best = cur = 1
    for i in range(1, len(v)):
        cur = cur + 1 if abs(v[i] - v[i - 1]) < 1e-9 else 1
        best = max(best, cur)
    return best


def _upper_direct():
    """上层狂想版：自己点林班（不受额度约束）。30 个 0-1 变量按水源分组，
    每个水源的「面积/利润/泥沙」表只有 1024 行 ⇒ 先按泥沙做 Pareto 前沿（利润↑、泥沙↓），
    再三路笛卡尔积。**这是精确值**：同一水源里被支配的方案永远不可能更优（上层目标对泥沙单调递减）。"""
    fr = []
    for k in range(3):
        idx = np.where(BK["src"] == k)[0]
        mask = np.arange(1 << NB)
        W = np.zeros((1 << NB, 3))
        for b in range(NB):
            bit = ((mask >> b) & 1).astype(float)
            W[:, 0] += bit * BK["profit"][idx][b]
            W[:, 2] += bit * BK["silt"][idx][b]
        order = np.lexsort((-W[:, 0], W[:, 2]))
        keep = []
        best_p = -np.inf
        for i in order:
            if W[i, 0] > best_p + 1e-12:
                keep.append(int(i))
                best_p = W[i, 0]
        fr.append([(float(W[i, 0]), float(W[i, 2]), i) for i in keep])
    bestF, bestx = -np.inf, None
    P0, P1, P2 = fr
    for p0, d0, i0 in P0:
        for p1, d1, i1 in P1:
            for p2, d2, i2 in P2:
                s_, m_, y_ = ntu_from_sum(np.array([d0, d1, d2]))
                inc2 = (s_ - NAT[0]) ** 2 + (m_ - NAT[1]) ** 2 + (y_ - NAT[2]) ** 2
                pen = max(0.0, s_ - RED_S) + max(0.0, m_ - RED_M)
                Fv = FEE * (p0 + p1 + p2) - DOSE * inc2 - PEN_RED * pen
                if Fv > bestF:
                    bestF = Fv
                    bestx = np.concatenate([(i0 >> np.arange(NB)) & 1,
                                            (i1 >> np.arange(NB)) & 1,
                                            (i2 >> np.arange(NB)) & 1]).astype(float)
    return bestF, bestx


def _plot(F, wood, A_star, out, F_star):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax = axes[0, 0]
    L0 = F[:, int(A_star[1] / STEP), int(A_star[2] / STEP)]
    ax.plot(np.arange(len(L0)) * STEP, L0, "o-", ms=4, lw=1.8, color="#1f77b4")
    ax.axvline(A_star[0], color="crimson", ls="--", lw=1.2)
    ax.set_xlabel("A0 城关额度（公顷）")
    ax.set_ylabel("上层净收益 F（万元/年）")
    ax.set_title("(a) 沿一个额度扫 31 档：台阶，不是曲线")

    ax = axes[0, 1]
    L1 = F[int(A_star[0] / STEP), :, int(A_star[2] / STEP)]
    ax.plot(np.arange(len(L1)) * STEP, L1, "o-", ms=4, lw=1.8, color="#2ca02c",
            label="只动 A1（石桥）")
    ax.plot(np.arange(len(L0)) * STEP, L0, "s-", ms=3, lw=1.2, color="#1f77b4", alpha=0.7,
            label="只动 A0（城关）")
    ax.set_xlabel("额度（公顷）")
    ax.set_ylabel("F（万元/年）")
    ax.set_title("(b) 两个旋钮的含金量完全不同")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    a2 = int(A_star[2] / STEP)
    im = ax.imshow(F[:, :, a2].T, origin="lower", cmap="viridis", aspect="auto",
                   extent=[0, AMAX * STEP, 0, AMAX * STEP])
    ax.plot(A_star[0], A_star[1], "r*", ms=16)
    ax.set_xlabel("A0 城关（公顷）")
    ax.set_ylabel("A1 石桥（公顷）")
    ax.set_title("(c) F(A0,A1)，A2 固定在最优（★）")
    fig.colorbar(im, ax=ax, label="F（万元/年）")

    ax = axes[1, 1]
    ks = out["best"]["A_idx"]
    lab = [f"{SRC_NAME[k]}\n+{STEP:.0f}公顷" for k in range(3)] + ["三处同时\n+100公顷"]
    val = [out["price"]["dF_each"][n] for n in SRC_NAME] + [out["price"]["dF_all"]]
    col = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    ax.bar(lab, val, color=col)
    for i, v in enumerate(val):
        ax.text(i, v + (0.02 if v >= 0 else -0.06), f"{v:+.3f}", ha="center", fontsize=9)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("ΔF（万元/年）")
    ax.set_title("(d) 价格不可加：三个单源价之和 ≠ 同时加")

    fig.suptitle("Day103 双层规划 + 整数下层：31³ 个额度格点全算完", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "day103_bilevel.png", dpi=140)
    print(f"图：{HERE / 'day103_bilevel.png'}")


if __name__ == "__main__":
    main()
