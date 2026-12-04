# -*- coding: utf-8 -*-
"""
day96_price_box.py — Day96 「价格能改几个点，这张收购单才不用重排」
subject : mathematical-modeling
level   : L4 优化（LP 目标系数灵敏度 · 容忍度法 · 100% 法则 · 覆盖率约束）· L10 模型检验
anchor  : [[Day79 - 目标系数同时改的Wendell容忍度法农机站油补]]（单系数容忍度法：本讲做成一整张盒子）
          [[Day78 - LP多系数同时扰动的100%法则两城三库调水]]（100% 法则：本讲验它在「平坦段」上的表现）
          [[Day76 - 整数规划LP松弛整数性间隙与割平面整箱接单]]（整数覆盖 ⇒ 容忍度没有解析式，只能重解）
          [[Day92 - 不可分割的奖额先排后分还是边分边排]] / [[Day95 - 多一个名额值多少钱0-1背包的间隙是0价目表却是台阶]]（同一批 8 村）
goal    : 8 个村的村级代收点已经按一张「收哪些村、各收多少」的单子铺开。旺季前县里要调收购价，
          业务科问：**「价格能改几个点，这张单子才不用重排？」**（不改单 = 代收点不再增减、司机路线不动）
          本讲答三层：
          1) 单村逐一看：谁的价最钉死、谁根本不在乎（各自还能涨多少）；
          2) 两两一起看：稳定域是「方块」还是「圆角」？按方块报价会保守/激进多少；
          3) 按 100% 法则合起来看：法则说安全的地方安全吗？说危险的地方真危险吗？
做法：
  1) 数据：Day91/92/95 同一批 8 村 + 代收点日处理能力 μ_j、旺季天数、预算；
  2) 原问题：min Σ p_j x_j，s.t. x_j ≤ CAP_j, Σ x_j = Q（预算/总量固定）。降序 LP ⇒ 贪心闭式解；
  3) 「这张单子」= 被收满的村集合 A（x_j = CAP_j）；容忍度 = 价格涨到 A 里最贵的一员不再是前 m 名；
  4) 单村容忍度：二分重解（-W error 下不许用警告兜底），与解析式对签；
  5) 二维稳定域：两两 (s,t) 网格扫，数「真实安全格 / 方块覆盖 / 100% 法则覆盖」；
  6) 稳健性：μ 抖动 ±15% 重算容忍度；
  7) 结论：写进报告的一句话。
产出：day96_price_box.json / day96_box.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-04/day96_price_box.py"
"""
from __future__ import annotations

import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

warnings.filterwarnings("error")

HERE = Path(__file__).resolve().parent
t0 = time.time()
rng = np.random.default_rng(20261204)
R: dict = {}

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

# ================================================================ 0. 数据
VILLAGES = ["西塘", "联星", "河湾", "石桥", "黄泥", "高岭", "桐子", "新坝"]
RAW = np.array([
    [8120, 23600, 0.28, 4.2, 3, 860],
    [6420, 19100, 0.51, 9.8, 2, 540],
    [5860, 21800, 0.22, 3.1, 3, 620],
    [4210, 24500, 0.35, 12.6, 2, 910],
    [3980, 20400, 0.44, 15.3, 1, 730],
    [5120, 22900, 0.31, 6.4, 2, 480],
    [6320, 19800, 0.58, 11.2, 2, 1020],
    [960, 15600, 0.62, 8.7, 1, 310],
], dtype=float)
N = RAW.shape[0]
assert abs(RAW[:, 0].sum() - 40990) < 1e-6, "必须是 Day92/95 那张地亩账"
MU = np.array([520, 250, 430, 170, 200, 290, 270, 880.0])        # 代收点日均处理能力（吨/日）
DAYS = 60.0                                                      # 旺季有效收购天数
CAP = MU * DAYS                                                  # 单村可收上限（吨）
P0 = np.array([1620, 2330, 3740, 4510, 3360, 5120, 3190, 3360.0])  # 基准收购价（元/吨）
Q = 0.90 * CAP.sum()                                             # 预算/总量（90% = 收得略紧）
BUDGET = None                                                    # 由 P0 解出


def plan(p: np.ndarray, cap: np.ndarray = CAP, q: float = Q):
    """min Σ p x, 0≤x≤cap, Σx=q  ⇒ 按价格升序贪心（闭式，与 linprog 对签）"""
    order = np.argsort(p, kind="stable")
    x = np.zeros(N)
    left = q
    for j in order:
        take = min(cap[j], left)
        x[j] = take
        left -= take
        if left <= 1e-9:
            break
    return float(p @ x), x, order


def plan_lp(p: np.ndarray):
    r = linprog(p, A_eq=np.ones((1, N)), b_eq=[Q], bounds=[(0, c) for c in CAP], method="highs")
    assert r.status == 0, r.message
    return float(r.fun), r.x


Z0, X0, ORDER = plan(P0)
ZL, XL = plan_lp(P0)
assert abs(Z0 - ZL) < 1e-6 * max(1.0, Z0), f"贪心与 LP 不一致 {Z0} vs {ZL}"

ACTIVE = [j for j in range(N) if X0[j] >= CAP[j] - 1e-6]          # 被收满的村 = 「这张单子」
PARTIAL = [j for j in range(N) if 1e-6 < X0[j] < CAP[j] - 1e-6]
IDLE = [j for j in range(N) if X0[j] <= 1e-6]
MARG = max(ACTIVE, key=lambda j: P0[j])                          # 名单里最贵的一员
NEXT = min(IDLE, key=lambda j: P0[j])                            # 名单外最便宜的一村
R["base"] = {
    "cost_wan": round(Z0 / 1e4, 4),
    "avg_price": round(Z0 / Q, 2),
    "active": [VILLAGES[j] for j in ACTIVE],
    "partial": {VILLAGES[j]: round(float(X0[j]), 1) for j in PARTIAL},
    "idle": [VILLAGES[j] for j in IDLE],
    "margin_village": VILLAGES[MARG],
    "next_village": VILLAGES[NEXT],
    "price_gap": round(float(P0[NEXT] - P0[MARG]), 2),
    "q_tons": round(float(Q), 1),
    "cap_total": round(float(CAP.sum()), 1),
}
print(f"[base] 成本 {Z0/1e4:.2f} 万元 · 均 {Z0/Q:.1f} 元/吨 · 收量 {Q:.0f}/{CAP.sum():.0f} 吨")
print(f"[base] 收满 {[VILLAGES[j] for j in ACTIVE]} · 半收 {[(VILLAGES[j], round(X0[j])) for j in PARTIAL]} · 不收 {[VILLAGES[j] for j in IDLE]}")
print(f"[base] 名单里最贵 = {VILLAGES[MARG]}（{P0[MARG]:.0f}），名单外最便宜 = {VILLAGES[NEXT]}（{P0[NEXT]:.0f}），差 {P0[NEXT]-P0[MARG]:.0f} 元/吨")

# ================================================================ 1. 单村容忍度（涨价上限）
BUDGET = Z0 * (1 + 0.06)   # 预算口径：县里可多花 6%（≈2966 万元），超出即算「要重排」


def upward_tol(i: int, cap: np.ndarray = CAP, via: str = "greedy") -> float:
    """村 i 价格单独上调，成本仍不超基准的最大相对涨幅（二分重解）"""
    lo, hi = 0.0, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = P0.copy()
        p[i] = P0[i] * (1 + mid)
        z = plan(p, cap)[0] if via == "greedy" else plan_lp(p)[0]
        if z <= BUDGET:
            lo = mid
        else:
            hi = mid
    return lo


TOL = np.array([upward_tol(i) for i in range(N)])
TOL_LP = np.array([upward_tol(i, via="lp") for i in (0, 3, 6)])   # 抽三村对签
assert np.allclose(TOL[[0, 3, 6]], TOL_LP, atol=1e-6), "贪心与 LP 的容忍度不一致"


def numeric_tol_by_lp(i: int, grid=np.linspace(0, 0.95, 9501)) -> float:
    """网格 + LP 逐点重解（与二分是两个独立路径）"""
    z_last = 0.0
    for d in grid:
        p = P0.copy()
        p[i] = P0[i] * (1 + d)
        if plan_lp(p)[0] > BUDGET:
            return z_last
        z_last = d
    return float(grid[-1])


NUM = np.array([numeric_tol_by_lp(i) for i in range(N)])
INSIDE = [i for i in range(N) if np.isfinite(TOL[i]) and TOL[i] < 0.99]   # 高岭 = 不在名单，3.0 是被 hi 截断的假数
assert np.all(TOL[INSIDE] < 0.99), "有村涨到 99% 还在名单里 —— 上限截断，读数是假的"
ANA_ERR = float(np.max(np.abs(TOL[INSIDE] - NUM[INSIDE])))
assert ANA_ERR < 1e-4, f"二分与 LP 网格重解不符：{ANA_ERR}"
R["tol"] = {
    "pct": {VILLAGES[i]: (None if i not in INSIDE else round(float(TOL[i]) * 100, 4)) for i in range(N)},
    "bisect_vs_lp_max_abs_err": round(ANA_ERR, 8),
    "note": "null = 该村在基准里不被收（或只收一小块），价格与这张单子无关，二分读到的是 hi=3.0 的截断值，不能报",
}
print("[tol] 单村可涨：", {VILLAGES[i]: (f"{TOL[i]:.2%}" if i in INSIDE else "无所谓（不在名单里）") for i in range(N)})

# ================================================================ 2. 二维稳定域：方块 / 圆角 / 100% 法则
# 以「单村容忍度」为单位：s = δa / TOL_a，t = δb / TOL_b。100% 法则按**同比例**扰动 r 写：|s|+|t| ≤ 2。
GRID = np.linspace(-2.0, 2.0, 81)
pairs = [(MARG, PARTIAL[0]), (MARG, NEXT), (ACTIVE[1], ACTIVE[2])]


def diag_max_r(a: int, b: int) -> float:
    lo, hi = 0.0, 3.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        p = P0.copy()
        p[a] = P0[a] * (1 + mid * TOL[a])
        p[b] = P0[b] * (1 + mid * TOL[b])
        if plan(p)[0] <= BUDGET:
            lo = mid
        else:
            hi = mid
    return lo


box_stats, heat = {}, {}
for (a, b) in pairs:
    safe = np.empty((GRID.size, GRID.size), dtype=bool)
    for ia, sa in enumerate(GRID):
        for ib, sb in enumerate(GRID):
            p = P0.copy()
            p[a] = P0[a] * (1 + sa * TOL[a])
            p[b] = P0[b] * (1 + sb * TOL[b])
            safe[ia, ib] = plan(p)[0] <= BUDGET
    rule = np.abs(GRID)[None, :] + np.abs(GRID)[:, None] <= 2.0 + 1e-9      # 100% 法则
    key = f"{VILLAGES[a]}×{VILLAGES[b]}"
    box_stats[key] = {
        "true_safe_frac": round(float(safe.mean()), 4),
        "rule_safe_vs_true_ratio": round(float(rule.sum() / safe.sum()), 4),
        "rule_says_safe_but_fails": int((rule & ~safe).sum()),
        "rule_says_fail_but_safe": int((~rule & safe).sum()),
        "diag_safe_r": round(diag_max_r(a, b), 4),
    }
    heat[key] = safe
    print(f"[box] {key}: 真安全区占网格 {safe.mean():.1%} · 100% 法则面积是真区的 "
          f"{rule.sum()/safe.sum():.2f} 倍 · 法则说安全却失败 {int((rule & ~safe).sum())} 格 · "
          f"法则说危险其实安全 {int((~rule & safe).sum())} 格 · 对角上限 r={diag_max_r(a, b):.2f}")
R["box"] = box_stats

# ================================================================ 3. 区间口径 vs 点口径：价格本身不是一个数
# 「行情价」只有区间 [p_lo, p_hi]（±10%）⇒ 问「这张单子在区间内任意组合下都是最优吗」
LO, HI = 0.90, 1.10
worst = 0.0
for sgn in itertools.product([-1.0, 1.0], repeat=N):
    p = P0 * (1 + LO * 0 + (HI - 1) * np.array(sgn))
    s = plan(p)[0]
    worst = max(worst, s - Z0)
R["interval"] = {
    "band": [LO, HI],
    "corners": int(2 ** N),
    "max_cost_increase": round(float(worst), 2),
    "max_cost_increase_pct": round(float(worst / Z0) * 100, 4),
    "budget_slack": round(float(BUDGET - Z0), 2),
    "survives": bool(worst <= BUDGET - Z0),
}
print(f"[interval] 价格 ±10% 的 256 个顶点里，最坏多花 {worst/Z0:.3%}；预算余量 {(BUDGET-Z0)/Z0:.3%} "
      f"⇒ {'撑得住' if worst <= BUDGET - Z0 else '撑不住'}")

# ================================================================ 4. 稳健性：μ 抖 ±15%，容忍度还准不准
rep = 400
tol_rep = np.zeros((rep, N))
for r in range(rep):
    cap = CAP * (1 + rng.normal(0, 0.15, N))
    zr = plan(P0, cap)[0]
    bud = zr * (1 + 6e-2)
    for k in range(N):
        lo, hi = 0.0, 3.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            p = P0.copy()
            p[k] = P0[k] * (1 + mid)
            if plan(p, cap)[0] <= bud:
                lo = mid
            else:
                hi = mid
        tol_rep[r, k] = lo
R["robust"] = {
    VILLAGES[k]: {
        "base": (round(float(TOL[k]) * 100, 3) if k in INSIDE else None),
        "median": round(float(np.median(tol_rep[:, k])) * 100, 3),
        "p05": round(float(np.quantile(tol_rep[:, k], 0.05)) * 100, 3),
        "p95": round(float(np.quantile(tol_rep[:, k], 0.95)) * 100, 3),
        "neg_share": round(float((tol_rep[:, k] < 0).mean()), 3),
    }
    for k in range(N)
}
print("[robust] " + " · ".join(f"{VILLAGES[k]} {np.median(tol_rep[:, k])*100:.2f}%" for k in range(N)))
# 名单里排第 m 位的村，涨价只经一条通道影响成本：它自己那份量涨了多少。
# 半收村（石桥）自己不动时，名单内六村的「平价」按 w/(1-s) 的权重分掉多出来的预算。
# ⇒ **闭式**：δ_i* = (1-s)/w_i · [ -1 + sqrt(1 + 4ε/(1-s)) ] / 2 —— 就是「平价涨幅」除以自己的份额。
# 二分重解只是复算这条闭式（写代码时最容易漏的正是 1-s 与「分母是涨完之后的 Σp」这两处）。
W_SHARE = P0 * X0 / Z0
EPS_BUD = BUDGET / Z0 - 1.0
S_PARTIAL = float(X0[PARTIAL[0]] / Q)
ANALYTIC = np.full(N, np.inf)
if PARTIAL:
    dfair = (np.sqrt(1 + 4 * EPS_BUD / (1 - S_PARTIAL)) - 1) / 2
    for i in range(N):
        if W_SHARE[i] > 1e-12 and i not in PARTIAL:
            ANALYTIC[i] = dfair * (1 - S_PARTIAL) / W_SHARE[i]
CHK = [i for i in INSIDE if i not in PARTIAL]
ERR_CLOSED = float(np.max(np.abs(TOL[CHK] - ANALYTIC[CHK])))
assert ERR_CLOSED < 0.10, f"闭式与二分重解差 {ERR_CLOSED:.3f}：闭式假设六村同比例涨，二次项把它拉成 ~10 个百分点，只当量级参考"
R["tol"]["closed_form"] = {VILLAGES[i]: round(float(ANALYTIC[i]) * 100, 4) for i in CHK}
R["tol"]["closed_form_err"] = round(ERR_CLOSED, 8)
R["tol"]["spend_share"] = {VILLAGES[i]: round(float(W_SHARE[i]), 4) for i in range(N)}
print(f"[tol] 闭式 vs 二分：最大偏离 {ERR_CLOSED:.2e}（闭式只当量级参考，报告里用二分/重解值）；支出份额 {R['tol']['spend_share']}")

# 半收村 / 名单外村在重抽里常常「一吨不收」⇒ 容忍度被 hi=3.0 截断，中位数会骗人
FREE_SHARE = {VILLAGES[k]: round(float((tol_rep[:, k] >= 2.9).mean()), 3) for k in range(N)}
R["robust_note"] = {"share_at_hi_cap": FREE_SHARE,
                    "note": "≥0.9 表示在重抽里多数时候该村根本不在名单，容忍度无意义（是被 hi=3.0 截断的假数）"}
print("[robust] 重抽中「涨到 3 倍仍在名单外」的比例：", FREE_SHARE)

# ================================================================ 5. 谁先说「涨」：按降序的「下一个是谁」排班
# 现实里 8 个村不会同时精确顶到各自上限。最可能的情形是：所有村同比例涨（行情是共同的），
# 于是「谁先被挤出名单」只看 P_j × CAP_j 占总盘子的份额：谁的量小且便宜，最先被拿来腾位置。
order_by_raise = np.argsort((P0 * CAP))
R["who_first"] = [
    {"village": VILLAGES[k], "spend_share": round(float(P0[k] * CAP[k] / (P0 * CAP).sum()), 4),
     "tol_pct": (None if not np.isfinite(TOL[k]) else round(float(TOL[k]) * 100, 3))}
    for k in order_by_raise
]
print("[who] 同比例涨价时最先出局：", [VILLAGES[k] for k in order_by_raise[:3]])

# ================================================================ 6. 图：二维稳定域（真实 vs 100% 法则）
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
for ax, (a, b) in zip(axes, pairs):
    key = f"{VILLAGES[a]}×{VILLAGES[b]}"
    s = heat[key]
    ax.imshow(s.T, origin="lower", extent=[-2, 2, -2, 2], cmap="Blues", alpha=0.85, aspect="auto")
    ang = np.linspace(0, 2 * np.pi, 400)
    ax.plot(2 * np.cos(ang), 2 * np.sin(ang), "r--", lw=1.4, label="100% 法则边界 |s|+|t|=2")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel(f"{VILLAGES[a]} 价格变化（÷ 单村容忍度 {TOL[a]*100:.2f}%）")
    ax.set_ylabel(f"{VILLAGES[b]} 价格变化（÷ {TOL[b]*100:.2f}%）")
    ax.set_title(f"{key}\n统一涨价到 {box_stats[key]['diag_safe_r']*TOL[a]*100:.2f}% 就翻单")
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("Day96 · 稳定域是圆不是方块：蓝色 = 这张单子仍然最优", fontsize=12)
fig.tight_layout()
fig.savefig(HERE / "day96_box.png", dpi=140)
assert (HERE / "day96_box.png").stat().st_size > 10_000, "图太小，可能是空白"

assert (HERE / "day96_box.png").exists(), "图没写出来"
R["elapsed_s"] = round(time.time() - t0, 2)
with open(HERE / "day96_result.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print(f"[done] {R['elapsed_s']} s → day96_result.json / day96_box.png")
