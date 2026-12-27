#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day119_revenue_mgmt.py —— 收益管理：提前期分段票价 · 保护水平 · EMSR-b · 超售
subject: mathematical-modeling
level: L4 优化模型（收益管理 / 多期容量控制）+ L5 算法（Littlewood · DLP · EMSR-b · 超售）
anchor: Day119（模型课第 110 篇）· 前接 Day27 报童（临界分位数）、Day85 库存 (s,S)、
        Day18 MDP 值迭代、Day118 阈值是代价矩阵的函数
goal: 云溪—临江 28 座跨县班车，票价按提前期分 4 档（D-3 28 元 → D-0 62 元）。
      「先到先得地卖」会亏多少？「便宜档该限售多少张（保几座给贵档）」怎么算？
      「超售几张才划算（no-show 10%）」？

⚠ 代码头部常量即全部参数；数据是编的（量级按县际班车倒推），不可外推。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error <本文件>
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
from scipy.optimize import linprog
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "day119_revenue.png"
OUT_JSON = HERE / "day119_result.json"

# ---------- 中文字体（仓库踩过 15 次，务必先注册） ----------
for _f in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

T0 = time.time()

# ============================================================
# 0. 世界设定
# ============================================================
K = 28                                     # 座位数
N_DAYS = 4                                 # D-3 / D-2 / D-1 / D-0
FARE = np.array([28.0, 38.0, 48.0, 62.0])  # 越晚越贵（递延定价）
MEAN = np.array([10.0, 12.0, 11.0, 9.0])   # 各档需求均值（独立）
SD = np.array([4.0, 4.5, 4.0, 3.0])
NOSHOW_RATE = 0.10                         # 预订后不来了
BUMP_COST = 120.0                          # 没座可改签补偿 元/人
NSIM = 200_000
SIM_SEED = 20261227

ASSERTS: list[str] = []


def chk(name: str, cond: bool, extra: str = "") -> None:
    if not cond:
        raise AssertionError(f"❌ {name} {extra}")
    ASSERTS.append(name)
    print(f"  ✅ {name} {extra}".rstrip())


print("=" * 78)
print(f"Day119 收益管理 · {K} 座 · 4 档提前期票价 {FARE.tolist()}")
print(f"需求均值 {MEAN.tolist()} 标准差 {SD.tolist()} · no-show {NOSHOW_RATE:.0%}"
      f" · 改签补偿 {BUMP_COST:.0f} 元/人 · 仿真 {NSIM}")
print("=" * 78)

# ============================================================
# 1. Littlewood 两段式：28 元预售 vs 62 元当天
# ============================================================
# 边际判据：多卖 1 张预售赚 f_low；留它到当天能卖出的期望边际价值 = f_high·Pr(D_last > 留座数)
# ⇒ 临界分位 Pr(D_last ≤ y*) = 1 − f_low/f_high
#   与 Day27 报童的 C_u/(C_u+C_o) 同族一个东西。
Q_LW = 1 - FARE[0] / FARE[3]
Y_LW_F = float(norm.ppf(Q_LW, loc=MEAN[3], scale=SD[3]))
Y_LW = int(np.ceil(Y_LW_F))
print("\n【1】Littlewood 两段式（28 元 vs 62 元）")
print(f"  临界分位 1 − 28/62 = {Q_LW:.4f} → y* = {Y_LW_F:.2f} → 取整留 {Y_LW} 座"
      f"，预售档合计最多卖 {K - Y_LW} 张")
chk("1. 临界分位在 (0,1)", 0 < Q_LW < 1)
chk("1. 留座 y* ∈ [0,K]", 0 <= Y_LW <= K, f"y*={Y_LW}")
chk("1. 当天档值得留座", Y_LW > 0)

# ============================================================
# 2. 多档：DLP 上界 + EMSR-b 保护水平
# ============================================================
# DLP（确定性 LP 上界）：max Σ f_i y_i
#   s.t. Σ y_i ≤ K,  Σ_{j≥i} y_j ≤ E[Σ_{j≥i} D_j]  (嵌套：贵档的座只给它留),  y_i ≤ E[D_i]
# ⚠ 嵌套约束方向别搞反：把「后缀」写成「前缀」时会与总座位冲突
#   （第一版 Σy=42>K，断言当场挂）
A_ub = [np.ones(N_DAYS)]
b_ub = [float(K)]
for i in range(1, N_DAYS):
    row = np.zeros(N_DAYS)
    row[i - 1:] = 1.0
    A_ub.append(row)
    b_ub.append(float(MEAN[i - 1:].sum()))
res_dlp = linprog(-FARE, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub),
                  bounds=[(0, e) for e in MEAN], method="highs")
Y_DLP = res_dlp.x
V_DLP = -res_dlp.fun
print("\n【2】全档 DLP（确定性 LP 上界）")
print(f"  y = {np.round(Y_DLP, 2).tolist()}  目标 {V_DLP:.2f} 元")
print(f"  总座位影子价 {-res_dlp.ineqlin.marginals[0]:.2f} 元/座"
      f"；后缀需求约束影子价 {np.round(-res_dlp.ineqlin.marginals[1:], 2).tolist()}")
chk("2. DLP Σy ≤ K", Y_DLP.sum() <= K + 1e-9, f"Σ={Y_DLP.sum():.2f}")
chk("2. y ≥ 0", (Y_DLP >= -1e-9).all())
chk("2. DLP 目标 > 0", V_DLP > 0)
chk("2. 约束影子价 ≤ 0（max 的 ≤ 约束）", (res_dlp.ineqlin.marginals <= 1e-9).all())

# EMSR-b：第 i 档的保护水平 y_b(i) = F⁻¹_{i..end}(1 − f_i/f̄_{i..end})，
#   f̄ 是 i..end 的「需求加权均价」。
# ⚠ 这个「保护」是「i 档及更贵档合起来要留住多少座」⇒ 它对应的是「前缀累计上限」：
#   前 i 档（便宜档）累计最多卖 K − y_b(i+1) 张。
EMSR_B = np.zeros(N_DAYS)
for i in range(N_DAYS - 1, -1, -1):
    sl = slice(i, N_DAYS)
    mu_hi = MEAN[sl].sum()
    sd_hi = float(np.sqrt((SD[sl] ** 2).sum()))
    f_bar = float((FARE[sl] * MEAN[sl]).sum() / MEAN[sl].sum())
    q = 1 - FARE[i] / f_bar
    EMSR_B[i] = max(norm.ppf(q, loc=mu_hi, scale=sd_hi), 0.0) if 0 < q < 1 else mu_hi
print("\n【3】EMSR-b 保护水平")
print(f"  y_b = {np.round(EMSR_B, 2).tolist()}（「i 档及更贵档」合计要留的座）")
chk("3. EMSR-b ≥ 0", (EMSR_B >= -1e-9).all())
chk("3. 越贵档需保护的座越少（y_b 递减）",
    all(EMSR_B[i] >= EMSR_B[i + 1] - 1e-9 for i in range(N_DAYS - 1)),
    str(np.round(EMSR_B, 2).tolist()))
chk("3. y_b[0] < 全部需求（不是无脑全留）", EMSR_B[0] < MEAN.sum())

# ============================================================
# 3. 仿真：4 种策略在同一批需求上
# ============================================================
D = np.maximum(0, np.round(
    np.random.default_rng(SIM_SEED).normal(MEAN, SD, size=(NSIM, N_DAYS)))).astype(int)


def simulate(cum: np.ndarray | None) -> dict:
    """按时间顺序卖（早档先来）。cum[i] = 前 i+1 档**合计**最多卖多少张。
    None = 不限（先到先得）。

    ⚠ 门必须是「累计上限」而不是「单档上限」：单档上限只能挡住那一档，
      后面更贵的档照样把座吃光（实跑 gate0=18 的收入只比先到先得多 0.4 元）。
    """
    cap = np.full(NSIM, float(K))
    rev = np.zeros(NSIM)
    used = np.zeros(NSIM)
    sold = np.zeros((NSIM, N_DAYS), dtype=int)
    for i in range(N_DAYS):
        lim = np.minimum(D[:, i], cap)
        if cum is not None:
            lim = np.minimum(lim, np.maximum(0.0, cum[i] - used))
        lim = lim.astype(int)
        sold[:, i] = lim
        rev += lim * FARE[i]
        cap -= lim
        used += lim
    return dict(rev=rev, sold=sold, empty=cap)


# A 先到先得
A = simulate(None)
# B Littlewood：前 3 档合计 ≤ K − y*（给当天档留 y* 座）
CUM_B = np.array([K - Y_LW, K - Y_LW, K - Y_LW, K], dtype=float)
B = simulate(CUM_B)
# C EMSR-b：前 i 档合计 ≤ K − y_b(i+1)
CUM_C = np.array([K - EMSR_B[i + 1] if i + 1 < N_DAYS else K
                  for i in range(N_DAYS)], dtype=float)
CUM_C = np.clip(CUM_C, 0.0, float(K))
C = simulate(CUM_C)
# D 超售：可售 BOOK 张
BOOK = int(round(K / (1 - NOSHOW_RATE)))

print("\n【4】四种策略（同一批 20 万次需求）")
print(f"  A 先到先得   收入 {A['rev'].mean():7.1f}  上座 {A['sold'].sum(1).mean():5.2f}"
      f"  空座 {A['empty'].mean():5.2f}")
print(f"  B Littlewood 收入 {B['rev'].mean():7.1f}  上座 {B['sold'].sum(1).mean():5.2f}"
      f"  空座 {B['empty'].mean():5.2f}  累计上限 {CUM_B.tolist()}")
print(f"  C EMSR-b     收入 {C['rev'].mean():7.1f}  上座 {C['sold'].sum(1).mean():5.2f}"
      f"  空座 {C['empty'].mean():5.2f}  累计上限 {np.round(CUM_C, 2).tolist()}")
chk("4. 三策略都不超座位", (A["sold"].sum(1) <= K).all()
    and (B["sold"].sum(1) <= K).all() and (C["sold"].sum(1) <= K).all())
chk("4. Littlewood 收入 > 先到先得", B["rev"].mean() > A["rev"].mean(),
    f"{A['rev'].mean():.1f} → {B['rev'].mean():.1f}")
chk("4. EMSR-b 收入 ≥ Littlewood", C["rev"].mean() >= B["rev"].mean() - 1e-6,
    f"{B['rev'].mean():.1f} → {C['rev'].mean():.1f}")

cap = np.full(NSIM, float(BOOK))
rev_d = np.zeros(NSIM)
sold_d = np.zeros((NSIM, N_DAYS), dtype=int)
for i in range(N_DAYS):
    t = np.minimum(D[:, i], cap).astype(int)
    sold_d[:, i] = t
    rev_d += t * FARE[i]
    cap -= t
arrived = np.round(sold_d.sum(1) * (1 - NOSHOW_RATE))
bumped = np.maximum(0, arrived - K)
rev_d_net = rev_d - bumped * BUMP_COST
print(f"  D 超售(可售 {BOOK} 张) 毛收入 {rev_d.mean():7.1f} 净收入 {rev_d_net.mean():7.1f}"
      f"  改签 {bumped.mean():.2f} 人/趟")
chk("4. 超售净收入 ≤ 毛收入", rev_d_net.mean() <= rev_d.mean() + 1e-9)
chk("4. 超售卖出张数 > 不超售", sold_d.sum(1).mean() > A["sold"].sum(1).mean())

# D'「超售」不是无脑多卖：扫 book → 净收入峰在哪儿
BOOK_CURVE = []
for bk in range(K, K + 21):
    cap = np.full(NSIM, float(bk))
    rev = np.zeros(NSIM)
    sold = np.zeros((NSIM, N_DAYS), dtype=int)
    for i in range(N_DAYS):
        t = np.minimum(D[:, i], cap).astype(int)
        sold[:, i] = t
        rev += t * FARE[i]
        cap -= t
    arr = np.round(sold.sum(1) * (1 - NOSHOW_RATE))
    bmp = np.maximum(0, arr - K)
    BOOK_CURVE.append((bk, float(rev.mean()), float(bmp.mean()),
                       float((rev - bmp * BUMP_COST).mean())))
bk_best = max(BOOK_CURVE, key=lambda t: t[3])
print(f"  D' 扫可售张数：最优 book = {bk_best[0]} 张（净 {bk_best[3]:.1f} 元），"
      f"再多卖就改签亏钱")
chk("4'. 超售净收入有极大值（不是越多越好）",
    bk_best[3] > BOOK_CURVE[0][3] and BOOK_CURVE[-1][3] < bk_best[3],
    f"book={BOOK_CURVE[0][0]} {BOOK_CURVE[0][3]:.0f} / best {bk_best[3]:.0f} / "
    f"book={BOOK_CURVE[-1][0]} {BOOK_CURVE[-1][3]:.0f}")

# ============================================================
# 4. 边际账：早票累计上限扫一遍
# ============================================================
CURVE = []
for g in range(0, K + 1):
    r = simulate(np.array([g, g, g, K], dtype=float))
    CURVE.append((g, float(r["rev"].mean()), float(r["empty"].mean())))
best = max(CURVE, key=lambda t: t[1])
print("\n【5】早三档合计上限 ↔ 收入")
print(f"  最优上限 {best[0]} 张 → {best[1]:.1f} 元"
      f"（对照 Littlewood 上限 {K - Y_LW}、EMSR-b 上限 {CUM_C[2]:.1f}）")
chk("5. 边际账顶点在两端之间", CURVE[0][1] < best[1] and CURVE[-1][1] < best[1],
    f"g=0 {CURVE[0][1]:.1f} / best {best[1]:.1f} / g=K {CURVE[-1][1]:.1f}")

# ============================================================
# 5. 上界核对 + 敏感性（no-show 扫一遍）
# ============================================================
print("\n【6】上界 / 敏感性")
print(f"  DLP 上界 {V_DLP:.2f} ≥ A {A['rev'].mean():.2f} / B {B['rev'].mean():.2f}"
      f" / C {C['rev'].mean():.2f}")
chk("6. DLP 上界 ≥ 三策略",
    V_DLP >= max(A["rev"].mean(), B["rev"].mean(), C["rev"].mean()) - 1e-6)

NS_SWEEP = []
for ns in [0.0, 0.05, 0.10, 0.15, 0.20]:
    bk = int(round(K / (1 - ns)))
    cap = np.full(NSIM, float(bk))
    rev = np.zeros(NSIM)
    sold = np.zeros((NSIM, N_DAYS), dtype=int)
    for i in range(N_DAYS):
        t = np.minimum(D[:, i], cap).astype(int)
        sold[:, i] = t
        rev += t * FARE[i]
        cap -= t
    arr = np.round(sold.sum(1) * (1 - ns))
    bmp = np.maximum(0, arr - K)
    NS_SWEEP.append((ns, bk, float(rev.mean()), float(bmp.mean()),
                     float((rev - bmp * BUMP_COST).mean())))
print("  no-show 扫描（book = ⌈K/(1−ns)⌉ 口径）：")
for ns, bk, gross, bmp, net in NS_SWEEP:
    print(f"    no-show {ns:.0%} → 可售 {bk:2d} 张  毛 {gross:7.1f}  改签 {bmp:5.2f}  "
          f"净 {net:7.1f}")
nets = [r[4] for r in NS_SWEEP]
chk("6. no-show 扫描单调（可售随之变多，净收入随之变好）",
    all(nets[i] <= nets[i + 1] + 1e-6 for i in range(len(nets) - 1)))

# ============================================================
# 6. 四联图
# ============================================================
fig, ax = plt.subplots(2, 2, figsize=(13, 9), dpi=130)
gs = [c[0] for c in CURVE]
rs = [c[1] for c in CURVE]
ax[0, 0].plot(gs, rs, "o-", ms=3, lw=1.4, color="#1f77b4")
ax[0, 0].axvline(best[0], color="#d62728", ls="--", lw=1.2)
ax[0, 0].axvline(K - Y_LW, color="#2ca02c", ls=":", lw=1.2)
ax[0, 0].set_title(f"(a) 早三档合计上限 ↔ 收入（最优 {best[0]}；绿线 Littlewood）")
ax[0, 0].set_xlabel("前 3 档合计最多卖几张")
ax[0, 0].set_ylabel("期望收入 / 元")
ax[0, 0].grid(alpha=.3)

names = ["A 先到先得", "B Littlewood", "C EMSR-b", "D 超售"]
vals = [A["rev"].mean(), B["rev"].mean(), C["rev"].mean(), rev_d_net.mean()]
ax[0, 1].bar(names, vals, color=["#999999", "#1f77b4", "#2ca02c", "#d62728"])
ax[0, 1].axhline(K * FARE.max(), color="k", ls=":", lw=1)
ax[0, 1].set_title("(b) 四策略期望收入（虚线=满座全卖最高价）")
ax[0, 1].set_ylabel("元/趟")
ax[0, 1].tick_params(axis="x", labelsize=9)
ax[0, 1].grid(alpha=.3, axis="y")
for i, v in enumerate(vals):
    ax[0, 1].text(i, v + 10, f"{v:.0f}", ha="center", fontsize=8)

x = np.arange(N_DAYS)
w = 0.2
ax[1, 0].bar(x - 1.5 * w, A["sold"].mean(0), w, label="A", color="#999999")
ax[1, 0].bar(x - 0.5 * w, B["sold"].mean(0), w, label="B", color="#1f77b4")
ax[1, 0].bar(x + 0.5 * w, C["sold"].mean(0), w, label="C", color="#2ca02c")
ax[1, 0].bar(x + 1.5 * w, sold_d.mean(0), w, label="D", color="#d62728")
ax[1, 0].set_xticks(x)
ax[1, 0].set_xticklabels([f"D-{3-i}\n{FARE[i]:.0f}元" for i in range(N_DAYS)],
                         fontsize=8)
ax[1, 0].set_title("(c) 各档平均售出张数（保护把便宜档压低、贵档抬高）")
ax[1, 0].set_ylabel("张")
ax[1, 0].legend(fontsize=8, ncol=4)
ax[1, 0].grid(alpha=.3, axis="y")

ax[1, 1].plot([r[0] for r in BOOK_CURVE], [r[3] for r in BOOK_CURVE],
              "o-", color="#d62728", lw=1.5, ms=4)
ax[1, 1].axvline(bk_best[0], color="k", ls="--", lw=1)
ax[1, 1].set_title(f"(d) 可售张数 ↑ → 净收入（峰在 {bk_best[0]} 张，再卖就改签亏）")
ax[1, 1].set_xlabel("可售张数 book")
ax[1, 1].set_ylabel("净收入 / 元")
ax[1, 1].grid(alpha=.3)

plt.tight_layout()
plt.savefig(OUT_PNG)
plt.close(fig)

print(f"\n图 → {OUT_PNG.name}；断言 {len(ASSERTS)} 条；耗时 {time.time()-T0:.2f} s")

out = dict(
    config=dict(K=K, fare=FARE.tolist(), mean=MEAN.tolist(), sd=SD.tolist(),
                noshow=NOSHOW_RATE, bump=BUMP_COST, nsim=NSIM, seed=SIM_SEED),
    littlewood=dict(crit=float(Q_LW), prot_f=float(Y_LW_F), prot=Y_LW,
                   quota=int(K - Y_LW)),
    dlp=dict(y=np.round(Y_DLP, 4).tolist(), value=float(V_DLP),
             dual=(-res_dlp.ineqlin.marginals).round(4).tolist()),
    emsr_b=dict(prot=np.round(EMSR_B, 4).tolist(),
                cum_cap=np.round(CUM_C, 4).tolist()),
    strategies=dict(
        A=dict(rev=float(A["rev"].mean()), empty=float(A["empty"].mean()),
               sold=float(A["sold"].sum(1).mean())),
        B=dict(rev=float(B["rev"].mean()), empty=float(B["empty"].mean()),
               sold=float(B["sold"].sum(1).mean()), cum=CUM_B.tolist()),
        C=dict(rev=float(C["rev"].mean()), empty=float(C["empty"].mean()),
               sold=float(C["sold"].sum(1).mean()),
               cum=np.round(CUM_C, 4).tolist()),
        D=dict(book=BOOK, rev_gross=float(rev_d.mean()),
               rev_net=float(rev_d_net.mean()), bumped=float(bumped.mean())),
    ),
    curve=dict(cum=[c[0] for c in CURVE], rev=[round(c[1], 2) for c in CURVE],
               best=int(best[0]), best_rev=float(best[1])),
    book_curve=dict(book=[r[0] for r in BOOK_CURVE],
                    gross=[round(r[1], 2) for r in BOOK_CURVE],
                    bumped=[round(r[2], 3) for r in BOOK_CURVE],
                    net=[round(r[3], 2) for r in BOOK_CURVE],
                    best_book=int(bk_best[0]), best_net=float(bk_best[3])),
    noshow_sweep=[dict(ns=r[0], book=r[1], gross=r[2], bumped=r[3], net=r[4])
                  for r in NS_SWEEP],
    asserts=len(ASSERTS),
)
OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"json → {OUT_JSON.name}")
