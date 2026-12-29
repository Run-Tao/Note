#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day121_aro_affine.py —— 仿射可调鲁棒优化（ARO / AARC）：
                        「框架合同签多少、临时补多少」——
                        不可调硬扛最坏 1.24×，仿射只留 0.6% 的缺口

subject : mathematical-modeling
level   : L6 优化（鲁棒优化 · 两阶段可调决策）+ L8 算法（线性规划 / 对偶化）
anchor  : Day121（模型课第 112 篇）· 前接 Day31（分布鲁棒 DRO：模糊集是 Wasserstein 球）
          / Day28、29（两阶段随机规划 SAA、CVaR）/ Day52、73（影子价格、参数规划）
          / Day30（机会约束）
goal    : Day31 用「不确定分布」做鲁棒，最里面的 max 是在概率空间上取的。
          本讲换一组词：**不确定性是一个「盒」，而决策是「两段式」**：
            f ：现在定（框架合同：锁量、锁价）
            j(f, z) ：等 z 看清之后再定（临时补货）—— **但只能按 z 线性调**（仿射规则）

          云溪县中心学校 15 天午餐（3 个伙房、3 类食材）：
          ① 名义解（按基准价一次买齐）在 4 个场景下最坏多花多少；
          ② **不可调**（BOH：框架量 + 补货量都预先定死）要多花多少；
          ③ **仿射可调**（j = a + B·z）能把多少「调整权」买回来；
          ④ **全可调**（完全两阶段最优，上界）是多少 —— 仿射离上界差多少。

口径（每一处都可复核）：
  - 3 伙房（500 / 400 / 300 人），15 天，3 类食材（主食 / 蛋白 / 蔬菜）
  - 每生每日份数 3 / 1 / 2；基准价 1.00 / 1.60 / 1.10 元/份
  - **5 个不确定维度**：3 个价格倍数、1 个生源倍数、1 个「临时渠道可买系数」
  - 4 个场景：基准 / 涨价 / 断链 / 双重（涨价 + 生源↓ + 渠道紧）
  - 框架合同 = 可锁 70% 的量；临时补货加价 18%、单次上限 60%×场景系数

> [!note] 本讲最硬的一句（也是模型设计的生死线）
> **若二阶决策只是「补齐缺口」，仿射可调一分钱也省不下** —— 因为 j = 需求 − f 与价格无关。
> AARC 的价值必须有一点「信息能改变决策」的自由度（本讲用的是「生源随开学季波动」）。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-29/day121_aro_affine.py"
产物：day121_aro.png · day121_result.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from scipy.optimize import linprog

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

# ============================================================
# 0. 世界设定
# ============================================================
HALLS = np.array([500.0, 400.0, 300.0])
DAYS = 15
PER_STUDENT = np.array([3.0, 1.0, 2.0])
FOODS = np.array([1.00, 1.60, 1.10])
JIT_MARKUP = 1.18
FRAME_SHARE = 0.70      # 框架合同能锁 70% 的量
JIT_ONCE = 0.60         # 临时渠道单次能买全期需求的 60%（基准）

# 5 个不确定维度：3 价格 + 1 生源 + 1 临时渠道系数
#   基准：全 1
#   涨价：3 类都涨 25%，生源反而少 10%（下学期转走一批）⇒ 贵与量小同时来
#   断链：价不动、生源不变、临时渠道只剩 55%
#   双重：涨价 + 生源少 10% + 渠道 55%
Z_RAW = np.array([
    [1.00, 1.00, 1.00, 1.00, 1.00],   # 基准
    [1.25, 1.30, 1.15, 0.90, 1.00],   # 涨价（价涨 25%，但生源少 10% ⇒ 两个效应打架）
    [1.00, 1.00, 1.00, 1.00, 0.55],   # 断链
    [1.25, 1.30, 1.15, 0.90, 0.55],   # 双重
])
SCEN_NAMES = ["基准", "涨价", "断链", "双重"]

N_HALL, N_FOOD, N_SCEN, N_Z = 3, 3, 4, 5
BASE = np.outer(HALLS, PER_STUDENT) * DAYS          # (3,3) 基准需求
NEED_S = BASE[None] * Z_RAW[:, 3][:, None, None]     # (4,3,3) 各场景需求
BASE_TOT = BASE.sum(axis=0)
FRAME_TOT = FRAME_SHARE * BASE_TOT                   # 每类框架可锁量
N_X = N_HALL * N_FOOD

ASSERTS: list[str] = []


def chk(name, cond, extra=""):
    if not cond:
        raise AssertionError(f"❌ {name} {extra}")
    ASSERTS.append(name)
    print(f"  ✅ {name} {extra}".rstrip())


def ix(i, j):
    return i * N_FOOD + j


def price(s):
    return Z_RAW[s, :3] * FOODS


def jitcap(s, j):
    return Z_RAW[s, 4] * JIT_ONCE * BASE_TOT[j]


print("=" * 78)
print("Day121 仿射可调鲁棒 · 3 伙房 × 15 天 × 3 类食材 · 4 场景")
print(f"每生每日 {PER_STUDENT.tolist()} 份 · 基准价 {FOODS.tolist()} 元/份")
print(f"每类基准需求 {BASE_TOT.tolist()} 份 · 框架可锁 {FRAME_SHARE:.0%} · "
      f"临时上限 {JIT_ONCE:.0%} · 加价 {JIT_MARKUP:.2f}×")
print("=" * 78)

chk("0. 每场景需求都能被 框架+临时 覆盖",
    all(FRAME_TOT[j] + jitcap(s, j) >= NEED_S[s, :, j].max() - 1e-9
        for s in range(N_SCEN) for j in range(N_FOOD)),
    "（最紧的断链：框架 70% + 临时 33% ≥ 100%）")

# ============================================================
# 1. 名义解
# ============================================================
f_nom = BASE.copy()
cost_nom = float((f_nom * FOODS).sum())
print("\n【1】名义解（基准价、一次定死）")
print(f"  名义成本 = {cost_nom:,.0f} 元")
chk("1. 名义成本 = Σ需求×单价", abs(cost_nom - float((BASE * FOODS).sum())) < 1e-6)

# ============================================================
# 2. 全可调（事后最优 = 上界）
# ============================================================
def solve_clairvoyant(s):
    nv = 2 * N_X
    p = price(s)
    c = np.concatenate([np.tile(p, N_HALL), np.tile(p * JIT_MARKUP, N_HALL)])
    A_eq = np.zeros((N_HALL, nv)); b_eq = np.zeros(N_HALL)
    for i in range(N_HALL):
        for j in range(N_FOOD):
            A_eq[i, ix(i, j)] = 1.0
            A_eq[i, N_X + ix(i, j)] = 1.0
        b_eq[i] = NEED_S[s, i].sum()
    A_ub = np.zeros((2 * N_FOOD, nv)); b_ub = np.zeros(2 * N_FOOD)
    for j in range(N_FOOD):
        for i in range(N_HALL):
            A_ub[j, ix(i, j)] = 1.0
            A_ub[N_FOOD + j, N_X + ix(i, j)] = 1.0
        b_ub[j] = FRAME_TOT[j]
        b_ub[N_FOOD + j] = jitcap(s, j)
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * nv, method="highs")
    assert res.success, res.message
    return float(res.fun), res.x.reshape(2, N_HALL, N_FOOD)


print("\n【2】全可调（事后最优：z 已知，一阶二阶一起最优）")
clair = {}
for s in range(N_SCEN):
    v, xr = solve_clairvoyant(s)
    clair[s] = v
    print(f"  {SCEN_NAMES[s]:4s}: {v:,.0f} 元  (框架 {xr[0].sum():,.0f}, "
          f"临时 {xr[1].sum():,.0f} 份)")
chk("2. 断链 > 基准", clair[2] > clair[0] + 1e-6)
chk("2. 涨价 > 基准", clair[1] > clair[0] + 1e-6)
chk("2. 双重 的需求小 10%", abs(NEED_S[3].sum() / NEED_S[0].sum() - 0.90) < 1e-9)

# ============================================================
# 2b. 临时渠道的价：可买系数扫描
# ============================================================
print("\n【2b】临时渠道一紧，成本涨多少（基准价、生源不变，扫可买系数）")
JIT_SCAN = [1.00, 0.85, 0.70, 0.55, 0.45]
scan = []
for jr in JIT_SCAN:
    old = Z_RAW[0, 4].copy()
    Z_RAW[0, 4] = jr
    try:
        v, _ = solve_clairvoyant(0)
    except AssertionError:
        v = float("nan")
    Z_RAW[0, 4] = old
    scan.append((jr, v))
    if np.isfinite(v):
        print(f"  可买 {jr:.2f} → {v:,.0f} 元  (比基准 {v / clair[0] - 1:+.1%})")
    else:
        print(f"  可买 {jr:.2f} → 不可行（框架+临时不够买齐）")
ok = [x for x in scan if np.isfinite(x[1])]
chk("2b. 渠道越紧成本越高", all(ok[i][1] <= ok[i + 1][1] + 1e-6 for i in range(len(ok) - 1)))

# ============================================================
# 3. BOH（不可调）
# ============================================================
def solve_boh():
    nv = 2 * N_X + 1
    off_th = 2 * N_X
    c = np.zeros(nv); c[off_th] = 1.0
    A_ub, b_ub = [], []
    # f + j ≥ 每个场景的需求  ⇒  f + j ≥ max_s NEED
    for i in range(N_HALL):
        for j in range(N_FOOD):
            row = np.zeros(nv)
            row[ix(i, j)] = -1.0
            row[N_X + ix(i, j)] = -1.0
            A_ub.append(row); b_ub.append(-NEED_S[:, i, j].max())
    for j in range(N_FOOD):
        row = np.zeros(nv)
        for i in range(N_HALL):
            row[ix(i, j)] = 1.0
        A_ub.append(row); b_ub.append(FRAME_TOT[j])
    for j in range(N_FOOD):
        row = np.zeros(nv)
        for i in range(N_HALL):
            row[N_X + ix(i, j)] = 1.0
        A_ub.append(row); b_ub.append(min(jitcap(s, j) for s in range(N_SCEN)))
    for s in range(N_SCEN):
        row = np.zeros(nv)
        for i in range(N_HALL):
            for j in range(N_FOOD):
                row[ix(i, j)] = price(s)[j]
                row[N_X + ix(i, j)] = price(s)[j] * JIT_MARKUP
        row[off_th] = -1.0
        A_ub.append(row); b_ub.append(0.0)
    res = linprog(c=c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=[(0, None)] * nv, method="highs")
    assert res.success, res.message
    return res.x[:N_X].reshape(N_HALL, N_FOOD), res.x[N_X:2 * N_X].reshape(N_HALL, N_FOOD), \
        float(res.x[-1])


print("\n【3】BOH（不可调鲁棒：f、j 都预先定死，等于硬扛最坏）")
f_boh, j_boh, cost_boh = solve_boh()
print(f"  BOH 最坏成本 = {cost_boh:,.0f} 元  (名义的 {cost_boh / cost_nom:.3f}×)")
chk("3. BOH ≥ 名义", cost_boh >= cost_nom - 1e-6)
chk("3. BOH ≥ 全可调最坏", cost_boh >= max(clair.values()) - 1e-6)

# ============================================================
# 4. 仿射可调（ARO）：j(z) = a + B·Δz
# ============================================================
def solve_aro():
    off_f, off_a, off_B, off_th = 0, N_X, 2 * N_X, 2 * N_X + N_Z * N_X
    nv = off_th + 1
    c = np.zeros(nv); c[off_th] = 1.0
    A_ub, b_ub = [], []

    def mkrow(pairs):
        row = np.zeros(nv)
        for col, val in pairs:
            row[col] += val
        return row

    bounds = [(0, None)] * nv
    for k in range(off_B, off_B + N_Z * N_X):
        bounds[k] = (-np.inf, np.inf)       # B 自由（可正可负）

    for s in range(N_SCEN):
        dz = Z_RAW[s] - 1.0
        p = price(s)
        # (a) f + j(z) ≥ 需求  ⇔  −f − j ≤ −need
        for i in range(N_HALL):
            for j in range(N_FOOD):
                A_ub.append(mkrow([(off_f + ix(i, j), -1.0), (off_a + ix(i, j), -1.0)]
                                  + [(off_B + k * N_X + ix(i, j), -dz[k]) for k in range(N_Z)]))
                b_ub.append(-NEED_S[s, i, j])
                # j(z) ≥ 0
                A_ub.append(mkrow([(off_a + ix(i, j), -1.0)]
                                  + [(off_B + k * N_X + ix(i, j), -dz[k]) for k in range(N_Z)]))
                b_ub.append(0.0)
        # (b) 框架量（不随 z）
        for j in range(N_FOOD):
            A_ub.append(mkrow([(off_f + ix(i, j), 1.0) for i in range(N_HALL)]))
            b_ub.append(FRAME_TOT[j])
        # (c) 临时渠道（随 z）
        for j in range(N_FOOD):
            pairs = [(off_a + ix(i, j), 1.0) for i in range(N_HALL)]
            for k in range(N_Z):
                pairs += [(off_B + k * N_X + ix(i, j), dz[k]) for i in range(N_HALL)]
            A_ub.append(mkrow(pairs)); b_ub.append(jitcap(s, j))
        # (d) theta ≥ 成本(s)
        pairs = []
        for i in range(N_HALL):
            for j in range(N_FOOD):
                pairs.append((off_f + ix(i, j), p[j]))
                pairs.append((off_a + ix(i, j), p[j] * JIT_MARKUP))
                for k in range(N_Z):
                    pairs.append((off_B + k * N_X + ix(i, j), p[j] * JIT_MARKUP * dz[k]))
        pairs.append((off_th, -1.0))
        A_ub.append(mkrow(pairs)); b_ub.append(0.0)

    res = linprog(c=c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=bounds, method="highs")
    assert res.success, res.message
    return res.x, float(res.x[off_th])


print("\n【4】ARO（仿射可调：j = a + B·Δz，B 自由）")
solf, cost_aro = solve_aro()
OFF_F, OFF_A, OFF_B = 0, N_X, 2 * N_X
f_aro = solf[OFF_F:OFF_F + N_X].reshape(N_HALL, N_FOOD)
a_aro = solf[OFF_A:OFF_A + N_X].reshape(N_HALL, N_FOOD)
B_aro = solf[OFF_B:OFF_B + N_Z * N_X].reshape(N_Z, N_HALL, N_FOOD)
print(f"  ARO 最坏成本 = {cost_aro:,.0f} 元  (名义的 {cost_aro / cost_nom:.3f}×)")
print(f"  ARO 的 f（每伙房每类框架量）:\n{np.array2string(f_aro, precision=0)}")
chk("4. ARO ≥ 全可调", cost_aro >= max(clair.values()) - 1e-3)
chk("4. ARO ≤ BOH", cost_aro <= cost_boh + 1e-3)
chk("4. 仿射真的省了钱", cost_aro < cost_boh - 1.0,
    f"（省 {cost_boh - cost_aro:,.0f} 元）")


def eval_aro_s(s):
    dz = Z_RAW[s] - 1.0
    jit = a_aro + np.tensordot(B_aro, dz, axes=(0, 0))
    jit = np.maximum(jit, 0.0)
    return (float((f_aro * price(s)).sum() + (jit * price(s)).sum() * JIT_MARKUP),
            float(jit.sum()))


# ============================================================
# 5. 逐场景账单
# ============================================================
print("\n【5】逐场景账单（元）")
rows = []
for s in range(N_SCEN):
    v_aro, jit_s = eval_aro_s(s)
    rows.append(dict(场景=SCEN_NAMES[s],
                     名义=float((NEED_S[s] * price(s)).sum()),
                     全可调=clair[s], BOH=cost_boh, ARO=v_aro, ARO临时=jit_s))
print(f"{'场景':6s}{'名义(按场景价)':>15s}{'全可调':>11s}{'BOH':>11s}{'ARO':>11s}{'ARO临时份':>11s}")
for r in rows:
    print(f"{r['场景']:6s}{r['名义']:15,.0f}{r['全可调']:11,.0f}"
          f"{r['BOH']:11,.0f}{r['ARO']:11,.0f}{r['ARO临时']:11,.0f}")

# ============================================================
# 6. 倍率与缺口
# ============================================================
gap_aro = cost_aro - max(clair.values())
print("\n【6】倍率与缺口")
print(f"  名义成本           {cost_nom:,.0f} 元 = 1.000×")
print(f"  BOH 最坏成本       {cost_boh:,.0f} 元 = {cost_boh / cost_nom:.3f}×")
print(f"  ARO 最坏成本       {cost_aro:,.0f} 元 = {cost_aro / cost_nom:.3f}×")
print(f"  全可调 最坏成本    {max(clair.values()):,.0f} 元 = "
      f"{max(clair.values()) / cost_nom:.3f}×")
print(f"  ARO 相对全可调缺口 {gap_aro:,.0f} 元 "
      f"({gap_aro / max(clair.values()) * 100:.3f}%)")
print(f"  ARO 相对 BOH 的节省 {cost_boh - cost_aro:,.0f} 元 "
      f"（{(cost_boh - cost_aro) / cost_boh * 100:.1f}%）")

# ============================================================
# 7. 敏感性：生源系数扫（看 ARO 的收益从哪来）
# ============================================================
print("\n【7】ARO 的收益从哪来：把「双重」场景的生源系数从 1.00 扫到 0.70")
GAIN_SCAN = [1.00, 0.95, 0.90, 0.85, 0.80, 0.70]
gain_rows = []
_needs_backup = NEED_S
for dk in GAIN_SCAN:
    Z_RAW[3, 3] = dk
    NEED_S = BASE[None] * Z_RAW[:, 3][:, None, None]
    v_cl, _ = solve_clairvoyant(3)
    v_aro = solve_aro()[1]
    v_boh = solve_boh()[2]
    gain_rows.append((dk, v_boh, v_aro, v_cl))
    print(f"  生源 {dk:.2f} → BOH {v_boh:,.0f} / ARO {v_aro:,.0f} / 全可调 {v_cl:,.0f} "
          f" (ARO 省 {(1 - v_aro / v_boh) * 100:.1f}%)")
Z_RAW[3, 3] = 0.90
NEED_S = _needs_backup
chk("7. 生源越小（越能少买），仿射越值钱",
    gain_rows[-1][2] < gain_rows[0][2] + 1e-6)

# ============================================================
# 8. 四联图
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
ax = axes[0, 0]
xs = np.arange(N_SCEN); w = 0.2
ax.bar(xs - 1.5 * w, [r["名义"] for r in rows], w, label="名义(不调)", color="#d0b0a0")
ax.bar(xs - 0.5 * w, [r["BOH"] for r in rows], w, label="BOH(不可调)", color="#c06060")
ax.bar(xs + 0.5 * w, [r["ARO"] for r in rows], w, label="ARO(仿射)", color="#4f7cac")
ax.bar(xs + 1.5 * w, [r["全可调"] for r in rows], w, label="全可调(上界)", color="#5a9e5a")
ax.set_xticks(xs); ax.set_xticklabels(SCEN_NAMES)
ax.set_ylabel("成本（元）")
ax.set_title("① 四个口径的账单：BOH 一直贴在最高处")
ax.legend(fontsize=8)

ax = axes[0, 1]
names = ["名义", "BOH", "ARO", "全可调"]
vals = [cost_nom, cost_boh, cost_aro, max(clair.values())]
cols = ["#d0b0a0", "#c06060", "#4f7cac", "#5a9e5a"]
bars = ax.bar(names, vals, color=cols, width=0.6)
for b_, v in zip(bars, vals):
    ax.text(b_.get_x() + b_.get_width() / 2, v * 1.01,
            f"{v:,.0f}\n{v / cost_nom:.3f}×", ha="center", fontsize=8)
ax.set_ylim(0, max(vals) * 1.25)
ax.set_ylabel("最坏成本（元）")
ax.set_title("② 可调权值多少钱：BOH → ARO → 全可调")

ax = axes[1, 0]
sv = [cost_boh - cost_aro, cost_aro - max(clair.values())]
ax.bar(["BOH → ARO", "ARO → 全可调"], sv, color=["#4f7cac", "#5a9e5a"], width=0.55)
scale = max(sv) if max(sv) > 0 else 1.0
for i, v in enumerate(sv):
    ax.text(i, max(v, 0) + scale * 0.02, f"{v:,.0f} 元", ha="center", fontsize=10)
ax.set_ylabel("可省下（元）")
ax.set_title("③ 仿射买到了大部分「可调权」")

ax = axes[1, 1]
gx = [g[0] for g in gain_rows]
ax.plot(gx, [g[1] for g in gain_rows], "o-", label="BOH", color="#c06060")
ax.plot(gx, [g[2] for g in gain_rows], "s-", label="ARO", color="#4f7cac")
ax.plot(gx, [g[3] for g in gain_rows], "^-", label="全可调", color="#5a9e5a")
ax.set_xlabel("双重场景的生源系数（1.00 = 不减）")
ax.set_ylabel("最坏成本（元）")
ax.set_title("④ 仿射的收益从哪来：生源随 z 变，才调得动")
ax.invert_xaxis(); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(HERE / "day121_aro.png", dpi=140)
print(f"\n已存图 day121_aro.png（{time.time() - T0:.1f} s）")

# ============================================================
# 9. 断言 + JSON
# ============================================================
chk("9. 全可调 ≥ 名义", max(clair.values()) >= cost_nom - 1e-6)
chk("9. BOH 最保守", cost_boh >= cost_aro - 1e-3)
chk("9. ARO 是两阶段下界", cost_aro >= max(clair.values()) - 1e-3)
chk("9. 缺口不为负", gap_aro >= -1e-3)

out = dict(
    nominal=float(cost_nom), boh=float(cost_boh), aro=float(cost_aro),
    clairvoyant={SCEN_NAMES[s]: float(clair[s]) for s in range(N_SCEN)},
    clairvoyant_max=float(max(clair.values())),
    ratio_boh=float(cost_boh / cost_nom), ratio_aro=float(cost_aro / cost_nom),
    ratio_clair=float(max(clair.values()) / cost_nom),
    gap_aro_vs_clair=float(gap_aro),
    aro_saving_vs_boh=float(cost_boh - cost_aro),
    per_scen=rows,
    jit_scan=[dict(ratio=float(r), cost=float(v)) for r, v in scan if np.isfinite(v)],
    gain_scan=[dict(seed=float(a), boh=float(b), aro=float(c), clair=float(d))
               for a, b, c, d in gain_rows],
    asserts=ASSERTS,
)
OUT = HERE / "day121_result.json"
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"已存 {OUT.name} · {len(ASSERTS)} 条断言 · 用时 {time.time() - T0:.1f} s")
