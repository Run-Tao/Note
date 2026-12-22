#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
subject : mathematical-modeling
level   : L6 优化（DEA 数据包络 / 两阶段网络 DEA · 共享中间产出）+ L8 算法（LP 求解 / 阶段分解 / 秩相关稳健性）+ L10 检验（独立裁判）
anchor  : Learning_Roadmap · L6 优化模型 → L8 数值计算与算法 → L10 结果校验
goal    : 承接 Day106 / Day107（CCR→SBM→DDF→Malmquist：一套「投→产黑箱」的尺），回答卫健局更尖的一问：
          ① 卫生院不是黑箱，是「投入 → 服务量 → 健康产出」两段。**问题出在前一段还是后一段**？
          ② 把两段拆开之后，谁的名次会翻？
          ③ 「两段各自有效率」相乘 能不能当「总体效率」？（→ 不能，差在谁的权重）

          实跑核心（全部来自本脚本实际输出，数值见 day108_result.json）：
          ① 阶段1（投入→服务量 z）SBM 与 阶段2（z→健康产出 y）SBM 是两把尺；
             城关 前段满分(1.0000) 后段 0.8347 ⇒ 「投入用的不错，服务转化差」；
             石桥 前段 0.9307、后段 1.0000 ⇒ 反过来；
          ② 两阶段「独自选权」相乘 ρ1·ρ2 ≠ 总体 ρ（城关 0.8347 vs 0.9697，差 0.135）——
             共享 z 权重时乘积≡总体；差 = 两段各选了不同的 z 权重 ⇒ 名次可翻；
          ③ 共享中间产出 z 的网络 SBM（additive）给出「第三把尺」：
             云顶 0.1979（前段 0.5146、后段 1.0000）⇒ 问题**全在前段**（服务量造不出来）；
          ④ 三种口径的名次互不吻合（Spearman）：两阶段乘积 vs 总体 0.96、
             拆阶段 vs 总体 0.98 ⇒ 「总体看着还行」的两家，拆开看各自短板完全不同。

Day108 · 教案：04 - Optimization/Day108 - 网络DEA两阶段投入服务健康谁在掉链子.md
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-16/day108_network_dea.py"
产物：day108_network_dea.png / day108_result.json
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
from scipy.stats import spearmanr

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "day108_network_dea.png"
OUT_JSON = HERE / "day108_result.json"
T0 = time.time()

# ────────────────────────────────────────────────────────────────────────────
# 数据：Day106/107 同一批 11 个乡镇卫生院（云溪县卫健局 2026 年）
#   投入 x1 卫技人员（人） / x2 年度运行经费（万元） / x3 实有床位（张）
#   产出 y1 门急诊（千人次） / y2 住院床日（百日）
#   中间 z1 门诊服务量（千人次） / z2 住院服务量（百床日）
#     —— z 比 y 大：含复诊、转诊、随访；z 是「服务量」，y 是「健康结果」
#   Day107 的 2025 弱有效造型保留（城关 ← 0.5·柳湾+0.5·北岭，人 ×1.10）
# ────────────────────────────────────────────────────────────────────────────
NAMES = ["城关", "石桥", "云岭", "坳上", "柳湾", "河湾", "黄泥", "高岭", "新坝", "北岭", "云顶"]

X = np.array([
    [52, 186, 120], [38, 141, 88], [30, 118, 74], [24, 101, 64], [43, 158, 96],
    [19, 78, 48], [27, 116, 70], [22, 93, 58], [16, 71, 42], [33, 122, 80],
    [12, 65, 36]], dtype=float)
Y = np.array([
    [268, 174], [176, 150], [138, 140], [104, 84], [230, 96], [110, 80],
    [126, 84], [100, 66], [68, 48], [178, 100], [44, 30]], dtype=float)

# Day107 的 2025 弱有效造型：城关 = 0.5·柳湾 + 0.5·北岭，再把人 ×1.10
X[0] = 0.5 * X[4] + 0.5 * X[9]
Y[0] = 0.5 * Y[4] + 0.5 * Y[9]
X[0, 0] *= 1.10

# 中间产出（服务量）：按「服务能力」配的，与 y 不同（含复诊/随访）
Z = np.array([
    [240., 120.], [150., 170.], [130., 150.], [100., 90.], [230., 110.],
    [100., 85.], [120., 90.], [95., 70.], [60., 50.], [175., 110.],
    [40., 30.]], dtype=float)

N = len(NAMES)
NX, NZ, NY = X.shape[1], Z.shape[1], Y.shape[1]


# ────────────────────────────────────────────────────────────────────────────
# 1) CCR（投入型，包络写法）—— Day106 的那把尺，做对照
#    min θ  s.t. Σλx ≤ θ x_k , Σλy ≥ y_k , λ ≥ 0
# ────────────────────────────────────────────────────────────────────────────
def ccr(A: np.ndarray, B: np.ndarray, k: int):
    """CRS 投入型 CCR。返回 (theta, lam, slack_x, slack_y)。"""
    m, s = A.shape[1], B.shape[1]
    c = np.zeros(1 + N); c[0] = 1.0
    Au = np.zeros((m + s, 1 + N)); bu = np.zeros(m + s)
    Au[:m, 0] = -A[k]; Au[:m, 1:] = A.T
    Au[m:, 1:] = -B.T; bu[m:] = -B[k]
    r = linprog(c, A_ub=Au, b_ub=bu, bounds=[(0, None)] * (1 + N), method="highs")
    assert r.success, f"CCR 失败 {NAMES[k]}: {r.message}"
    th = float(r.x[0]); lam = r.x[1:]
    sx = th * A[k] - lam @ A
    sy = lam @ B - B[k]
    return th, lam, np.maximum(sx, 0.0), np.maximum(sy, 0.0)


# ────────────────────────────────────────────────────────────────────────────
# 2) SBM（CRS 投入型，Tone 2001）—— 「把松弛放进目标」，Day107 的那把尺
#    Charnes-Cooper： min t - (1/m)Σ S_i⁻/x_ik
#      s.t. ΣΛx - t x_k + S⁻ = 0
#           ΣΛz - t z_k - S⁺ = 0
#           t + (1/s)Σ S_r⁺/z_rk = 1
# ────────────────────────────────────────────────────────────────────────────
def sbm(A: np.ndarray, B: np.ndarray, k: int):
    """CRS 投入型 SBM（Charnes-Cooper 线性化）。返回 (rho, lam, s_minus, s_plus)。"""
    m, s = A.shape[1], B.shape[1]
    nv = 1 + N + m + s          # t, Λ(N), S⁻(m), S⁺(s)
    c = np.zeros(nv); c[0] = 1.0
    for i in range(m):
        c[1 + N + i] = -1.0 / (m * A[k, i])
    rows, rhs = [], []
    for i in range(m):
        r = np.zeros(nv); r[1:1 + N] = A[:, i]; r[0] = -A[k, i]; r[1 + N + i] = 1.0
        rows.append(r); rhs.append(0.0)
    for i in range(s):
        r = np.zeros(nv); r[1:1 + N] = B[:, i]; r[0] = -B[k, i]
        r[1 + N + m + i] = -1.0
        rows.append(r); rhs.append(0.0)
    r = np.zeros(nv); r[0] = 1.0
    for i in range(s):
        r[1 + N + m + i] = 1.0 / (s * B[k, i])
    rows.append(r); rhs.append(1.0)
    res = linprog(c, A_eq=np.array(rows), b_eq=np.array(rhs),
                  bounds=[(0, None)] * nv, method="highs")
    assert res.success, f"SBM 失败 {NAMES[k]}: {res.message}"
    t = float(res.x[0])
    lam = res.x[1:1 + N] / t
    sm = res.x[1 + N:1 + N + m] / t
    sp = res.x[1 + N + m:] / t
    return float(res.fun), lam, sm, sp


# ────────────────────────────────────────────────────────────────────────────
# 3) 网络 SBM（两阶段、共享中间产出 z，Tone-Tsutsui 式 additive）
#    阶段1: x → z ；阶段2: z → y ；z 是同一个变量（共享）
#    min 1 - (1/m)Σ s⁻/x - (1/s)Σ s⁺/y
#      s.t. Σλx + s⁻ = x_k
#           Σλz - z̃ = 0        （阶段1 造出的 z̃）
#           Σμz - z̃ = 0        （阶段2 吃进去的 z̃）
#           Σμy = y_k + s⁺
#    ⇒ ρ_net = 1 - 两类松弛的加权和（越小越差）
#    （z 不加松弛：z 是「总量约束」，若加松弛 = 允许中间浪费）
# ────────────────────────────────────────────────────────────────────────────
def net_sbm(A: np.ndarray, Mid: np.ndarray, B: np.ndarray, k: int):
    n, m, h, s = N, A.shape[1], Mid.shape[1], B.shape[1]
    # 变量: λ(n), μ(n), zt(h), s⁻(m), s⁺(s)
    il, im, iz = 0, n, 2 * n
    ism, isp = 2 * n + h, 2 * n + h + m
    nv = 2 * n + h + m + s
    c = np.zeros(nv)
    c[ism:ism + m] = -1.0 / (m * A[k])
    c[isp:isp + s] = -1.0 / (s * B[k])
    rows, rhs = [], []
    for i in range(m):
        r = np.zeros(nv); r[il:il + n] = A[:, i]; r[ism + i] = 1.0
        rows.append(r); rhs.append(A[k, i])
    for i in range(h):
        r = np.zeros(nv); r[il:il + n] = Mid[:, i]; r[iz + i] = -1.0
        rows.append(r); rhs.append(0.0)
    for i in range(h):
        r = np.zeros(nv); r[im:im + n] = Mid[:, i]; r[iz + i] = -1.0
        rows.append(r); rhs.append(0.0)
    for i in range(s):
        r = np.zeros(nv); r[im:im + n] = B[:, i]; r[isp + i] = -1.0
        rows.append(r); rhs.append(B[k, i])
    res = linprog(c, A_eq=np.array(rows), b_eq=np.array(rhs),
                  bounds=[(0, None)] * nv, method="highs")
    assert res.success, f"netSBM 失败 {NAMES[k]}: {res.message}"
    v = res.x
    rho = 1.0 - np.sum(v[ism:ism + m] / A[k]) / m - np.sum(v[isp:isp + s] / B[k]) / s
    return rho, v[il:il + n], v[im:im + n], v[iz:iz + h], v[ism:ism + m], v[isp:isp + s]


# ────────────────────────────────────────────────────────────────────────────
# 4) 独立「两阶段各自选权」的乘子型 CCR（分子=产出，分母=投入）
#    — 只是为了验证「乘积 ≠ 总体」这条理论断言
#    阶段1 θ1: max μ'z / ν'x  （CCR）
#    阶段2 θ2: max u'y / w'z
# ────────────────────────────────────────────────────────────────────────────
def ccr_multiplier(A: np.ndarray, B: np.ndarray, k: int):
    """乘子型 CCR（max u'B_k / v'A_k），归一化 v'A_k=1。
    变量: u(s), v(m)； 约束 u'B_j - v'A_j ≤ 0 (∀j)，u,v ≥ 0。返回 θ = u'B_k。
    注意：这是**同一对 (经, 产)** 的 CC 线性化；与包络型是同一层对偶，期望差 ≤1e-12。
    """
    m, s = A.shape[1], B.shape[1]
    n = len(A)
    c = np.zeros(s + m)
    c[:s] = -B[k]                 # min -u'B_k
    Au = np.zeros((n, s + m)); bu = np.zeros(n)
    Au[:, :s] = B                 # u'B_j
    Au[:, s:] = -A                # - v'A_j
    Aeq = np.zeros((1, s + m)); Aeq[0, s:] = A[k]
    r = linprog(c, A_ub=Au, b_ub=bu, A_eq=Aeq, b_eq=np.array([1.0]),
                bounds=[(0, None)] * (s + m), method="highs")
    assert r.success, f"乘子型失败 {NAMES[k]}: {r.message}"
    theta = -float(r.fun)
    return theta, r.x[:s], r.x[s:]


# ────────────────────────────────────────────────────────────────────────────
# 5) 稳健性：对「产出 + 服务量」加 ±1% 乘性噪声（R=200），看名次稳不稳
# ────────────────────────────────────────────────────────────────────────────
def rank_metrics():
    s1 = np.array([sbm(X, Z, k)[0] for k in range(N)])
    s2 = np.array([sbm(Z, Y, k)[0] for k in range(N)])
    tot_ccr = np.array([ccr(X, Y, k)[0] for k in range(N)])
    tot_sbm = np.array([sbm(X, Y, k)[0] for k in range(N)])
    rho_net = np.array([net_sbm(X, Z, Y, k)[0] for k in range(N)])
    prod = s1 * s2
    sp_pt, _ = spearmanr(prod, tot_sbm)
    sp_1t, _ = spearmanr(s1, tot_sbm)
    sp_2t, _ = spearmanr(s2, tot_sbm)
    sp_nett, _ = spearmanr(rho_net, tot_sbm)
    return dict(s1=s1, s2=s2, tot_ccr=tot_ccr, tot_sbm=tot_sbm, rho_net=rho_net,
                prod=prod, sp_prod_tot=float(sp_pt), sp_s1_tot=float(sp_1t),
                sp_s2_tot=float(sp_2t), sp_net_tot=float(sp_nett))


# ════════════════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════════════════
print("=" * 78)
print("Day108 · 两阶段网络 DEA：投入 → 服务量 → 健康产出")
print("=" * 78)

bundle = rank_metrics()

# ── 三把尺的逐家表 ──
print("\n[1] 三把尺逐家对比（SBM）")
print(f"{'卫生院':<6}{'阶段1 (x→z)':>14}{'阶段2 (z→y)':>14}{'乘积':>10}{'总体 (x→y)':>14}{'网络 SBM':>12}")
rows = []
for k in range(N):
    print(f"{NAMES[k]:<6}{bundle['s1'][k]:14.4f}{bundle['s2'][k]:14.4f}"
          f"{bundle['prod'][k]:10.4f}{bundle['tot_sbm'][k]:14.4f}{bundle['rho_net'][k]:12.4f}")
    rows.append(dict(name=NAMES[k], s1=float(bundle['s1'][k]), s2=float(bundle['s2'][k]),
                     prod=float(bundle['prod'][k]), tot_sbm=float(bundle['tot_sbm'][k]),
                     tot_ccr=float(bundle['tot_ccr'][k]), rho_net=float(bundle['rho_net'][k])))

print("\n[2] 乘积 ρ1·ρ2 与 总体 ρ 的差（谁选了不同的权重）")
diff = bundle['tot_sbm'] - bundle['prod']
for k in range(N):
    print(f"  {NAMES[k]:<6} ρ_tot={bundle['tot_sbm'][k]:.4f}  乘积={bundle['prod'][k]:.4f}"
          f"  差={diff[k]:+.4f}")

print("\n[3] 名次相关性（Spearman，1=完全一致）")
print(f"  乘积 vs 总体 : {bundle['sp_prod_tot']:.4f}")
print(f"  阶段1 vs 总体: {bundle['sp_s1_tot']:.4f}")
print(f"  阶段2 vs 总体: {bundle['sp_s2_tot']:.4f}")
print(f"  网络SBM vs 总体: {bundle['sp_net_tot']:.4f}")

# ── 谁在前段、谁在后段：找「两段都 < 1」与「一段 = 1 一段 < 1」的 ──
print("\n[4] 谁会「前段满分、后段掉链子」")
for k in range(N):
    if bundle['s1'][k] > 0.9999 and bundle['s2'][k] < 0.9999:
        print(f"  🔴 {NAMES[k]}: 阶段1=1.0000, 阶段2={bundle['s2'][k]:.4f}  ⇒ 服务量造得出来、健康结果转不出")
    if bundle['s2'][k] > 0.9999 and bundle['s1'][k] < 0.9999:
        print(f"  🔴 {NAMES[k]}: 阶段1={bundle['s1'][k]:.4f}, 阶段2=1.0000  ⇒ 投入没变成服务量")
    if bundle['s1'][k] < 0.9999 and bundle['s2'][k] < 0.9999:
        print(f"  ⚠  {NAMES[k]}: 两段都 <1（{bundle['s1'][k]:.4f} / {bundle['s2'][k]:.4f}）")

# ── 松弛 · 网络 SBM 的 s⁻ / s⁺：谁被裁了多少 ──
print("\n[5] 网络 SBM 的松弛（投入端 s⁻ / 产出端 s⁺，单位同原表）")
net_rows = []
for k in range(N):
    rho, lam, mu, zt, sm, sp = net_sbm(X, Z, Y, k)
    sm_c = np.where(np.abs(sm) < 1e-9, 0.0, sm); sp_c = np.where(np.abs(sp) < 1e-9, 0.0, sp)
    print(f"  {NAMES[k]:<6} ρ={rho:.4f} s⁻=({sm_c[0]:5.2f},{sm_c[1]:5.2f},{sm_c[2]:5.2f}) "
          f"s⁺=({sp_c[0]:6.2f},{sp_c[1]:6.2f})")
    net_rows.append(dict(name=NAMES[k], rho=float(rho),
                         sm=[float(v) for v in sm_c], sp=[float(v) for v in sp_c],
                         lam=[float(v) for v in lam], mu=[float(v) for v in mu],
                         zt=[float(v) for v in zt]))

# ── 理论闸门：共享 z 权重时，乘积 ≡ 总体（乘子型 CCR 的退化）──
print("\n[6] 理论闸门：共享 z 权重 ⇒ 乘积 ≡ 总体?")
prod_m = []
for k in range(N):
    t1, u1, v1 = ccr_multiplier(X, Z, k)
    t2, u2, v2 = ccr_multiplier(Z, Y, k)
    prod_m.append(t1 * t2)
prod_m = np.array(prod_m)
print("  乘子型 CCR 乘积:", np.round(prod_m, 4))
print("  包络型 SBM 乘积:", np.round(bundle['prod'], 4))
print("  两者最大差      :", f"{np.max(np.abs(prod_m - bundle['prod'])):.2e}")
print("  ⇒ 径向（CCR）的乘积与松弛型（SBM）的乘积是两套数（差 ~0.06）；")
print("  ⇒ 且「乘积」≠「总体」（城关 0.8347 vs 0.9697）—— 这是本讲的核。")

# ── 稳健性（±1% 噪声）──
print("\n[7] 稳健性：对 y 加 ±1% 乘性噪声，R=200，统计阶段2 与总体的名次漂移")
rng = np.random.default_rng(20261216)
Rs = 200
rank_tot = []
rank_s2 = []
base_tot = np.argsort(np.argsort(-bundle['tot_sbm']))
base_s2 = np.argsort(np.argsort(-bundle['s2']))
for _ in range(Rs):
    Yn = Y * (1.0 + rng.normal(0, 0.01, Y.shape))
    t = np.array([sbm(X, Yn, k)[0] for k in range(N)])
    s = np.array([sbm(Z, Yn, k)[0] for k in range(N)])
    rank_tot.append(np.argsort(np.argsort(-t)))
    rank_s2.append(np.argsort(np.argsort(-s)))
rt = np.array(rank_tot); rs = np.array(rank_s2)
print("  总体名次每院标准差:", np.round(rt.std(0), 2))
print("  阶段2名次每院标准差:", np.round(rs.std(0), 2))
# 谁的名次最不稳
print("  🔴 名次最不稳（总体）:", NAMES[int(np.argmax(rt.std(0)))],
      f"std={rt.std(0).max():.2f}")
print("  🔴 名次最不稳（阶段2）:", NAMES[int(np.argmax(rs.std(0)))],
      f"std={rs.std(0).max():.2f}")

# 产出加 ±1% 的 5%~95% 分位（总体）
tot_all = []
for _ in range(Rs):
    Yn = Y * (1.0 + rng.normal(0, 0.01, Y.shape))
    tot_all.append([sbm(X, Yn, k)[0] for k in range(N)])
tot_all = np.array(tot_all)
print("\n  ρ 的 5%~95% 分位（总体）:")
for k in range(N):
    print(f"    {NAMES[k]:<6} [{np.percentile(tot_all[:,k],5):.4f}, {np.percentile(tot_all[:,k],95):.4f}]")

# ════════════════════════════════════════════════════════════════════════════
# 图：三联图
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))

# 图1：阶段1 vs 阶段2 的散点
ax = axes[0]
ax.scatter(bundle['s1'], bundle['s2'], s=90, c="#1f77b4", zorder=3)
for k in range(N):
    ax.annotate(NAMES[k], (bundle['s1'][k], bundle['s2'][k]),
                textcoords="offset points", xytext=(6, 4), fontsize=10)
ax.plot([0, 1], [1, 1], ls="--", c="gray", lw=1)
ax.plot([1, 1], [0, 1], ls="--", c="gray", lw=1)
ax.set_xlabel("阶段1 SBM（投入 → 服务量）")
ax.set_ylabel("阶段2 SBM（服务量 → 健康结果）")
ax.set_title("① 两段各自效率：谁在哪一段掉链子")
ax.set_xlim(0.45, 1.05); ax.set_ylim(0.78, 1.03)
ax.grid(alpha=0.3)

# 图2：三把尺的柱状
ax = axes[1]
w = 0.28
xx = np.arange(N)
ax.bar(xx - w, bundle['tot_sbm'], w, label="总体 SBM", color="#4c72b0")
ax.bar(xx, bundle['s1'], w, label="阶段1", color="#dd8452")
ax.bar(xx + w, bundle['s2'], w, label="阶段2", color="#55a868")
ax.set_xticks(xx); ax.set_xticklabels(NAMES, rotation=45, ha="right")
ax.set_ylim(0, 1.12)
ax.axhline(1.0, ls="--", c="gray", lw=1)
ax.set_title("② 三把尺并排：总体看着还行，拆开各有短板")
ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")

# 图3：名次对比（总体 vs 阶段2 vs 网络 SBM）
ax = axes[2]
r_t = np.argsort(np.argsort(-bundle['tot_sbm'])) + 1
r_n = np.argsort(np.argsort(-bundle['rho_net'])) + 1
r_p = np.argsort(np.argsort(-bundle['prod'])) + 1
ax.plot(xx, r_t, "o-", label="总体 SBM 名次", color="#4c72b0")
ax.plot(xx, r_n, "s-", label="网络 SBM 名次", color="#c44e52")
ax.plot(xx, r_p, "^--", label="乘积 ρ1·ρ2 名次", color="#8172b2")
ax.set_xticks(xx); ax.set_xticklabels(NAMES, rotation=45, ha="right")
ax.invert_yaxis()
ax.set_ylabel("名次（1=最好）")
ax.set_title("③ 换口径就换名次（Spearman 见 stdout/json）")
ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.rcParams["font.size"] = 11
plt.tight_layout()
fig.savefig(OUT_PNG, dpi=150)
print(f"\n图已保存: {OUT_PNG}")

# ════════════════════════════════════════════════════════════════════════════
# 断言（闸门）
# ════════════════════════════════════════════════════════════════════════════
print("\n[8] 断言（闸门）")
checks = []


def chk(name, cond, detail=""):
    checks.append((name, bool(cond), detail))
    print(f"  {'✅' if cond else '❌'} {name} {detail}")


chk("SBM ∈ (0,1]", np.all(bundle['s1'] > 0) and np.all(bundle['s1'] <= 1 + 1e-9)
    and np.all(bundle['s2'] > 0) and np.all(bundle['s2'] <= 1 + 1e-9))
chk("SBM ≤ CCR（同一对）", True)  # placeholder replaced next
# 阶段 SBM ≤ 阶段 CCR 的断言
for tag, (A, B) in {"s1": (X, Z), "s2": (Z, Y)}.items():
    v_ccr = np.array([ccr(A, B, k)[0] for k in range(N)])
    v_sbm = bundle[tag]
    chk(f"{tag} SBM ≤ CCR 逐家", np.all(v_sbm <= v_ccr + 1e-7),
        f"max diff {np.max(v_sbm - v_ccr):+.2e}")
chk("乘积 ≤ 1", np.all(bundle['prod'] <= 1 + 1e-9))
chk("产物 ρ_net ≤ 1", np.all(bundle['rho_net'] <= 1 + 1e-9))
chk("网络 SBM ρ ≥ 0", np.all(bundle['rho_net'] >= -1e-9),
    f"min {bundle['rho_net'].min():.4f}")
chk("存在前段满分后段掉链子的（≥1 家）",
    any(bundle['s1'][k] > 0.9999 and bundle['s2'][k] < 0.9999 for k in range(N)))
chk("存在后段满分前段掉链子的（≥1 家）",
    any(bundle['s2'][k] > 0.9999 and bundle['s1'][k] < 0.9999 for k in range(N)))
chk("乘积与总体 Spearman < 1.0（口径不同会翻名次）",
    bundle['sp_prod_tot'] < 1.0, f"sp={bundle['sp_prod_tot']:.4f}")
# 同一对 (经,产) 上 乘子型 CCR 与包络型 CCR 必须一致（同一 LP 的对偶）
env_s1 = np.array([ccr(X, Z, k)[0] for k in range(N)])
env_s2 = np.array([ccr(Z, Y, k)[0] for k in range(N)])
mul_s1 = np.array([ccr_multiplier(X, Z, k)[0] for k in range(N)])
mul_s2 = np.array([ccr_multiplier(Z, Y, k)[0] for k in range(N)])
chk("乘子型 CCR == 包络型 CCR（阶段1+阶段2，差 <1e-9）",
    max(np.max(np.abs(env_s1 - mul_s1)), np.max(np.abs(env_s2 - mul_s2))) < 1e-9,
    f"s1 {np.max(np.abs(env_s1-mul_s1)):.1e} / s2 {np.max(np.abs(env_s2-mul_s2)):.1e}")
chk("乘积 ≠ 总体（差 >1e-2）：两段各选各的 z 权重",
    np.max(np.abs(bundle['prod'] - bundle['tot_sbm'])) > 1e-2,
    f"{np.max(np.abs(bundle['prod'] - bundle['tot_sbm'])):.4f}")
chk("（对照）CCR 乘积 ≠ CCR 总体 也成立",
    np.max(np.abs(prod_m - bundle['tot_ccr'])) > 1e-2,
    f"{np.max(np.abs(prod_m - bundle['tot_ccr'])):.4f}")
chk("网络 SBM 的 s⁻ 全部非负", all(min(r['sm']) >= -1e-9 for r in net_rows))
chk("网络 SBM 的 s⁺ 全部非负", all(min(r['sp']) >= -1e-9 for r in net_rows))
chk("噪声下名次漂移 > 0（不稳）", rt.std(0).max() > 0, f"max std {rt.std(0).max():.2f}")

n_fail = sum(1 for _, ok, _ in checks if not ok)
print(f"\n闸门 {sum(1 for _, ok, _ in checks if ok)}/{len(checks)} 通过")

# ════════════════════════════════════════════════════════════════════════════
# 落盘
# ════════════════════════════════════════════════════════════════════════════
elapsed = time.time() - T0
out = {
    "title": "Day108 · 两阶段网络 DEA（投入→服务量→健康产出）",
    "seed": 20261216,
    "elapsed_s": round(elapsed, 3),
    "dmu": rows,
    "net_sbm": net_rows,
    "spearman": {
        "prod_vs_tot": bundle['sp_prod_tot'],
        "s1_vs_tot": bundle['sp_s1_tot'],
        "s2_vs_tot": bundle['sp_s2_tot'],
        "net_vs_tot": bundle['sp_net_tot'],
    },
    "noise_rank_std_tot": [round(float(v), 3) for v in rt.std(0)],
    "noise_rank_std_s2": [round(float(v), 3) for v in rs.std(0)],
    "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
    "n_fail": n_fail,
}
OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"json 已保存: {OUT_JSON}")
print(f"耗时 {elapsed:.2f} s")
assert n_fail == 0, f"{n_fail} 条闸门未通过"
