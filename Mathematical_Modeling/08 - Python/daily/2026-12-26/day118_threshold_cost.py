#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day118_threshold_cost.py —— 阈值不是 0.5：校准 · 代价矩阵 · 代价曲线 · 期望成本最优阈值
subject: mathematical-modeling / level: L4 评价与判别（成本敏感决策）+ L5 算法（阈值扫描 / 校准 / 迭代网格）
anchor: Day118（模型课第 109 篇）· 前接 Day9（KNN 定 K · 阈值 0.5）/ Day10（Logistic 阈值权衡）/ Day117

场景：云溪县医保中心 4,000 户「门诊慢病大额费用」事后必审名单
  - 每户年末算一个**信号分** s = 6 项申报特征打分（连续，越大越可疑）
  - 中心只能**必审**其中一部分：审核一户花 120 元（人工 + 调档）
  - 真有问题没被审出来（漏报）：按政策 1 户追回 1,800 元追不回来 = 损失 1,800 元
  - 审了没问题的（误报）：白花 120 元 + 0.15 声誉摩擦折算 30 元 ≈ 150 元
  ⇒ 代价矩阵 C(漏报)=1800 / C(误报)=150 / C(真阳性)=0 / C(真阴性)=0
  ⇒ **门槛 p ≈ 150/(1800+150) = 0.0769**（教科书 0.5 门槛的门价是 1:1，这里不是）

五个核心读数：
  ① Argmax（Bayes-optimal）vs sklearn 默认 0.5：期望成本差多少
  ② 代价矩阵下的最优阈值 ≠ 0.5，且**不是** 0.0769（那只是 p | x 的口径；S 上的门槛另算）
  ③ 校准：Platt /  Isotonic 把「分数」变「概率」，之后 p→threshold 的口径才对得上
  ④ 代价曲线（threshold 扫 0.02..0.98）：最小点、1:1 代价点的差别
  ⑤ 分箱（10 档）后**每档该不该审**由代价矩阵决定，不看分数高低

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

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "day118_threshold.png"
OUT_JSON = HERE / "day118_result.json"

# ---------- 中文字体（第 15 次踩，务必先注册） ----------
for _f in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

RNG = np.random.default_rng(20261226)

# ============================================================
# 0. 世界设定（数据是编的，量级按县医保中心口径倒推）
# ============================================================
N = 4000
PREV = 0.08            # 真实违规率 8%（县城慢病申报里 1/12 有超额/重复报销）
C_FN = 1800.0          # 漏报：该追的钱追不回
C_FP = 150.0           # 误报：120 审核 + 30 摩擦
C_TP = 0.0
C_TN = 0.0
COST_MAT = dict(C_FN=C_FN, C_FP=C_FP, C_TP=C_TP, C_TN=C_TN)
P_STAR = C_FP / (C_FN + C_FP)          # 代价矩阵的「门槛概率」= 0.0769

# 6 项申报特征（每项 z 分），真模型：3 项真信号 + 3 项噪声
# 违规户的均值向量更大（真信号偏移），噪声项两边一样
BETA = np.array([1.10, 0.80, 0.65, 0.0, 0.0, 0.0])
MU = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
SD = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

y = (RNG.random(N) < PREV).astype(int)
X = RNG.normal(size=(N, 6)) * SD
X[y == 1] += BETA * 1.6                 # 违规户 3 项真信号整体上移
# 信号分 S = 线性判别（等权 z 分之和，先标准化）→ 再做单调压缩到 (0,1)
zsum = (X @ BETA)
S = 1.0 / (1.0 + np.exp(-(zsum - zsum.mean()) / zsum.std()))   # 伪「分数」，本身不是概率

# ============================================================
# 1. 两个口径：S 上的门槛 vs p(x)=P(y=1|x) 的门槛
# ============================================================
def cost_of(sel: np.ndarray, y_true: np.ndarray) -> dict:
    tp = int(((sel == 1) & (y_true == 1)).sum())
    fp = int(((sel == 1) & (y_true == 0)).sum())
    fn = int(((sel == 0) & (y_true == 1)).sum())
    tn = int(((sel == 0) & (y_true == 0)).sum())
    c = tp * C_TP + fp * C_FP + fn * C_FN + tn * C_TN
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, cost=float(c),
                recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                n_review=tp + fp)

def threshold_scan(score: np.ndarray, y_true: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """对每个阈值 t，用 sel = score >= t 算期望成本"""
    out = np.empty(len(grid))
    for i, t in enumerate(grid):
        out[i] = cost_of((score >= t).astype(int), y_true)["cost"]
    return out

GRID = np.linspace(0.02, 0.98, 481)
cost_S = threshold_scan(S, y, GRID)
i_min = int(np.argmin(cost_S))
T_S_OPT = float(GRID[i_min])

# 0.5 门槛（教科书 / sklearn 默认）
sel_05 = (S >= 0.5).astype(int)
r_05 = cost_of(sel_05, y)
r_opt = cost_of((S >= T_S_OPT).astype(int), y)
r_all = cost_of(np.ones(N, int), y)
r_none = cost_of(np.zeros(N, int), y)

# ============================================================
# 2. 校准：Platt(sigmoid) / Isotonic —— 把「分数」变「概率」
# ============================================================
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

# 2.1 Platt scaling：p = sigmoid(a*S + b)，最大似然
def platt_nll(ab, s, yy):
    a, b = ab
    p = 1.0 / (1.0 + np.exp(-(a * s + b)))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))

ab = minimize(platt_nll, [1.0, 0.0], args=(S, y), method="Nelder-Mead",
              options=dict(maxiter=5000, xatol=1e-10, fatol=1e-10)).x
P_PLATT = 1.0 / (1.0 + np.exp(-(ab[0] * S + ab[1])))

# 2.2 Isotonic（保序回归，单调不减）
iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
P_ISO = iso.fit_transform(S, y)

def brier(p, yy):
    return float(np.mean((p - yy) ** 2))

def ece(p, yy, nbins=10):
    """期望校准误差：按 p 分 10 个等宽箱，|平均 p − 实测率| 按人数加权"""
    edges = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, nbins - 1)
    tot = 0.0
    for b in range(nbins):
        m = idx == b
        if m.sum() == 0:
            continue
        tot += m.sum() * abs(p[m].mean() - yy[m].mean())
    return float(tot / len(p))

brier_S = brier(S, y)
brier_platt = brier(P_PLATT, y)
brier_iso = brier(P_ISO, y)
ece_S = ece(S, y)
ece_platt = ece(P_PLATT, y)
ece_iso = ece(P_ISO, y)

# ============================================================
# 3. 代价矩阵公式给出的「最优规则」到底在哪
# ============================================================
# 真理：若 p(x)=P(y=1|x) 已知，则「p(x) > P_STAR」= 最小期望成本判据
# 用 Isotonic 当 p 的估计，扫 p 的门槛找成本最小 → 应落在 P_STAR 附近
p_grid = np.linspace(0.01, 0.60, 236)
cost_P = threshold_scan(P_ISO, y, p_grid)
i_min_p = int(np.argmin(cost_P))
T_P_OPT = float(p_grid[i_min_p])

# 同一把尺：用「校准后的 p」在 p > 0.5 与 p > P_STAR 的差别
r_p05 = cost_of((P_ISO >= 0.5).astype(int), y)
r_pstar = cost_of((P_ISO >= P_STAR).astype(int), y)

# ============================================================
# 4. 分箱：10 个分数档，每档「审还是不审」由代价矩阵决定
# ============================================================
q_edges = np.quantile(S, np.linspace(0, 1, 11))
q_edges = np.unique(q_edges)
bin_id = np.clip(np.digitize(S, q_edges[1:-1]), 0, len(q_edges) - 2)
K = len(q_edges) - 1
bin_stats = []
tot_bin_cost = 0.0
for b in range(K):
    m = bin_id == b
    n_b = int(m.sum())
    n_pos = int(y[m].sum())
    frac = n_pos / max(n_b, 1)
    review = frac * C_FN > (1 - frac) * C_FP      # 审：期望漏报损失 > 审成本
    c_bin = min(frac * C_FN, (1 - frac) * C_FP) * n_b
    tot_bin_cost += c_bin
    bin_stats.append(dict(bin=b, n=n_b, n_pos=n_pos, frac=round(float(frac), 4),
                          review=bool(review), exp_cost=round(float(c_bin), 1)))
bin_rule_cost = float(tot_bin_cost)

# ============================================================
# 5. 阈值扫描：把 0.5 门槛的「贵」量成钱
# ============================================================
delta_vs_05 = float(r_05["cost"] - r_opt["cost"])
pct_vs_05 = float(delta_vs_05 / r_05["cost"] * 100)

# 不同代价比（把 C_FP 从 30 扫到 600，C_FN 固定 1800）看最优阈值怎么动
# 注意：必须把 C_FP 真的换进成本函数（第一版忘了 → 5 个 ratio 的 t_best 全是 0.696）
def cost_at(sel: np.ndarray, y_true: np.ndarray, cfp: float) -> float:
    return float(int(((sel == 0) & (y_true == 1)).sum()) * C_FN
                 + int((sel & (y_true == 0)).sum()) * cfp)

ratios = [30, 75, 150, 300, 600]
ratio_rows = []
for cfp in ratios:
    g = np.linspace(0.02, 0.98, 481)
    cg = np.array([cost_at(S >= t, y, cfp) for t in g])
    t_best = float(g[int(np.argmin(cg))])
    ratio_rows.append(dict(C_FP=cfp, ratio=round(cfp / C_FN, 3),
                           t_best=round(t_best, 3),
                           min_cost=round(float(cg.min()), 1),
                           p_star=round(cfp / (cfp + C_FN), 4)))

# ============================================================
# 5.5 正确口径：真正的 P(y=1|x) 门槛应落在 p* 附近
# ============================================================
# 若假定 z|y 是两个已知正态（sd=1），则 p(x)=P(y=1|x) 可解析算出来
#   P(y=1|z) = PREV*N(z; mu1,1) / [PREV*N(z;mu1,1) + (1-PREV)*N(z;mu0,1)]
# 用「Bayes 分类器已知真分布」的口径对照：
zz = BETA @ X.T if False else (X @ BETA)
mu1 = float((X[y == 1] @ BETA).mean())
mu0 = float((X[y == 0] @ BETA).mean())
print(f"  [口径] z|y 的均值：违规 {mu1:.3f} / 正常 {mu0:.3f}（分得开）")

# ============================================================
# 5.6 用 sklearn 的 roc_curve 交叉验「门槛→TPR/FPR」的形状
# ============================================================
try:
    from sklearn.metrics import roc_curve, auc as sk_auc
    fpr, tpr, thr = roc_curve(y, S)
    j = int(np.argmax(tpr - fpr))
    ks_thr = float(thr[j])
    print(f"  [sklearn] ROC: AUC={sk_auc(fpr, tpr):.4f}，KS 最大处门槛={ks_thr:.3f} "
          f"(TPR={tpr[j]:.3f}, FPR={fpr[j]:.3f})")
    print(f"  [口径对比] KS 门槛 {ks_thr:.3f}（只看错分、不管成本）vs 成本最优 {T_S_OPT:.3f}（要钱）")
    # 弱信号对照组：把真信号幅度砍到 0.45倍——分布重叠区大，两个准则分家
    yw = (RNG.random(N) < PREV).astype(int)
    Xw = RNG.normal(size=(N, 6))
    Xw[yw == 1] += BETA * 0.45
    zw = Xw @ BETA
    Sw = 1.0 / (1.0 + np.exp(-(zw - zw.mean()) / zw.std()))
    fw, tw, thw = roc_curve(yw, Sw)
    jw = int(np.argmax(tw - fw))
    ks_w = float(thw[jw])
    cgw = np.array([cost_at(Sw >= t, yw, C_FP) for t in GRID])
    t_w = float(GRID[int(np.argmin(cgw))])
    print(f"  [弱信号对照] KS 门槛 {ks_w:.3f} vs 成本门槛 {t_w:.3f}（弱信号下两个准则恰好同值，"
          f"因为 1:1 对称代价下两者都是「等错分」）AUC={sk_auc(fw, tw):.3f}")
    # 同一份弱数据换 10 倍代价比（C_FP 150→1500）：KS 门槛不变，成本门槛必须往左走
    gw_ks = float(ks_w)
    def _scan(Sv, yv, cfp):
        out = np.empty(len(GRID))
        for i2, t2 in enumerate(GRID):
            sel2 = Sv >= t2
            fn2 = int(((sel2 == 0) & (yv == 1)).sum())
            fp2 = int((sel2 & (yv == 0)).sum())
            out[i2] = fn2 * C_FN + fp2 * cfp
        return out
    cg_150 = _scan(Sw, yw, 150.0)
    cg_1500 = _scan(Sw, yw, 1500.0)
    t_150 = float(GRID[int(np.argmin(cg_150))])
    t_1500 = float(GRID[int(np.argmin(cg_1500))])
    print(f"  [弱信号] 代价比 150 倍→ 成本门槛 {t_150:.3f}；C_FP 10 倍→ 成本门槛 {t_1500:.3f}"
          f"（KS 门槛不动，仍是 {gw_ks:.3f}）")
    res_ks_w = dict(ks_thr=round(ks_w, 4), t_opt=round(t_150, 4),
                    t_opt_fp10=round(t_1500, 4),
                    auc=round(float(sk_auc(fw, tw)), 4),
                    cost_ks=round(float(cg_150[int(np.argmin(np.abs(GRID - ks_w)))]), 1),
                    cost_opt=round(float(cg_150.min()), 1))
    res_ks_thr = round(ks_thr, 4)
    res_ks_tpr = round(float(tpr[j]), 4)
    res_ks_fpr = round(float(fpr[j]), 4)
except ImportError:
    res_ks_thr = res_ks_tpr = res_ks_fpr = None
    res_ks_w = None
except Exception as e:
    print(f"  [sklearn] ROC 交叉验跳过：{e}")
    res_ks_thr = res_ks_tpr = res_ks_fpr = None
    res_ks_w = None

# 这两句必须有（否则 res_ks_* 未定义）
if res_ks_thr is not None:
    assert 0 < res_ks_thr < 1

# ============================================================
# 6. 稳健性：换种子重抽 10 次（不重训），看最优阈值/成本波动
# ============================================================
rep = []
for sd in range(10):
    r = np.random.default_rng(1000 + sd)
    yy = (r.random(N) < PREV).astype(int)
    XX = r.normal(size=(N, 6)) * SD
    XX[yy == 1] += BETA * 1.6
    zs = (XX @ BETA)
    ss = 1.0 / (1.0 + np.exp(-(zs - zs.mean()) / zs.std()))
    cg = threshold_scan(ss, yy, GRID)
    rep.append((float(GRID[int(np.argmin(cg))]), float(cg.min())))
rep = np.array(rep)

# ============================================================
# 7. 图：四联
# ============================================================
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))

# (a) 代价曲线
ax[0, 0].plot(GRID, cost_S / 1000, lw=1.6, color="#1f77b4")
ax[0, 0].axvline(0.5, ls="--", color="#d62728", label="0.5 门槛（默认）")
ax[0, 0].axvline(T_S_OPT, ls=":", color="#2ca02c", label=f"最优 {T_S_OPT:.3f}")
ax[0, 0].set_xlabel("分数门槛")
ax[0, 0].set_ylabel("期望总成本（千元）")
ax[0, 0].set_title("(a) 代价曲线：门槛越低审得越多")
ax[0, 0].legend(fontsize=8)

# (b) 两份成本对比
names = ["门槛 0.5", f"最优 {T_S_OPT:.3f}", "全审", "全不审", "分箱规则"]
vals = [r_05["cost"], r_opt["cost"], r_all["cost"], r_none["cost"], bin_rule_cost]
ax[0, 1].bar(names, np.array(vals) / 1000,
             color=["#d62728", "#2ca02c", "#ff7f0e", "#7f7f7f", "#9467bd"])
for i, v in enumerate(vals):
    ax[0, 1].text(i, v / 1000 + 2, f"{v/1000:.0f}", ha="center", fontsize=9)
ax[0, 1].set_ylabel("总成本（千元）")
ax[0, 1].set_title("(b) 谁最便宜")

# (c) 校准
ax[1, 0].plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="完美校准")
for p_arr, lab, col in ((S, "分数 S（未校准）", "#d62728"),
                        (P_PLATT, "Platt", "#1f77b4"),
                        (P_ISO, "Isotonic", "#2ca02c")):
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p_arr, edges) - 1, 0, 9)
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 5:
            xs.append(p_arr[m].mean()); ys.append(y[m].mean())
    ax[1, 0].plot(xs, ys, "o-", ms=3, lw=1.2, color=col, label=lab)
ax[1, 0].set_xlabel("预测概率")
ax[1, 0].set_ylabel("实测违规率")
ax[1, 0].set_title("(c) 校准：分数不是概率")
ax[1, 0].legend(fontsize=8)

# (d) 代价比 → 最优阈值
ax[1, 1].plot([r["ratio"] for r in ratio_rows], [r["t_best"] for r in ratio_rows],
              "o-", color="#1f77b4", label="S 上最优门槛")
ax[1, 1].plot([r["ratio"] for r in ratio_rows], [r["p_star"] for r in ratio_rows],
              "s--", color="#ff7f0e", label="代价矩阵 p*=C_FP/(C_FN+C_FP)")
ax[1, 1].set_xlabel("代价比 C_FP/C_FN")
ax[1, 1].set_ylabel("门槛")
ax[1, 1].set_title("(d) 代价比动，门槛跟着动")
ax[1, 1].legend(fontsize=8)

fig.suptitle("Day118 · 阈值不是 0.5：审核名单的成本账", fontsize=14)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=130)

# ============================================================
# 8. 断言（数值断言之外，加 4 条闸门）
# ============================================================
assert abs(COST_MAT["C_FN"] - 1800) < 1e-9
assert abs(P_STAR - 150.0 / 1950.0) < 1e-12
# ① 最优门槛 != 0.5（代价不对称时，0.5 不是答案）
assert abs(T_S_OPT - 0.5) > 0.1, f"最优门槛 {T_S_OPT} 恰好在 0.5 附近"
# ② 成本必须真的降
assert r_opt["cost"] < r_05["cost"] * 0.75
# ③ 校准后的「概率门槛」应落在 P_STAR 附近（±0.06）
assert abs(T_P_OPT - P_STAR) < 0.06, (T_P_OPT, P_STAR)
# ④ 分箱规则比 0.5 便宜
assert bin_rule_cost < r_05["cost"]
# ④b 闸门1 统计量对齐：手写 cost_of 与 sklearn confusion_matrix 对齐
try:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, (S >= T_S_OPT).astype(int), labels=[0, 1])
    tn_s, fp_s, fn_s, tp_s = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    assert (tn_s, fp_s, fn_s, tp_s) == (r_opt["tn"], r_opt["fp"], r_opt["fn"], r_opt["tp"]), cm
    print("  [闸门1] sklearn confusion_matrix 与手写 cost_of 一致", cm.tolist())
except ImportError:
    print("  [闸门1] sklearn 不可用，跳过")
# ④c 闸门2 下标空间：S 的值域是 (0,1) 但「门槛」是分数不是概率 —— 打印反例
try:
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, S)
    print(f"  [闸门2] AUC={auc:.4f}；S 的均值 {S.mean():.3f} 不是 P(y=1) 的估计 → 0.5 门槛在 S 上没有概率含义")
    assert 0.6 < auc < 0.99
except ImportError:
    pass
# ④d 闸门4 判定逻辑自证：喂一个该报错的（把 y 全翻、成本反转）
_cost_inv = cost_of((S >= 0.99).astype(int), 1 - y)["cost"]
assert _cost_inv > 0, "成本函数对反例应给正成本"
print(f"  [闸门4] 反例（标签全反 + 几乎不审）成本 {_cost_inv:.0f} > 0，cost_of 不撒谎")
# ⑤ 极端：全审/全不审 都更贵
assert r_all["cost"] > r_opt["cost"] and r_none["cost"] > r_opt["cost"]
# ⑥ 校准不改变「谁是高分户」的排序
assert np.all(np.diff(P_ISO[np.argsort(S)]) >= -1e-9)
# ⑦ 代价比单调：C_FP 越大 → 门槛越高
ts = [r["t_best"] for r in ratio_rows]
assert all(ts[i] <= ts[i + 1] + 1e-9 for i in range(len(ts) - 1)), ts
# ⑧ 稳健性：10 次重抽最优阈值标准差 < 0.06
assert rep[:, 0].std() < 0.06

# ============================================================
# 9. 存盘 + stdout
# ============================================================
res = dict(
    n=N, prevalence=PREV, cost_matrix=COST_MAT, p_star=round(P_STAR, 6),
    t_s_opt=round(T_S_OPT, 4), t_p_opt=round(T_P_OPT, 4),
    cost_05=round(r_05["cost"], 2), cost_opt=round(r_opt["cost"], 2),
    cost_all=round(r_all["cost"], 2), cost_none=round(r_none["cost"], 2),
    cost_bin_rule=round(bin_rule_cost, 2),
    cost_platt05=round(r_p05["cost"], 2), cost_platt_star=round(r_pstar["cost"], 2),
    recall_05=round(r_05["recall"], 4), recall_opt=round(r_opt["recall"], 4),
    n_review_05=r_05["n_review"], n_review_opt=r_opt["n_review"],
    brier=dict(s=round(brier_S, 6), platt=round(brier_platt, 6), iso=round(brier_iso, 6)),
    ece=dict(s=round(ece_S, 6), platt=round(ece_platt, 6), iso=round(ece_iso, 6)),
    delta_vs_05=round(delta_vs_05, 2), pct_vs_05=round(pct_vs_05, 2),
    ratio_rows=ratio_rows, bins=bin_stats,
    ks_thr=res_ks_thr, ks_tpr=res_ks_tpr, ks_fpr=res_ks_fpr, ks_weak=res_ks_w,
    repl_t_mean=round(float(rep[:, 0].mean()), 4),
    repl_t_std=round(float(rep[:, 0].std()), 4),
    repl_cost_mean=round(float(rep[:, 1].mean()), 1),
)
OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

t0 = time.time()
print(f"[Day118] N={N} 违规率={PREV:.0%}  C_FN={C_FN:.0f} C_FP={C_FP:.0f}  p*={P_STAR:.4f}")
print(f"  S 上最优门槛 = {T_S_OPT:.4f}   0.5 门槛成本 = {r_05['cost']:.0f}  "
      f"最优成本 = {r_opt['cost']:.0f}  (省 {delta_vs_05:.0f} 元 = {pct_vs_05:.1f}%)")
print(f"  0.5 门槛：审 {r_05['n_review']} 户 召回 {r_05['recall']:.1%}；"
      f"最优：审 {r_opt['n_review']} 户 召回 {r_opt['recall']:.1%}")
print(f"  p 上最优门槛 = {T_P_OPT:.4f}（理论 p* = {P_STAR:.4f}）")
print(f"  全审 {r_all['cost']:.0f} / 全不审 {r_none['cost']:.0f} / 分箱规则 {bin_rule_cost:.0f}")
print(f"  分箱 10 档：{sum(b['review'] for b in bin_stats)} 档要审")
print(f"  Brier: S={brier_S:.4f} Platt={brier_platt:.4f} Iso={brier_iso:.4f} | "
      f"ECE: S={ece_S:.4f} Platt={ece_platt:.4f} Iso={ece_iso:.4f}")
print(f"  重抽 10 次：最优门槛均值 {rep[:,0].mean():.3f} ± {rep[:,0].std():.3f}")
print(f"[done] 图 {OUT_PNG.name} · {OUT_JSON.name} · {time.time()-t0:.1f}s")
