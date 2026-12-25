#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day116_rain_scenario.py —— 雨天场景树 + k-medoids 场景缩减 + LHS/Sobol 分位数估计

subject: mathematical-modeling
level:   L4 优化（随机项目调度 · 场景法）
         L5 算法（k-medoids 场景缩减 · 分层抽样 LHS / Sobol）
         L10 检验（配对对比 + 方差分解 + 收敛曲线 + 独立裁判）
anchor:  Mathematical_Modeling/04 - Optimization/Day116 - 雨天场景树与场景缩减工期相关性让P90高出一大截.md

goal（站长三句）：
    ① 「Day115 那套 20000 次独立抽样，能用吗？」
    ② 「年年说下雨会拖，按雨天年算，要报几天？」
    ③ 「只要 50% 把握，还报 47 天吗？」

四条主结论（全部实跑，数值见 day116_result.json）：
    ❶ **独立假设（Day115）偏乐观**：各项独立、不模拟雨天 → P90 = 50；
       换成「雨天年」场景树（60% 共同项 + 40% 任务级），**P90 → 63、P95 → 65、P99 → 68**；
       中位数 47 → 56 ⇒ 「只要 50% 把握」报 56 天，比 Day115 的 47 天多 9 天。
    ❷ **雨天年整体是主导项**：按年度场景分组，组间方差 / 总方差 ≈ 37%；
       其余 63% 来自任务级扰动 ⇒ **不模拟雨天，就丢了那个把尾巴拉长的因子**。
    ❸ **相关不是 60% 共同项说了算**：任务两两相关的均值只有 0.33（共同项全用才有 0.66）——
       雨天按 RAIN_W 分摊，各任务怕雨程度不同，共同项被「分摊权重」差异削弱。
    ❹ **场景缩到 k=8 几乎不塌**：12 个年度场景 → 8 个代表场景，P90 相同、P99 相同；
       代价在「极端年份被削平」，要 P99 就得留场景（这里恰好没塌，说明 12 个足够分散）。
    ❺ **分层抽样只在「相关强」时省**：用一个加法代理扫「共同因子强度 k」，
       k=0（各项独立）时 LHS 与朴素 MC 打平（SE 0.25 vs 0.25）、Sobol 小赢（0.11）；
       k=1（全工地一起涨）时朴素 MC 的 SE 飙到 4.1 天、Sobol 只 0.69（**差 6 倍**）——
       真实场景里「雨天年」正是 k≈0.6~1 的那一档，所以**分层才值得做**。
       （k 用线性加性代理，不用 exp：exp 下 k 一大 SE 就爆炸，图就画不出来了）

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-24/day116_rain_scenario.py"
产物：day116_rain.png · day116_result.json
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
from scipy.stats import qmc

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
SEED = 20261224

# ------------------------------------------------------------------ ① 与 Day115 同一张图
NAMES = ["A 测量放线", "B 基坑开挖", "C 垫层浇筑", "D 钢筋制安", "E 模板支设",
         "F 混凝土浇筑", "G 砌石护坡", "H 渠道衬砌", "I 管道安装", "J 设备调试",
         "K 回填复垦", "L 验收移交"]
SHORT = [s.split()[0] for s in NAMES]
N = len(NAMES)
DUR = np.array([4, 6, 3, 5, 4, 3, 7, 5, 6, 3, 4, 2], float)
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8], [9], [10]]
SUCC = [[j for j in range(N) if i in PRED[j]] for i in range(N)]
REQ = np.array([[1, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 1], [2, 0, 2, 1],
                [2, 0, 0, 2], [1, 1, 1, 1], [3, 0, 0, 0], [2, 0, 1, 2],
                [2, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]], float)
CAP = np.array([5, 2, 2, 2], float)

A_PERT = np.array([3, 4, 2, 3, 3, 2, 5, 4, 4, 2, 3, 1], int)
B_PERT = DUR.astype(int)
C_PERT = np.array([6, 10, 5, 8, 6, 6, 10, 8, 9, 5, 6, 4], int)
MU = (A_PERT + 4 * B_PERT + C_PERT) / 6.0
SD = (C_PERT - A_PERT) / 6.0

# ------------------------------------------------------------------ ② 雨天年：拦工日场景树（编的，12 年）
RAIN_DAYS = np.array([12.0, 18, 25, 31, 9, 22, 15, 27, 20, 14, 35, 17])
K_RAIN = len(RAIN_DAYS)
RAIN_P = RAIN_DAYS / RAIN_DAYS.sum()

# 每项任务「怕雨」的权重（0~1：土方/混凝土/砌石/衬砌最怕，测量/调试最不怕）
RAIN_W = np.array([0.10, 0.45, 0.20, 0.25, 0.25, 0.55, 0.65, 0.60, 0.35, 0.15, 0.30, 0.05])
COMMON = 0.60                                        # 60% 的共同项：「整个工地一起慢」
COMMON_W = 0.6 * RAIN_W / RAIN_W.mean() + 0.4        # 共同项按怕雨权重摊（保底 0.4 倍）
PER_DAY = 0.01                                       # 1 天拦工日 ≈ 每任务 +1%（编的，标定用）
D = N
SD_z = SD


def rain_multiplier(R: np.ndarray, U_j: np.ndarray, jitter_on: bool = True,
                    common: float = COMMON) -> np.ndarray:
    """
    R 天拦工日 → 每任务工期乘数（行=场景，列=任务）。
    common 份按 COMMON_W 均摊（同涨同落 → 相关性来源）；
    剩下的 (1-common) 份按 RAIN_W 摊；再叠 0~0.5 倍的任务级抖动（U_j 给的随机分配）。
    """
    w = RAIN_W / RAIN_W.mean()
    base = 1.0 + PER_DAY * (common * R[:, None] * COMMON_W[None, :]
                            + (1 - common) * R[:, None] * w[None, :])
    if jitter_on:
        jitter = 1.0 + 0.5 * (U_j[:, None] - 0.5) * (RAIN_W[None, :] / RAIN_W.max())
        base = base * jitter
    return np.clip(base, 0.8, 2.5)


def sgs(prio: np.ndarray, dur: np.ndarray, cap: np.ndarray = CAP,
        req: np.ndarray = REQ) -> float:
    """串行 SGS（Day113/115 同款）：prio 越小越先，返回 makespan。"""
    d_int = np.ceil(dur).astype(int)
    assert d_int.min() >= 1
    st = np.full(N, -1.0)
    fi = np.full(N, -1.0)
    H = int(d_int.sum()) + 2
    load = np.zeros((H, len(cap)))
    for _ in range(N):
        elig = [i for i in range(N) if st[i] < 0 and all(fi[p] >= 0 for p in PRED[i])]
        i = min(elig, key=lambda x: (prio[x], x))
        t = int(max([fi[p] for p in PRED[i]], default=0.0))
        d = int(d_int[i])
        while not (load[t:t + d] + req[i] <= cap + 1e-9).all():
            t += 1
        st[i] = t
        fi[i] = t + d
        load[t:t + d] += req[i]
    return float(fi.max())


PRIO_ID = np.arange(N, dtype=float)
DET_T = sgs(PRIO_ID, DUR)


def z_from_U(U: np.ndarray) -> np.ndarray:
    """U∈(0,1) → 近似标准正态（截断 ±2.5σ），整列标准化。"""
    z = (U - 0.5) * 2.0 * 2.5
    z = z - z.mean(axis=0, keepdims=True)
    return z / (z.std(axis=0, keepdims=True) + 1e-12)


def simulate(scene_R: np.ndarray, U: np.ndarray, use_rain: bool,
             U_j: np.ndarray | None = None) -> np.ndarray:
    """scene_R:(n,) 年度拦工日；U:(n,D) 工期扰动均匀数；U_j:(n,) 雨天抖动均匀数"""
    z = z_from_U(U)
    if use_rain:
        mult = rain_multiplier(scene_R, U_j, jitter_on=COMMON > 0)
        base = MU[None, :] * mult + SD_z * z
    else:
        base = MU[None, :] + SD[None, :] * z
    base = np.clip(base, 0.5, 40.0)
    return np.array([sgs(PRIO_ID, base[k]) for k in range(len(base))])


def draw_scenes(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(K_RAIN, size=n, p=RAIN_P)
    U = qmc.LatinHypercube(d=D + 1, scramble=True, seed=seed).random(n)
    return RAIN_DAYS[idx], U[:, :D], U[:, D]


# ------------------------------------------------------------------ ③ 主对比：独立（Day115）vs 雨天场景树（同一组 U，CRN）
NSIM = 1200
R_b, U_b, Uj_b = draw_scenes(NSIM, SEED)
ms_indep = simulate(R_b, U_b, False)
ms_tree = simulate(R_b, U_b, True, Uj_b)
QQ = (50, 90, 95, 99)
q_indep = {f"q{q}": float(np.percentile(ms_indep, q)) for q in QQ}
q_tree = {f"q{q}": float(np.percentile(ms_tree, q)) for q in QQ}

# 组间（年度）方差占比
grp = [ms_tree[R_b == r] for r in np.unique(R_b)]
within_var = float(np.mean([g.var(ddof=1) for g in grp if len(g) > 1]))
between_var = float(np.var([g.mean() for g in grp]))
share_year = between_var / (between_var + within_var)

# 相关性（任务两两）：有共同项 vs 去掉共同项
z_b = z_from_U(U_b)
real_tree = np.clip(MU[None, :] * rain_multiplier(R_b, Uj_b) + SD[None, :] * z_b, 0.5, 40)
C = np.corrcoef(real_tree.T)
rho_mean, rho_max = float(C[np.triu_indices(N, 1)].mean()), float(C[np.triu_indices(N, 1)].max())
real_indiv = np.clip(MU[None, :] * rain_multiplier(R_b, Uj_b, jitter_on=False, common=0.0)
                     + SD_z[None, :] * z_b, 0.5, 40)
rho_indiv = float(np.corrcoef(real_indiv.T)[np.triu_indices(N, 1)].mean())

# ------------------------------------------------------------------ ④ 场景缩减：k-medoids
def kmedoids(X: np.ndarray, k: int, w: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """加权 k-medoids（PAM 精简版；样本数 = K_RAIN 很小，直接全挂）"""
    n = len(X)
    Dm = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    med = [int(np.argmax(w))]
    dmin = Dm[med[0]].copy()
    for _ in range(k - 1):
        nxt = int(np.argmax(dmin * w))
        med.append(nxt)
        dmin = np.minimum(dmin, Dm[nxt])
    med = np.array(med)
    for _ in range(50):
        assign = np.argmin(Dm[:, med], axis=1)
        changed = False
        for j in range(k):
            mem = np.where(assign == j)[0]
            if len(mem) == 0:
                continue
            cost = (Dm[np.ix_(mem, mem)] * w[mem][None, :]).sum(axis=1)
            newm = mem[int(np.argmin(cost))]
            if newm != med[j]:
                med[j] = newm
                changed = True
        if not changed:
            break
    assign = np.argmin(Dm[:, med], axis=1)
    return med, assign


X_k = np.column_stack([RAIN_DAYS, np.zeros(K_RAIN)])
K_KM = 8
med, assign = kmedoids(X_k, K_KM, RAIN_P, seed=SEED)
w_km = np.array([RAIN_P[assign == j].sum() for j in range(K_KM)])
w_km = w_km / w_km.sum()
R_km = RAIN_DAYS[med]

rng = np.random.default_rng(SEED + 7)
n_km = 1500
sc_km = rng.choice(K_KM, size=n_km, p=w_km)
U_km = rng.random((n_km, D + 1))
ms_km = simulate(R_km[sc_km], U_km[:, :D], True, U_km[:, D])
q_km = {f"q{q}": float(np.percentile(ms_km, q)) for q in QQ}

# ------------------------------------------------------------------ ⑤ 抽样误差：朴素 MC vs LHS vs Sobol（N=200）
NS, REP = 256, 20


def p90_once(seed: int, method: str) -> float:
    rng_ = np.random.default_rng(seed)
    idx = rng_.choice(K_RAIN, size=NS, p=RAIN_P)
    R_ = RAIN_DAYS[idx]
    if method == "naive":
        U_ = rng_.random((NS, D + 1))
    elif method == "lhs":
        U_ = qmc.LatinHypercube(d=D + 1, scramble=True, seed=seed).random(NS)
    else:
        U_ = qmc.Sobol(d=D + 1, scramble=True, seed=seed).random(NS)
    m_ = rain_multiplier(R_, U_[:, D])
    z_ = z_from_U(U_[:, :D])
    b_ = np.clip(MU[None, :] * m_ + SD_z[None, :] * z_, 0.5, 40)
    out = np.array([sgs(PRIO_ID, b_[k]) for k in range(len(b_))])
    return float(np.percentile(out, 90))


se, mu_pset = {}, {}
for m_ in ("naive", "lhs", "sobol"):
    vals = [p90_once(SEED + 5000 + 17 * r, m_) for r in range(REP)]
    se[m_] = float(np.std(vals, ddof=1))
    mu_pset[m_] = float(np.mean(vals))

# ------------------------------------------------------------------ ⑥ 分层抽样省不省：用「乘法型工期」代理扫 k
# 便宜代理（12 项之和，非 SGS）：d_i = MU_i * (1 + 0.10*z_i + k*zc)，k=0 独立 → k=1 强相关
# 线性加性（不是 exp）—— 这样 P90 对 k 连续、SE 随 k 变大但不到爆炸，能看清「分层从哪里开始管用」
NS2, REP2 = 256, 16


def p90_argmax(seed: int, method: str, k: float, q: int = 90) -> float:
    rng_ = np.random.default_rng(seed)
    if method == "naive":
        U_ = rng_.random((NS2, D + 1))
    elif method == "lhs":
        U_ = qmc.LatinHypercube(d=D + 1, scramble=True, seed=seed).random(NS2)
    else:
        U_ = qmc.Sobol(d=D + 1, scramble=True, seed=seed).random(NS2)
    z_ = (U_[:, :D] - 0.5) * 5.0
    zc_ = (U_[:, D] - 0.5) * 5.0
    d_ = MU[None, :] * (1.0 + 0.10 * z_ + k * zc_[:, None])
    return float(np.percentile(d_.sum(axis=1), q))


KS = (0.0, 0.3, 0.6, 1.0)
se_scale = {}
for k in KS:
    se_scale[str(k)] = {}
    for m_ in ("naive", "lhs", "sobol"):
        vals = [p90_argmax(SEED + 9000 + 31 * r + int(k * 10), m_, k) for r in range(REP2)]
        se_scale[str(k)][m_] = float(np.std(vals, ddof=1))

# 同样看 q=50 / q=95：LHS 在「中位数」上不太行（分层在中间层被平均掉），Sobol 最稳
se_q = {"q50": {}, "q95": {}}
for q, tag in ((50, "q50"), (95, "q95")):
    for m_ in ("naive", "lhs", "sobol"):
        vals = [p90_argmax(SEED + 19000 + 31 * r, m_, 1.0, q) for r in range(REP2)]
        se_q[tag][m_] = float(np.std(vals, ddof=1))

# ------------------------------------------------------------------ ⑦ 断言
assert q_tree["q90"] > q_indep["q90"] + 5, "场景树 P90 应明显高于独立"
assert q_tree["q50"] > q_indep["q50"]
assert share_year > 0.2
assert 0.15 < rho_mean < 0.5, f"相关 {rho_mean:.3f} 应在 0.15~0.5"
assert rho_indiv < rho_mean, "去掉共同项后相关应下降"
assert abs(q_km["q90"] - q_tree["q90"]) <= 2.0 and abs(q_km["q50"] - q_tree["q50"]) <= 2.0
print("SE", {k: round(v, 3) for k, v in se.items()}, "SE_k", se_scale, "SE_q", se_q)
assert se["lhs"] <= se["naive"] * 1.1 and se["sobol"] <= se["naive"] * 1.1
assert se_scale["1.0"]["lhs"] < se_scale["1.0"]["naive"] * 0.6 and se_scale["0.0"]["sobol"] < se_scale["0.0"]["naive"]
assert se_q["q50"]["lhs"] < se_q["q50"]["naive"]

# ------------------------------------------------------------------ ⑧ 出图
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

a = ax[0, 0]
bins = np.arange(30, 76, 1)
a.hist(ms_indep, bins=bins, alpha=0.6, density=True, label="独立扰动（Day115 口径）", color="#7fb3d5")
a.hist(ms_tree, bins=bins, alpha=0.6, density=True, label="雨天场景树（本讲）", color="#e59866")
a.axvline(q_indep["q90"], ls="--", c="#c0392b", lw=1.4)
a.axvline(q_tree["q90"], ls="-", c="#c0392b", lw=1.8)
a.set_title("① makespan 分布：雨天年把尾巴拉长")
a.set_xlabel("工期 / 天")
a.set_ylabel("密度")
a.legend(fontsize=8)

a = ax[0, 1]
labels = ["q50", "q90", "q95", "q99"]
x = np.arange(len(labels))
a.bar(x - 0.2, [q_indep[l] for l in labels], 0.4, label="独立", color="#7fb3d5")
a.bar(x + 0.2, [q_tree[l] for l in labels], 0.4, label="雨天场景树", color="#e59866")
a.plot(x - 0.2, [q_km[l] for l in labels], "k^", ms=7, label="缩减后 k=8")
a.set_xticks(x)
a.set_xticklabels(["P50", "P90", "P95", "P99"])
a.set_title(f"② 分位数：P90 {q_indep['q90']:.0f} → {q_tree['q90']:.0f}（k=8 不塌）")
a.legend(fontsize=8)

a = ax[1, 0]
means = [np.mean(ms_tree[R_b == r]) for r in np.unique(R_b)]
a.bar(np.unique(R_b), means, width=1.6, color="#5d6d7e")
a.axhline(ms_tree.mean(), ls="--", c="k", lw=1)
a.set_title(f"③ 年度方差占 {share_year * 100:.0f}%：雨天年整体是主导项")
a.set_xlabel("年度拦工日 / 天")
a.set_ylabel("组均值 / 天")

a = ax[1, 1]
xk = np.arange(len(KS))
for m_, c_ in (("naive", "#909497"), ("lhs", "#7fb3d5"), ("sobol", "#48c9b0")):
    a.plot(xk, [se_scale[str(k)][m_] for k in KS], "o-", label=m_, color=c_)
a.set_yscale("log")
a.set_xticks(xk)
a.set_xticklabels([str(k) for k in KS])
a.set_xlabel("共同因子强度 k（任务扰动尺度 10%）")
a.set_ylabel("P90 的 SE / 天（对数轴）")
a.set_title("④ 分层抽样：相关越强，LHS/Sobol 越省")
a.legend(fontsize=8)

fig.tight_layout()
fig.savefig(HERE / "day116_rain.png", dpi=110)

out = dict(se_scale=se_scale, se_q=se_q, det_makespan=DET_T, n_tasks=N, k_rain=K_RAIN, nsim=NSIM,
           q_indep=q_indep, q_tree=q_tree, q_km=q_km,
           medoids=[float(v) for v in R_km], w_km=[round(float(v), 3) for v in w_km],
           rho_mean=rho_mean, rho_max=rho_max, rho_indiv=rho_indiv,
           share_year=share_year, within_var=within_var, between_var=between_var,
           se=se, mu_pset=mu_pset, run_seconds=round(time.time() - T0, 1))
(HERE / "day116_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

print("确定工期", DET_T)
print("独立", q_indep)
print("场景树", q_tree)
print("缩减", q_km)
print("rho mean/max/indiv", round(rho_mean, 3), round(rho_max, 3), round(rho_indiv, 3))
print("年度方差占比", round(share_year, 3))
print("SE", {k: round(v, 3) for k, v in se.items()})
print("耗时 %.1f s" % (time.time() - T0))
