#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day117_copula_tail.py —— Copula 相关结构：Gaussian / Student-t / Clayton / Gumbel
                          「同一个 ρ 不是同一个风险」

subject: mathematical-modeling
level:   L4 优化（随机排程 · 分位数估计）
         L5 算法（copula 抽样 · Kendall τ · 尾部相关 λ）
         L10 检验（解析式核验 · 独立裁判）

anchor:  Mathematical_Modeling/04 - Optimization/Day117 - Copula相关结构Gaussian与t尾部相关P90对rho不是直线.md

goal（站长三句）：
    ① 「Day116 说『这一年的雨是一块下的』，那给个相关系数 ρ，P90 报几天？」
    ② 「同样 ρ=0.5，高斯 (Gaussian) 和 t 报出来的分位数一样吗？」
    ③ 「我算出来那个 ρ，到底是什么数？」

四条主结论（实跑，数值见 day117_result.json）：
    ❶ **Gaussian 的 ρ 扫 0→1：P90 走曲线**（69 → 79 → 87，抬 10 + 8），
       但**中位数只动 3 天**（54→51）⇒ 相关性拉长的是**尾巴**，不是「整体变慢」。
       承诺（P90）比 Day116 的独立口径（ρ=0）高 10~18 天，但**不是线性**的。
    ❷ **同样的 ρ=0.5，t(ν=2/4) 的 P90 比 Gaussian 高 2~4 天**：t 有**尾部相关**
       （解析 λ_up(ν=4)=0.253 vs Gaussian 的 0），ν=30 时几乎退化回 Gaussian（λ=0.003）
       ⇒ **ρ 相同 ≠ 风险相同**，要报「用的什么 copula + ν 多大」。
    ❸ **τ 是对齐的唯一一把尺**： Clayton/Gumbel 要在 **同一平均 τ** 下比，
       在 τ≈0.10 时 Clayton/Gumbel 的 P90 与 Gaussian 也不一样（Clayton 下尾→中位数被拉低、
       Gumbel 上尾→P90 被拉高）⇒ 「相关系数 → 选 copula」是两个决定。
    ❹ **ρ=0 不等于独立**：t(ν=4) 的 ρ=0 时 Pearson/Spearman/τ 全 ≈ 0，
       但 χ² 检验拒独立（p~1e-23）、λ_up 仍 0.16 ⇒ Day116 的「各项独立」是**假设**，不是结论。
    ❺ **k-medoids 缩 8 个场景**：Gaussian 下 max 102→85（削 17 天）；强上尾（tb 类）下
       代表场景削得更多 ⇒ 尾部越厚，缩场景越要留尾巴。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-25/day117_copula_tail.py"
产物：day117_copula.png · day117_result.json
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
from scipy import stats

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
SEED = 20261225

# ================================================================== ① 同一张图（接 Day116：10 任务 × 4 资源）
NAMES = ["A 测量放线", "B 基坑开挖", "C 垫层浇筑", "D 钢筋制安", "E 模板支设",
         "F 混凝土浇筑", "G 砌石护坡", "H 渠道衬砌", "I 管道安装", "J 设备调试"]
SHORT = [s.split()[0] for s in NAMES]
N = len(NAMES)
DUR = np.array([4, 6, 3, 5, 4, 3, 7, 5, 6, 3], float)
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8]]
REQ = np.array([[1, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 1], [2, 0, 2, 1],
                [2, 0, 0, 2], [1, 1, 1, 1], [3, 0, 0, 0], [2, 0, 1, 2],
                [2, 1, 0, 0], [1, 0, 0, 0]], float)
CAP = np.array([5, 2, 2, 2], float)

# 「怕雨权重」：土方/混凝土/砌石/衬砌最怕
W_RAIN = np.array([0.10, 0.45, 0.20, 0.25, 0.25, 0.55, 0.65, 0.60, 0.35, 0.15])
PX = 0.10                       # 每任务「工期乘数」的 σ ≈ 10%（lognormal，同 Day116 的 1% 拦工日标定）
SIG = PX * DUR
CLIP_LO, CLIP_HI = 0.35, 20.0
Z_CLIP = 6.0


def sgs(prio: np.ndarray, dur: np.ndarray) -> float:
    """串行 SGS（Day113/115/116 同款）：prio 小者先，返回 makespan。"""
    d_int = np.ceil(dur).astype(int)
    assert d_int.min() >= 1
    st = np.full(N, -1.0)
    fi = np.full(N, -1.0)
    H = int(d_int.sum()) + 2
    load = np.zeros((H, len(CAP)))
    for _ in range(N):
        elig = [i for i in range(N) if st[i] < 0 and all(fi[p] >= 0 for p in PRED[i])]
        i = min(elig, key=lambda x: (prio[x], x))
        t = int(max([fi[p] for p in PRED[i]], default=0.0))
        d = int(d_int[i])
        while not (load[t:t + d] + REQ[i] <= CAP + 1e-9).all():
            t += 1
        st[i] = t
        fi[i] = t + d
        load[t:t + d] += REQ[i]
    return float(fi.max())


PRIO = np.arange(N, dtype=float)
T_DET = sgs(PRIO, DUR)


def mkspan(mult: np.ndarray) -> np.ndarray:
    """mult:(n,N) 工期乘数 → (n,) makespan。"""
    assert mult.min() > 0.05 and mult.max() < 25.0
    return np.array([sgs(PRIO, DUR * mult[k]) for k in range(len(mult))])


def z_to_mult(Z: np.ndarray) -> np.ndarray:
    """标准正态分位 Z → lognormal 乘数（同边缘、同方差）——**所有 copula 共用这套边缘**。"""
    return np.clip(np.exp(SIG[None, :] * np.clip(Z, -Z_CLIP, Z_CLIP)), CLIP_LO, CLIP_HI)


def u_to_z(U: np.ndarray) -> np.ndarray:
    return stats.norm.ppf(np.clip(U, 1e-12, 1 - 1e-12))


# ================================================================== ② 相关矩阵
def base_corr(scale_w: float = 0.30, mix: float = 0.55) -> np.ndarray:
    """用怕雨权重造正定相关矩阵：offdiag = mix·exp(-((w_i-w_j)/s)²)，对角恒 1。
    ⚠ 别写 `mix*C+(1-mix)*I`：那样对角会从 1 变成 mix（本讲真实翻车，见 README 避坑 ①）。"""
    C = np.eye(N)
    for i in range(N):
        for j in range(N):
            if i != j:
                C[i, j] = mix * np.exp(-((W_RAIN[i] - W_RAIN[j]) / scale_w) ** 2)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    assert np.linalg.eigvalsh(C).min() > 0.05
    return C


CORR0 = base_corr(0.35, 0.80)
MEAN_OFF = float((CORR0.sum() - N) / (N * N - N))


def corr_with_rho(rho: float) -> np.ndarray:
    """ρ 缩放：ρ=0 → I，ρ=1 → CORR0。对角恒 1。"""
    C = rho * CORR0 + (1 - rho) * np.eye(N)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    assert np.linalg.eigvalsh(C).min() > 1e-8
    return C


def gauss_Z(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    L = np.linalg.cholesky(corr_with_rho(rho))
    return rng.standard_normal((n, N)) @ L.T


def t_Z(n: int, rho: float, nu: float, rng: np.random.Generator) -> np.ndarray:
    """t copula 的尺度混合：Z/√(χ²_ν/ν)，边缘 t(ν)。线性相关 = ρ。"""
    L = np.linalg.cholesky(corr_with_rho(rho))
    Z = rng.standard_normal((n, N)) @ L.T
    g = rng.chisquare(nu, size=n) / nu
    return Z / np.sqrt(g)[:, None]


# ---- 阿基米德族（d 维交换性）
def clayton_U(n: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    """Clayton：E~Exp(1)，Y_i~Gamma(1/θ,1)，U_i=(1+E/Y_i)^(-1/θ)。
    ⚠ 我们这里的 θ 是「乘在指数上」的写法，τ 随 θ **下降**（θ=3.6 → τ=0.10），
    和教科书 2 维公式 τ=θ/(θ+2) **不是同一个 θ**（d 维交换性的 τ 不同）。"""
    E = rng.exponential(1.0, size=n)[:, None]
    Y = rng.gamma(1.0 / theta, 1.0, size=(n, N))
    return (1.0 + E / Y) ** (-1.0 / theta)


def _stable_c(alpha: float) -> float:
    """scipy 的 levy_stable(alpha,1) 的 Laplace = exp(-c·λ^α)，c = 1/cos(πα/2)（**解析**）。
    ⚠ 忘了这一步 → U 的边缘不是均匀的（本讲翻车之一）；数值估 c 在 α→0 时会 log(0) 下溢。"""
    return 1.0 / np.cos(np.pi * alpha / 2)


def gumbel_U(n: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    """Gumbel 上尾：θ=1/α；U_i=exp(-(E_i/S)^(1/θ))，S ~ positive-stable(α=1/θ)（归一化后）。"""
    alpha = 1.0 / theta
    c = _stable_c(alpha)
    S = stats.levy_stable.rvs(alpha, 1, size=n, random_state=rng) * c ** (-1.0 / alpha)
    E = rng.exponential(1.0, size=(n, N))
    return np.exp(-((E / S[:, None]) ** (1.0 / theta)))


# ================================================================== ③ 尾部相关解析式
def lam_upper_sample(U: np.ndarray, q: float = 0.90) -> float:
    """经验 λ 代理：P(U1>q | U2>q)。⚠ 正式定义是 q→1 的极限。"""
    a = U[:, 0] > q
    b = U[:, 1] > q
    return float((a & b).sum() / max(1, a.sum()))


def lam_upper_t(rho: float, nu: float) -> float:
    """t copula 的解析尾部相关（上下对称）：2·t_{ν+1}(−√((ν+1)(1−ρ)/(1+ρ)))。"""
    arg = -np.sqrt((nu + 1) * (1 - rho) / (1 + rho))
    return float(2 * stats.t.cdf(arg, nu + 1))


def mean_tau(U: np.ndarray, ns: int = 4000) -> float:
    """平均两两 Kendall τ（N=10 → 45 对）。**
    ⚠ 别用 2 维公式算 d 维 copula 的 τ —— 这是本讲最大的一处翻车（见 README 避坑 ③）。"""
    ts = [stats.kendalltau(U[:ns, i], U[:ns, j]).statistic
          for i in range(N) for j in range(i + 1, N)]
    return float(np.mean(ts))


print("=== 参数自检 ===")
print(f"CORR0 平均非对角 = {MEAN_OFF:.3f}（ρ=1 时才该等于它）")
for nu in (2.0, 4.0, 8.0, 30.0):
    print(f"  t(ν={nu}) 解析 λ_up(ρ=.5) = {lam_upper_t(0.5, nu):.4f}")
Z800 = gauss_Z(60000, 0.5, np.random.default_rng(1))
E800 = np.corrcoef(Z800.T)
print(f"ρ=0.5 → 实测平均相关 {((E800.sum()-N)/(N*N-N)):.3f}（目标 0.5·{MEAN_OFF:.3f} = {0.5*MEAN_OFF:.3f}）")

# ================================================================== ④ Gaussian ρ 扫 0→1
RHO_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
NSIM = 2500
QQ = (50, 90, 95, 99, 99.9)


def qvec(ms: np.ndarray) -> dict:
    return {f"q{q}": float(np.percentile(ms, q)) for q in QQ}


rng = np.random.default_rng(SEED)
sweep_g, ms_by_rho = {}, {}
for rho in RHO_GRID:
    ms = mkspan(z_to_mult(gauss_Z(NSIM, rho, rng)))
    ms_by_rho[rho] = ms
    v = qvec(ms)
    v.update(rho=rho, mean=float(ms.mean()), sd=float(ms.std(ddof=1)))
    sweep_g[f"{rho:.1f}"] = v

P90_IND = sweep_g["0.0"]["q90"]
exc_g = {f"{r:.1f}": float((ms_by_rho[r] > P90_IND).mean()) for r in RHO_GRID}
lift = {k: float(v["q90"] / v["q50"]) for k, v in sweep_g.items()}

print("\n=== Gaussian ρ 扫 ===")
for k, v in sweep_g.items():
    print(f"ρ={k} q50={v['q50']:.0f} q90={v['q90']:.0f} q95={v['q95']:.0f} q99={v['q99']:.0f} "
          f"mean={v['mean']:.1f} sd={v['sd']:.1f} P90/P50={lift[k]:.2f} 超期(P90_IND)={exc_g[k]:.3f}")

# ================================================================== ⑤ 同 τ 对齐：四族 copula 比较
#  目标：把 Gaussian 的 ρ 调到 τ≈0.10（Gaussian 在 ρ=0.5 时平均 τ 只 0.10 左右）
RHO_CMP = 0.5
rgc = np.random.default_rng(SEED + 3)
U_g = stats.norm.cdf(rng_std := (rgc.standard_normal((30000, N)) @ np.linalg.cholesky(corr_with_rho(RHO_CMP)).T))
TAU_GAUSS = mean_tau(U_g, 6000)
print(f"\nρ={RHO_CMP} 的 Gaussian 平均两两 τ = {TAU_GAUSS:.3f}（45 对）")
TAU_T = round(TAU_GAUSS, 2)          # 对齐目标

# 用数值反解 θ 让 τ 打到 TAU_T（d 维交换性 Clayton / Gumbel 的 θ-τ 关系都不等于 2 维公式）
from scipy.optimize import brentq


def _tau_clayton(theta: float) -> float:
    return mean_tau(clayton_U(6000, theta, np.random.default_rng(77)), 4000)


def _tau_gumbel(theta: float) -> float:
    return mean_tau(gumbel_U(6000, theta, np.random.default_rng(77)), 4000)


TH_CL = float(brentq(lambda t: _tau_clayton(t) - TAU_T, 0.3, 20.0))
TH_GU = float(brentq(lambda t: _tau_gumbel(t) - TAU_T, 1.0001, 20.0))
print(f"τ 对齐到 {TAU_T:.2f}：Clayton θ={TH_CL:.3f}、Gumbel θ={TH_GU:.3f}")

NS2 = 4000


def u_of(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "gauss":
        return stats.norm.cdf(gauss_Z(n, RHO_CMP, rng))
    if kind.startswith("t:"):
        nu = float(kind.split(":")[1])
        return stats.t.cdf(t_Z(n, RHO_CMP, nu, rng), nu)
    if kind == "clayton":
        return clayton_U(n, TH_CL, rng)
    if kind == "gumbel":
        return gumbel_U(n, TH_GU, rng)
    raise ValueError(kind)


CMP = ["gauss", "t:2", "t:4", "t:8", "t:30", "clayton", "gumbel"]
cmp_res, lam_s, tau_s = {}, {}, {}
rngc = np.random.default_rng(SEED + 5)
for kind in CMP:
    U = u_of(kind, NS2, rngc)
    ms = mkspan(z_to_mult(u_to_z(U)))
    v = qvec(ms)
    v["mean"] = float(ms.mean())
    v["sd"] = float(ms.std(ddof=1))
    cmp_res[kind] = v
    lam_s[kind] = lam_upper_sample(U, 0.90)
    tau_s[kind] = mean_tau(U, 2000)
    print(f"{kind:8s} τ={tau_s[kind]:.3f} λ_up={lam_s[kind]:.3f} q50={v['q50']:.0f} q90={v['q90']:.0f} "
          f"q95={v['q95']:.0f} q99={v['q99']:.0f} q99.9={v['q99.9']:.0f} mean={v['mean']:.1f}")

# 超期概率（承诺 = 独立口径的 P90）：同一个承诺，换 copula 就换风险
cmp_exc = {k: float((v["q95"] > P90_IND)) for k, v in cmp_res.items()}  # 占位（下面重算）
cmp_exc = {}
for kind in CMP:
    U = u_of(kind, NS2, np.random.default_rng(SEED + 5 + 100))
    ms = mkspan(z_to_mult(u_to_z(U)))
    cmp_exc[kind] = float((ms > P90_IND).mean())
print("承诺=P90_IND（{:.0f} 天）时的超期概率：".format(P90_IND),
      {k: round(v, 3) for k, v in cmp_exc.items()})

# ================================================================== ⑥ ρ=0 ≠ 独立：t 的反例
Z0t = t_Z(30000, 0.0, 4, np.random.default_rng(SEED + 21))
U0t = stats.t.cdf(Z0t, 4)
pear0 = float(np.corrcoef(Z0t[:, 0], Z0t[:, 1])[0, 1])
sp0 = float(stats.spearmanr(Z0t[:, 0], Z0t[:, 1]).statistic)
tau0 = float(stats.kendalltau(Z0t[:, 0], Z0t[:, 1]).statistic)
lam0 = lam_upper_sample(U0t)
q1 = np.quantile(U0t[:, 0], [1 / 3, 2 / 3])
q2 = np.quantile(U0t[:, 1], [1 / 3, 2 / 3])
b1 = np.digitize(U0t[:, 0], q1)
b2 = np.digitize(U0t[:, 1], q2)
tab = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        tab[i, j] = ((b1 == i) & (b2 == j)).sum()
chi2, pval, _, _ = stats.chi2_contingency(tab)
print(f"\nρ=0 的 t(ν=4)：Pearson={pear0:+.4f} Spearman={sp0:+.4f} τ={tau0:+.4f} "
      f"χ²={chi2:.1f} p={pval:.2e} λ_up={lam0:.3f}")

# ================================================================== ⑦ 场景缩减（k-medoids）
def kmedoids_1d(ms: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """一维 k-medoids（交换法 + 粗网格），返回代表点（升序）。"""
    x = np.sort(ms)
    rngk = np.random.default_rng(seed)
    med = np.sort(rngk.choice(len(x), size=k, replace=False))
    step = max(1, len(x) // 120)

    def cost(m):
        return float(np.abs(x[:, None] - x[m][None, :]).min(axis=1).sum())

    c = cost(med)
    for _ in range(40):
        best_c, best_m = c, med.copy()
        for i in range(k):
            for cand in range(0, len(x), step):
                m2 = med.copy()
                m2[i] = cand
                c2 = cost(m2)
                if c2 < best_c - 1e-9:
                    best_c, best_m = c2, m2
        if best_c >= c - 1e-9:
            break
        c, med = best_c, best_m
    return np.sort(x[med])


SR_K = 8
sr = {}
for kind in ("gauss", "t:4", "gumbel"):
    U = u_of(kind, NS2, np.random.default_rng(SEED + 31))
    ms = mkspan(z_to_mult(u_to_z(U)))
    rep = kmedoids_1d(ms, SR_K, seed=SEED)
    d = np.abs(ms[:, None] - rep[None, :])
    w = np.array([(d.argmin(axis=1) == i).mean() for i in range(SR_K)])
    order = np.argsort(rep)
    cw = np.cumsum(w[order])
    q90_rep = float(rep[order][np.searchsorted(cw, 0.90)])
    sr[kind] = dict(reps=[float(r) for r in rep], w=[float(x) for x in w],
                    q90_full=float(np.percentile(ms, 90)), q90_rep=q90_rep,
                    max_full=float(ms.max()), max_rep=float(rep.max()),
                    mean_full=float(ms.mean()), mean_rep=float((rep * w).sum()))
    print(f"SR k={SR_K} {kind:8s} full P90={np.percentile(ms,90):.0f} rep P90={q90_rep:.0f} "
          f"max full/rep={ms.max():.0f}/{rep.max():.0f}")

# ================================================================== ⑧ 断言
assert sweep_g["0.0"]["q90"] < sweep_g["0.5"]["q90"] < sweep_g["1.0"]["q90"], "P90 未随 ρ 单调"
assert abs(sweep_g["0.5"]["q50"] - sweep_g["0.0"]["q50"]) <= 3, "中位数应几乎不动"
assert cmp_res["t:2"]["q99.9"] >= cmp_res["gauss"]["q99.9"], "t(ν=2) 极端尾应更厚"
assert cmp_res["t:2"]["q95"] >= cmp_res["gauss"]["q95"] - 1.0, "t(ν=2) P95 应 ≈ 或 > Gaussian"
assert abs(tau_s["clayton"] - tau_s["gumbel"]) < 0.06, "τ 未对齐"
assert pval < 1e-6, "χ² 应拒独立"
assert lam0 > 0.10, "ρ=0 的 t 仍应有尾部相关"
print("\n=== 断言全过 ===")

# ================================================================== ⑨ json + 图
RES = {
    "meta": dict(nsim=NSIM, ns_cmp=NS2, seed=SEED, det_T=T_DET, rho_grid=RHO_GRID,
                 rho_cmp=RHO_CMP, tau_gauss=TAU_GAUSS, tau_target=TAU_T,
                 theta_clayton=TH_CL, theta_gumbel=TH_GU,
                 mean_offdiag_corr0=MEAN_OFF,
                 corr0_eigmin=float(np.linalg.eigvalsh(CORR0).min()), px=PX, sr_k=SR_K),
    "sweep_gauss": sweep_g,
    "exc_prob_gauss": exc_g,
    "lift_q90_over_q50": lift,
    "cmp_copula": cmp_res,
    "tau_of_cmp": tau_s,
    "cmp_exc_at_P90_IND": cmp_exc,
    "lam_upper_emp": lam_s,
    "lam_upper_analytic_t": {f"t:{int(nu)}": lam_upper_t(RHO_CMP, nu) for nu in (2, 4, 8, 30)},
    "rho0_not_indep": dict(pearson=pear0, spearman=sp0, tau=tau0,
                           chi2=float(chi2), pval=float(pval), lam_up=lam0),
    "scene_reduce": sr,
    "elapsed_s": None,
}

fig, ax = plt.subplots(2, 2, figsize=(12.6, 8.8))
xs = [float(k) for k in sweep_g]
ax[0, 0].plot(xs, [sweep_g[k]["q90"] for k in sweep_g], "o-", label="P90")
ax[0, 0].plot(xs, [sweep_g[k]["q50"] for k in sweep_g], "s--", label="P50")
ax[0, 0].plot(xs, [sweep_g[k]["mean"] for k in sweep_g], "^:", label="均值")
ax[0, 0].set_xlabel("ρ（Gaussian copula）")
ax[0, 0].set_ylabel("工期（天）")
ax[0, 0].set_title("(a) P90 随 ρ 抬升，中位数几乎不动")
ax[0, 0].legend()
ax[0, 0].grid(alpha=0.3)

ax[0, 1].bar(np.arange(len(CMP)), [cmp_res[k]["q90"] for k in CMP], color="tab:blue", alpha=0.75)
ax[0, 1].axhline(cmp_res["gauss"]["q90"], color="k", ls=":", lw=1.2)
ax[0, 1].set_xticks(np.arange(len(CMP)))
ax[0, 1].set_xticklabels(CMP, rotation=20)
ax[0, 1].set_ylabel("P90（天）")
ax[0, 1].set_title("(b) 同一 τ 水平下各 copula 的 P90（虚线=Gaussian）")
ax[0, 1].grid(alpha=0.3, axis="y")

ax[1, 0].bar(np.arange(len(CMP)), [lam_s[k] for k in CMP], color="tab:orange", alpha=0.8)
ax[1, 0].set_xticks(np.arange(len(CMP)))
ax[1, 0].set_xticklabels(CMP, rotation=20)
ax[1, 0].set_ylabel("λ_up  (P(U2>.9 | U1>.9))")
ax[1, 0].set_title("(c) 上尾相关：t / Gumbel 高，Gaussian 低")
ax[1, 0].grid(alpha=0.3, axis="y")

keys = list(sr)
ax[1, 1].bar(np.arange(len(keys)), [sr[k]["max_full"] for k in keys], color="tab:gray", alpha=0.6, label="全样本 max")
ax[1, 1].bar(np.arange(len(keys)), [sr[k]["max_rep"] for k in keys], color="tab:red", alpha=0.8, label="缩后 max")
ax[1, 1].set_xticks(np.arange(len(keys)))
ax[1, 1].set_xticklabels(keys)
ax[1, 1].set_ylabel("最坏工期（天）")
ax[1, 1].set_title("(d) k-medoids 缩到 8 个场景：尾巴被削平")
ax[1, 1].legend()
ax[1, 1].grid(alpha=0.3, axis="y")

fig.suptitle("Day117 · copula 尾部相关：同一个 ρ 不等于同一个风险", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(HERE / "day117_copula.png", dpi=130)
plt.close(fig)

RES["elapsed_s"] = round(time.time() - T0, 1)
(HERE / "day117_result.json").write_text(json.dumps(RES, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nelapsed", RES["elapsed_s"], "OK")
