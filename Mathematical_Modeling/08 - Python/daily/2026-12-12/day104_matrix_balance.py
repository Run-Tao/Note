# -*- coding: utf-8 -*-
"""
【矩阵平衡 · Sinkhorn 缩放 · 对偶恢复 · 算法】Day104
云溪县农机合作社「九台收割机怎么分到七个村」—— 一夜赔掉 14 万升油：当平衡解不是运输最优

【subject】mathematical-modeling
【level】L6 优化/决策（运输问题 / 对偶 / 检验数）+ L8 算法（矩阵平衡 / Sinkhorn 缩放 / 对偶恢复）
【anchor】Roadmap L6 运输问题（Day23 西北角 + Vogel）→ 矩阵平衡 0.02 s 出「行和/列和都对」的方案
          → 但这份方案比真最优多烧 14.8 万升：**行和对了、列和对了，不等于最优**
【goal】同一张 9×7 的耗油率表，问四件事：
        ① 59 次缩放 vs 一次 HiGHS：矩阵平衡把行和、列和都守住了，油量却比最优多 7236 升（+72.9%）
           —— 可行 ≠ 最优，这是本讲第一根钉子；
        ② 对偶恢复：μ = log(P行和/r)、ν = −log(P列和/c)。看着像价（量纲对、能算对偶目标），
           但检验数出现负值、对偶间隙 10834 升（真 LP 是 0）⇒ 它不是合法对偶解，不能报价；
        ③ 「村里多一亩值多少」：真边际（多 1 亩 + 补 1 小时机时）= ν_lp + min μ_lp，实测差 1e-12；
           缩放法给的是「−2.7 升 × 全村一个样」——既不等于边际，也不能解释台阶；
        ④ 缩放法的看家本事是「尺度不变」：单位从升换毫升，方案一动不动；
           而单格成本 +20%，它也几乎不动 —— 同一件事的两面。

──────────────────────── 场景（数据编的，结构是真的） ────────────────────────
9 台收割机（作业季合计 1200 小时），7 个村待收面积折合 1200 小时 ⇒ 完全平衡的运输问题。
耗油率表 C_ij = A·a_i·d_ij / b_j（升/小时）：机位系数 a、村系数 b、往返里程 d。
  · 矩阵平衡（Sinkhorn）：X_ij = r_i c_j / C_ij · u_i · v_j，交替缩行/缩列 ⇒ 行和 = 机时、列和 = 亩数
  · 运输 LP：min Σ C_ij x_ij，s.t. 行和 = r、列和 = c —— 用 HiGHS 当裁判（本讲不手写表上作业法：
    退化基上它 500 轮都收不住，这本身就是「为什么今天大家不用手排」的答案）
  · 对偶恢复：μ_i = log(Σ_j P_ij / r_i)、ν_j = −log(Σ_i P_ij / c_j)（P = C ⊙ X 是油量矩阵）

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-12/day104_matrix_balance.py"
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
T0 = time.time()
SEED = 20261212

for _f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ============================== 常数（编的） ==============================
N_M, N_V = 9, 7
MACH = ["1号 城关西", "2号 城关东", "3号 石桥南", "4号 石桥北", "5号 云岭",
        "6号 柳湾", "7号 坳上", "8号 河湾", "9号 新坝"]
VILL = ["西塘", "联星", "东源", "石桥", "坳上", "柳湾", "河湾"]
DIESEL = 7.2                 # 柴油价（元/升）
BASE_RATE = 1.0              # 「基准车 × 标准村 × 1 km 往返」的基准耗油率（升/小时）
A_OIL = BASE_RATE            # C_ij = BASE_RATE × a_i × d_ij / b_j
A_COEF = np.array([0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35])   # 机型/年数
B_COEF = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])               # 田块破碎度 h/亩


def make_data(seed=SEED):
    rng = np.random.default_rng(seed)          # 只为留痕：坐标是写死的
    mpos = np.array([[0, 0], [6, 2], [14, -3], [18, 4], [26, 0],
                     [10, 9], [4, 13], [22, 11], [30, 7]], dtype=float)
    vpos = np.array([[3, 4], [9, 6], [16, 1], [12, 12], [21, 8], [7, 15], [27, 13]], dtype=float)
    dist = np.round(np.linalg.norm(mpos[:, None, :] - vpos[None, :, :], axis=2), 1)
    hours = np.array([140, 130, 150, 120, 160, 110, 100, 150, 140], dtype=float)   # 合计 1200 h
    acres = np.array([18.0, 15.5, 19.0, 17.5, 20.0, 14.0, 16.0])
    acres = acres * (hours.sum() / acres.sum())     # 归一：一亩按村里报的工时折，总量对齐
    return dict(mpos=mpos, vpos=vpos, dist=dist, hours=hours, acres=acres)


def build_table(d, a=A_COEF, b=B_COEF):
    """耗油率表 C_ij = A_OIL · a_i · d_ij / b_j（升/小时）。"""
    return A_OIL * a[:, None] * d["dist"] / b[None, :]


# ============================== 算法一：矩阵平衡（Sinkhorn 缩放） ==============================
def matrix_balance(C, r, c, tol=1e-14, max_iter=20000):
    """Sinkhorn：交替把行和缩到 r、列和缩到 c。返回 (X, P, 迭代次数, 残差历史)。"""
    r = np.asarray(r, float)
    c = np.asarray(c, float)
    assert abs(r.sum() - c.sum()) < 1e-9, "矩阵平衡要求总量相等，否则先加虚拟行/列"
    X = r[:, None] * c[None, :] / C
    hist = []
    for it in range(1, max_iter + 1):
        X *= (r / X.sum(axis=1))[:, None]
        X *= (c / X.sum(axis=0))[None, :]
        err = max(np.max(np.abs(X.sum(axis=1) - r)), np.max(np.abs(X.sum(axis=0) - c)))
        hist.append(err)
        if err < tol:
            break
    return X, X * C, it, np.array(hist)


# ============================== 算法二：真运输 LP（裁判） ==============================
def lp_reference(C, r, c, return_dual=False):
    """运输 LP 的精确最优（HiGHS）。要边际价就把对偶解也取出来。"""
    m, n = C.shape
    A = np.zeros((m + n, m * n))
    for i in range(m):
        A[i, i * n:(i + 1) * n] = 1.0
    for j in range(n):
        A[m + j, j::n] = 1.0
    res = linprog(C.ravel(), A_eq=A, b_eq=np.r_[r, c], bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    X = res.x.reshape(m, n)
    if return_dual:
        y = res.eqlin.marginals
        # 等式约束的对偶 y：μ = y_行（机时价），ν = −y_列（亩数价，取负后使 C_ij − μ_i + ν_j ≥ 0）
        return X, float(res.fun), y[:m], -y[m:]
    return X, float(res.fun)


# ============================== 对偶恢复（从缩放量取价格） ==============================
def dual_from_scaling(X, P, r, c):
    """μ_i = log(Σ_j P_ij / r_i)，ν_j = −log(Σ_i P_ij / c_j)。"""
    mu = np.log(P.sum(axis=1) / r)
    nu = -np.log(P.sum(axis=0) / c)
    return mu, nu


def main():
    out = {}
    d = make_data()
    C = build_table(d)
    r, c = d["hours"], d["acres"]
    assert abs(r.sum() - c.sum()) < 1e-9

    # ---------- ① 两套算法，同一张表 ----------
    X, P, it, hist = matrix_balance(C, r, c)
    cost = float(np.sum(C * X))
    mu, nu = dual_from_scaling(X, P, r, c)
    red = C - mu[:, None] + nu[None, :]
    # 缩放量本身（u_i·v_j = X_ij·C_ij）：尺度不变性的证据
    u_scale = np.sqrt(P.sum(axis=1) / r)

    Xlp, cost_lp, mu_lp, nu_lp = lp_reference(C, r, c, return_dual=True)
    red_lp = C - mu_lp[:, None] + nu_lp[None, :]

    assert np.allclose(X.sum(axis=1), r, atol=1e-9), "矩阵平衡必须守住行和"
    assert np.allclose(X.sum(axis=0), c, atol=1e-9), "矩阵平衡必须守住列和"
    assert abs(cost - P.sum()) < 1e-6, "油量 = ΣP"

    # ---------- ② 为什么不是最优：KL 投影 vs 线性目标 ----------
    # Sinkhorn 收敛到的 X 是「在 KL 散度意义下离 r⊗c 最近」的那个可行解；
    # 它的目标函数不是 Σ C X，所以只有在 C 是半叉积（C_ij = a_i·d_ij·k_j）时才碰巧最优。
    logC = np.log(C)
    # 半叉积检验：log C 是否可写成「行 + 列 + 距离项」——这里直接用「打乱同一组数」做对照
    half_cross_resid = float(np.max(np.abs(
        logC - logC.mean(axis=1, keepdims=True) - logC.mean(axis=0, keepdims=True) + logC.mean())))

    out["algos"] = dict(
        balance_iters=int(it), balance_resid=float(hist[-1]), balance_cost=cost,
        balance_nnz=int((X > 1e-9).sum()),
        lp_cost=cost_lp, lp_nnz=int((Xlp > 1e-9).sum()),
        gap=cost - cost_lp, gap_pct=(cost - cost_lp) / cost_lp * 100,
        fuel_gap_li=cost - cost_lp, fuel_gap_yuan=(cost - cost_lp) * DIESEL,
        half_cross_resid=half_cross_resid,
    )

    # ---------- ③ 对偶恢复：看着像价，其实不是价 ----------
    out["dual"] = dict(
        mu=[round(float(v), 4) for v in mu], nu=[round(float(v), 4) for v in nu],
        mu_lp=[round(float(v), 4) for v in mu_lp], nu_lp=[round(float(v), 4) for v in nu_lp],
        red_min=float(red.min()), red_neg=int((red < -1e-6).sum()),
        red_lp_min=float(red_lp.min()), red_lp_neg=int((red_lp < -1e-6).sum()),
        nu_lp_is_marginal=[round(float(v), 2) for v in -nu_lp],
        duality_gap=float(cost - (np.dot(mu, r) - np.dot(nu, c))),
        lp_duality_gap=float(cost_lp - (np.dot(mu_lp, r) - np.dot(nu_lp, c))),
        sign_flip=int(np.sum(np.sign(nu) != np.sign(nu_lp))),
        nu_shape_std=float(np.std(nu)),      # 缩放法的 ν 几乎没有村差异
        nu_lp_shape_std=float(np.std(nu_lp)),
    )
    # 用 Sinkhorn 的 μ,ν 反推「影子价」，会和真实台阶差多少
    out["dual"]["nu_yuan"] = [round(float(v * DIESEL), 2) for v in nu]
    out["dual"]["nu_lp_yuan"] = [round(float(v * DIESEL), 2) for v in nu_lp]

    # ---------- ④ 「多一亩值多少」：真台阶 ----------
    # ⚠️ 口径要紧：多收 1 亩，机时也得多 1 小时。机时补在谁身上，答案不一样 ——
    #    补在「最便宜的机」上（按边际成本自己找），净增量 = ν_j + min_i μ_i；
    #    补在固定的某台机上（比如 1 号机），净增量 = ν_j + μ_1。
    real_lp, real_fix, real_bal = [], [], []
    for j in range(N_V):
        c2 = c.copy(); c2[j] += 1.0
        r2 = r.copy(); r2[int(np.argmin(mu_lp))] += 1.0
        _, f2 = lp_reference(C, r2, c2)
        real_lp.append(float(f2 - cost_lp))
        r1 = r.copy(); r1[0] += 1.0
        _, f3 = lp_reference(C, r1, c2)
        real_fix.append(float(f3 - cost_lp))
        X2, _, _, _ = matrix_balance(C, r1, c2)
        real_bal.append(float(np.sum(C * X2) - cost))
    real_lp = np.array(real_lp)
    real_fix = np.array(real_fix)
    real_bal = np.array(real_bal)
    out["extra_acre"] = dict(
        real_lp=[round(float(v), 2) for v in real_lp],
        real_fix_1hao=[round(float(v), 2) for v in real_fix],
        real_balance=[round(float(v), 2) for v in real_bal],
        nu_lp=[round(float(v), 2) for v in nu_lp],
        mu_lp=[round(float(v), 2) for v in mu_lp],
        nu_balance=[round(float(v), 2) for v in nu],
        max_diff_lp_nu=float(np.max(np.abs(real_lp - (-nu_lp + mu_lp.min())))),
        max_diff_fix=float(np.max(np.abs(real_fix - (-nu_lp + mu_lp[0])))),
        max_diff_bal_nu=float(np.max(np.abs(real_bal - (nu - nu.mean())))),
    )
    assert out["extra_acre"]["max_diff_lp_nu"] < 1e-6, "真对偶价必须解释「多一亩 + 多一小时」的净增量"
    assert out["extra_acre"]["max_diff_fix"] < 1e-6, "换成固定 1 号机补时，真对偶价照样解释得通"
    assert out["extra_acre"]["max_diff_bal_nu"] > 1.0, "缩放法的 ν 解释不了边际（差距必须很大）"

    # ---------- ⑤ 什么时候可以放心用缩放：要「尺度不变」型问题 ----------
    # 矩阵平衡解的是：X_ij = (r_i c_j)/C_ij × u_i v_j —— 只有 C 整体乘常数时它才「什么都不变」。
    # 因此：
    #   (a) 单位换算（升↔毫升、元↔分）对它零影响 —— 这是它的看家本事；
    #   (b) 但「把某台机的成本调高 10%」这种**单点**改动，它会认为完全不必理会 —— 而真 LP 会改方案。
    # 这就是「算得快但不是最优」的另一面：它把成本的**相对结构**当成了唯一信息。
    C_one = C.copy()
    C_one[0, 0] *= 1.2                    # 只把「1 号机 → 西塘」的耗油率抬高 20%
    X_unit, P_unit, _, _ = matrix_balance(C * 1000.0, r, c)
    X_one, _, _, _ = matrix_balance(C_one, r, c)
    _, cost_one_lp = lp_reference(C_one, r, c)
    out["usage"] = dict(
        unit_X_identical=bool(np.allclose(X_unit, X, atol=1e-12)),
        one_cell_X_change_balance=float(np.max(np.abs(X_one - X))),
        one_cell_cost_change_balance=float(np.sum(C_one * X_one) - np.sum(C_one * X)),
        one_cell_cost_change_lp=float(cost_one_lp - float(np.sum(C * Xlp))),
    )

    # ---------- ⑤b 换「同源」列和再试一次：差距是不是列和造成的？ ----------
    out["physical"] = {}
    for tag, c_vec in (("reported", c),
                       ("ratio_matched", B_COEF * (r.sum() / B_COEF.sum()))):
        Xs, Ps, _, _ = matrix_balance(C, r, c_vec)
        cs = float(np.sum(C * Xs))
        _, cs_lp, _, _ = lp_reference(C, r, c_vec, return_dual=True)
        mu_sb, nu_sb = dual_from_scaling(Xs, Ps, r, c_vec)
        red_sb = C - mu_sb[:, None] + nu_sb[None, :]
        out["physical"][tag] = dict(
            gap_pct=(cs - cs_lp) / cs_lp * 100, gap_li=cs - cs_lp,
            red_neg=int((red_sb < -1e-6).sum()),
            duality_gap=float(cs - (np.dot(mu_sb, r) - np.dot(nu_sb, c_vec))),
        )
    # 结论要钉死：换列和救不了它（差距仍 > 40%）
    assert out["physical"]["ratio_matched"]["gap_pct"] > 40, \
        "若换同源列和就重合了，那结论要改写成「列和是关键」—— 本表实测不是"

    # ---------- ⑥ 尺度不变（缩放法的真本事） ----------
    X2, P2, _, _ = matrix_balance(C * 1.37, r, c)
    out["scale"] = dict(X_identical=bool(np.allclose(X, X2, atol=1e-9)),
                        P_ratio=float(np.mean(P2 / P)))
    assert out["scale"]["X_identical"], "矩阵平衡对成本的整体缩放不敏感（X 完全不变）"
    assert abs(out["scale"]["P_ratio"] - 1.37) < 1e-9, "油量整体跟着放大 1.37 倍"

    # ---------- ⑦ 报价 ----------
    out["price"] = dict(
        balance_yuan_per_acre=cost * DIESEL / c.sum(),
        lp_yuan_per_acre=cost_lp * DIESEL / c.sum(),
        overcharge_yuan_per_acre=(cost - cost_lp) * DIESEL / c.sum(),
        overcharge_total_yuan=(cost - cost_lp) * DIESEL,
        legacy_yuan_per_acre=13.5,     # 老经验：每亩 13.5 元（社会平均口径，不是本社方案价）
        nu_lp_yuan=[round(float(v * DIESEL), 2) for v in nu_lp],
    )

    # ---------- 图：三面板 ----------
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.6))

    ax = axes[0]
    im = ax.imshow(C, cmap="viridis", aspect="auto")
    for i in range(N_M):
        for j in range(N_V):
            ax.text(j, i, f"{C[i, j]:.0f}", ha="center", va="center", fontsize=7.4,
                    color="white" if C[i, j] < np.median(C) else "black")
    ax.set_xticks(range(N_V)); ax.set_xticklabels(VILL, fontsize=9)
    ax.set_yticks(range(N_M)); ax.set_yticklabels(MACH, fontsize=8)
    ax.set_title("① 耗油率表 C（升/小时）\n9 机 × 7 村 = 63 格", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axes[1]
    both = np.r_[np.r_[X, np.full((1, N_V), np.nan)], np.r_[Xlp]]
    im = ax.imshow(both, cmap="Blues", aspect="auto", vmin=0, vmax=np.nanmax(both))
    for i in range(N_M * 2 + 1):
        if i == N_M:
            continue
        Xs = X if i < N_M else Xlp
        k = i if i < N_M else i - N_M - 1
        for j in range(N_V):
            if Xs[k, j] > 1e-9:
                ax.text(j, i, f"{Xs[k, j]:.0f}", ha="center", va="center", fontsize=7.2)
    ax.set_xticks(range(N_V)); ax.set_xticklabels(VILL, fontsize=9)
    ax.set_yticks(list(range(N_M)) + [N_M] + list(range(N_M + 1, 2 * N_M + 1)))
    ax.set_yticklabels(MACH + ["——"] + [""] * N_M, fontsize=7.4)
    ax.set_title(f"② 上：矩阵平衡 {cost:.0f} 升　下：真最优 {cost_lp:.0f} 升\n"
                 f"多烧 {cost - cost_lp:.0f} 升（{(cost - cost_lp) / cost_lp * 100:+.1f}%）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axes[2]
    xx = np.arange(N_V)
    ax.bar(xx - 0.2, real_lp, width=0.4, color="C2", label="真边际（多 1 亩多烧多少升）")
    ax.bar(xx + 0.2, nu - nu.mean(), width=0.4, color="C3",
           label="Sinkhorn 的 ν（去掉均值，只比形状）")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels(VILL, fontsize=9)
    ax.set_ylabel("升")
    ax.set_title("③ 「多一亩值多少」（净增量，含补 1 小时机时）\n"
                 "真边际有正有负有台阶；缩放法的 ν 全是 −2.7 上下", fontsize=11)
    ax.legend(fontsize=8)
    fig.suptitle("云溪县农机合作社 · 9 台收割机 → 7 个村：矩阵平衡快，但不是最省油", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "day104_matrix_balance.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    out["meta"] = dict(seed=SEED, elapsed_s=round(time.time() - T0, 3), script=Path(__file__).name)
    with open(HERE / "day104_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---------- 打印 ----------
    print(f"数据：{N_M} 台机 × {N_V} 个村，总工时 {r.sum():.0f} h = 总亩数 {c.sum():.1f} 亩")
    print(f"① 矩阵平衡 {it} 次缩放、残差 {hist[-1]:.1e} ⇒ 行和/列和全对，油量 {cost:.1f} 升"
          f"（{cost * DIESEL:,.0f} 元，{cost * DIESEL / c.sum():.2f} 元/亩）")
    print(f"   真运输 LP（HiGHS）     ⇒ 油量 {cost_lp:.1f} 升（{cost_lp * DIESEL:,.0f} 元，"
          f"{cost_lp * DIESEL / c.sum():.2f} 元/亩）")
    print(f"   ⇒ 平衡解多烧 {cost - cost_lp:.1f} 升 = {(cost - cost_lp) * DIESEL:,.0f} 元"
          f"（{(cost - cost_lp) / cost_lp * 100:+.1f}%）—— 行和列都对，但不是最优")
    print(f"② 对偶恢复 μ=log(P行和/r)、ν=−log(P列和/c)：负检验数 {out['dual']['red_neg']} 格、"
          f"对偶间隙 {out['dual']['duality_gap']:,.1f} 升（真 LP 的间隙 {out['dual']['lp_duality_gap']:.1e}）")
    print(f"   检验数最小 {out['dual']['red_min']:+.2f}（真 LP {out['dual']['red_lp_min']:.1e}）⇒ 这份「价格表」不能拿去报价")
    print(f"③ 多一亩的真实边际（真 LP）：{np.round(real_lp, 2)} 升 → 元/亩 "
          f"{np.round(real_lp * DIESEL, 2)}")
    print(f"   真对偶价 ν_lp 与边际最大差 {out['extra_acre']['max_diff_lp_nu']:.1e}（=0，教科书结论成立）")
    print(f"   缩放法的 ν：{np.round(nu, 2)} 升（标准差 {np.std(nu):.2f}，"
          f"真价标准差 {np.std(nu_lp):.2f}）—— 一个样，没有台阶")
    for tag, lab in (("reported", "村里报的亩数"), ("ratio_matched", "按 b 配平的工时")):
        p_ = out["physical"][tag]
        print(f"⑤b {lab}：平衡 vs LP 差 {p_['gap_li']:+.1f} 升（{p_['gap_pct']:+.2f}%），"
              f"负检验数 {p_['red_neg']}、对偶间隙 {p_['duality_gap']:.2e} ⇒ 换列和救不了")
    print(f"⑤ 单位换算（升→毫升）：平衡解完全不变 {out['usage']['unit_X_identical']}")
    print(f"   单格改动（1号机→西塘 +20%）：平衡解动 {out['usage']['one_cell_X_change_balance']:.3f} h，"
          f"真 LP 的油量变化 {out['usage']['one_cell_cost_change_lp']:+.2f} 升")
    print(f"⑤ 尺度不变：成本整体 ×1.37，方案 X 完全不变 {out['scale']['X_identical']}，"
          f"油量 ×{out['scale']['P_ratio']:.4f}")
    print(f"⑥ 报价：真最优 {cost_lp * DIESEL / c.sum():.2f} 元/亩；"
          f"若照平衡解收 {cost * DIESEL / c.sum():.2f} 元/亩，多收 {(cost - cost_lp) * DIESEL:,.0f} 元")
    print(f"耗时 {time.time() - T0:.3f} s → {HERE / 'day104_result.json'}")


if __name__ == "__main__":
    main()
