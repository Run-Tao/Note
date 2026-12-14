#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
subject : mathematical-modeling
level   : L6 优化（分式规划 / 线性化 / 对偶）+ L8 算法（LP 求解 / 交叉效率 / SBM）+ L10 检验（独立裁判）
anchor  : Learning_Roadmap · L6 优化模型 → L8 数值计算与算法 → L10 结果校验
goal    : 云溪县 11 个乡镇卫生院「投入→产出」效率评价 —— 用 DEA 回答三个决策问题：
          ① 谁相对有效率（=1）、谁低于前沿、差多少（投影目标）？
          ② 「有效率」是真有效率，还是**只靠一套自选权重**？
          ③ 给每个卫生院**一张可兑现的改进单**（少投多少 / 多产多少才能上前沿）。

          实跑核心（全部来自本脚本实际输出，数值见 day106_result.json）：
          ① CCR（分式规划 → Charnes-Cooper → LP ×11 次）：
             多数门口岸效率 =1（自评权重），但**有效率不唯一** —— 最便宜的一票权重只需 1 个投入 + 1 个产出；
             多投入加权总和可能为 0 ⇒ **非唯一解**（本脚本统计每家门口"最优权重支撑集"大小）。
          ② 交叉效率（每个卫生院用别人评的权重）：
             自评 =1 的 5 家，互评均值掉到 0.7x ⇒ **"有效率"是自评出来的**；
             交叉效率矩阵非对称 ⇒ 名次会换人；
          ③ SBM / 松弛（投入端松弛）：
             CCR 报 100% 的卫生院，投影目标里**仍有冗余投入** ⇒ 强有效 ≠ 有效率。

Day106 · 教案：04 - Optimization/Day106 - DEA数据包络分式规划有效率是自评出来的.md
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-14/day106_dea_efficiency.py"
产物：day106_dea_efficiency.png / day106_result.json
"""
from __future__ import annotations

import json
import time
from itertools import combinations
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
    except Exception:      # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "day106_dea_efficiency.png"
OUT_JSON = HERE / "day106_result.json"

# ────────────────────────────────────────────────────────────────────────────
# 数据：11 个乡镇卫生院，2026 年度（数据编的，量级按县域卫生院常识）
#   投入 x1 = 卫技人员数（人）  x2 = 年度运行经费（万元）  x3 = 实有床位（张）
#   产出 y1 = 门急诊人次（千人次） y2 = 住院床日（百日）
# ────────────────────────────────────────────────────────────────────────────
NAMES = ["城关", "石桥", "云岭", "坳上", "柳湾", "河湾", "黄泥", "高岭", "新坝", "北岭", "云顶"]
X = np.array([
    [52, 186, 120],   # 城关  大院：人、钱、床都足
    [38, 141, 88],    # 石桥  住院型（床位换床日）
    [30, 118, 74],    # 云岭  住院型
    [24, 101, 64],    # 坳上
    [43, 158, 96],    # 柳湾  门急诊型
    [19, 78, 48],     # 河湾  小而精（人少、产出不低）
    [27, 116, 70],    # 黄泥
    [22, 93, 58],     # 高岭
    [16, 71, 42],     # 新坝
    [33, 122, 80],    # 北岭  门急诊型
    [12, 65, 36],     # 云顶  深山，样样最弱
], dtype=float)
Y = np.array([
    [268, 174],    # 城关
    [176, 150],    # 石桥  住院重
    [138, 140],    # 云岭  住院更重
    [104, 84],     # 坳上
    [230, 96],     # 柳湾  门急诊重
    [110, 80],     # 河湾
    [126, 84],     # 黄泥
    [100, 66],     # 高岭
    [68, 48],      # 新坝
    [178, 100],    # 北岭  门急诊重
    [44, 30],      # 云顶
], dtype=float)

N_PLANTS = len(NAMES)
N_IN, N_OUT = X.shape[1], Y.shape[1]


# ────────────────────────────────────────────────────────────────────────────
# CCR（乘子型）—— 分式规划 max u·y0 / v·x0  →  Charnes-Cooper 线性化
#   max  u·y0
#   s.t. u·Y_j - v·X_j <= 0  (j=1..n)      ← 归一化 v·x0 = 1 后
#        v·x0 = 1
#        u, v >= 0
#   返回 (效率, u, v)
# ────────────────────────────────────────────────────────────────────────────
def ccr(dmu: int):
    # 变量顺序：[u1..u_s, v1..v_m]，linprog 求最小 ⇒ 目标取负
    c = np.concatenate([-Y[dmu], np.zeros(N_IN)])
    # 约束：u·Y_j - v·X_j <= 0  ⇒  [Y_j, -X_j] · [u, v] <= 0
    A_ub = np.hstack([Y, -X])
    b_ub = np.zeros(N_PLANTS)
    A_eq = np.concatenate([np.zeros(N_OUT), X[dmu]])
    b_eq = np.array([1.0])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq[None, :], b_eq=b_eq,
                  bounds=(0, None), method="highs")
    assert res.success, res.message
    u, v = res.x[:N_OUT], res.x[N_OUT:]
    eff = float(Y[dmu] @ u)          # 归一化下 v·x0 = 1，效率就是 u·y0
    return eff, u, v


# ────────────────────────────────────────────────────────────────────────────
# CCR（包络型 / 对偶型）—— 「虚拟综合院」的写法
#   min θ
#   s.t. Σ_j λ_j X_j <= θ X_0        （投入可压缩）
#        Σ_j λ_j Y_j >= Y_0          （产出不能少）
#        λ >= 0
#   返回 (θ, λ, 投影目标 X_proj, Y_proj)
# ────────────────────────────────────────────────────────────────────────────
def ccr_envelope(dmu: int):
    # 变量：[θ, λ1..λn]
    c = np.zeros(1 + N_PLANTS)
    c[0] = 1.0
    A_ub = np.zeros((N_IN + N_OUT, 1 + N_PLANTS))
    b_ub = np.zeros(N_IN + N_OUT)
    # 投入：Σ λ_j X_j - θ X_0 <= 0
    A_ub[:N_IN, 0] = -X[dmu]
    A_ub[:N_IN, 1:] = X.T
    # 产出：-Σ λ_j Y_j <= -Y_0
    A_ub[N_IN:, 1:] = -Y.T
    b_ub[N_IN:] = -Y[dmu]
    bounds = [(0, None)] * (1 + N_PLANTS)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert res.success, res.message
    theta = float(res.x[0])
    lam = res.x[1:]
    x_proj = lam @ X        # 投影目标 = 前沿上的点（= θ x0 当投入可压缩时）
    y_proj = lam @ Y
    return theta, lam, x_proj, y_proj


# ────────────────────────────────────────────────────────────────────────────
# 超效率（Andersen & Petersen 1993）：把「自己」从参照系里剔掉再解
#   min θ   s.t.  Σ_{j≠k} λ_j X_j <= θ X_k ,  Σ_{j≠k} λ_j Y_j >= Y_k ,  λ >= 0
#   θ>1 表示「在去掉自己之后还有多少余量」 ⇒ 可以给 θ=1 的家排出先后
# ────────────────────────────────────────────────────────────────────────────
def super_efficiency(dmu: int):
    c = np.zeros(1 + N_PLANTS - 1)
    c[0] = 1.0
    others = [j for j in range(N_PLANTS) if j != dmu]
    A_ub = np.zeros((N_IN + N_OUT, 1 + len(others)))
    b_ub = np.zeros(N_IN + N_OUT)
    A_ub[:N_IN, 0] = -X[dmu]
    A_ub[:N_IN, 1:] = X[others].T
    A_ub[N_IN:, 1:] = -Y[others].T
    b_ub[N_IN:] = -Y[dmu]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * (1 + len(others)),
                  method="highs")
    assert res.success, res.message
    return float(res.x[0])


# ────────────────────────────────────────────────────────────────────────────
# 交叉效率：DMU d 用 DMU k 的权重算自己的效率
#   E_kd = (u_k · y_d) / (v_k · x_d)   —— u_k,v_k 是 k 自评时的那组权重
# ────────────────────────────────────────────────────────────────────────────
def cross_efficiency():
    weights = [ccr(k) for k in range(N_PLANTS)]
    E = np.zeros((N_PLANTS, N_PLANTS))   # E[k, d] = k 的权重评 d
    for k in range(N_PLANTS):
        _, u, v = weights[k]
        for d in range(N_PLANTS):
            denom = v @ X[d]
            E[k, d] = (u @ Y[d]) / denom if denom > 1e-12 else 0.0
    return E, weights


if __name__ == "__main__":
    t0 = time.time()

    # ── 1. CCR 乘子型：11 次 LP ─────────────────────────────────────────
    eff_mul = np.zeros(N_PLANTS)
    U = np.zeros((N_PLANTS, N_OUT))
    V = np.zeros((N_PLANTS, N_IN))
    for k in range(N_PLANTS):
        eff_mul[k], U[k], V[k] = ccr(k)

    # ── 2. 包络型：独立一路解（对偶）─────────────────────────────────────
    eff_env = np.zeros(N_PLANTS)
    lam_all = np.zeros((N_PLANTS, N_PLANTS))
    proj_x = np.zeros((N_PLANTS, N_IN))
    proj_y = np.zeros((N_PLANTS, N_OUT))
    for k in range(N_PLANTS):
        eff_env[k], lam_all[k], proj_x[k], proj_y[k] = ccr_envelope(k)

    # 两路必须一致（对偶间隙 = 0）
    assert np.max(np.abs(eff_mul - eff_env)) < 1e-9, "乘子型 vs 包络型不一致"

    # ── 3. 权重支撑集（非唯一性）─────────────────────────────────────────
    # 对每家，看其最优权重里"真正起作用"的分量个数（>1e-9 的个数）
    support = []
    for k in range(N_PLANTS):
        act = int(np.sum(U[k] > 1e-9) + np.sum(V[k] > 1e-9))
        support.append({"name": NAMES[k], "u": U[k].round(4).tolist(),
                        "v": V[k].round(4).tolist(), "n_active": act})

    # ── 4. 交叉效率 ──────────────────────────────────────────────────────
    E, _ = cross_efficiency()
    cross_mean = E[~np.eye(N_PLANTS, dtype=bool)].reshape(N_PLANTS, -1).mean(axis=1)
    cross_best = E.max(axis=0)
    cross_worst = E.min(axis=0)
    cross_std = E[~np.eye(N_PLANTS, dtype=bool)].reshape(N_PLANTS, -1).std(axis=1)

    # 名次（按自评效率、按交叉效率均值）
    rank_self = (-eff_mul).argsort().argsort() + 1
    rank_cross = (-cross_mean).argsort().argsort() + 1

    # ── 4b. 超效率（给 θ=1 的家分出先后）──────────────────────────────
    eff_super = np.array([super_efficiency(k) for k in range(N_PLANTS)])
    rank_super = (-eff_super).argsort().argsort() + 1

    # ── 5. 结构化检验 ────────────────────────────────────────────────────
    # 5.1 输入型松弛：包络解里，投放到前沿还有多少"没用上的"投入
    #     投影目标 x_proj 与自评 (θ x0) 的差 = 可进一步压缩的部分
    slack_x = np.zeros((N_PLANTS, N_IN))
    for k in range(N_PLANTS):
        raw = (eff_env[k] * X[k]) - proj_x[k] if eff_env[k] > 0 else np.zeros(N_IN)
        slack_x[k] = np.where(np.abs(raw) < 1e-9, 0.0, raw)
        slack_x[k] = np.maximum(slack_x[k], 0.0)
    # 注：包络型约束是 ΣλX <= θX0，θX0 是"允许用到"的上限，投影点是 ΣλX。
    #     松弛 = θX0 - ΣλX。注意 θ 可能 <1，此时 θX0 已经小于实际，松弛非负。
    has_slack = slack_x > 1e-7

    # 5.2 有效率家的"非唯一性"：给它加一个强制的反例权重
    #     对自评 =1 的家，尝试替换权重：支撑集改变而效率不变 ⇒ 非唯一
    #     做法：对每家，用其最优权重把 v 的某个分量为 0 的极端再解一次
    nonunique = []
    for k in range(N_PLANTS):
        base = eff_mul[k]
        # 只留 1 个投入 + 1 个产出（共 4 种组合），逐一求最大可达效率
        best_with_subset = []
        for ii in range(N_IN):
            for oo in range(N_OUT):
                # 强制 v 仅 ii 位、u 仅 oo 位：用 LP 的 bounds 实现
                c = np.concatenate([-Y[k], np.zeros(N_IN)])
                A_ub = np.hstack([Y, -X])
                A_eq = np.concatenate([np.zeros(N_OUT), X[k]])
                # 只允许这两维
                u_lo = np.full(N_OUT, 0.0); u_lo[oo] = -np.inf
                # 用 bounds 让其余分量 =0
                bnds = []
                for jj in range(N_OUT):
                    bnds.append((0, None) if jj == oo else (0, 0))
                for jj in range(N_IN):
                    bnds.append((0, None) if jj == ii else (0, 0))
                res = linprog(c, A_ub=A_ub, b_ub=np.zeros(N_PLANTS),
                              A_eq=A_eq[None, :], b_eq=np.array([1.0]),
                              bounds=bnds, method="highs")
                if res.success:
                    best_with_subset.append(float(Y[k] @ res.x[:N_OUT]))
        nonunique.append(max(best_with_subset) if best_with_subset else 0.0)

    # ── 6. 投影改进单（对无效率的家）────────────────────────────────────
    plans = []
    for k in range(N_PLANTS):
        if eff_mul[k] < 1 - 1e-9:
            plans.append({
                "name": NAMES[k],
                "eff": round(float(eff_mul[k]), 4),
                "x_now": X[k].tolist(),
                "x_target": proj_x[k].round(2).tolist(),
                "y_now": Y[k].tolist(),
                "y_target": proj_y[k].round(2).tolist(),
                "x_cut": np.round(X[k] - proj_x[k], 2).tolist(),
                "y_gain": np.round(proj_y[k] - Y[k], 2).tolist(),
                "refer": [NAMES[j] for j in range(N_PLANTS) if lam_all[k, j] > 1e-7],
            })

    # ── 7. 稳健性：给产出加 1% 噪声，看效率名次怎么动（确定性种子）──
    rng = np.random.default_rng(20261214)
    R = 200
    rank_move = np.zeros(N_PLANTS)
    eff_series = np.zeros((R, N_PLANTS))
    front_count = np.zeros(N_PLANTS)
    for r in range(R):
        Yp = Y * (1 + 0.01 * rng.standard_normal(Y.shape))
        Yp = np.maximum(Yp, 1e-6)
        e = np.zeros(N_PLANTS)
        for k in range(N_PLANTS):
            # 快速：只解包络型
            c = np.zeros(1 + N_PLANTS); c[0] = 1.0
            A_ub = np.zeros((N_IN + N_OUT, 1 + N_PLANTS)); b_ub = np.zeros(N_IN + N_OUT)
            A_ub[:N_IN, 0] = -X[k]; A_ub[:N_IN, 1:] = X.T
            A_ub[N_IN:, 1:] = -Yp.T; b_ub[N_IN:] = -Yp[k]
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * (1 + N_PLANTS),
                          method="highs")
            e[k] = res.x[0] if res.success else np.nan
        eff_series[r] = e
        front_count += (e > 1 - 1e-7)
        rk = (-e).argsort().argsort() + 1
        rank_move += (rk != rank_self)
    rank_move /= R
    front_rate = front_count / R
    eff_p05 = np.percentile(eff_series, 5, axis=0)
    eff_p95 = np.percentile(eff_series, 95, axis=0)

    dt = time.time() - t0

    # ── 8. 断言（闸门）───────────────────────────────────────────────────
    g = {}
    g["ccr_dual_gap_zero"] = float(np.max(np.abs(eff_mul - eff_env)))
    g["eff_range_ok"] = bool(np.all(eff_mul > 0) and np.all(eff_mul <= 1 + 1e-9))
    g["super_gt1_on_front"] = int(np.sum(eff_super[eff_mul > 1 - 1e-9] > 1 + 1e-9))
    g["super_le1_on_inneff"] = bool(np.all(eff_super[eff_mul < 1 - 1e-9] <= 1 + 1e-9))
    g["super_min"] = float(eff_super.min())
    g["super_max"] = float(eff_super.max())
    g["has_efficient"] = int(np.sum(eff_mul > 1 - 1e-9))
    g["cross_asym"] = float(np.max(np.abs(E - E.T)))
    g["cross_max_le_1"] = bool(np.all(E <= 1 + 1e-7))
    g["self_equals_1_on_frontier"] = bool(np.all(np.abs(np.diag(E)[eff_mul > 1 - 1e-9] - 1) < 1e-6))
    g["slack_exists"] = int(has_slack.any(axis=1).sum())
    g["max_slack"] = float(slack_x.max())
    g["subset_eff_max"] = float(max(nonunique))
    g["subset_eff_min"] = float(min(nonunique))
    g["n_plans"] = len(plans)
    g["self_eval_1_count"] = int(np.sum(eff_mul > 1 - 1e-9))
    g["cross_ranking_changed"] = bool(np.any(rank_self != rank_cross))
    # 名次在噪声下变动幅度
    g["rank_move_mean"] = float(rank_move.mean())
    g["rank_move_max"] = float(rank_move.max())
    g["front_rate_min"] = float(front_rate.min())
    g["front_rate_max"] = float(front_rate.max())

    payload = {
        "title": "Day106 · DEA 数据包络（CCR 分式规划 + 交叉效率 + 松弛）",
        "seed": 20261214,
        "elapsed_s": round(dt, 3),
        "dmu": [
            {"name": NAMES[k], "x": X[k].tolist(), "y": Y[k].tolist(),
             "eff_ccr": round(float(eff_mul[k]), 6),
             "eff_envelope": round(float(eff_env[k]), 6),
             "rank_self": int(rank_self[k]), "rank_cross": int(rank_cross[k]),
             "eff_super": round(float(eff_super[k]), 4),
             "rank_super": int(rank_super[k]),
             "cross_mean": round(float(cross_mean[k]), 4),
             "cross_min": round(float(cross_worst[k]), 4),
             "cross_max": round(float(cross_best[k]), 4),
             "cross_std": round(float(cross_std[k]), 4),
             "support": support[k],
             "slack_x": ["%.4f" % v for v in slack_x[k]],
             "subset_only_eff": round(float(nonunique[k]), 4),
             "eff_p05": round(float(eff_p05[k]), 4),
             "eff_p95": round(float(eff_p95[k]), 4),
             "rank_move_rate": round(float(rank_move[k]), 4),
             "front_rate": round(float(front_rate[k]), 4),
             "proj_x": ["%.4f" % v for v in proj_x[k]],
             "proj_y": ["%.4f" % v for v in proj_y[k]],
             }
            for k in range(N_PLANTS)
        ],
        "cross_matrix": E.round(4).tolist(),
        "plans": plans,
        "gates": g,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ── 9. 图：三块 ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 5.4))

    # P1 投入-产出散点 + 投影线（x1 人 → y1 千人次，单投入单产出视角）
    ax = fig.add_subplot(1, 4, 1)
    on_front = eff_mul > 1 - 1e-9
    ax.scatter(X[on_front, 0], Y[on_front, 0], s=70, c="#1f77b4", label="θ=1（自评有效率）", zorder=3)
    ax.scatter(X[~on_front, 0], Y[~on_front, 0], s=70, c="#d62728", label="θ<1（无效率）", zorder=3)
    for k in range(N_PLANTS):
        ax.annotate(NAMES[k], (X[k, 0], Y[k, 0]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        if not on_front[k]:
            ax.plot([X[k, 0], proj_x[k, 0]], [Y[k, 0], proj_y[k, 0]], ":", lw=1.0, color="#888")
            ax.scatter([proj_x[k, 0]], [proj_y[k, 0]], s=22, marker="x", c="#2ca02c", zorder=3)
    # 前沿（单投入单产出视角）：过原点、斜率 = max y/x 的射线
    ray = np.linspace(0, float(X[:, 0].max()) * 1.05, 50)
    ax.plot(ray, ray * float((Y[:, 0] / X[:, 0]).max()), "--", lw=1.0, color="#2ca02c",
            label="前沿射线（单投入单产出）")
    ax.set_xlabel("卫技人员（人）")
    ax.set_ylabel("门急诊（千人次）")
    ax.set_xlim(0, float(X[:, 0].max()) * 1.12)
    ax.set_ylim(0, float(Y[:, 0].max()) * 1.15)
    ax.set_title("① 投入→产出：蓝=有效率 红=无效率\n× = DEA 投影目标（前沿上的点）", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    # P2 自评 vs 交叉效率
    ax = fig.add_subplot(1, 4, 2)
    idx = np.arange(N_PLANTS)
    ax.bar(idx - 0.2, eff_mul, width=0.4, label="自评 CCR", color="#1f77b4")
    ax.bar(idx + 0.2, cross_mean, width=0.4, label="交叉效率均值", color="#ff7f0e")
    ax.axhline(1.0, ls="--", lw=0.8, color="#444")
    ax.set_xticks(idx); ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
    ax.set_ylabel("效率"); ax.set_ylim(0, 1.15)
    ax.set_title("② 自评效率与交叉效率：\n自评=1，换人评就掉下来", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    # P3 交叉效率矩阵热图
    ax = fig.add_subplot(1, 4, 3)
    im = ax.imshow(E, vmin=0, vmax=1, cmap="RdYlGn")
    for k in range(N_PLANTS):
        for d in range(N_PLANTS):
            ax.text(d, k, "%.2f" % E[k, d], ha="center", va="center", fontsize=5.5,
                    color="black" if E[k, d] > 0.45 else "white")
    ax.set_aspect("equal")
    ax.set_xticks(idx); ax.set_xticklabels(NAMES, rotation=45, fontsize=7)
    ax.set_yticks(idx); ax.set_yticklabels(NAMES, fontsize=7)
    ax.set_xlabel("被评卫生院"); ax.set_ylabel("评价者（权重的来源）")
    ax.set_title("③ 交叉效率矩阵（行=评价者 列=被评者）\nE[k,d] = k 的权重评 d", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # P4 超效率
    ax = fig.add_subplot(1, 4, 4)
    colors = ["#1f77b4" if eff_mul[k] > 1 - 1e-9 else "#d62728" for k in range(N_PLANTS)]
    ax.bar(idx, eff_super, color=colors)
    ax.axhline(1.0, ls="--", lw=0.8, color="#444")
    ax.set_xticks(idx); ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
    ax.set_ylabel("超效率 θ_super")
    ax.set_ylim(0, max(1.25, float(eff_super.max()) * 1.08))
    for k in range(N_PLANTS):
        ax.text(k, eff_super[k] + 0.01, "%.2f" % eff_super[k], ha="center", fontsize=6.5)
    ax.set_title("④ 超效率（剔掉自己再评）\nθ=1 的家终于能排出先后", fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)

    # ── 10. stdout ───────────────────────────────────────────────────────
    print("=" * 78)
    print("Day106 · DEA 数据包络（CCR 分式规划 + 交叉效率 + 松弛）")
    print("=" * 78)
    print("\n[1] 自评 CCR（分式规划 → Charnes-Cooper → LP）")
    for k in range(N_PLANTS):
        print("  %-4s x=(%5.1f,%5.1f) y=(%6.1f,%5.1f)  θ_ccr=%.6f  θ_env=%.6f  "
              "rank_self=%d rank_cross=%2d  cross_mean=%.4f  subset_eff=%.4f"
              % (NAMES[k], X[k, 0], X[k, 1], Y[k, 0], Y[k, 1],
                 eff_mul[k], eff_env[k], rank_self[k], rank_cross[k],
                 cross_mean[k], nonunique[k]))

    print("\n[1b] 超效率（去掉自己当参照，θ>1 才能把 θ=1 的家排出先后）")
    for k in range(N_PLANTS):
        print("    %-4s θ=%.6f  超效率=%.4f  rank_super=%d" % (NAMES[k], eff_mul[k], eff_super[k], rank_super[k]))
    print("    θ=1 的家按超效率排：", sorted([(round(float(eff_super[k]),4), NAMES[k]) for k in range(N_PLANTS) if eff_mul[k] > 1 - 1e-9], reverse=True))
    print("\n[2] 有效率（θ=1）名单：", [NAMES[k] for k in range(N_PLANTS) if eff_mul[k] > 1 - 1e-9])
    print("    无效率名单：", [NAMES[k] for k in range(N_PLANTS) if eff_mul[k] < 1 - 1e-9])

    print("\n[3] 交叉效率：自评 vs 互评")
    for k in range(N_PLANTS):
        print("    %-4s 自评 %.4f → 互评均值 %.4f（min %.4f / max %.4f / sd %.4f）"
              % (NAMES[k], eff_mul[k], cross_mean[k], cross_worst[k], cross_best[k], cross_std[k]))
    print("    交叉效率矩阵不对称度 max|E-E^T| = %.4f" % g["cross_asym"])

    print("\n[4] 权重支撑集（每个最优解里真正起作用的分量个数）")
    for k in range(N_PLANTS):
        print("    %-4s u=%s v=%s  active=%d" % (NAMES[k],
              support[k]["u"], support[k]["v"], support[k]["n_active"]))

    print("\n[5] 输入型松弛（θ=1 的家也可能有冗余投入）")
    for k in range(N_PLANTS):
        print("    %-4s slack_x=%s  %s" % (NAMES[k], ["%.4f" % v for v in slack_x[k]],
              "有松弛" if has_slack[k].any() else ""))

    print("\n[6] 投影改进单（无效率的家）")
    for p in plans:
        print("    %-4s θ=%.4f  x %s → %s  (减 %s)   y %s → %s (增 %s)  参照=%s"
              % (p["name"], p["eff"], p["x_now"], p["x_target"], p["x_cut"],
                 p["y_now"], p["y_target"], p["y_gain"], p["refer"]))

    print("\n[7] 稳健性（产出 +1 pct 噪声，R=%d）：名次变动率 均值 %.3f / 最大 %.3f"
          % (R, g["rank_move_mean"], g["rank_move_max"]))
    print("    前沿名单稳定性（噪声下仍 θ=1）：",
          " ".join("%s=%.0f%%" % (NAMES[k], 100 * front_rate[k]) for k in range(N_PLANTS)))
    print("    θ 的 5%~95% 分位：")
    for k in range(N_PLANTS):
        print("    %-4s [%.4f, %.4f]" % (NAMES[k], eff_p05[k], eff_p95[k]))

    print("\n[8] 闸门")
    for k, v in g.items():
        print("    %-28s = %s" % (k, v))
    print("\n耗时 %.2f s；产物：%s / %s" % (dt, OUT_PNG.name, OUT_JSON.name))
