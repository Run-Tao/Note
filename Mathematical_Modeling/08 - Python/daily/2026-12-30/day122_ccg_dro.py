#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day122_ccg_dro.py —— C&CG（列与约束生成）解「多面体型分布鲁棒」：
                     「名单先钉死，P 后面换成最坏那个」

subject : mathematical-modeling
level   : L6 优化（分布鲁棒 DRO · 多面体模糊集）+ L8 算法（C&CG / 对偶割）
anchor  : Day122（模型课第 113 篇）· 前接 Day31（DRO：Wasserstein 球 + 对抗方向近似）
          / Day28、29（SAA、CVaR）/ Day38（Benders：主问题 + 子问题 + 割）
          / Day121（ARO：不确定是盒、决策可调）
goal    : Day31 的 DRO 只有「一个旋钮 ε」和「一个对抗方向」，从没真解过内层 max_P。
          本讲把模糊集写成**多面体**（Σp=1, p≥0, Σ(p_s−1/M)_+ ≤ ε），做三件事：
            ① 内层 max_P 用 LP 精确解（t_s ≥ p_s−p0_s, Σt ≤ ε）—— 最坏分布是**算出来的**；
            ② 外层 min_{y∈{0,1}} 用 **C&CG**（列与约束生成）：主问题只挂有限个分布 p̂，
               子问题问「现在这个 y 最亏的 p 是哪个」，把 p 丢回主问题当割，直到 gap=0；
            ③ 同一实例三口径对照：SAA(ε=0) / 最坏单场景(Day121 式) / DRO(ε>0)，
               证明**最坏分布不是你最亏的那一场**。

口径（每一处都可复核）：
  - 云溪县医保局基金稽查：7 户可疑报销户；名单 y_j∈{0,1} 全年定一次；
    进名单要花审核成本 c_j = 1.0（千元/户），不进则漏掉追回额 r_{s,j}（千元）
  - 6 个历史年度场景：追回额 R[s,j] = 0.6·b_s·a_j + 噪声；
    第 7 户是**诱饵**（只在最紧年度 s=0 冲到 3.05，其余年度 0.55~0.62）
  - 模糊集 P(ε) = {p≥0, Σp=1, Σ_s (p_s − 1/M)_+ ≤ ε}（W1 球在一维的 L1 闭式）

> [!note] 本讲最硬的一句
> **「最坏分布」把概率搬到「差，但不止一场」** —— ε 小时它挑的 p 既不是均匀、也不是全押
> 最亏那一场；ε 大到 1.0（全部质量可搬走）才塌成「最坏单场景」。
> **中间这段 ε 就是 DRO 真正的价值区间**，也是最坏单场景给不出来的那种保守。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-30/day122_ccg_dro.py"
产物：day122_ccg.png · day122_result.json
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
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(20261230)

# ===================== 1. 实例 =====================
N = 7                     # 7 户：6 户梯次可疑 + 1 户「明年才犯」的诱饵
M = 6                     # 6 个历史年度场景
C_COST = np.full(N, 1.0)  # 每户进名单的审核成本（千元）
A_DEG = np.array([3.0, 2.4, 2.0, 1.7, 1.5, 1.3, 2.9])      # 可疑度（千元）
B_YEAR = np.array([1.30, 1.15, 1.02, 0.92, 0.80, 0.62])    # 年度乘子
R_TRUE = 0.6 * np.outer(B_YEAR, A_DEG) + 0.05 * RNG.standard_normal((M, N))
# 诱饵（第 7 户）：平时低、只在「最紧年度 s=0」冲到最高。
# 这就是 SAA / 最坏单场景 之争的战场：SAA 看平均会放过它、最坏单场景会盯着它。
R_TRUE[:4, 6] = np.array([3.05, 2.15, 1.55, 1.10])
R_TRUE[4:, 6] = np.array([0.62, 0.55])
R_TRUE = np.maximum(R_TRUE, 0.05)
P0 = np.full(M, 1.0 / M)
EPS_LIST = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]


def scen_costs(y: np.ndarray) -> np.ndarray:
    """给定名单 y，每个场景「漏掉的追回额」（千元）。"""
    return R_TRUE @ (1.0 - y)


def worst_p(g: np.ndarray, eps: float):
    """内层 max_{p∈P(ε)} Σ p_s g_s，P(ε)={p≥0,Σp=1,Σ(p−p0)_+≤ε}，LP 精确解。"""
    A_ub = np.zeros((M + 1, 2 * M))
    b_ub = np.zeros(M + 1)
    for i in range(M):                      # p_i − t_i ≤ p0_i
        A_ub[i, i] = 1.0
        A_ub[i, M + i] = -1.0
        b_ub[i] = P0[i]
    A_ub[M, M:] = 1.0                       # Σ t ≤ ε
    b_ub[M] = eps
    A_eq = np.zeros((1, 2 * M))
    A_eq[0, :M] = 1.0
    b_eq = np.array([1.0])
    c = np.concatenate([-g, np.zeros(M)])
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                bounds=[(0, 1)] * M + [(0, None)] * M, method="highs")
    assert r.status == 0, r.message
    return float(-r.fun), r.x[:M]


def dro_value(y: np.ndarray, eps: float) -> float:
    v, _ = worst_p(scen_costs(y), eps)
    return float(C_COST @ y + v)


# ===================== 2. C&CG（列与约束生成） =====================
def solve_ccg(eps: float, max_iter=30, verbose=False, force_cuts=False):
    """C&CG 循环：

    主问题：min_{y∈{0,1}, θ}  c·y + θ
            s.t.  θ ≥ Σ_s p̂_s^(k) · g_s(y)      ∀ k ∈ 已挂的分布（= 割）
    子问题：给定 y，解 max_{p∈P} Σ p_s g_s(y) → p*, v
      若 θ 与 v 相等 ⇒ 收敛；否则把 p* 挂进主问题（**这就是 CCG 的"约束"**）。
    上界 = c·y + v；下界 = 主问题目标；gap 单调下降。
    """
    P_CUTS: list[np.ndarray] = [P0.copy()]
    if force_cuts:
        # 给 C&CG 一个「坏起点」：多挂 3 个手工构造的坏分布（集中在最亏的几场），
        # 看它是否收敛到与穷举同一个解 —— 用来证明「割的加入顺序不影响终点」。
        for k in range(3):
            q = P0.copy()
            q[max(0, 2 - k)] = P0[0] + 0.1 * (k + 1)
            q /= q.sum()
            P_CUTS.append(q)
    ub_best, ub_y = np.inf, None
    hist = []
    for it in range(1, max_iter + 1):
        nv = N + 1
        c = np.concatenate([C_COST, [1.0]])
        # θ ≥ p̂·g(y) = p̂·(R·1) − Σⱼ (p̂R)ⱼ yⱼ
        #   ⇔ Σⱼ (p̂R)ⱼ yⱼ + θ ≥ p̂·(R·1)   （下界形式，yⱼ≤1、θ 最紧在等号）
        A_rows, b_rows = [], []
        for p in P_CUTS:
            row = np.zeros(nv)
            row[:N] = p @ R_TRUE
            row[N] = 1.0
            A_rows.append(row)
            b_rows.append(float(p @ R_TRUE.sum(axis=1)))
        A = np.array(A_rows)
        b = np.array(b_rows)
        r = milp(c=c, integrality=np.array([1] * N + [0]),
                 bounds=Bounds(np.zeros(nv), np.concatenate([np.ones(N), [np.inf]])),
                 constraints=LinearConstraint(A, b, np.full(len(b), np.inf)),
                 options={"mip_rel_gap": 0.0, "presolve": True, "time_limit": 30.0})
        assert r.status == 0, r.message
        y_k = np.round(r.x[:N]).astype(float)
        theta = float(r.x[N])
        mp_obj = float(C_COST @ y_k + theta)
        g = scen_costs(y_k)
        v_sp, p_sp = worst_p(g, eps)
        true_obj = float(C_COST @ y_k + v_sp)
        if true_obj < ub_best - 1e-12:
            ub_best = true_obj
            ub_y = y_k.copy()
        hist.append(dict(it=it, lb=mp_obj, ub=ub_best, n_cuts=len(P_CUTS),
                         y=y_k.astype(int).tolist(), theta=theta, v=v_sp))
        if verbose:
            print(f"  it={it:2d} lb={mp_obj:8.3f} ub={ub_best:8.3f} "
                  f"gap={ub_best-mp_obj:7.3f} y={y_k.astype(int)} theta={theta:.3f} v={v_sp:.3f}")
        if abs(theta - v_sp) <= 1e-7:
            break
        P_CUTS.append(p_sp.copy())
    return dict(eps=eps, best=float(ub_best), y=ub_y.astype(int).tolist(),
                n_cuts=len(P_CUTS), iters=len(hist), hist=hist,
                cuts=[p.tolist() for p in P_CUTS])


def exact_by_enumeration(eps: float):
    """穷举 2^7 个 y 的精确 DRO 值 —— 真值参照。"""
    best = np.inf
    best_y = None
    for mask in range(1 << N):
        y = np.array([(mask >> j) & 1 for j in range(N)], dtype=float)
        v = dro_value(y, eps)
        if v < best:
            best = v
            best_y = y
    return float(best), best_y.astype(int).tolist()


# ===================== 3. 三口径 =====================
def solve_saa():
    """ε=0：只按经验分布 p0 的期望选户（逐户独立：期望追回 > 成本就进）。"""
    exp_r = P0 @ R_TRUE
    y = (exp_r > C_COST).astype(float)
    return dict(y=y.astype(int).tolist(), expected=float(C_COST @ y + P0 @ scen_costs(y)),
                exp_r=exp_r.tolist())


def solve_adversarial():
    """最坏单场景（Day121 式）：只盯最亏的那一场 s*，不看分布权重。"""
    s_star = int(np.argmax(scen_costs(np.zeros(N))))
    r_adv = R_TRUE[s_star]
    y = (r_adv > C_COST).astype(float)
    return dict(y=y.astype(int).tolist(), worst_s=s_star,
                worst_only=float(C_COST @ y + scen_costs(y).max()),
                value_at_eps1=dro_value(y, 1.0))


def main():
    t0 = time.time()
    print("=" * 84)
    print("医保基金稽查 · 7 户 × 6 年度场景 · 模糊集 Σ(p−p0)_+ ≤ ε（W1 球的 L1 写法）")
    print("=" * 84)
    print("可疑度 a_j =", A_DEG, "  年度乘子 b_s =", B_YEAR)
    print("追回额矩阵 R[s,j]（千元，已乘 0.6 追回折扣 + 噪声）:")
    print(np.round(R_TRUE, 3))
    print()

    saa = solve_saa()
    adv = solve_adversarial()
    print(f"SAA (ε=0): 选 j={np.where(np.array(saa['y'])>0)[0].tolist()}  "
          f"期望成本={saa['expected']:.3f}")
    print(f"  每户期望追回 = {np.round(saa['exp_r'], 3)}  成本 {C_COST[0]}")
    print(f"最坏单场景: s*={adv['worst_s']} 选 j="
          f"{np.where(np.array(adv['y'])>0)[0].tolist()} 成本={adv['worst_only']:.3f}")
    print()

    res = {}
    print(f"{'ε':>4} {'C&CG':>9} {'穷举':>9} {'选户数':>6} {'割数':>4} {'迭代':>4}")
    for eps in EPS_LIST:
        r = solve_ccg(eps)
        ex, ex_y = exact_by_enumeration(eps)
        res[eps] = dict(ccg=r, exact=(ex, ex_y))
        print(f"{eps:4.1f} {r['best']:9.3f} {ex:9.3f} {sum(r['y']):6d} "
              f"{r['n_cuts']:4d} {r['iters']:4d}")
        assert abs(r["best"] - ex) < 1e-6, (eps, r["best"], ex)
    print()

    base = res[0.0]["ccg"]["best"]
    print("相对 SAA（ε=0）的鲁棒溢价：")
    for eps in EPS_LIST:
        b = res[eps]["ccg"]["best"]
        print(f"  ε={eps:4.1f}  {b:8.3f}  {b-base:+8.3f} ({100*(b-base)/base:+6.1f}%)")
    print()

    # 变体 B：给 C&CG 一个「坏起点」（先挂 3 个手工坏分布），看终点是否仍等于穷举
    r_cold = solve_ccg(0.3, force_cuts=True)
    print(f"坏起点对照（ε=0.3）：默认 {res[0.3]['ccg']['best']:.3f} vs 坏起点 "
          f"{r_cold['best']:.3f}（穷举 {res[0.3]['exact'][0]:.3f}）")
    assert abs(r_cold['best'] - res[0.3]['exact'][0]) < 1e-6, "割顺序不影响终点"
    print()

    eps_show = 0.3
    y_dro = np.array(res[eps_show]["ccg"]["y"], float)
    g_dro = scen_costs(y_dro)
    v2, p2 = worst_p(g_dro, eps_show)
    print(f"ε={eps_show} 的 DRO 解 y =", y_dro.astype(int),
          f"  成本 {C_COST@y_dro:.1f} + 最坏 {v2:.3f}")
    print("  p* =", np.round(p2, 3), " 场景成本 g =", np.round(g_dro, 3))
    print("  概率被搬到场景", np.argsort(-p2)[:3].tolist(),
          " 搬走质量 =", round(float(np.sum(np.maximum(p2 - P0, 0))), 3),
          f"≤ ε={eps_show}")
    print()

    print(f"同一条 y 在三种口径下（ε={eps_show}）：")
    for name, y in [("SAA", np.array(saa["y"])), ("最坏单场景", np.array(adv["y"])),
                    (f"DRO(ε={eps_show})", np.array(res[eps_show]["ccg"]["y"]))]:
        yy = y.astype(float)
        print(f"  {name:14s} y={yy.astype(int)}  c·y={C_COST@yy:5.1f} "
              f"期望={P0@scen_costs(yy):6.3f} 最坏分布={worst_p(scen_costs(yy),eps_show)[0]:6.3f} "
              f"DRO值={C_COST@yy+worst_p(scen_costs(yy),eps_show)[0]:8.3f}")
    print()

    # ---- 断言 ----
    assert abs(res[0.0]["ccg"]["best"] - saa["expected"]) < 1e-6, "ε=0 应 = SAA"
    assert all(res[EPS_LIST[i + 1]]["ccg"]["best"] >= res[EPS_LIST[i]]["ccg"]["best"] - 1e-9
               for i in range(len(EPS_LIST) - 1)), "ε↑ ⇒ 值单调不减"
    worst_single = adv["value_at_eps1"]
    print(f"ε=1.0：DRO 值 {res[1.0]['ccg']['best']:.3f} vs 最坏单场景解 {worst_single:.3f}（应相等）")
    assert abs(res[1.0]["ccg"]["best"] - worst_single) < 1e-6, "ε=1 应塌到最坏单场景"
    # 中间 eps 的 DRO 值应严格高于两侧（有「中间地带」）
    assert res[0.3]["ccg"]["best"] > res[0.0]["ccg"]["best"] + 1e-9
    # 最坏分布确实「搬走了质量」且不多于 eps；且不是全押最亏那场（中间 ε）
    _, p_chk = worst_p(scen_costs(y_dro), eps_show)
    assert abs(float(np.sum(np.maximum(p_chk - P0, 0))) - eps_show) < 1e-6
    assert p_chk.max() < 0.6, "ε=0.3 不应把概率全押一场"
    # SAA 解在 DRO 尺度下更贵（SAA 不保守）
    saa_at = dro_value(np.array(saa["y"], float), eps_show)
    assert saa_at > res[eps_show]["ccg"]["best"] + 1e-6
    print("断言：ε=0 == SAA、ε 单调、ε=1 塌到最坏单场景、C&CG == 穷举 —— 全过")
    print(f"主脚本耗时 {time.time()-t0:.2f} s")

    # ---- json ----
    out = dict(
        params=dict(n=N, m=M, c_cost=C_COST.tolist(), a_deg=A_DEG.tolist(),
                    b_year=B_YEAR.tolist(), eps=EPS_LIST,
                    decoy_row=[3.05, 2.15, 1.55, 1.10, 0.62, 0.55]),
        R=R_TRUE.tolist(), p0=P0.tolist(), saa=saa, adv=adv,
        dro={str(e): dict(best=res[e]["ccg"]["best"], y=res[e]["ccg"]["y"],
                          n_cuts=res[e]["ccg"]["n_cuts"], iters=res[e]["ccg"]["iters"])
             for e in EPS_LIST},
        exact={str(e): dict(best=res[e]["exact"][0], y=res[e]["exact"][1])
               for e in EPS_LIST},
        ccg_trace={str(e): res[e]["ccg"]["hist"] for e in [0.0, 0.2, 0.5, 1.0]},
        worst_dist=dict(eps=eps_show, p=p2.tolist(), g=g_dro.tolist(),
                        moved=float(np.sum(np.maximum(p2 - P0, 0)))),
        elapsed=time.time() - t0,
    )
    (HERE / "day122_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("已写 day122_result.json")

    # ---- 四联图 ----
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))

    ax = axes[0, 0]
    ax.plot(EPS_LIST, [res[e]["ccg"]["best"] for e in EPS_LIST], "o-", color="C3", lw=2,
            label="DRO 最坏分布值")
    ax.plot(EPS_LIST, [saa["expected"]] * len(EPS_LIST), "--", color="C0",
            label=f"SAA（ε=0，{saa['expected']:.2f}）")
    ax.plot(EPS_LIST, [adv["value_at_eps1"]] * len(EPS_LIST), ":", color="C2",
            label=f"最坏单场景解（{adv['value_at_eps1']:.2f}）")
    ax.set_xlabel("ε（模糊集半径：可搬走的概率质量）")
    ax.set_ylabel("最坏成本（千元）")
    ax.set_title("(a) 鲁棒价格曲线：ε→1 才塌到最坏单场景")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axes[0, 1]
    for e, col in [(0.0, "C0"), (0.2, "C1"), (0.3, "C2"), (1.0, "C3")]:
        _, pe = worst_p(scen_costs(np.array(res[e]["ccg"]["y"], float)), e)
        ax.plot(range(M), pe, "o-", color=col, lw=1.5, label=f"ε={e}")
    ax.plot(range(M), P0, "k--", lw=1, label="经验 p0（均匀）")
    ax.set_xlabel("场景 s（年度）")
    ax.set_ylabel("p_s*")
    ax.set_title("(b) 最坏分布 p*：ε 小搬一点，ε 大搬到最亏那场")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axes[1, 0]
    xs = np.arange(len(EPS_LIST))
    ax.bar(xs - 0.2, [sum(res[e]["ccg"]["y"]) for e in EPS_LIST], 0.4, label="C&CG 选户数")
    ax.bar(xs + 0.2, [sum(res[e]["exact"][1]) for e in EPS_LIST], 0.4,
           alpha=.45, label="穷举真值")
    ax.axhline(sum(saa["y"]), ls="--", color="C0", label=f"SAA 选 {sum(saa['y'])}")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(e) for e in EPS_LIST])
    ax.set_xlabel("ε")
    ax.set_ylabel("|y|")
    ax.set_title("(c) 名单枚数：ε 越大越保守（多钉几户）")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axes[1, 1]
    w = 0.26
    for k, (name, y, col) in enumerate([("SAA", np.array(saa["y"]), "C0"),
                                        ("最坏单场景", np.array(adv["y"]), "C2"),
                                        (f"DRO(ε={eps_show})", np.array(res[eps_show]["ccg"]["y"]), "C3")]):
        ax.bar(np.arange(N) + (k - 1) * w, y.astype(float), w, label=name,
               color=col, alpha=.75)
    ax.set_xticks(range(N))
    ax.set_xticklabels([f"户{j}" for j in range(N)])
    ax.set_yticks([0, 1])
    ax.set_ylabel("进名单 (1/0)")
    ax.set_title("(d) 三口径名单不同：第 7 户诱饵只在最紧年度凶")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    plt.tight_layout()
    plt.savefig(HERE / "day122_ccg.png", dpi=140)
    print("已写 day122_ccg.png")


if __name__ == "__main__":
    main()
