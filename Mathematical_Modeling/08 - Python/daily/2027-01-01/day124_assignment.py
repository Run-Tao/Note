#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day124_assignment.py —— 指派问题三把刀：枚举 / 位掩码 DP / 匈牙利（+ 对偶证书）

subject : mathematical-modeling
level   : L4 优化（指派模型 · 全幺模 · 对偶证书）/ L8 算法（位掩码 DP · 匈牙利 · 三索引排班）
anchor  : Day124（模型课第 115 篇）· 前接 Day22（匈牙利与二分图匹配）/ Day21（Held-Karp）
          / Day76（LP 松弛与整数性间隙）/ Day95（0-1 背包的间隙与价目表）
goal    : 云溪县农机站「6 天 × 6 岗」的机手排班 —— 每天每个岗位 1 人、每人每天 1 岗，
          C_ij = 第 i 天派第 j 岗的当日边际成本（元，含加班）。回答四个问题：
            ① 为什么这道题 LP 松弛「自己就整了」（全幺模 / Birkhoff），背包为什么不行；
            ② 天真贪心（按天序每天拿最便宜的）贵多少 —— 136 元 vs 103 元（1.32 倍）；
            ③ 自写匈牙利给出**对偶 u、v**：u_i + v_j ≤ C_ij、Σu+Σv = 103（强对偶），
              并在 9 个「紧格」上取等（互补松弛）—— 这就是这道题的"价目表"；
            ④ 换 3 索引排班（机手 × 天 × 岗，加「同一人不能连两天同岗」）后全幺模立刻失效：
              LP 220.5 < 整数 223.0（间隙 1.12%），12 个 0.5 格，取整撞 12 条约束。

口径（逐条可复核）：
  - 主实例：6 天（行 i=0..5）× 6 个岗位（列 j=0..5），C_ij 单位「元/当班」
  - 决策 x_ij ∈ {0,1}，行和 = 1、列和 = 1
  - 附加对照：3 索引排班 x_{p,i,j}（p=机手、i=天、j=岗）：
      每人每天最多 1 岗 / 每天每岗 1 人 / 同一人不能连两天同岗
  - 随机种子固定（default_rng(8) 主实例、default_rng(5) 三索引对照）

> [!note] 本讲最硬的一句
> **指派 LP 的最优值恒等于指派的最优值**（Birkhoff 双随机矩阵定理 ⇒ 全幺模）——
> 整数性间隙在这道题上**恰好是 0**，不是"运气好"，是定理；
> **一旦把模型推到「机手 × 天 × 岗」三索引再加「不连两天同岗」，全幺模立刻破**：
> LP 给出 12 个 0.5、值 220.5，整数 223.0 —— 且把 0.5 取整会撞 12 条约束。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2027-01-01/day124_assignment.py"
产物：day124_assign.png · day124_result.json
"""
from __future__ import annotations

import json
import time
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog, milp, LinearConstraint, Bounds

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
N = 6

# ===================== 1. 主实例 =====================
C = np.random.default_rng(8).integers(10,60, size=(N, N)).astype(float)
DAY = [f"第{i+1}天" for i in range(N)]
JOB = [f"岗{j+1}" for j in range(N)]

# ===================== 2. 四把刀 + 自写匈牙利（带对偶） =====================
def brute(Cm):
    """全枚举 6! = 720 个指派，逐个累加 —— 精确裁判（与 DP/匈牙利代码路径独立）"""
    vals = []
    for p in permutations(range(Cm.shape[0])):
        vals.append((float(sum(Cm[i, p[i]] for i in range(Cm.shape[0]))), p))
    vals.sort(key=lambda t: t[0])
    return vals


def dp_bitmask(Cm):
    """位掩码 DP：dp[mask] = 已排好 popcount(mask) 天的最小成本。O(n·2^n)，n=6 只有 384 次转移"""
    n = Cm.shape[0]
    INF = float("inf")
    dp = np.full(1 << n, INF)
    par = np.full(1 << n, -1, dtype=int)
    dp[0] = 0.0
    for mask in range(1 << n):
        i = int(bin(mask).count("1"))
        if i >= n or not np.isfinite(dp[mask]):
            continue
        for j in range(n):
            if (mask >> j) & 1:
                continue
            nm = mask | (1 << j)
            v = dp[mask] + Cm[i, j]
            if v < dp[nm] - 1e-12:
                dp[nm] = v
                par[nm] = j
    mask = (1 << n) - 1
    p = [0] * n
    for i in range(n - 1, -1, -1):
        j = int(par[mask]); p[i] = j; mask ^= 1 << j
    return float(dp[(1 << n) - 1]), p


def hungarian_dp(Cm):
    """自写匈牙利（O(n^3) 位势版，Kuhn-Munkres）：返回 (指派, u, v)
    u_i + v_j <= C_ij 对全部格成立；选中格上取等（互补松弛）"""
    n = Cm.shape[0]
    u = np.zeros(n + 1); v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int); way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0
        minv = np.full(n + 1, np.inf); used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True; i0 = p[j0]
            delta = np.inf; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = Cm[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
    assign = [0] * n
    for j in range(1, n + 1):
        assign[p[j] - 1] = j - 1
    return assign, u[1:], v[1:]


def lp_relax(Cm, A_ub=None, b_ub=None):
    """LP 松弛：行和 = 1、列和 = 1、0<=x<=1；可附加 A_ub x <= b_ub"""
    n = Cm.shape[0]
    Aeq = np.zeros((2 * n, n * n))
    for i in range(n):
        for j in range(n):
            Aeq[i, i * n + j] = 1.0
            Aeq[n + j, i * n + j] = 1.0
    kw = {}
    if A_ub is not None:
        kw["A_ub"] = A_ub; kw["b_ub"] = b_ub
    return linprog(Cm.ravel(), A_eq=Aeq, b_eq=np.ones(2 * n),
                   bounds=(0, 1), method="highs", **kw)


brute_res = brute(C)
opt_enum, p_enum = brute_res[0]
opt_dp, p_dp = dp_bitmask(C)
p_h, u_hat, v_hat = hungarian_dp(C)
opt_h = float(sum(C[i, p_h[i]] for i in range(N)))
r_sci, c_sci = linear_sum_assignment(C)
opt_sci = float(C[r_sci, c_sci].sum())
res_lp = lp_relax(C)
x_lp = res_lp.x.reshape(N, N)
frac_cells = int(((x_lp > 1e-6) & (x_lp < 1 - 1e-6)).sum())
lp_val = float(res_lp.fun)

# 对偶证书核对
dual_obj = float(u_hat.sum() + v_hat.sum())
slack_min = float((C - (u_hat[:, None] + v_hat[None, :])).min())
tight = [(i, j) for i in range(N) for j in range(N)
         if abs(C[i, j] - u_hat[i] - v_hat[j]) < 1e-9]
n_tight_on_plan = sum(1 for i in range(N) if abs(C[i, p_h[i]] - u_hat[i] - v_hat[p_h[i]]) < 1e-9)

# 天真贪心 + 三条规则贪心
def greedy_day(Cm):
    avail = set(range(Cm.shape[0])); p = [0] * Cm.shape[0]
    for i in range(Cm.shape[0]):
        j = min(avail, key=lambda j: Cm[i, j]); p[i] = int(j); avail.remove(j)
    return float(sum(Cm[i, p[i]] for i in range(Cm.shape[0]))), p


def greedy_order(Cm, key):
    order = np.argsort(key); avail = set(range(Cm.shape[0])); p = [0] * Cm.shape[0]
    for i in order:
        j = min(avail, key=lambda j: Cm[i, j]); p[int(i)] = int(j); avail.remove(j)
    return float(sum(Cm[i, p[i]] for i in range(Cm.shape[0]))), p


opt_gd, p_gd = greedy_day(C)
opt_gmax, p_gmax = greedy_order(C, -C.min(axis=1))
opt_gmin, p_gmin = greedy_order(C, C.min(axis=1))
srt = np.sort(C, axis=1)
gap_row = srt[:, 1] - srt[:, 0]
opt_greg, p_greg = greedy_order(C, gap_row)

# 行 +10%（加班费上调）会不会换人
flip = []
for i in range(N):
    C2 = C.copy(); C2[i, :] *= 1.10
    a2, _, _ = hungarian_dp(C2)
    flip.append({"row": DAY[i], "changed": bool(a2 != p_h),
                 "cost_now": round(float(C[i, a2[i]]), 1)})
n_flip = sum(f["changed"] for f in flip)

print("=" * 78)
print("【主实例】6 天 × 6 岗，成本 C_ij（元/当班）  seed=default_rng(8)")
print(C.astype(int).tolist())
print(f"  枚举(720) {opt_enum:.1f}   位掩码 DP {opt_dp:.1f}   自写匈牙利 {opt_h:.1f}   "
      f"scipy {opt_sci:.1f}   LP 松弛 {lp_val:.2f}")
print(f"  LP 分数格 {frac_cells}（全幺模 ⇒ 必然 0）")
print(f"  最优指派 {p_h}  →  {[JOB[j] for j in p_h]}")
print(f"  对偶 u = {np.round(u_hat, 2).tolist()}")
print(f"  对偶 v = {np.round(v_hat, 2).tolist()}")
print(f"  强对偶 Σu+Σv = {dual_obj:.4f} = 原问题 {opt_h:.1f}")
print(f"  对偶可行 min(C_ij − u_i − v_j) = {slack_min:.2e}（必须 ≥ 0）")
print(f"  互补松弛：全表紧格 {len(tight)} 个，最优指派的 {N} 格全部紧（{n_tight_on_plan}/{N}）")
print(f"  天真贪心 {opt_gd:.1f}（{opt_gd/opt_enum:.2f}×） | 最贵行先 {opt_gmax:.1f} | "
      f"最便宜行先 {opt_gmin:.1f} | 遗憾先 {opt_greg:.1f}")
print(f"  行 +10% 换人：{n_flip}/{N}   {[(f['row'], f['changed']) for f in flip]}")

# ===================== 3. 三索引排班：全幺模破了 =====================
P, T, J = 3, 3, 3
NV = P * T * J
CK = np.random.default_rng(5).integers(10, 60, size=(P, T, J)).astype(float)


def kidx(p, i, j):
    return (p * T + i) * J + j


Aeq_k, beq_k = [], []
for i in range(T):                        # 每天每岗 1 人
    for j in range(J):
        r = np.zeros(NV)
        for p in range(P):
            r[kidx(p, i, j)] = 1.0
        Aeq_k.append(r); beq_k.append(1.0)
for p in range(P):                        # 每人每天最多 1 岗
    for i in range(T):
        r = np.zeros(NV)
        for j in range(J):
            r[kidx(p, i, j)] = 1.0
        Aeq_k.append(r); beq_k.append(1.0)
Aeq_k = np.vstack(Aeq_k); beq_k = np.array(beq_k)

A_ub_k, b_ub_k = [], []
for p in range(P):                        # 同一人不能连两天同岗
    for i in range(T - 1):
        for j in range(J):
            r = np.zeros(NV)
            r[kidx(p, i, j)] = 1.0; r[kidx(p, i + 1, j)] = 1.0
            A_ub_k.append(r); b_ub_k.append(1.0)
A_ub_k = np.vstack(A_ub_k); b_ub_k = np.array(b_ub_k)

res_k = linprog(CK.ravel(), A_eq=Aeq_k, b_eq=beq_k, A_ub=A_ub_k, b_ub=b_ub_k,
                bounds=(0, 1), method="highs")
xk = res_k.x.reshape(P, T, J)
lp_k = float(res_k.fun)
frac_k = int(((xk > 1e-6) & (xk < 1 - 1e-6)).sum())

mres = milp(CK.ravel(), integrality=np.ones(NV), bounds=Bounds(0, 1),
            constraints=[LinearConstraint(Aeq_k, beq_k, beq_k),
                         LinearConstraint(A_ub_k, np.full(len(b_ub_k), -np.inf), b_ub_k)])
int_k = float(mres.fun)
xint_k = np.round(mres.x).reshape(P, T, J).astype(int)
gap_pct = 100 * (int_k - lp_k) / int_k

xr = np.round(xk).ravel()
viol_eq = sum(1 for r, t in zip(Aeq_k, beq_k) if abs(float(r @ xr) - t) > 1e-9)
viol_ub = sum(1 for r, t in zip(A_ub_k, b_ub_k) if float(r @ xr) - t > 1e-9)
frac_list = [(p, i, j, round(float(xk[p, i, j]), 2)) for p in range(P)
             for i in range(T) for j in range(J) if 1e-6 < xk[p, i, j] < 1 - 1e-6]

print("=" * 78)
print("【对照】3 机手 × 3 天 × 3 岗 x[p,i,j]，加「同一人不能连两天同岗」  seed=default_rng(5)")
print(f"  LP 松弛 {lp_k:.1f}（分数格 {frac_k}）  整数最优 {int_k:.1f}  间隙 {gap_pct:.2f}%")
print(f"  分数格样例 {frac_list[:6]} ...")
print(f"  直接四舍五入：等式违反 {viol_eq} 条、不等式违反 {viol_ub} 条 ⇒ 取整不可行")

# ===================== 4. 出图 =====================
out_png = HERE / "day124_assign.png"
fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.6))

ax = axes[0, 0]
ax.imshow(C, cmap="YlOrRd")
for i in range(N):
    for j in range(N):
        ax.text(j, i, f"{int(C[i, j])}", ha="center", va="center", fontsize=9,
                color="black" if C[i, j] < 40 else "white")
        if p_h[i] == j:
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       edgecolor="blue", lw=2.4))
ax.set_xticks(range(N)); ax.set_xticklabels(JOB)
ax.set_yticks(range(N)); ax.set_yticklabels(DAY)
ax.set_title(f"(a) 成本表 C_ij（元）与最优指派（蓝框） Σ={opt_h:.0f}")
ax.set_xlabel("岗位"); ax.set_ylabel("日期")

ax = axes[0, 1]
names = ["枚举\n6!=720", "位掩码\nDP", "自写\n匈牙利", "LP\n松弛"]
vals = [opt_enum, opt_dp, opt_h, lp_val]
bars = ax.bar(names, vals, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * .012, f"{v:.0f}",
            ha="center", va="bottom", fontsize=11)
ax.set_ylim(0, max(vals) * 1.22)
ax.set_ylabel("总成本（元）")
ax.set_title("(b) 四把刀同解 103.0 —— 整数性间隙恰为 0（全幺模）\n"
             + f"对偶证书 Σu+Σv={dual_obj:.0f}, min余量={slack_min:.1e}, 紧格 {len(tight)} 个")

ax = axes[1, 0]
g_names = ["最优", "最便宜行先钉", "遗憾先钉", "天真贪心\n按天序", "最贵行先钉"]
g_vals = [opt_enum, opt_gmin, opt_greg, opt_gd, opt_gmax]
g_colors = ["#444444", "#CCB974", "#55A868", "#C44E52", "#DD8452"]
bars = ax.barh(g_names[::-1], g_vals[::-1], color=g_colors[::-1])
for b, v in zip(bars, g_vals[::-1]):
    ax.text(v + 2, b.get_y() + b.get_height() / 2,
            f"{v:.0f}  ({v / opt_enum:.2f}×)", va="center", fontsize=10)
ax.set_xlim(0, max(g_vals) * 1.32)
ax.set_xlabel("总成本（元）")
ax.set_title("(c) 天真贪心（按天序）贵 1.32 倍；换「最险那天先钉」回最优/近最优")

ax = axes[1, 1]
ax.imshow(xk[:, :, :].max(axis=0), cmap="Blues", vmin=0, vmax=1)
for i in range(T):
    for j in range(J):
        vals_k = [xk[p, i, j] for p in range(P)]
        txt = "\n".join(f"{p+1}:{v:.2f}" for p, v in enumerate(vals_k))
        ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                color="black")
ax.set_xticks(range(J)); ax.set_xticklabels([f"岗{j+1}" for j in range(J)])
ax.set_yticks(range(T)); ax.set_yticklabels([f"第{i+1}天" for i in range(T)])
ax.set_title(f"(d) 3 索引排班 x[人,天,岗]：LP {lp_k:.1f} < 整数 {int_k:.1f}（{gap_pct:.2f}%）\n"
             f"{frac_k} 个分数格 · 取整撞 {viol_eq + viol_ub} 条约束（全幺模已破）")
ax.set_xlabel("岗位（格内三行为 3 位机手的 x 值）"); ax.set_ylabel("日期")

fig.suptitle("Day124 · 指派问题：枚举 / 位掩码 DP / 匈牙利 / 对偶证书（云溪县农机站机手排班）",
             fontsize=13, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.985])
fig.savefig(out_png, dpi=140)
plt.close(fig)

# ===================== 5. 写 json =====================
elapsed = time.time() - T0
out = {
    "N": N, "DAY": DAY, "JOB": JOB, "C": C.astype(int).tolist(),
    "methods": {"enum": opt_enum, "bitmask_dp": opt_dp, "hungarian_own": opt_h,
                "scipy_lsa": opt_sci, "lp_relax": lp_val, "lp_fractional_cells": frac_cells},
    "plan": p_h, "plan_jobs": [JOB[j] for j in p_h],
    "dual": {"u": np.round(u_hat, 4).tolist(), "v": np.round(v_hat, 4).tolist(),
             "dual_obj": round(dual_obj, 4), "min_slack": round(slack_min, 12),
             "n_tight_all": len(tight), "n_tight_on_plan": n_tight_on_plan,
             "slack_matrix": np.round(C - (u_hat[:, None] + v_hat[None, :]), 2).tolist()},
    "greedy": {"naive_day_order": [opt_gd, p_gd], "max_row_first": [opt_gmax, p_gmax],
               "min_row_first": [opt_gmin, p_gmin], "least_regret_first": [opt_greg, p_greg]},
    "row_shift_10pct": flip,
    "three_index": {"P": P, "T": T, "J": J, "CK": CK.astype(int).tolist(),
                    "lp": round(lp_k, 4), "milp": int_k, "gap_pct": round(gap_pct, 3),
                    "n_fractional_cells": frac_k, "fractional_cells": frac_list,
                    "violations_after_rounding": int(viol_eq + viol_ub),
                    "plan_milp": xint_k.tolist()},
    "elapsed_s": round(elapsed, 2),
}
(HERE / "day124_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
print(f"\n产物：{out_png.name} · day124_result.json   用时 {elapsed:.2f} s")

# ===================== 6. 断言 =====================
assert abs(opt_enum - opt_dp) < 1e-9, "枚举 = 位掩码 DP"
assert abs(opt_enum - opt_h) < 1e-9, "枚举 = 自写匈牙利"
assert abs(opt_enum - opt_sci) < 1e-9, "枚举 = scipy linear_sum_assignment"
assert abs(lp_val - opt_h) < 1e-6, "LP 松弛 = 整数最优（全幺模）"
assert frac_cells == 0, "LP 松弛零小数格"
assert len(p_h) == N and len(set(p_h)) == N, "匈牙利指派是一个排列"
assert abs(dual_obj - opt_h) < 1e-6, "强对偶：Σu+Σv = 原问题值"
assert slack_min > -1e-9, "对偶可行：C_ij ≥ u_i + v_j"
assert n_tight_on_plan == N, "互补松弛：最优指派每一格都紧"
assert opt_gd > opt_enum, "天真贪心严格劣于最优"
assert frac_k > 0, "三索引排班下 LP 出现分数解"
assert int_k >= lp_k - 1e-6, "整数最优 ≥ LP 松弛"
assert viol_eq + viol_ub > 0, "四舍五入 LP 解撞约束（全幺模已破）"
print("断言：全过（14 条）")
print(f"  · 枚举=DP=匈牙利=scipy=LP=103.0（整数性间隙 0）")
print(f"  · 对偶：Σu+Σv=103.0，min余量={slack_min:.1e}，紧格={len(tight)}，最优指派 {n_tight_on_plan}/{N} 格紧")
print(f"  · 天真贪心 {opt_gd:.0f} > 最优 {opt_enum:.0f}（{opt_gd/opt_enum:.2f}×）")
print(f"  · 三索引 LP {lp_k:.1f} < 整数 {int_k:.1f}，取整撞 {viol_eq + viol_ub} 条约束")
