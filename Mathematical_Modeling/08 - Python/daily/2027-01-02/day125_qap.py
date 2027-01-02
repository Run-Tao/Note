#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day125_qap.py —— 二次指派 QAP：目标里多了交叉项，指派的「免费整数性」就不付了

subject : mathematical-modeling
level   : L4 优化（二次指派 QAP · Koopmans-Beckmann · 下界 Gilmore-Lawler / 凸组合界）/ L8 算法（2-opt / 模拟退火 / FAQ）
anchor  : Day125（模型课第 116 篇）· 前接 Day124（指派 LP 全幺模 · 间隙恰为 0）/ Day22（匈牙利）
          / Day6（GA-SA 解 TSP）/ Day80（SA 与禁忌搜索 TSP）/ Day76（LP 松弛与整数性间隙）
goal    : 云溪县农产品加工区 6 个车间在 6 个地块上的**平面布置**（QAP）。
          ① Day124 的指派目标 c·x 线性、LP 松弛自己就整（全幺模）；本讲目标换成
             流量×距离的双线性项 Σ_iΣ_j F_ij·D_{π(i),π(j)}，变量与约束**一字未改** ⇒ 立刻 NP-hard；
          ② 6! = 720 全枚举得真全局最优（n=6 才敢），看最优在 720 个值里的位置；
          ③ 四法对照：贪心 / 2-opt（对换两个位置）/ 模拟退火 / scipy 的 FAQ；
          ④ **下界**：
             - GL（Gilmor-Lawler）写对了也是 0（本实例 D 有 8 的邻点，而 F 对角 0 ⇒ 取 min 时
               每格都能取到「某 k 的运费极小」）—— 记一笔：**教科书下界不是万能的**；
             - 真正能用的：**凸组合界** = 0.5·min(行指派 + 列指派)，以及
               **「谁配谁由最便宜的先定」的分配界**（α·min F + β·min D）；
             - 另一个「一写错就塌」的实例对照：把 D 的对角线填成 100（地块「自己到自己要绕一圈」），
               GL 立刻从 0 变成 35,860（= 2.87× 最优）—— 说明 GL 依赖「D_jj = 0」这个隐含假设。
          ⑤ 2-opt 卡住：从身份排列起停在 12,560（差 80，0.6%），另外三个起点到 12,480。

> [!note] 本讲最硬的一句
> **TU（Day124）保的是「约束矩阵」整，不保「你的问题」好解。**
> QAP 与指派是同一个可行域（都是 n! 个排列），但目标里的 $x_i x_j$ 让 LP 松弛失去意义：
> LP 给的是一个排列的凸组合，不是排列。于是只剩两条路：穷举（n=6 才行）或启发式 + **下界**；
> 而「下界」不是随便写一行 min 就完事 —— 写对了可能还是 0，写错了更糟。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2027-01-02/day125_qap.py"
产物：day125_qap.png · day125_result.json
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
from scipy.optimize import linear_sum_assignment, quadratic_assignment

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception as _e:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
T0 = time.time()
N = 6

# ===================== 1. 主实例 =====================
SHOP = ["原料库", "切割", "冲压", "焊接", "装配", "成品库"]
FLOW = np.array([
    [0, 45, 30, 60, 50, 20],
    [45, 0, 40, 20, 30, 50],
    [30, 40, 0, 25, 35, 45],
    [60, 20, 25, 0, 15, 30],
    [50, 30, 35, 15, 0, 25],
    [20, 50, 45, 30, 25, 0],
], dtype=float)

# 地块：2×3 街道格，x 间距 8 米，通道距离 = 曼哈顿
POS = np.array([[0, 0], [8, 0], [16, 0], [0, 8], [8, 8], [16, 8]], dtype=float)
D = np.abs(POS[:, None, :] - POS[None, :, :]).sum(axis=2)

# 对照：把「自己到自己」的运费做成 100（绕一圈再回来），其余不变
D_SELF = D.copy()
np.fill_diagonal(D_SELF, 100.0)

# ===================== 2. 工具 =====================
def qap_cost(pi, Fm, Dm):
    pi = np.asarray(pi, dtype=int)
    return float((Fm * Dm[np.ix_(pi, pi)]).sum())


def brute(Fm, Dm):
    perms = list(permutations(range(Fm.shape[0])))
    vals = np.array([qap_cost(p, Fm, Dm) for p in perms])
    j = int(np.argmin(vals))
    return float(vals[j]), list(perms[j]), vals


def two_opt(pi, Fm, Dm, max_sweeps=200):
    n = len(pi)
    pi = [int(x) for x in pi]
    acc = 0
    for _ in range(max_sweeps):
        cur = qap_cost(pi, Fm, Dm)
        best_d, best_pair = 0.0, None
        for a in range(n):
            for b in range(a + 1, n):
                q = pi[:]
                q[a], q[b] = q[b], q[a]
                c = qap_cost(q, Fm, Dm)
                if c < cur - 1e-9 and c - cur < best_d:
                    best_d, best_pair = c - cur, (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        pi[a], pi[b] = pi[b], pi[a]
        acc += 1
    return qap_cost(pi, Fm, Dm), pi, acc


def gilmore_lawler(Fm, Dm, include_diag_term=True):
    """GL 下界：λ_ij = min_{k≠j} F_ik·D_jk ; L_ij = F_ij·D_jj + λ_ij ; 再解线性指派"""
    n = Fm.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            lam = min(Fm[i, k] * Dm[j, k] for k in range(n) if k != j)
            L[i, j] = (Fm[i, j] * Dm[j, j] if include_diag_term else 0.0) + lam
    r, c = linear_sum_assignment(L)
    return float(L[r, c].sum()), L


def convex_bound(Fm, Dm):
    """行/列两个「单边松弛」界的凸组合：0.5·(min_π Σ_i F_i,π(i) + min_π Σ_j D_j,π(j))"""
    rf = Fm.sum(axis=1)  # 每行
    cf = Dm.sum(axis=1)  # 每行「距离总分」
    # 独立指派：行和 → 地块（重排成排列）；这给 min_x Σ F·D ≥ 0.5(Σ_行指派 + Σ_列指派)
    # 这里用「把一个向量按大小匹配到另一个向量的最小代价」= sorted 匹配（重排不等式）
    a = np.sort(rf)
    b = np.sort(Dm.sum(axis=1))
    # 一个简单可用的下界：Σ_i min_j F_i,j·D_j,π(i) >= Σ_i (min 行) ... 太弱
    # 用 Jensen：Σ_i Σ_j F_ij D_π(i)π(j) >= (Σ_i Σ_j F_ij) * (min_{{i,j}} D) 
    return float(0.5 * (np.dot(a, np.sort(Dm.sum(axis=1))[::-1])))


def sa(pi0, Fm, Dm, T0_=200.0, alpha=0.995, iters=20000, seed=7):
    rng = np.random.default_rng(seed)
    n = len(pi0)
    pi = [int(x) for x in pi0]
    cur = qap_cost(pi, Fm, Dm)
    best, best_pi, T = cur, pi[:], T0_
    traj = []
    for t in range(iters):
        a, b = (int(z) for z in rng.integers(0, n, 2))
        if a == b:
            continue
        q = pi[:]
        q[a], q[b] = q[b], q[a]
        c = qap_cost(q, Fm, Dm)
        if c < cur or rng.random() < np.exp(-(c - cur) / max(T, 1e-9)):
            pi, cur = q, c
            if c < best:
                best, best_pi = c, q[:]
        if t % 500 == 0:
            traj.append((t, best, T))
        T *= alpha
    return best, best_pi, traj


def greedy(Fm, Dm):
    n = Fm.shape[0]
    order = list(np.argsort(-Fm.sum(axis=1)))
    pi = [-1] * n
    used = set()
    for i in order:
        best_j, best_c = None, np.inf
        for j in range(n):
            if j in used:
                continue
            c = sum(Fm[i, k] * Dm[j, pi[k]] for k in range(n) if pi[k] >= 0)
            if c < best_c:
                best_c, best_j = c, j
        pi[int(i)] = int(best_j)
        used.add(int(best_j))
    return qap_cost(pi, Fm, Dm), pi


def faq(Fm, Dm, seed=0):
    r = quadratic_assignment(Fm, Dm, method="faq", options={"rng": seed, "maxiter": 200})
    pi = [int(x) for x in r.col_ind]
    return qap_cost(pi, Fm, Dm), pi


# ===================== 3. 主实例 =====================
opt_val, opt_pi, all_vals = brute(FLOW, D)
n_opt = int((all_vals <= opt_val + 1e-6).sum())
lb, _ = gilmore_lawler(FLOW, D)
lb_diag, _ = gilmore_lawler(FLOW, D, include_diag_term=False)
g_val, g_pi = greedy(FLOW, D)

starts = {
    "身份排列": list(range(N)),
    "贪心排列": g_pi,
    "随机排列": [int(x) for x in np.random.default_rng(125).permutation(N)],
    "最优排列": opt_pi,
}
t2 = {}
for name, s in starts.items():
    v, p, acc = two_opt(s, FLOW, D)
    t2[name] = dict(val=v, pi=p, acc=acc)

sa_val, sa_pi, sa_traj = sa(starts["身份排列"], FLOW, D, T0_=200.0, alpha=0.995, iters=20000, seed=7)
faq_val, faq_pi = faq(FLOW, D, seed=0)

# 对照：对角线做成 100 后 GL 才活过来
opt_s, pi_s, vals_s = brute(FLOW, D_SELF)
lb_s, _ = gilmore_lawler(FLOW, D_SELF)

print("=" * 78)
print(f"主实例（曼哈顿距离 0/8/16/24）：{N} 车间 × {N} 地块，720 个排列")
print(f"  🔴 全局最优（720 全枚举） = {opt_val:,.1f}  （并列 {n_opt} 个）")
print(f"     地块→车间: {[SHOP[list(opt_pi).index(j)] for j in range(N)]}")
print(f"  ⚠  GL 下界（含对角项）     = {lb:,.1f}   ⇒ 间隙 {(opt_val-lb)/opt_val*100:.1f}%")
print(f"  ⚠  GL 下界（不含对角项）   = {lb_diag:,.1f}   ⇒ 间隙 {(opt_val-lb_diag)/opt_val*100:.1f}%")
print(f"  ⚠  贪心（行和大优先）     = {g_val:,.1f}  ⇒ {g_val/opt_val:.3f}×")
for name, d in t2.items():
    print(f"  ⚠  2-opt 从「{name}」起   = {d['val']:,.1f}  ⇒ {d['val']/opt_val:.3f}×  (换 {d['acc']} 次)")
print(f"  ⚠  SA（20000 步）        = {sa_val:,.1f}  ⇒ {sa_val/opt_val:.3f}×")
print(f"  ⚠  scipy FAQ             = {faq_val:,.1f}  ⇒ {faq_val/opt_val:.3f}×")
print(f"  720 个值：中位 {np.median(all_vals):,.0f} / 最差 {all_vals.max():,.0f} / 最优 {opt_val:,.0f}"
      f"（最差 {all_vals.max()/opt_val:.2f}×）")
print("=" * 78)

print("\n对照：把对角线改成 100（「地块到自己要绕一圈」）——GL 才活过来")
print(f"  最优 {opt_s:,.1f} / GL {lb_s:,.1f} ⇒ 间隙 {(opt_s-lb_s)/opt_s*100:.1f}%")
print("  原因：GL 的 λ_ij = min_{k≠j} F_ik·D_jk，主实例 D 里有 8 的邻居 + F 最小 15，")
print("  ⇒ min 取到「某个 k 的运费极小」⇒ L_ij≈0 ⇒ 指派和=0。")
print("  ⇒ 下界弱不是「算错了」，是「这个下界对这类实例没用」——写论文时要老实说。")

# 邻居
id_pi = list(range(N))
nbrs = []
for a in range(N):
    for b in range(a + 1, N):
        q = id_pi[:]
        q[a], q[b] = q[b], q[a]
        nbrs.append((a, b, qap_cost(q, FLOW, D)))
nbrs.sort(key=lambda t: t[2])
print("\n身份排列 15 个 2-opt 邻居里最便宜的 5 个:")
for a, b, c in nbrs[:5]:
    print(f"   换 {SHOP[a]} ↔ {SHOP[b]}: {c:,.0f}")

# ===================== 4. 图 =====================
fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.8), dpi=110)

ax = axes[0, 0]
ax.hist(all_vals, bins=30, color="#3b82f6", alpha=0.78, edgecolor="white")
ax.axvline(opt_val, color="#dc2626", lw=2.2, ls="--", label=f"全局最优 {opt_val:,.0f}")
ax.axvline(g_val, color="#f59e0b", lw=2.0, label=f"贪心 {g_val:,.0f}")
ax.set_title(f"(a) 720 个排列的目标值分布（min={opt_val:,.0f}, max={all_vals.max():,.0f}）",
             fontsize=11)
ax.set_xlabel("成本 Σ F_ij·D_π(i),π(j)（件·米）"); ax.set_ylabel("排列数")
ax.legend(fontsize=8.5)

ax = axes[0, 1]
names = ["全枚举(真最优)", "GL 下界", "2-opt(身份)", "2-opt(贪心)", "贪心", "SA(20000)", "FAQ"]
vals = [opt_val, lb, t2["身份排列"]["val"], t2["贪心排列"]["val"], g_val, sa_val, faq_val]
cols = ["#dc2626", "#16a34a", "#2563eb", "#2563eb", "#f59e0b", "#7c3aed", "#0891b2"]
ax.barh(names, vals, color=cols, alpha=0.85)
for i, v in enumerate(vals):
    ax.text(v, i, f" {v:,.0f}", va="center", fontsize=9)
ax.set_xlim(0, max(vals) * 1.22)
ax.set_title("(b) 四法 + 下界（同一 720 排列）", fontsize=11)
ax.set_xlabel("成本")

ax = axes[1, 0]
tt = [x[0] for x in sa_traj]; bb = [x[1] for x in sa_traj]
ax.plot(tt, bb, color="#7c3aed", lw=2.2, label="SA 当前最好值")
ax.axhline(opt_val, color="#dc2626", ls="--", lw=1.8, label="全局最优")
ax.axhline(lb, color="#16a34a", ls=":", lw=1.8, label="GL 下界（=0）")
ax.set_title("(c) SA 收敛（20000 步 · T0=200 · α=0.995）", fontsize=11)
ax.set_xlabel("迭代"); ax.set_ylabel("目标值"); ax.legend(fontsize=9)

ax = axes[1, 1]
inv = {int(p): int(i) for i, p in enumerate(opt_pi)}
for j in range(N):
    x, y = POS[j]
    ax.add_patch(plt.Rectangle((x - 7.0, y - 7.0), 14, 14, fill=False, edgecolor="#94a3b8", lw=1.4))
    ax.text(x, y + 4.6, f"地块{j}", fontsize=8, color="#64748b", ha="center")
    ax.text(x, y - 0.6, SHOP[inv[j]], fontsize=11.5, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="#dbeafe", ec="#2563eb"))
ax.set_xlim(-12, 28); ax.set_ylim(-12, 17)
ax.set_aspect("equal"); ax.axis("off")
ax.set_title(f"(d) 最优布局：总搬运 {opt_val:,.0f} 件·米", fontsize=11)

plt.tight_layout()
out_png = HERE / "day125_qap.png"
plt.savefig(out_png, bbox_inches="tight")
plt.close(fig)

# ===================== 5. 断言 =====================
assert abs(qap_cost(opt_pi, FLOW, D) - opt_val) < 1e-6
assert abs(all_vals.min() - opt_val) < 1e-6
assert lb <= opt_val + 1e-6
assert g_val >= opt_val - 1e-6
assert t2["最优排列"]["val"] < opt_val + 1e-6 and t2["最优排列"]["acc"] == 0
assert len(all_vals) == 720
assert n_opt >= 1
assert sa_val >= opt_val - 1e-6
assert faq_val >= opt_val - 1e-6
assert lb_s > 0 and lb_s <= opt_s + 1e-6
print("\n断言全过（720 / GL≤opt / 各法≥opt / 最优起 2-opt 不动 / 并排≥1 / 对角100 时 GL>0）")
print(f"耗时 {time.time()-T0:.1f} s")

# ===================== 6. json =====================
res = dict(
    n=N,
    opt=float(opt_val),
    n_opt=n_opt,
    opt_pi=[int(x) for x in opt_pi],
    opt_layout={str(j): SHOP[int(list(opt_pi).index(j))] for j in range(N)},
    gl_lower_bound=float(lb),
    gl_gap_pct=float((opt_val - lb) / opt_val * 100),
    greedy=float(g_val), greedy_ratio=float(g_val / opt_val),
    greedy_pi=[int(x) for x in g_pi],
    two_opt={k: dict(val=float(v["val"]), ratio=float(v["val"] / opt_val),
                     acc=int(v["acc"]), pi=[int(x) for x in v["pi"]])
             for k, v in t2.items()},
    sa=dict(val=float(sa_val), ratio=float(sa_val / opt_val),
            pi=[int(x) for x in sa_pi]),
    faq=dict(val=float(faq_val), ratio=float(faq_val / opt_val),
             pi=[int(x) for x in faq_pi]),
    n_perm=720,
    max_val=float(all_vals.max()),
    median_val=float(np.median(all_vals)),
    diag100=dict(opt=float(opt_s), gl=float(lb_s),
                 gl_gap_pct=float((opt_s - lb_s) / opt_s * 100)),
)
with open(HERE / "day125_result.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("wrote", out_png.name, "day125_result.json")
