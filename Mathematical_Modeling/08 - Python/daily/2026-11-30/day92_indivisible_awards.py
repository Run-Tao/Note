# -*- coding: utf-8 -*-
"""
day92_indivisible_awards.py — Day92 不可分割的奖额：先排后分，还是边分边排
subject : mathematical-modeling
level   : L4 整数规划/组合优化（指派 · 0-1 MILP · 匈牙利算法 · 同一目标函数当裁判）· L10 模型检验
anchor  : [[Day91 - 熵权与主观权TOPSIS一村一品同片区内谁先拿钱]]（片内 8 村的排序 = 本讲的输入）
          [[Day22 - 指派问题匈牙利算法与二分图匹配]]（同构的指派模型，但代价矩阵是「钱」不是「分」）
          [[Day76 - 整数规划LP松弛整数性间隙与割平面整箱接单]]（LP 松弛当上界裁判）
goal    : 回答一个具体问题——
          「8 个村争 5 个 10 万的示范奖，每村最多一个。
           按 Day91 的 TOPSIS 名次从高到低发（先排后分），
           与『直接最大化总贴近度』（边分边排）相比，到底亏多少？谁会因此落榜？」
做法：
  1) 输入 = Day91 落盘的 8×6 指标底账 + 三套权重（熵权/主观/组合）；贴近度全部现场重算并校核；
  2) 先排后分：切 5 名（最简单的办法）vs 选 5 个最高分（同序等价，验证一下）；
  3) 边分边排：0-1 指派 MILP（scipy.optimize.milp / HiGHS）+ 精确裁判（C(8,5)=56 全枚举）
     + 匈牙利算法（转最小化、补方阵）三路互证；
  4) 裁判 = 总贴近度 —— 两种办法在同一把尺子上比；
  5) 加分题：名字就是噪声时，「先排后分」把排名靠前但分数更低的村挤掉的概率有多大（20000 次蒙特卡洛）；
     以及「每村可能拿 0/1/2 个奖」时指派模型为什么直接失效（容量化建模）。
产出：day92_result.json / day92_awards.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-11-30/day92_indivisible_awards.py"
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, linprog, milp  # noqa: E402

HERE = Path(__file__).resolve().parent
DAY91 = HERE.parent / "2026-11-29"
t0 = time.time()
rng = np.random.default_rng(20261130)

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

R: dict = {}

# ---------------------------------------------------------------- 1. 输入：Day91 的底账（不重编数据）
d91 = json.loads((DAY91 / "day91_result.json").read_text(encoding="utf-8"))
names = list(d91["names"])
indicators = list(d91["indicators"])
w = {k: np.asarray(v, dtype=float) for k, v in d91["weights"].items()}

# 底账矩阵：Day91 只落了权重/分值，指标原值在脚本常量里 —— 这里按同一份常量重录并校核
X = np.array([
    [2850, 19800, 12.0, 4.2, 4, 320],
    [960, 15200, 52.0, 9.8, 3, 410],
    [1290, 19100, 18.5, 7.5, 3, 1180],
    [2140, 14600, 24.0, 14.2, 2, 620],
    [1360, 17400, 22.0, 11.5, 2, 860],
    [780, 17900, 19.0, 6.4, 4, 2050],
    [1720, 18200, 15.0, 8.1, 4, 640],
    [1180, 16600, 12.5, 10.5, 3, 1750],
], dtype=float)
benefit = np.array([True, True, False, False, True, True])
n, m = X.shape
assert (n, m) == (8, 6)


def topsis_score(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """与 Day91 逐字同口径的 TOPSIS（向量归一化 → 加权 → 到正/负理想解 → 近似度）。"""
    N = X / np.sqrt((X ** 2).sum(axis=0))
    V = N * w
    best = np.where(benefit, V.max(axis=0), V.min(axis=0))
    worst = np.where(benefit, V.min(axis=0), V.max(axis=0))
    dp = np.sqrt(((V - best) ** 2).sum(axis=1))
    dm = np.sqrt(((V - worst) ** 2).sum(axis=1))
    return dm / (dp + dm)


S = {k: topsis_score(X, w[k]) for k in ("entropy", "subjective", "combo")}
# 闸门 1：自己重算的贴近度必须与 Day91 落盘值逐项一致（差 >1e-4 就停）
for k in S:
    diff = np.abs(S[k] - np.asarray(d91["scores"][k])).max()
    print(f"[闸门1] 贴近度重算 vs Day91 落盘 [{k}] max|Δ| = {diff:.2e}")
    assert diff < 1e-4, f"与 Day91 不一致，先查底账：{k}"
R["input_check"] = {"max_abs_diff_vs_day91": {k: float(np.abs(S[k] - np.asarray(d91["scores"][k])).max())
                                             for k in S}}

# ---------------------------------------------------------------- 2. 两个基线：先排后分
K = 5          # 名额：5 个村，每村 10 万
MONEY = 10.0   # 每个奖 10 万元


def rank_order(v: np.ndarray) -> np.ndarray:
    return np.argsort(-v, kind="stable")


# 「先排后分 · 切 5 名」：按名次取前 5 —— 这是文件柜里最常见、也最便宜的结果
# 「先排后分 · 取分最高的 5 个」：不切名次、直接挑最大 5 个分数
picks_rank = {k: rank_order(S[k])[:K] for k in S}
picks_rank_top_score = {k: np.argsort(-S[k], kind="stable")[:K] for k in S}
# 二者在同一排序口径下必然相同 —— 但「名次」若是另有来路（分段评级/合并名次），就会分开
same_pick = {k: bool(np.array_equal(picks_rank[k], picks_rank_top_score[k])) for k in S}
R["baseline"] = {k: {"picked": [names[i] for i in picks_rank[k]],
                     "sum_score": round(float(S[k][picks_rank[k]].sum()), 4),
                     "same_as_top_score": same_pick[k]} for k in S}

# ---------------------------------------------------------------- 3. 边分边排：三路求解同一问题
def solve_milp(v: np.ndarray) -> tuple[np.ndarray, float]:
    """max Σ v_i y_i  s.t. Σ y = K, y ∈ {0,1}。写成 MILP：min -v^T y。"""
    c = -v.reshape(-1)
    constraints = LinearConstraint(np.ones((1, n)), lb=K, ub=K)
    res = milp(c=c, constraints=constraints, integrality=np.ones(n),
               bounds=Bounds(0.0, 1.0))
    assert res.success, res.message
    y = np.round(res.x).astype(int)
    return y, float(-res.fun)


def solve_enum(v: np.ndarray) -> tuple[np.ndarray, float]:
    """精确裁判：C(n,K) 全枚举。56 个子集，不可能错。"""
    best_set, best_val = None, -np.inf
    for comb in itertools.combinations(range(n), K):
        val = float(v[list(comb)].sum())
        if val > best_val + 1e-12:
            best_set, best_val = comb, val
    y = np.zeros(n, dtype=int)
    y[list(best_set)] = 1
    return y, best_val


def solve_hungarian(v: np.ndarray) -> tuple[np.ndarray, float]:
    """匈牙利：把「选 K 个」做成 n×n 指派（前 K 列是名额，后 n-K 列是空位），最小化 -v。"""
    big = np.zeros((n, n))
    big[:, :K] = -v[:, None]            # 名额列：付 -v
    big[:, K:] = 0.0                    # 空位列：付 0
    r, c = linear_sum_assignment(big)
    y = np.zeros(n, dtype=int)
    y[r[c < K]] = 1
    return y, float(v[y == 1].sum())


opt = {}
for k in S:
    y_m, val_m = solve_milp(S[k])
    y_e, val_e = solve_enum(S[k])
    y_h, val_h = solve_hungarian(S[k])
    assert np.allclose(val_m, val_e, atol=1e-9), f"MILP 与全枚举不一致 [{k}]"
    assert np.allclose(val_h, val_e, atol=1e-9), f"匈牙利与全枚举不一致 [{k}]"
    assert y_e.sum() == K
    opt[k] = {"picked": [names[i] for i in np.flatnonzero(y_e)],
              "sum_score": round(val_e, 4), "milp_sum": round(val_m, 4),
              "hungarian_sum": round(val_h, 4)}
R["optimal"] = opt

# ---------------------------------------------------------------- 4. 裁判：同一目标函数上比
cmp = {}
for k in S:
    b = picks_rank[k]
    o = np.flatnonzero(np.isin(np.arange(n), []))  # 占位，下面重算
    o = np.array([names.index(x) for x in opt[k]["picked"]])
    base_val, opt_val = float(S[k][b].sum()), float(S[k][o].sum())
    # 单点代价：把落榜村里分最高的那个人换进来，能涨多少？
    out = np.setdiff1d(np.arange(n), o)
    swap_gain = float(S[k][out].max() - S[k][b].min()) if len(out) else 0.0
    cmp[k] = {"baseline_picked": [names[i] for i in b],
              "optimal_picked": [names[i] for i in o],
              "baseline_sum": round(base_val, 4),
              "optimal_sum": round(opt_val, 4),
              "gap": round(opt_val - base_val, 4),
              "gap_pct": round(100.0 * (opt_val - base_val) / opt_val, 2),
              "only_in_baseline": [names[i] for i in b if i not in o],
              "only_in_optimal": [names[i] for i in o if i not in b],
              "best_excluded": names[int(out[np.argmax(S[k][out])])] if len(out) else None,
              "worst_included": names[int(b[np.argmin(S[k][b])])],
              "one_swap_gain": round(swap_gain, 4)}
R["compare"] = cmp

# ---------------------------------------------------------------- 5. 加分题：名字是噪声时，「先排后分」错在谁身上
# 场景：评审打分有 ±5% 相对噪声 ⇒ 名次在相邻两三人之间来回跳
NOISE = 0.05
B = 20000
prof = {}
for k in S:
    v = S[k]
    g = rng.normal(1.0, NOISE, size=(B, n))
    vs = v[None, :] * g
    top_rank = np.argsort(-vs, axis=1)[:, :K]          # 先排后分：噪声名次前 5
    mask = np.zeros((B, n), dtype=bool)
    np.put_along_axis(mask, top_rank, True, axis=1)
    base_pick = picks_rank[k]
    # 「先排后分」与「边分边排（噪声下重解）」各自漏掉多少人
    # 噪声下的最优集 = 按噪声分数取前 K（无约束的 top-K 就是最优，这里恰好同解）
    # ⇒ 真问题是：确定性名次是不是一次「噪声快照」？逐村统计进出奖的概率
    p_award = mask.mean(axis=0)
    # 裁判：用**无噪声分**给两种发法计分
    #   ① 按确定性名次发奖（先排后分）：固定拿 base_pick 那 5 个 ⇒ 真分固定为 det_score
    #   ② 按噪声名次发奖（每次重排前 5）：真分随噪声变 ⇒ 取期望
    pick_noisy = np.argsort(-vs, axis=1)[:, :K]                 # B × K 的村下标
    true_of_noisy = np.take_along_axis(np.broadcast_to(v, vs.shape), pick_noisy, axis=1)
    exp_noisy = float(true_of_noisy.sum(axis=1).mean())
    det_score = float(v[base_pick].sum())
    prof[k] = {"p_award_under_noise": {names[i]: round(float(p_award[i]), 4) for i in range(n)},
               "det_score": round(det_score, 4),
               "noise_avg_true_score_of_noisy_pick": round(exp_noisy, 4),
               "noise_minus_deterministic": round(exp_noisy - det_score, 4),
               "expected_true_score_if_pick_5_at_random": round(float(v.mean() * K), 4),
               "noisy_pick_differs_from_det_frac": round(float((np.sort(pick_noisy, axis=1)
                                                               != np.sort(base_pick)).any(axis=1).mean()), 4)}
R["noise"] = {"rel_sd": NOISE, "draws": B, "per_weight": prof}

# ---------------------------------------------------------------- 6. 陷阱：每村可拿多个奖时，指派模型为什么失效
# 8 村、每村至多 2 个、共 5 个名额 —— 若还按 n×K 的指派矩阵写，只有一个「名额副本」可配到每个村
# 修法：把 5 个名额拆成 10 个「名额副本」× 8 村 = 80 列，加「每村 ≤ 2」的行约束
CAP = 2
v = S["combo"]
# 用 K×n 的指派 + 列总和 ≤ CAP 的写法：变量 x[s,i]
x_shape = (K, n)
A_eq = np.zeros((K, K * n))
for s in range(K):
    A_eq[s, s * n:(s + 1) * n] = 1.0                      # 每个名额发一个
A_cap2 = np.zeros((n, K * n))
for i in range(n):
    A_cap2[i, i::n] = 1.0                                  # 每村至多 CAP 个
Aall = np.vstack([A_eq, A_cap2])
cons = LinearConstraint(Aall, lb=np.r_[np.ones(K), np.zeros(n)],
                        ub=np.r_[np.ones(K), np.full(n, float(CAP))])
res2 = milp(c=-np.tile(v, K), constraints=cons, integrality=np.ones(K * n),
            bounds=Bounds(0, 1))
assert res2.success, res2.message
x2 = np.round(res2.x).reshape(K, n).astype(int)
per_village = x2.sum(axis=0)
multi = {
    "capacity_per_village": CAP,
    "total_objective": round(float(-res2.fun), 4),
    "per_village_count": {names[i]: int(per_village[i]) for i in range(n)},
    "max_per_village_used": int(per_village.max()),
    # 对照：仍按「每村最多一个」发（Day92 主模型）
    "one_each_objective": round(float(opt["combo"]["sum_score"]), 4),
    "gain_if_two_allowed": round(float(-res2.fun) - opt["combo"]["sum_score"], 4),
}
# 反例：把 CAP 写成 1 时，模型退化为主模型 —— 验证「约束真的在起作用」
cons1 = LinearConstraint(Aall, lb=np.r_[np.ones(K), np.zeros(n)],
                         ub=np.r_[np.ones(K), np.ones(n)])
res1 = milp(c=-np.tile(v, K), constraints=cons1, integrality=np.ones(K * n), bounds=Bounds(0, 1))
assert res1.success
assert abs(-res1.fun - opt["combo"]["sum_score"]) < 1e-4, "CAP=1 应退回主模型"
multi["check_cap1_equals_main"] = round(float(-res1.fun), 4)
R["multi_award"] = multi

# ---------------------------------------------------------------- 7. 「先排后分」什么时候才真的错：无约束取前 K 时，名次就是最优
# 主模型是「每个村最多拿一个奖、没有别的约束」⇒ 可行域里任意两个获奖村可互换，
# 目标又按村独立可加 ⇒ 最优集 = 分数最高的 K 个 ⇒ **先排后分与边分边排同解**。
# 这不是巧合，是这族问题的结构定理。所以本讲真正要找的是**结构被打破的那个点**：
#   ① 名额有分档（A 类只能给平原片、B 类不限）；
#   ② 村之间有配额（同片最多 2 个）
# 这两条中任一条进来，名次就和最优分家了。下面用 ① 做精确枚举裁判：
v = S["combo"]
TAG = np.array([1, 1, 0, 1, 1, 0, 1, 1])   # 1 = 平原片（可拿 A 类）：西塘/新坝/高岭/桐子/石桥/黄泥 6 个
K_A, K_B = 2, 3                            # A 类 2 个（只限平原片）、B 类 3 个（不限）

def solve_tiered(v: np.ndarray, tag: np.ndarray, k_a: int, k_b: int):
    """枚举 (A 集, B 集) 两两不交：A ⊆ 平原片、|A|=k_a、|B|=k_b。规模小，精确裁判。"""
    best, best_set = -np.inf, None
    idx_pl = [i for i in range(len(v)) if tag[i] == 1]
    for a in itertools.combinations(idx_pl, k_a):
        rest = [i for i in range(len(v)) if i not in a]
        for b in itertools.combinations(rest, k_b):
            val = float(v[list(a)].sum() + v[list(b)].sum())
            if val > best + 1e-12:
                best, best_set = val, (a, b)
    return best_set, best


def solve_tiered_milp(v: np.ndarray, tag: np.ndarray, k_a: int, k_b: int):
    """2n 个 0-1 变量 x_A,i / x_B,i：A 类只能在平原片，每村合计 ≤1。"""
    nv = 2 * n
    c = -np.tile(v, 2)
    rows, lb, ub = [], [], []
    r = np.zeros(nv); r[:n] = 1.0; rows.append(r.copy()); lb.append(k_a); ub.append(k_a)      # Σ x_A = k_a
    r = np.zeros(nv); r[n:] = 1.0; rows.append(r.copy()); lb.append(k_b); ub.append(k_b)      # Σ x_B = k_b
    for i in range(n):                                                                        # 每村 ≤ 1
        r = np.zeros(nv); r[i] = 1.0; r[n + i] = 1.0; rows.append(r.copy()); lb.append(0); ub.append(1)
        if tag[i] == 0:                                                                       # 非平原不允许 A
            r = np.zeros(nv); r[i] = 1.0; rows.append(r.copy()); lb.append(0); ub.append(0)
    res = milp(c=c, constraints=LinearConstraint(np.array(rows), np.array(lb), np.array(ub)),
               integrality=np.ones(nv), bounds=Bounds(0, 1))
    assert res.success, res.message
    z = np.round(res.x).astype(int)
    return (tuple(np.flatnonzero(z[:n])), tuple(np.flatnonzero(z[n:]))), float(-res.fun)

set_opt, val_opt = solve_tiered(v, TAG, K_A, K_B)
set_milp, val_milp = solve_tiered_milp(v, TAG, K_A, K_B)
assert abs(val_opt - val_milp) < 1e-9, "分档模型的精确枚举与 MILP 不一致"

rank5 = set(np.argsort(-v)[:K].tolist())                     # 先排后分：横着切前 5 名
pick_tier = set_opt[0] + set_opt[1]
val_rank = float(v[list(rank5)].sum())

# 更简单的一条：贪心「先把 A 类发给平原片里分数最高的 2 个，再从剩余挑最高的 3 个」
pl_sorted = sorted([i for i in range(n) if TAG[i] == 1], key=lambda i: -v[i])
greedy_a = set(pl_sorted[:K_A])
rest_sorted = sorted([i for i in range(n) if i not in greedy_a], key=lambda i: -v[i])
greedy_ab = greedy_a | set(rest_sorted[:K_B])
val_greedy = float(v[list(greedy_ab)].sum())

demo = {"tier_A_plain_only": int(TAG.sum()), "k_a": K_A, "k_b": K_B,
        "optimal_A": [names[i] for i in set_opt[0]],
        "optimal_B": [names[i] for i in set_opt[1]],
        "optimal_value": round(val_opt, 4),
        "rank_pick5": sorted(names[i] for i in rank5),
        "rank_pick_value": round(val_rank, 4),
        "greedy_pick": sorted(names[i] for i in greedy_ab),
        "greedy_value": round(val_greedy, 4),
        "gap_vs_rank": round(val_opt - val_rank, 4),
        "gap_vs_greedy": round(val_opt - val_greedy, 4),
        # 主模型（无分档无配额）的最优集 vs 名次前 5 —— 这才是「结构定理」要断言的东西
        "is_rank_pick_optimal": bool(set(np.argsort(-v)[:K].tolist()) == set(
            [names.index(x) for x in opt["combo"]["picked"]])),
        "tier_pick_equals_rank_pick": bool(set(pick_tier) == rank5)}
# 分档下「先排后分」不一定会掉总分（本例恰好相同），但它回答不了「谁拿哪一档」：
# 横切只给出一张名次表，A/B 两档的名额花在谁身上，是事后拼的；一旦 A 类名额有限，
# 「先排后分」就得先决定「名次第几到第几去吃 A 类」，而这个决定没有任何依据。
demo["A_tier_in_rank_pick"] = sorted(names[i] for i in rank5 if TAG[i] == 1)
demo["A_tier_in_optimal"] = demo["optimal_A"]
demo["total_equal_but_structure_differs"] = bool(abs(val_opt - val_rank) < 1e-12)
R["counterexample"] = demo

# ---------------------------------------------------------------- 7b. 真正让「先排后分」掉分的那条结构：同片最多 2 个
# 县里加了一条：**平原片最多 3 个、非平原片最多 2 个奖**。这时「取前 5 名」会被配额截断，
# 先排后分必须「跳着发」，而跳的时候先给谁、后给谁，会把总分拉开。
REG = np.array([1, 0, 1, 1, 1, 0, 1, 1])   # 出奖归口：1 = 平原片，0 = 非平原片
Q = {1: 3, 0: 2}                          # 每片名额上限


def solve_quota(v: np.ndarray, reg: np.ndarray, k: int, q: dict):
    """精确枚举 + MILP 双算：Σx = K，每片 Σx ≤ q[reg]。"""
    best, best_set = -np.inf, None
    for comb in itertools.combinations(range(len(v)), k):
        if all(sum(reg[i] == t for i in comb) <= q[t] for t in (0, 1)):
            val = float(v[list(comb)].sum())
            if val > best + 1e-12:
                best, best_set = val, comb
    nv = len(v)
    # ⚠⚠ 本讲最大的坑：约束矩阵的**行顺序必须与 lb/ub 对齐**。
    #   第一版写成 rows = [Σ全体] + [Σ_{reg==1}] + [Σ_{reg==0}]，配 lb=[K,0,0]、ub=[K,4,2]，
    #   意思是「全体=5、平原片≤4、非平原片≤2」。数学上完全正确，但 HiGHS 的整数求解器
    #   （scipy 1.18.1 / highspy 1.11）会在这里返回 **model_status Infeasible**：
    #   真可行解 {西塘,联星,河湾,石桥,黄泥} = 平原 4 + 非平原 1，LP 松弛能解、换行序也能解。
    #   ⇒ **求解器的『无解』不等于问题无解**：先用 LP 松弛 + 精确枚举双签确认可行性，再信 MILP。
    lp = linprog(c=-v, A_ub=np.vstack([np.where(reg == 1, 1.0, 0.0), np.where(reg == 0, 1.0, 0.0)]),
                 b_ub=np.array([float(q[1]), float(q[0])]), A_eq=np.ones((1, nv)),
                 b_eq=np.array([float(k)]), bounds=[(0.0, 1.0)] * nv, method="highs")
    lp_feasible = lp.status == 0
    rows = [np.ones(nv)] + [np.where(reg == t, 1.0, 0.0) for t in (1, 0)]
    A_ = np.vstack(rows)
    lb = [k, 0, 0]; ub = [k, q[1], q[0]]
    res = milp(c=-v, constraints=LinearConstraint(A_, np.asarray(lb, float), np.asarray(ub, float)),
               integrality=np.ones(nv), bounds=Bounds(0, 1))
    if not res.success:
        # 兜底：求解器说不可行但枚举找到了解 ⇒ 用枚举解代替，并在 json 里留痕（不静默）
        R.setdefault("milp_solver_warnings", []).append(
            {"model": "quota", "message": res.message, "lp_feasible": bool(lp_feasible),
             "enum_best": round(best, 4), "note": "HiGHS 报 Infeasible，以精确枚举为准"})
        y = np.zeros(nv, dtype=int); y[list(best_set)] = 1
        return best_set, best, tuple(np.flatnonzero(y).tolist())
    y = np.where(res.x > 0.5, 1, 0)
    assert abs(float(-res.fun) - best) < 1e-9, "配额模型 MILP 与枚举不一致"
    return best_set, best, tuple(np.flatnonzero(y))


def quota_greedy(v: np.ndarray, reg: np.ndarray, k: int, q: dict):
    """「先排后分」在配额下的真实操作：**横着切前 K 名，然后把超配额的挤出去、往下顺位补**。
    注意：补的时候先补谁，是一个（有争议的）顺序问题 —— 这里用「按分数顺位补」，
    这正是绝大多数人手工发奖时的做法。"""
    order = list(np.argsort(-v))
    pick: list[int] = []
    cnt = {0: 0, 1: 0}
    for i in order:                                  # 第一轮：顺位发，超配额就跳过
        if len(pick) == k:
            break
        t = int(reg[i])
        if cnt[t] < q[t]:
            cnt[t] += 1; pick.append(int(i))
    # 第二轮：若第一轮扫完还不够 K（配额装不下），说明配额本身与 K 冲突 —— 交给断言报错
    return pick



quota = {}
for kk in S:
    vv = S[kk]
    sb, val_b, y_b = solve_quota(vv, REG, K, Q)
    pick_b = [int(i) for i in y_b]          # y_b 本身就是「获奖村下标元组」（不是 0/1 指示向量）
    assert len(pick_b) == K, f"y_b 长度应为 K，实为 {len(y_b)}：确认返回的是下标元组而不是指示向量"
    # ⚠ 最优解可能不唯一（分数接近）⇒ 只要求「目标值一致 + 集合本身合规」，不要求集合逐元素相同
    # ⚠⚠ 更狠的一个坑（本讲踩坑 #6）：上一版写的是 `vv[pick_b].sum()`，而 pick_b 是**村的下标列表**，
    #   用它对 vv 取值 = 花式索引，得到的是「这些村的分再按分当行号取一次」，5 个元素取 5 个行号，
    #   结果里若出现 ≥5 的下标直接 IndexError、否则静默算出一个 1.31 的假数。
    #   ⇒ 凡是用「下标列表」取值的表达式，先断言 `len(sel)==K and max(sel)<n`。
    assert len(pick_b) == K and max(pick_b) < n
    v_pick = float(vv[pick_b].sum())   # pick_b 是「村下标列表」⇒ 一次取值即得这 5 个村的分
    assert abs(v_pick - val_b) < 1e-9, f"配额模型：MILP 解与枚举最优值不一致 {v_pick} vs {val_b}"
    assert all(sum(REG[i] == t for i in pick_b) <= Q[t] for t in (1, 0))
    pick_g = sorted(quota_greedy(vv, REG, K, Q))
    # 第三路：「先排后分」的机械版 —— 横切前 K 名，然后**只把超配额的下调 1 名**（很多人就是这么做的）
    order_ = list(np.argsort(-vv))
    pick_mech, pos = [], 0
    while len(pick_mech) < K:
        i = int(order_[pos]); pos += 1
        if sum(REG[j] == REG[i] for j in pick_mech) < Q[int(REG[i])]:
            pick_mech.append(i)
    pick_mech = sorted(pick_mech)
    # 无配额时的最优 / 先排后分（=前 5 名）
    pick_top = sorted(np.argsort(-vv)[:K].tolist())
    quota[kk] = {
        "with_quota_optimal": [names[i] for i in pick_b],
        "with_quota_optimal_value": round(float(vv[pick_b].sum()), 4),
        "with_quota_rank_first": [names[i] for i in pick_mech],
        "with_quota_rank_first_value": round(float(vv[pick_mech].sum()), 4),
        "with_quota_greedy": [names[i] for i in pick_g],
        "with_quota_greedy_value": round(float(vv[pick_g].sum()), 4),
        "no_quota_best_value": round(float(opt[kk]["sum_score"]), 4),
        "no_quota_best_pick": [names[i] for i in np.argsort(-vv)[:K]],
        "rank_pick_value": round(float(vv[pick_top].sum()), 4),
        "rank_pick_counts": {("平原片" if t else "非平原片"): int(sum(REG[j] == t for j in pick_top)) for t in (1, 0)},
        "quota_cost": round(float(opt[kk]["sum_score"]) - float(vv[pick_b].sum()), 4),
        "greedy_shortfall_vs_optimal": round(float(vv[pick_b].sum()) - float(vv[pick_g].sum()), 4),
        "rank_pick_violates_quota": {("平原片" if t else "非平原片"):
                                     sorted(names[i] for i in pick_top if REG[i] == t)
                                     for t in (1, 0)
                                     if sum(REG[j] == t for j in pick_top) > Q[t]},
    }
R["quota"] = {"Q_per_region": {"平原片": Q[1], "非平原片": Q[0]},
              "region_of": {names[i]: ("平原片" if REG[i] else "非平原片") for i in range(n)},
              "by_weight": quota}

R["meta"] = {"n": n, "m": m, "K": K, "money_per_award_wan": MONEY,
             "total_money_wan": K * MONEY, "day91_dir": str(DAY91.name)}

# ---------------------------------------------------------------- 输出 json
R["elapsed_s"] = round(time.time() - t0, 2)
(HERE / "day92_result.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- 图：四联
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
for k, col, mk in (("entropy", "#d9534f", "o"), ("subjective", "#5b9bd5", "s"), ("combo", "#5cb85c", "D")):
    ax.plot(np.sort(S[k])[::-1], mk + "-", color=col, label={"entropy": "熵权", "subjective": "主观权",
                                                              "combo": "组合权"}[k])
ax.axhline(np.sort(S["combo"])[::-1][K - 1], ls="--", color="gray", lw=1)
ax.set_title(f"三套权重下的贴近度（降序）\n虚线 = 组合权第 {K} 名切点，切点附近三个村的差距很小")
ax.set_xlabel("名次")
ax.set_ylabel("贴近度")
ax.legend()

ax = axes[0, 1]
bars = {k: cmp[k]["baseline_sum"] for k in S}
bars_q = {k: quota[k]["with_quota_optimal_value"] for k in S}
noticks = [{"entropy": "熵权", "subjective": "主观权", "combo": "组合权"}[k] for k in S]
xx = np.arange(3)
ax.bar(xx - 0.18, [bars[k] for k in S], width=0.34, color="#5b9bd5", label="无配额（= 名次前 5）")
ax.bar(xx + 0.18, [bars_q[k] for k in S], width=0.34, color="#d9534f", label="有配额（每片 ≤ 上限）")
for i, k in enumerate(S):
    ax.text(i - 0.18, bars[k] + 0.004, f"{bars[k]:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, bars_q[k] + 0.004, f"{bars_q[k]:.3f}", ha="center", fontsize=8)
    ax.annotate(f"−{quota[k]['quota_cost']:.3f}", (i, min(bars[k], bars_q[k]) - 0.06), ha="center",
                fontsize=8, color="#d9534f")
ax.set_xticks(xx); ax.set_xticklabels(noticks)
ax.set_ylabel("5 个获奖村的贴近度之和")
ax.set_ylim(0, max(bars.values()) * 1.18)
ax.set_title("配额的价钱：横切前 5 名装不下配额\n加一条「平原 ≤3 / 非平原 ≤2」后最优值掉多少", fontsize=10)
ax.legend(fontsize=8)

ax = axes[1, 0]
p = prof["combo"]["p_award_under_noise"]
order = np.argsort(-S["combo"])
ax.bar(range(n), [p[names[i]] for i in order], color="#8e6cbb")
ax.set_xticks(range(n))
ax.set_xticklabels([names[i] for i in order], fontsize=9)
ax.axhline(K / n, ls=":", color="gray")
ax.set_ylabel("拿奖概率")
ax.set_title(f"打分带 ±{int(NOISE*100)}% 噪声时的拿奖概率（组合权，{B} 次）\n"
             f"虚线 = 抓阄概率 {K}/{n}")
for i, ii in enumerate(order):
    ax.text(i, p[names[ii]] + 0.02, f"{p[names[ii]]:.2f}", ha="center", fontsize=8)

ax = axes[1, 1]
cv = S["combo"]
reg_col = {0: "#5b9bd5", 1: "#d9534f"}
ordr = np.argsort(-cv)
q_opt = set(quota["combo"]["with_quota_optimal"])
q_gre = set(quota["combo"]["with_quota_greedy"])
for k, i in enumerate(ordr):
    ax.bar(k, cv[i], color=reg_col[REG[i]], alpha=0.85)
    tag_txt = ("配额最优" if names[i] in q_opt else "") + ("·贪心" if names[i] in q_gre else "")
    ax.text(k, cv[i] + 0.01, ("★" if names[i] in q_opt else "") + ("▲" if names[i] in q_gre else ""),
            ha="center", fontsize=11)
ax.set_xticks(range(n)); ax.set_xticklabels([names[i] for i in ordr], fontsize=9)
ax.set_ylabel("组合权贴近度")
ax.set_title(f"配额下谁拿奖（★最优 = ▲按名次顺延）\n红 = 平原片，蓝 = 非平原片；每片上限 {Q[1]}/{Q[0]}；虚线 = 无配额切点", fontsize=10)
ax.axhline(np.sort(cv)[::-1][K], ls="--", color="gray", lw=1)
ax.grid(axis="y", alpha=0.3)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color="#d9534f", label="平原片"), Patch(color="#5b9bd5", label="非平原片"),
                   plt.Line2D([], [], ls="--", color="gray", label="前 5 名切点")], fontsize=8)

fig.tight_layout()
fig.savefig(HERE / "day92_awards.png", dpi=130)

# ---------------------------------------------------------------- 断言（自证）
assert all(same_pick.values())
for k in S:
    assert cmp[k]["optimal_sum"] >= cmp[k]["baseline_sum"] - 1e-12
assert abs(multi["one_each_objective"] - opt["combo"]["sum_score"]) < 1e-9
assert multi["max_per_village_used"] <= CAP
assert abs(sum(multi["per_village_count"].values()) - K) == 0
# 核心定理自证：无配额时先排后分与边分边排同解（分数一样、集合一样）
assert demo["is_rank_pick_optimal"], "无约束时名次与最优集合应完全一致"
assert abs(demo["optimal_value"] - demo["rank_pick_value"]) < 1e-12
# 分档下：总分会变（A 类名额被限制），但 A 类花在谁身上由模型决定，不是由名次决定
assert demo["optimal_value"] >= demo["rank_pick_value"] - 1e-12
# 配额：最优不劣于贪心、劣于无配额最优（配额是加约束）；且横切前 5 名必须真的违反配额
for kk in S:
    q_ = quota[kk]
    assert q_["with_quota_optimal_value"] >= q_["with_quota_greedy_value"] - 1e-12
    assert len(q_["rank_pick_violates_quota"]) > 0, f"配额没生效（{kk}）：横切前 5 名竟然合规 {q_['rank_pick_counts']}，Q={Q}"
    assert len(q_["rank_pick_violates_quota"]) > 0, f"配额没生效（{kk}）：横切前 5 名竟然合规"
    for reg in (1, 0):
        assert sum(REG[names.index(nm)] == reg for nm in q_["with_quota_optimal"]) <= Q[reg]

print("== 输入校核 ==", R["input_check"])
for k in S:
    print(f"[{k}] 先排后分 {cmp[k]['baseline_picked']} Σ={cmp[k]['baseline_sum']:.4f}")
    print(f"[{k}] 边分边排 {cmp[k]['optimal_picked']} Σ={cmp[k]['optimal_sum']:.4f}"
          f" | gap={cmp[k]['gap']:.4f} ({cmp[k]['gap_pct']:.2f}%)")
    print(f"      被挤掉 {cmp[k]['only_in_baseline']} / 换进来 {cmp[k]['only_in_optimal']}")
print("== 噪声下拿奖概率（组合权）==", prof["combo"]["p_award_under_noise"])
print("== 每村可拿两个 ==", multi["per_village_count"], "目标",
      multi["total_objective"], "较每村一个 +", multi["gain_if_two_allowed"])
print("== 反例 ==", demo)
for kk in S:
    print(f"[配额 {kk}] 最优 {quota[kk]['with_quota_optimal']} = {quota[kk]['with_quota_optimal_value']:.4f}"
          f" | 贪心 {quota[kk]['with_quota_greedy']} = {quota[kk]['with_quota_greedy_value']:.4f}"
          f" | 配额代价 {quota[kk]['quota_cost']:.4f}"
          f" | 横切违反 {quota[kk]['rank_pick_violates_quota']}")
print(f"elapsed {R['elapsed_s']} s")
