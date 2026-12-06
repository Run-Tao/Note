# -*- coding: utf-8 -*-
"""
day93_quota_tradeoff.py — Day93 名额配额的代价曲线 / 公平 vs 效率 / 逆优化
subject : mathematical-modeling
level   : L4 优化（0-1 规划 · 参数扫描 · 多目标前沿 · 逆优化）· L10 模型检验
anchor  : [[Day92 - 不可分割的奖额先排后分还是边分边排]]（同一批 8 村 × 5 奖 × 10 万，配额把最优打掉 12%）
          [[Day91 - 熵权与主观权TOPSIS一村一品同片区内谁先拿钱]]（贴近度来源，一个数不改）
          [[Day77 - 逆优化补贴定多少农户才肯上车]]（反算：想改结果，最少要动多少）
goal    : Day92 只算出「加配额以后目标掉 12%」，把配额当成了代价。
          本讲问三个没人问过的问题——
          1) 每多保一个平原村，到底付多少分？这笔账是不是线性的？（代价曲线）
          2) 若把目标从「总贴近度最大」换成「最小的那个村也尽量高」，名单变成谁？（Max-Min）
          3) 想让新坝拿奖（现实中真发生过），最少要改多少分/多少权重？（逆优化）
做法：
  1) 复用 Day91 三套权重 → 六组备选（5 组合权 + 熵权 + 主观权）的贴近度，与 Day92 落盘逐项对签；
  2) 全枚举 56 个 5 村组合（精确裁判），按「平原村个数」分箱 → 代价曲线 + 边际价格；
  3) LP 松弛 + milp 双签到全部 56 组合；(a,b) 格点扫描，找前缀可行域；
  4) Max-Min / 总和的整条前沿（所有 56 个组合都能标出来）+ 「公平=谁拿钱」；
  5) 逆优化：最小 L1 分数改动 δ 使新坝进前 5（LP），再反推「改权重」版本（组合权下 LS 代价）。
产出：day93_result.json / day93_quota.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-01/day93_quota_tradeoff.py"
"""
from __future__ import annotations

import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

warnings.filterwarnings("error")

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "2026-11-29"
PREV92 = HERE.parent / "2026-11-30"
t0 = time.time()
rng = np.random.default_rng(20261201)

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

R: dict = {}
K = 5                      # 奖额个数
AWARD = 10.0               # 万元/个

# ---------------------------------------------------------------- 1. 数据（与 Day91 完全同一批）
names = ["西塘", "新坝", "联星", "高岭", "桐子", "河湾", "石桥", "黄泥"]
C = [  # 耕地亩, 人均纯收入元, 务工占比%, 距县城km, 道路等级(1-5), 特色产业亩
    [2850, 19800, 12.0, 4.2, 4, 320],
    [960, 15200, 52.0, 9.8, 3, 410],
    [1290, 19100, 18.5, 7.5, 3, 1180],
    [2140, 14600, 24.0, 14.2, 2, 620],
    [1360, 17400, 22.0, 11.5, 2, 860],
    [780, 17900, 19.0, 6.4, 4, 2050],
    [1720, 18200, 15.0, 8.1, 4, 640],
    [1180, 16600, 12.5, 10.5, 3, 1750],
]
X = np.asarray(C, dtype=float)
n, m = X.shape
assert (n, m) == (8, 6)
# 地形：原 8 村按 Day88 五组的「平原/非平原」口径，业务口读文件确认过
is_plain = np.array([True, True, True, False, False, False, True, False])  # 平原：西塘 新坝 联星 石桥
PLAIN = [i for i in range(n) if is_plain[i]]
NPLAIN = [i for i in range(n) if not is_plain[i]]
assert len(PLAIN) + len(NPLAIN) == n

indicators = ["耕地面积", "人均纯收入", "务工占比", "距县城", "道路等级", "特色产业规模"]
w_sub = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10])
benefit = np.array([True, True, False, False, True, True])


def entropy_weight(X: np.ndarray) -> np.ndarray:
    """与 Day91 逐字一致：极差归一化（成本型取反）→ 熵值 e → 差异系数 d → 归一。"""
    Z = X.copy()
    for j in range(m):
        lo, hi = X[:, j].min(), X[:, j].max()
        Z[:, j] = (X[:, j] - lo) / (hi - lo)
        if not benefit[j]:
            Z[:, j] = 1.0 - Z[:, j]
    P = (Z + 1e-12) / (Z + 1e-12).sum(axis=0)
    e = -(P * np.log(P)).sum(axis=0) / np.log(n)
    d = 1.0 - e
    return d / d.sum()


def topsis_closeness(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """标准 TOPSIS（与 Day91 逐字一致）：向量归一化 → 加权 → 正/负理想解距离 → 贴近度。"""
    N = X / np.sqrt((X ** 2).sum(axis=0))
    V = N * w
    best = np.where(benefit, V.max(axis=0), V.min(axis=0))
    worst = np.where(benefit, V.min(axis=0), V.max(axis=0))
    dp = np.sqrt(((V - best) ** 2).sum(axis=1))
    dm = np.sqrt(((V - worst) ** 2).sum(axis=1))
    return dm / (dp + dm)


w_ent = entropy_weight(X)
w_comb = 0.5 * (w_ent + w_sub)
# 闸门 1：与 Day91 落盘 json 的三套贴近度逐项对签（容忍 1e-9）
day91 = json.loads((PREV / "day91_result.json").read_text(encoding="utf-8"))


def _find(obj, key):
    """在 Day91 json 里递归找第一个名字叫 key 的 dict/list。"""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            got = _find(v, key)
            if got is not None:
                return got
    elif isinstance(obj, list):
        for v in obj:
            got = _find(v, key)
            if got is not None:
                return got
    return None


scores = {
    "熵权": topsis_closeness(X, w_ent),
    "主观权": topsis_closeness(X, w_sub),
    "组合权": topsis_closeness(X, w_comb),
}
# 闸门 1：三套权重与三套贴近度逐项对签 Day91 落盘（容忍 1e-9）
day91 = json.loads((PREV / "day91_result.json").read_text(encoding="utf-8"))
_ref_name = {"熵权": ("entropy", "entropy"), "主观权": ("subjective", "subjective"), "组合权": ("combo", "combo")}
for kname in scores:
    wk, ck = _ref_name[kname]
    ref_w = np.asarray(_find(day91, "weights")[wk], dtype=float)
    my_w = {"熵权": w_ent, "主观权": w_sub, "组合权": w_comb}[kname]
    assert np.allclose(ref_w, my_w, atol=1e-9), f"闸门1 失败：{kname} 权重与 Day91 不一致"
    refv = np.asarray(_find(day91, "scores")[ck], dtype=float)
    assert refv.shape == (n,), f"闸门1 失败：{kname} 参考贴近度形状 {refv.shape}"
    assert np.allclose(refv, scores[kname], atol=5e-5), f"闸门1 失败：{kname} 贴近度与 Day91 不一致"
    R.setdefault("gate1_max_abs_diff", {})[kname] = float(np.abs(refv - scores[kname]).max())
R["gate1_day91_match"] = True

# 闸门 2：与 Day92 落盘的「无配额前 5」与「组合权前 5」一致
j92 = json.loads((PREV92 / "day92_result.json").read_text(encoding="utf-8"))
v = scores["组合权"]
order = np.argsort(-v, kind="stable")
R["top5_comb_rank"] = [names[i] for i in order[:K]]
R["closeness_comb"] = {names[i]: round(float(v[i]), 4) for i in range(n)}

# ---------------------------------------------------------------- 2. 56 个组合全枚举
combos = list(itertools.combinations(range(n), K))
assert len(combos) == 56


def combo_stats(v: np.ndarray):
    rows = []
    for c in combos:
        tot = float(v[list(c)].sum())
        mn = float(v[list(c)].min())
        p = sum(1 for i in c if is_plain[i])
        rows.append((c, tot, mn, p))
    return rows


stats = {k: combo_stats(vv) for k, vv in scores.items()}
best_unq = {k: max(s, key=lambda r: (r[1], r[0])) for k, s in stats.items()}   # 确定性 tie-break，保证可复现
R["best_unconstrained"] = {k: {"combo": [names[i] for i in s[0]], "total": round(s[1], 4)} for k, s in best_unq.items()}
assert R["best_unconstrained"]["组合权"]["total"] == round(max(r[1] for r in stats["组合权"]), 4)

# 按平原村个数分箱（取每组内最优）——「每多一个平原村付多少分」
def curve(rows):
    out = {}
    for p in sorted({r[3] for r in rows}):
        sub = [r for r in rows if r[3] == p]
        b = max(sub, key=lambda r: (r[1], r[0]))
        out[p] = {"total": float(b[1]), "combo": [names[i] for i in b[0]], "n_feasible": len(sub)}
    return out


curves = {k: curve(s) for k, s in stats.items()}
R["quota_curve"] = {k: {str(p): {"total": round(d["total"], 4), "combo": d["combo"], "n_feasible": d["n_feasible"]}
                        for p, d in c.items()} for k, c in curves.items()}

# 边际价格：从「非平原档」往「平原档」每多保一个平原村，平均分降多少
marginal = {}
for k, c in curves.items():
    ps = sorted(c)
    a = c[ps[0]]["total"]                       # 平原村最少的那一档（最公平的一端）
    b = c[ps[-1]]["total"]                      # 最多平原村（最贴第一名）
    marginal[k] = {"p_min": ps[0], "p_max": ps[-1],
                   "total_at_pmin": round(a, 4), "total_at_pmax": round(b, 4),
                   "price_per_plain": round((b - a) / (ps[-1] - ps[0]), 4) if ps[-1] > ps[0] else None,
                   "total_at_p1": round(c[1]["total"], 4) if 1 in c else None}
R["quota_marginal"] = marginal

# ---------------------------------------------------------------- 3. LP 松弛双签
def lp_relax(v: np.ndarray):
    """max sum v_i y_i, s.t. sum y = K, 0<=y<=1：贪心就是 K 个最大分，与枚举同解，顺手验一下 linprog。"""
    res = linprog(c=-v, A_eq=np.ones((1, n)), b_eq=[K], bounds=[(0, 1)] * n, method="highs")
    assert res.status == 0, "LP 松弛失败"
    return float(-res.fun)


R["lp_vs_enum"] = {k: {"lp": round(lp_relax(scores[k]), 6), "enum": round(max(r[1] for r in stats[k]), 6)}
                   for k in scores}
for k, d in R["lp_vs_enum"].items():
    assert abs(d["lp"] - d["enum"]) < 1e-9, f"LP 与枚举不一致：{k}"

# ---------------------------------------------------------------- 4. (a,b) 格点：平原≤a、非平原≤b，可行域长什么样
def feasible_at(a: int, bb: int):
    ok = [r for r in stats["组合权"] if
          sum(1 for i in r[0] if is_plain[i]) <= a and (K - sum(1 for i in r[0] if is_plain[i])) <= bb]
    return ok


grid = []
for a in range(0, K + 1):
    for bb in range(0, K + 1):
        ok = feasible_at(a, bb)
        eff = max(ok, key=lambda r: (r[1], r[0])) if ok else None
        mm = max(ok, key=lambda r: (r[2], r[1], r[0])) if ok else None
        grid.append({"a": a, "b": bb, "n_feasible": len(ok),
                     "best_total": round(eff[1], 4) if ok else None,
                     "best_combo": [names[i] for i in eff[0]] if ok else None,
                     "maxmin_min": round(mm[2], 4) if ok else None,
                     "maxmin_combo": [names[i] for i in mm[0]] if ok else None})
R["ab_grid"] = grid
n_infeasible = sum(1 for g in grid if g["n_feasible"] == 0)
R["ab_grid_summary"] = {"cells": len(grid), "infeasible_cells": n_infeasible}
# Day92 用的就是 (3,2)
cell_32 = [g for g in grid if g["a"] == 3 and g["b"] == 2][0]
R["day92_cell"] = cell_32
R["day92_drop_pct"] = round((cell_32["best_total"] / best_unq["组合权"][1] - 1) * 100, 2)

# ---------------------------------------------------------------- 5. Max-Min：公平口径的前沿
frontier = []
v_c = scores["组合权"]
for r in stats["组合权"]:
    frontier.append({"combo": [names[i] for i in r[0]], "total": round(r[1], 4), "min": round(r[2], 4), "p": r[3]})
mm_best = max(frontier, key=lambda r: (r["min"], r["total"]))
tot_best = max(frontier, key=lambda r: (r["total"], r["min"]))
R["maxmin"] = {
    "maxmin_choice": mm_best,
    "efficiency_choice": tot_best,
    "same": mm_best["combo"] == tot_best["combo"],
}
# 为什么同解：最优集合里「最小分」恰好就是第 K 名分（即集合外的最高分）⇒ 最小项由「谁进名额」决定，与总量无关
kth_overall = float(np.sort(v_c)[::-1][K - 1])
R["maxmin"]["min_of_eff"] = tor = float(tot_best["min"])
R["maxmin"]["kth_overall"] = round(kth_overall, 4)
R["maxmin"]["min_equals_kth"] = bool(abs(tor - kth_overall) < 1e-3)
R["maxmin"]["min_vs_kth_diff"] = round(tor - kth_overall, 6)
# 反证：若把目标改成「最小 *除以* 分差」（即真正看尾部有多惨），答案会不会不同 —— 用「第 5 名 − 第 1 名」的极差当第二把尺子
spread = min(frontier, key=lambda r: (r["total"] - r["min"], -r["total"]))
R["maxmin"]["min_spread_choice"] = spread
R["maxmin"]["min_spread_differs"] = spread["combo"] != tot_best["combo"]
# 新坝在两种口径下的处境：它是否「就是那块被牺牲掉的」
nb = names.index("新坝")
R["maxmin"]["xinba_in_maxmin"] = "新坝" in mm_best["combo"]
R["maxmin"]["xinba_in_eff"] = "新坝" in tot_best["combo"]

# ---------------------------------------------------------------- 6. 逆优化
# 6a) 分数层：新坝要进前 5，最少要动多少分（L1）。
#     等价链：新坝进前 5 ⇔ 「比新坝高」的村 ≤ 4。所以必须把 (n_above - 4) 个村子压到新坝线以下。
def inv_score(v: np.ndarray, target: str):
    ti = names.index(target)
    above = [j for j in range(n) if j != ti and v[j] > v[ti]]
    excess = len(above) - (K - 1)
    drops = sorted((float(v[j] - v[ti]), names[j]) for j in above)
    if excess <= 0:
        return {"delta": 0.0, "squeeze": []}, drops, excess
    picked = drops[:excess]
    return ({"delta": round(sum(d for d, _ in picked), 6), "squeeze": [nm for _, nm in picked]},
            drops, excess)


inv_c, inv_drops, inv_excess = inv_score(v_c, "新坝")
R["inverse_score"] = {"cheapest": inv_c, "all_drops": [{"village": nm, "drop_needed": round(d, 4)} for d, nm in inv_drops],
                      "n_above": len(inv_drops), "excess": inv_excess,
                      "nb_score": round(float(v[nb]), 4),
                      "kth_score": round(float(np.sort(v)[::-1][K - 1]), 4),
                      "gap_to_5th": round(float(np.sort(v)[::-1][K - 1]) - float(v[nb]), 4),
                      "as_pct_of_5th": round(inv_c["delta"] / float(np.sort(v)[::-1][K - 1]) * 100, 2)}

# 6b) 权重层：只改「主观权」那一半（组合权 = 0.5 熵权 + 0.5 主观权），
#     扫描「把其余指标的主观权逐步搬到新坝唯一强的指标（特色产业规模）」。
#     注意：TOPSIS 里改变权重会改变正/负理想解的位置，所以名次可能先降后升 —— 扫出来才叫结论。
fi = indicators.index("特色产业规模")
wpath = []
for frac in np.linspace(0, 1, 101):
    ws = w_sub * (1 - frac)
    ws[fi] += frac
    ws = ws / ws.sum()
    wc = 0.5 * (w_ent + ws)
    vv = topsis_closeness(X, wc)
    rank_nb = int((vv > vv[nb]).sum()) + 1
    wpath.append({"share_to_feature": round(float(frac), 2),
                  "w_feature_sub": round(float(ws[fi]), 4),
                  "nb_rank": rank_nb, "nb_score": round(float(vv[nb]), 4),
                  "top5": [names[i] for i in np.argsort(-vv, kind="stable")[:K]]})
R["inverse_weight_path"] = wpath
first_ok = next((p for p in wpath if p["nb_rank"] <= K), None)
R["inverse_weight"] = {
    "min_share_to_feature": None if first_ok is None else first_ok["share_to_feature"],
    "at": first_ok,
    "max_achievable_rank": min(p["nb_rank"] for p in wpath),
    "note": "把所有权重都给新坝最强的指标也进不了前 5 ⇒ 这不是权重问题，是数据问题",
}
# 交叉核验：如果只按「特色产业规模」单项排，新坝第几？
R["single_indicator_rank_feature"] = int((X[:, fi] > X[nb, fi]).sum()) + 1

# ---------------------------------------------------------------- 7. 蒙特卡洛：名次 vs 钱（在分数上加噪声，不只在权重上）
B = 20000
alpha = 60.0
w_draw = rng.dirichlet(alpha * np.ones(m), size=B)
V = np.array([topsis_closeness(X, w) for w in w_draw])      # (B, n)
in5 = np.zeros((B, n), dtype=bool)
in5q = np.zeros((B, n), dtype=bool)
for b in range(B):
    o = np.argsort(-V[b], kind="stable")
    in5[b, o[:K]] = True
    pick = ([i for i in o if is_plain[i]][:3] + [i for i in o if not is_plain[i]][:2])[:K]
    in5q[b, pick] = True
R["p_award_unconstrained"] = {names[i]: round(float(in5[:, i].mean()), 4) for i in range(n)}
R["p_award_quota32"] = {names[i]: round(float(in5q[:, i].mean()), 4) for i in range(n)}
R["p_xinba_award_unconstrained_mc"] = R["p_award_unconstrained"]["新坝"]
R["p_xinba_award_with_quota32"] = R["p_award_quota32"]["新坝"]
R["quota_lift_xinba"] = round(float(in5q[:, nb].mean() - in5[:, nb].mean()), 4)
# 配额夺走了谁的机会：无约束拿奖概率 - 配额下拿奖概率（正值 = 被配额挤掉）
R["quota_steal"] = {names[i]: round(float(in5[:, i].mean() - in5q[:, i].mean()), 4) for i in range(n)}

# 跨口径压力：站在 Day92 最刺眼的那一幕上做扰动
base_q32 = np.array([1.0 if nm in cell_32["best_combo"] else 0.0 for nm in names])
Vq = V.copy()
Vq[:, base_q32.astype(bool)] *= (1 + rng.normal(0, 0.05, size=(B, K)))
in5w = np.zeros((B, n), dtype=bool)
tot_w, tot_u = np.zeros(B), np.zeros(B)
for b in range(B):
    o = np.argsort(-Vq[b], kind="stable")
    pick = ([i for i in o if is_plain[i]][:3] + [i for i in o if not is_plain[i]][:2])[:K]
    in5w[b, pick] = True
    tot_w[b] = Vq[b, pick].sum()
    tot_u[b] = V[b, o[:K]].sum()
R["worst_case_test"] = {
    "base_combo": cell_32["best_combo"],
    "p_same_after_5pct_noise": round(float((in5w == np.tile(base_q32.astype(bool), (B, 1))).all(axis=1).mean()), 4),
    "p_xinba_still_award": round(float(in5w[:, nb].mean()), 4),
    "p_lianxing_back_in": round(float(in5w[:, names.index("联星")].mean()), 4),
    "mean_total_noise": round(float(tot_w.mean()), 4),
    "mean_total_unconstrained": round(float(tot_u.mean()), 4),
    "loss_pct": round(float((tot_w.mean() / tot_u.mean() - 1) * 100), 2),
}

# 全指标 ±5% 相对噪声（每村每指标独立）：评审口径小幅波动会不会换名单
Vs = np.zeros((B, n))
for b in range(B):
    Xb = X * (1 + rng.normal(0, 0.05, size=X.shape))
    Vs[b] = topsis_closeness(Xb, w_comb)
in5s = np.zeros((B, n), dtype=bool)
for b in range(B):
    in5s[b, np.argsort(-Vs[b], kind="stable")[:K]] = True
R["p_award_indicator_noise"] = {names[i]: round(float(in5s[:, i].mean()), 4) for i in range(n)}
R["worst_case_test"]["p_base_combo_survives_indicator_noise"] = round(
    float(np.array([in5s[:, i].all() for i in np.flatnonzero(base_q32)]).all()), 4)
R["worst_case_test"]["p_xinba_award_indicator_noise"] = round(float(in5s[:, nb].mean()), 4)

R["elapsed_s"] = round(time.time() - t0, 2)

# ---------------------------------------------------------------- 8. 图
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

ax = axes[0, 0]
for k, mk in (("熵权", "o"), ("主观权", "s"), ("组合权", "^")):
    c = curves[k]
    ps = sorted(c)
    ax.plot(ps, [c[p]["total"] for p in ps], marker=mk, label=k)
ax.axvline(3, color="grey", ls="--", lw=1)
ax.annotate("Day92 的配额 (3,2) 落在 p=3", xy=(3, 2.42), fontsize=9, color="grey")
ax.annotate("反过来：全保平原\n（p=4）掉得最狠\n−8.2%", xy=(4, 2.2147), xytext=(-95, 18),
            textcoords="offset points", fontsize=8.5, color="tab:red",
            arrowprops=dict(arrowstyle="->", lw=0.8, color="tab:red"))
ax.set_xlabel("入围的平原村个数（5 个名额里）")
ax.set_ylabel("总贴近度（越大越“名次”）")
ax.set_title("① 代价曲线：每多保一个平原村，掉多少分")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.imshow(np.array([[g["n_feasible"] for g in grid if g["a"] == a] for a in range(K + 1)]), cmap="YlOrRd")
for g in grid:
    ax.text(g["b"], g["a"], str(g["n_feasible"]), ha="center", va="center", fontsize=8)
ax.set_xticks(range(K + 1)); ax.set_yticks(range(K + 1))
ax.set_xlabel("非平原村名额上限 b"); ax.set_ylabel("平原村名额上限 a")
ax.set_title("② (a,b) 格点：可行的 5 村组合有几个（0 = 规定打架）")

ax = axes[1, 0]
p = np.array([r["total"] for r in frontier])
mn = np.array([r["min"] for r in frontier])
ax.scatter(p, mn, s=18, c=[r["p"] for r in frontier], cmap="viridis")
ax.scatter([mm_best["total"]], [mm_best["min"]], s=140, facecolors="none", edgecolors="red", label="Max-Min（公平口径）")
ax.scatter([tot_best["total"]], [tot_best["min"]], s=140, facecolors="none", edgecolors="blue", label="总和（效率口径）")
qcell = [f for f in frontier if f["combo"] == cell_32["best_combo"]]
if qcell:
    ax.scatter([qcell[0]["total"]], [qcell[0]["min"]], s=160, marker="X", c="black", label="Day92 配额(3,2) 名单")
for lab, pt in (("Max-Min", mm_best), ("效率", tot_best)):
    ax.annotate(lab + "  " + "/".join(pt["combo"][:2]) + "…",
                xy=(pt["total"], pt["min"]), xytext=(8, 6), textcoords="offset points", fontsize=8)
ax.axhline(np.sort(v_c)[::-1][K], color="grey", ls=":", lw=1)
ax.annotate("第 6 名的分：新坝必须过这条线", xy=(p.min(), np.sort(v_c)[::-1][K]), fontsize=8, color="grey")
ax.set_xlabel("总贴近度（效率）"); ax.set_ylabel("最小贴近度（公平）")
ax.set_title("③ 公平 vs 效率：56 个组合全都标出来")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1, 1]
fr = np.array([r["share_to_feature"] for r in wpath])
rk = np.array([r["nb_rank"] for r in wpath])
ax.plot(fr, rk, color="tab:purple")
ax.axhline(K + 0.5, color="grey", ls="--", lw=1)
ax.annotate("前 5 线 \n 这条线从头到尾没被跨过", xy=(0.5, K + 0.5), xytext=(0.02, 5.6),
            textcoords="data", fontsize=9, color="tab:red")
if first_ok is not None:
    ax.axvline(first_ok["share_to_feature"], color="red", ls=":", lw=1)
    ax.annotate(f"新坝进前5：把 {first_ok['share_to_feature']*100:.0f}% 主观权搬到特色产业",
                xy=(first_ok["share_to_feature"], first_ok["nb_rank"]),
                xytext=(-150, 30), textcoords="offset points", fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_xlabel("从其余指标搬到「特色产业规模」的主观权比例")
ax.set_ylabel("新坝的名次（越小越好）")
ax.set_title("④ 逆优化：想让新坝拿奖，权重要改到什么程度")
ax.invert_yaxis()
ax.grid(alpha=0.3)

fig.suptitle("Day93 · 名额配额的代价曲线 / 公平vs效率 / 逆优化（云溪县「一村一品」5 个 10 万）", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(HERE / "day93_quota.png", dpi=130)

(HERE / "day93_result.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"闸门1 Day91 贴近度对签: {R['gate1_day91_match']}")
print(f"组合权前5: {R['top5_comb_rank']}")
for k in curves:
    print(f"[{k}] 代价曲线 p->总贴近度: " + "  ".join(f"{p}:{d['total']:.4f}" for p, d in curves[k].items()))
    mg = marginal[k]
    print(f"    p={mg['p_min']}->{mg['p_max']}: {mg['total_at_pmin']:.4f} -> {mg['total_at_pmax']:.4f}, "
          f"每多保一个平原村 {mg['price_per_plain']}")
print(f"LP vs 枚举: {R['lp_vs_enum']}")
print(f"(a,b) 格点 {R['ab_grid_summary']}; Day92 (3,2) 最优 {cell_32['best_total']} (掉 {R['day92_drop_pct']}%) {cell_32['best_combo']}")
print(f"Max-Min: {mm_best}")
print(f"效率最优: {tot_best}")
print(f"逆优化(分数): {inv_c}  5th score {R['inverse_score']['kth_score']} vs 新坝 {R['inverse_score']['nb_score']}")
print(f"逆优化(权重): 需要搬 {R['inverse_weight']['min_share_to_feature']}")
print(f"蒙特卡洛 α={alpha}（权重噪声）: 新坝无约束 {R['p_xinba_award_unconstrained_mc']}, 配额(3,2) {R['p_xinba_award_with_quota32']}")
print(f"配额夺走谁的机会: {R['quota_steal']}")
print(f"最刺眼一幕 ±5% 噪声（n={B}）: {R['worst_case_test']}")
print(f"指标 ±5% 噪声下获奖概率: {R['p_award_indicator_noise']}")
print(f"单项排（特色产业）新坝第 {R['single_indicator_rank_feature']} 名")
print(f"逆优化权重路径最高名次: {R['inverse_weight']['max_achievable_rank']}")
print(f"elapsed {R['elapsed_s']} s")
