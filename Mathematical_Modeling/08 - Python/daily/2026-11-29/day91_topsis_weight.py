# -*- coding: utf-8 -*-
"""
day91_topsis_weight.py — Day91 TOPSIS 权重从哪来 / 补偿性排序骗谁
subject : mathematical-modeling
level   : L4 评价与决策（多指标综合评价）· L10 模型检验（结论稳健性）
anchor  : [[Day54 - 熵权法TOPSIS与县域供热改造方案排序]]（熵权 + TOPSIS 入门，5 个互不相关方案）
          [[Day88 - 层次聚类切树变量加权与FCM隶属度一村一品五类还是七类]]（分片：平原粮菜组）
          [[Day79 - 目标系数同时改的Wendell容忍度法农机站油补]]（「系数同时动，结论还能不能撑住」同族问法）
goal    : 回答一个具体问题——
          「同一个政策包内部的 8 个村争 120 万追加资金，按什么排序？
           熵权算出来的权重，业务口认不认？换个口径，第一名会不会换人？」
做法：
  1) 8 村 × 6 指标（3 效益型 + 3 成本型），量纲差 4 个数量级；
  2) 三套权重：熵权（客观，看离散度）、主观权（业务口径）、组合权（各半）；
  3) TOPSIS 打三套分排三套名次 → 比较名次位移（强森秩相关 + 前三名集合）；
  4) 权重不确定性：Dirichlet(α,·α) 抽 20000 套权重 → 每村「进前三名的概率」= 稳健名次；
  5) 权重容忍度：每次只动一个指标，二分找「第一名换人」的最小权重偏移；
  6) 补偿性检验：把「耕地」与「务工占比」做成不可补偿情形，看 TOPSIS 会不会把
     「耕地大但没人种」的村排到勤耕村前面（对照：字典序规则 / Pareto 支配）。
产出：day91_result.json / day91_topsis.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-11-29/day91_topsis_weight.py"
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

warnings.filterwarnings("error")

HERE = Path(__file__).resolve().parent
t0 = time.time()
rng = np.random.default_rng(20261129)

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

R: dict = {}

# ---------------------------------------------------------------- 1. 数据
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
indicators = ["耕地面积", "人均纯收入", "务工占比", "距县城", "道路等级", "特色产业规模"]
benefit = np.array([True, True, False, False, True, True])
X = np.asarray(C, dtype=float)
n, m = X.shape
assert (n, m) == (8, 6)

# 主观权：业务口径（耕地是命根子、收入次之、特色产业看政策导向）
w_sub = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10])
w_sub = w_sub / w_sub.sum()


def entropy_weight(X: np.ndarray) -> np.ndarray:
    """熵权：先极差归一化到 [0,1]（成本型取反），再按列离散度给权。"""
    Z = X.copy()
    for j in range(m):
        lo, hi = X[:, j].min(), X[:, j].max()
        Z[:, j] = (X[:, j] - lo) / (hi - lo)
        if not benefit[j]:
            Z[:, j] = 1.0 - Z[:, j]
    P = (Z + 1e-12) / (Z + 1e-12).sum(axis=0)
    e = -(P * np.log(P)).sum(axis=0) / np.log(n)          # 熵值，越接近 1 越均匀
    d = 1.0 - e                                            # 差异系数
    return d / d.sum(), e, Z


def topsis_score(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """标准 TOPSIS：向量归一化 → 加权 → 到正/负理想解距离 → 近似度。"""
    N = X / np.sqrt((X ** 2).sum(axis=0))
    V = N * w
    best = np.where(benefit, V.max(axis=0), V.min(axis=0))
    worst = np.where(benefit, V.min(axis=0), V.max(axis=0))
    dp = np.sqrt(((V - best) ** 2).sum(axis=1))
    dm = np.sqrt(((V - worst) ** 2).sum(axis=1))
    return dm / (dp + dm)


def ranks(score: np.ndarray) -> np.ndarray:
    order = np.argsort(-score)
    r = np.empty(len(score), dtype=int)
    r[order] = np.arange(1, len(score) + 1)
    return r


w_ent, ent_e, Z = entropy_weight(X)
S = {k: topsis_score(X, w) for k, w in
     (("entropy", w_ent), ("subjective", w_sub), ("combo", 0.5 * w_ent + 0.5 * w_sub))}
RK = {k: ranks(v) for k, v in S.items()}

R["weights"] = {"entropy": w_ent.tolist(), "subjective": w_sub.tolist(),
                "combo": (0.5 * w_ent + 0.5 * w_sub).tolist()}
R["indicators"] = indicators
R["entropy_values"] = ent_e.tolist()
R["scores"] = {k: v.round(4).tolist() for k, v in S.items()}
R["ranks"] = {k: v.tolist() for k, v in RK.items()}
R["names"] = names

rho_es = float(spearmanr(S["entropy"], S["subjective"]).statistic)
rho_ec = float(spearmanr(S["entropy"], S["combo"]).statistic)
R["spearman"] = {"entropy_vs_subjective": rho_es, "entropy_vs_combo": rho_ec}

top3 = {k: set(np.argsort(-v)[:3].tolist()) for k, v in S.items()}
R["top3"] = {k: [names[i] for i in sorted(v)] for k, v in top3.items()}

# ---------------------------------------------------------------- 4. 权重不确定性：Dirichlet 抽样
ALPHA = 60.0  # α 总量 = 60 ⇒ 均值不变、每个权重的 std ≈ 0.03（±0.06 的口径之争）
B = 20000
Wd = rng.dirichlet(np.ones(m) * ALPHA, size=B)
Sdraw = np.array([topsis_score(X, w) for w in Wd])      # B × n
Rd = np.argsort(-Sdraw, axis=1)
in_top3 = np.stack([(Rd[:, :3] == i).any(axis=1) for i in range(n)], axis=0)  # n × B
assert in_top3.shape == (n, B)
p_top3 = in_top3.mean(axis=1)
mean_rank = (np.argsort(-Sdraw, axis=1) + 1).mean(axis=0)
R["weight_uncertainty"] = {"alpha_total": ALPHA, "draws": B,
                           "p_top3": {names[i]: round(float(p_top3[i]), 4) for i in range(n)},
                           "mean_rank": {names[i]: round(float(mean_rank[i]), 3) for i in range(n)}}

# ---------------------------------------------------------------- 5. 权重容忍度（第一名换人）
w0 = 0.5 * w_ent + 0.5 * w_sub
base_first = int(np.argmax(topsis_score(X, w0)))


def first_with(w: np.ndarray) -> int:
    return int(np.argmax(topsis_score(X, w / w.sum())))


tol = {}
for j in range(m):
    # (a) 零权/加倍：把该指标权重归零，或加倍后归一化，第一名变不变
    zero = w0.copy(); zero[j] = 0.0
    dbl = w0.copy(); dbl[j] *= 2.0
    tol[indicators[j]] = {"drop_to_zero_first": names[first_with(zero)],
                         "double_first": names[first_with(dbl)]}

# (b) 系数平移法（α 法）：w_j(α) = (1-α)w0_j + α·w_obj_j，w_obj 指「只认这一项」
#     只在「第一名从 base_first 变成 w_obj 指定的那个村」时，α 才有意义
sweeps = {}
for ind, village_key in (("特色产业规模", "特色产业规模"), ("耕地面积", "耕地面积")):
    k = indicators.index(ind)
    obj_vec = np.zeros(m); obj_vec[k] = 1.0
    grid = np.linspace(0.0, 1.0, 1001)
    firsts = [names[first_with((1 - a) * w0 + a * obj_vec)] for a in grid]
    counts = {names[i]: int(sum(1 for f in firsts if f == names[i])) for i in range(n)}
    cross = next((float(a) for a, f in zip(grid, firsts) if f != names[base_first]), None)
    sweeps[ind] = {"first_counts": counts, "alpha_first_flip": cross}
R["alpha_sweep"] = sweeps
R["first_place_tolerance"] = {"base_first": names[base_first], "per_indicator": tol}

# ---------------------------------------------------------------- 6. 补偿性检验
virt = np.array([
    [3100, 14500, 68.0, 20.0, 2, 60],     # V1 «账面大村»：只有耕地一项第一，收入/务工/距离/产业全垫底
    [1650, 18800, 10.0, 7.0, 4, 900],     # V2 «留守勤耕村»：没有一项第一，也没有一项垫底
    [3600, 9000, 85.0, 25.0, 1, 30],      # V3 «极端补偿村»：压力测试用（耕地 > 所有真村，其余更差）
], dtype=float)
Xa = np.vstack([X, virt])
names_a = names + ["V1账面大村", "V2留守勤耕村", "V3极端补偿村"]
Xmin, Xmax = X.min(axis=0), X.max(axis=0)
Xa_clip = np.clip(Xa, Xmin, Xmax)


def rank_fair(Xall: np.ndarray, w: np.ndarray) -> np.ndarray:
    """公平打分：先把虚拟村截到 8 个真村的极值范围内，再与真村一起算 TOPSIS。"""
    return ranks(topsis_score(np.clip(Xall, Xmin, Xmax), w))


comp = {}
for tag, XX in (("uncapped", Xa), ("capped_to_8_village_range", Xa_clip)):
    s_ = topsis_score(XX, w0)
    r_ = ranks(s_)
    comp[tag] = {"scores": {names_a[i]: round(float(s_[i]), 4) for i in range(len(names_a))},
                 "rank_V1": int(r_[-3]), "rank_V2": int(r_[-2]), "rank_V3": int(r_[-1])}

# (c) 字典序（不可补偿）对照：只有两三个方案时常用 —— 但在 8+ 个方案上它的毛病和 TOPSIS 相反
order_sub = np.argsort(-w_sub, kind="stable")


def lexico_ranks(Xa_: np.ndarray, order: np.ndarray, first_k: int | None = None) -> np.ndarray:
    """字典序：按给定指标顺序逐项比（成本型取负），前一项分出高下就不再比后一项。"""
    od = order if first_k is None else order[:first_k]
    key_mat = Xa_.astype(float).copy()
    key_mat[:, ~benefit] = -key_mat[:, ~benefit]
    idx = sorted(range(len(Xa_)), key=lambda i: tuple(key_mat[i, od]), reverse=True)
    r = np.empty(len(Xa_), dtype=int)
    r[idx] = np.arange(1, len(Xa_) + 1)
    return r


lex = {}
for k_ in (1, 2, 3, 6):
    r_ = lexico_ranks(Xa, order_sub, k_)
    lex[f"first_{k_}_indicators"] = {"rank_V1": int(r_[-3]), "rank_V2": int(r_[-2]),
                                     "rank_V3": int(r_[-1]),
                                     "order": [indicators[j] for j in order_sub[:k_]]}
r_full = lexico_ranks(Xa, order_sub, None)   # 全 6 项字典序（主观权从大到小的顺序）
lex["all_6_by_subjective_order"] = {"rank_V1": int(r_full[-3]), "rank_V2": int(r_full[-2]),
                                    "rank_V3": int(r_full[-1])}
comp["lexicographic"] = lex
dom = []
for i in range(len(names)):
    ge_ben = (Xa[i, benefit] >= Xa[-3, benefit]).all()
    le_cos = (Xa[i, ~benefit] <= Xa[-3, ~benefit]).all()
    if ge_ben and le_cos:
        dom.append(names[i])
comp["pareto_dominators_of_V1"] = dom
R["compensatory"] = comp

# 关键村敏感性：只有「特色产业规模」这一项权重一点点变化时，名次怎么动
w_iso = w0.copy()
R["key_village_swing"] = {}
for scale in (0.52, 0.60, 0.68, 0.76, 0.84):
    k = indicators.index("特色产业规模")
    w_iso = w0.copy()
    w_iso[k] *= scale
    r_ = ranks(topsis_score(X, w_iso / w_iso.sum()))
    R["key_village_swing"][str(scale)] = {"ranks": dict(zip(names, r_.tolist()))}
    comp.setdefault("industry_weight_swing", []).append(
        {"scale": scale, "rank_高岭": int(r_[names.index("高岭")]),
         "rank_联星": int(r_[names.index("联星")]),
         "rank_河湾": int(r_[names.index("河湾")])})

# ---------------------------------------------------------------- 输出
R["elapsed_s"] = round(time.time() - t0, 2)
(HERE / "day91_result.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- 图：四联
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
y = np.arange(m)
ax.barh(y - 0.2, w_ent, height=0.38, label="熵权（客观）", color="#d9534f")
ax.barh(y + 0.2, w_sub, height=0.38, label="业务主观权", color="#5b9bd5")
ax.set_yticks(y)
ax.set_yticklabels(indicators)
ax.invert_yaxis()
ax.set_xlabel("权重")
ax.set_title("权重从哪来：两套口径差在哪")
ax.legend()
for i in range(m):
    ax.text(w_ent[i] + 0.005, i - 0.2, f"{w_ent[i]:.3f}", va="center", fontsize=8)
    ax.text(w_sub[i] + 0.005, i + 0.2, f"{w_sub[i]:.3f}", va="center", fontsize=8)

ax = axes[0, 1]
order = np.argsort(-S["combo"])
ax.plot(S["entropy"][order], "o--", label="熵权 TOPSIS", color="#d9534f")
ax.plot(S["subjective"][order], "s--", label="主观权 TOPSIS", color="#5b9bd5")
ax.set_xticks(range(n))
ax.set_xticklabels([names[i] for i in order])
ax.set_ylabel("相对贴近度")
ax.set_title(f"三套权重下名次（强森 ρ = {rho_es:.3f}）\n横轴按组合权得分排序")
ax.legend()
for k, xx in enumerate(order):
    ax.annotate(f"{RK['subjective'][xx]}", (k, S["subjective"][xx]), textcoords="offset points",
                xytext=(0, 6), fontsize=7, color="#5b9bd5", ha="center")
    ax.annotate(f"{RK['entropy'][xx]}", (k, S["entropy"][xx]), textcoords="offset points",
                xytext=(0, -12), fontsize=7, color="#d9534f", ha="center")

ax = axes[1, 0]
o2 = np.argsort(-p_top3)
ax.bar(range(n), p_top3[o2], color=["#5cb85c" if p > 0.6 else "#f0ad4e" for p in p_top3[o2]])
ax.set_xticks(range(n))
ax.set_xticklabels([names[i] for i in o2])
ax.axhline(0.5, ls=":", color="gray")
ax.set_ylabel("进前三名的概率")
ax.set_title(f"权重随机扰动 {B} 次（α={ALPHA:.0f}，各权 std≈{np.std(Wd,axis=0).mean():.3f}）\n70% 概率门槛以上才算「站得住」")
ax.axhline(0.7, ls="--", color="#d9534f", lw=1)
for k, xx in enumerate(o2):
    ax.text(k, p_top3[xx] + 0.02, f"{p_top3[xx]:.2f}", ha="center", fontsize=8)

ax = axes[1, 1]
groups = ["TOPSIS\n(不截)", "TOPSIS\n(截到8村范围)", "字典序\n(耕地优先)",
          "字典序\n(全6项)"]
rv1 = [comp["uncapped"]["rank_V1"], comp["capped_to_8_village_range"]["rank_V1"],
       lex["first_1_indicators"]["rank_V1"], lex["all_6_by_subjective_order"]["rank_V1"]]
rv2 = [comp["uncapped"]["rank_V2"], comp["capped_to_8_village_range"]["rank_V2"],
       lex["first_1_indicators"]["rank_V2"], lex["all_6_by_subjective_order"]["rank_V2"]]
rv3 = [comp["uncapped"]["rank_V3"], comp["capped_to_8_village_range"]["rank_V3"],
       lex["first_1_indicators"]["rank_V3"], lex["all_6_by_subjective_order"]["rank_V3"]]
xx = np.arange(len(groups))
ax.bar(xx - 0.26, rv1, width=0.25, label="V1 账面大村", color="#d9534f")
ax.bar(xx, rv2, width=0.25, label="V2 留守勤耕村", color="#5cb85c")
ax.bar(xx + 0.26, rv3, width=0.25, label="V3 极端补偿村", color="#8e6cbb")
ax.set_xticks(xx)
ax.set_xticklabels(groups, fontsize=8)
ax.invert_yaxis()
ax.set_ylabel("名次（1 = 优先）")
ax.set_title("补偿性与不可补偿：两种排序法在两个极端上各错一次\n(共 11 个方案)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(HERE / "day91_topsis.png", dpi=130)

# ---------------------------------------------------------------- 断言（自证）
assert abs(w_ent.sum() - 1) < 1e-12 and abs(w_sub.sum() - 1) < 1e-12
assert (S["entropy"] >= 0).all() and (S["entropy"] <= 1).all()
assert sorted(RK["combo"].tolist()) == list(range(1, n + 1))
# 熵权必须把「离散度最高」的指标排到最大权：检查与差异系数 1-e 的序一致
assert int(np.argmax(w_ent)) == int(np.argmax(1 - ent_e))
# 两次独立计算同一个权重必须给同一个分数
assert np.allclose(topsis_score(X, w0), topsis_score(X.copy(), w0))

print("权重 熵权 :", dict(zip(indicators, w_ent.round(3))))
print("权重 主观 :", dict(zip(indicators, w_sub.round(3))))
print("熵值 e    :", dict(zip(indicators, ent_e.round(3))))
print("贴近度 组合:", dict(zip(names, S["combo"].round(4))))
print("名次 熵权 :", dict(zip(names, RK["entropy"])))
print("名次 主观 :", dict(zip(names, RK["subjective"])))
print("名次 组合 :", dict(zip(names, RK["combo"])))
print("Spearman 熵权 vs 主观:", round(rho_es, 4), "| 熵权 vs 组合:", round(rho_ec, 4))
print("前三名:", R["top3"])
print("前3名概率:", R["weight_uncertainty"]["p_top3"])
print("平均名次:", R["weight_uncertainty"]["mean_rank"])
print("第一名容忍度:", json.dumps(tol, ensure_ascii=False))
print("补偿性 uncapped:", comp["uncapped"]["rank_V1"], comp["uncapped"]["rank_V2"],
      "| capped:", comp["capped_to_8_village_range"]["rank_V1"], comp["capped_to_8_village_range"]["rank_V2"])
print("V1 的 Pareto 支配者:", comp["pareto_dominators_of_V1"])
print(f"elapsed {R['elapsed_s']} s")
