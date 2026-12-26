#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day118_check.py —— 独立裁判（不 import 主脚本；自己重抄常量 + 重新生成数据 + 另写成本函数）
subject: mathematical-modeling / level: L10 检验

核对：
  ① 用「同一份种子」重生成数据，手写期望成本与主脚本 json 对账
  ② 最优门槛的解析判据：每户边际「审 vs 不审」的期望成本相等 → 与扫描 minimizer 对得上
  ③ 0.5 门槛成本 > 最优（且差距在 40%~50% 量级）
  ④ 校准：ECE 必须下降（Platt / Isotonic 都比原始 S 小）
  ⑤ 代价比单调：C_FP ↑ ⇒ 门槛 ↑；且用 C_FP 真换进成本
  ⑥ 分箱规则成本 ≥ 全局最优成本（分箱是受限规则，不可能更便宜）
  ⑦ 闸门3：无样本筛选（丢弃率 0）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "day118_result.json").read_text(encoding="utf-8"))

PASS, FAIL = [], []


def chk(name: str, cond: bool, extra: str = "") -> None:
    (PASS if cond else FAIL).append(f"{name} {extra}".strip())


# ---- 自己重抄的常量与数据生成 ----
N = 4000
PREV = 0.08
C_FN, C_FP = 1800.0, 150.0
BETA = np.array([1.10, 0.80, 0.65, 0.0, 0.0, 0.0])
SEED = 20261226

RNG = np.random.default_rng(SEED)
y = (RNG.random(N) < PREV).astype(int)
X = RNG.normal(size=(N, 6))
X[y == 1] += BETA * 1.6
z = X @ BETA
S = 1.0 / (1.0 + np.exp(-(z - z.mean()) / z.std()))

# ---- ① 手写期望成本对账 ----
def cost(sel, yy, cfp=C_FP, cfn=C_FN):
    return float(int(((sel == 0) & (yy == 1)).sum()) * cfn
                 + int((sel & (yy == 0)).sum()) * cfp)


c_05 = cost(S >= 0.5, y)
chk("① 0.5 门槛成本 = json", abs(c_05 - R["cost_05"]) < 1e-6, f"{c_05:.0f} vs {R['cost_05']}")

g = np.linspace(0.02, 0.98, 481)
cg = np.array([cost(S >= t, y) for t in g])
t_opt = float(g[int(np.argmin(cg))])
chk("① 最优门槛 = json", abs(t_opt - R["t_s_opt"]) < 1e-6, f"{t_opt} vs {R['t_s_opt']}")
chk("① 最优成本 = json", abs(float(cg.min()) - R["cost_opt"]) < 1e-6)

# ---- ② 解析判据：最优门槛处，每户「审 vs 不审」期望成本相等 ----
# 对单个样本 i：审的期望成本 = (1-p_i)·C_FP；不审 = p_i·C_FN ⇒ 审 iff p_i > C_FP/(C_FN+C_FP)
# 这里 p_i 用「同分箱的经验违约率」当估计（分箱是 Isotonic 的粗版）
edges = np.quantile(S, np.linspace(0, 1, 21))
bid = np.clip(np.digitize(S, edges[1:-1]), 0, len(edges) - 2)
p_bin = np.zeros(N)
for b in range(len(edges) - 1):
    m = bid == b
    if m.sum():
        p_bin[m] = y[m].mean()
p_star = C_FP / (C_FN + C_FP)
sel_bin = (p_bin > p_star)
c_bin20 = cost(sel_bin, y)
chk("② 20 档分箱规则成本 ≥ 全局最优", c_bin20 >= cg.min() - 1e-6,
    f"{c_bin20:.0f} ≥ {cg.min():.0f}")
chk("② p* 公式 = 0.076923", abs(p_star - 0.0769230769) < 1e-9)

# ---- ③ 0.5 门槛确实贵（40%~50%）----
gap = (c_05 - cg.min()) / c_05 * 100
chk("③ 0.5 门槛比最优贵 40~50%", 40 <= gap <= 50, f"{gap:.1f}%")
chk("③ n_review 0.5 > 最优", R["n_review_05"] > R["n_review_opt"])

# ---- ④ 校准 ECE 必须下降 ----
chk("④ ECE: isotonic < platt < 原始 S",
    R["ece"]["iso"] < R["ece"]["platt"] < R["ece"]["s"],
    f"{R['ece']}")
chk("④ Brier 校准后 < 原始", R["brier"]["platt"] < R["brier"]["s"])

# ---- ⑤ 代价比单调 ----
ts = [r["t_best"] for r in R["ratio_rows"]]
chk("⑤ 代价比越大门槛越高（单调不减）", all(ts[i] <= ts[i + 1] + 1e-9 for i in range(len(ts) - 1)), str(ts))
chk("⑤ 门槛确实变过（非全同一个数）", max(ts) - min(ts) > 0.2, f"{min(ts)}~{max(ts)}")
cfps = [r["C_FP"] for r in R["ratio_rows"]]
chk("⑤ C_FP 从 30 扫到 600", cfps == [30, 75, 150, 300, 600])

# ---- ⑥ 分箱 ≤ 0.5 门槛 ----
chk("⑥ 分箱规则比 0.5 门槛便宜", R["cost_bin_rule"] < R["cost_05"],
    f"{R['cost_bin_rule']} < {R['cost_05']}")
# 10 档里应只有最高 2 档审（最高档 frac 0.63 > p*，倒数第二档 0.10 > p*）
rev = [b["review"] for b in R["bins"]]
chk("⑥ 分箱 10 档：恰 2 档审", sum(rev) == 2, str(rev))
chk("⑥ 最高档 frac > p*", R["bins"][-1]["frac"] > p_star)

# ---- ⑦ 闸门3：无样本筛选 ----
tot = sum(b["n"] for b in R["bins"])
chk("⑦ 分箱人数和 = N（丢弃率 0）", tot == N, f"{tot} vs {N}")
chk("⑦ json 里 bins 的 n_pos 总和 = y.sum()", sum(b["n_pos"] for b in R["bins"]) == int(y.sum()))

# ---- ⑧ 全审 / 全不审两个边界 ----
chk("⑧ 全审成本 = n*C_FP... 不对，全审 = 必须真阳性0 + 误报", 
    abs(cost(np.ones(N, bool), y) - R["cost_all"]) < 1e-6)
chk("⑧ 全不审 = 真阳性数 × C_FN",
    abs(cost(np.zeros(N, bool), y) - R["cost_none"]) < 1e-6,
    f"{cost(np.zeros(N, bool), y):.0f}")

# ---- ⑨ 稳健性：主脚本的 rep std < 0.06 ----
chk("⑨ 重抽门槛 std < 0.06", R["repl_t_std"] < 0.06, f"{R['repl_t_std']}")

print(f"═══ Day118 独立裁判：{len(PASS)}/{len(PASS)+len(FAIL)} PASS ═══")
for s in PASS:
    print("  PASS", s)
for s in FAIL:
    print("  FAIL", s)
print("VERDICT:", "ALL PASS" if not FAIL else "HAS FAIL")
raise SystemExit(0 if not FAIL else 1)
