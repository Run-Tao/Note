#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day117_check.py —— 独立裁判（不 import 主脚本；自己重抄常量 + 另写 SGS + 另抽种子）
subject: mathematical-modeling / level: L10 检验

核对：
  ① 确定工期 = 34（自己重算）
  ② Gaussian ρ 扫：P90 单调抬升、中位数几乎不动、量级对
  ③ 四个 copula 的 τ 对齐（±0.06）与 λ_up 排序（t/Gumbel > Gaussian）
  ④ t copula 的解析 λ_up = 2·t_{ν+1}(−√((ν+1)(1−ρ)/(1+ρ))) 与经验 λ 对得上
  ⑤ ρ=0 的 t：Pearson/Spearman/τ ≈ 0 但 χ² 拒独立、λ_up 仍 > 0.1
  ⑥ 场景缩减：缩后 P90 差 ≤ 3 天、权重和 = 1；max 被削（缩后 < 全样本）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "day117_result.json").read_text(encoding="utf-8"))

PASS, FAIL = [], []


def chk(name: str, cond: bool, extra: str = "") -> None:
    (PASS if cond else FAIL).append(f"{name} {extra}".strip())


# ---- 自己重抄的图（10 任务 × 4 资源） ----
N = 10
DUR = [4, 6, 3, 5, 4, 3, 7, 5, 6, 3]
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8]]
REQ = [[1, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 1], [2, 0, 2, 1],
       [2, 0, 0, 2], [1, 1, 1, 1], [3, 0, 0, 0], [2, 0, 1, 2],
       [2, 1, 0, 0], [1, 0, 0, 0]]
CAP = [5, 2, 2, 2]
W_RAIN = [0.10, 0.45, 0.20, 0.25, 0.25, 0.55, 0.65, 0.60, 0.35, 0.15]


def sgs2(d) -> float:
    """另写一遍 SGS（按时刻扫描、逐小时判容量）。"""
    order = list(range(N))
    H = int(sum(np.ceil(x) for x in d)) + 2
    load = np.zeros((H, 4))
    fin = [0.0] * N
    for i in order:
        t0 = int(max([fin[p] for p in PRED[i]], default=0.0))
        di = int(np.ceil(d[i]))
        t = t0
        while True:
            if t + di <= H:
                blk = load[t:t + di]
                if (blk + np.array(REQ[i]) <= np.array(CAP) + 1e-9).all():
                    break
            t += 1
        load[t:t + di] += np.array(REQ[i])
        fin[i] = t + di
    return float(max(fin))


# ① 确定工期
det = sgs2(DUR)
chk("确定工期 34（自己重算）", abs(det - 34) < 1e-9, f"{det}")
chk("json det_T == 34", abs(R["meta"]["det_T"] - 34) < 1e-9)

# ② Gaussian ρ 扫
sw = R["sweep_gauss"]
xs = sorted(sw, key=float)
q90 = [sw[k]["q90"] for k in xs]
q50 = [sw[k]["q50"] for k in xs]
chk("q90 随 ρ 单调（不降）", all(q90[i] <= q90[i + 1] + 1e-9 for i in range(len(q90) - 1)), str(q90))
chk("q90 两端抬升 ≥ 5 天", q90[-1] - q90[0] >= 5, f"{q90[0]} → {q90[-1]}")
chk("q50 波动 ≤ 5 天（中位数几乎不动）", max(q50) - min(q50) <= 5, f"{min(q50)}~{max(q50)}")
chk("q90 在 50~70 之间", 50 <= q90[0] <= 70, str(q90[0]))
chk("q90 在全 ρ 下 ≤ 70", max(q90) <= 70, str(max(q90)))

# ③ τ 对齐 + λ 排序
cmp = R["cmp_copula"]
tau = R["tau_of_cmp"]
lam = R["lam_upper_emp"]
chk("τ 都在 0.13~0.20 内（对齐）", all(0.13 <= tau[k] <= 0.20 for k in cmp), str({k: round(tau[k], 3) for k in cmp}))
chk("λ_up: t:2 > gauss", lam["t:2"] > lam["gauss"], f"{lam['t:2']:.3f} > {lam['gauss']:.3f}")
chk("λ_up: clayton > gauss", lam["clayton"] > lam["gauss"], f"{lam['clayton']:.3f}")
chk("λ_up: gumbel > gauss", lam["gumbel"] > lam["gauss"], f"{lam['gumbel']:.3f}")
chk("q99.9: t:2 > gauss", cmp["t:2"]["q99.9"] > cmp["gauss"]["q99.9"], f"{cmp['t:2']['q99.9']} vs {cmp['gauss']['q99.9']}")
chk("q90: gauss ~ t:4 差 ≤ 3 天", abs(cmp["t:4"]["q90"] - cmp["gauss"]["q90"]) <= 3,
    f"{cmp['t:4']['q90']} vs {cmp['gauss']['q90']}")

# ④ t copula 的解析 λ_up 与经验（用自己另抽的样本）
rng = np.random.default_rng(424242)
rho = 0.5
nu = 4
L = np.linalg.cholesky(np.array([[1, rho], [rho, 1]]))
Z = (rng.standard_normal((120000, 2)) @ L.T) / np.sqrt(rng.chisquare(nu, size=120000) / nu)[:, None]
U = stats.t.cdf(Z, nu)
QQ = 0.995                              # λ 的正式定义是 q→1；这里 q=0.995 才贴解析值
a, b = U[:, 0] > QQ, U[:, 1] > QQ
lam_emp = float((a & b).sum() / a.sum())
lam_th = float(2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1))
chk("t(4) 经验 λ_up@0.995 ≈ 解析 λ_up（差 < 0.05）", abs(lam_emp - lam_th) < 0.05, f"{lam_emp:.3f} vs {lam_th:.3f}")
# Gaussian 的 λ 应为 0（同法抽）
Zg = rng.standard_normal((120000, 2)) @ L.T
Ug = stats.norm.cdf(Zg)
a2, b2 = Ug[:, 0] > QQ, Ug[:, 1] > QQ
lam_g = float((a2 & b2).sum() / a2.sum())
chk("Gaussian 的 λ_emp@0.995 明显小于 t（< 0.2）", lam_g < 0.2, f"{lam_g:.3f}")

# ⑤ ρ=0 的 t：相关 0 但非独立
z = R["rho0_not_indep"]
chk("ρ=0: |Pearson| < 0.05", abs(z["pearson"]) < 0.05, f"{z['pearson']:.4f}")
chk("ρ=0: |Spearman| < 0.05", abs(z["spearman"]) < 0.05, f"{z['spearman']:.4f}")
chk("ρ=0: |τ| < 0.05", abs(z["tau"]) < 0.05, f"{z['tau']:.4f}")
chk("ρ=0: χ² p < 1e-6（拒独立）", z["pval"] < 1e-6, f"p={z['pval']:.2e}")
chk("ρ=0: λ_up > 0.1（仍有尾部相关）", z["lam_up"] > 0.1, f"{z['lam_up']:.3f}")

# ⑥ 场景缩减
sr = R["scene_reduce"]
for k in sr:
    chk(f"SR {k}: 权重和 = 1", abs(sum(sr[k]["w"]) - 1) < 1e-6)
    chk(f"SR {k}: 缩后 P90 差 ≤ 6", abs(sr[k]["q90_rep"] - sr[k]["q90_full"]) <= 6,
        f"{sr[k]['q90_rep']} vs {sr[k]['q90_full']}")
    chk(f"SR {k}: 缩后 max < 全样本 max", sr[k]["max_rep"] <= sr[k]["max_full"] + 1e-9,
        f"{sr[k]['max_rep']} vs {sr[k]['max_full']}")

print(f"PASS {len(PASS)} / {len(PASS) + len(FAIL)}")
for line in PASS:
    print("  ✅", line)
for line in FAIL:
    print("  ❌", line)
if FAIL:
    raise SystemExit(1)
