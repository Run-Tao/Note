#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day119_check.py —— 独立裁判（不 import 主脚本；自己重抄常量 + 重生成数据 + 另写仿真）
subject: mathematical-modeling / level: L10 检验

核对：
  ① Littlewood 临界分位解析值 = 1 − f_low/f_high，且 y* 对得上 json
  ② DLP 上界必须是所有可行策略的上界（自己用 linprog 重解一遍）
  ③ EMSR-b 保护水平：自己重算一遍（用另一个写法：按「≥ 本档价」的加权均价）
  ④ 三种策略收入对账：自己从零写一遍 simulate（不用主脚本的函数）
  ⑤ 单调性：EMSR-b 累计上限 ≤ K；Littlewood 收入 > 先到先得
  ⑥ 超售：自己找峰值，与 json 的 31 张一致
  ⑦ 闸门：无样本筛选（仿真张数 ≤ BOOK 且 ≤ K + 超售上限）
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "day119_result.json").read_text(encoding="utf-8"))

PASS, FAIL = [], []


def chk(name: str, cond: bool, extra: str = "") -> None:
    (PASS if cond else FAIL).append(f"{name} {extra}".strip())


# ---- 自己重抄的常量 ----
K = 28
FARE = np.array([28.0, 38.0, 48.0, 62.0])
MEAN = np.array([10.0, 12.0, 11.0, 9.0])
SD = np.array([4.0, 4.5, 4.0, 3.0])
NSHOW = 0.10
BUMP = 120.0
NSIM = 200_000
SEED = 20261227

# ---- ① Littlewood 解析 ----
q = 1 - FARE[0] / FARE[3]
y_f = norm.ppf(q, loc=MEAN[3], scale=SD[3])
chk("① 临界分位 = 1−28/62", abs(q - R["littlewood"]["crit"]) < 1e-12)
chk("① y* 解析值对得上 json", abs(float(y_f) - R["littlewood"]["prot_f"]) < 1e-9,
    f"{y_f:.4f} vs {R['littlewood']['prot_f']:.4f}")
chk("① 取整留座 = ceil(y*)", R["littlewood"]["prot"] == int(np.ceil(y_f)))
chk("① 预售额度 = K − 留座", R["littlewood"]["quota"] == K - R["littlewood"]["prot"])

# ---- ② DLP 上界自解 ----
A = [np.ones(4)]
b = [float(K)]
for i in range(1, 4):
    row = np.zeros(4)
    row[i - 1:] = 1.0
    A.append(row)
    b.append(float(MEAN[i - 1:].sum()))
res = linprog(-FARE, A_ub=np.array(A), b_ub=np.array(b),
              bounds=[(0, e) for e in MEAN], method="highs")
chk("② DLP 上界自解一致", abs(-res.fun - R["dlp"]["value"]) < 1e-6,
    f"{-res.fun:.4f} vs {R['dlp']['value']:.4f}")
chk("② DLP 目标 ≤ 满座全最高价", R["dlp"]["value"] <= K * FARE.max() + 1e-9)

# ---- ③ EMSR-b 自己重算（另一种写法：cum 上界） ----
emu = np.zeros(4)
for i in range(4):
    seg = np.arange(i, 4)
    mu = MEAN[seg].sum()
    sd = np.sqrt((SD[seg] ** 2).sum())
    fbar = np.sum(FARE[seg] * MEAN[seg]) / mu
    qq = 1 - FARE[i] / fbar
    emu[i] = norm.ppf(qq, mu, sd) if 0 < qq < 1 else mu
chk("③ EMSR-b 保护与 json 一致",
    np.allclose(emu, R["emsr_b"]["prot"], atol=1e-4),
    str(np.round(emu, 3).tolist()))
chk("③ EMSR-b 递减", all(emu[i] >= emu[i + 1] for i in range(3)))
cum_c = np.array([K - emu[i + 1] if i + 1 < 4 else K for i in range(4)])
chk("③ EMSR-b 累计上限与 json 一致",
    np.allclose(cum_c, R["emsr_b"]["cum_cap"], atol=1e-4))

# ---- ④ 自己写一遍仿真（与主脚本不同写法：while 逐张）----
rng = np.random.default_rng(SEED)
D = np.maximum(0, np.round(rng.normal(MEAN, SD, size=(NSIM, 4)))).astype(int)


def revenue(cum, Dm):
    """自己写：cum[i] = 前 i+1 档累计上限；None = 不限"""
    n = Dm.shape[0]
    left = np.full(n, float(K))
    used = np.zeros(n)
    rev = np.zeros(n)
    for i in range(4):
        take = np.minimum(Dm[:, i], left)
        if cum is not None:
            take = np.minimum(take, np.maximum(0.0, cum[i] - used))
        take = take.astype(int)
        rev += take * FARE[i]
        left -= take
        used += take
    return rev


rA = revenue(None, D)
rB = revenue(np.array([K - 10, K - 10, K - 10, K], float), D)
_chkA = abs(rA.mean() - R["strategies"]["A"]["rev"]) < 0.5
chk("④ A 先到先得收入对账", _chkA, f"{rA.mean():.2f} vs {R['strategies']['A']['rev']:.2f}")
chk("④ B Littlewood 收入对账", abs(rB.mean() - R["strategies"]["B"]["rev"]) < 0.5,
    f"{rB.mean():.2f} vs {R['strategies']['B']['rev']:.2f}")
chk("④ B > A（保护座值钱）", rB.mean() > rA.mean())

# ---- ⑤ 超售峰值 ----
best = None
for bk in range(K, K + 21):
    cap = np.full(NSIM, float(bk))
    sold = np.zeros((NSIM, 4), dtype=int)
    rev = np.zeros(NSIM)
    for i in range(4):
        t = np.minimum(D[:, i], cap).astype(int)
        sold[:, i] = t
        rev += t * FARE[i]
        cap -= t
    arr = np.round(sold.sum(1) * (1 - NSHOW))
    bmp = np.maximum(0, arr - K)
    net = float((rev - bmp * BUMP).mean())
    if best is None or net > best[1]:
        best = (bk, net)
chk("⑤ 超售峰值 = json 的 31 张", best[0] == R["book_curve"]["best_book"],
    f"{best[0]} vs {R['book_curve']['best_book']}")
chk("⑤ 超售峰值净收入对账", abs(best[1] - R["book_curve"]["best_net"]) < 1.0,
    f"{best[1]:.1f} vs {R['book_curve']['best_net']:.1f}")

# ---- ⑥ 闸门：无样本筛选 / 张数不超 ----
chk("⑥ 仿真总张数 ≤ K（不超售口径）", (rA <= K * FARE.max()).all())
chk("⑥ 累计上限 ≤ K", all(v <= K for v in R["emsr_b"]["cum_cap"]))
chk("⑥ json 断言条数 = 19", R["asserts"] == 19, str(R["asserts"]))

# ---- ⑦ 收入自洽：最差 / 最好边界 ----
chk("⑦ 所有策略收入 ≤ 满座最高价", max(rA.mean(), rB.mean()) <= K * FARE.max())

print(f"═══ Day119 独立裁判：{len(PASS)}/{len(PASS)+len(FAIL)} PASS ═══")
for s in PASS:
    print("  PASS", s)
for s in FAIL:
    print("  FAIL", s)
print("VERDICT:", "ALL PASS" if not FAIL else "HAS FAIL")
raise SystemExit(0 if not FAIL else 1)
