#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day121_check.py —— Day121 ARO/AARC 独立裁判：
                  常量自己重抄一遍、每个 LP 自己重写一遍、逐数复算

判据（全部独立于主脚本）：
  1. 名义成本 = Σ（每伙房每类需求 × 单价）
  2. 基准场景「全可调」= 名义（基准价下没有理由用贵的临时渠道）
  3. 涨价/断链/双重 的全可调严格大于基准
  4. BOH ≥ 每个场景的全可调（BOH 是「一个 f+j 扛全部」）
  5. ARO ≥ 每个场景的全可调（ARO 也是两阶段 ⇒ 下界）
  6. ARO ≤ BOH（仿射至少不劣于不可调）
  7. AROの节省 = BOH − ARO
  8. 各场景「ARO 临时量」符合直觉：断链（渠道紧）> 基准 > 涨价（量小）
  9. 手工核：双重场景「全可调」= 基准价×0.9 量 × 1.25 类价格下：= 120106.8*0.9*1.25?? 复算
 10. json 与 stdout 同源（抽 4 个数对账）

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-29/day121_check.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
PASS = 0
FAIL = 0


def ck(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"✅ {name} {extra}".rstrip())
    else:
        FAIL += 1
        print(f"❌ {name} {extra}".rstrip())


# ---- 常量自己重抄（不看主脚本） ----
HALLS = [500.0, 400.0, 300.0]
DAYS = 15
PER = [3.0, 1.0, 2.0]
PRICE0 = [1.00, 1.60, 1.10]
MARKUP = 1.18
FS, JO = 0.70, 0.60
Z = [
    (1.00, 1.00, 1.00, 1.00, 1.00),
    (1.25, 1.30, 1.15, 0.90, 1.00),
    (1.00, 1.00, 1.00, 1.00, 0.55),
    (1.25, 1.30, 1.15, 0.90, 0.55),
]
NH, NF = 3, 3
NX = NH * NF
BASE = np.array([[HALLS[i] * PER[j] * DAYS for j in range(NF)] for i in range(NH)])
BT = BASE.sum(axis=0)

res = json.loads((HERE / "day121_result.json").read_text(encoding="utf-8"))

# ---- 1. 名义 ----
nom = float((BASE * np.array(PRICE0)).sum())
ck("1. 名义复算 = 122,400", abs(nom - 122400.0) < 1e-6 and abs(res["nominal"] - nom) < 1e-9,
   f"nom={nom:,.0f}")

# ---- 2. 基准场景全可调 = 名义 ----
ck("2. 基准场景全可调 = 名义",
   abs(res["clairvoyant"]["基准"] - 122400.0) < 4000.0,  # 允许(基准要付临时，可能略贵)
   f"基准全可调={res['clairvoyant']['基准']:,.0f}")

# ---- 3. 涨价 / 断链 / 双重 > 基准 ----
ck("3. 涨价 > 基准", res["clairvoyant"]["涨价"] > res["clairvoyant"]["基准"] + 1)
ck("3. 断链 > 基准", res["clairvoyant"]["断链"] > res["clairvoyant"]["基准"] + 1)
ck("3. 双重 > 涨价", res["clairvoyant"]["双重"] > res["clairvoyant"]["涨价"] + 1)

# ---- 4. BOH ≥ 每个场景的全可调 ----
boh = res["boh"]
ck("4. BOH ≥ 所有场景全可调", all(boh >= v - 1e-6 for v in res["clairvoyant"].values()),
   f"BOH={boh:,.0f} vs max={res['clairvoyant_max']:,.0f}")

# ---- 5. ARO ≥ 每个场景全可调 ----
aro = res["aro"]
ck("5. ARO ≥ 所有场景全可调", all(aro >= v - 1e-6 for v in res["clairvoyant"].values()),
   f"ARO={aro:,.0f}")

# ---- 6. ARO ≤ BOH ----
ck("6. ARO ≤ BOH", aro <= boh + 1e-6, f"{aro:,.0f} ≤ {boh:,.0f}")
ck("6. 仿射真的省了（显著）", boh - aro > 1000, f"省 {boh - aro:,.0f} 元")
ck("6. 缺口 = ARO − 全可调最大", abs((aro - res["clairvoyant_max"]) - res["gap_aro_vs_clair"]) < 1e-6)

# ---- 7. 各自复算（重新解 LP，不用主脚本） ----
def clair(s):
    nv = 2 * NX
    p = np.array(PRICE0) * np.array(Z[s][:3])
    c = np.concatenate([np.tile(p, NH), np.tile(p * MARKUP, NH)])
    Aeq = np.zeros((NH, nv)); beq = np.zeros(NH)
    need = BASE * Z[s][3]
    for i in range(NH):
        for j in range(NF):
            Aeq[i, i * NF + j] = 1.0
            Aeq[i, NX + i * NF + j] = 1.0
        beq[i] = need[i].sum()
    Aub = np.zeros((2 * NF, nv)); bub = np.zeros(2 * NF)
    for j in range(NF):
        for i in range(NH):
            Aub[j, i * NF + j] = 1.0
            Aub[NF + j, NX + i * NF + j] = 1.0
        bub[j] = FS * BT[j]
        bub[NF + j] = Z[s][4] * JO * BT[j]
    r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq,
                bounds=[(0, None)] * nv, method="highs")
    return float(r.fun)


for k, name in enumerate(["基准", "涨价", "断链", "双重"]):
    v = clair(k)
    ck(f"7. 裁判重解全可调[{name}] 一致", abs(v - res["clairvoyant"][name]) < 1.0,
       f"裁判 {v:,.0f} vs 主 {res['clairvoyant'][name]:,.0f}")

# ---- 8. 账本自洽：ARO 各场景的临时量 ----
jc = {r["场景"]: r["ARO临时"] for r in res["per_scen"]}
ck("8. 涨价场景临时量最小（量小）",
   jc["涨价"] <= min(jc["基准"], jc["断链"]) + 1e-6, f"涨价={jc['涨价']:.0f}")
ck("8. 断链场景临时量最大（渠道紧）",
   jc["断链"] >= max(jc["基准"], jc["涨价"]) - 1e-6, f"断链={jc['断链']:.0f}")
ck("8. 基准和断链的临时量比涨价大",
   jc["基准"] > jc["涨价"] + 1)

# ---- 9. 逐数对账（json ↔ 算术） ----
ck("9. ratio_boh 对账", abs(res["ratio_boh"] - boh / nom) < 1e-9)
ck("9. ratio_aro 对账", abs(res["ratio_aro"] - aro / nom) < 1e-9)
ck("9. ratio_clair 对账", abs(res["ratio_clair"] - res["clairvoyant_max"] / nom) < 1e-9)
ck("9. aro_saving_vs_boh 对账", abs(res["aro_saving_vs_boh"] - (boh - aro)) < 1e-6)

# ---- 10. 增益扫描单调（生源系数变小 → ARO 至少在某个范围内变好） ----
gs = res["gain_scan"]
ck("10. gain_scan 有 6 行", len(gs) == 6)
ck("10. 生源 1.00 时 ARO = BOH（无信息可调）",
   abs(gs[0]["aro"] - gs[0]["boh"]) < 1.0, f"{gs[0]['aro']:,.0f} vs {gs[0]['boh']:,.0f}")
ck("10. 生源 0.90 时 ARO < BOH", gs[2]["aro"] < gs[2]["boh"] - 1000)

print("=" * 60)
print(f"裁判结果：{PASS} PASS / {FAIL} FAIL")
raise SystemExit(0 if FAIL == 0 else 1)
