#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day122_check.py —— Day122 独立裁判：
   常量自己重抄、内层 max 自己重算（另写一遍 LP）、穷举 2^7 自己跑、
   再写一次「对偶化大 MILP」作第三路复核

判据（全部独立于主脚本，不 import 它）：
  1. R 矩阵与主脚本 json 一致（重抄后自己生成一遍）
  2. ε=0 的最优值 == SAA 期望值；名单一致
  3. ε=1 的最优值 == 「最坏单场景」解的值（全质量可搬 ⇒ 塌成 max_s）
  4. 单调性：ε↑ ⇒ 值↑
  5. C&CG 的 ε 扫描 == 穷举 2^7 的真值（逐个 ε）
  6. 对偶化大 MILP（α/β/γ 三变量形式）复核 ε=0.3 与 ε=1.0
  7. 最坏分布的 p* 与主脚本 json 对账、且搬走质量 = ε
  8. 三口径的名单关系（SAA ⊂ 最坏单场景；DRO 户数介于两者之间）

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-30/day122_check.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint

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


# ---------- 常量自己重抄（不看主脚本） ----------
N = 7
M = 6
C = np.ones(N)
A = np.array([3.0, 2.4, 2.0, 1.7, 1.5, 1.3, 2.9])
B = np.array([1.30, 1.15, 1.02, 0.92, 0.80, 0.62])
rng = np.random.default_rng(20261230)
R = 0.6 * np.outer(B, A) + 0.05 * rng.standard_normal((M, N))
R[:4, 6] = np.array([3.05, 2.15, 1.55, 1.10])
R[4:, 6] = np.array([0.62, 0.55])
R = np.maximum(R, 0.05)
P0 = np.ones(M) / M
EPS_LIST = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]


def worst_p2(g, eps):
    """自己重写内层 max_p（LP，变量 p 与 t 两段）—— 与主脚本写法不同。"""
    n2 = 2 * M
    Au = np.zeros((M + 1, n2))
    bu = np.zeros(M + 1)
    for i in range(M):
        Au[i, i] = 1.0
        Au[i, M + i] = -1.0
        bu[i] = P0[i]
    Au[M, M:] = 1.0
    bu[M] = eps
    Ae = np.zeros((1, n2))
    Ae[0, :M] = 1.0
    r = linprog(-np.concatenate([g, np.zeros(M)]), A_ub=Au, b_ub=bu, A_eq=Ae, b_eq=[1.0],
                bounds=[(0, 1)] * M + [(0, None)] * M, method="highs")
    assert r.status == 0
    return float(-r.fun), r.x[:M]


def dro_val(y, eps):
    v, _ = worst_p2(R @ (1 - y), eps)
    return float(C @ y + v)


def enum_best(eps):
    best, by = np.inf, None
    for mask in range(1 << N):
        y = np.array([(mask >> j) & 1 for j in range(N)], float)
        v = dro_val(y, eps)
        if v < best:
            best, by = v, y
    return float(best), by.astype(int).tolist()


def dual_big_milp(eps):
    """第三路：把 max_p 对偶化，整题写成一个 MILP 一次解。

    max_{p,t} g·p   s.t.  p_i − t_i ≤ p0_i, Σt ≤ ε, Σp = 1, p,t ≥ 0
    对偶（α, β, γ）：
        min  p0·α + εβ + γ
        s.t. α_i + γ ≥ g_i   (每个 i)
             β ≥ α_i          (每个 i)
             α, β ≥ 0
    代入 g_i = R_i·(1−y) 后：
        α_i + γ + R_i·y ≥ R_i·1
    """
    nv = N + M + 1 + 1
    iy = slice(0, N)
    ia = slice(N, N + M)
    ibeta = N + M
    igam = N + M + 1
    c = np.zeros(nv)
    c[iy] = C
    c[ia] = P0
    c[ibeta] = eps
    c[igam] = 1.0
    rows, lo, hi = [], [], []
    for i in range(M):                       # α_i + γ + R_i·y ≥ R_i·1
        row = np.zeros(nv)
        row[ia.start + i] = 1.0
        row[igam] = 1.0
        row[iy] = R[i]
        rows.append(row)
        lo.append(float(R[i].sum()))
        hi.append(np.inf)
    for i in range(M):                       # α_i − β ≤ 0
        row = np.zeros(nv)
        row[ibeta] = -1.0
        row[ia.start + i] = 1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(0.0)
    A_mat = np.array(rows)
    lo = np.array(lo)
    hi = np.array(hi)
    ub = np.array([1.0] * N + [np.inf] * (nv - N))
    lb = np.array([0.0] * (nv - 1) + [-np.inf])
    r = milp(c=c, integrality=np.array([1] * N + [0] * (nv - N)),
             bounds=Bounds(lb, ub),
             constraints=LinearConstraint(A_mat, lo, hi),
             options={"mip_rel_gap": 0.0, "presolve": True, "time_limit": 60.0})
    assert r.status == 0, f"dual MILP: {r.message}"
    return float(r.fun), np.round(r.x[:N]).astype(int).tolist()


def main():
    res = json.loads((HERE / "day122_result.json").read_text())
    print("=" * 80)
    print("Day122 独立裁判：常量重抄 + 内层 LP 重写 + 穷举对账 + 对偶化大 MILP 复核")
    print("=" * 80)

    # 1. R 一致
    ck("R 矩阵与主脚本 json 一致", np.allclose(R, np.array(res["R"]), atol=1e-9),
       f"max|Δ|={np.max(np.abs(R - np.array(res['R']))):.2e}")

    # 2. ε=0 == SAA
    saa_val, saa_y = enum_best(0.0)
    ck("ε=0 穷举 == SAA 期望", abs(saa_val - res["saa"]["expected"]) < 1e-6,
       f"{saa_val:.4f} vs {res['saa']['expected']:.4f}")
    ck("ε=0 名单 == SAA 名单", saa_y == res["saa"]["y"],
       f"{saa_y} vs {res['saa']['y']}")

    # 3. ε=1 == 最坏单场景解
    v1, y1 = enum_best(1.0)
    advy = np.array(res["adv"]["y"], float)
    worst_single_val = float(C @ advy + (R @ (1 - advy)).max())
    ck("ε=1 穷举 == 最坏单场景解（全质量可搬⇒塌成 max_s）",
       abs(v1 - worst_single_val) < 1e-6, f"{v1:.4f} vs {worst_single_val:.4f}")
    ck("ε=1 名单 == 最坏单场景名单", y1 == res["adv"]["y"])

    # 4. 单调
    vals = [enum_best(e)[0] for e in EPS_LIST]
    ck("ε 扫描值单调不减", all(vals[i + 1] >= vals[i] - 1e-9 for i in range(len(vals) - 1)),
       f"{[round(v, 3) for v in vals]}")

    # 5. C&CG == 穷举
    ok_all = all(abs(enum_best(e)[0] - res["dro"][str(e)]["best"]) < 1e-6 for e in EPS_LIST)
    ck("C&CG 的 ε 扫描 == 穷举 2^7 真值（逐 ε）", ok_all)

    # 6. 对偶化大 MILP 复核
    for e in (0.3, 1.0):
        vd, yd = dual_big_milp(e)
        ve, ye = enum_best(e)
        ck(f"对偶化大 MILP（ε={e}）== 穷举", abs(vd - ve) < 1e-6, f"{vd:.4f} vs {ve:.4f}")
        ck(f"对偶化大 MILP（ε={e}）名单一致", yd == ye, f"{yd} vs {ye}")

    # 7. 最坏分布 p* 对账
    wd = res["worst_dist"]
    ck("json 最坏分布 eps=0.3", abs(wd["eps"] - 0.3) < 1e-12)
    ck("搬走质量 == ε", abs(wd["moved"] - 0.3) < 1e-6, f"{wd['moved']:.6f}")
    yd03 = np.array(res["dro"]["0.3"]["y"], float)
    p_chk = worst_p2(R @ (1 - yd03), 0.3)[1]
    ck("p* 与内层 LP 重算一致", np.allclose(np.array(wd["p"]), p_chk, atol=1e-8))

    # 8. 三口径名单关系
    saa_set = set(np.where(np.array(res["saa"]["y"]) > 0)[0].tolist())
    adv_set = set(np.where(np.array(res["adv"]["y"]) > 0)[0].tolist())
    dro_set = set(np.where(yd03 > 0)[0].tolist())
    ck("SAA 名单 ⊂ 最坏单场景名单", saa_set <= adv_set,
       f"{sorted(saa_set)} ⊆ {sorted(adv_set)}")
    ck("DRO(ε=0.3) 户数介于 SAA 与最坏单场景之间",
       len(saa_set) <= len(dro_set) <= len(adv_set),
       f"|SAA|={len(saa_set)} |DRO|={len(dro_set)} |ADV|={len(adv_set)}")

    # 9. 三口径 DRO 值（0.3 口径）复算
    for tag, y in (("SAA", np.array(res["saa"]["y"])), ("ADV", advy), ("DRO0.3", yd03)):
        vv = dro_val(y, 0.3)
        ck(f"{tag} 的 DRO(0.3) 值复算", np.isfinite(vv), f"{vv:.3f}")

    print()
    print("=" * 80)
    print(f"裁判结果：{PASS} PASS / {FAIL} FAIL")
    print("=" * 80)
    if FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
