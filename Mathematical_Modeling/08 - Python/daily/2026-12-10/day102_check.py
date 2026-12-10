# -*- coding: utf-8 -*-
"""
Day102 独立裁判（checker）—— 不复用主脚本任何函数，只读 day102_result.json 做对签。
做法：
  ① 用**暴力网格**重新找一维最优（x1 + x2 = 2.0 线上，步长 1e-5）；
  ② 用**差分**独立估 ∂f*/∂D（中心差分，ΔD=1e-3），与主脚本的解析 λ 比；
  ③ 用**独立的整泵枚举**（自写，不用主脚本的 stair_candidates）复核台阶版最优值；
  ④ 断言主脚本的 Hessian 正定性结论（用数值 Hessian 复算）。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-10/day102_check.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = np.array([1.20, 3.40])
T = np.array([0.55, 0.85])
A = np.array([2.20, 1.60])
BETA = np.array([1.00, 0.55])
CAP0 = 1.75
X1MIN = 0.50
D = 2.00
P = 1.852
FIXED = 0.55
FIXED_PER_UNIT = 0.08
PUMP1, PUMP2 = 0.30, 0.35


def f(x1, x2):
    return (C[0] * x1 + T[0] * x1 ** 2 + A[0] * x1 ** P
            + C[1] * x2 + T[1] * x2 ** 2 + A[1] * x2 ** P)


def feasible(x1, x2, demand, cap=CAP0):
    return (x1 >= X1MIN - 1e-12 and x2 >= -1e-12 and abs(x1 + x2 - demand) < 1e-9
            and BETA[0] * x1 + BETA[1] * x2 <= cap + 1e-12)


def best_on_line(demand, cap=CAP0, n=200001):
    lo, hi = X1MIN, demand
    xs = np.linspace(lo, hi, n)
    x2 = demand - xs
    ok = (BETA[0] * xs + BETA[1] * x2 <= cap + 1e-12) & (x2 >= -1e-12)
    if not ok.any():
        return None
    vals = np.where(ok, f(xs, x2), np.inf)
    i = int(np.argmin(vals))
    return float(xs[i]), float(vals[i])


def numeric_hessian(x, h=1e-5):
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei = np.eye(2)[i] * h
            ej = np.eye(2)[j] * h
            H[i, j] = (f(*(x + ei + ej)) - f(*(x + ei - ej)) - f(*(x - ei + ej)) + f(*(x - ei - ej))) / (4 * h * h)
    return H


def stair_bruteforce(demand, cap=CAP0, maxp=9):
    """独立枚举：每站 0..9 台，最后一台可按 1/20 的细粒度半载"""
    best = np.inf
    arg = None
    fracs = np.round(np.arange(0.0, 1.0001, 0.05), 3)
    for k1 in range(0, maxp + 1):
        for k2 in range(0, maxp + 1):
            if k1 == 0 and k2 == 0:
                continue
            for g1 in fracs:
                x1 = k1 * PUMP1 + g1 * PUMP1
                x2 = demand - x1
                if x2 < -1e-12:
                    continue
                if x2 > k2 * PUMP2 + PUMP2 + 1e-12:
                    continue
                if not feasible(x1, x2, demand, cap):
                    continue
                kk1 = int(np.ceil(x1 / PUMP1 - 1e-12))
                kk2 = int(np.ceil(max(x2, 0) / PUMP2 - 1e-12))
                v = f(x1, x2) + FIXED * (kk1 + kk2) + FIXED_PER_UNIT * (kk1 + kk2) * demand
                if v < best:
                    best = v
                    arg = (kk1, kk2, x1, x2)
    return float(best), arg


def main():
    res = json.loads((HERE / "day102_result.json").read_text(encoding="utf-8"))
    out = {}

    # ① 一维暴力
    x1b, fb = best_on_line(D)
    out["best_1d"] = {"x1": x1b, "f": fb}
    d_f = abs(fb - res["scan_1d"]["f"])
    d_x = abs(x1b - res["scan_1d"]["x1"])
    print(f"① 暴力扫描：x1={x1b:.6f} f={fb:.10f}；主脚本 x1={res['scan_1d']['x1']:.6f} "
          f"⇒ Δf={d_f:.2e} Δx1={d_x:.2e}")

    # ② 差分估 ∂f*/∂D
    h = 1e-3
    fp = best_on_line(D + h)[1]
    fm = best_on_line(D - h)[1]
    lam_num = (fp - fm) / (2 * h)
    out["lambda_numeric"] = lam_num
    print(f"② 中心差分 ∂f*/∂D = {lam_num:.6f}（主脚本 KKT 的 μ = {res['dual']['mu']:.6f}，"
          f"差 {abs(lam_num - res['dual']['mu']):.2e}）")

    # ③ 台阶版
    sb, arg = stair_bruteforce(D)
    out["stair"] = {"value": sb, "arg": arg}
    print(f"③ 独立整泵枚举：{sb:.6f} @ {arg}；主脚本 {res['stair']['best_value']:.6f} ⇒ "
          f"差 {abs(sb - res['stair']['best_value']):.4f}")

    # ④ 数值 Hessian
    xs = []
    for x1 in np.linspace(0.2, 2.0, 60):
        for x2 in np.linspace(0.2, 2.0, 60):
            xs.append(float(np.linalg.eigvalsh(numeric_hessian(np.array([x1, x2]))).min()))
    out["num_hess_min"] = min(xs)
    print(f"④ 数值 Hessian 最小特征值（3600 点）：{min(xs):.4f}（>0 与主脚本结论一致）")

    # ⚠ 台阶版的裁判粒度是 0.05 台（主脚本 0.00025 台）⇒ 裁判值只会**略高**，
    #   判据写成「裁判 ≥ 主脚本 且 差距 < 1e-3（= 粒度造成的代价差）」
    stair_ok = (sb >= res["stair"]["best_value"] - 1e-9) and (sb - res["stair"]["best_value"] < 1e-3)
    ok = (d_f < 1e-6) and (abs(lam_num - res["dual"]["mu"]) < 1e-3) \
         and stair_ok and (min(xs) > 0) and (d_x < 1e-5)
    out["pass"] = bool(ok)
    (HERE / "day102_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("裁判结论：", "PASS" if ok else "FAIL")
    assert ok, "裁判未通过"


if __name__ == "__main__":
    main()
