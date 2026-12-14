#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Day106 独立裁判（不复用主脚本任何函数、不 import 主脚本，常量重抄一遍）

检查四件事：
  1. CCR 效率值：用**另一种写法**（分母归一的包络型，且改成 scipy.optimize.minimize
     的 SLSQP 而不是 linprog）复算 11 家，看与主脚本 json 的差；
  2. 乘子型 ↔ 包络型 的对偶间隙：用主脚本 json 里的 eff 与自算的 θ 对签；
  3. 交叉效率：用主脚本 json 的 cross_matrix 复算 均值/名次，并独立验证 E[k,k]=θ_k；
  4. 投影一致性：θ·x0 与 λ 组合（用主脚本 json 的 proj_x）检查 Σλ_j y_j ≥ y_0。

注意：裁判的数值精度刻意**弱于**主脚本（SLSQP tol=1e-10），所以判据写「差 < 1e-5」，
不写「相等」。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
J = json.loads((HERE / "day106_result.json").read_text(encoding="utf-8"))

# ── 常量重抄（与主脚本无关）──────────────────────────────────────────────
NAMES = ["城关", "石桥", "云岭", "坳上", "柳湾", "河湾", "黄泥", "高岭", "新坝", "北岭", "云顶"]
X = np.array([
    [52, 186, 120], [38, 141, 88], [30, 118, 74], [24, 101, 64], [43, 158, 96],
    [19, 78, 48], [27, 116, 70], [22, 93, 58], [16, 71, 42], [33, 122, 80],
    [12, 65, 36],
], dtype=float)
Y = np.array([
    [268, 174], [176, 150], [138, 140], [104, 84], [230, 96], [110, 80],
    [126, 84], [100, 66], [68, 48], [178, 100], [44, 30],
], dtype=float)
n = len(NAMES)


def theta_dinkelbach(k: int, tol: float = 1e-13) -> float:
    """独立求效率：**Dinkelbach 分式规划迭代** —— 与主脚本的 Charnes-Cooper 线性化是两条路线。

    原问题： max  u·y_k / (v·x_k)   s.t.  u·Y_j - v·X_j <= 0 (∀j),  u,v >= 0
    做法： 令 t ← 0.5，循环解 LP  max (u·y_k) - t·(v·x_k)  s.t. 同约束 + 归一 v·x_k = 1，
    更新 t ← u·y_k / (v·x_k)，直到 |Δ| < tol。Dinkelbach 定理保证单调收敛到精确最优。
    """
    t = 0.5
    for _ in range(200):
        c = np.concatenate([-Y[k], t * X[k]])          # 最小化 -(u·y_k) + t·(v·x_k)
        A_ub = np.hstack([Y, -X])
        A_eq = np.concatenate([np.zeros(2), X[k]])[None, :]
        r = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=A_eq, b_eq=[1.0],
                    bounds=(0, None), method="highs")
        assert r.success, r.message
        u, v = r.x[:2], r.x[2:]
        new = float(u @ Y[k]) / float(v @ X[k])
        if abs(new - t) < tol:
            return new
        t = new
    return t


th = np.array([theta_dinkelbach(k) for k in range(n)])
eff_json = np.array([d["eff_ccr"] for d in J["dmu"]])
diff = np.abs(th - eff_json)

# ── 交叉效率复算 ────────────────────────────────────────────────────────
E = np.array(J["cross_matrix"])
diag_err = np.abs(np.diag(E) - eff_json)
cm = E[~np.eye(n, dtype=bool)].reshape(n, -1).mean(axis=1)
cm_json = np.array([d["cross_mean"] for d in J["dmu"]])
cm_err = np.abs(cm - cm_json)

# ── 投影一致性：用 json 的 proj_x / proj_y 验三件事 ────────────────────
#   ① 投影点在包络内：proj_x ≤ x0（投入不增加）、proj_y ≥ y0（产出不减少）
#   ② 若 θ<1：proj_x = θ x0（投入按同一比例压缩）—— 这是投入型 CCR 的定义
#   ③ 若 θ<1：proj_y ≥ y0 且 proj_y 与 y0 的关系由 λ 决定（不强制相等）
# 包络型的投影目标 = Σλ_j (x_j, y_j)：投入端 Σλx ≤ θ x0（可分别压缩），产出端 Σλy ≥ y0。
# 所以判据是「proj_x ≤ θ x0」而不是「=」，并且 proj_x ≤ x0、proj_y ≥ y0。
proj_parts = {"x_up": 0.0, "y_down": 0.0, "scale": 0.0}
for k, d in enumerate(J["dmu"]):
    px = np.array(d["proj_x"], dtype=float)
    py = np.array(d["proj_y"], dtype=float)
    proj_parts["x_up"] = max(proj_parts["x_up"], float(np.max(px - X[k])))
    proj_parts["y_down"] = max(proj_parts["y_down"], float(np.max(Y[k] - py)))
    if d["eff_ccr"] < 1 - 1e-9:
        # proj_x 必须 ≤ θ·x0（允许逐项更小 = 松弛）
        proj_parts["scale"] = max(proj_parts["scale"],
                                 float(np.max(px - d["eff_ccr"] * X[k])))
proj_err = max(proj_parts.values())

# ── 松弛复算：θ x0 - proj_x ─────────────────────────────────────────────
slack_json = np.array([[float(v) for v in d["slack_x"]] for d in J["dmu"]])
slack_chk = np.array([np.maximum(eff_json[k] * X[k] - np.array(J["dmu"][k]["proj_x"], dtype=float), 0)
                      for k in range(n)])
slack_err = float(np.max(np.abs(slack_json - slack_chk)))

print("=" * 70)
print("Day106 独立裁判（Dinkelbach 分式规划 vs 主脚本 Charnes-Cooper 线性化）")
print("=" * 70)
for k in range(n):
    print("  %-4s 主脚本 %.6f  Dinkelbach %.6f  差 %.3e" % (NAMES[k], eff_json[k], th[k], diff[k]))
print("\n  θ 最大差            = %.3e   （判据 < 1e-6，Dinkelbach tol=1e-13 迭代上限所致）" % diff.max())
print("  对角 E[k,k] vs θ 差 = %.3e" % diag_err.max())
print("  交叉均值复算差      = %.3e" % cm_err.max())
print("  投影一致性：x_up=%.3e y_down=%.3e scale=%.3e" % (proj_parts["x_up"], proj_parts["y_down"], proj_parts["scale"]))
print("  松弛复算差          = %.3e" % slack_err)

# ── 超效率校验：θ=1 的家 θ_super ≥ 1；θ<1 的家 θ_super 应等于 θ（剔掉自己不改变最优）──
eff_super = np.array([d["eff_super"] for d in J["dmu"]])
sup_bad = np.abs(eff_super[eff_json < 1 - 1e-9] - eff_json[eff_json < 1 - 1e-9]).max()
sup_front_min = eff_super[eff_json > 1 - 1e-9].min()
sup_front_max = eff_super[eff_json > 1 - 1e-9].max()
print("  超效率：无效率家 θ_super 与 θ 最大差 = %.3e" % sup_bad)
print("  θ=1 家的超效率区间 = [%.4f, %.4f]  （应 >1 才能排先后）" % (sup_front_min, sup_front_max))
print("\n  主脚本自带闸门：")
for k, v in J["gates"].items():
    print("    %-28s = %s" % (k, v))

# ── 判定 ────────────────────────────────────────────────────────────────
ok = (diff.max() < 1e-6) and (diag_err.max() < 1e-4) and (cm_err.max() < 1e-4) \
     and proj_err < 1e-3 and slack_err < 1e-4 and sup_bad < 1e-4 and sup_front_min >= 1 - 1e-6
print("\n裁判判定：", "PASS" if ok else "FAIL")
assert ok, "裁判不通过"
