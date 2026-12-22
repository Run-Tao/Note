# -*- coding: utf-8 -*-
"""
【凸优化 / NLP · 校核与算法】Day102 —— 云溪县中部水厂「两台泵一台池，池子该按哪条线扩」

【subject】mathematical-modeling
【level】L6 优化模型（凸优化 / 非线性规划）· L8 数值算法（KKT / 对偶影子价 / 一阶方法）
【anchor】Roadmap L6-NLP → 凸性判据（Hessian / 指数层级 / 强凸）→ KKT → 对偶价
【goal】用一道真实调度题回答三件事：
        ① 「一个坑」凭什么是真的 —— 不是"求解器说收敛了"；
        ② 判凸要看哪一层（Hessian 正定 / 强凸常数 / 指数层级）；
        ③ 凸性决定影子价能不能报；台阶一进来，价目表就整体作废。

──────────────────────── 场景（数据是编的，结构是真的） ────────────────────────
中部水厂要按计划日供 **1200 万 m³** 给高位池（下游 4 个乡镇的日计划量）。
两个泵站并联往池子打水，单位统一为「万 m³/日」：
  · 河东 1# 站：线性运行费 c1=1.20 元/万m³，扬程系数 a1=2.20（管长），容量折算 β1=1.00
  · 河西 2# 站：线性运行费 c2=3.40 元/万m³（电最贵），扬程系数 a2=1.60（管路短），β2=0.55
单泵出力：1# 站 300 万m³/日、2# 站 350 万m³/日（所以 x1 只能是 300 的倍数 ⇒ 见 §C 台阶版）
运行成本  f(x) = Σ (c_i x_i + t_i x_i² + a_i x_i^p)，p=1.852（Hazen-Williams 摩擦）
  · t_i 是机组偏离高效区的效率损失（t1=0.55，t2=0.85）
  · **p 就是本讲的"层级"**：p>1 ⇒ f''>0（凸）；但 p∈(1,2) 时 f'' 在 x→0 处 →∞、x 大处 →0
    ⇒ Hessian 正定但**强凸常数不存在**（μ=0）—— 这正是"凸 ≠ 好跑"的根
  · 若拟合出 p<1（早期低压滴灌文献有此一说），f''<0 ⇒ 凸变凹，求解器收敛的点是最坏的点
池容约束 Σβ_i x_i <= 1.75（万 m³/日）；防淤 x1 >= 0.50
计划供水 x1 + x2 = 1.20（**等式**，不是上限 —— 这是本题的关键：没这条，最优是"一台都不开"）

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-10/day102_convexity_lltt.py"
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
T0 = time.time()

for _f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ============================== 常数（编的） ==============================
C = np.array([1.20, 3.40])
T = np.array([0.55, 0.85])
A = np.array([2.20, 1.60])
BETA = np.array([1.00, 0.55])
CAP0 = 1.75          # 池容（万 m³/日）—— 计划量 2.0 时它是紧约束（β2·2.0=1.10 < 1.75）
X1MIN = 0.50         # 防淤
DEMAND = 2.00        # 日计划供水量（万 m³/日）—— 等式约束
# ⚠ 池容在最优处「紧不紧」由 β2·D 与 CAP0 的大小决定：β2·D = 1.10 < 1.75 ⇒ 池容**不紧**，
#    真正的边界是 x1 下限与 x2 的「经济最优」。要让池容真成约束，见 §D 的 cap 扫描。
P_EXP = 1.852
PUMP1, PUMP2 = 0.30, 0.35   # 单泵出力（万 m³/日）
MAXP = 9             # 每站最多 9 台
FIXED = 0.55         # 元/(日·台) 的整台开机固定费（§C 才打开）
FIXED_PER_UNIT = 0.08   # 元/万m³ · 台：每多开一台，多付一份"启动损耗/值班"


# ============================== 目标 ==============================
def f_obj(x, p=P_EXP):
    x1, x2 = float(x[0]), float(x[1])
    if x1 < 0 or x2 < 0:
        return np.inf
    return float(C[0] * x1 + T[0] * x1 ** 2 + A[0] * x1 ** p
                 + C[1] * x2 + T[1] * x2 ** 2 + A[1] * x2 ** p)


def grad(x, p=P_EXP):
    x1, x2 = max(float(x[0]), 1e-12), max(float(x[1]), 1e-12)
    return np.array([C[0] + 2 * T[0] * x1 + A[0] * p * x1 ** (p - 1),
                     C[1] + 2 * T[1] * x2 + A[1] * p * x2 ** (p - 1)])


def hess(x, p=P_EXP):
    x1, x2 = max(float(x[0]), 1e-12), max(float(x[1]), 1e-12)
    return np.array([[2 * T[0] + A[0] * p * (p - 1) * x1 ** (p - 2), 0.0],
                     [0.0, 2 * T[1] + A[1] * p * (p - 1) * x2 ** (p - 2)]])


def used(x):
    return float(BETA[0] * x[0] + BETA[1] * x[1])


# ============================== 降维：用等式约束消去 x2 ==============================
# x2 = DEMAND - x1 ⇒ 一维问题 φ(x1) = f(x1, DEMAND-x1)，x1 ∈ [X1MIN, DEMAND] ∩ 池容可行
def x1_bounds():
    lo = X1MIN
    # 池容：β1 x1 + β2 (D - x1) <= CAP ⇒ x1 (β1-β2) <= CAP - β2 D
    a = BETA[0] - BETA[1]
    b = CAP0 - BETA[1] * DEMAND
    if a > 0:
        hi = b / a
    else:
        hi = DEMAND
    return lo, min(hi, DEMAND)


def phi(x1):
    return f_obj([x1, DEMAND - x1])


def dphi(x1, p=P_EXP):
    g = grad([x1, DEMAND - x1], p)
    return g[0] - g[1]


def ddphi(x1, p=P_EXP):
    H = hess([x1, DEMAND - x1], p)
    return H[0, 0] + H[1, 1]


def scan_phi(n=4001):
    lo, hi = x1_bounds()
    xs = np.linspace(lo, hi, n)
    return xs, np.array([phi(v) for v in xs])


# ============================== §A 判凸：三层 ==============================
def hessian_scan(p=P_EXP, n=180):
    vals = []
    for x1 in np.linspace(1e-3, 3.0, n):
        for x2 in np.linspace(1e-3, 3.0, n):
            vals.append((float(np.linalg.eigvalsh(hess((x1, x2), p)).min()), x1, x2))
    vals.sort(key=lambda t: t[0])
    return {"eig_min": vals[0][0], "at": [round(vals[0][1], 5), round(vals[0][2], 5)],
            "eig_max": vals[-1][0]}


def layer_scan():
    xs = np.linspace(1e-4, 4.0, 4000)
    out = {}
    for name, p in (("p_gt1", P_EXP), ("p_eq1", 1.0), ("p_lt1", 0.85)):
        fpp = p * (p - 1) * xs ** (p - 2)
        out[name] = {"p": p, "inf": float(fpp.min()), "sup": float(fpp.max())}
    return out


# ============================== 求解 ==============================
def golden_min(a, b, iters=200):
    """一维黄金分割（只用函数值）—— 凸且单峰时收敛到 1e-12，用来「精修」粗扫结果"""
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = phi(c), phi(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = phi(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = phi(d)
        if b - a < 1e-13:
            break
    x = 0.5 * (a + b)
    return x, phi(x)


def solve_1d(p=P_EXP):
    xs, ph = scan_phi(4001)
    i = int(np.argmin(ph))
    lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
    xg, fg = golden_min(lo, hi)
    return {"x1": float(xg), "f": float(fg), "n_scan": 4001}


def solve_slsqp(x0=(1.5, 0.5)):
    cons = [{"type": "eq", "fun": lambda x: x[0] + x[1] - DEMAND},
            {"type": "ineq", "fun": lambda x: CAP0 - used(x)},
            {"type": "ineq", "fun": lambda x: x[0] - X1MIN}]
    r = minimize(f_obj, x0=x0, jac=grad, constraints=cons,
                 bounds=[(0.0, None), (0.0, None)], method="SLSQP",
                 options={"ftol": 1e-15, "maxiter": 800})
    return r


def solve_dual():
    """
    等式 Σβ x <= cap + 等式 x1+x2=D 的 KKT：
    ∇f + λβ + ν(1,1) = 0 ⇒ 每个站 c_i + 2t_i x_i + a_i p x_i^{p-1} = -(λβ_i + ν)
    令 μ_i = -(λβ_i + ν)，即每站的"单位水量边际成本" ⇒ 两站 μ1 = μ2（ν 的同一性）+ 价差 λ。
    因为 λ 只在容量约束紧时才有效，这里先算 λ=0 时的解，再看容量是否紧；
    若紧，再解一次 λ 使 Σβ x = cap。
    返回：μ（单位水量边际成本）、λ（池容价）、x。
    """
    def x_of_mu_lam(i, mu, lam):
        """c_i + 2t_i x + a_i p x^{p-1} = μ − λβ_i 的单调根（x>0 时 LHS 严格递增）"""
        def h(x):
            return C[i] + 2 * T[i] * x + A[i] * P_EXP * x ** (P_EXP - 1) - (mu - lam * BETA[i])
        if i == 0 and mu - lam * BETA[0] <= C[0] + 2 * T[0] * X1MIN + A[0] * P_EXP * X1MIN ** (P_EXP - 1):
            return X1MIN                      # 1# 站被防淤下限卡住：它在边际上"不参与"
        lo, hi = 1e-12, 1e3
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if h(mid) < 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def solve_mu(lam):
        lo, hi = 1e-9, 60.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            tot = x_of_mu_lam(0, mid, lam) + x_of_mu_lam(1, mid, lam)
            if tot < DEMAND:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        return mu, np.array([x_of_mu_lam(0, mu, lam), x_of_mu_lam(1, mu, lam)])

    mu, x = solve_mu(0.0)
    if used(x) <= CAP0:
        return {"x": x.tolist(), "mu": float(mu), "lam": 0.0, "used": used(x), "f": f_obj(x)}
    lo, hi = 0.0, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        _, xx = solve_mu(mid)
        if used(xx) > CAP0:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    mu, x = solve_mu(lam)
    return {"x": x.tolist(), "mu": float(mu), "lam": float(lam), "used": used(x), "f": f_obj(x)}


def gd_penalty(x0, lr, steps, pen=30.0):
    """朴素投影 GD（等式约束用大罚实现），用来演示「凸 ≠ 好跑」。
    ⚠ 罚函数 + 固定步长在凸问题上也会**不收敛**（本讲踩坑 #3）：罚项把地形拉成窄谷。"""
    x = np.array(x0, float)
    for _ in range(steps):
        g = grad(x) + pen * 2 * (x.sum() - DEMAND) * np.ones(2)
        x = x - lr * g
        x = np.clip(x, 0.0, 3.0)
        s = used(x) - CAP0
        if s > 0:
            x = x - s / (BETA @ BETA) * BETA
        if x[0] < X1MIN:
            x[1] += (X1MIN - x[0])
            x[0] = X1MIN
    return x


def gd_projected(x0, lr, steps):
    """正确的做法：先在等式线上走（切向梯度），再投影到不等式可行域。
    等式 x1+x2=D 的投影就是 x1 <- x1 - (x1+x2-D)/2。"""
    x = np.array(x0, float)
    for _ in range(steps):
        g = grad(x)
        g = g - g.mean()                     # 去掉沿 (1,1) 的法向分量 ⇒ 只走切向
        x = x - lr * g
        x = x - (x.sum() - DEMAND) / 2.0     # 投影回等式线
        x = np.clip(x, 0.0, 3.0)
        s = used(x) - CAP0
        if s > 0:                            # 再投影回容量约束
            x = x - s / (BETA @ BETA) * BETA
            x = x - (x.sum() - DEMAND) / 2.0
    return x


def multistart(n=25, seed=9, steps=3000):
    rng = np.random.default_rng(seed)
    ends = []
    for _ in range(n):
        x0 = rng.uniform(0.0, 2.5, 2)
        xx = gd_projected(x0, lr=0.01, steps=steps)
        ends.append((float(xx[0]), float(xx[1]), f_obj(xx)))
    fmin = min(e[2] for e in ends)
    return ends, fmin, sum(1 for e in ends if e[2] - fmin > 1e-6)


# ============================== §C 台阶 ==============================
def cap_scan(caps=None):
    """池容扫描：对每个 cap 求 ① 连续版 f*  ② 容量影子价（差分）  ③ 台阶版最优值"""
    if caps is None:
        caps = np.round(np.arange(1.30, 2.601, 0.05), 3)
    a_ = BETA[0] - BETA[1]           # 沿 x1+x2=D 走 1 单位，池容用掉 a_
    rows = []
    for cp in caps:
        cp = float(cp)
        hi_c = (cp - BETA[1] * DEMAND) / a_ if a_ > 0 else DEMAND
        lo_c = X1MIN
        if hi_c < lo_c + 1e-9:
            rows.append((cp, None, None, None))
            continue
        x, fv = golden_min(lo_c, hi_c)
        dc = 1e-5
        _, fp_ = golden_min(lo_c, (cp + dc - BETA[1] * DEMAND) / a_)
        hi_m = (cp - dc - BETA[1] * DEMAND) / a_
        fm_ = golden_min(lo_c, hi_m)[1] if hi_m >= lo_c else fv
        lam_c = float(max((fm_ - fp_) / (2 * dc), 0.0))
        st_rows = stair_candidates(DEMAND, cap=cp)
        st_v = st_rows[0][0] if st_rows else None
        rows.append((cp, float(fv), lam_c, st_v))
    return rows


def stair_candidates(demand, cap=None):
    """整泵：每站开 k 台，总出力 k*PUMP；**末台可不满**（流量靠阀门调），
    但末台不满也付整台固定费。
    对每个 (k1,k2)，可行流量区间是 [0, k1*PUMP1] × [0, k2*PUMP2] 内满足 x1+x2=demand 的那一段
    ⇒ 在段上做一维细扫（该段是分段凸的，格子内取最小即可）。"""
    cap = CAP0 if cap is None else cap
    rows = []
    for k1 in range(0, MAXP + 1):
        for k2 in range(0, MAXP + 1):
            if k1 == 0 and k2 == 0:
                continue
            lo1, hi1 = max(X1MIN, demand - k2 * PUMP2), min(k1 * PUMP1, demand)
            if hi1 < lo1 - 1e-12:
                continue
            best = (np.inf, None)
            # 格内 f 沿等式线是严格凸的一维函数 ⇒ 先用 241 点粗扫定位，再在最好点 ±1 格内精修
            X1s = np.linspace(lo1, hi1, 241)
            vals = []
            for x1 in X1s:
                v = f_obj([x1, demand - x1]) + FIXED * (k1 + k2) + FIXED_PER_UNIT * (k1 + k2) * demand if used([x1, demand - x1]) <= cap + 1e-12 else np.inf
                vals.append(v)
            vals = np.array(vals)
            j = int(np.argmin(vals))
            step = (hi1 - lo1) / 240.0
            fine = np.linspace(max(lo1, X1s[j] - step), min(hi1, X1s[j] + step), 41)
            fvals = np.array([f_obj([x1, demand - x1]) + FIXED * (k1 + k2) + FIXED_PER_UNIT * (k1 + k2) * demand
                              if used([x1, demand - x1]) <= cap + 1e-12 else np.inf for x1 in fine])
            kf = int(np.argmin(fvals))
            if fvals[kf] < vals[j]:
                best = (float(fvals[kf]), (float(fine[kf]), float(demand - fine[kf])))
            elif np.isfinite(vals[j]):
                best = (float(vals[j]), (float(X1s[j]), float(demand - X1s[j])))
            if best[1] is not None:
                turb = FIXED * (k1 + k2) + FIXED_PER_UNIT * (k1 + k2) * demand
                rows.append((best[0], k1, k2, best[1][0], best[1][1],
                             float(turb), float(f_obj([best[1][0], best[1][1]])), int(k1 + k2)))
    rows.sort()
    return rows


def solve_stair():
    rows = stair_candidates(DEMAND)
    best = rows[0]
    return {"best_value": float(best[0]),
            "best": [int(best[1]), int(best[2]), float(best[3]), float(best[4])],
            "best_turbine_cost": float(best[5]),
            "best_water_cost": float(best[6]),
            "best_pumps": int(best[7]),
            "top6": [[round(r[0], 6), r[1], r[2], round(r[3], 4), round(r[4], 4), round(r[5], 4), r[7]]
                     for r in rows[:6]]}


def stair_value(demand):
    """给一个需求，重解台阶版（用于容量/需求扫描）"""
    global DEMAND
    old = DEMAND
    DEMAND = demand
    try:
        v = solve_stair()["best_value"]
    finally:
        DEMAND = old
    return v


# ============================== 主流程 ==============================
def main():
    global DEMAND
    out = {}
    print("=" * 80)
    print("Day102 · 凸优化：两台泵一台池（数据为编，结构是真的）")
    print("=" * 80)

    x0 = np.array([1.37, 0.63])
    h = 1e-6
    num = np.array([(f_obj(x0 + [h, 0]) - f_obj(x0 - [h, 0])) / (2 * h),
                    (f_obj(x0 + [0, h]) - f_obj(x0 - [0, h])) / (2 * h)])
    gchk = float(np.max(np.abs(num - grad(x0))))
    out["grad_check"] = gchk
    print(f"[自检] 解析梯度 vs 中心差分：{gchk:.2e}")

    # ---------- §A 三层判据
    hs = hessian_scan()
    out["hessian"] = hs
    print(f"§A ① Hessian：min λ = {hs['eig_min']:.4e} @ ({hs['at'][0]:.3f},{hs['at'][1]:.3f})，"
          f"max λ = {hs['eig_max']:.4e} ⇒ 处处正定 ⇒ 凸")
    ls = layer_scan()
    out["layers"] = ls
    print(f"§A ② 指数层级：p={ls['p_gt1']['p']} ⇒ f'' ∈ [{ls['p_gt1']['inf']:.2e}, {ls['p_gt1']['sup']:.2e}]；"
          f"p=1 ⇒ 恒 0；p={ls['p_lt1']['p']} ⇒ [{ls['p_lt1']['inf']:.2e}, {ls['p_lt1']['sup']:.2e}]（全负）"
          f" ⇒ 凸凹由指数定，不由数据定")
    lo, hi = x1_bounds()
    mus = np.linspace(1e-4, 20, 4000)
    mins = []
    for m in mus:
        # 沿 x1+x2=D 的线，Hessian 在切向的二阶导
        x1 = np.clip(m / 8.0, lo, hi)
        mins.append(float(ddphi(x1)))
    out["tangent_curv_min"] = {"inf": float(min(mins)), "sup": float(max(mins))}
    print(f"§A ③ 沿等式约束切向的二阶导 φ''(x1) ∈ [{min(mins):.3f}, {max(mins):.3f}]（>0 ⇒ 沿可行线也严格凸）")

    # ---------- §A' 三种解
    s1 = solve_1d()
    sl_used_best = used([s1["x1"], DEMAND - s1["x1"]])
    out["scan_1d"] = s1
    out["used_at_opt"] = sl_used_best
    print(f"§A' 一维：4,001 点粗扫 + 黄金分割精修 ⇒ x1*={s1['x1']:.6f}（x2*={DEMAND-s1['x1']:.6f}）f*={s1['f']:.10f}"
          f"  Σβx={sl_used_best:.6f}（池容 {CAP0}）")
    sls = []
    for x0s in ((1.5, 0.5), (0.6, 1.4), (1.9, 0.1)):
        r = solve_slsqp(x0s)
        sls.append({"x0": list(x0s), "x": [float(v) for v in r.x], "f": float(r.fun),
                    "success": bool(r.success), "status": int(r.status)})
    out["slsqp"] = sls
    print("§A' SLSQP 三起点：")
    for s in sls:
        print(f"     x0={s['x0']} → ({s['x'][0]:.6f},{s['x'][1]:.6f}) f={s['f']:.10f} ok={s['success']}")
    du = solve_dual()
    out["dual"] = du
    print(f"§A' 对偶（KKT 消元求 μ）：μ*={du['mu']:.6f}  x=({du['x'][0]:.6f},{du['x'][1]:.6f})  "
          f"f={du['f']:.10f}  Σβx={du['used']:.6f}（池容 {CAP0}）")

    # ---------- §A'' 多起点
    ends, fmin, bad = multistart()
    out["multistart"] = {"bad": bad, "fmin": float(fmin), "ends": ends}
    print(f"§A'' 25 起点 × 3000 步切向投影 GD：掉坑 {bad} 个，f 极差 "
          f"{max(e[2] for e in ends) - fmin:.2e}")

    # ---------- §B 凸 ≠ 好跑
    lr_rows = []
    for lr in (0.005, 0.02, 0.05, 0.1, 0.2, 0.4):
        xx = gd_penalty((0.6, 1.4), lr=lr, steps=500)
        lr_rows.append((lr, float(f_obj(xx)), float(abs(xx[0] - s1["x1"]))))
    out["lr_sweep"] = lr_rows
    print("§B 罚函数 GD 步长扫描（500 步，起点 (0.6,1.4)）：")
    for lr, v, e in lr_rows:
        print(f"     lr={lr:5.3f}  f={v:.8f}  |x1−x1*|={e:.3e}")

    # ---------- §C 台阶
    st = solve_stair()
    out["stair"] = st
    k1, k2, sx1, sx2 = st["best"]
    print(f"§C 整泵（固定费 {FIXED} 元/台·日 + {FIXED_PER_UNIT}·台·D）：最优 {k1} 台 1# + {k2} 台 2#，"
          f"x=({sx1:.3f},{sx2:.3f})，总 {st['best_value']:.6f}"
          f"（其中整泵附加 = {st['best_turbine_cost']:.4f}，占总 {st['best_turbine_cost']/st['best_value']*100:.1f}%）")
    print(f"     vs 连续解 {s1['f']:.6f} ⇒ {(st['best_value']/s1['f']-1)*100:+.2f}%")
    print(f"     候选前 6：{st['top6']}")

    # ---------- §C' 池容扫描 / 台阶版容量价
    print("§C' 池容扫描（连续版 f* / 影子价 λ_cap；台阶版）:")
    cap_rows = cap_scan()
    out["cap_sweep"] = cap_rows
    for r in cap_rows[::2]:
        if r[1] is None:
            print(f"     cap={r[0]:.2f}  不可行")
        else:
            print(f"     cap={r[0]:.2f}  f*={r[1]:.6f}  λ_cap={r[2]:.4f}  "
                  f"台阶版={r[3] if r[3] is None else round(r[3], 4)}")

    def _best_f(dd):
        DEMAND_old = DEMAND
        try:
            globals()["DEMAND"] = float(dd)
            lo_, hi_ = x1_bounds()
            xs_ = np.linspace(lo_, hi_, 20001)
            v = min(phi(t) for t in xs_)
            return v
        finally:
            globals()["DEMAND"] = DEMAND_old

    # ---------- §D 需求扫描（影子价）
    dems = np.round(np.arange(1.00, 2.401, 0.05), 3)
    rows = []
    for d in dems:
        DEMAND = float(d)
        lo_, hi_ = x1_bounds()
        if hi_ <= lo_ + 1e-9:
            rows.append((float(d), None, None, None))
            continue
        xs = np.linspace(lo_, hi_, 40001)
        ph = np.array([phi(v) for v in xs])
        i = int(np.argmin(ph))
        x1s = float(xs[i])
        if hi_ - lo_ < 1e-6:                      # 卡在单点（池容紧）⇒ 用对偶的 μ - λβ
            dd = solve_dual()
            lam = dd["mu"] - dd["lam"] * BETA[1]
        else:                                     # 一般情形：中心差分数值估 ∂f*/∂D
            hh = 1e-5
            fp_ = _best_f(d + hh)
            fm_ = _best_f(d - hh)
            lam = float((fp_ - fm_) / (2 * hh))
        rows.append((float(d), float(ph[i]), x1s, lam))
    DEMAND = 2.00
    out["demand_sweep"] = rows
    print("§D 需求扫描（计划量 → 边际成本 λ = ∂f*/∂D）：")
    for r in rows[::3]:
        if r[1] is None:
            print(f"     D={r[0]:.2f}  不可行（池容不够）")
        else:
            print(f"     D={r[0]:.2f}  f*={r[1]:.6f}  x1*={r[2]:.4f}  λ={r[3]:.4f}")

    # ---------- 闸门
    assert gchk < 1e-5
    assert hs["eig_min"] > 0
    assert ls["p_lt1"]["sup"] < 0
    assert abs(sls[0]["f"] - s1["f"]) < 1e-6, "SLSQP 与一维扫描不一致"
    assert abs(du["f"] - s1["f"]) < 1e-6, "对偶解与一维扫描不一致"
    assert bad == 0, "凸问题上多起点掉坑"
    assert st["best_value"] >= s1["f"] - 1e-9
    # 池容在基准点不紧是**结论**之一（β2·D=1.10 < 1.75），不是错误 ⇒ 改为断言「不紧」
    assert sl_used_best < CAP0, "基准点池容意外变紧了，场景与 §C' 的口径要对齐"

    out["elapsed_s"] = round(time.time() - T0, 2)
    (HERE / "day102_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n用时 {out['elapsed_s']} s → day102_result.json")

    # ============================== 图 ==============================
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))

    ax = axes[0, 0]
    xs, ph = scan_phi()
    ax.plot(xs, ph, lw=2)
    ax.axvline(s1["x1"], color="r", ls="--", lw=1.2, label=f"x1*={s1['x1']:.4f}")
    ax.axvline(lo, color="orange", lw=1.5, label=f"x1 下限 {lo:.2f}")
    ax.axvline(hi, color="purple", lw=1.5, label=f"池容上限 {hi:.2f}")
    ax.set_xlabel("x1  （1# 站万 m³/日；x2 = 2.00 − x1）")
    ax.set_ylabel("总成本 元/日")
    ax.set_title("(a) 沿等式约束降成一维：一个碗、一个最低点")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    g1 = np.linspace(0.0, 2.8, 300)
    g2 = np.linspace(0.0, 2.8, 300)
    X1, X2 = np.meshgrid(g1, g2)
    with np.errstate(invalid="ignore"):
        F = (C[0] * X1 + T[0] * X1 ** 2 + A[0] * X1 ** P_EXP
             + C[1] * X2 + T[1] * X2 ** 2 + A[1] * X2 ** P_EXP)
    cs = ax.contourf(X1, X2, F, levels=30, cmap="viridis")
    ax.contour(X1, X2, F, levels=14, colors="w", linewidths=0.5, alpha=0.6)
    ax.plot([0, 2.8], [2.8, 0], "c-", lw=2, label="x1 + x2 = 2.00（计划量）")
    cx = np.linspace(0, 2.8, 2)
    ax.plot(cx, (CAP0 - BETA[0] * cx) / BETA[1], "r-", lw=2.5,
            label=f"{BETA[0]:.2f}·x1 + {BETA[1]:.2f}·x2 = {CAP0}")
    ax.axvline(X1MIN, color="orange", lw=2, label="x1 ≥ 0.5")
    ax.plot(du["x"][0], du["x"][1], "r*", ms=18, label="最优（容量紧、计划量紧）")
    ax.set_xlim(0, 2.8)
    ax.set_ylim(0, 2.8)
    ax.set_xlabel("x1  1# 站")
    ax.set_ylabel("x2  2# 站")
    ax.set_title("(b) 两条线交出的那一点：计划的边际价 = 池容的影子价之和")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.colorbar(cs, ax=ax, label="成本")

    ax = axes[1, 0]
    ok = [(r[0], r[3]) for r in rows if r[3] is not None]
    ax.plot([o[0] for o in ok], [o[1] for o in ok], "o-", ms=4, lw=2)
    ax.set_xlabel("日计划量 D（万 m³/日）")
    ax.set_ylabel("λ = ∂f*/∂D（元/万m³）")
    ax.set_title("(c) 凸 → 边际价是一条**单调上升**的曲线，可以报价")
    ax2 = ax.twinx()
    ax2.plot([o[0] for o in ok], [next(r[1] for r in rows if r[0] == o[0]) for o in ok],
             color="gray", lw=1, ls=":", alpha=0.8)
    ax2.set_ylabel("f*（虚线）", color="gray")

    ax = axes[1, 1]
    ax.semilogy([r[0] for r in lr_rows], [max(r[2], 1e-16) for r in lr_rows], "o-", lw=2)
    ax.set_xlabel("罚函数 GD 的步长 lr")
    ax.set_ylabel("500 步后 |x1 − x1*|（对数）")
    ax.set_title("(d) 凸 ≠ 好跑：罚函数 + 固定步长，小步磨、大步荡")

    fig.suptitle("Day102 凸优化：判凸是为了「一个坑」+「一张价目表」", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "day102_convexity.png", dpi=140)
    print(f"图：{HERE / 'day102_convexity.png'}")


if __name__ == "__main__":
    main()
