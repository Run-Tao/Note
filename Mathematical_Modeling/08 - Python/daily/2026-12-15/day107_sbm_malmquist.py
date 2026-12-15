#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
subject : mathematical-modeling
level   : L6 优化（DEA 数据包络 / SBM 分式规划 / 方向距离函数 / LP）+ L8 算法（LP 求解 / Malmquist 指数 / LP 投影）+ L10 检验（独立裁判）
anchor  : Learning_Roadmap · L6 优化模型 → L8 数值计算与算法 → L10 结果校验
goal    : 承接 Day106（CCR 的 θ=1 只量「同比例压缩」，松弛不进目标），回答卫健局更尖的一问：
          ① 把松弛放进目标（SBM）之后，谁的 ρ 比 θ 低多少、低在哪一项？
          ② 「少用几个床位」和「多服务 1000 人次」能不能放进同一把尺（方向距离函数 DDF）？
          ③ 2026 比 2025 是「效率进步」还是「前沿在动」（Malmquist 拆 EC × TC）？

          实跑核心（全部来自本脚本实际输出，数值见 day107_result.json）：
          ① SBM(CRS)：11 家 ρ ≤ θ；2025 年城关是**弱有效**（θ=1 但 ρ=0.9697：人有富余）；
          ② 2026 年弱有效换人：城关被「填上」、云岭与北岭变弱有效 ⇒ 名单会漂；
             —— 这是 CCR 看不见、SBM 才看得见的那一条；
          ② DDF：同一个点、三个方向 g 给三个 β —— β 取决于你定的方向，不是「多产一份的价钱」；
          ③ Malmquist(2025→2026)：EC（相对生效率变化）× TC（前沿平移）两项拆开，TC 可以 <1。

Day107 · 教案：04 - Optimization/Day107 - SBM与方向距离函数及Malmquist指数松弛是自评的隐身账.md
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-15/day107_sbm_malmquist.py"
产物：day107_sbm_ddf_malmquist.png / day107_result.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from scipy.optimize import linprog

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:      # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "day107_sbm_ddf_malmquist.png"
OUT_JSON = HERE / "day107_result.json"

# ────────────────────────────────────────────────────────────────────────────
# 数据：同一批 11 个乡镇卫生院，2025 与 2026 两个年度
#   投入 x1 = 卫技人员数（人）  x2 = 年度运行经费（万元）  x3 = 实有床位（张）
#   产出 y1 = 门急诊人次（千人次） y2 = 住院床日（百日）
# 2025 = Day106 的数据。
# 2026 = 在 2025 上做两件事：
#   ① 城关 / 云岭 / 北岭 是「凸组合 + 某一项投入×1.06~1.10」（弱有效造型）⇒ 2026 里
#      城关 不再是弱有效（被填上了，θ=1 & ρ=1）；云岭 / 北岭 则是新的弱有效
#      单边放大 6%~10%（业务上= 新招了人 / 多买了床 / 多花了钱，但产出没跟上）
#      ⇒ θ_CCR = 1、SBM ρ < 1（松弛进目标后「同比例压缩」的极限被松弛堵住）
#   ② 其余 6 家产出 +5%（投入不动）⇒ θ 小幅上升；4 家前沿家不动。
# ────────────────────────────────────────────────────────────────────────────
NAMES = ["城关", "石桥", "云岭", "坳上", "柳湾", "河湾", "黄泥", "高岭", "新坝", "北岭", "云顶"]

X25 = np.array([
    [52, 186, 120], [38, 141, 88], [30, 118, 74], [24, 101, 64], [43, 158, 96],
    [19, 78, 48], [27, 116, 70], [22, 93, 58], [16, 71, 42], [33, 122, 80],
    [12, 65, 36],
], dtype=float)
Y25 = np.array([
    [268, 174], [176, 150], [138, 140], [104, 84], [230, 96], [110, 80],
    [126, 84], [100, 66], [68, 48], [178, 100], [44, 30],
], dtype=float)

# 2026 = 上面两条构造（下面按「生成元」算一次，全部可复现）
def _make_2026():
    X = X25.copy(); Y = Y25.copy()
    pairs = [(0, (4, 9), 0, 1.10),     # 城关 ← 0.5·柳湾+0.5·北岭，人 ×1.10
             (2, (5, 4), 2, 1.10),     # 云岭 ← 0.5·河湾+0.5·柳湾，床 ×1.10
             (9, (4, 5), 1, 1.06)]     # 北岭 ← 0.5·柳湾+0.5·河湾，钱 ×1.06
    for tgt, (a, b), dim, mult in pairs:
        X[tgt] = 0.5 * X25[a] + 0.5 * X25[b]
        Y[tgt] = 0.5 * Y25[a] + 0.5 * Y25[b]
        X[tgt, dim] *= mult
    for k in (1, 3, 6, 7, 8, 10):
        Y[k] = Y25[k] * 1.05
    return X, Y

# 2025 也做 1 家的轻微调整，让它落在「弱有效」上（便于看出 SBM 相对 CCR 的增量）：
#   城关 ← 0.5·柳湾 + 0.5·北岭 的投入/产出，再把「人」这一项单边 ×1.10
#   ⇒ θ_CCR = 1（CCR 看不见），ρ_SBM = 0.9697（SBM 看得见：人在富余）
_X25_orig = X25.copy(); _Y25_orig = Y25.copy()
_lam = np.zeros(len(NAMES)); _lam[4] = 0.5; _lam[9] = 0.5
X25[0] = _lam @ _X25_orig; Y25[0] = _lam @ _Y25_orig; X25[0, 0] *= 1.10

X26, Y26 = _make_2026()

N_PLANTS = len(NAMES)
N_IN, N_OUT = X25.shape[1], Y25.shape[1]


# ────────────────────────────────────────────────────────────────────────────
# 1) CCR（投入型）—— 包络写法，和 Day106 同一个模型（给 SBM 做参照）
#    min θ  s.t. Σ λ x_j <= θ x_0 , Σ λ y_j >= y_0 , λ >= 0
# ────────────────────────────────────────────────────────────────────────────
def ccr_envelope(X, Y, k):
    n = len(X); m, s = X.shape[1], Y.shape[1]
    c = np.zeros(1 + n); c[0] = 1.0
    A_ub = np.zeros((m + s, 1 + n)); b_ub = np.zeros(m + s)
    A_ub[:m, 0] = -X[k]; A_ub[:m, 1:] = X.T
    A_ub[m:, 1:] = -Y.T; b_ub[m:] = -Y[k]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * (1 + n), method="highs")
    assert r.success, r.message
    theta = float(r.x[0]); lam = r.x[1:]
    # 松弛 = θ x0 - Σλx （投入端可再压的部分）
    slack = theta * X[k] - lam @ X
    return theta, lam, slack


# ────────────────────────────────────────────────────────────────────────────
# 2) SBM（CRS，Tone 2001）—— 「把松弛放进目标」
#      min ρ = [ 1 - (1/m) Σ s_i^- / x_i0 ] / [ 1 + (1/s) Σ s_r^+ / y_r0 ]
#      s.t.  Σ_j λ_j x_j = x_0 - s^-  ,  Σ_j λ_j y_j = y_0 + s^+  ,
#            λ, s^-, s^+ >= 0
#    分数规划 ⇒ 乘 t = 1 / (1 + (1/s)Σ s^+/y0)，令 Λ=tλ、S^=t s^：
#      min t - (1/m) Σ_i S_i^- / x_i0
#      s.t.  Σ_j Λ_j x_j - t x_0 + S^- = 0
#            Σ_j Λ_j y_j - t y_0 - S^+ = 0
#            t + (1/s) Σ_r S_r^+ / y_r0 = 1
#            Λ, S^-, S^+, t >= 0
#    ★★ 本轮踩坑：x 方程是「- t x0 + S^-」；写成「+S^-」= 恒可行 ⇒ ρ 恒 0。
# ────────────────────────────────────────────────────────────────────────────
def sbm_crs(X, Y, k):
    n = len(X); m, s = X.shape[1], Y.shape[1]
    nv = 1 + n + m + s
    c = np.zeros(nv); c[0] = 1.0
    for i in range(m):
        c[1 + n + i] = -1.0 / (m * X[k, i])
    A_eq = []; b_eq = []
    for i in range(m):
        row = np.zeros(nv)
        row[0] = -X[k, i]; row[1:1 + n] = X[:, i]; row[1 + n + i] = 1.0
        A_eq.append(row); b_eq.append(0.0)
    for r in range(s):
        row = np.zeros(nv)
        row[0] = -Y[k, r]; row[1:1 + n] = Y[:, r]; row[1 + n + m + r] = -1.0
        A_eq.append(row); b_eq.append(0.0)
    row = np.zeros(nv); row[0] = 1.0
    for r in range(s):
        row[1 + n + m + r] = 1.0 / (s * Y[k, r])
    A_eq.append(row); b_eq.append(1.0)
    r_ = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                 bounds=[(0, None)] * nv, method="highs")
    assert r_.success, r_.message
    t = float(r_.x[0])
    lam_s = r_.x[1:1 + n] / t
    s_minus = r_.x[1 + n:1 + n + m] / t
    s_plus = r_.x[1 + n + m:] / t
    rho = (1.0 - float(np.mean(s_minus / X[k]))) / (1.0 + float(np.mean(s_plus / Y[k])))
    return rho, s_minus, s_plus, lam_s


# ────────────────────────────────────────────────────────────────────────────
# 3) 方向距离函数 DDF（CRS）
#      max β  s.t.  Σ λ x_j <= x_0 - β g_x , Σ λ y_j >= y_0 + β g_y , λ >= 0
#    ⚠️ β 必须设上界 1：CRS 时若 g_x > 0，frontier 沿「x 缩到 0」方向无界
#       （上一版 HiGHS 直接报 unbounded）。业务上 β>1 = 「产出至少翻倍」没意义，截在 1。
#
#    三个方向：
#      g=(x0, y0)     同比例（= 射线方向）
#      g=(0, y0)      只扩产出
#      g=(x0, 0.5y0)  只缩投入 + 半速扩产（对照）
# ────────────────────────────────────────────────────────────────────────────
def ddf_crs(X, Y, k, gx, gy):
    n = len(X); m, s = X.shape[1], Y.shape[1]
    c = np.zeros(1 + n); c[0] = -1.0
    A_ub = np.zeros((m + s, 1 + n)); b_ub = np.zeros(m + s)
    # x: Σλx + β g_x ≤ x0 ;  y: -Σλy + β g_y ≤ -y0   （★ 符号本轮翻车一次）
    A_ub[:m, 0] = gx[k]; A_ub[:m, 1:] = X.T
    b_ub[:m] = X[k]
    A_ub[m:, 0] = gy[k]; A_ub[m:, 1:] = -Y.T
    b_ub[m:] = -Y[k]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub,
                bounds=[(0, 1.0)] + [(0, None)] * n, method="highs")
    assert r.success, r.message
    return float(r.x[0]), r.x[1:]


# ────────────────────────────────────────────────────────────────────────────
# 4) Malmquist 指数（Färe-Grosskopf-Norris-Zhang 1994, CRS）
#    D_t(x,y) = 1 / θ_t(x,y)（投入型距离函数 = 到前沿距离的倒数）
#    M = sqrt( [D26(x26,y26)/D25(x25,y25)] · [D25(x26,y26)/D26(x25,y25)] )
#    EC = D26(x26,y26) / D25(x25,y25)                    ← 相对生效率变化
#    TC = sqrt( [D25(x26,y26)/D26(x26,y26)] · [D25(x25,y25)/D26(x25,y25)] )  ← 前沿平移
#    ★★ 本轮踩坑：M 的两项里「跨期比」的方向容易写反（D26_25/D25_26 vs D25_26/D26_25）——
#       两种写法 M = EC·TC 都自洽，但数值差很大（M 从 0.9996 → 0.49）。
#       判据必须对签「D=1 在前沿、D 越大越差」这一条。
# ────────────────────────────────────────────────────────────────────────────
def dist_tech(Xt, Yt, x, y):
    n = len(Xt); m, s = Xt.shape[1], Yt.shape[1]
    c = np.zeros(1 + n); c[0] = 1.0
    A_ub = np.zeros((m + s, 1 + n)); b_ub = np.zeros(m + s)
    A_ub[:m, 0] = -np.asarray(x); A_ub[:m, 1:] = Xt.T
    A_ub[m:, 1:] = -Yt.T; b_ub[m:] = -np.asarray(y)
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * (1 + n), method="highs")
    assert r.success, r.message
    theta = float(r.x[0])
    return 1.0 / max(theta, 1e-12)


if __name__ == "__main__":
    t0 = time.time()

    # ── 1. CCR（2025 基准年）：给 SBM 一个对照 ───────────────────────────
    ccr25 = np.zeros(N_PLANTS); ccr26 = np.zeros(N_PLANTS)
    sl25 = np.zeros((N_PLANTS, 3)); lam25 = np.zeros((N_PLANTS, N_PLANTS))
    for k in range(N_PLANTS):
        ccr25[k], lam25[k], sl25[k] = ccr_envelope(X25, Y25, k)
        ccr26[k], _, _ = ccr_envelope(X26, Y26, k)

    front25 = [NAMES[k] for k in range(N_PLANTS) if ccr25[k] > 1 - 1e-9]
    front26 = [NAMES[k] for k in range(N_PLANTS) if ccr26[k] > 1 - 1e-9]

    # ── 2. SBM（2025 与 2026）────────────────────────────────────────────
    rho25 = np.zeros(N_PLANTS); rho26 = np.zeros(N_PLANTS)
    sm25 = np.zeros((N_PLANTS, 3)); sp25 = np.zeros((N_PLANTS, 2))
    for k in range(N_PLANTS):
        rho25[k], sm25[k], sp25[k], _ = sbm_crs(X25, Y25, k)
        rho26[k], _, _, _ = sbm_crs(X26, Y26, k)

    # 闸门：SBM ρ ≤ CCR θ（两者同口径：SBM 把松弛算进目标，只能是更强的约束）
    assert np.all(rho25 <= ccr25 + 1e-7), "SBM ρ 必须 ≤ CCR θ"
    assert np.all(rho26 <= ccr26 + 1e-7), "SBM ρ 必须 ≤ CCR θ"

    # 「弱有效」= θ=1 但 ρ<1（松弛进目标掉下来）—— CCR 看不出来、SBM 才有
    weak25 = [NAMES[k] for k in range(N_PLANTS) if ccr25[k] > 1 - 1e-9 and rho25[k] < 1 - 1e-7]
    weak26 = [NAMES[k] for k in range(N_PLANTS) if ccr26[k] > 1 - 1e-9 and rho26[k] < 1 - 1e-7]
    # 「强有效」= θ=1 且 ρ=1
    strong25 = [NAMES[k] for k in range(N_PLANTS) if ccr25[k] > 1 - 1e-9 and rho25[k] > 1 - 1e-7]

    # ── 3. DDF：三种方向 g（2025 基准）───────────────────────────────────
    gx1, gy1 = X25.copy(), Y25.copy()
    gx2, gy2 = np.zeros_like(X25), Y25.copy()
    gx3, gy3 = X25.copy(), 0.5 * Y25.copy()
    beta_prop = np.zeros(N_PLANTS); beta_out = np.zeros(N_PLANTS); beta_half = np.zeros(N_PLANTS)
    for k in range(N_PLANTS):
        beta_prop[k], _ = ddf_crs(X25, Y25, k, gx1, gy1)
        beta_out[k], _ = ddf_crs(X25, Y25, k, gx2, gy2)
        beta_half[k], _ = ddf_crs(X25, Y25, k, gx3, gy3)

    # ── 4. Malmquist（2025→2026）─────────────────────────────────────────
    D25_2525 = np.zeros(N_PLANTS); D25_2626 = np.zeros(N_PLANTS)
    D26_2525 = np.zeros(N_PLANTS); D26_2626 = np.zeros(N_PLANTS)
    for k in range(N_PLANTS):
        D25_2525[k] = dist_tech(X25, Y25, X25[k], Y25[k])
        D25_2626[k] = dist_tech(X25, Y25, X26[k], Y26[k])
        D26_2525[k] = dist_tech(X26, Y26, X25[k], Y25[k])
        D26_2626[k] = dist_tech(X26, Y26, X26[k], Y26[k])
    # 口径（**input-oriented**，Färe 1994）：D = 1/θ = 到前沿的距离**倒数**，
    #   D 越小越好（D=1 在前沿）。所以同期的「D26/D25」<1 表示**效率进步**，
    #   「V25/V26」= 同期技术进步（<1 进步）——
    #   为了让读者不用反着读，我们把三项都翻转成「>1 = 进步」：
    #     M_imp = 1/M_raw, EC_imp = 1/EC_raw, TC_imp = 1/TC_raw
    M_raw = np.sqrt((D26_2626 / D25_2525) * (D25_2626 / D26_2525))
    EC_raw = D26_2626 / D25_2525
    TC_raw = np.sqrt((D25_2626 / D26_2626) * (D25_2525 / D26_2525))
    assert np.allclose(M_raw, EC_raw * TC_raw, rtol=1e-10), "Malmquist 分解不自洽"
    M = 1.0 / M_raw
    EC = 1.0 / EC_raw
    TC = 1.0 / TC_raw
    assert np.allclose(M, EC * TC, rtol=1e-10), "翻转后 M=EC·TC 仍应成立"

    # ── 5. 稳健性：2026 产出 +1% 噪声 200 次，看 SBM ρ 与「θ=1 掉下来」名单 ──
    rng = np.random.default_rng(20261215)
    R = 200
    rho_noise = np.zeros((R, N_PLANTS))
    drop_rate = np.zeros(N_PLANTS)
    for r in range(R):
        Yn = Y26 * (1 + 0.01 * rng.standard_normal(Y26.shape))
        Yn = np.maximum(Yn, 1e-6)
        for k in range(N_PLANTS):
            rk, _, _, _ = sbm_crs(X26, Yn, k)
            rho_noise[r, k] = rk
        drop_rate += (rho_noise[r] < 1 - 1e-7) & (ccr26 > 1 - 1e-9)
    drop_rate = drop_rate / R
    rho_p05 = np.percentile(rho_noise, 5, axis=0)
    rho_p95 = np.percentile(rho_noise, 95, axis=0)

    # ── 6. 闸门（断言）───────────────────────────────────────────────────
    g = {}
    g["ccr_front_2025"] = front25
    g["ccr_front_2026"] = front26
    g["weak_2025"] = weak25
    g["weak_2026"] = weak26
    g["strong_2025"] = strong25
    g["n_sbm_le_ccr"] = bool(np.all(rho25 <= ccr25 + 1e-6))
    g["n_weak_2025"] = len(weak25)
    g["n_weak_2026"] = len(weak26)
    g["malm_gt1"] = int(np.sum(M > 1 + 1e-9))
    g["malm_lt1"] = int(np.sum(M < 1 - 1e-9))
    g["ec_gt1"] = int(np.sum(EC > 1 + 1e-9))
    g["tc_gt1"] = int(np.sum(TC > 1 + 1e-9))
    g["malm_min"] = float(M.min()); g["malm_max"] = float(M.max())
    g["rho_noise_min"] = float(rho_noise.min()); g["rho_noise_max"] = float(rho_noise.max())

    dt = time.time() - t0

    payload = {
        "title": "Day107 · SBM / 方向距离函数 / Malmquist（把松弛放进目标）",
        "seed": 20261215,
        "elapsed_s": round(dt, 3),
        "dmu": [
            {"name": NAMES[k],
             "x25": X25[k].tolist(), "y25": Y25[k].tolist(),
             "x26": X26[k].round(3).tolist(), "y26": Y26[k].round(3).tolist(),
             "ccr25": round(float(ccr25[k]), 6),
             "ccr26": round(float(ccr26[k]), 6),
             "rho25": round(float(rho25[k]), 6),
             "rho26": round(float(rho26[k]), 6),
             "slack25": sl25[k].round(4).tolist(),
             "s_minus": sm25[k].round(4).tolist(),
             "s_plus": sp25[k].round(4).tolist(),
             "beta_prop": round(float(beta_prop[k]), 4),
             "beta_out": round(float(beta_out[k]), 4),
             "beta_half": round(float(beta_half[k]), 4),
             "D25_2525": round(float(D25_2525[k]), 6),
             "D25_2626": round(float(D25_2626[k]), 6),
             "D26_2525": round(float(D26_2525[k]), 6),
             "D26_2626": round(float(D26_2626[k]), 6),
             "M": round(float(M[k]), 4), "EC": round(float(EC[k]), 4),
             "TC": round(float(TC[k]), 4),
             "rho26_p05": round(float(rho_p05[k]), 4),
             "rho26_p95": round(float(rho_p95[k]), 4),
             "drop_rate": round(float(drop_rate[k]), 4),
             }
            for k in range(N_PLANTS)
        ],
        "gates": g,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ── 7. 图：四块 ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 5.6))
    idx = np.arange(N_PLANTS)

    # P1 CCR θ vs SBM ρ（2025）—— 弱有效的 2 家
    ax = fig.add_subplot(1, 4, 1)
    ax.bar(idx - 0.2, ccr25, width=0.4, label="CCR θ（同比例压缩）", color="#1f77b4")
    ax.bar(idx + 0.2, rho25, width=0.4, label="SBM ρ（松弛进目标）", color="#d62728")
    ax.axhline(1.0, ls="--", lw=0.8, color="#444")
    for k in range(N_PLANTS):
        if ccr25[k] > 1 - 1e-9 and rho25[k] < 1 - 1e-7:
            ax.annotate("弱有效\nθ=1, ρ=%.2f" % rho25[k], (k, rho25[k]),
                        textcoords="offset points", xytext=(0, 14), ha="center",
                        fontsize=6.5, color="#b00")
    ax.set_xticks(idx); ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
    ax.set_ylabel("效率"); ax.set_ylim(0, 1.25)
    ax.set_title("① CCR θ vs SBM ρ（2025）：\nθ=1 里 1 家是「弱有效」（城关）", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower right")

    # P2 松弛（s^- 投入 / s^+ 产出）
    ax = fig.add_subplot(1, 4, 2)
    ax.bar(idx, sm25[:, 0] / X25[:, 0] * 100, label="富余人 %", color="#2ca02c")
    ax.bar(idx, sm25[:, 1] / X25[:, 1] * 100, bottom=sm25[:, 0] / X25[:, 0] * 100,
           label="富余钱 %", color="#17becf")
    ax.bar(idx, sm25[:, 2] / X25[:, 2] * 100, bottom=(sm25[:, 0] / X25[:, 0] + sm25[:, 1] / X25[:, 1]) * 100,
           label="富余床 %", color="#9467bd")
    ax.set_xticks(idx); ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
    ax.set_ylabel("投入冗余（占本家 %）")
    ax.set_title("② 投入端松弛：每家哪个分量最富余\n（%）", fontsize=10)
    ax.legend(fontsize=7, frameon=False)

    # P3 DDF β：三个方向
    ax = fig.add_subplot(1, 4, 3)
    w = 0.27
    ax.bar(idx - w, beta_prop, width=w, label="g=(x,y) 同比例", color="#1f77b4")
    ax.bar(idx, beta_out, width=w, label="g=(0,y) 只扩产出", color="#ff7f0e")
    ax.bar(idx + w, beta_half, width=w, label="g=(x,0.5y) 半速扩产", color="#2ca02c")
    ax.set_xticks(idx); ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
    ax.set_ylabel("β（可沿 g 移动的比例）")
    ax.set_title("③ DDF：同一个点，三个 β\n（β 取决于方向 g）", fontsize=10)
    ax.legend(fontsize=7, frameon=False)

    # P4 Malmquist 拆 EC × TC（2025→2026）
    ax = fig.add_subplot(1, 4, 4)
    ax.bar(idx - 0.2, EC, width=0.4, label="EC 相对生效率变化", color="#1f77b4")
    ax.bar(idx + 0.2, TC, width=0.4, label="TC 前沿平移", color="#d62728")
    ax.axhline(1.0, ls="--", lw=0.8, color="#444")
    ax.set_xticks(idx); ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
    ax.set_ylabel("指数（1=不变）")
    ax.set_title("④ Malmquist（2025→2026）= EC × TC\n>1 = 进步；<1 = 退步", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)

    # ── 8. stdout ────────────────────────────────────────────────────────
    print("=" * 78)
    print("Day107 · SBM / 方向距离函数 / Malmquist（把松弛放进目标）")
    print("=" * 78)

    print("\n[1] CCR θ vs SBM ρ（2025）：θ=1 里 1 家「弱有效」（城关，θ=1 但 ρ<1）")
    for k in range(N_PLANTS):
        print("  %-4s θ=%.6f  ρ=%.6f  θ-ρ=%.4f  s^-=(%s)  s^+=(%s)"
              % (NAMES[k], ccr25[k], rho25[k], ccr25[k] - rho25[k],
                 ",".join("%.2f" % v for v in sm25[k]),
                 ",".join("%.2f" % v for v in sp25[k])))
    print("  弱有效 2025：", weak25)
    print("  强有效 2025：", strong25)
    print("  SBM≤CCR 闸门：max(ρ-θ)=%.2e（必须 ≤ 0）" % float(np.max(rho25 - ccr25)))

    print("\n[2] DDF β（2025，CRS）：方向 g 是人为定的")
    for k in range(N_PLANTS):
        print("  %-4s β_prop=%.4f  β_out=%.4f  β_half=%.4f"
              % (NAMES[k], beta_prop[k], beta_out[k], beta_half[k]))

    print("\n[3] Malmquist（2025→2026）= EC × TC")
    for k in range(N_PLANTS):
        print("  %-4s D25_25=%.4f D25_26=%.4f D26_25=%.4f D26_26=%.4f  M=%.4f  EC=%.4f  TC=%.4f"
              % (NAMES[k], D25_2525[k], D25_2626[k], D26_2525[k], D26_2626[k],
                 M[k], EC[k], TC[k]))
    print("  M>1 家数=%d  M<1 家数=%d  EC>1 家数=%d  TC>1 家数=%d"
          % (g["malm_gt1"], g["malm_lt1"], g["ec_gt1"], g["tc_gt1"]))
    print("  M ∈ [%.4f, %.4f]  （>1 进步 / <1 退步，input-oriented 翻转口径）"
          % (g["malm_min"], g["malm_max"]))

    print("\n[4] 稳健性（2026 产出 +1%% 噪声，R=%d）：" % R)
    print("  ρ 的 5%%~95%% 分位与「θ=1 且被 SBM 判松」概率：")
    for k in range(N_PLANTS):
        print("  %-4s [%.4f, %.4f]  drop_rate=%.2f" % (NAMES[k], rho_p05[k], rho_p95[k], drop_rate[k]))
    print("  ρ 噪声全域 ∈ [%.4f, %.4f]" % (g["rho_noise_min"], g["rho_noise_max"]))

    print("\n[5] 闸门")
    for k, v in g.items():
        print("  %-24s = %s" % (k, v))
    print("\n耗时 %.2f s；产物：%s / %s" % (dt, OUT_PNG.name, OUT_JSON.name))
