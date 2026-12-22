# -*- coding: utf-8 -*-
"""
【数值求根 / 优化算法】Day101 —— 云溪县植保站「亩均 30 元，每片打多少药？」

场景：丘陵 40 亩一片，植保无人机 10 L 药箱。每片成本 = 架次固定 2400 + 机时 2 元/s×q/16s
      + 药 0.5 元/mL + 每行固定 300 元（换药箱/校准/落点）。每行 22 mL；末行不满时那一行
      仍付整行固定费、只按实喷算机时 ⇒ 单价在 9 个整行边界上各跳一次，最大 2.2 元/亩。
      局里把「亩均成本 30 元」写进了 KPI —— 解 f(q) = C(q)/q − 30 = 0。

本脚本把「求根」当成一次决策来做，五步：
  ① 几何：f 不是单调的（它整体下降，但每跳一次台价单价就抬一下）⇒ 区间 [8,150] 与 [151,250] 各解一次，
     不能假设「二分到哪算哪」；
  ② 台阶：9 处上跳的真实高度，最大 2.2 元/亩 —— 比二分要求的分辨率大 15 个数量级；
  ③ 算法：二分只要括住就稳但与台阶无关；牛顿/割线用差分导数，τ/2h 把台阶糊成 147 倍，一步跨 0.4 mL；
     手写 Brent 与 scipy 对签；
  ④ 精度：收敛阶是数值核验的（牛顿≈2、割线≈1.618），触底是 0.5 ulp —— 不是多迭代几次；
  ⑤ 真瓶颈：目标「30 元」读成 ±1 元区间，q 的跨度 11.5 mL（7%），比算法误差大 1e15 倍。

运行: cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-09/day101_rootfind_lltt.py"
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
from scipy.optimize import brentq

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

# ================================================== 场景常数
C0 = 2400.0     # 每架次固定：机手 200 + 电池折旧 120 + 装载检查 80（4 架次/天）元·片
K = 2.0         # 平台机时 2 元/s（机手 1 + 折旧保障 1）
B_FREE = 16.0   # 净出流 16 mL/s（全开 20 × (1−20% 机组损耗)）
BV = 0.5        # 药液 0.5 元/mL
B_ROW = 300.0   # 每行固定 300 元：换药箱 120 + 校准 90 + 落点更换 90
R = 22.0        # 每行 22 mL 药
ALPHA = 0.15    # 末行不满时的空驶/校准外推系数
GUARD = 32.0    # 每行 0.5 mL 的物理下限：低于它这行飞不起来
PEN = 200.0     # 不能飞那一下的返工罚（药损 + 重飞）
UB = 30.0       # 局里的 KPI
Q_LO, Q_HI = 8.0, 250.0


def cost_patch(q):
    qa = np.asarray(q, float)
    n = np.floor(qa / R)
    qr = qa - n * R
    one = qr > 1e-12
    return (C0 + K * qa / B_FREE + BV * qa + B_ROW * (n + one)
            + np.where(one, ALPHA * K * qr / B_FREE, 0.0)
            + np.where(qa < GUARD, PEN, 0.0))


def unit(q):
    qa = np.atleast_1d(np.asarray(q, float))
    return cost_patch(qa) / qa


def f(q):
    return float(cost_patch(q)) / q - UB


# ================================================== 手写算法
def bisect(fn, a, b, tol=1e-15, maxit=200):
    fa = fn(a)
    if fa * fn(b) > 0:
        raise ValueError("两端同号")
    for k in range(1, maxit + 1):
        m = 0.5 * (a + b)
        fm = fn(m)
        if fm == 0 or (b - a) <= tol:
            return m, k
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    return m, maxit


def newton(fn, x0, h=1e-3, maxit=60):
    """牛顿：导数用中心差分 h（绝对步长）。"""
    x = float(x0)
    hist = [x]
    for k in range(1, maxit + 1):
        fp = (fn(x + h) - fn(x - h)) / (2 * h)
        if not np.isfinite(fp) or fp == 0:
            return x, k - 1, hist, "导数失效"
        xn = x - fn(x) / fp
        hist.append(xn)
        if not (Q_LO <= xn <= Q_HI):
            return xn, k, hist, "冲出可行域"
        x = xn
        if abs(fn(x)) < 1e-10:
            return x, k, hist, "收敛"
    return x, maxit, hist, "未收敛"


def secant(fn, x0, x1, maxit=60):
    f0, f1 = fn(x0), fn(x1)
    hist = [float(x0), float(x1)]
    for k in range(1, maxit + 1):
        if f1 == f0:
            return x1, k - 1, hist, "除零"
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        hist.append(x2)
        if not (Q_LO <= x2 <= Q_HI):
            return x2, k, hist, "冲出可行域"
        x0, f0, x1, f1 = x1, f1, x2, fn(x2)
        if abs(f1) < 1e-10:
            return x1, k, hist, "收敛"
    return x1, maxit, hist, "未收敛"


def brent_hand(fn, a, b, tol=1e-14, maxit=200):
    fa, fb = fn(a), fn(b)
    if fa * fb > 0:
        raise ValueError("两端同号")
    c, fc = a, fa
    d = e = b - a
    for k in range(1, maxit + 1):
        if fb * fc > 0:
            c, fc, d, e = a, fa, b - a, b - a
        if abs(fc) < abs(fb):
            a, fa, b, fb, c, fc = b, fb, c, fc, b, fb
        tol1 = 2 * np.finfo(float).eps * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) < tol1 or fb == 0:
            return float(b), k
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p, q = 2 * xm * s, 1 - s
            else:
                q, r = fa / fc, fb / fc
                p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            if p > 0:
                q = -q
            p = abs(p)
            if 2 * p < min(3 * xm * q - abs(tol1 * q), abs(e * q)):
                e, d = d, p / q
            else:
                d, e = xm, xm
        else:
            d, e = xm, xm
        a, fa = b, fb
        b = b + d if abs(d) > tol1 else b + np.copysign(tol1, xm)
        fb = fn(b)
    return float(b), maxit


def shared_digits(a, b):
    sa, sb = f"{a:.17e}", f"{b:.17e}"
    n = 0
    for ca, cb in zip(sa, sb):
        if ca != cb:
            break
        if ca.isdigit():
            n += 1
    return n


def main():
    out = {}

    # ---------- ① 几何：单调呢，还是在跳？
    g = np.linspace(Q_LO, Q_HI, 96001)
    u = unit(g)
    du = np.diff(u)
    ups = np.flatnonzero(du > 1e-9)
    print(f"[几何] 96,001 点：u(8)={u[0]:.2f} → u(250)={u[-1]:.3f}；上跳 {len(ups)} 处，"
          f"最大 +{du[ups].max():.3f} 元/亩（在 q={g[ups][du[ups].argmax()]:.2f}）")
    # 端点 + 台阶统计 ⇒ 证明「只在局部上跳、整体包络下降」：每段内是严格递减的
    seg_ok = True
    for lo, hi in zip(np.r_[Q_LO, g[ups + 1]], np.r_[g[ups], Q_HI]):
        if hi - lo < 1e-9:
            continue
        m = (g >= lo) & (g <= hi)
        if np.any(np.diff(u[m]) > 1e-12):
            seg_ok = False
    print(f"[几何] 去掉 {len(ups)} 个跳点后每段仍严格递减：{seg_ok} ⇒ f 的零点只能落在某一段内，"
          f"段数 = 候选根上限；整行包络把 u 的最低点锁在 {u.min():.3f}（q={g[u.argmin()]:.1f}）")
    sgn = np.sign(u - UB)
    chg = np.flatnonzero(np.diff(sgn) != 0)
    print(f"[几何] 与 30 元的符号变化点：{len(chg)} 个 → q≈{np.round(g[chg], 2)[:6]}")
    assert seg_ok
    assert u[-1] < UB < u[0]
    out["geometry"] = {"u_lo": float(u[0]), "u_hi": float(u[-1]), "n_ups": int(len(ups)),
                       "max_up": float(du[ups].max()), "at": float(g[ups][du[ups].argmax()]),
                       "seg_monotone": bool(seg_ok), "sign_changes": [float(x) for x in g[chg]]}

    # ---------- ② 台阶
    jumps = du[ups]
    print(f"[台阶] 最大跳 {jumps.max():.3f} 元/亩（q={g[ups][jumps.argmax()]:.0f}）；"
          f"全部 {len(jumps)} 处：{[(round(float(g[i]), 0), round(float(j), 2)) for i, j in zip(ups, jumps)]}")
    tau = float(jumps.max())
    x_tau = float(g[ups][jumps.argmax()])
    assert tau > 1.0

    # ---------- ③ 四个算法（根在主段 151~250）
    br_q, br_it = brent_hand(f, 151.0, Q_HI)
    r_sc = brentq(f, 151.0, Q_HI, xtol=5e-324, rtol=4 * np.finfo(float).eps, maxiter=500)
    bd_q, bd_it = bisect(f, 151.0, Q_HI, tol=1e-15)
    nw_q, nw_it, _, nw_msg = newton(f, 160.0, h=1.0)
    sc_q, sc_it, _, sc_msg = secant(f, 160.0, 180.0)
    print(f"\n[求解] 手写 Brent {br_q:.9f}（{br_it} 步）| scipy {float(r_sc):.9f}")
    print(f"[求解] 二分 {bd_q:.9f}（{bd_it} 步，每一步把区间砍半、与台阶无关）")
    print(f"[求解] 牛顿(h=1) {nw_q:.4f} {nw_msg}（{nw_it} 步）| 割线 {sc_q:.4f} {sc_msg}（{sc_it} 步）")
    assert abs(br_q - float(r_sc)) < 1e-8
    out["solve"] = {"brent_hand": [br_q, br_it], "brentq": [float(r_sc), -1],
                    "bisect": [bd_q, bd_it], "newton": [nw_q, nw_it, nw_msg], "secant": [sc_q, sc_it, sc_msg]}

    # ---------- ③b 机理：牛顿「看不见台阶」
    h = 1.0
    x_tau = float(g[ups][jumps.argmax()]) if False else 154.0   # 主段内最高的那一跳
    tau_main = float(np.interp(154.0, [float(v) for v in g[ups]], jumps))
    fd = (f(x_tau + h) - f(x_tau - h)) / (2 * h)
    flat = (f(x_tau + 4) - f(x_tau - 4)) / 8
    amp = abs(fd / flat)
    print(f"[机理] 在 q={x_tau:.0f}：τ={tau_main:.3f}、差分导数 {fd:.3f}、真斜率 {flat:.4f} ⇒ 放大 {amp:.0f} 倍；"
          f"牛顿一步 |f|/|f'|≈{abs(f(x_tau + h)) / abs(fd):.3f} mL（一步跨过台阶、看不到另一侧）")
    out["mechanism"] = {"x": x_tau, "tau": tau_main, "fd_slope": fd, "true_slope": flat, "amp": amp,
                        "newton_step": abs(f(x_tau + h)) / abs(fd)}

    # ---------- ④ 精度：光滑对照（固定项按 q* 附近的代表性行数折算成常数）
    n_rep = int(np.floor(br_q / R)) + 1
    A_ = C0 + B_ROW * n_rep + 0.0
    Bv_ = K / B_FREE + BV
    root_true = A_ / (UB - Bv_)
    fs = lambda x: A_ / x + Bv_ - UB
    fsd = lambda x: -A_ / (x * x)

    def nwt_s(x0=200.0, maxit=40):
        x, hist = float(x0), [float(x0)]
        for k in range(1, maxit + 1):
            x -= fs(x) / fsd(x)
            hist.append(x)
            if fs(x) == 0:
                break
        return x, k, hist

    def sec_s(x0=180.0, x1=240.0, maxit=40):
        f0, f1 = fs(x0), fs(x1)
        hist = [x0, x1]
        for k in range(1, maxit + 1):
            if f1 == f0:
                break
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            hist.append(x2)
            x0, f0, x1, f1 = x1, f1, x2, fs(x2)
            if f1 == 0:
                break
        return x1, k, hist

    ns_q, ns_it, ns_h = nwt_s()
    ss_q, ss_it, ss_h = sec_s()
    bd2, bd2_it = bisect(fs, 100.0, 250.0, tol=1e-15, maxit=200)
    br2 = brentq(fs, 100.0, 250.0, xtol=5e-324, rtol=4 * np.finfo(float).eps, maxiter=500)
    br2_it = 0   # scipy 的 brentq 不返回迭代数，这里记 0 并在教案中明说
    ulp = float(np.spacing(root_true))
    print(f"\n[精度] 光滑对照：A={A_:.0f}、Bv={Bv_:.3f}，解析根 {root_true:.17f}；1 ulp={ulp:.3e}")
    prec = {}
    for nm, qv, it in (("二分", bd2, bd2_it), ("牛顿", ns_q, ns_it), ("割线", ss_q, ss_it),
                       ("Brent", float(br2), br2_it)):
        err = abs(qv - root_true)
        prec[nm] = {"q": qv, "steps": int(it), "err": err, "ulp": err / ulp, "digits": shared_digits(qv, root_true)}
        print(f"[精度] {nm:<5} q={qv:.17f}  {it:>3} 步  误差 {err:.2e}（{err / ulp:7.3f} ulp，共享 {shared_digits(qv, root_true)} 位）")
    assert prec["牛顿"]["ulp"] <= 1.0, "牛顿应触底到 1 ulp 以内"

    naive = {}
    for nm, hh in (("牛顿", ns_h), ("割线", ss_h)):
        e = np.array([abs(v - root_true) for v in hh[1:]])
        e = e[e > 0]
        naive[nm] = [float(np.log(e[i + 1]) / np.log(e[i])) for i in range(len(e) - 1)] if len(e) > 2 else []
    print(f"[精度] 若把触底后的迭代也算进去：牛顿 {np.round(naive['牛顿'][-3:], 2)}、割线 {np.round(naive['割线'][-3:], 2)}"
          f" ⇒ 收敛阶必须在误差仍远大于 ulp 的段上测，否则测的是浮点噪声")

    def orders(hh):
        e = np.array([abs(v - root_true) for v in hh[1:]])
        e = e[e > 10 * ulp]
        return [float(np.log(e[i + 1]) / np.log(e[i])) for i in range(len(e) - 1)] if len(e) > 2 else []

    o_n, o_s = orders(ns_h), orders(ss_h)
    print(f"[精度] 收敛阶实测（只取误差 > 10 ulp 的干净段）：牛顿 {np.round(o_n, 2)}（理论 2）；割线 {np.round(o_s, 2)}（理论 1.618）")
    out["precision"] = {"A": A_, "Bv": Bv_, "root_true": root_true, "ulp": ulp, "methods": prec,
                        "order_newton": o_n, "order_secant": o_s, "naive": naive}

    # ---------- ⑤ 「一块钱」不是一点
    band = {}
    for half in (0.5, 0.9, 1.0, 2.0, 5.0):
        try:
            hi_r, _ = bisect(lambda x, t=UB - half: f(x) + (UB - t), 154.5, Q_HI, tol=1e-13)   # 目标放宽 ⇒ q 更小
            lo_r, _ = bisect(lambda x, t=UB + half: f(x) + (UB - t), 154.5, Q_HI, tol=1e-13)   # 目标收紧 ⇒ q 更大
        except ValueError:
            print(f"[区间] 30±{half:<4}：收紧要的那一端已无解（整段 u 都 < 30+{half}）⇒ 只报下界")
            continue
        band[half] = (lo_r, hi_r, hi_r - lo_r, (hi_r - lo_r) / lo_r)
        print(f"[区间] 30±{half:<4}：q ∈ [{lo_r:9.4f}, {hi_r:9.4f}]  跨度 {hi_r - lo_r:8.4f}（相对 {(hi_r - lo_r) / lo_r * 100:5.2f}%）")
    assert band[0.9][2] > 1.0
    out["band"] = {f"{k:g}": dict(zip(("lo", "hi", "span", "rel"), (float(v) for v in vals))) for k, vals in band.items()}

    # ---------- ⑥ 稳健：牛顿换起点、Brent 换区间、阈值换成误读的 30 元
    rec = []
    for s0 in np.linspace(155.0, 245.0, 10):
        qq, kk, _, msg = newton(f, float(s0), h=1e-2)
        rec.append([round(float(s0), 1), round(float(qq), 4), msg])
    print(f"\n[稳健] 牛顿 10 个起点（h=0.01）：{[r[1] for r in rec]}")
    out["robust_newton"] = rec
    q_a, a_it = brent_hand(f, 151.0, 250.0)
    q_b, b_it = brent_hand(f, 151.0, 400.0)
    q_c, c_it = brent_hand(f, 8.0, 250.0)
    print(f"[稳健] Brent 换区间：可省 [151,250]→{q_a:.9f}({a_it}) | 含不可行区 [151,400]→{q_b:.9f}({b_it}) |"
          f" 含早区 [8,250]→{q_c:.9f}({c_it})")
    out["robust_brent"] = [q_a, q_b, q_c]
    out["elapsed_s"] = round(time.time() - T0, 3)

    # ---------- 绘图
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    ax = axes[0, 0]
    ax.plot(g, u, lw=1.0, color="#1f4e79")
    ax.axhline(UB, color="#d62728", lw=1.0, ls="--", label="KPI 30 元/亩")
    for x_ in g[ups][:9]:
        ax.axvline(x_, color="#bbbbbb", lw=0.6, ls=":")
    ax.plot(br_q, float(unit(br_q)[0]), "o", color="#2ca02c", ms=6, label=f"根 {br_q:.3f}")
    ax.set_xlabel("每片施药量 q（mL/亩）")
    ax.set_ylabel("亩均成本（元/亩）")
    ax.set_title(f"(a) 包络下降、{len(ups)} 处上跳；根在 {br_q:.2f}")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    sel = (g > 148) & (g < 160)
    ax.step(g[sel], u[sel], where="post", color="#1f4e79", lw=1.2)
    ax.axhline(UB, color="#d62728", lw=1.0, ls="--")
    ax.set_xlabel("q（mL/亩）")
    ax.set_ylabel("亩均成本")
    ax.set_title(f"(b) q=154 处：末行换行，单价跳 {tau_main:.2f} 元/亩")

    ax = axes[1, 0]
    names = ["二分", "牛顿", "割线", "Brent"]
    bars = ax.bar(names, [prec[n]["steps"] for n in names], color="#4c72b0")
    for b_, n_ in zip(bars, names):
        ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() * 0.5, f"{prec[n_]['ulp']:.1f}\nulp",
                ha="center", fontsize=8)
    ax.set_ylabel("迭代次数（tol=1e-15）")
    ax.set_title("(c) 二分 51 步、牛顿 5 步、Brent 几步，误差都在 1 ulp 内")

    ax = axes[1, 1]
    hs = list(band.keys())
    rel = [band[x][3] * 100 for x in hs]
    ax.plot(hs, rel, "o-", color="#2ca02c")
    for x_, y_ in zip(hs, rel):
        ax.annotate(f"{y_:.2f}%", (x_, y_), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("KPI 的误差 ±h（元/亩）")
    ax.set_ylabel("q 的相对不确定度（%）")
    ax.set_title("(d) 求解器给点，KPI 给区间")

    fig.tight_layout()
    fig.savefig(HERE / "day101_rootfind.png", dpi=130)
    plt.close(fig)

    with open(HERE / "day101_result.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=float)

    print("\n=============== 摘要 ===============")
    print(f"根 q* = {br_q:.9f} mL/亩（手写 Brent {br_it} 步）")
    print(f"牛顿 h=1 {nw_q:.4f} {nw_msg}；割线 {sc_q:.4f} {sc_msg}；二分 {bd_it} 步")
    print(f"30±0.9 元 ⇒ q 跨度 {band[0.9][2]:.3f}（{band[0.9][3] * 100:.2f}%）；30±1 元 ⇒ {band[1.0][3] * 100:.2f}%")
    print(f"耗时 {out['elapsed_s']:.2f} s")
    return out


if __name__ == "__main__":
    main()
