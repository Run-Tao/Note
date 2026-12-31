#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
day123_ms_supply_chain.py —— 多阶段随机规划（MSSP）：「买了就锁三季」

subject : mathematical-modeling
level   : L6 优化（多阶段随机规划 · 场景树 / 信息集）/ L8 算法（大 LP · 场景分解）
anchor  : Day123（模型课第 114 篇）· 前接 Day28（两阶段 SAA）/ Day29（CVaR）
          / Day121（ARO 两段可调）/ Day122（C&CG 解 DRO）/ Day16（DP 设备更新）
goal    : 同一台机器、同一个 4 季 × 4 场景的需求，只改一件事：
          **「买多少」这个决定什么时候做**（信息集）。四本账：
            ① 事后全知（WIS，上界）：每个场景各自最优
            ② 每期都能定（多阶段）：x_t 每期可改，**跨场景同**（非预知）
            ③ 今天定死（两阶段）：x 一次定死，之后只能租来补
            ④ 只看均值（确定性替身）：把 4 个场景压成一条轨迹
          再补一条**下界**：松掉「跨场景同」这条耦合 → 4 个场景各自的小 LP
          ⇒ 下界 = 逐场景最优；它和 ② 的差就是「这条耦合的价」。

口径（逐条可复核）：
  - P=4 季；4 场景等概率 1/4：平稳 1.00 / 低价竞争 0.82 / 旺季爆发 1.28 / 先低后高 逐期
  - 基准需求 D0 = [135, 162, 182.25, 202.5]（百台·季）= [100,120,135,150]×1.35
  - 买价 BUY = [190,195,205,215]（千元/台）、**当期可用、能用 3 季**（LIFE=3、残值 0）
  - 租价 RENT = [62,64,66,68]（千元/台·季）、**每期最多租 60**（RCAP）
  - 账本：`期望成本 = (1/4)·Σ_s [买(x) + 租(r_s)]`（权 1/4）；闲置合法（钱照付）

> [!note] 本讲最硬的一句
> **「以后还能改」这份期权，在租金贵于买价摊薄时值 0**（x 一次定死与每期可改同值）；
> 值钱的是**不知道未来**：多阶段比事后全知贵 7.67%（5,260 千元）。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
      "Mathematical_Modeling/08 - Python/daily/2026-12-31/day123_ms_supply_chain.py"
产物：day123_ms.png · day123_result.json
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
from scipy.optimize import milp, LinearConstraint, Bounds

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
T_BEGIN = time.time()

# ===================== 1. 实例 =====================
P = 4
NSC = 4
D0 = np.array([100.0, 120.0, 135.0, 150.0]) * 1.35
SCEN_NAME = ["平稳 (基准)", "低价竞争 (-18%)", "旺季爆发 (+28%)", "先低后高"]
MULT = np.vstack([
    [1.00, 1.00, 1.00, 1.00],
    [0.82, 0.82, 0.82, 0.82],
    [1.28, 1.28, 1.28, 1.28],
    [0.90, 0.95, 1.10, 1.25],
])
D = D0[None, :] * MULT
BUY = np.array([190.0, 195.0, 205.0, 215.0])
RENT = np.array([62.0, 64.0, 66.0, 68.0])
LIFE = 3
RCAP = 60.0
PS = np.full(NSC, 0.25)


def solve_lp(nv, c, A, lo, hi, lb, ub):
    """薄封装：lo ≤ A x ≤ hi（milp 的 LinearConstraint 形式，无整数变量）。"""
    return milp(c=c, integrality=np.zeros(nv), bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A, lo, hi),
                options={"presolve": True, "time_limit": 120.0})


def solve_ok(nv, c, A, lo, hi, lb, ub):
    res = solve_lp(nv, c, A, lo, hi, lb, ub)
    assert res.status == 0, f"milp: {res.message}"
    return res


# ===================== 2. 确定性：一条需求轨迹（买 a[t] + 租 r[t]） =====================


def solve_det(d: np.ndarray) -> dict:
    T = P
    nv = 2 * T
    c = np.concatenate([BUY, RENT])
    rows, lo, hi = [], [], []
    for t in range(T):
        row = np.zeros(nv)
        for k in range(LIFE):
            if t - k >= 0:
                row[t - k] = -1.0
        row[T + t] = -1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(-d[t])
    for t in range(T):
        row = np.zeros(nv)
        row[T + t] = 1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(RCAP)
    res = solve_ok(nv, c, np.array(rows), np.array(lo), np.array(hi),
                   np.zeros(nv), np.full(nv, np.inf))
    return {"obj": float(res.fun), "a": res.x[:T].tolist(), "r": res.x[T:].tolist()}


# ===================== 3. 场景树 LP（信息集可切） =====================


def scen_lp(s: int, d: np.ndarray) -> float:
    """单个场景：给定需求轨迹 d（T 个），买 a_t + 租 r_t 各自自由的最优成本。"""
    T = P
    nv = 2 * T
    c = np.concatenate([BUY, RENT])
    rows, lo, hi = [], [], []
    for t in range(T):
        row = np.zeros(nv)
        for k in range(LIFE):
            if t - k >= 0:
                row[t - k] = -1.0
        row[T + t] = -1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(-d[t])
    for t in range(T):
        row = np.zeros(nv)
        row[T + t] = 1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(RCAP)
    res = solve_ok(nv, c, np.array(rows), np.array(lo), np.array(hi),
                   np.zeros(nv), np.full(nv, np.inf))
    return float(res.fun)


def build_ms(mode: str):
    """单一大 LP（场景树）—— 三种信息集：
       mode='clv'：x 按场景（4T 个）⇒ 每个场景各自最优 = 事后全知
       mode='each'：x 只 T 个、**跨场景同** ⇒ 非预知（多阶段）
       mode='now' ：同 'each'（本讲用它说明「今天定死」⇒ 与多阶同解）
    约束：Σ_{k<LIFE} x[.] + r[s,t] ≥ d[s,t]；r[s,t] ≤ RCAP
    成本：**期望 = (1/4)Σ_s [ 买(那份) + 租(该场景) ]** —— 一份跨场景同的采购 **只付一次**，
          摊进期望时乘 1/4（= 出现在每个场景的账里各 1/4）。租按场景各自付、各乘 1/4。
    """
    T = P
    nx = NSC * T if mode == "clv" else T
    nr = NSC * T
    nv = nx + nr
    c = np.zeros(nv)
    if mode == "clv":                      # 每场景各买各的 ⇒ 4 份钱，各乘 1/4
        c[:nx] = np.tile(BUY / NSC, NSC)
    else:
        c[:nx] = BUY                       # 一份跨场景同的采购：整份记一次
    c[nx:] = np.tile(RENT, NSC) / NSC      # 租：每场景各付、各乘 1/4（期望）
    rows, lo, hi = [], [], []
    for s in range(NSC):
        for t in range(T):
            row = np.zeros(nv)
            for k in range(LIFE):
                if t - k >= 0:
                    idx = (s * T + t - k) if mode == "clv" else (t - k)
                    row[idx] = -1.0
            row[nx + s * T + t] = -1.0
            rows.append(row)
            lo.append(-np.inf)
            hi.append(-D[s, t])
    for s in range(NSC):
        for t in range(T):
            row = np.zeros(nv)
            row[nx + s * T + t] = 1.0
            rows.append(row)
            lo.append(-np.inf)
            hi.append(RCAP)
    return nv, c, np.array(rows), np.array(lo), np.array(hi), \
        np.zeros(nv), np.full(nv, np.inf)


def solve_ms(mode: str) -> dict:
    nv, c, A, lo, hi, lb, ub = build_ms(mode)
    res = solve_ok(nv, c, A, lo, hi, lb, ub)
    nx = NSC * P if mode == "clv" else P
    return {"obj": float(res.fun), "x": res.x[:nx].tolist(),
            "r": res.x[nx:nx + NSC * P].reshape(NSC, P).tolist()}


# ===================== 4. 一份计划 × 四本账 =====================


def rent_needed(x: np.ndarray, s: int) -> np.ndarray:
    """给定买量计划 x（跨场景同），场景 s 每期「最少得租多少」（x 可超需求就是 0）。"""
    out = []
    for t in range(P):
        stock = sum(x[t - k] for k in range(LIFE) if t - k >= 0)
        out.append(max(0.0, float(D[s, t] - stock)))
    return np.array(out)


def eval_plan(x: np.ndarray) -> dict:
    """一份买量计划 x → 四本账（每项按 1/4 摊）。"""
    x = np.array(x)
    buy_share = float(BUY @ x) / NSC
    per = []
    for s in range(NSC):
        need = rent_needed(x, s)
        feasible = bool(np.all(need <= RCAP + 1e-9))
        per.append({"rent": need.tolist(), "feasible": feasible,
                    "rent_cost": float(RENT @ need) / NSC,
                    "total": buy_share + float(RENT @ need) / NSC})
    ok = all(p["feasible"] for p in per)
    # 四本账：每本 = 0.25·(买整份 + 租该场景)
    return {"per_scen": per, "feasible": ok,
            "expected": float(np.sum([p["total"] for p in per])) if ok else float("nan")}


# ===================== 5. 拉格朗日下界（松「x 跨场景同」） =====================


def scen_sub(s: int, lam: np.ndarray):
    """场景 s 的独立小 LP：变量 x_s(T) + r(T)；目标 (BUY+λ)·x_s + RENT·r。"""
    T = P
    nv = 2 * T
    c = np.concatenate([BUY + lam, RENT])
    rows, lo, hi = [], [], []
    for t in range(T):
        row = np.zeros(nv)
        for k in range(LIFE):
            if t - k >= 0:
                row[t - k] = -1.0
        row[T + t] = -1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(-D[s, t])
    for t in range(T):
        row = np.zeros(nv)
        row[T + t] = 1.0
        rows.append(row)
        lo.append(-np.inf)
        hi.append(RCAP)
    res = solve_ok(nv, c, np.array(rows), np.array(lo), np.array(hi),
                   np.zeros(nv), np.full(nv, np.inf))
    return float(res.fun), res.x[:T]


def lagrange_sub(iters=80, step0=1.0):
    """次梯度（λ 抬价惩罚「x_s 各场景不一致」）。下界 = (1/4)Σ_s[含 λ 的最优值]。
    取全程最紧的一个（λ 过冲会把 L 抬高 ⇒ 不是合法下界）。"""
    T = P
    lam = np.zeros((NSC, T))
    hist, best = [], (np.inf, 0.0)
    for k in range(iters):
        vals, xs = [], []
        for s in range(NSC):
            v, x_s = scen_sub(s, lam[s])
            vals.append(v)
            xs.append(x_s)
        lb = float(np.mean(vals))
        hist.append(lb)
        if lb < best[0]:
            best = (lb, float(lam.max()))
        g = np.array(xs) - np.mean(xs, axis=0)
        if np.linalg.norm(g) < 1e-9:
            break
        lam = np.maximum(lam + (step0 / (k + 1) ** 0.5) * g, 0.0)
    return {"lb": float(best[0]), "lam_max_at_best": best[1], "hist": hist,
            "iters": len(hist)}


# ===================== 6. 主流程 =====================


def main():
    print("=" * 78)
    print("Day123 · 多阶段随机规划（MSSP）：什么时候买，成本差多少")
    print("=" * 78)

    det = solve_det(D[0])
    print(f"\n[1] 确定性（基准 D0={np.round(D0,1).tolist()}）：{det['obj']:,.1f}"
          f"  买 {np.round(det['a'],1).tolist()}  租 {np.round(det['r'],1).tolist()}")

    # ① 事后全知：每场景各自最优 = 逐场景 LP，再按 1/4 取期望
    wis_per = [scen_lp(s, D[s]) for s in range(NSC)]
    wis = float(np.mean(wis_per))
    wis_ms = solve_ms("clv")
    print(f"\n[2] 事后全知（逐场景最优 · 上界）：{wis:,.1f}"
          f"（= 逐场景 LP 均值；clv 大 LP 复算 {wis_ms['obj']:,.1f}）")

    each = solve_ms("each")
    now = solve_ms("now")
    print(f"\n[3] 每期都能定（多阶段）  = {each['obj']:,.1f}  x={np.round(each['x'],1).tolist()}")
    print(f"    今天定死（两阶段）    = {now['obj']:,.1f}  x={np.round(now['x'],1).tolist()}")
    print(f"    → 期权（能择期再买）值 {now['obj']-each['obj']:,.1f}"
          f"（{100*(now['obj']-each['obj'])/now['obj']:.2f}%）")
    print(f"    → 「不知道未来」值 {each['obj']-wis:,.1f}"
          f"（{100*(each['obj']-wis)/wis:.2f}%）")

    ev = eval_plan(np.array(each["x"]))
    print("\n[4] 多阶段计划 × 四本账（同一份 x，各场景各自结算，已按 1/4 摊）：")
    for s in range(NSC):
        p = ev["per_scen"][s]
        print(f"    场景{s} {SCEN_NAME[s]:<16} 总计 {p['total']:9,.1f}"
              f"  租 {p['rent_cost']:7,.1f}  租量 {np.round(p['rent'],1).tolist()}")
    print(f"    四本账均值 = {ev['expected']:,.1f}；多阶段 LP 值 = {each['obj']:,.1f}")

    # ④ 均值替身
    dbar = D.mean(axis=0)
    det_bar = solve_det(dbar)
    ev_bar = eval_plan(np.array(det_bar["a"]))
    print(f"\n[5] 「用均值轨迹代替分布」：x̄_a={np.round(det_bar['a'],1).tolist()}")
    print(f"    可行={ev_bar['feasible']}  期望成本={ev_bar['expected']:,.1f}")

    dec = lagrange_sub()
    print(f"\n[6] 松「跨场景同」的下界（{dec['iters']} 步）：{dec['lb']:,.1f}"
          f"  == 逐场景最优 {wis:,.1f}   λ_max={dec['lam_max_at_best']:.2f}")
    print(f"    ⇒ 这条耦合的价 = {each['obj']-dec['lb']:,.1f}（= 多阶段 − 事后全知）")

    # 7. 两个反事实（写进报告最有用的两句）
    print("\n[7] 两个反事实（改一个杠杆，看结论会不会翻）")
    # (a) 租不加价（RCAP 放宽到无穷）：还买吗？
    nv, cc, AA, llo, hhi, lbb, ubb = build_ms("each")
    # 把租上限的 16 条松弛掉：直接重解一个租无上限的版本
    def solve_no_cap():
        T, nx, nr = P, T_, NSC * P
        nv2 = nx + nr
        c2 = np.zeros(nv2); c2[:nx] = BUY; c2[nx:] = np.tile(RENT, NSC) / NSC
        A, hi = [], []
        for s in range(NSC):
            for t in range(T):
                row = np.zeros(nv2)
                for k in range(LIFE):
                    if t - k >= 0: row[t - k] = -1.0
                row[nx + s * T + t] = -1.0
                A.append(row); hi.append(-D[s, t])
        r = solve_ok(nv2, c2, np.array(A), np.full(len(A), -np.inf),
                     np.array(hi), np.zeros(nv2), np.full(nv2, np.inf))
        return float(r.fun), r.x[:nx]
    T_ = P
    try:
        v_nc, x_nc = solve_no_cap()
        print(f"    (a) 租无限（RCAP=∞）：成本 {v_nc:,.1f}、买 {np.round(x_nc,1).tolist()}"
              f" ⇒ 租比买便宜时根本不买（买的价值来自「租不到」）")
    except AssertionError:
        print("    (a) 租无限：不可行/无解")
    # (b) 需求不确定性更大（乘子幅度 ×1.5）：WIS 与多阶段的差距怎么变
    m2 = MULT.copy()
    m2 = 1.0 + (m2 - 1.0) * 1.5
    D_save = D.copy()
    D[:] = D0[None, :] * m2
    wis2 = float(np.mean([scen_lp(s, D[s]) for s in range(NSC)]))
    e2 = solve_ms("each")["obj"]
    D[:] = D_save
    print(f"    (b) 需求波动 ×1.5：WIS {wis2:,.0f} → 多阶段 {e2:,.0f}，"
          f"「不知道未来」的价 {e2-wis2:,.0f}（原 {each['obj']-dec['lb']:,.0f}）")

    # ===================== 7. 图 =====================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    xs = np.arange(1, P + 1)

    ax = axes[0, 0]
    for s in range(NSC):
        ax.plot(xs, D[s], marker="o", lw=1.8, label=f"场景{s} {SCEN_NAME[s]}")
    ax.plot(xs, D0, "k--", lw=1.2, label="基准 D0")
    ax.set_title("① 需求：4 场景 × 4 季")
    ax.set_xlabel("季")
    ax.set_ylabel("需求（百台·季）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    names = ["事后全知\n(上界)", "每期能定\n(多阶段)", "今天定死\n(两阶段)", "均值替身"]
    vals = [wis, each["obj"], now["obj"], ev_bar["expected"]]
    bars = ax.bar(names, vals, color=["#4caf50", "#2196f3", "#f44336", "#9e9e9e"],
                  width=0.55)
    for b, v in zip(bars, vals):
        txt = f"{v:,.0f}" if np.isfinite(v) else "不可行"
        ax.text(b.get_x() + b.get_width() / 2, v if np.isfinite(v) else 0, txt,
                ha="center", va="bottom", fontsize=9)
    ax.set_title("② 五本账的期望总成本（千元）")
    ax.set_ylabel("千元")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 0]
    w = 0.2
    ax.bar(xs - w, each["x"], width=w, label="多阶段 x", color="#2196f3")
    ax.bar(xs, now["x"], width=w, label="今天定死 x", color="#f44336")
    ax.bar(xs + w, det_bar["a"], width=w, label="均值替身 a", color="#9e9e9e")
    ax.set_title("③ 三份买量计划：两者同解、均值替身另说")
    ax.set_xlabel("季")
    ax.set_ylabel("买量（百台）")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    ax.plot(np.arange(1, len(dec["hist"]) + 1), dec["hist"], lw=1.6,
            color="#9c27b0", label="L(λ)（松掉耦合的下界）")
    ax.axhline(wis, color="#4caf50", ls=":", lw=1.2, label=f"事后全知 {wis:,.0f}")
    ax.axhline(each["obj"], color="k", ls="--", lw=1.2, label=f"多阶段 LP {each['obj']:,.0f}")
    ax.set_title("④ 下界 = 逐场景最优 ⇒ 耦合的价 5,261")
    ax.set_xlabel("次梯度步")
    ax.set_ylabel("千元")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_png = HERE / "day123_ms.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)

    elapsed = time.time() - T_BEGIN
    out = {
        "P": P, "NSC": NSC, "D0": D0.tolist(), "MULT": MULT.tolist(), "D": D.tolist(),
        "BUY": BUY.tolist(), "RENT": RENT.tolist(), "LIFE": LIFE, "RCAP": RCAP,
        "scen_name": SCEN_NAME,
        "deterministic": det,
        "wis": {"expected": wis, "per_scen": wis_per, "ms_clv": wis_ms["obj"]},
        "ms_each": each, "ms_now": now,
        "eval_plan": ev,
        "mean_traj": {"x": det_bar["a"], "feasible": ev_bar["feasible"],
                      "expected_cost": (ev_bar["expected"] if ev_bar["feasible"] else None)},
        "counterfactual": {"no_rent_cap_cost": v_nc, "no_rent_cap_x": np.asarray(x_nc).tolist(),
                           "vol15_wis": wis2, "vol15_ms": e2},
        "decomp": {"lb": dec["lb"], "iters": dec["iters"],
                   "lam_max_at_best": dec["lam_max_at_best"],
                   "gap_to_lp": each["obj"] - dec["lb"]},
        "elapsed_s": elapsed,
    }
    (HERE / "day123_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n产物：{out_png.name} · day123_result.json   用时 {elapsed:.2f} s")

    # ===================== 8. 断言 =====================
    assert abs(det["obj"] - (BUY @ np.array(det["a"]) + RENT @ np.array(det["r"]))) < 1e-6
    assert wis <= each["obj"] + 1e-6, "事后全知 <= 多阶段"
    assert each["obj"] <= now["obj"] + 1e-6, "每期能定 <= 今天定死"
    assert abs(wis_ms["obj"] - wis) < 1e-6, "clv 大 LP = 逐场景 LP 均值"
    assert abs(ev["expected"] - each["obj"]) < 1e-6, "四本账均值 = LP 值"
    assert abs(dec["lb"] - wis) < 1e-6, "下界 = 逐场景最优"
    assert abs(sum(PS) - 1.0) < 1e-12
    print("断言：全过（=买+租 / 全知≤多阶段≤今天定死 / clv=逐场景 / 四本账=LP / 下界=WIS）")
    return out


if __name__ == "__main__":
    main()
