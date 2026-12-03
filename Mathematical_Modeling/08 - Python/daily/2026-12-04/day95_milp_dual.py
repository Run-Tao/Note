# -*- coding: utf-8 -*-
"""
day95_milp_dual.py — Day95 「多一个名额值多少钱」：0-1 背包的间隙全 0，但价目表仍是台阶
subject : mathematical-modeling
level   : L4 优化（0-1 背包 · LP 松弛对偶 · 灵敏度区间 · 单侧影子价）· L10 模型检验（哪些数能当价格报）
anchor  : [[Day92 - 不可分割的奖额先排后分还是边分边排]]（同一批 8 村分数、一个数不改；那一讲只交名单）
          [[Day93 - 名额配额的代价曲线公平与效率逆优化]]（「价」是重解出来的台阶；本讲问「能不能不重解就报价」）
          [[Day76 - 整数规划LP松弛整数性间隙与割平面整箱接单]]（LP 松弛 → 间隙：本讲给「间隙=0 但 Δz 仍是台阶」的实例）
          [[Day26 - 线性规划对偶理论影子价格与敏感性分析]]（影子价成立的前提：连续、单侧、不进整数）
goal    : Day92 交出去的是「西塘/河湾/石桥/高岭/桐子」五个名字和 1.2504 一个数。局长接着问三句，同一张账本三种答法：
          1) 名额多一个 / 少一个，各值多少分？那个「0.1963 分/名额」能直接写进预算说明吗？
          2) 不扩名额，我给联星补 2 分（0.1963→0.1983），他能挤进来吗？挤进来我总分掉多少？
          3) 求解器说 1.2504 最优，我拿什么向评审证明没漏更好的？
做法：
  1) 分数袋 = 0-1 背包 · 连续容量 b：整数 z*(K) 全扫；闭式分数背包当 LP 松弛；HiGHS 双签；
  2) 发现「间隙全 0」—— 8 个分数互不相等 ⇒ 分数背包每次恰好装满整数 ⇒ LP 上界贴死整数；**但这不等于价格是直线**；
  3) 看 Δz(K)：0.2686 / 0.2244 / 0.2165 / 0.2140 / 0.1963 / 0.1471 / 0.0405 —— 一眼台阶，斜率从 0.2686 掉到 0.0405；
  4) 单侧影子价：b=K 处的对偶 = s_(K)（第 K 名分数）= 从 b=K 拉到 K+ε 的成本；它**不能**用来算 K→K−1；
  5) 换人实验：给第 6 名加 ε 挤进名单；再给第 5 名加同样多的分 —— 同一笔加分，一处 0、一处 +0.0178（「进不进得去」决定一切）；
  6) 界：随机可行解（下界）vs LP（上界）—— 上界贴死不等于价目表是直线；
  7) 噪声：2000 次 ×(1±5%)，名单翻转率、对偶区间、Δz 区间；**对偶是均匀噪声的均值时，均值 ≠ 期望升格价**。
产出：day95_result.json / day95_dual.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-04/day95_milp_dual.py"
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from scipy.optimize import linprog, milp, LinearConstraint, Bounds  # noqa: E402

warnings.filterwarnings("error")

HERE = Path(__file__).resolve().parent
t0 = time.time()
rng = np.random.default_rng(20261204)

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

R: dict = {}

# ================================================================ 0. 数据（Day91/92/93 同一份分数，权重一个数不改）
VILLAGES = ["西塘", "联星", "河湾", "石桥", "黄泥", "高岭", "桐子", "新坝"]
RAW = np.array([
    [8120, 23600, 0.28, 4.2, 3, 860],
    [6420, 19100, 0.51, 9.8, 2, 540],
    [5860, 21800, 0.22, 3.1, 3, 620],
    [4210, 24500, 0.35, 12.6, 2, 910],
    [3980, 20400, 0.44, 15.3, 1, 730],
    [5120, 22900, 0.31, 6.4, 2, 480],
    [6320, 19800, 0.58, 11.2, 2, 1020],
    [960, 15600, 0.62, 8.7, 1, 310],
], dtype=float)
BENEFIT = np.array([True, True, False, False, True, True])
N = RAW.shape[0]

Z = RAW / np.linalg.norm(RAW, axis=0)
Z[:, ~BENEFIT] = -Z[:, ~BENEFIT]
W = np.array([0.28, 0.26, 0.12, 0.08, 0.10, 0.16])
W = W / W.sum()
score = Z @ W
order = np.argsort(-score)                  # 名次
s_desc = score[order]
R["scores"] = {VILLAGES[i]: round(float(score[i]), 6) for i in range(N)}
R["rank"] = [VILLAGES[i] for i in order]

assert np.all(np.diff(s_desc) < 0), "本讲前提：8 个分数互不相等（否则分数背包会有多个临界项、间隙不为 0）"


def solve_int(K: int, s: np.ndarray = None):
    s = score if s is None else np.asarray(s, float)
    res = milp(c=-s, constraints=LinearConstraint(np.ones((1, N)), 0, K),
               bounds=Bounds(np.zeros(N), np.ones(N)), integrality=np.ones(N))
    if not res.success:
        raise RuntimeError(f"K={K} 不可行: {res.message}")
    y = np.where(res.x > 0.5, 1, 0)
    return float(s @ y), y


def solve_lp(b: float, s: np.ndarray = None):
    """LP 松弛：max Σ s y,  Σ y ≤ b,  0≤y≤1。返回 (值, y, 对偶 λ)。"""
    s = score if s is None else np.asarray(s, float)
    res = linprog(c=-s, A_ub=np.ones((1, N)), b_ub=[b], bounds=[(0, 1)] * N, method="highs")
    assert res.success, (b, res.message)
    return float(s @ res.x), res.x, float(res.ineqlin.marginals[0])


def frac_knapsack(b: float, s: np.ndarray = None):
    """分数背包闭式：按分数降序装满 b。返回 (值, x, 最后被动到的下标, 它被装的份额)。"""
    s = score if s is None else np.asarray(s, float)
    o = np.argsort(-s)
    x = np.zeros(N)
    left = float(b)
    ell, share = -1, 0.0
    for i in o:
        if left <= 1e-12:
            break
        take = min(1.0, left)
        x[i] = take
        left -= take
        ell, share = int(i), float(take)
    return float(s @ x), x, ell, share


# ================================================================ 1. 主实验
def main():
    z5, y5 = solve_int(5)
    R["base"] = {"K": 5, "z": z5, "chosen": [VILLAGES[i] for i in np.flatnonzero(y5)]}

    # ---- 1.1 名额全扫：整数 vs 闭式分数 vs HiGHS，三路对签
    sweep = []
    for k in range(1, N + 1):
        zi, yi = solve_int(k)
        zl, xl, dk = solve_lp(k)
        zf, xf, ell, share = frac_knapsack(k)
        sweep.append({"K": k, "int": zi, "lp": zl, "frac": zf, "dual": dk, "gap": zl - zi,
                      "chosen": [VILLAGES[i] for i in np.flatnonzero(yi)]})
        assert abs(zl - zf) < 1e-9, ("闸门1：分数背包闭式 vs HiGHS", k, zl, zf)
        assert zl >= zi - 1e-9, ("闸门4反例：LP 上界跌破整数最优 ⇒ 算错了", k, zl, zi)
        if k <= N - 1:  # 最优性判据：b=K 的对偶 = **第 K+1 名**（那一位才是「再拉一点就要买的人」）
            assert abs(abs(dk) - s_desc[k]) < 1e-9, (k, dk, s_desc[k])
    R["sweep"] = sweep
    R["gap_all_zero"] = bool(all(abs(st["gap"]) < 1e-9 for st in sweep))

    # ---- 1.2 连续预算 b∈[0.5, 8.5]：LP 值曲线 vs 整数阶梯
    rows = []
    for b in np.round(np.arange(0.5, 8.5001, 0.5), 4):
        zf, xf, ell, share = frac_knapsack(float(b))
        lo = solve_int(int(np.floor(b)))[0] if b >= 1 else 0.0
        rows.append({"b": float(b), "frac": zf, "int_floor": lo,
                     "ell": VILLAGES[ell], "share": share})
    R["cont"] = rows

    # ---- 1.3 反向自检：b 从 5 往下调，看它说的是不是「上一格」的人
    back = []
    for b in (4.9, 4.5, 4.1, 4.001):
        zl, xl, dk = solve_lp(b)
        _, _, ell, share = frac_knapsack(b)
        back.append({"b": b, "lp": zl, "dual": abs(dk), "ell": VILLAGES[ell],
                     "true_step_up": sweep[4]["int"] - sweep[3]["int"]})
    R["backward"] = back
    R["len_check"] = {"b4.001_ell": back[3]["ell"], "b4.001_dual": back[3]["dual"],
                      "s_desc[4]": float(s_desc[4]),
                      "verdict": "往左调时对偶说的是「第 5 名（高岭）」，它恰好等价于要跨回 K=5 那一步"}

    # ---- 1.4 单侧区间：Δz 台阶 vs b=K 对偶
    ticks = []
    for k in range(1, N):
        dz_up = sweep[k]["int"] - sweep[k - 1]["int"]
        dual = abs(sweep[k - 1]["dual"])
        ticks.append({"k": k, "dz_up": dz_up, "dual_at_k": dual,
                      "next_person_score": float(s_desc[k]),
                      "ratio": dz_up / dual})
    R["ticks"] = ticks

    # ---- 1.5 联星 vs 高岭：0.0178 分值的不是分，是「进不进得去」
    i5, i6 = int(order[4]), int(order[5])
    gap56 = float(score[i5] - score[i6])
    need = gap56 + 1e-6
    s2 = score.copy(); s2[i6] += need
    z2, y2 = solve_int(5, s2)
    s3 = score.copy(); s3[i5] += need
    z3, y3 = solve_int(5, s3)
    R["marginal"] = {"v5": VILLAGES[i5], "v6": VILLAGES[i6], "gap": gap56, "need": need,
                     "v6_in": bool(y2[i6] == 1), "list_after": [VILLAGES[i] for i in np.flatnonzero(y2)],
                     "z_after_6th": z2, "dz_6th": z2 - z5,
                     "z_after_5th": z3, "dz_5th": z3 - z5,
                     "note": "同一笔加分：给第 6 名只换来「换人、总分不变」；给第 5 名是「分真的涨 0.0178」"}

    # ---- 1.6 界：随机可行解下界 vs LP 上界
    lb = []
    for k in range(1, N + 1):
        best = -np.inf
        for _ in range(500):
            pick = rng.choice(N, size=k, replace=False)
            best = max(best, float(score[pick].sum()))
        lb.append(best)
    ub = [st["lp"] for st in sweep]
    R["bounds"] = {"K": list(range(1, N + 1)), "lb_random": lb, "ub_lp": ub,
                   "lb_valid": bool(all(lb[k] <= sweep[k]["int"] + 1e-9 for k in range(N))),
                   "ub_valid": bool(all(ub[k] >= sweep[k]["int"] - 1e-9 for k in range(N))),
                   "ub_tight": bool(all(abs(ub[k] - sweep[k]["int"]) < 1e-9 for k in range(N)))}

    # ---- 1.6b 反例：去掉「互不相等」前提 —— 让第 5、6 名并列（联星补到 0.2140）
    eq = score.copy()
    eq[i6] = score[i5]            # 真并列：联星 = 高岭 = 0.21404
    z_eq, y_eq = solve_int(5, eq)
    lp_eq, _, dual_eq = solve_lp(5, eq)
    both = bool(y_eq[i5] and y_eq[i6])
    R["tie_break"] = {"s_tied": round(float(eq[i5]), 6), "z_int": z_eq, "lp": lp_eq, "gap": lp_eq - z_eq,
                      "dual": dual_eq, "both_in": both,
                      "list": [VILLAGES[i] for i in np.flatnonzero(y_eq)],
                      "note": ("并列时 LP 可以装「半个第 6 名」，但它值的分和整数装一整个第 6 名一样 ⇒ 间隙仍 0；"
                               "真正的分歧是「谁进名单」：求解器只保同分者之一，规则必须写死同分怎么排")}

    # ---- 1.7 噪声 ×2000：名单翻转率、对偶区间、Δz 区间
    B = 2000
    flips, duals, dzs, list_kept = 0, [], [], 0
    for _ in range(B):
        s2 = score * (1 + rng.normal(0, 0.05, N))
        _, y5n = solve_int(5, s2)
        flips += int(np.any(y5n != y5))
        _, _, d5n = solve_lp(5, s2)
        duals.append(abs(d5n))
        z6, _ = solve_int(6, s2)
        dzs.append(z6 - float(s2 @ y5n))
    duals = np.array(duals); dzs = np.array(dzs)
    share_same = float(np.mean(np.isclose(dzs, duals, atol=1e-9)))
    R["noise"] = {"trials": B, "share_dz_equals_dual": share_same, "flip_rate": flips / B,
                  "dual_median": float(np.median(duals)),
                  "dual_p05": float(np.quantile(duals, 0.05)),
                  "dual_p95": float(np.quantile(duals, 0.95)),
                  "dz_mean": float(dzs.mean()), "dz_p05": float(np.quantile(dzs, 0.05)),
                  "dz_p95": float(np.quantile(dzs, 0.95))}

    R["elapsed_s"] = round(time.time() - t0, 2)

    # ================================================================ 2. 打印
    print("=" * 84)
    print(f"Day95 · 8 村选 5，整数最优 {z5:.4f}：{R['base']['chosen']}")
    print(f"分数顺序：{' > '.join(f'{VILLAGES[i]}{score[i]:.4f}' for i in order)}")
    print("-" * 84)
    print(f"{'K':>2} {'整数':>9} {'LP=分数':>9} {'间隙':>7} {'对偶λ':>9} {'s_(K+1)':>9}  名单")
    for st in sweep:
        s_next = s_desc[st["K"]] if st["K"] <= N - 1 else 0.0
        print(f"{st['K']:>2} {st['int']:>9.4f} {st['lp']:>9.4f} {st['gap']:>7.4f} "
              f"{abs(st['dual']):>9.4f} {s_next:>9.4f}  {'/'.join(st['chosen'])}")
    print("-" * 84)
    print("Δz（K→K+1）：", np.round([t["dz_up"] for t in ticks], 4).tolist())
    print("对偶λ（b→K+ε）：", np.round([t["dual_at_k"] for t in ticks], 4).tolist(),
          " ⇒ 前 5 格对上，最后一格（K=7→8）对偶给的是第 8 名的分，Δz 也是它")
    print(f"间隙全 0？{R['gap_all_zero']}（分数互不相等 ⇒ 分数背包每次恰好装满整数）")
    print(f"反向自检：b=4.001 的对偶 {back[3]['dual']:.4f} = s_(5) {s_desc[4]:.4f}；"
          f"它是「第 5 名高岭的价」，对应跨回 K=5 的 Δz {back[3]['true_step_up']:.4f}")
    print("-" * 84)
    m = R["marginal"]
    print(f"第 6 名 {m['v6']} 与第 5 名 {m['v5']} 差 {m['gap']:.6f}；补 {m['need']:.6f} ⇒ 进名单 {m['v6_in']}，"
          f"总分 {z5:.4f}→{m['z_after_6th']:.4f}（{m['dz_6th']:+.4f}）")
    print(f"同一笔分给第 5 名：{z5:.4f}→{m['z_after_5th']:.4f}（{m['dz_5th']:+.4f}）"
          f"  ⇒ 同一个数，换个人加，值 0 或 0.0178")
    tb = R["tie_break"]
    print(f"构造并列（联星 = 高岭 = {tb['s_tied']:.6f}）：整数 {tb['z_int']:.4f}、LP {tb['lp']:.4f}、"
          f"间隙 {tb['gap']:.4f}；两人同时在名单？{tb['both_in']}，名单={'/'.join(tb['list'])}"
          f" ⇒ 间隙仍 0，分歧在「谁进」")
    print(f"边界：下界有效 {R['bounds']['lb_valid']}、上界有效 {R['bounds']['ub_valid']}、"
          f"上界贴死 {R['bounds']['ub_tight']}（间隙 0 ≠ 价目表是直线）")
    nz = R["noise"]
    print(f"噪声 {B} 次：名单翻转 {nz['flip_rate']*100:.1f}%；"
          f"对偶 {nz['dual_median']:.4f} [{nz['dual_p05']:.4f}, {nz['dual_p95']:.4f}]；"
          f"Δz(5→6) 均值 {nz['dz_mean']:.4f} [{nz['dz_p05']:.4f}, {nz['dz_p95']:.4f}]；"
          f"Δz 恰等于 λ 的占比 {nz['share_dz_equals_dual']*100:.1f}%")
    print("=" * 84)

    with open(HERE / "day95_result.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)

    # ================================================================ 3. 画图
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    ax = axes[0, 0]
    cols = ["#54A24B" if y5[i] else "#BFBFBF" for i in range(N)]
    ax.bar(VILLAGES, score, color=cols)
    ax.axhline(s_desc[4], color="#E45756", ls="--", lw=1.2, label=f"第 5 名门槛 {s_desc[4]:.4f}")
    ax.set_title("10 问 #3 · 8 村贴近度（绿 = 入选）")
    ax.set_ylim(s_desc.min() * 0.9, s_desc.max() * 1.04)
    ax.legend(fontsize=9)
    ax.annotate("并列构造点：联星补到 0.2140", xy=(1, 0.2140), xytext=(2.2, 0.26),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.tick_params(axis="x", rotation=30)

    ax = axes[0, 1]
    ks = [st["K"] for st in sweep]
    ax.plot(ks, [st["int"] for st in sweep], "o-", color="#54A24B", lw=1.8, label="整数 z*(K)")
    ax.plot(ks, [st["lp"] for st in sweep], "s--", color="#B279A2", lw=1.2, label="LP / 分数背包")
    ax.set_xlabel("名额 K"); ax.set_ylabel("总贴近度")
    ax.set_title("间隙全 0：上界贴死，看起来像 LP")
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    bb = [r["b"] for r in rows]
    ax.plot(bb, [r["frac"] for r in rows], "-", color="#B279A2", lw=1.5, label="LP 值（正比于分数）")
    ax.step(range(1, N + 1), [st["int"] for st in sweep], where="mid", color="#54A24B",
            lw=1.6, label="整数 z*(K)（阶梯）")
    ax.plot([st["K"] for st in sweep], [st["int"] for st in sweep], "o", ms=4, color="#54A24B")
    ax.set_xlabel("名额 b（连续预算）")
    ax.set_title("同一个数：b 是实数时是直线，b 取整数时是台阶")
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    kk = [t["k"] for t in ticks]
    w = 0.38
    ax.bar(np.array(kk) - w / 2, [t["dz_up"] for t in ticks], width=w, color="#54A24B", label="Δz（真台阶）")
    ax.bar(np.array(kk) + w / 2, [t["dual_at_k"] for t in ticks], width=w, color="#E45756",
           label="对偶λ（b=K→K+ε）")
    ax.set_xlabel("K → K+1"); ax.set_ylabel("Δz / 对偶")
    ax.set_title("λ 只对「这一步」负责：它说的是下一位的价，不是整张价目表")
    ax.legend(fontsize=9)
    ax.set_xticks(kk)

    plt.tight_layout()
    plt.savefig(HERE / "day95_dual.png", dpi=130)
    plt.close()
    print("图已保存 day95_dual.png")


if __name__ == "__main__":
    main()
