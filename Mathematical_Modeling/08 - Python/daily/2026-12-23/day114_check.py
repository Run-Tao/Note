"""
subject : mathematical-modeling
level   : L10 模型检验（独立裁判）
anchor  : Day114 · MM-RCPSP
goal    : 用**另一条路线**复核主脚本的结果（常量重抄、不复用主脚本任何函数）。

          裁判做的事（不调 CP-SAT）：
            ① 手算 CPM（三个单档的 最长路）
            ② 手算 资源负荷下界（Σ d·r / cap，取 ceil）
            ③ 逐条验主脚本给的最优解：先后关系 + 资源峰值（自己重算）
            ④ 验阶梯的两个端点（35 天 22,200 / 63 天 11,200）
            ⑤ 验 H 敏感性（H=60 报不可行、H=70/90 得 63）
          输出 PASS/FAIL 与条数，退出码 0 表示全过。

          运行：cd /home/ubuntu/Note && ./.venv/bin/python \
                "Mathematical_Modeling/08 - Python/daily/2026-12-23/day114_check.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------ 常量重抄（不信主脚本）
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
PRED = {0: [], 1: [0], 2: [1], 3: [1], 4: [3], 5: [2, 4], 6: [2], 7: [5, 6], 8: [7], 9: [8]}
CAP = [5, 2, 2, 2]
MODES = [
    [[5, 2, 0, 0, 0, 400], [4, 2, 0, 0, 0, 700], [3, 2, 1, 0, 0, 1200]],
    [[9, 3, 1, 0, 0, 1500], [8, 3, 1, 0, 0, 2000], [6, 2, 2, 0, 0, 2900]],
    [[5, 2, 0, 1, 1, 900], [4, 2, 0, 1, 1, 1200], [3, 2, 0, 1, 1, 1800]],
    [[7, 3, 0, 2, 1, 1500], [6, 3, 0, 2, 1, 2000], [5, 2, 0, 2, 1, 2800]],
    [[6, 3, 0, 0, 2, 1100], [5, 3, 0, 0, 2, 1600], [4, 2, 0, 0, 2, 2300]],
    [[5, 3, 1, 1, 1, 1300], [4, 3, 1, 1, 1, 1900], [3, 2, 1, 1, 1, 2600]],
    [[9, 4, 0, 0, 0, 1400], [8, 4, 0, 0, 0, 2000], [7, 3, 0, 0, 0, 2700]],
    [[7, 3, 0, 1, 2, 1600], [6, 3, 0, 1, 2, 2100], [5, 2, 0, 1, 2, 2800]],
    [[6, 3, 1, 0, 0, 1000], [5, 3, 1, 0, 0, 1400], [4, 2, 1, 0, 0, 1800]],
    [[4, 2, 0, 0, 0, 500], [3, 2, 0, 0, 0, 900], [2, 1, 0, 0, 0, 1300]],
]

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {('· ' + detail) if detail else ''}")


def cpm(d):
    es = [0] * 10
    for i in range(10):
        es[i] = max([es[p] + d[p] for p in PRED[i]], default=0)
    return max(es[i] + d[i] for i in range(10))


def load_lb(d, combo):
    best = 0
    for k in range(4):
        s = sum(MODES[i][combo[i]][1 + k] * d[i] for i in range(10))
        best = max(best, -(-s // CAP[k]))
    return best


def verify(starts, chosen, label):
    ok = True
    for i in range(10):
        for p in PRED[i]:
            if starts[i] < starts[p] + MODES[p][chosen[p]][0]:
                ok = False
    peak = [0] * 4
    Hh = max(starts[i] + MODES[i][chosen[i]][0] for i in range(10))
    for t in range(Hh):
        for k in range(4):
            v = sum(MODES[i][chosen[i]][1 + k] for i in range(10)
                    if starts[i] <= t < starts[i] + MODES[i][chosen[i]][0])
            peak[k] = max(peak[k], v)
    ok_res = all(peak[k] <= CAP[k] for k in range(4))
    check(f"{label} 先后关系", ok, "逐条 pred → start_i ≥ start_p+d_p")
    check(f"{label} 资源峰值", ok_res, f"peak={peak} cap={CAP}")
    return peak


def main() -> None:
    data = json.loads((HERE / "day114_result.json").read_text(encoding="utf-8"))

    # ① CPM 三个单档
    for m, name in ((0, "慢"), (1, "中"), (2, "快")):
        c = cpm([MODES[i][m][0] for i in range(10)])
        check(f"CPM({name}) = {c}", data["cpm_single"][name] == c,
              f"主脚本 {data['cpm_single'][name]} / 裁判 {c}")

    # ② 资源负荷下界
    for m, name in ((0, "慢"), (1, "中"), (2, "快")):
        lb = max(load_lb([MODES[i][m][0] for i in range(10)], [m] * 10), 0)
        c = cpm([MODES[i][m][0] for i in range(10)])
        d = min(max(lb, c), 10 ** 9)
        got = data["single"][name]["T"]
        check(f"单档 {name} T={got} ≥ 下界 {d}", got >= d,
              f"CPM {c} / 负荷下界 {lb}")

    # ③ 逐条验主脚本的最优解
    j = data["joint"]
    peak = verify(j["starts"], j["chosen"], "联合最优")
    check("联合最优 T 与资源剖面一致",
          max(j["starts"][i] + MODES[i][j["chosen"][i]][0] for i in range(10)) == j["T"],
          f"复算 T={max(j['starts'][i] + MODES[i][j['chosen'][i]][0] for i in range(10))}")
    check("联合最优 全快档", all(c == 2 for c in j["chosen"]), str(j["chosen"]))
    check("联合最优 成本=全快档成本",
          j["cost"] == sum(MODES[i][2][5] for i in range(10)),
          f"{j['cost']} vs {sum(MODES[i][2][5] for i in range(10))}")

    # ④ 单档解的可信度：慢/中/快的 T ≥ CPM
    for name in ("慢", "中", "快"):
        check(f"单档 {name} T ≥ CPM", data["single"][name]["T"] >= data["cpm_single"][name],
              f"{data['single'][name]['T']} ≥ {data['cpm_single'][name]}")

    # ⑤ 阶梯端点
    lad = {x["T"]: x["cost"] for x in data["ladder"]}
    check("阶梯起点 35 天 22,200", lad.get(35) == 22200, str(lad.get(35)))
    check("阶梯终点 63 天 11,200", lad.get(63) == 11200, str(lad.get(63)))
    check("阶梯单调（T↑ ⇒ cost 不增）",
          all(lad.get(t, -1) >= lad.get(t + 2, 10 ** 9) for t in lad if (t + 2) in lad),
          "逐格检查")
    check("阶梯跨度 28 天 / 11,000 元",
          data["ladder_span"] == {"days": 28, "cost": 11000},
          str(data["ladder_span"]))

    # ⑥ H 敏感性
    hs = data["H_sensitivity"]
    check("H=60 慢档 INFEASIBLE", hs["60"]["status"] == "INFEASIBLE", str(hs["60"]))
    check("H=70 慢档 63 天", hs["70"].get("T") == 63, str(hs["70"]))
    check("H=90 慢档 63 天", hs["90"].get("T") == 63, str(hs["90"]))

    # ⑦ 预算反查
    check("预算 15000 → 51 天", data["budget_probe"]["15000"] == 51,
          str(data["budget_probe"]["15000"]))

    npass = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== {npass}/{len(results)} PASS ===")
    if npass != len(results):
        raise SystemExit(1)




# ------------------------------------------------------------ 换求解器：HiGHS 独立复核
def highs_min_T(combo, cap=None, Hh=45, tl=120):
    """用 scipy 的 HiGHS 建**同一件事的时间索引 MILP**（不走 CP-SAT、不调主脚本）。

    变量 x[i,t] ∈{0,1}（i 在 t 开工，模式已固定为 combo[i]），T ≥ 0
    约束：每任务开工一次 / 紧前 / 每时刻每资源 / T ≥ s_i + d_i
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    cap = CAP if cap is None else cap
    S = Hh
    idx = {}
    k = 0
    for i in range(10):
        for t in range(S - MODES[i][combo[i]][0]):
            idx[(i, t)] = k
            k += 1
    nv = k + 1
    iT = k
    rows = []
    for i in range(10):
        rows.append(([(idx[(i, t)], 1.0) for t in range(S) if (i, t) in idx], 1.0, 1.0))
    for i in range(10):
        for p in PRED[i]:
            coef = [(idx[(i, t)], float(t)) for t in range(S) if (i, t) in idx]
            coef += [(idx[(p, t)], -(float(t) + MODES[p][combo[p]][0]))
                     for t in range(S) if (p, t) in idx]
            rows.append((coef, 0.0, float("inf")))
    for t in range(S):
        for kk in range(4):
            coef = []
            for i in range(10):
                d = MODES[i][combo[i]][0]
                r = MODES[i][combo[i]][1 + kk]
                if r > 0:
                    for s in range(max(0, t - d + 1), t + 1):
                        if (i, s) in idx:
                            coef.append((idx[(i, s)], float(r)))
            if coef:
                rows.append((coef, -float("inf"), float(cap[kk])))
    for i in range(10):
        coef = [(iT, 1.0)] + [(idx[(i, t)], -(float(t) + MODES[i][combo[i]][0]))
                              for t in range(S) if (i, t) in idx]
        rows.append((coef, 0.0, float("inf")))
    A = lil_matrix((len(rows), nv))
    lo = np.zeros(len(rows))
    hi = np.zeros(len(rows))
    for r, (c, l_, u_) in enumerate(rows):
        for cc, v in c:
            A[r, cc] = v
        lo[r] = l_
        hi[r] = u_
    c = np.zeros(nv)
    c[iT] = 1.0
    bnd = Bounds(np.zeros(nv), np.r_[np.ones(nv - 1), float(Hh)])
    res = milp(c=c, constraints=LinearConstraint(A.tocsc(), lo, hi),
               integrality=np.ones(nv), bounds=bnd,
               options={"mip_rel_gap": 0.0, "time_limit": tl})
    return None if not res.success else float(round(res.fun))


def cross_check():
    """把 HiGHS 复核的结果追加到 results，然后统一报总数。"""
    data = json.loads((HERE / "day114_result.json").read_text(encoding="utf-8"))
    for name, m in (("快", 2), ("中", 1)):
        got = highs_min_T([m] * 10, Hh=60)
        want = data["single"][name]["T"]
        check(f"HiGHS 复核全{name}档 T={got}", got == float(want),
              f"CP-SAT {want} / HiGHS {got}")
    # 慢档 63 天：HiGHS 的 Hh 也要够宽
    got_slow = highs_min_T([0] * 10, Hh=80, tl=180)
    check(f"HiGHS 复核全慢档 T={got_slow}", got_slow == float(data["single"]["慢"]["T"]),
          f"CP-SAT {data['single']['慢']['T']} / HiGHS {got_slow}")


if __name__ == "__main__":
    main()
    cross_check()
    npass = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== 合计 {npass}/{len(results)} PASS ===")
    if npass != len(results):
        raise SystemExit(1)
