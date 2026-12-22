"""
subject : mathematical-modeling
level   : L10 模型检验（独立裁判 · 不复用主脚本的任何函数与常量）
anchor  : Learning_Roadmap · L10 模型检验
goal    : 对 day113_rcpsp_res_capacity.py 的三条结论做**独立复算**：
          ① CPM = 37 —— 自己写最长路（与主脚本的写法不同）
          ② 资源负荷下界 = 19 —— 自己算 Σp·r / cap 向上取整
          ③ 「SGS 最好 40 是否等于最优」→ 换一个**求解器**（OR-Tools CP-SAT 的
             cumulative 约束）重算最优 makespan = 40。
             ⚠ 这是本讲「裁判独立」的关键：主脚本用**时间索引 MILP（HiGHS）**，
             这里用 **CP-SAT 的 interval + cumulative（另一种模型）**，
             **不看主脚本 const、不 import 主脚本任何代码**，只重抄数据。

          运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
                "Mathematical_Modeling/08 - Python/daily/2026-12-23/day113_check.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ortools.sat.python import cp_model

# ── 数据重抄（不 import 主脚本） ────────────────────────────────────────────
DUR = np.array([4, 6, 3, 5, 4, 3, 7, 5, 6, 3, 4, 2], dtype=int)
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8], [9], [10]]
REQ = np.array([[1, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 1], [2, 0, 2, 1],
                [2, 0, 0, 2], [1, 1, 1, 1], [3, 0, 0, 0], [2, 0, 1, 2],
                [2, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=int)
CAP = np.array([5, 2, 2, 2], dtype=int)
N = 12
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


# ── ① CPM：最长路（按拓扑序做一次松弛） ────────────────────────────────────
def cpm_own() -> int:
    done = [False] * N
    ef = [0] * N
    for _ in range(N):
        for i in range(N):
            if not done[i] and all(done[p] for p in PRED[i]):
                es_i = max([ef[p] for p in PRED[i]], default=0)
                ef[i] = es_i + int(DUR[i])
                done[i] = True
                break
    return int(max(ef))


# ── ② 资源负荷下界 ─────────────────────────────────────────────────────────
def load_lb_own() -> tuple[int, list[int]]:
    tot = (DUR[:, None] * REQ).sum(axis=0)
    return int(np.ceil(tot / CAP).max()), [int(v) for v in tot]


# ── ③ CP-SAT 独立求解（interval + cumulative，与 HiGHS 的时间索引 MILP 不同） ─
def cpsat_opt(H: int = 60, tl: float = 30.0) -> int | None:
    """CP-SAT：s_i ∈ [0,H]，先后约束，4 个 cumulative 资源约束，目标 min(max(s_i+d_i))。

    ⚠ 与主脚本 HiGHS 的模型**不同**：HiGHS 用「时间索引 z[i,t]」的二部结构，
      CP-SAT 用「可选的区间 + AddCumulative」（调度学界的标准写法）。
      两条路线都到 40 ⇒ 40 不是某一个求解器的产物。
    """
    m = cp_model.CpModel()
    s = [m.NewIntVar(0, H, f"s{i}") for i in range(N)]
    mk = m.NewIntVar(0, H, "mk")
    for i in range(N):
        for p in PRED[i]:
            m.Add(s[i] >= s[p] + int(DUR[p]))
        m.Add(s[i] + int(DUR[i]) <= mk)
    for r in range(4):
        ivs = []
        for i in range(N):
            # 必选区间：NewIntervalVar(start, size, end, name)
            ivs.append(m.NewIntervalVar(s[i], int(DUR[i]), s[i] + int(DUR[i]), f"iv{i}_{r}"))
        m.AddCumulative(ivs, [int(REQ[i][r]) for i in range(N)], int(CAP[r]))
    m.Minimize(mk)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = tl
    st = solver.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return int(solver.ObjectiveValue())
    return None


# ── ④ 主对账 ────────────────────────────────────────────────────────────────
def main():
    cpm = cpm_own()
    check("CPM 独立算 = 37", cpm == 37, f"(得到 {cpm})")

    lb, tot = load_lb_own()
    check("资源负荷下界 = 19", lb == 19, f"(总负荷 {tot} → lb {lb})")
    check("负荷下界 ≤ CPM", lb <= cpm)

    opt = cpsat_opt()
    check("CP-SAT 最优 = 40（与 HiGHS 时间索引 MILP 一致）", opt == 40, f"(得到 {opt})")

    # 与主脚本 json 对账（只读 json，不看主脚本代码）
    p = Path(__file__).resolve().parent / "day113_result.json"
    try:
        js = json.loads(p.read_text(encoding="utf-8"))
        check("json cpm.makespan = 37", abs(js["cpm"]["makespan"] - 37) < 1e-9)
        check("json milp.makespan = 40", abs(js["milp"]["makespan"] - 40) < 1e-9)
        check("json 随机SGS 最好 = 40", abs(js["random_sgs"]["best"] - 40) < 1e-9)
        check("json 规则最好 = 40", abs(min(v["makespan"] for v in js["rules"].values()) - 40) < 1e-9)
        check("json 规则最差 = 43", abs(max(v["makespan"] for v in js["rules"].values()) - 43) < 1e-9)
        check("json bottleneck = 技工班", js["bottleneck"] == "技工班")
        check("json 松弛回 CPM（=37）",
              abs(js["relax_cpm"]["makespan"] - js["relax_cpm"]["cpm"]) < 1e-9)
    except Exception as e:  # noqa: BLE001
        check("读 json 对账", False, str(e))

    print()
    if FAILS:
        print(f"[FAIL] {len(FAILS)} 条：{FAILS}")
        raise SystemExit(1)
    print("[PASS] 全部通过")


if __name__ == "__main__":
    main()
