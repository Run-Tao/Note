"""
subject : mathematical-modeling
level   : L4 优化模型（多模式资源受限项目调度 MM-RCPSP / 0-1 整数规划）
          + L5 算法（模式选择 + 时间索引 CP-SAT 联合决策 / 单模式端点对照）
          + L10 模型检验（CPM 下界 · 工期-成本阶梯 · 边际价 · 独立裁判）
anchor  : Learning_Roadmap · L6 优化模型（整数规划 / 排程） → L10 模型检验
goal    : 承接 Day113（RCPSP）自留的「下一步」第一条：**多模式 RCPSP（MM-RCPSP）**。
          Day113 每项任务只有一种做法（工期 + 资源固定），答案是 40 天。
          本讲把「做法也是一种选择」装进模型：每项任务三档（慢 / 中 / 快），
          **快档 = 少工期、少人工多机械、多花钱**。问题从「怎么排」变成
          「**怎么排 + 用哪档**」。

          场景：云溪县红旗渠 2027 年农渠以工代赈 10 项任务，四类共享资源
          （技工班 5 / 挖掘机 2 / 拌合站 2 / 模板 2）。县水利站三句话：
            ① 「照最慢那档排要 63 天。多花钱能压到几天？」
            ② 「全都用快档不是最快吗？」（是，35 天；但 22,200 元）
            ③ 「我只有 15,000 元，工期能压到几天？」

          本讲要落的四条真结论（全部来自本脚本实跑，数值见 day114_result.json）：
          ① **只追工期 = 全快档**：联合 MILP（目标 min T）给出 **35 天 / 22,200 元**，
             且十项**全是快档** ⇒ 「只追工期」这件事退化成「每项都选最快」，
             **不是**一个有意思的权衡 —— 权衡必须由**成本进目标**来做；
          ② **「慢档不可行」是个陷阱**：`H=60` 时慢档报 INFEASIBLE，**只是时间轴不够宽**；
             真实最优慢档 **63 天**（H=90）⇒ 「不可行」先怀疑时间轴（Day113 已踩过一次）；
          ③ **工期-成本阶梯**：把 T 从 35 逐格放到 63，最少成本 22,200 → 11,200
             （**多 28 天省 11,000 元**）；边际价 **750 → 300 元/天** 一路递减
             ⇒ **「早一天多少钱」不是常数**，而且**不单调**（55→57 只省 150，57→59 又跳到 400）
             —— 离散组合让这条曲线有台阶；
          ④ **同一天工时、卖价差 3 倍**：慢→中 300~600 元/天、慢→快 400~650 元/天
             （A 测量放线 300 / H 渠道衬砌 600）⇒ 「该让谁赶工」的答案是**先买便宜的**。

          运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
                "Mathematical_Modeling/08 - Python/daily/2026-12-23/day114_mmrcpsp.py"
          产物：day114_mmrcpsp.png · day114_result.json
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
from ortools.sat.python import cp_model as cp

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
SEED = 20261223

NAMES = ["A 测量放线", "B 基坑开挖", "C 垫层", "D 钢筋", "E 模板",
         "F 混凝土", "G 砌石护坡", "H 渠道衬砌", "I 回填", "J 验收"]
N = len(NAMES)
PRED = {0: [], 1: [0], 2: [1], 3: [1], 4: [3], 5: [2, 4], 6: [2], 7: [5, 6], 8: [7], 9: [8]}
K = 4
RES = ["技工班", "挖掘机", "拌合站", "模板"]
CAP = [5, 2, 2, 2]
M = 3
MNAME = ["慢", "中", "快"]

# 每任务三档：[工期, 技工, 挖机, 拌合站, 模板, 成本(元)]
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
H = 90   # 时间轴上限（⚠ 一次给宽：慢档 63 天，H=60 时 CP-SAT 会错报 INFEASIBLE）
T_FINE_STEP = 2


def cpm(durs, pred=PRED) -> float:
    es = [0.0] * N
    for i in range(N):
        es[i] = max([es[p] + durs[p] for p in pred[i]], default=0.0)
    return max(es[i] + durs[i] for i in range(N))


def solve_mmrcpsp(cap=CAP, force=None, ub_T=None, minimize="T", md=None,
                  Hh=H, tl=60, workers=4, seed=SEED) -> dict:
    """时间索引 CP-SAT：u[i,t,m] = 任务 i 以模式 m 在 t 开工。

    minimize="T"    → 目标 1000·T + 成本（先保工期，再省钱）
    minimize="cost" → 目标 1000·成本 + T（给定 T 上限时求最少成本）
    """
    md = MODES if md is None else md
    m = cp.CpModel()
    S = Hh + 1
    u: dict = {}
    for i in range(N):
        for mm in range(M):
            if force is not None and force[i] != mm:
                continue
            if any(md[i][mm][1 + k] > cap[k] for k in range(K)):
                continue
            for t in range(S - md[i][mm][0]):
                u[(i, t, mm)] = m.NewBoolVar("")
    for i in range(N):
        cand = [v for (ii, tt, mm), v in u.items() if ii == i]
        if not cand:
            return {"status": "INFEASIBLE", "T": None, "cost": None,
                    "chosen": None, "starts": None}
        m.AddExactlyOne(cand)
    T = m.NewIntVar(0, Hh, "T")
    for i in range(N):
        si = sum(tt * v for (ii, tt, mm), v in u.items() if ii == i)
        di = sum(md[i][mm][0] * v for (ii, tt, mm), v in u.items() if ii == i)
        m.Add(T >= si + di)
        for p in PRED[i]:
            sp = sum(tt * v for (ii, tt, mm), v in u.items() if ii == p)
            dp = sum(md[p][mm][0] * v for (ii, tt, mm), v in u.items() if ii == p)
            m.Add(si >= sp + dp)
    for k in range(K):
        # ⚠ size = **工期**（区间长度），demand = 该模式对资源 k 的需求 —— 两者别写反
        terms, dem = [], []
        for (it_i, it_t, it_mm), v in u.items():
            need = md[it_i][it_mm][1 + k]
            if need > 0:
                terms.append(m.NewOptionalFixedSizeIntervalVar(
                    it_t, md[it_i][it_mm][0], v, ""))
                dem.append(need)
        if terms:
            m.AddCumulative(terms, dem, cap[k])
    cost = sum(md[i][mm][5] * v for (i, t, mm), v in u.items())
    if ub_T is not None:
        m.Add(T <= ub_T)
    m.Minimize(T * 1000 + cost if minimize == "T" else cost * 1000 + T)
    s = cp.CpSolver()
    s.parameters.max_time_in_seconds = tl
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed
    st = s.Solve(m)
    if st not in (cp.OPTIMAL, cp.FEASIBLE):
        return {"status": s.StatusName(st), "T": None, "cost": None,
                "chosen": None, "starts": None}
    ch, stt = [None] * N, [None] * N
    for (ii, t, mm), v in u.items():
        if s.Value(v) == 1:
            ch[ii] = mm
            stt[ii] = t
    return {"status": s.StatusName(st), "T": int(s.Value(T)), "cost": int(s.Value(cost)),
            "chosen": ch, "starts": stt, "optimal": st == cp.OPTIMAL}


def resource_profile(starts, chosen, md=None) -> np.ndarray:
    md = MODES if md is None else md
    Hh = max(s + md[i][chosen[i]][0] for i, s in enumerate(starts))
    prof = np.zeros((K, Hh))
    for i, s in enumerate(starts):
        d, mm = md[i][chosen[i]][0], chosen[i]
        for k in range(K):
            prof[k, s:s + d] += md[i][mm][1 + k]
    return prof


def check_feasible(starts, chosen, md=None, cap=CAP) -> dict:
    """独立可行性检查：先后关系 + 资源峰值（不信任求解器）。"""
    md = MODES if md is None else md
    prof = resource_profile(starts, chosen, md)
    ok_res = all(prof[k].max() <= cap[k] for k in range(K))
    ok_prec = True
    for i in range(N):
        si = starts[i]
        for p in PRED[i]:
            if si < starts[p] + md[p][chosen[p]][0]:
                ok_prec = False
    return {"ok": bool(ok_res and ok_prec), "peak": [int(prof[k].max()) for k in range(K)],
            "ok_prec": ok_prec}


def mode_combo_lb(combo, cap=CAP) -> int:
    """给定模式组合的资源负荷下界（总量 / 容量），与 CPM 取大。"""
    d = [MODES[i][combo[i]][0] for i in range(N)]
    lb = 0
    for k in range(K):
        s = sum(MODES[i][combo[i]][1 + k] * d[i] for i in range(N))
        lb = max(lb, -(-s // cap[k]))
    return max(int(lb), int(cpm(d)))


def main() -> dict:
    t0 = time.time()
    out: dict = {"seed": SEED, "names": NAMES, "cap": CAP, "res": RES, "H": H,
                 "modes": MODES, "mname": MNAME,
                 "pred": {str(k): v for k, v in PRED.items()}}

    # ---- 0) 三个单模式端点的 CPM（资源无限，只看工期网络）
    out["cpm_single"] = {MNAME[m]: int(cpm([MODES[i][m][0] for i in range(N)]))
                         for m in range(M)}

    # ---- 1) 单模式最优（每档各自排：一次只允许一种做法）
    single = {}
    for m in range(M):
        r = solve_mmrcpsp(force=[m] * N)
        chk = check_feasible(r["starts"], r["chosen"]) if r["T"] is not None else None
        single[MNAME[m]] = {"T": r["T"], "cost": r["cost"], "status": r["status"],
                            "starts": r["starts"], "check": chk}
    out["single"] = single

    # ---- 2) 联合最优（模式 + 排程 一起选；目标先保工期）
    joint = solve_mmrcpsp()
    out["joint"] = {k: joint[k] for k in ("T", "cost", "chosen", "starts", "status")}
    out["joint_check"] = check_feasible(joint["starts"], joint["chosen"])
    out["joint_modes_text"] = [f"{NAMES[i]}={MNAME[joint['chosen'][i]]}" for i in range(N)]
    out["joint_peak"] = out["joint_check"]["peak"]
    out["joint_bottleneck"] = RES[int(np.argmax(np.array(out["joint_peak"]) / np.array(CAP)))]

    # ---- 3) 工期-成本阶梯：T 上限从「联合最优」逐格放到「全慢档」
    ladder = []
    Tmin, Tmax = joint["T"], single["慢"]["T"]
    for T in sorted(set(list(range(Tmin, Tmax + 1, T_FINE_STEP)) + [Tmin, Tmax])):
        r = solve_mmrcpsp(ub_T=T, minimize="cost", tl=45)
        ladder.append({"T": T, "cost": r["cost"], "modes": r["chosen"],
                       "status": r["status"]})
    out["ladder"] = ladder
    marg = []
    for a, b in zip(ladder[:-1], ladder[1:]):
        marg.append({"from": a["T"], "to": b["T"], "dT": b["T"] - a["T"],
                     "dcost": a["cost"] - b["cost"],
                     "per_day": round((a["cost"] - b["cost"]) / (b["T"] - a["T"]), 1)})
    out["ladder_marginal"] = marg
    out["ladder_span"] = {"days": Tmax - Tmin, "cost": ladder[0]["cost"] - ladder[-1]["cost"]}

    # ---- 4) 「我只有 B 元」的反问题：给定预算 → 最短工期
    #        用阶梯读：找「成本 ≤ B」的最低 T 点
    budget_probe = {}
    for B in (12000, 14000, 15000, 18000, 20000):
        ok = [x for x in ladder if x["cost"] is not None and x["cost"] <= B]
        budget_probe[str(B)] = min((x["T"] for x in ok), default=None)
    out["budget_probe"] = budget_probe

    # ---- 5) 边际单价表：每任务 慢→中 / 慢→快 的「一天多少钱」
    unit = []
    for i in range(N):
        d0, c0 = MODES[i][0][0], MODES[i][0][5]
        for m in (1, 2):
            dt, dc = d0 - MODES[i][m][0], MODES[i][m][5] - c0
            unit.append({"task": NAMES[i], "tomode": MNAME[m], "days": dt,
                         "extra": dc, "per_day": round(dc / dt, 1)})
    out["unit_price"] = unit
    per: dict = {}
    for u_ in unit:
        per.setdefault(u_["tomode"], []).append(u_["per_day"])
    out["unit_price_range"] = {k: [min(v), max(v)] for k, v in per.items()}

    # ---- 6) 敏感性：**H（时间轴）** → 慢档从 INFEASIBLE 变 63
    h_test = {}
    for Hh in (60, 70, 90):
        r = solve_mmrcpsp(force=[0] * N, Hh=Hh, tl=60)
        h_test[str(Hh)] = {"status": r["status"], "T": r["T"]}
    out["H_sensitivity"] = h_test

    # ---- 7) 裁判用下界：全快档 T 的 CPM / 资源负荷下界
    out["lb_allfast"] = {
        "cpm": int(cpm([MODES[i][2][0] for i in range(N)])),
        "resource": int(max(-(-sum(MODES[i][2][1 + k] * MODES[i][2][0]
                                   for i in range(N)) // CAP[k]) for k in range(K))),
    }
    out["lb_joint_combo"] = int(mode_combo_lb(joint["chosen"]))
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def make_figure(out: dict, path: Path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9))

    # (a) 单模式三端点 vs 联合
    a = ax[0][0]
    labs = ["全慢档", "全中档", "全快档", "联合最优"]
    vals = [out["single"]["慢"]["T"], out["single"]["中"]["T"],
            out["single"]["快"]["T"], out["joint"]["T"]]
    a.bar(labs, vals, color=["#7f8c8d", "#2980b9", "#c0392b", "#27ae60"])
    for i, v in enumerate(vals):
        a.text(i, v + 0.8, str(v), ha="center", fontsize=12)
    a.set_ylim(20, 72)
    a.set_ylabel("总工期（天）")
    a.set_title("(a) 联合最优 35 = 全快档：只追工期，答案就是每项都用快的")

    # (b) 工期-成本阶梯
    b = ax[0][1]
    T = [d["T"] for d in out["ladder"] if d["cost"] is not None]
    C = [d["cost"] for d in out["ladder"] if d["cost"] is not None]
    b.plot(T, C, "-o", color="#8e44ad", lw=1.8, ms=3.5)
    b.annotate(f"{C[0]:,}  (35 天)", (T[0], C[0]), textcoords="offset points",
               xytext=(6, 6), fontsize=9)
    b.annotate(f"{C[-1]:,}  (63 天)", (T[-1], C[-1]), textcoords="offset points",
               xytext=(-70, 8), fontsize=9)
    b.set_xlabel("工期 T（天）")
    b.set_ylabel("最少成本（元）")
    b.set_title("(b) 工期-成本阶梯：多 28 天省 11,000 元，边际越走越平")

    # (c) 每任务单价
    c = ax[1][0]
    xs = np.arange(N)
    mid = [out["unit_price"][2 * i]["per_day"] for i in range(N)]
    fast = [out["unit_price"][2 * i + 1]["per_day"] for i in range(N)]
    c.bar(xs - 0.2, mid, width=0.4, label="慢→中", color="#2980b9")
    c.bar(xs + 0.2, fast, width=0.4, label="慢→快", color="#c0392b")
    c.set_xticks(xs)
    c.set_xticklabels([n.split()[0] for n in out["names"]])
    c.set_ylabel("元 / 天（赶工多花的钱）")
    c.set_title("(c) 同一天工时卖价差 3 倍：先买便宜的")
    c.legend(fontsize=9)

    # (d) 联合最优解的资源剖面
    d = ax[1][1]
    prof = resource_profile(out["joint"]["starts"], out["joint"]["chosen"])
    for k in range(K):
        d.step(np.arange(prof.shape[1]), prof[k], where="post", lw=1.6, label=RES[k])
        d.axhline(CAP[k], ls=":", lw=0.9, color=d.lines[-1].get_color())
    d.set_xlabel("天")
    d.set_ylabel("同时占用")
    d.set_title("(d) 联合最优解的资源剖面（虚线=上限）")
    d.legend(fontsize=8)

    fig.suptitle("Day114 · 多模式 RCPSP：快档少工期多花钱，选哪档要跟排程一起选", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    out = main()
    with open(HERE / "day114_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    make_figure(out, HERE / "day114_mmrcpsp.png")
    print(json.dumps({k: out[k] for k in
                      ("cpm_single", "single", "joint", "joint_check",
                       "joint_modes_text", "joint_peak", "joint_bottleneck",
                       "ladder_span", "budget_probe", "unit_price_range",
                       "H_sensitivity", "lb_allfast", "lb_joint_combo",
                       "elapsed_s")}, ensure_ascii=False, indent=1))
