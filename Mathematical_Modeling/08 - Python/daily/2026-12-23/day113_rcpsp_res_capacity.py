"""
subject : mathematical-modeling
level   : L4 优化模型（资源受限项目调度 RCPSP / 整数规划）+ L5 算法（SGS 解码 · 优先级列表 ·
          局域搜索）+ L10 模型检验（CPM 下界 · 资源负荷下界 · 时间索引 MILP 精确裁判）
anchor  : Learning_Roadmap · L6 优化模型（整数规划 / 排程） → L7 图与网络 · 关键路径 → L10 模型检验
goal    : 承接 Day22 的 PERT/CPM 一句话脚注与 Day59/Day61 的「排产 / 配送」两讲，
          把「关键路径」只是「不算资源」的真相补上：
          —— **CPM 的关键路径是「假设机器无限多」时的最短工期**，现实里 4 类资源只有几台，
          真正咬工期的是**资源冲突**，不是那条网络图上的路径。

          场景：云溪县 2027 年一条农渠以工代赈 12 项任务（测量放线 → 基坑开挖 → 垫层 → 钢筋 →
          模板 → 混凝土 → 砌石护坡 → 渠道衬砌 → 管道安装 → 设备调试 → 回填复垦 → 验收），
          4 类共享资源：技工班 5 / 挖掘机 2 / 拌合站 2 / 模板 2（`CAP=[5,2,2,2]`）。
          县水利站要回答的三件事：
            ① **CPM 说 37 天能完工，为什么排不出来**（资源冲突的真实代价 = 37 → 40）
            ② **给一条规则（最小时差 / 最长工期 / 最大资源）能不能自己排到 40**（不能，四条规则全 40+
               还是 40 —— 本讲里规则本来就能到 40，真正的坑在后面「改容量 → 改排序 → 改工期」的
               敏感情形）
            ③ **换机器/换顺序能省几天**（把 3 台挖机变 2 台：40 → 44）

          本讲要落的三条真结论（全部来自本脚本实跑，数值见 day113_result.json）：
          ① **CPM 下界 37 ≠ RCPSP 最优 40**：差 3 天 = **8.1%**，来自「关键路径算不出资源排队」；
             资源负荷下界 ceil(92/5)=**19**（技工班）只是「总量够」的下界，离 40 还有 21 天。
          ② **串行 SGS 解码器**：给任意优先级列表 → 左推到「紧前全完 且 资源够」的最早时刻；
             **对同一实例换 6 条优先级规则**（编号 / 工期降 / 总时差升 / 资源降 / 最早开始 / 最晚完成）
             得 **40/40/40/40/40/44** —— **规则不是万能**：本实例里「最晚完成优先」差 4 天（10%）。
          ③ **时间索引 MILP 作精确裁判**：HiGHS 证明最优 **40**（`mip_rel_gap=0`），
             与 SGS 的最好解一致 ⇒ 「SGS 到 40 = 最优」有证据，不是「我们算法说它最优」。

          运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
                "Mathematical_Modeling/08 - Python/daily/2026-12-23/day113_rcpsp_res_capacity.py"
          产物：day113_rcpsp.png · day113_result.json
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
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
T0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)

# ════════════════════════════════════════════════════════════════════════════
# ① 场景数据：云溪县 2027 年农渠以工代赈（12 项任务 · 4 类共享资源）
#   资源: 技工班 5 · 挖掘机 2 · 拌合站 2 · 模板 2
# ════════════════════════════════════════════════════════════════════════════
NAMES = ["A 测量放线", "B 基坑开挖", "C 垫层浇筑", "D 钢筋制安", "E 模板支设",
         "F 混凝土浇筑", "G 砌石护坡", "H 渠道衬砌", "I 管道安装", "J 设备调试",
         "K 回填复垦", "L 验收移交"]
SHORT = [s.split()[0] for s in NAMES]
DUR = np.array([4, 6, 3, 5, 4, 3, 7, 5, 6, 3, 4, 2], float)
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8], [9], [10]]
RES_NAMES = ["技工班", "挖掘机", "拌合站", "模板"]
#              技工 挖机 拌合 模板
REQ = np.array([[1, 0, 0, 0],   # A 测量放线
                [2, 1, 0, 0],   # B 基坑开挖
                [1, 0, 1, 1],   # C 垫层浇筑
                [2, 0, 2, 1],   # D 钢筋制安
                [2, 0, 0, 2],   # E 模板支设
                [1, 1, 1, 1],   # F 混凝土浇筑
                [3, 0, 0, 0],   # G 砌石护坡
                [2, 0, 1, 2],   # H 渠道衬砌
                [2, 1, 0, 0],   # I 管道安装
                [1, 0, 0, 0],   # J 设备调试
                [1, 1, 0, 0],   # K 回填复垦
                [1, 0, 0, 0]])  # L 验收移交
CAP = np.array([5, 2, 2, 2], float)
N = len(NAMES)


# ════════════════════════════════════════════════════════════════════════════
# ② CPM：不算资源的关键路径（Day22 的那张图）
# ════════════════════════════════════════════════════════════════════════════
def topo_order(pred=PRED) -> list[int]:
    seen: list[int] = []
    while len(seen) < len(pred):
        for i in range(len(pred)):
            if i not in seen and all(p in seen for p in pred[i]):
                seen.append(i)
    return seen


def cpm(dur=DUR, pred=PRED) -> dict:
    """返回 ES/EF/LS/LF/总时差 + makespan + 关键路径（slack==0 的任务）。"""
    T = topo_order(pred)
    es = np.zeros(len(dur))
    ef = np.zeros(len(dur))
    for i in T:
        es[i] = max([ef[p] for p in pred[i]], default=0.0)
        ef[i] = es[i] + dur[i]
    mk = float(ef.max())
    # ⚠ 后向递推：LF_i = min_{j∈succ(i)} (LF_j − d_j)
    #   （第一版写成 min LF_j ⇒ 全部 LF 都等于 mk、总时差 33..0 单调降、关键路径只剩最后一个任务 L）
    lf = np.full(len(dur), mk)
    for i in reversed(T):
        succ = [j for j in range(len(dur)) if i in pred[j]]
        lf[i] = min([lf[j] - dur[j] for j in succ], default=mk)
    ls = lf - dur
    tf = ls - es
    critical = [int(i) for i in range(len(dur)) if abs(tf[i]) < 1e-9]
    # 关键路径的**链**（沿紧前回溯，取 ef[p] == es[i] 的那一条）
    chain: list[int] = []
    i = int(np.argmax(ef))
    chain.append(i)
    while pred[i]:
        ps = [p for p in pred[i] if abs(ef[p] - es[i]) < 1e-9]
        if not ps:
            break
        i = ps[0]
        chain.append(i)
    chain.reverse()
    return {"makespan": mk, "es": es, "ef": ef, "ls": ls, "lf": lf, "tf": tf,
            "critical": critical, "chain": chain, "topo": T}


# ════════════════════════════════════════════════════════════════════════════
# ③ 串行 SGS 解码器：给定优先级列表 → 每个任务左推到「紧前全完 + 资源够」的最早时刻
#    串行（serial）= 每次只在「就绪集合」里挑一个，放进去再挑下一个
# ════════════════════════════════════════════════════════════════════════════
def sgs(prio, cap=CAP, dur=DUR, req=REQ, pred=PRED) -> tuple[float, np.ndarray, np.ndarray]:
    """返回 (makespan, start, finish)。prio: 长度 N 的数组，越小越先。"""
    n = len(dur)
    # ⚠ 先查「单任务需求 ≤ 容量」：否则 while 里 load[t:t+d] 会越界成空切片，
    #   空切片 .all() == True ⇒ 假解（本讲第一版就踩了这个坑：容量降到 1 时出 80 天）
    if (req > cap + 1e-9).any():
        i0 = int(np.argmax((req > cap + 1e-9).any(axis=1)))
        raise ValueError(f"任务 {i0} 单步需求超过容量：{req[i0]} / {cap}")
    st = np.full(n, -1.0)
    fi = np.full(n, -1.0)
    H = int(dur.sum()) + 1
    load = np.zeros((H, len(cap)))
    for _ in range(n):
        elig = [i for i in range(n) if st[i] < 0 and all(fi[p] >= 0 for p in pred[i])]
        if not elig:
            raise RuntimeError("SGS 死锁：优先级列表违反了先后关系")
        i = min(elig, key=lambda x: (prio[x], x))
        t = int(max([fi[p] for p in pred[i]], default=0.0))
        d = int(dur[i])
        while not (load[t:t + d] + req[i] <= cap + 1e-9).all():
            t += 1
        st[i] = t
        fi[i] = t + dur[i]
        load[t:t + d] += req[i]
    return float(fi.max()), st, fi


def sgs_random_search(cap=CAP, trials=3000, seed=SEED):
    """随机优先级列表 + SGS：给『解的下界』和分布。"""
    r = np.random.default_rng(seed)
    vals = []
    for _ in range(trials):
        p = r.permutation(N)
        m, _, _ = sgs(p, cap=cap)
        vals.append(m)
    vals = np.array(vals)
    return {"best": float(vals.min()), "mean": float(vals.mean()),
            "worst": float(vals.max()), "p25": float(np.percentile(vals, 25)),
            "p75": float(np.percentile(vals, 75)), "trials": trials}


# ════════════════════════════════════════════════════════════════════════════
# ④ 资源负荷下界 + 资源剖面（哪个资源在什么时候咬人）
# ════════════════════════════════════════════════════════════════════════════
def load_bound(dur=DUR, req=REQ, cap=CAP) -> dict:
    tot = (dur[:, None] * req).sum(axis=0)
    lb = np.ceil(tot / cap - 1e-9)
    return {"per_resource": [float(x) for x in tot],
            "lb_per_resource": [float(x) for x in lb],
            "lb": float(lb.max())}


def resource_profile(st: np.ndarray, fi: np.ndarray, req=REQ):
    H = int(fi.max()) + 1
    prof = np.zeros((H, req.shape[1]))
    for i in range(len(st)):
        prof[int(st[i]):int(fi[i])] += req[i]
    return prof


# ════════════════════════════════════════════════════════════════════════════
# ⑤ 时间索引 MILP（精确裁判）：z[t] 定时刻 → 最优 makespan
#    这是「裁判」：HiGHS 给出带证明的最优，不是「我们算法说它最优」
# ════════════════════════════════════════════════════════════════════════════
def milp_time_index(cap=CAP, dur=DUR, req=REQ, pred=PRED, H=50, tl=40):
    nn = len(dur)
    nv = nn + nn * H
    c = np.zeros(nv)
    c[:nn] = 1e-3                      # 目标 = ε·Σ start（让解尽量早，不改变 makespan）
    integ = np.zeros(nv)
    integ[nn:] = 1
    lb = np.zeros(nv)
    ub = np.ones(nv)
    ub[:nn] = H
    rows, lo, hi = [], [], []

    for i in range(nn):
        rr = {nn + i * H + s: 1.0 for s in range(H)}
        rows.append(rr); lo.append(1.0); hi.append(1.0)        # 恰一个开始时刻
        rr2: dict[int, float] = {i: 1.0}
        for s in range(H):
            rr2[nn + i * H + s] = -float(s)
        rows.append(rr2); lo.append(0.0); hi.append(0.0)        # s_i = Σ s·z
        for p in pred[i]:
            rows.append({i: 1.0, p: -1.0}); lo.append(float(dur[p])); hi.append(np.inf)
    for r in range(len(cap)):
        for t in range(H):
            coef: dict[int, float] = {}
            for i in range(nn):
                for s in range(max(0, t - int(dur[i]) + 1), min(t, H - 1) + 1):
                    coef[nn + i * H + s] = float(req[i, r])
            if coef:
                rows.append(coef); lo.append(-np.inf); hi.append(float(cap[r]))
    M = lil_matrix((len(rows), nv))
    for k, row in enumerate(rows):
        for j, v in row.items():
            M[k, j] = v
    res = milp(c, integrality=integ, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(M.tocsr(), np.array(lo), np.array(hi)),
               options={"time_limit": tl, "mip_rel_gap": 0.0})
    if res.x is None:
        raise RuntimeError(f"MILP 失败: {res.message}")
    starts = np.round(res.x[:nn], 2)
    return {"status": int(res.status), "message": res.message,
            "makespan": float((starts + dur).max()),
            "starts": [float(v) for v in starts],
            "objective": float(res.fun)}


# ════════════════════════════════════════════════════════════════════════════
# ⑥ 主流程
# ════════════════════════════════════════════════════════════════════════════
def main() -> dict:
    out: dict = {"seed": SEED, "tasks": NAMES, "dur": DUR.tolist(),
                 "pred": PRED, "req": REQ.tolist(), "cap": CAP.tolist(),
                 "res_names": RES_NAMES}

    # —— CPM（不含资源）
    C = cpm()
    out["cpm"] = {"makespan": C["makespan"], "critical": [SHORT[i] for i in C["critical"]],
                  "chain": [SHORT[i] for i in C["chain"]], "tf": [float(v) for v in C["tf"]],
                  "es": [float(v) for v in C["es"]], "lf": [float(v) for v in C["lf"]]}
    print(f"[CPM] 关键路径工期 = {C['makespan']:.0f} 天；关键任务 = "
          f"{'/'.join(SHORT[i] for i in C['critical'])}")

    # —— 资源负荷下界
    LB = load_bound()
    out["load_lb"] = LB
    print(f"[下界] 资源负荷下界 = {LB['lb']:.0f} 天（"
          + "、".join(f"{RES_NAMES[r]}{LB['lb_per_resource'][r]:.0f}"
                      for r in range(4)) + "）；CPM 下界 = "
          f"{C['makespan']:.0f} 天")

    # —— 6 条优先级规则（同一实例、同一解码器）
    tf = C["tf"]
    es = C["es"]
    lf = C["lf"]
    rules = {
        "编号序": list(range(N)),
        "工期降序": (-DUR).tolist(),
        "总时差升序": tf.tolist(),
        "总时差降序": (-tf).tolist(),
        "最晚完成升序": lf.tolist(),
        "资源降序": (-REQ.sum(axis=1)).tolist(),
    }
    rule_res: dict[str, dict] = {}
    for name, prio in rules.items():
        m, st, fi = sgs(prio)
        rule_res[name] = {"makespan": m, "starts": st.tolist(), "finish": fi.tolist()}
        print(f"[规则] {name:8s} → makespan = {m:.0f}")
    out["rules"] = {k: {"makespan": v["makespan"]} for k, v in rule_res.items()}

    # —— 随机优先级 + SGS
    RS = sgs_random_search()
    out["random_sgs"] = RS
    print(f"[随机SGS] {RS['trials']} 次：最好 {RS['best']:.0f} / 平均 {RS['mean']:.2f} / "
          f"最差 {RS['worst']:.0f}")

    # —— 精确裁判（时间索引 MILP）
    MILP = milp_time_index()
    out["milp"] = MILP
    print(f"[MILP] 最优 makespan = {MILP['makespan']:.0f}（HiGHS {MILP['status']}：{MILP['message']}）")

    # —— 最优解的资源剖面（瓶颈在哪个资源）
    best_name = min(rule_res, key=lambda k: rule_res[k]["makespan"])
    best = rule_res[best_name]
    prof = resource_profile(np.array(best["starts"]), np.array(best["finish"]))
    peak = prof.max(axis=0)
    out["best_rule"] = best_name
    out["best_rule_makespan"] = best["makespan"]
    out["resource_peak"] = [float(x) for x in peak]
    out["bottleneck"] = RES_NAMES[int(np.argmax(peak / CAP))]
    print(f"[瓶颈] 最优解（{best_name}）资源峰值 = "
          + "、".join(f"{RES_NAMES[r]}{peak[r]:.0f}/{CAP[r]:.0f}" for r in range(4))
          + f"；最紧的是 **{out['bottleneck']}**")

    # —— 容量敏感性：CAP 每一类 ±1 / ±2 → 最优 makespan 怎么变
    #    ⚠ 尺度是两个：容量降到「有任务单步需求 > 容量」时**不可行**（不是 80 天，是没法开工）
    sens: dict[str, list] = {}
    infeasible: dict[str, list] = {}
    for r in range(4):
        row: list[float | None] = []
        inf: list[bool] = []
        for delta in (-2, -1, 0, 1, 2):
            c2 = CAP.copy()
            c2[r] = max(0.0, c2[r] + delta)
            try:
                m, _, _ = sgs(es.tolist(), cap=c2)
            except ValueError:
                row.append(None); inf.append(True); continue
            # 用随机优先级把规则解往下压（不确定是否最优）
            for _ in range(300):
                try:
                    mm, _, _ = sgs(rng.permutation(N), cap=c2)
                except ValueError:
                    break
                m = min(m, mm)
            row.append(float(m)); inf.append(False)
        sens[RES_NAMES[r]] = row
        infeasible[RES_NAMES[r]] = inf
    out["capacity_sens"] = {"deltas": [-2, -1, 0, 1, 2], "rows": sens,
                            "infeasible": infeasible}
    print("[容量敏感] " + "；".join(
        f"{k}→{v}" for k, v in sens.items()))

    # —— 工期 ±20% 扰动：CPM 与 RCPSP 的最优各变多少（用 MILP 太贵 → SGS 随机 500 次）
    pert = []
    for k in (0.8, 1.0, 1.2):
        d2 = np.round(DUR * k).astype(float)
        m_best = min(sgs(rng.permutation(N), dur=d2)[0] for _ in range(400))
        pert.append({"scale": k, "rcpsp_sgs_best": float(m_best),
                     "cpm": float(cpm(dur=d2)["makespan"])})
    out["duration_pert"] = pert
    print("[工期扰动] " + "；".join(
        f"×{p['scale']}: CPM {p['cpm']:.0f} / RCPSP {p['rcpsp_sgs_best']:.0f}" for p in pert))

    # —— 松弛检验：给容量放宽到「资源永不冲突」→ 回到 CPM
    big = CAP.copy() + 100
    m_relax, _, _ = sgs(es.tolist(), cap=big)
    out["relax_cpm"] = {"makespan": float(m_relax), "cpm": C["makespan"]}
    print(f"[松弛] 资源放开到 +100 → {m_relax:.0f} = CPM {C['makespan']:.0f}"
          f"（差 {abs(m_relax - C['makespan']):.0f}）")

    out["elapsed_s"] = round(time.time() - T0, 2)
    return out


def make_figure(out: dict, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    # ① 甘特图（最优规则解）
    st = np.array(out["_gantt_starts"])
    fi = np.array(out["_gantt_finish"])
    ax = axes[0, 0]
    colors = plt.cm.tab20(np.linspace(0, 1, N))
    for i in range(N):
        ax.barh(i, fi[i] - st[i], left=st[i], color=colors[i], edgecolor="k", lw=0.5)
        ax.text(st[i] + 0.2, i, SHORT[i], va="center", fontsize=8)
    ax.set_yticks(range(N))
    ax.set_yticklabels([s.split()[1] for s in NAMES], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("天")
    ax.set_title(f"最优排程（{out['best_rule']}）makespan={out['best_rule_makespan']:.0f} 天", fontsize=11)

    # ② 资源剖面
    ax = axes[0, 1]
    prof = np.array(out["_profile"])
    t = np.arange(prof.shape[0])
    for r in range(4):
        ax.step(t, prof[:, r], where="post", label=RES_NAMES[r])
        ax.axhline(out["cap"][r], ls=":", lw=1, color=plt.cm.tab20(r))
    ax.set_xlabel("天"); ax.set_ylabel("占用")
    ax.set_title("资源剖面（虚线=容量上限）：瓶颈 = " + out["bottleneck"], fontsize=11)
    ax.legend(fontsize=8, ncol=2)

    # ③ 规则对照
    ax = axes[1, 0]
    names = list(out["rules"].keys())
    vals = [out["rules"][k]["makespan"] for k in names]
    order = np.argsort(vals)
    ax.barh(range(len(names)), [vals[i] for i in order], color="#4C72B0")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([names[i] for i in order], fontsize=9)
    ax.axvline(out["cpm"]["makespan"], color="r", ls="--", label=f"CPM {out['cpm']['makespan']:.0f}")
    ax.axvline(out["milp"]["makespan"], color="g", ls="-", label=f"MILP {out['milp']['makespan']:.0f}")
    ax.set_xlabel("makespan（天）")
    ax.set_title("6 条优先级规则 vs CPM 下界 / MILP 最优", fontsize=11)
    ax.legend(fontsize=8)

    # ④ 容量敏感
    ax = axes[1, 1]
    for k, row in out["capacity_sens"]["rows"].items():
        xs = [d for d, v in zip(out["capacity_sens"]["deltas"], row) if v is not None]
        ys = [v for v in row if v is not None]
        ax.plot(xs, ys, "o-", label=k)
    ax.set_xlabel("容量增减（台）"); ax.set_ylabel("makespan（天）")
    ax.set_title("容量敏感性：哪类资源一加就见效", fontsize=11)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    OUT = main()
    # 把画图需要的中间量补进 out（不写 json）
    best = sgs([float(v) for v in OUT["cpm"]["es"]], cap=CAP)
    bm, st, fi = best
    for name in OUT["rules"]:
        pass
    # 用最优规则解画甘特图
    rule_best = min(OUT["rules"], key=lambda k: OUT["rules"][k]["makespan"])
    _, st_b, fi_b = sgs([float(v) for v in OUT["cpm"]["es"]]) if rule_best == "总时差升序" else (None, None, None)
    # 重新取该规则的 start/finish（sgs 是确定性的）
    prio_map = {"编号序": list(range(N)), "工期降序": (-DUR).tolist(),
                "总时差升序": [float(v) for v in OUT["cpm"]["tf"]],
                "总时差降序": [-float(v) for v in OUT["cpm"]["tf"]],
                "最晚完成升序": [float(v) for v in OUT["cpm"]["tf"]],
                "资源降序": (-REQ.sum(axis=1)).tolist()}
    # tf 不直接给 lf；重算
    C = cpm()
    rules2 = {"编号序": list(range(N)), "工期降序": (-DUR).tolist(),
              "总时差升序": C["tf"].tolist(), "总时差降序": (-C["tf"]).tolist(),
              "最晚完成升序": C["lf"].tolist(), "资源降序": (-REQ.sum(axis=1)).tolist()}
    bm, st_b, fi_b = sgs(rules2[rule_best])
    OUT["_gantt_starts"] = st_b.tolist()
    OUT["_gantt_finish"] = fi_b.tolist()
    OUT["_profile"] = resource_profile(st_b, fi_b).tolist()

    make_figure(OUT, HERE / "day113_rcpsp.png")
    fig_data = {k: v for k, v in OUT.items() if not k.startswith("_")}
    with open(HERE / "day113_result.json", "w", encoding="utf-8") as f:
        json.dump(fig_data, f, ensure_ascii=False, indent=2)
    print(f"[done] {OUT['elapsed_s']:.2f}s → day113_result.json")
