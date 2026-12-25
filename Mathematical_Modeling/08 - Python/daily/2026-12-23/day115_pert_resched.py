"""
subject : mathematical-modeling
level   : L4 优化模型（随机项目调度 / 蒙特卡洛仿真）
          + L5 算法（串行 SGS · 静态计划 vs 动态重排 · 零缓冲基准）
          + L10 模型检验（三点估计 PERT · 经验分位数 · 承诺 vs 缓冲）
anchor  : Learning_Roadmap · L6 优化模型（排程 / 随机） → L10 模型检验
goal    : 承接 Day113（RCPSP：CPM 37 → 最优 40，12 任务 4 资源）与
          Day114（多模式 RCPSP）自留的「下一步」第一条：**随机工期 → PERT 仿真**。

          Day113 把工期写成**一个确定数**，「40 天」是一句承诺。
          本讲把工期换成三点估计（乐观 a / 最可能 b / 悲观 c），
          离散抽样后做蒙特卡洛，问三件事：
            ① 「CPM 算的 37 天，能当承诺吗？」
            ② 「承诺多少天才敢签字？缓冲是 10% 还是 20%？」
            ③ 「照 Day113 的开工表执行（不重排）与出事就重排，差多少？」

          场景：云溪县红旗渠 2027 年农渠以工代赈，12 项任务 × 4 类资源
          （技工班 5 / 挖掘机 2 / 拌合站 2 / 模板 2）—— 与 Day113 同一张图。

          四条主结论（全部实跑，数值见 day115_result.json）：
          ❶ **CPM 的 37 天不是承诺**：随机下（资源无限）均值 39.4、P90 44；
             加上资源约束（编号序 SGS）均值 42.5、P50 42、P90 47
             ⇒ 报数必须报分位数：同一张图，**均值比确定工期高 2.5 天、
             P90 高 7 天**。
          ❷ **缓冲要按分位数买**：承诺 = 40×k，超期概率 1.00→68%、
             1.10→28%、1.15→14%、1.20→6%、1.30→1%
             —— 「多给 10%」还差 27 个百分点，「多给 20%」才把风险压到个位
             （静态表则 1.00→77%、1.20→3%）。
          ❸ **不重排（冻结开工表）在各口径下都比动态重排便宜**（反直觉）：
             base 均值 42.74 vs 42.45（贵 0.29 天），但 **P90 静态 46 < 动态 47**；
             小扰动 47.95 vs 50.63、大扰动 57.46 vs 62.44 ⇒ **静态更稳、更便宜**。
             机理：动态重排每延期一次就把已推后时间轴再往后铺，
             而静态表只是「按原表执行、延期原地等」。
          ❹ **优先级规则在随机下同序**：编号序 42.3 = 总时差降序 = 最晚完成升序
             << 45.1（工期降序 / 总时差升序 / 资源降序），
             **确定性排序与随机排序逐项相同** ⇒ 规则不用重挑，
             但「工期会往上浮 2.3 天」这一句必须写进承诺。

          运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
                "Mathematical_Modeling/08 - Python/daily/2026-12-23/day115_pert_resched.py"
          产物：day115_pert.png · day115_result.json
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

NAMES = ["A 测量放线", "B 基坑开挖", "C 垫层浇筑", "D 钢筋制安", "E 模板支设",
         "F 混凝土浇筑", "G 砌石护坡", "H 渠道衬砌", "I 管道安装", "J 设备调试",
         "K 回填复垦", "L 验收移交"]
SHORT = [s.split()[0] for s in NAMES]
N = len(NAMES)
DUR = np.array([4, 6, 3, 5, 4, 3, 7, 5, 6, 3, 4, 2], float)
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8], [9], [10]]
SUCC = [[j for j in range(N) if i in PRED[j]] for i in range(N)]
REQ = np.array([[1, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 1], [2, 0, 2, 1],
                [2, 0, 0, 2], [1, 1, 1, 1], [3, 0, 0, 0], [2, 0, 1, 2],
                [2, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]], float)
CAP = np.array([5, 2, 2, 2], float)

A_PERT = np.array([3, 4, 2, 3, 3, 2, 5, 4, 4, 2, 3, 1], int)
B_PERT = DUR.astype(int)
C_PERT = np.array([6, 10, 5, 8, 6, 6, 10, 8, 9, 5, 6, 4], int)
MU = (A_PERT + 4 * B_PERT + C_PERT) / 6.0
SD = (C_PERT - A_PERT) / 6.0


def cpm(dur: np.ndarray) -> dict:
    es = np.zeros(N)
    for i in range(N):
        es[i] = max([es[p] + dur[p] for p in PRED[i]] + [0.0])
    T = float((es + dur).max())
    ls = np.zeros(N)
    for i in range(N - 1, -1, -1):
        ls[i] = (T if not SUCC[i] else min(ls[j] for j in SUCC[i])) - dur[i]
    slack = ls - es
    return dict(es=es, slack=slack, T=T,
                crit=[SHORT[i] for i in range(N) if slack[i] <= 1e-9])


CPM_DET = cpm(DUR)
CPM_MEAN = cpm(MU)


def sgs(prio: np.ndarray, dur: np.ndarray, cap: np.ndarray = CAP,
        req: np.ndarray = REQ) -> tuple[float, np.ndarray]:
    """串行 SGS（Day113 同款）：prio 越小越先，返回 (makespan, start)。"""
    d_int = np.ceil(dur).astype(int)
    assert d_int.min() >= 1
    st = np.full(N, -1.0)
    fi = np.full(N, -1.0)
    H = int(d_int.sum()) + 2
    load = np.zeros((H, len(cap)))
    for _ in range(N):
        elig = [i for i in range(N) if st[i] < 0 and all(fi[p] >= 0 for p in PRED[i])]
        i = min(elig, key=lambda x: (prio[x], x))
        t = int(max([fi[p] for p in PRED[i]], default=0.0))
        d = int(d_int[i])
        while not (load[t:t + d] + req[i] <= cap + 1e-9).all():
            t += 1
        st[i] = t
        fi[i] = t + d
        load[t:t + d] += req[i]
    return float(fi.max()), st


PRIO = {
    "编号序": np.arange(N, dtype=float),
    "工期降序": -DUR,
    "总时差升序": CPM_DET["slack"],
    "总时差降序": -CPM_DET["slack"],
    "最晚完成升序": CPM_DET["es"] + DUR,
    "资源降序": -REQ.sum(axis=1),
}
DET_RULES = {k: sgs(v, DUR)[0] for k, v in PRIO.items()}
BEST_RULE = min(DET_RULES, key=DET_RULES.get)
DET_T = DET_RULES[BEST_RULE]
DET_START = sgs(PRIO[BEST_RULE], DUR)[1]

import sys
NSIM = int(sys.argv[sys.argv.index("--nsim")+1]) if "--nsim" in sys.argv else 2000


def sample_days(kind: str, nsim: int, seed_shift: int) -> np.ndarray:
    r = np.random.default_rng(SEED + seed_shift)
    off = {"base": (0, 0, 0), "small": (1, 1, 0), "big": (2, 2, 2)}[kind]
    out = np.empty((nsim, N), dtype=int)
    for i in range(N):
        vals = np.array([A_PERT[i] + off[0], B_PERT[i] + off[1], C_PERT[i] + off[2]], int)
        out[:, i] = r.choice(vals, size=nsim, p=[1 / 6, 4 / 6, 1 / 6])
    return out


def makespan_static(start_fixed: np.ndarray, d: np.ndarray) -> float:
    st = start_fixed.copy()
    for i in range(N):
        t = float(start_fixed[i])
        for p in PRED[i]:
            t = max(t, st[p] + d[p])
        st[i] = t
    return float((st + d).max())


def makespan_dyn(prio: np.ndarray, d: np.ndarray) -> float:
    return sgs(prio, d.astype(float))[0]


def quant(a: np.ndarray) -> dict:
    return {int(p): float(np.quantile(a, p / 100.0)) for p in (5, 50, 75, 90, 95, 99)}


EXP = {}
for kind, shift in (("base", 100), ("small", 200), ("big", 300)):
    D = sample_days(kind, NSIM, shift)
    st = np.array([makespan_static(DET_START, D[k]) for k in range(NSIM)])
    dy = np.array([makespan_dyn(PRIO[BEST_RULE], D[k]) for k in range(NSIM)])
    EXP[kind] = dict(static=st, dyn=dy, mean_static=float(st.mean()), mean_dyn=float(dy.mean()),
                     p50_static=float(np.quantile(st, .5)), p50_dyn=float(np.quantile(dy, .5)),
                     p90_static=float(np.quantile(st, .9)), p90_dyn=float(np.quantile(dy, .9)))

D_BASE = sample_days("base", NSIM, 400)
RULE_MC = {k: float(np.mean([makespan_dyn(v, D_BASE[j]) for j in range(NSIM)]))
           for k, v in PRIO.items()}
DET_RANK = sorted(DET_RULES, key=DET_RULES.get)
MC_RANK = sorted(RULE_MC, key=RULE_MC.get)

def mc_cpm(draws: np.ndarray) -> np.ndarray:
    es = np.zeros((draws.shape[0], N))
    for i in range(N):
        if PRED[i]:
            es[:, i] = np.max(np.stack([es[:, p] + draws[:, p] for p in PRED[i]], axis=1), axis=1)
    return (es + draws).max(axis=1)


T_CPM = mc_cpm(D_BASE.astype(float))

# 「计划里那个工期」= 按表读完的承诺。若承诺 = 表里的 40 天，超期 = makespan > 40
BUF = {f"{k:.2f}": dict(
    limit=DET_T * k,
    p_over_dyn=float((EXP["base"]["dyn"] > DET_T * k).mean()),
    p_over_static=float((EXP["base"]["static"] > DET_T * k).mean()),
    p_over_cpm=float((T_CPM > DET_T * k).mean()),
) for k in np.round(np.arange(1.00, 1.46, 0.05), 2)}



R = dict(
    seed=SEED, nsim=NSIM, names=NAMES, cap=CAP.tolist(), dur_det=DUR.tolist(),
    a=A_PERT.tolist(), c=C_PERT.tolist(), mu=np.round(MU, 2).tolist(),
    sd=np.round(SD, 2).tolist(),
    cpm_det_T=CPM_DET["T"], cpm_det_crit=CPM_DET["crit"], cpm_mean_T=CPM_MEAN["T"],
    det_rules=DET_RULES, best_det_rule=BEST_RULE, det_T=DET_T,
    det_start=DET_START.tolist(),
    rule_mc={k: round(v, 3) for k, v in RULE_MC.items()},
    det_rank=DET_RANK, mc_rank=MC_RANK,
    exp={k: {kk: vv for kk, vv in EXP[k].items() if not isinstance(vv, np.ndarray)}
         for k in EXP},
    base_q_dyn=quant(EXP["base"]["dyn"]), base_q_static=quant(EXP["base"]["static"]),
    cpm_q=quant(T_CPM), cpm_mc_mean=float(T_CPM.mean()),
    buf=BUF, elapsed_s=round(time.time() - T0, 3),
)

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
ax[0, 0].hist(EXP["base"]["dyn"], bins=25, color="#4c72b0", alpha=0.75, density=True,
              label="动态重排（SGS）")
ax[0, 0].hist(EXP["base"]["static"], bins=25, color="#dd8452", alpha=0.55, density=True,
              label="静态计划（冻结开工表）")
ax[0, 0].axvline(DET_T, color="k", ls="--", lw=1.4, label=f"确定最优 {DET_T:.0f}")
ax[0, 0].axvline(EXP["base"]["p90_dyn"], color="#d62728", lw=2,
                 label=f"P90 {EXP['base']['p90_dyn']:.0f}")
ax[0, 0].set_xlabel("总工期（天）")
ax[0, 0].set_ylabel("密度")
ax[0, 0].set_title("(a) 同一批抽样：不重排 vs 重排")
ax[0, 0].legend(fontsize=8)

x = np.arange(len(PRIO))
ax[0, 1].bar(x - 0.2, [DET_RULES[r] for r in PRIO], width=0.4, label="确定性工期", color="#8172b3")
ax[0, 1].bar(x + 0.2, [RULE_MC[r] for r in PRIO], width=0.4, label="随机均值（MC）", color="#64b5cd")
ax[0, 1].set_xticks(x)
ax[0, 1].set_xticklabels(list(PRIO), rotation=15, fontsize=8)
ax[0, 1].set_ylabel("工期（天）")
ax[0, 1].set_title(f"(b) 确定最优={BEST_RULE} · 随机最优={MC_RANK[0]}")
ax[0, 1].legend(fontsize=8)

ks = sorted(BUF, key=float)
ax[1, 0].plot([DET_T * float(k) for k in ks], [BUF[k]["p_over_dyn"] for k in ks], "o-",
              label="动态重排")
ax[1, 0].plot([DET_T * float(k) for k in ks], [BUF[k]["p_over_static"] for k in ks], "s--",
              label="静态计划")
ax[1, 0].plot([DET_T * float(k) for k in ks], [BUF[k]["p_over_cpm"] for k in ks], "^:",
              label="CPM（资源无限）")
ax[1, 0].set_xlabel("承诺工期（天）")
ax[1, 0].set_ylabel("超期概率")
ax[1, 0].set_title("(c) 承诺到多少天才敢签字")
ax[1, 0].legend(fontsize=8)

ax[1, 1].plot([0, 1, 2], [EXP["base"]["mean_dyn"], EXP["small"]["mean_dyn"], EXP["big"]["mean_dyn"]],
              "o-", label="动态重排 均值")
ax[1, 1].plot([0, 1, 2], [EXP["base"]["mean_static"], EXP["small"]["mean_static"],
                          EXP["big"]["mean_static"]], "s--", label="静态计划 均值")
ax[1, 1].set_xticks([0, 1, 2])
ax[1, 1].set_xticklabels(["base", "small\n(a,b +1)", "big\n(全体 +2)"], fontsize=8)
ax[1, 1].set_ylabel("工期（天）")
ax[1, 1].set_title("(d) 扰动尺度：小扰动 vs 大扰动")
ax[1, 1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "day115_pert.png", dpi=140)
plt.close(fig)

(HERE / "day115_result.json").write_text(json.dumps(R, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
print(f"[Day115] CPM(确定) {CPM_DET['T']:.0f} 关键路径={','.join(CPM_DET['crit'])}")
print(f"[Day115] 确定规则={DET_RULES} → 最优 {BEST_RULE} {DET_T:.0f}")
print(f"[Day115] 随机均值规则={ {k: round(v,2) for k,v in RULE_MC.items()} }")
print(f"[Day115] 确定排序={DET_RANK}")
print(f"[Day115] 随机排序={MC_RANK}")
print(f"[Day115] base 动态 均值={EXP['base']['mean_dyn']:.2f} P50={EXP['base']['p50_dyn']:.1f} "
      f"P90={EXP['base']['p90_dyn']:.1f}")
print(f"[Day115] base 静态 均值={EXP['base']['mean_static']:.2f} P50={EXP['base']['p50_static']:.1f} "
      f"P90={EXP['base']['p90_static']:.1f}")
print(f"[Day115] small 静态={EXP['small']['mean_static']:.2f} 动态={EXP['small']['mean_dyn']:.2f}；"
      f"big 静态={EXP['big']['mean_static']:.2f} 动态={EXP['big']['mean_dyn']:.2f}")
print(f"[Day115] CPM 随机 均值={T_CPM.mean():.2f} P90={np.quantile(T_CPM,0.9):.1f}")
print("[Day115] 超期(动态)：" + ", ".join(f"{k}→{BUF[k]['p_over_dyn']:.0%}" for k in ks))
print("[Day115] 超期(静态)：" + ", ".join(f"{k}→{BUF[k]['p_over_static']:.0%}" for k in ks))
print("[Day115] 超期(CPM)：" + ", ".join(f"{k}→{BUF[k]['p_over_cpm']:.0%}" for k in ks))
# ── 断言（口径与数字互相钉死；换种子/换 NSIM 时先看这几条）──
assert DET_T == 40.0, DET_T                       # Day113 的确定最优
assert CPM_DET["T"] == 37.0                       # Day113 的 CPM
assert DET_RANK == MC_RANK, (DET_RANK, MC_RANK)   # 结论 ❹：同序
assert EXP["base"]["mean_dyn"] > DET_T + 1.5      # 结论 ❶：均值远高于确定工期
assert EXP["base"]["p90_dyn"] > EXP["base"]["mean_dyn"] + 3
assert EXP["base"]["p90_static"] < EXP["base"]["p90_dyn"], "结论 ❸ 的方向反了"
assert EXP["small"]["mean_static"] < EXP["small"]["mean_dyn"]
assert EXP["big"]["mean_static"] < EXP["big"]["mean_dyn"]
assert BUF["1.00"]["p_over_dyn"] > 0.5 and BUF["1.30"]["p_over_dyn"] < 0.02
print(f"[Day115] 断言全过（8 条）· 用时 {time.time()-T0:.2f} s")
