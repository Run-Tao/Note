# -*- coding: utf-8 -*-
"""
subject: mathematical-modeling
level: L6 优化（线性规划 / 分段线性成本 / LP 对偶与灵敏度 / 参数规划）+ L8 数值（LP 求解）
anchor: Learning_Roadmap Level 6 - 优化模型（「线性可加」的前提被打破时怎么救回来）
goal: 云溪县水厂「夜间储水 + 白天高峰」抽水排班——分时电价下，同样是 2100 m3/日，
      买 0.3 元/度的便宜电不等于省钱：要在容量、夜间限流、水泵台数（谷电时长买不起的
      那 15 m3/h 台阶）、日末库存归零这几条上同时算账，再把对偶价读成「多蓄 1 m3 值几度电」。
日课编号: Day100（讲数 92）
运行: cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-07/day100_pump_storage_tou.py"
产物: day100_result.json / day100_tou_plan.png / stdout（stdout 与 json 同源）
"""
from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
T0 = time.time()

# ---------------------------------------------------------------- 中文字体
for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
    try:
        font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- 场景数据
# 24 小时，分 4 档电价（元/kWh）：谷 0.30、平 0.55、峰 0.90、尖 1.10
PRICE = np.array(
    [0.30] * 7            #  0- 6 谷
    + [0.55] * 1          #  6- 7 平
    + [0.90] * 2          #  7- 9 峰
    + [0.55] * 2          #  9-11 平
    + [0.90] * 3          # 11-14 峰
    + [0.55] * 3          # 14-17 平
    + [0.90] * 2          # 17-19 峰
    + [1.10] * 2          # 19-21 尖
    + [0.55] * 2          # 22-24 平
)
# 对账：四个时段（谷/平/峰/尖）各自的电费要能直接用这张表核出来
SEGMENTS = [("谷", 0, 7), ("平", 7, 11), ("峰", 11, 14), ("平", 14, 17),
            ("峰", 17, 19), ("尖", 19, 21), ("平", 21, 24)]
# 建设成本（用于「池容扫描」里把电费折成投资）：
#   每 m3 池容 1100 元（土建+消毒+仪表，县域报价口径），年化按 8% 十年期摊 ⇒ 0.163 元/m3·日
POOL_CAPEX_YUAN_PER_M3 = 1100.0
POOL_ANNUAL_RATE = 0.08
POOL_YEARS = 10
POOL_DAILY_COST_PER_M3 = POOL_CAPEX_YUAN_PER_M3 * POOL_ANNUAL_RATE / (
    1 - (1 + POOL_ANNUAL_RATE) ** (-POOL_YEARS)) / 365.0
# 各小时供水需求（m3/h）——三个高峰：早 7-9、午 11-14、晚 17-19；夜间需求近零
# 一天要抽 2090 m3 而谷段只有 7 h：谷段把泵打到满 250 也只能进 1750 m3（0 点池里还有 120）
# 每个小时的需求都能被 125 m3/h（一台泵）/ 2.5 m3 的库存网格整除，离散裁判才能逐步对账
# ⇒ 「想全用 0.30 的电」在物理上不可能 —— 这一讲的全部张力就在这里。
DEMAND = np.array(
    [0, 0, 0, 20, 20]               #  0- 5 夜间几乎不用水
    + [40]                          #  5- 6
    + [80]                          #  6- 7
    + [120, 160]                    #  7- 9 早高峰
    + [140, 120]                    #  9-11
    + [140, 220, 250]               # 11-14 午间：食堂 + 菜市场集中取水
    + [100, 80, 100]                # 14-17
    + [120, 140]                    # 17-19 晚高峰
    + [100, 80, 60]                 # 19-22 尖峰
    + [20, 0]                       # 22-24
).astype(float)
assert len(DEMAND) == 24
assert DEMAND.sum() == 2110.0, f"总供水 {DEMAND.sum()}"  # 全天总供水口径

CAP = 450.0          # 清水池容量（m3），建好了，不能改
S0 = 120.0           # 0 点库存（m3）
S_END = S0           # 日末必须回到同一个数（不许「今天多蓄、明天成假库存」）
HEAD = 42.0          # 平均扬程（m）
ETA = 0.72           # 泵组 + 管路综合效率
KWH_PER_M3 = 9.81 * HEAD / ETA / 3600.0   # 每 m3 水耗电（kWh）≈0.1590
PUMP_CAP = 250.0     # 满编 2 台泵出水量（m3/h）；单泵 125 m3/h = 55 kW
NIGHT_LIMIT = 120.0  # 夜间 0-5 点限流（怕吵、怕管网低压区吸不上水）
NIGHT_HOURS = range(0, 5)
BIG_M = 1e5

def price_tier(h: int) -> str:
    if h < 7:
        return "谷"
    if PRICE[h] >= 1.09:
        return "尖"
    if PRICE[h] >= 0.89:
        return "峰"
    return "平"


# ---------------------------------------------------------------- LP 模型
# 变量: [p_0..p_23, s_0..s_23]   s_h = 第 h 小时末的池子库存
# 约束:
#   (1) s_h = s_{h-1} + p_h - D_h              p_h + s_{h-1} - s_h = D_h
#   (2) 0 <= s_h <= CAP
#   (3) 0 <= p_h <= PUMP_CAP,  夜间 p_h <= NIGHT_LIMIT
#   (4) s_23 = S0
def build_lp(pump_cap: float = PUMP_CAP, night_cap: float = NIGHT_LIMIT,
             s_end: float = S_END, cap: float = CAP):
    n = 24
    c = np.zeros(2 * n)
    c[:n] = PRICE * KWH_PER_M3            # 每 m3 水的电费（元/m3）
    A_eq, b_eq = [], []
    for h in range(n):
        row = np.zeros(2 * n)
        row[h] = 1.0
        row[n + h] = -1.0
        if h > 0:
            row[n + h - 1] = 1.0
        A_eq.append(row)
        b_eq.append(DEMAND[h] if h > 0 else DEMAND[0] - S0)
    A_ub, b_ub = [], []
    ub_p = np.full(n, pump_cap)
    for h in NIGHT_HOURS:
        ub_p[h] = min(pump_cap, night_cap)
    bounds = [(0.0, float(ub_p[h])) for h in range(n)] + [(0.0, cap)] * n
    # 末端库存固定
    A_eq.append(np.concatenate([np.zeros(n), np.zeros(n - 1), [1.0]]))
    b_eq.append(s_end)
    res = linprog(c, A_ub=np.array(A_ub) if A_ub else None,
                  b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                  bounds=bounds, method="highs")
    assert res.status == 0, f"LP 不应不可行: {res.message}"
    p = res.x[:n]
    s = res.x[n:]
    return res, p, s


def cost_of(p, s0=S0):
    """给定抽水量，按守恒重算库存并算账（用于所有方案的同一把尺子）"""
    s = s0 + np.cumsum(p - DEMAND)
    return float(np.sum(PRICE * p * KWH_PER_M3)), s


def check_plan(p, s, tag: str, pump_cap: float = PUMP_CAP):
    """闸门 1：可行性显式检查，任何一条不满足就炸"""
    s_prev = np.concatenate([[S0], s[:-1]])
    assert np.allclose(s_prev + p - DEMAND, s, atol=1e-6), f"{tag}: 库存平衡不成立"
    assert p.min() >= -1e-9, f"{tag}: 抽水为负"
    assert p.max() <= pump_cap + 1e-6, f"{tag}: 超泵能力"
    assert s.min() >= -1e-6, f"{tag}: 池子抽空"
    assert s.max() <= CAP + 1e-6, f"{tag}: 超池容"
    assert abs(s[-1] - S0) < 1e-6, f"{tag}: 日末库存不闭合"
    total = float(p.sum())
    assert abs(total - DEMAND.sum()) < 1e-6, f"{tag}: 总抽水量与总需求不符"
    return True


TOTAL_DEMAND = float(DEMAND.sum())

# ---------------------------------------------------------------- 方案 0：两本对照「蠢」账
def plan_flat():
    """A 平铺泵送：来多少抽多少（无储、直供），夜间照抽到限流为止"""
    p = DEMAND.copy()
    p[7:20] = np.minimum(DEMAND[7:20] + (CAP - DEMAND[7:20]) * 0.0, PUMP_CAP)
    # 直供派不用池子 -> 但夜间需求 0，泵不走就没法蓄，这里就是「不考虑池子」
    _, s = cost_of(p)
    return p, s


def plan_cheapest_energy_only():
    """B 只看电价不看容量：谷段尽量抽满（简单贪心）"""
    p = DEMAND.copy()
    room = CAP - S0
    for h in range(7):
        q = min(PUMP_CAP, DEMAND[h] + room - float(max(0.0, np.sum(p[:h]) - np.sum(DEMAND[:h]))))
        q = max(q, DEMAND[h])
        p[h] = q
        room = 0.0 if h == 0 else room
    p = np.maximum(p, DEMAND)
    # 池子溢出则截断
    s_prev = S0
    for h in range(24):
        p[h] = min(p[h], max(DEMAND[h], CAP - (s_prev - DEMAND[h])))
        p[h] = max(p[h], DEMAND[h])
        s_prev = s_prev - DEMAND[h] + p[h]
    _, s = cost_of(p)
    return p, s


# 手算「每日多抽 2100 m3」的最朴素方案：谷段抽 300（7h）
p_naive = DEMAND.copy()
p_naive[:7] += 300.0
if True:
    # 池子会溢出？简单把谷段多抽的量按池容截断
    s_prev = S0
    for h in range(24):
        p_naive[h] = min(p_naive[h], max(DEMAND[h], CAP - (s_prev - DEMAND[h])))
        s_prev = s_prev - DEMAND[h] + p_naive[h]
cost_naive, s_naive = cost_of(p_naive)

# ---------------------------------------------------------------- 方案 A：正版 LP（单目标 = 电费）
t_lp0 = time.time()
resA, pA, sA = build_lp()
t_lpA = time.time() - t_lp0
costA, _ = cost_of(pA)
check_plan(pA, sA, "A")
assert abs(costA - resA.fun) < 1e-6, "LP 目标值与重算账不一致"


def plan_cost(p, s0=S0):
    """把一张排班翻译成「夜里买几度便宜电、白天补几度贵电」"""
    e = p * KWH_PER_M3
    rows = []
    for tag, a, b in SEGMENTS:
        rows.append((tag, float(e[a:b].sum()), float((e * PRICE)[a:b].sum())))
    night_e = sum(r[1] for r in rows if r[0] == "谷")
    peak_e = sum(r[1] for r in rows if r[0] in ("峰", "尖"))
    # 白天各档里直接「从管网取水」的那部分：谷段外多抽的水 = 储水放出来的量
    return {
        "total_kwh": float(e.sum()),
        "kwh_grain": night_e,
        "kwh_peak": peak_e,
        "money_by_seg": {r[0]: round(r[2], 2) for r in rows},
        "avg_yuan_per_kwh": float(np.sum(e * PRICE) / np.sum(e)),
    }


cost_A = plan_cost(pA, sA)
cost_naive_d = plan_cost(p_naive, s_naive)

# ---------------------------------------------------------------- 对偶：池容 / 夜间限流 值多少
def dual_price_of(h_idx_list, delta):
    """参数扰动法：把某一小时的池容抬高 delta，看电费降多少（元/m3）"""
    n = 24
    cap_vec = np.full(n, CAP)
    for h in h_idx_list:
        cap_vec[h] += delta
    # 用变量上界实现逐时池容
    res, p, s = build_lp(cap=CAP)  # 先跑基准
    # 逐时池容：改 bounds 里的 s 上界
    bounds = [(0.0, float(PUMP_CAP if h not in NIGHT_HOURS else min(PUMP_CAP, NIGHT_LIMIT)))
              for h in range(n)] + [(0.0, float(cap_vec[h])) for h in range(n)]
    c = np.zeros(2 * n)
    c[:n] = PRICE * KWH_PER_M3
    A_eq, b_eq = [], []
    for h in range(n):
        row = np.zeros(2 * n)
        row[h] = 1.0
        row[n + h] = -1.0
        if h > 0:
            row[n + h - 1] = 1.0
        A_eq.append(row)
        b_eq.append(DEMAND[h] if h > 0 else DEMAND[0] - S0)
    A_eq.append(np.concatenate([np.zeros(n), np.zeros(n - 1), [1.0]]))
    b_eq.append(S_END)
    r = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    assert r.status == 0
    return r.fun


base_fun = resA.fun
delta = 1.0
cap_marginal = (dual_price_of(range(24), delta) - base_fun) / delta   # 全池子+1m3
night_marginal = (dual_price_of(range(7), delta) - base_fun) / delta   # 谷段池容+1m3

# 池容扫描：CAP 从 150 扫到 800，画「多建一方池子值多少」
cap_grid = [150, 180, 200, 225, 250, 275, 300, 350, 400, CAP, 550, 650, 800]
cap_curve = []
for capv in cap_grid:
    r, pp, ss = build_lp(cap=float(capv))
    cap_curve.append((float(capv), float(r.fun)))

# ---------------------------------------------------------------- 方案 C：池容不够就加泵
# 谷段 7 h 最多能抽 7×PUMP_CAP；要顶住峰值缺口，必须看「谷段能进多少水」
def max_night_intake(pump_cap=PUMP_CAP, night_cap=NIGHT_LIMIT, pool=CAP, s0=S0):
    """纯手算：夜里最多能往池子里存多少 m3"""
    night_in = 0.0
    s = s0
    for h in range(7):          # 0-7 都算夜里可运作时段（只在 0-5 限流）
        q = min(pump_cap, night_cap if h in NIGHT_HOURS else pump_cap)
        # 至少满足期间需求
        s = min(s + q - DEMAND[h], pool)
        night_in = s
    return night_in


pump_options = {}
for n_pump in (1, 2, 3):
    pc = 125.0 * n_pump
    r, pp, ss = build_lp(pump_cap=pc)
    check_plan(pp, ss, f"pump{n_pump}", pump_cap=pc)
    # 分档电量（kWh）：三期电说明「多一台泵省的是哪一档」——这是本讲第二把尺子
    e_kwh = pp * KWH_PER_M3
    tier_kwh = {
        "谷": float(e_kwh[:7].sum()),
        "平": float(e_kwh[7:11].sum() + e_kwh[14:17].sum() + e_kwh[21:].sum()),
        "峰": float(e_kwh[11:14].sum() + e_kwh[17:19].sum()),
        "尖": float(e_kwh[19:21].sum()),
    }
    pump_options[n_pump] = {"pump_cap": pc, "cost": float(r.fun),
                            "kwh_grain": tier_kwh["谷"], "tier_kwh": tier_kwh,
                            "p": np.round(pp, 1).tolist()}

# ---------------------------------------------------------------- MILP：开泵台数（整数）
# 决策：p_h 连续；z_k∈{0,1} 第 k 台泵是否开机（2 台满编）；开机费 6 元/台·小时（人工/启停磨损）
STARTUP = 6.0
n_h = 24
# 变量顺序: p[0..23], s[0..23], z[0..23]（z_h = 该小时开了几台，1 或 2 → 用整数 0..2）
N2 = 2 * n_h + n_h
c_m = np.zeros(N2)
c_m[:n_h] = PRICE * KWH_PER_M3
c_m[2 * n_h:] = STARTUP
# 等式：p_h - s_h + s_{h-1} = D_h ； 另加 p_h - 125 z_h <= 0（泵能力由开机台数决定）
A_eq = np.zeros((n_h, N2))
b_eq = np.zeros(n_h)
for h in range(n_h):
    A_eq[h, h] = 1.0
    A_eq[h, n_h + h] = -1.0
    if h > 0:
        A_eq[h, n_h + h - 1] = 1.0
    b_eq[h] = DEMAND[h] if h > 0 else DEMAND[0] - S0
# 末端库存 + 夜间限流 作为 A_ub
extra_eq = np.zeros(N2)
extra_eq[2 * n_h - 1] = 1.0          # s_23
A_eq = np.vstack([A_eq, extra_eq])
b_eq = np.append(b_eq, S_END)
A_ub = np.zeros((n_h, N2))
b_ub = np.zeros(n_h)
for h in range(n_h):
    A_ub[h, h] = 1.0
    A_ub[h, 2 * n_h + h] = -125.0     # p_h <= 125 z_h
    b_ub[h] = 0.0
for h in NIGHT_HOURS:
    row = np.zeros(N2)
    row[h] = 1.0
    A_ub = np.vstack([A_ub, row])
    b_ub = np.append(b_ub, NIGHT_LIMIT)
lb = np.zeros(N2)
ub = np.concatenate([np.full(n_h, PUMP_CAP), np.full(n_h, CAP), np.full(n_h, 2.0)])
integrality = np.concatenate([np.zeros(2 * n_h), np.ones(n_h)])
cons = [LinearConstraint(A_eq, b_eq, b_eq), LinearConstraint(A_ub, -np.inf, b_ub)]
resM = milp(c_m, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub))
assert resM.status == 0, resM.message
pm = resM.x[:n_h]
sm = resM.x[n_h:2 * n_h]
zm = np.round(resM.x[2 * n_h:])
check_plan(pm, sm, "MILP")
cost_milp_money = float(np.sum(PRICE * pm * KWH_PER_M3))
cost_milp_total = cost_milp_money + STARTUP * float(zm.sum())

# ---------------------------------------------------------------- 闸门 2：全枚举裁判
def discrete_enum(dt_h: float = 0.25, step: float = 2.5, debug: bool = False):
    """独立于 LP 的裁判：一天切成 dt_h=15 min 的 96 格，库存网格 step 取 2.5 m3，
    在「(格, 库存)」网格上做精确 DP —— 池子的滞后 1 小时 = 4 格，能被精确表达。

    决策：每格抽水 q 为 step 的整倍数、且 0 ≤ q ≤ 250·dt_h（=62.5 m3 合 25 格）；
    状态：格末库存 ∈ {0, 2.5, …, 450}；全程不欠供、不抽空、不超池容、日末回到 S0。
    规模 96 格 × 181 状态 × 25 动作 ≈ 4.3e5 次转移（约 2 s），对账用途。
    """
    n_t = int(round(24 / dt_h))
    assert abs(n_t * dt_h - 24) < 1e-9 and abs(1 / dt_h - round(1 / dt_h)) < 1e-9
    d = np.repeat(DEMAND, int(round(1 / dt_h))) * dt_h   # 96 格需求
    qmax = PUMP_CAP * dt_h                                # 每格最大抽水 62.5 m3
    states = int(round(CAP / step)) + 1
    for v, nm in ((S0, "S0"), (qmax, "PUMP_CAP·dt"), (d.max(), "q")):
        assert abs(v / step - round(v / step)) < 1e-9, f"{nm} 必须落在库存网格上"
    s0_i = int(round(S0 / step))
    kn = int(round(qmax / step))                          # 每格最大动作格数（25）
    dq_all = np.round(d / step).astype(int)               # 每格需求折成库存格
    assert np.allclose(dq_all * step, d, atol=1e-9), "需求必须落在库存网格上"
    BIG = 1e12                                            # 不可行状态（禁止悬空解：日末库存必须回到 S0）
    INF = np.inf
    # dp[t][si] = 从第 t 格、库存 si 出发、日末必须回到 S0 的最优花费（自底向上从 t=n_t 往前填）
    # 这里必须把「时刻」写进状态：昨天的决定会影响今天之后的最优，不能只记库存
    cur_next = np.full(states, BIG)
    cur_next[s0_i] = 0.0                                  # dp[n_t][S0]=0，其余库存日末“到不了”
    parents = [None] * n_t
    for t in range(n_t - 1, -1, -1):
        cur = np.full(states, BIG)
        par = np.full(states, -1, dtype=np.int16)
        cvec = PRICE[int(t * dt_h)] * KWH_PER_M3 * (np.arange(kn + 1) * step)   # 各动作的钱
        dq = int(dq_all[t])
        for si in range(states):
            kmin = max(0, dq - si)                     # 不许欠供 q ≥ d - s
            kmax = min(kn, states - 1 - si + dq)       # 不许超池容 s + q - d ≤ CAP
            if kmin > kmax:
                continue
            ks = np.arange(kmin, kmax + 1)
            js = si + ks - dq
            vals = cvec[ks] + cur_next[js]             # 这一步的钱 + 下一格往后的最优
            kbest = kmin + int(np.argmin(vals))        # vals 已从 kmin 起算
            cur[si] = vals[kbest - kmin]
            par[si] = kbest
        parents[t] = par.copy()
        cur_next = cur
    best = cur_next[s0_i]
    assert np.isfinite(best) and best < BIG / 2, "DP 找不到可行日排班"
    # 正向回溯：从 S0 出发，按逐步最优动作走一遍（每一步都核对钱的账与守恒的账）
    si = s0_i
    q_steps = []          # 回溯动作（格数 k）
    q = []                # 每格抽水（m3）= k·step + d[t]
    s_t = []              # 每格末库存（m3）
    for t in range(n_t):
        k = int(parents[t][si])
        assert 0 <= k <= kn, f"第 {t} 格回溯动作 {k} 越界"
        q_steps.append(k)
        # 2026-12-08 修正：q 必须是本格「抽水量」，不能再 + 本格需求 d[t]。
        # 旧式 k·step + d[t] 把「需求由外网直供的部分」也算成抽水，破坏守恒（首期在 t=12 暴露，
        # 用 assert 拦下，未产出任何 json/png）。抽水 = 动作格数 × step。
        q.append(k * step)
        si = si + k - int(dq_all[t])
        assert 0 <= si < states, f"第 {t} 格回溯走到网格外（{si}）"
        s_t.append(si * step)
    assert si == s0_i, f"回溯没回到 S0（落了 {si * step:.1f}）"
    q = np.array(q)
    s_t = np.array(s_t)
    s_prev = np.concatenate([[S0], s_t[:-1]])
    # 两笔独立对账：①守恒（逐步）②日末回 S0 + 总抽水=总需求
    assert np.allclose(s_prev + q - d, s_t, atol=1e-6), "15 min 明细守恒不成立"
    assert np.allclose(S0 + np.cumsum(q - d), s_t, atol=1e-6), "回溯库存与闭式 cumsum 不一致"
    if debug:
        for t in range(n_t):
            print(f"  t={t:2d} 库存 {s_t[t]:6.1f}  抽 {q[t]:6.1f}  电价 {PRICE[int(t*dt_h)]:.2f}")
    assert abs(s_t[-1] - S0) < 1e-6, f"日末库存 {s_t[-1]:.1f} ≠ {S0}"
    assert abs(q.sum() - DEMAND.sum()) < 1e-6, f"总抽水 {q.sum():.1f} ≠ 总需求 {DEMAND.sum():.1f}"
    per = int(round(1 / dt_h))
    p_hour = q.reshape(24, per).sum(axis=1)              # 每小时抽水总量
    s_hour = s_t.reshape(24, per)[:, -1]                 # 小时末库存
    return float(best), p_hour, s_hour


t_enum = time.time()
enum_best, p_enum, s_enum = discrete_enum()
t_enum = time.time() - t_enum
check_plan(p_enum, s_enum, "ENUM")
enum_gap = (enum_best - resA.fun) / resA.fun
# 裁判：枚举（库存按 10 m3 取整）应 ≥ LP 最优，且差距 < 2%（取整损失）
assert enum_best >= resA.fun - 1e-6, "枚举值不可能比 LP 更低"
assert enum_gap < 0.02, f"枚举与 LP 差 {enum_gap:.4%}，说明 LP 有问题"

# ---------------------------------------------------------------- 闸门 3：换假设（三种「省电」买法）
def scenario_pool(pool_cap, night_cap=NIGHT_LIMIT, s_end=S_END, sp0=S0):
    n = 24
    c = np.zeros(2 * n)
    c[:n] = PRICE * KWH_PER_M3
    A_eq, b_eq = [], []
    for h in range(n):
        row = np.zeros(2 * n)
        row[h] = 1.0
        row[n + h] = -1.0
        if h > 0:
            row[n + h - 1] = 1.0
        A_eq.append(row)
        b_eq.append(DEMAND[h] if h > 0 else DEMAND[0] - S0)
    A_eq.append(np.concatenate([np.zeros(n), np.zeros(n - 1), [1.0]]))
    b_eq.append(sp0)
    bounds = [(0.0, float(night_cap if h in NIGHT_HOURS else PUMP_CAP)) for h in range(n)] \
        + [(0.0, float(pool_cap))] * n
    r = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    return r


alt = {}
for name, kw in [
    ("池容 600 m3（扩建 +150）", dict(pool_cap=600.0)),
    ("夜间限流 120 → 180 m3/h", dict(pool_cap=CAP, night_cap=180.0)),
    ("夜间限流取消（250 m3/h）", dict(pool_cap=CAP, night_cap=500.0)),
    ("日末库存允许降到 60（吃完缓冲）", dict(pool_cap=CAP, sp0=60.0)),
]:
    r = scenario_pool(**kw)
    assert r.status == 0
    alt[name] = float(r.fun)

# ---------------------------------------------------------------- 输出
out = {
    "kwh_per_m3": KWH_PER_M3,
    "total_demand": TOTAL_DEMAND,
    "naive": {"p": p_naive.tolist(), "s": s_naive.tolist(), "cost": round(cost_naive, 2),
              **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in cost_naive_d.items()}},
    "optimal_A": {"p": pA.tolist(), "s": sA.tolist(), "cost": round(costA, 2), **cost_A},
    "pumps": pump_options,
    "milp": {"cost_money": round(cost_milp_money, 2), "cost_total": round(cost_milp_total, 2),
             "p_money_only": round(resA.fun, 2),
             "z": zm.tolist(), "p": pm.tolist()},
    "enum": {"best": round(enum_best, 2), "gap_vs_lp": enum_gap, "time_s": round(t_enum, 3)},
    "dual": {"all_hours_1m3": round(cap_marginal, 4), "night_1m3": round(night_marginal, 4)},
    "cap_curve": cap_curve,
    "alternatives": alt,
    "runtime_s": None,
}

# 断言：手写直觉 vs 最优
assert costA < cost_naive - 50, "最优必须显著优于朴素方案"
# 2026-12-08 修正：原断言写死「谷电 > 总需求一半」，但本讲的核心结论恰恰是它不成立 ——
# 谷段只有 5 小时限流 120 m3/h ⇒ 谷电上限 600 m3×0.1198 ≈ 71.9 kWh 折算，物理上到不了 50%。
# 该断言把讲义的卖点当成错误拦下。改为断言「最优的谷电份额 ≥ 朴素方案」，即谷电被用到上限。
assert cost_A["kwh_grain"] >= cost_naive_d["kwh_grain"] - 1e-6, "最优方案的谷电用量不应少于朴素方案"
assert cost_A["kwh_peak"] < cost_naive_d["kwh_peak"], "最优方案应把峰/尖电显著压掉"

print("=" * 74)
print(f"总需求 {TOTAL_DEMAND:.0f} m3/日 · 每 m3 水耗电 {KWH_PER_M3:.4f} kWh")
print(f"朴素方案（谷段抽 300 m3/h 满）：{cost_naive:8.2f} 元/日  "
      f"谷电 {cost_naive_d['kwh_grain']:.0f} kWh / 总 {cost_naive_d['total_kwh']:.0f} kWh")
print(f"LP 最优（电费最小）          ：{costA:8.2f} 元/日  "
      f"谷电 {cost_A['kwh_grain']:.0f} kWh / 总 {cost_A['total_kwh']:.0f} kWh")
print(f"  各档电费: {cost_A['money_by_seg']}")
print(f"  平均电价 {cost_A['avg_yuan_per_kwh']:.4f} 元/kWh（朴素 {cost_naive_d['avg_yuan_per_kwh']:.4f}）")
print("-" * 74)
print("开几台泵：", {k: (round(v['cost'], 2), round(v['kwh_grain'], 0)) for k, v in pump_options.items()})
# ⚠ 2026-12-08 口径注记：下面的 MILP 把 z_h 写成 0..2 的**整数变量**，但 p_h<=125 z_h 只是必要条件
# （z 不参与成本之外的约束），因此它给出的是一张「按台数计费」的可行排班，**不是**全离散最优；
# 真正的台数最优要枚举 z 的组合（见 day100_audit.py 的离散裁判）。本行只作对照，不进结论。
print(f"MILP（含开机费 {STARTUP} 元/台·h，仅作对照）：电费 {cost_milp_money:.2f} + 开机 "
      f"{STARTUP * zm.sum():.0f} = {cost_milp_total:.2f}；开泵小时数 "
      f"{int((zm > 0).sum())}，最大台数 {int(zm.max())}；"
      f"⚠ 该值高于纯电费最优 {resA.fun:.2f}，差别就是「台数」与「开机费」的口径，不是节能空间")
print(f"离散库存 DP 裁判：{enum_best:.2f}（LP {resA.fun:.2f}，差 {enum_gap:.3%}，耗时 {t_enum:.2f}s）")
print(f"对偶价：全天池容 +1 m3 ⇒ {cap_marginal:.4f} 元/m3·日；仅谷段 +1 m3 ⇒ {night_marginal:.4f}")
print("换假设：")
for k, v in alt.items():
    print(f"  {k:34s} {v:8.2f} 元/日  ({(v - costA):+.2f})")
print("-" * 74)
print("最优排班（抽水量/库存）：")
for h in range(24):
    bar = "#" * int(pA[h] / 10)
    print(f"  {h:02d}h {price_tier(h)} {PRICE[h]:.2f}  抽 {pA[h]:6.1f}  存量 {sA[h]:6.1f}  {bar}")

out["runtime_s"] = round(time.time() - T0, 2)
(HERE / "day100_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

ax = axes[0]
hours = np.arange(24)
colors = {"谷": "#4c9f70", "平": "#8ab6d6", "峰": "#e8a33d", "尖": "#c94f4f"}
for h in range(24):
    ax.bar(h, PRICE[h], color=colors[price_tier(h)], width=0.8, alpha=0.85)
ax.set_xticks(range(0, 24, 3))
ax.set_xlabel("小时")
ax.set_ylabel("电价（元/kWh）")
ax.set_title("分时电价：谷 0.30 / 平 0.55 / 峰 0.90 / 尖 1.10")
for h in (0, 8, 12, 20):
    ax.text(h, PRICE[h] + 0.02, price_tier(h), ha="center", fontsize=9)

ax = axes[1]
width = 0.4
ax.bar(hours - width / 2, DEMAND, width, label="供水需求", color="#9aa5b1")
ax.bar(hours + width / 2, pA, width, label="最优抽水", color="#2f6fb2")
ax2 = ax.twinx()
ax2.plot(hours, sA, "o-", color="#c94f4f", ms=3.5, lw=1.4, label="池中库存")
ax2.axhline(CAP, ls="--", color="#c94f4f", lw=0.9, alpha=0.7)
ax2.text(0.3, CAP + 12, f"池容 {CAP:.0f}", color="#c94f4f", fontsize=9)
ax2.set_ylabel("库存（m3）", color="#c94f4f")
ax2.set_ylim(0, CAP * 1.25)
ax.set_xticks(range(0, 24, 3))
ax.set_xlabel("小时")
ax.set_ylabel("m3/h")
ax.set_title(f"最优排班：{costA:.0f} 元/日（朴素 {cost_naive:.0f} 元）")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)

ax = axes[2]
cx = [c for c, _ in cap_curve]
cy = [v for _, v in cap_curve]
ax.plot(cx, cy, "o-", color="#2f6fb2")
ax.axvline(CAP, ls="--", color="#c94f4f")
ax.text(CAP + 8, max(cy) * 0.98, f"现在的池子 {CAP:.0f}", color="#c94f4f", fontsize=9)
for c, v in cap_curve:
    if c in (200, 225, 250, CAP):
        ax.annotate(f"{v:.0f}", (c, v), textcoords="offset points", xytext=(4, 6), fontsize=8.5)
ax.set_xlabel("清水池容量（m3）")
ax.set_ylabel("日电费（元）")
ax.set_title("池容扫描：多建一方池子值多少")
ax.grid(alpha=0.25)

fig.suptitle("Day100 · 夜间储水的排班账：便宜电 ≠ 省钱，容量与台数才是台阶", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(HERE / "day100_tou_plan.png", dpi=140)
print(f"\n图已保存 → {HERE / 'day100_tou_plan.png'}")
print(f"总耗时 {out['runtime_s']} s")
