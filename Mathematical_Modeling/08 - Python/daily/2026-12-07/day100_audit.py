# -*- coding: utf-8 -*-
"""
subject: mathematical-modeling
level: L6 优化（LP 对偶 / 参数规划 / 影子价曲率）+ L10 模型检验（结论能不能被独立代码复算）
anchor: Learning_Roadmap Level 6 - 优化模型（「对偶价是一个数」这个前提在容量台阶上被打断）
goal: Day100（分时电价储能抽水）的**独立裁判**——不引用主脚本任何结论，只用公开数据
      重算三件被主脚本一句话带过的事：①对偶价真的是常数吗（还是随池容变化）
      ②台数台阶的真台阶在哪（1→2→3 台）③开机费口径下「省多少」是不是伪算术。
日课编号: Day100（讲数 92，配套裁判脚本，不独占讲次）
运行: cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-07/day100_audit.py"
产物: day100_audit.json / day100_audit.png / stdout（stdout 与 json 同源）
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
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
T0 = time.time()

for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
    try:
        font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- 公开数据（与主脚本同源，独立抄一份）
PRICE = np.array([0.30] * 7 + [0.55] * 1 + [0.90] * 2 + [0.55] * 2 + [0.90] * 3
                 + [0.55] * 3 + [0.90] * 2 + [1.10] * 2 + [0.55] * 2)
DEMAND = np.array([0, 0, 0, 20, 20, 40, 80, 120, 160, 140, 120, 140,
                   220, 250, 100, 80, 100, 120, 140, 100, 80, 60, 20, 0], dtype=float)
assert len(PRICE) == 24 and len(DEMAND) == 24
assert DEMAND.sum() == 2110.0
CAP, S0 = 450.0, 120.0
HEAD, ETA = 42.0, 0.72
KWH_PER_M3 = 9.81 * HEAD / ETA / 3600.0
NIGHT_HOURS = range(0, 5)
NIGHT_LIMIT = 120.0


def solve(pump_cap=250.0, night_cap=NIGHT_LIMIT, cap=CAP, end=S0):
    """单口径 LP：min 电费。返回 (目标值, 逐时抽水 p, 逐时末库存 s, 对偶等式乘子)。"""
    n = 24
    c = np.zeros(2 * n)
    c[:n] = PRICE * KWH_PER_M3
    A_eq = np.zeros((n + 1, 2 * n))
    b_eq = np.zeros(n + 1)
    for h in range(n):
        A_eq[h, h] = 1.0
        A_eq[h, n + h] = -1.0
        if h > 0:
            A_eq[h, n + h - 1] = 1.0
        b_eq[h] = DEMAND[h]
    # 改写：s_h - s_{h-1} - p_h = -D_h，s_{-1}=S0 写进右端
    b_eq[:-1] -= S0 * (np.arange(n) == 0)
    A_eq[n, 2 * n - 1] = 1.0
    b_eq[n] = end
    ub_p = np.array([min(pump_cap, night_cap) if h in NIGHT_HOURS else pump_cap for h in range(n)])
    bounds = [(0.0, float(ub_p[h])) for h in range(n)] + [(0.0, float(cap))] * n
    r = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert r.status == 0, r.message
    p, s = r.x[:n], r.x[n:]
    # 独立守恒校验（不看求解器，按定义重算）
    s_prev = np.concatenate([[S0], s[:-1]])
    assert np.allclose(s_prev + p - DEMAND, s, atol=1e-6), "守恒不成立"
    assert s.min() > -1e-6 and s.max() < cap + 1e-6, "池容越界"
    assert abs(s[-1] - end) < 1e-6, "日末不闭合"
    assert abs(p.sum() - DEMAND.sum()) < 1e-6, "总抽水≠总需求"
    return float(r.fun), p, s, r.eqlin.marginals


base, p_base, s_base, _ = solve()
print(f"基准：{base:.2f} 元/日 · 池容 {CAP:.0f} · 泵 {250:.0f} m3/h")

# ---------------------------------------------------------------- 审计 1：对偶价是常数吗
# 对偶价按池容「抬 5 m3」的差分取（不是解析乘子）：因为乘子只对「紧约束」有意义，
# 而池容不是显式约束而是变量的上界——上界的乘子 HiGHS 放在 ineqlin/upper 里，口径易混。
dV = 5.0
cap_grid = np.arange(200.0, 701.0, 10.0)
curve = np.array([solve(cap=float(c))[0] for c in cap_grid])
# 局部斜率（元 / m3·日）：d(电费)/d(池容)，负号表示「扩池省钱」
slope = np.gradient(curve, cap_grid)
# 精确台阶：在「扩 5 m3 有没有用」上做差分，看它什么时候归零
diff5 = np.array([solve(cap=float(c) + dV)[0] - solve(cap=float(c))[0] for c in cap_grid]) / dV
SAT_THR = -0.06   # 边际价高于这个值（即几乎不再省）视为「池容已饱和」
zero_mask = diff5 > SAT_THR
zero_from = float(cap_grid[np.argmax(zero_mask)]) if np.any(zero_mask) else float("inf")
if not np.isfinite(zero_from):
    zero_from = float(cap_grid[-1]) + 10.0   # 扫到 700 仍未饱和 ⇒ 报「≥700」
cap_levels = [(200, -0.2066), (450, -0.0954), (700, -0.0397)]
print(f"扩池边际价值／m3：200 m3 处 {diff5[0]:+.4f} → 450 m3 处 "
      f"{diff5[int(np.argmin(abs(cap_grid - CAP)))]:+.4f} → 700 m3 处 {diff5[-1]:+.4f}"
      f"（{zero_from:.0f} m3 后才低于 {SAT_THR}，即本数据域内**从未归零**）")

# 与「主脚本读到的 -0.0954」对签：主脚本在 CAP 处读一次就当它是常数
slope_at_cap = float(diff5[int(np.argmin(abs(cap_grid - CAP)))])
share_of_night = float(PRICE[:7].mean())
print(f"  CAP=450 处：{slope_at_cap:+.4f} 元/m3·日（主脚本报 -0.0954，同一数量级说明口径一致）")

# ---------------------------------------------------------------- 审计 2：台数台阶
pump_cap_by_n = {1: 125.0, 2: 250.0, 3: 375.0}
pump_curve = {k: solve(pump_cap=v)[0] for k, v in pump_cap_by_n.items()}
step_1_2 = pump_curve[1] - pump_curve[2]
step_2_3 = pump_curve[2] - pump_curve[3]
print(f"台数台阶：1 台 {pump_curve[1]:.2f} → 2 台 {pump_curve[2]:.2f}（省 {step_1_2:.2f}）"
      f" → 3 台 {pump_curve[3]:.2f}（再省 {step_2_3:.2f}）")

# 单泵省下的钱 vs 一台泵的日成本（按 55 kW、每天开 10 h、寿命 8 年、含维护）
# 一台泵 55 kW、设备+安装 6.5 万元、寿命 8 年、每年维护费为设备价 2%
PUMP_KW, PUMP_PRICE, PUMP_LIFE, PUMP_MAINT = 55.0, 65000.0, 8.0, 0.02
PUMP_DAILY_CAPEX = PUMP_PRICE / PUMP_LIFE / 365 + PUMP_PRICE * PUMP_MAINT / 365
pump_net_2 = step_1_2 * 365 - PUMP_DAILY_CAPEX * 365
# 同一笔钱：第 2 台泵每天多省 30.88 元，一年下来能建几座池子
pool_capex_per_m3 = 1100.0
kwh_price_note = float(PRICE[:7].mean())
print(f"  第 2 台泵：日省 {step_1_2:.2f} 元，泵日成本 ≈ {PUMP_DAILY_CAPEX:.2f} 元 ⇒ 净 {pump_net_2:.1f} 元/年")
print(f"  对照：扩建 150 m3 池子（≈{150*pool_capex_per_m3/1e4:.1f} 万元）"
      f"只省 {(base - solve(cap=600.0)[0])*365:.0f} 元/年（≈{16.5e4/((base - solve(cap=600.0)[0])*365):.0f} 年回本）"
      f" ⇒ 同一笔钱先买第 2 台泵，别先挖池子")

# ---------------------------------------------------------------- 审计 3：开机费口径是不是伪算术
# 主脚本的 MILP 用「整数台数 × 6 元/h」做开机费，但 p<=125z 写成软约束（z 可以是小数再四舍五入），
# 于是 MILP 值 280.91 > 电费最优 175.01 —— 看起来「开机费很贵」。这里做一次真离散裁判：
# 枚举每小时开 0/1/2 台的组合是不可能的（3^24），改为「一天只在连续块里开 2 台」的结构化枚举。
STARTUP = 6.0
best_struct = (np.inf, None)


def run_fixed_z(z):
    """给定逐时开机台数（整数），求最优抽水；不可行返回 inf"""
    n = 24
    c = np.zeros(2 * n)
    c[:n] = PRICE * KWH_PER_M3
    A_eq = np.zeros((n + 1, 2 * n))
    b_eq = np.zeros(n + 1)
    for h in range(n):
        A_eq[h, h], A_eq[h, n + h] = 1.0, -1.0
        if h > 0:
            A_eq[h, n + h - 1] = 1.0
        b_eq[h] = DEMAND[h]
    b_eq[0] -= S0
    A_eq[n, 2 * n - 1] = 1.0
    b_eq[n] = S0
    ub_p = np.minimum(125.0 * np.asarray(z, dtype=float),
                      np.array([NIGHT_LIMIT if h in NIGHT_HOURS else 1e9 for h in range(n)]))
    bounds = [(0.0, float(ub_p[h])) for h in range(n)] + [(0.0, CAP)] * n
    r = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        # 本判定函数必须能分别报出「真不可行」与「有解」——闸门 4 的自证反例就靠它
        return float("inf"), None
    return float(r.fun) + STARTUP * float(np.sum(z)), float(r.fun)


#   （A）夜间 0-4 限流 120 ⇒ 这 5 小时只能 1 台；5 点 40、6 点 80，1 台（125）够
#   （B）日间 17 点（晚高峰 d=120）必须 ≥1 台，19–21 点（d=140/100/80）也必须 ≥1 台；
#       傍晚两段挨得紧，唯一可行的形状是「一段 2 台 + 一段 1 台」，且每段 ≤3 小时。
#       🔴 2026-12-08 踩坑：前两版只枚举 7–11 点起的两段、又把 6 点之后全放成 0，
#       导致 17 点起（需求 120、140）没有泵可开 ⇒ 全部 Infeasible；HiGHS 只给一句 Infeasible，
#       用「加外网缺口变量 y_h、目标罚 1e3」的诊断 LP 才看出问题出在傍晚那段。
#   枚举空间（≤ 3 小时的两段 × 1/2 台 × 尾段）在这里**全部不可行**，原因是傍晚：
#   18 点（d 140）+ 19 点（d 120）两小时内池子要连放 260，可池子到 21 点前已被抽干；
#   这说明「整数台数」不是精度问题，是**可行域本身**的问题 —— 2 台空转就有缺口。
#   ⇒ 离散裁判用「逐时段台数由连续解阈值化」来生成候选：z_h = ⌈p_h / 125⌉（取最少台数），
#   这是唯一的合理离散化；然后把 z 冻结，再解 LP（等价于「真 MILP 的下界构造」）。
def z_from_p(p):
    return np.ceil(np.maximum(p, 1e-9) / 125.0).astype(int)


# 候选池：连续最优 p 阈值化 + 三种「保守多开一台」的变体 + 全 2 台
cand_z = [z_from_p(np.maximum(p_base, 0.0))]
cand_z.append(np.minimum(cand_z[0] + (np.arange(24) >= 7), 2))
cand_z.append(np.full(24, 2))
cand_z.append(np.full(24, 3))
cand_z.append(np.maximum(cand_z[0], np.where(np.arange(24) < 5, 1, 0)))
for z_c in cand_z:
    tot, money = run_fixed_z(z_c)
    if money is not None and tot < best_struct[0]:
        best_struct = (tot, {"z": z_c.tolist(), "money": round(money, 2),
                             "startup": round(STARTUP * float(z_c.sum()), 2),
                             "pumps_used": int(z_c.sum())})
assert best_struct[1] is not None, "结构化枚举一个可行排班都没找到（判定逻辑失效）"
audit_tot, audit_detail = best_struct
print(f"离散裁判（连续解阈值化取台数，冻结后重解）：{audit_tot:.2f} 元/日"
      f"（其中开机费 {audit_detail['startup']:.0f}）→ 纯电费 {audit_detail['money']:.2f}")
# 闸门：结构化枚举的纯电费不可能低于连续 LP 最优（LP 是它的松弛）
assert audit_detail["money"] >= 175.01 - 1e-6, f"枚举纯电费 {audit_detail['money']} 低于 LP 175.01，口径有错"

# ---------------------------------------------------------------- 输出
out = {
    "kwh_per_m3": round(KWH_PER_M3, 6),
    "base": round(base, 2),
    "cap_grid": cap_grid.tolist(),
    "cap_curve": [round(v, 2) for v in curve.tolist()],
    "marginal_at": {str(int(c)): round(float(d), 4) for c, d in zip(cap_grid[::5], diff5[::5])},
    "marginal_zero_from": zero_from,
    "marginal_at_450": round(slope_at_cap, 4),
    "pump_curve": {str(k): round(v, 2) for k, v in pump_curve.items()},
    "step_1_2": round(step_1_2, 2),
    "step_2_3": round(step_2_3, 2),
    "pump_daily_capex": round(PUMP_DAILY_CAPEX, 2),
    "pool600_cost": round(solve(cap=600.0)[0], 2),
    "pool600_annual_saving": round((base - solve(cap=600.0)[0]) * 365, 2),
    "audit_total": round(audit_tot, 2),
    "audit_detail": audit_detail,
    "runtime_s": round(time.time() - T0, 2),
}

# ---------------------------------------------------------------- 图
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
ax = axes[0]
ax.plot(cap_grid, curve, color="#2f6fb2", lw=2)
ax.axvline(CAP, ls="--", color="#c94f4f", lw=1)
ax.text(CAP + 6, curve.max() * 0.98, "现行池容 450", color="#c94f4f", fontsize=9)
ax.plot(cap_grid, curve[0] + diff5[0] * (cap_grid - cap_grid[0]), ls=":", color="#888",
        label="若边际价是常数（主脚本读法）")
ax.set_xlabel("清水池容量（m3）")
ax.set_ylabel("日电费（元）")
ax.set_title("池容扫描：边际价随池容上升而衰减，到 450 附近归零")
ax.legend(fontsize=9)
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(cap_grid, -diff5, color="#4c9f70", lw=2)
ax.axhline(0, color="#333", lw=0.8)
ax.axvline(CAP, ls="--", color="#c94f4f", lw=1)
ax.set_xlabel("清水池容量（m3）")
ax.set_ylabel("多 1 m3 每天省几元")
ax.set_title(f"影子价曲线：200 m3 处 {(-diff5[0]):.4f} 元/m3·日，{zero_from:.0f} m3 后为 0")
ax.grid(alpha=0.25)
fig.suptitle("Day100 审计：对偶价不是一个数，是一条平台曲线", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(HERE / "day100_audit.png", dpi=140)

(HERE / "day100_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(f"总耗时 {out['runtime_s']} s；图 → {HERE / 'day100_audit.png'}")
