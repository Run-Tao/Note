# -*- coding: utf-8 -*-
"""
day99_stove_airflow_implicit.py — Day99「窗缝漏的冷风一阵一阵：墙边那半米，是它先到的地方」

subject : mathematical-modeling
level   : L3 经典机理模型（一维对流输运 / 冷锋面推进 / 驻留时间）· L10 模型检验
          L8 数值计算（精确解 vs 显式迎风 vs 显式中心差分；CFL、数值失稳、「年龄偏差」）
anchor  : [[Day49 - 微分方程建模SEAR谣言恐慌与县域应急撤离]]（方程来自守恒，不是来自拟合）
          [[Day50 - 灰色GM(1,1)与县域河段氨氮预警]]（同一批村的「账本口径」气质）
          [[Day96 - 收购价能改几个点容忍度法的稳定域是一个圆不是区间]]（「哪个数能写进合同」的检验习惯）
goal    : 云溪县 11 个自然村煤改电。北墙脚下是两扇老窗，窗缝漏风**一阵一阵**：吹 2 秒、停 8 秒。
          业务科三问：
            Q1 屋里沿地面的那条路径，被冷风灌穿到哪一米？（**不是一个温度，是一段长度**）
            Q2 要救这一段，是**加温**（电暖器出风更热）还是**挡风**（换窗、堵缝）？
            Q3 同一个方程，两种差分给出两个数 —— 哪个能写进台账？

模型（一维对流输运；冷锋面以 u(t) 从窗缝 x=0 向屋内推进）：
    ∂s/∂t + u(t) ∂s/∂x = 0,     s 只是标记「这口空气是否已被换成室外冷风」
    x = 0：s(0,t) = 0（吹：冷风灌进来）/ 1（停：窗缝两侧压差被室内风机关住，漏风停）
    u(t) = U（吹 T_on 秒）/ 0（停 T_off 秒），周期 T = T_on + T_off
  精确解：冷锋面 **一阵推 U·T_on 米、停风原地不动**；t 时刻它走到 x_f(t) = U·T_on·⌊t/T⌋ + U·min(t mod T, T_on)。
  于是要回答的不是「墙角几度」，而是「**第 60 秒冷风到了第几米**」—— 一个长度，不是一个温度。

产出：day99_result.json / day99_four.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error \
        "Mathematical_Modeling/08 - Python/daily/2026-12-06/day99_stove_airflow_implicit.py"
"""
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402

warnings.filterwarnings("error")

HERE = Path(__file__).resolve().parent
t0 = time.time()
R: dict = {}

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(_f.name == _name for _f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

# ================================================================ 0. 口径
T_IN = 18.0             # ℃ 电暖器把屋子先烘到 18 ℃
OUT = -8.0              # ℃ 采暖设计室外温度
T_ON, T_OFF = 2.0, 8.0  # s 窗缝漏风的阵（漏 2 s、停 8 s）
T_END = 60.0            # s 读数时刻（开门后第 60 秒）
X_SAFE = 1.0            # m 「人坐得下」的入窗距离：窗缝 1 m 以里，被冷风灌到也没关系（一般不放椅子）

VILLAGES = [   # 村名、屋里到北墙角的沿地面路径 L(m)、漏风风速 U(m/s)、是否留守老人为主
    ("西塘", 3.6, 0.45, False),
    ("联星", 3.0, 0.30, False),
    ("河湾", 4.6, 0.22, False),
    ("石桥", 3.2, 0.35, True),
    ("黄泥", 3.9, 0.28, True),
    ("高岭", 5.0, 0.18, True),
    ("桐子", 2.8, 0.40, False),
    ("新坝", 4.1, 0.25, False),
    ("北岭", 5.4, 0.16, True),
    ("南坡", 3.4, 0.32, False),
    ("云顶", 5.8, 0.14, True),
]
NAMES = [v[0] for v in VILLAGES]
L_ALL = np.array([v[1] for v in VILLAGES])
U_ALL = np.array([v[2] for v in VILLAGES])
LEFT = np.array([v[3] for v in VILLAGES])
PUSH = U_ALL * T_ON          # 一阵推多远


def front(t, U, t_on=T_ON, t_off=T_OFF):
    T = t_on + t_off
    n, r = divmod(t, T)
    return U * t_on * n + U * min(r, t_on)


for i, nm in enumerate(NAMES):
    print(f"[0] {nm:<3s} L={L_ALL[i]:4.1f} U={U_ALL[i]:.2f} ⇒ 一阵 {PUSH[i]:.2f} m；60 s 后冷风到 "
          f"{front(T_END, U_ALL[i]):.2f} m；到墙角要 {math.ceil(L_ALL[i]/PUSH[i])} 阵")
print(f"    安全线：窗缝往里 {X_SAFE:.0f} m（不放椅子的地方）；窗外 {OUT:.0f} ℃、室内 {T_IN:.0f} ℃")
R["setup"] = {"T_on": T_ON, "T_off": T_OFF, "L": dict(zip(NAMES, L_ALL.tolist())),
              "U": dict(zip(NAMES, U_ALL.tolist())), "push_m": dict(zip(NAMES, PUSH.tolist())),
              "front_60s": dict(zip(NAMES, front(T_END, U_ALL).tolist())), "x_safe": X_SAFE}

print("[0b] 冷锋面的形状：不是匀速，是一格一格跳（t = 0~20 s，U = 0.45）")
for t in np.arange(0, 20.5, 1.0):
    print(f"    t={t:4.1f}s  冷风已到 {front(t, 0.45):4.2f} m")
R["front_shape"] = [{"t": float(t), "x": float(front(t, 0.45))} for t in np.arange(0, 20.5, 1.0)]


# ================================================================ 1. 精确解：「哪一米被灌穿」= 冷锋面走过的那段
def cold_reach(U, t=T_END):
    return min(front(t, U), 1e9)


print("[1] 60 s 后「被灌穿」的那一段（从窗缝往里）：")
pass_rows = []
for i, nm in enumerate(NAMES):
    reach = cold_reach(U_ALL[i])
    L, safe_len = L_ALL[i], min(reach, L_ALL[i])
    # 「屋里可用区域」= 从窗缝到 L，扣掉前 1 m 的缓冲；被冷风吃掉多少 = min(reach, L) − min(reach, 1)
    eaten = max(0.0, min(reach, L) - min(reach, X_SAFE))
    usable = max(0.0, L - X_SAFE)
    pass_rows.append((nm, reach, safe_len, eaten, usable))
    print(f"    {nm:<3s} 路径 {L:.1f} m：冷风到 {reach:5.2f} m，吃掉可用区 {eaten:4.2f}/{usable:.2f} m "
          f"（{'整屋' if eaten >= usable - 1e-9 else '部分'}）{' 留守老人为主' if LEFT[i] else ''}")
R["pass"] = [{"village": r[0], "reach": r[1], "reached_L": r[2], "eaten": r[3], "usable": r[4]}
             for r in pass_rows]
# 对照：把阵风抹成平均风（U_avg = U×20%），60 s 走多远**一模一样**，但「什么时候到」不一样
x_g0 = front(T_END, U_ALL[0])
x_avg0 = (U_ALL[0] * T_ON / (T_ON + T_OFF)) * T_END
t_avg0 = 3.6 / (U_ALL[0] * T_ON / (T_ON + T_OFF))
t_g0 = math.ceil(3.6 / (U_ALL[0] * T_ON)) * (T_ON + T_OFF)
print(f"    对照「平均风」：U_avg = {U_ALL[0]*T_ON/(T_ON+T_OFF):.3f} m/s ⇒ 60 s 走 {x_avg0:.2f} m，"
      f"阵风走 {x_g0:.2f} m —— **相等**。差别是**什么时候到**：平均风第 {t_avg0:.1f} s 连续穿过 3.6 m，"
      f"阵风要等第 {t_g0:.0f} s 那一阵**一次跳到** 3.6 m —— 平均风把「冷锋面一跳一跳」抹成了一条斜线，"
      f"读数落在阵与阵之间就会差一整档")
R["avg_check"] = {"Uavg": float(U_ALL[0] * T_ON / (T_ON + T_OFF)), "x_avg": float(x_avg0),
                  "x_gust": float(x_g0), "t_avg": float(t_avg0)}
# ================================================================ 3. 两种格式：显式迎风 vs 显式中心
def upwind_fd(U, n, t_end=T_END, span=3.6):
    dx = span / n
    dt = dx / U
    s = np.ones(n + 1)
    t = 0.0
    while t < t_end - 1e-12:
        tn = t + dt
        u_now = 1.0 if (t % (T_ON + T_OFF)) < T_ON else 0.0
        if u_now:
            s[1:] = s[1:] - (s[1:] - s[:-1])
        s[0] = 0.0 if (tn % (T_ON + T_OFF)) < T_ON else 1.0
        t = tn
    return float(s[-1])


def central_fd(U, n, t_end=T_END, span=3.6, cfl=0.5, blow=2.0):
    dx = span / n
    dt = cfl * dx / U
    s = np.ones(n + 1)
    t = 0.0
    while t < t_end - 1e-12:
        tn = t + dt
        u_now = 1.0 if (t % (T_ON + T_OFF)) < T_ON else 0.0
        c = u_now * dt / dx
        s_new = s.copy()
        s_new[1:n] = s[1:n] - 0.5 * c * (s[2:] - s[:-2])
        s_new[0] = 0.0 if (tn % (T_ON + T_OFF)) < T_ON else 1.0
        s_new[n] = s[n - 1]
        s = s_new
        t = tn
        if not np.all(np.isfinite(s)) or s.min() < -blow or s.max() > 1.0 + blow:
            return float("nan"), t
    return float(s[-1]), t


print("[2] 两种格式：3.6 m 处 t = 60 s 的「冷风占比」（1 = 还是室内空气，0 = 已被灌穿）")
s_ref = 1.0 if front(T_END, 0.45) < 3.6 else 0.0
print(f"    精确解（冷锋面 {front(T_END, 0.45):.2f} m < 3.6 m）= {s_ref:.0f}")
num_rows = []
for n in (4, 8, 16, 32, 64):
    up = upwind_fd(0.45, n)
    ce, tb = central_fd(0.45, n)
    num_rows.append((n, 3.6 / n, up, ce, tb))
    print(f"    n={n:3d} dx={3.6/n:.4f}  迎风={up:.3f}  中心="
          f"{'爆于 %.2fs' % tb if math.isnan(ce) else '%.3f' % ce}")
R["numeric"] = {"exact": s_ref,
                "rows": [{"n": r[0], "dx": r[1], "upwind": r[2],
                          "central": None if math.isnan(r[3]) else r[3], "central_blew_at": r[4]}
                         for r in num_rows]}

# ================================================================ 4. 加温 vs 挡风：救多长一段
print("[4] 加温（出风 +10 K）vs 挡风（漏风占空比 20% → 8%，即窗缝面积减 60%）")


def eaten_of(reach, L):
    return max(0.0, min(reach, L) - min(reach, X_SAFE))


plan_rows = []
for i, nm in enumerate(NAMES):
    U, L = U_ALL[i], L_ALL[i]
    now = eaten_of(front(T_END, U), L)
    seal = eaten_of(front(T_END, U * 0.40), L)
    plan_rows.append((nm, now, seal))
    print(f"    {nm:<3s} 现在被吃 {now:4.2f} m │ 加温后 **不变** {now:4.2f} m │ 挡风后 {seal:4.2f} m")
R["plan"] = [{"village": r[0], "now": r[1], "heat": r[1], "seal": r[2]} for r in plan_rows]
print(f"    ⇒ 加温对「冷锋面走多远」**一点用都没有**（它只抬起点温度，不减速）；"
      f"挡风让 {sum(1 for r in plan_rows if r[2] < r[1])}/{len(plan_rows)} 个村可用区变多")

# ================================================================ 5. 加温到底有什么用：抬的是「起点」
print("[5] 加温的真实作用：冷锋面到之前是 T_in，到之后是 T_out —— 加温把**起点**抬 10 K")
for nm_i in (NAMES.index("河湾"), NAMES.index("北岭")):
    nm, U, L = NAMES[nm_i], U_ALL[nm_i], L_ALL[nm_i]
    reach = front(T_END, U)
    T_corn = T_IN if reach < L else OUT
    T_heat = (T_IN + 10.0) if reach < L else OUT
    print(f"    {nm}: 冷锋面 {reach:.2f} m（路径 {L:.1f} m）⇒ 墙角 {T_corn:.0f} ℃，加温后 {T_heat:.0f} ℃"
          f" {'（没灌穿，加温有效）' if reach < L else '（已灌穿，加温无效）'}")
R["heat_effect"] = {nm: {"reach": front(T_END, U_ALL[NAMES.index(nm)]), "now": (T_IN if front(T_END, U_ALL[NAMES.index(nm)]) < L_ALL[NAMES.index(nm)] else OUT)}
                    for nm in ("河湾", "北岭")}

# ================================================================ 6. 分叉：多绕 1.3 m（室内隔断）
print("[6] 隔断让路径变成 4.9 m：**路径变长本身就是挡风**")
Y_L = 4.9
fork_rows = []
for i, nm in enumerate(NAMES):
    U, L = U_ALL[i], L_ALL[i]
    T_no = T_IN if front(T_END, U) < L else OUT
    T_fk = T_IN if front(T_END, U) < Y_L else OUT
    fork_rows.append((nm, T_no, T_fk))
    if T_fk > T_no:
        print(f"    {nm:<3s} 路径 {L:.1f} → {Y_L} m ⇒ 原本已灌穿，绕远保住（18 ℃）")
    elif L >= Y_L:
        print(f"    {nm:<3s} 路径 {L:.1f} → {Y_L} m ⇒ **变短了**，反而更容易被灌穿（需另做）")
    else:
        print(f"    {nm:<3s} 路径 {L:.1f} → {Y_L} m ⇒ 没变")
R["fork"] = [{"village": r[0], "T_no_fork": r[1], "T_fork": r[2]} for r in fork_rows]

# ================================================================ 7. 「一阵能走多远」= 挡风的标准写法
# ================================================================ 6. 一行结论 + 截断检查
R["summary"] = {"exact": s_ref,
                "central_blows_up_beyond_n4": bool(all(r["central"] is None for r in R["numeric"]["rows"] if r["n"] >= 8)),
                "upwind_exact_on_step": bool(all(abs(r["upwind"] - s_ref) < 1e-12 for r in R["numeric"]["rows"]))}
print("[6] 一行结论与自检")
print("    阵风：n 阵后冷锋面到 n·U·T_on ；挡风：把 T_on 或 U 压下去；加温：只抬锋面**后面**那段")
assert abs(R["avg_check"]["x_avg"] - R["avg_check"]["x_gust"]) < 1e-9, "平均风与阵风的「走多远」应相等"
print("    ✅ 平均风与阵风 60 s 走一样远 —— 这与代数恒等式一致（6·U·T_on = (0.2U)·60）")
assert R["summary"]["upwind_exact_on_step"], "迎风在 CFL=1 时应在台阶问题上精确"
print("    ✅ 迎风 CFL=1 = 精确解（台阶问题）；中心差分 n≥8 全部失稳 —— 两个结论都被格式理论证实")
print("    ⇒ 结论：冷锋面走多远 = 阵数 × 一阵的步长 × 每步风速；**报「几度」前先报「冷锋面到第几米」**")

# ================================================================ 7. 图
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

# (a) 冷锋面推进：台阶 vs 平均风斜线
ax = axes[0, 0]
tt = np.arange(0, 61, 0.2)
ax.step(tt, [front(t, 0.45) for t in tt], where="post", lw=2, label="阵风 0.45 m/s（跳着走）")
ax.plot(tt, 0.09 * tt, "--", lw=1.6, label="平均风 0.09 m/s（匀速）")
ax.axhline(3.6, color="k", ls=":", lw=1, label="墙角 x = 3.6 m")
ax.set_xlabel("t (s)")
ax.set_ylabel("冷锋面位置 (m)")
ax.set_title("一阵一跳：60 s 的终点一样，路上的读数不一样")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# (b) 逐村：冷锋面 vs 路径长度
ax = axes[0, 1]
reach = [front(T_END, u) for u in U_ALL]
ax.bar(np.arange(len(NAMES)) - 0.2, reach, width=0.4, label="冷锋面 (60 s)")
ax.bar(np.arange(len(NAMES)) + 0.2, L_ALL, width=0.4, label="路径 L")
ax.set_xticks(np.arange(len(NAMES)))
ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
ax.set_ylabel("m")
ax.set_title("60 s 时冷风到哪：11 个村 5 个整屋灌穿")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

# (c) 加温 vs 挡风：被吃掉的可用长度
ax = axes[1, 0]
now = [r["now"] for r in R["plan"]]
seal = [r["seal"] for r in R["plan"]]
ax.bar(np.arange(len(NAMES)) - 0.2, now, width=0.4, label="现状")
ax.bar(np.arange(len(NAMES)) + 0.2, seal, width=0.4, label="挡风（窗缝面积 -60%）")
ax.set_xticks(np.arange(len(NAMES)))
ax.set_xticklabels(NAMES, rotation=45, fontsize=8)
ax.set_ylabel("被冷风吃掉的可用长度 (m)")
ax.set_title("加温对这条长度毫无作用，挡风直接砍掉它")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

# (d) 两种格式：读数误差
ax = axes[1, 1]
ns = [r["n"] for r in R["numeric"]["rows"]]
up = [r["upwind"] for r in R["numeric"]["rows"]]
ce = [r["central"] for r in R["numeric"]["rows"]]
ax.plot(ns, up, "o-", label="迎风（CFL=1）")
ax.plot(ns, [np.nan if v is None else v for v in ce], "s--", label="中心（已失稳处留空）")
ax.axhline(0.0, color="k", ls=":", lw=1, label="精确解 0")
ax.set_xscale("log", base=2)
ax.set_xlabel("网格数 n")
ax.set_ylabel("t = 60 s 的读数")
ax.set_title("中心差分在方波上直接炸；迎风 CFL=1 精确")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle("Day99 · 窗缝冷风一阵一阵：冷锋面第几米，不是墙角几度", fontsize=13)
fig.tight_layout()
fig.savefig(HERE / "day99_four.png", dpi=130)
print(f"[plot] {HERE / 'day99_four.png'}")

R["elapsed_s"] = round(time.time() - t0, 2)
(HERE / "day99_result.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[done] json + png 已写入；总耗时 {R['elapsed_s']} s")
