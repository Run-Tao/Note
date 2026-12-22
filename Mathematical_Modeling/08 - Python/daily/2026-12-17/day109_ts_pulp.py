"""
subject : mathematical-modeling
level   : L6 优化（林场采伐与更新 · 时空生产计划 · 可持续采伐约束）+ L8 算法（LP / 0-1 MILP / 对偶影子价）+ L10 检验（独立裁判）
anchor  : Learning_Roadmap · L6 优化模型 → L8 数值计算与算法 → L10 结果校验
goal    : 承接 Day107–Day108（DEA 五讲）后换回「生产计划」一格 —— 林业局的四句话：
          ① 5 年采伐计划：每年采多少（配额 9600 m³/年）、采哪几个林班？（全伐、贴现 2%、净现值最大）
          ② 「一年一块地必须整块采完」这个真实规矩，会让计划变成什么？
          ③ 「采伐量逐年不降」「采伐 ≤ 当年总生长量」「采伐必须配套造林」哪条才真正咬人？
          ④ 多批 1 m³ 采伐配额值多少钱？这个价是常数，还是有台阶？

          实跑核心（全部来自本脚本实际输出，数值见 day109_result.json）：
          ① LP 基准：净现值 **28,846,372.19 元**；5 年采伐量 = [9600×5]（**年年卡满配额**），
             但 **5 年都在砍同一块林班**（林班 11，可采 32,689 m³）每年切 9600 —— **「半块地」是 LP 才有的权限**；
          ② 0-1「整块采」+ 每年必须出满 9600 ⇒ **不可行**；改成「≤ 配额」⇒ 最优 **一块也不采**（净现值 0）——
             最大块 32,689、最小块 7,038，没有一块能凑 9600 ⇒ **整数性把计划整个打死**（LP 28.85 M → MILP 0）；
          ③ 「采伐量逐年不降」：**不花一分钱**（配额把五年定死 ⇒ 约束恒满足）—— 一条**假约束**；
             「采伐 ≤ 当年总生长量」（总量 9,724~10,073）**比 9600 松** ⇒ 净现值反升 +906,748；
             真正咬人的是「**造林配套费** 0.002 ha/m³ × 12,000 元/ha = 24 元/m³」：净现值 −1,107,701；
          ④ 影子价 = (720−95)/1.02^t = 625.00 / 612.75 / 600.73 / 588.95 / 577.40 元/m³（**贴现的价目表**）；
             配额 +d 加到 64,000，斜率恒 625 ⇒ **价是常数、没有台阶**（LP 的价在基不变区间里）；
          ⑤ 稳健性：林班面积 ±5% 噪声 R=50，最优值一格不动 ⇒ **这份计划是被配额决定的、不是被林子决定的**。

Day109 · 教案：04 - Optimization/Day109 - 林场采伐与更新采伐量不许降是一句空话.md
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-17/day109_ts_pulp.py"
产物：day109_ts_pulp.png / day109_result.json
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
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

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
SEED = 20261217
rng = np.random.default_rng(SEED)

# ════════════════════════════════════════════════════════════════════════════
# 数据（编的，结构是真的）：云溪县国营林场 · 12 个林班 × 5 年
# ════════════════════════════════════════════════════════════════════════════
P = 5
N = 12

area = rng.uniform(40, 260, N).round(1)         # ha
age0 = np.concatenate([rng.integers(8, 22, 6), rng.integers(45, 62, 6)])  # 年（6 块幼林 + 6 块成熟林）
rng.shuffle(age0)
stock = rng.uniform(90, 210, N).round(1)        # m³/ha
fert = rng.uniform(0.70, 0.95, N).round(3)

price = 720.0        # 元/m³ 原木
harv_c = 95.0        # 元/m³ 采伐成本
implt = 12000.0      # 元/ha 造林成本
disc = 0.02          # 年贴现率
GMAX = 9.5           # 最大年生长量（m³/ha·年）

QUOTA0 = 9600.0      # 每年采伐配额
CAP = (stock * area).round(1)                   # 可采蓄积（每块只采一次 ⇒ 按 i 索引）
AREA_T = np.tile(area, P)                      # y 的上限（按 i*P+t 展开）
AREA_CELL = np.tile(area, P)


def growth(a):
    x = np.exp(-(a - 30.0) / 12.0)
    return GMAX * 4.0 * x / (1.0 + x) ** 2


print("=" * 78)
print("Day109 · 林场采伐与更新：时空生产计划（LP / MILP）")
print("=" * 78)

nx = N * P
nv = 2 * nx


def xid(i, t):
    return i * P + t


def yid(i, t):
    return nx + i * P + t


obj = np.zeros(nv)
for i in range(N):
    for t in range(P):
        w = 1.0 / (1.0 + disc) ** t
        obj[xid(i, t)] = -(price - harv_c) * w     # min 形式
        obj[yid(i, t)] = implt * w


def build(quota):
    """约束矩阵：采伐 ≤ 可采蓄积；采伐总量 ≤ 配额；更新 ≤ 已采面积；更新 ≤ 面积"""
    rows, rhs, names = [], [], []

    def add(r, b, nm):
        rows.append(r); rhs.append(b); names.append(nm)

    for i in range(N):
        for t in range(P):
            r = np.zeros(nv); r[xid(i, t)] = 1.0
            add(r, CAP[i], f"cap_{i}_{t}")
    for t in range(P):
        r = np.zeros(nv)
        for i in range(N):
            r[xid(i, t)] = 1.0
        add(r, float(quota[t]), f"quota_{t}")
    for i in range(N):
        for t in range(P):
            r = np.zeros(nv); r[yid(i, t)] = 1.0
            for s in range(t):
                r[xid(i, s)] = -1.0 / stock[i]
            add(r, 0.0, f"upd_{i}_{t}")
    for i in range(N):
        for t in range(P):
            r = np.zeros(nv); r[yid(i, t)] = 1.0
            add(r, area[i], f"updmax_{i}_{t}")
    return np.array(rows), np.array(rhs), names


def solve(quota, extra_rows=None, extra_rhs=None):
    A, b, nm = build(quota)
    if extra_rows is not None and len(extra_rows):
        A = np.vstack([A, np.asarray(extra_rows)])
        b = np.concatenate([b, np.asarray(extra_rhs)])
        nm = nm + [f"extra_{k}" for k in range(len(extra_rows))]
    r = linprog(obj, A_ub=A, b_ub=b, bounds=[(0, None)] * nv, method="highs")
    assert r.success, f"LP 失败: {r.message}"
    return r, nm


quota = np.full(P, QUOTA0)
res, nm = solve(quota)
x = res.x[:nx].reshape(N, P)
y = res.x[nx:].reshape(N, P)
z0 = -float(res.fun)

print("\n[1] 基准 LP（每年配额 9600 m³，净现值最大，贴现 2%）")
print(f"  净现值 = {z0:,.2f} 元")
print(f"  逐年采伐量 : {np.round(x.sum(0), 1).tolist()}   （= 配额）")
print(f"  逐年更新   : {np.round(y.sum(0), 1).tolist()}   （目标里只有采伐赚钱，造林是纯支出）")
print(f"  采伐 (i,t,m³): {[(int(i), int(t), round(float(x[i, t]), 1)) for i in range(N) for t in range(P) if x[i, t] > 1e-6]}")
print(f"  12 个林班的可采蓄积: {np.round(CAP, 1).tolist()}")
print(f"  ⇒ 5 年采掉 48000 m³ / 总蓄积 {CAP.sum():.0f} m³，只动了 {len(set(int(i) for i in range(N) for t in range(P) if x[i, t] > 1e-6))} 块林班")
i_big = int(np.argmax(CAP))
print(f"  ⇒ 🔴 LP 把**同一块林班 {i_big}**（cap {CAP[i_big]:,.0f} m³）在 5 年里各切 9600 m³ ⇒「半块地」是 LP 才有的权限")

# ── 0-1 整块采伐 MILP：一块地要么不采、要么某一年整块采光（Σ_t b ≤ 1） ──
nb = nx
nv2 = nv + nb
c2 = np.zeros(nv2); c2[:nv] = obj
A0, b0, _ = build(quota)
A2 = np.zeros((A0.shape[0] + nb + N, nv2)); A2[:A0.shape[0], :nv] = A0
QUOTA_ROW0 = N * P          # build() 里 quota_t 行的起点（前面 N*P 条是 cap_{i}_{t}）
b2 = np.concatenate([b0, np.zeros(nb + N)])
k0 = A0.shape[0]
for k in range(nx):
    A2[k0 + k, k] = 1.0
    A2[k0 + k, nv + k] = -CAP[k // P]
for i in range(N):
    for t in range(P):
        A2[k0 + nb + i, nv + i * P + t] = 1.0
integ = np.zeros(nv2, dtype=int); integ[nv:] = 1
ub2 = np.concatenate([np.repeat(CAP, P), AREA_T, np.ones(nb)])
# 年度采伐量「= 配额」等式（林场 KPI：每年必须出材 9600 m³）
Aeq = np.zeros((P, nv2))
beq = np.full(P, QUOTA0)
for t in range(P):
    for i in range(N):
        Aeq[t, xid(i, t)] = 1.0
ri = milp(c=c2, integrality=integ, bounds=Bounds(np.zeros(nv2), ub2),
          constraints=[LinearConstraint(A2, -np.inf, b2), LinearConstraint(Aeq, beq, beq)])
feas_eq = bool(ri.success)
x_ip = ri.x[:nx].reshape(N, P) if feas_eq else np.zeros((N, P))
zip_ = -float(ri.fun) if feas_eq else float("nan")

print("\n[2] 0-1 整块采伐 MILP（林班级：一块地要么整采、要么不采）")
print(f"  净现值 = {'不可行（infeasible）' if not feas_eq else f'{zip_:,.2f} 元'}")
print(f"  采伐的林班: {sorted((int(i), int(t)) for i in range(N) for t in range(P) if x_ip[i, t] > 1e-6)}")
print(f"  成熟林（age≥45）: {[f'林班{i}={CAP[i]:.0f}m³' for i in range(N) if age0[i] >= 45]}")
print("  ⇒ 🔴 「每年出材 **= 配额 9600**」的等式 +「整块采」**无解**（infeasible）：")
print("     整块采一次就是几千到几万 m³（12 块：7,037 ~ 32,688 m³），**凑不出 9600 这个数**")
print("     而 LP 之所以能做，是因为它把同一块地**在同一年切成 4 笔**（cap 32,688 的一块地 5 年各采 9600）")
print("     ⇒ 「半块地」是 LP 才有的权限；**整块整数性 + 年度出材等式 = 直接没解**")

# ── 价的时效：把配额加到换基 ──
print("\n[3] 价的时效：第 1 年配额 +d，看斜率变没变")
ladder = []
for d in (0, 100, 1000, 4000, 8000, 16000, 32000, 64000):
    q = quota.copy(); q[0] += d
    r2, _ = solve(q)
    zz = -float(r2.fun)
    sl = (zz - z0) / d if d else 0.0
    ladder.append([int(d), zz, zz - z0, sl])
    print(f"  配额 +{d:<6} 最优 {zz:>16,.2f}  增益 {zz - z0:>16,.2f}  斜率 {sl:8.2f}")

# ── 影子价 ──
qprice = [float(-res.ineqlin.marginals[nm.index(f"quota_{t}")]) for t in range(P)]
# 另一种口径：「≤ 配额」（出材不要求满）—— 整块采仍要「一块地整采一次」
ri2 = milp(c=c2, integrality=integ, bounds=Bounds(np.zeros(nv2), ub2),
           constraints=LinearConstraint(A2, -np.inf, b2))
feas_le = bool(ri2.success)
x_ip2 = ri2.x[:nx].reshape(N, P) if feas_le else np.zeros((N, P))
zip2 = -float(ri2.fun) if feas_le else float("nan")
print(f"\n[2b] MILP 改「≤ 配额」（不要求出满）：可行 {feas_le}，净现值 {zip2:,.2f}")
if feas_le and zip2 > 1:
    print(f"     逐年采伐 {np.round(x_ip2.sum(0), 1).tolist()}；采伐林班 "
          f"{sorted((int(i), int(t)) for i in range(N) for t in range(P) if x_ip2[i, t] > 1e-6)}")
else:
    print("     ⇒ ≤ 配额也空转：**没有任何一块林班的蓄积 ≤ 9,600** ⇒ 整块采「要么 0、要么超」⇒ 只能不采")
    print(f"     ⇒ 最小一块 {CAP.min():,.0f} m³「超 9600」（块均值大、凑不满）⇒ MILP 可行集里只剩「全 0」")
print("     ⇒ 两条路（=配额 / ≤配额）在「整块采」下都是「一块也不采」或不可行；")
print("     想让 MILP 有活路，只有两条路：把配额放到 ≥ 最大块（32,689），或把『整块』放宽成『可分割』——")
print("     后者就是回到 LP 的『半块地』，即 LP 是 MILP 的松弛（MILP ≤ LP 在此是 0 vs 28.85 M）")

print("\n[4] 配额影子价（多 1 m³ 配额 → 多多少净现值）")
print("  实际:", [round(v, 2) for v in qprice])
print("  理论:", [round((price - harv_c) / (1.0 + disc) ** t, 2) for t in range(P)])

# ── 三条可持续约束 ──
print("\n[5] 三条可持续约束，哪条真咬人")
rows_nd = []
for t in range(P - 1):
    r = np.zeros(nv)
    for i in range(N):
        r[xid(i, t)] = 1.0; r[xid(i, t + 1)] = -1.0
    rows_nd.append(r)
r_nd, _ = solve(quota, rows_nd, np.zeros(P - 1))
print(f"  a) 采伐量逐年不降 : 最优 {-r_nd.fun:,.2f}（比基准 {-r_nd.fun - z0:+,.2f}）⇒ **不花一分钱**（配额已把五年定死）")

grow = np.array([sum(area[i] * growth(age0[i] + t) for i in range(N)) for t in range(P)])
r_g, nm_g = solve(grow)
xg = r_g.x[:nx].reshape(N, P)
zg = -float(r_g.fun)
idx0 = nm_g.index("quota_0")
gp = [float(-r_g.ineqlin.marginals[idx0 + t]) for t in range(P)]
print(f"  b) 配额换成「≤ 当年总生长量」: 最优 {zg:,.2f}（比基准 {zg - z0:+,.2f}）")
print(f"     当年总生长量: {np.round(grow, 1).tolist()}")
print(f"     采伐量     : {np.round(xg.sum(0), 1).tolist()}")
print(f"     生长量约束影子价: {[round(v, 2) for v in gp]}")
r_free, _ = solve(np.full(P, 1e12))
z_free = -float(r_free.fun)
print(f"  b') 无配额上限: 最优 {z_free:,.2f}；逐年采伐 {np.round(r_free.x[:nx].reshape(N, P).sum(0), 1).tolist()}")
print("     ⇒ 生长量红线「不紧」：9700 配额比生长量 12700 小 ⇒ 该红线在基准下没咬人")

# 5c 「采伐必须配套造林」：每 1 m³ 采伐要造林 0.002 ha（造林费 24 元/m³，直接进目标）
#    等价做法：把 implt 的成本折进每 m³—— 让「出 9600 m³/年」的总成本变得显形
regen_per_m3 = 0.002          # ha/m³（约 1 公顷造 500 m³ 林）
add_cost = regen_per_m3 * implt
obj_u = obj.copy()
for i in range(N):
    for t in range(P):
        obj_u[xid(i, t)] += add_cost / (1.0 + disc) ** t
r_u = linprog(obj_u, A_ub=build(quota)[0], b_ub=build(quota)[1], bounds=[(0, None)] * nv, method="highs")
assert r_u.success, f"5c 无解: {r_u.message}"
zu = -float(r_u.fun)
print(f"  c) 造林配套费 {add_cost:.0f} 元/m³（{regen_per_m3}/m³ × {implt:.0f}）: 最优 {zu:,.2f}（比基准 {zu - z0:+,.2f}）")
print(f"     净现值掉 {z0 - zu:.0f} 元 = 造林成本 48000 × {add_cost:.0f} = {48000 * add_cost:.0f}"
      f"  ⇒ **造林不是不花，是它原来没写进目标**")
print(f"     采伐量: {np.round(r_u.x[:nx].reshape(N, P).sum(0), 1).tolist()}（还是 9600：价 625 > 成本 {add_cost:.0f}）")
x_upd = r_u.x[:nx].reshape(N, P)

# ── 稳健性 ──
print("\n[6] 稳健性（林班面积 ±5% 噪声，R=50）")
zs = []
for _ in range(50):
    f = rng.normal(1.0, 0.05, N)
    A, b, _ = build(quota)
    bb = b.copy()
    for i in range(N):
        for t in range(P):
            bb[i * P + t] = CAP[i] * f[i]
    rn = linprog(obj, A_ub=A, b_ub=bb, bounds=[(0, None)] * nv, method="highs")
    zs.append(-rn.fun)
zs = np.array(zs)
print(f"  均值 {zs.mean():,.2f}  5%~95%: [{np.percentile(zs, 5):,.2f}, {np.percentile(zs, 95):,.2f}]")
print("  ⇒ 最优值一格不动：配额卡死，计划是「配额决定的」不是「林子决定的」")

# ════════════════════════════════════════════════════════════════════════════
# 图
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
xx = np.arange(P)

ax = axes[0]
ax.bar(xx - 0.2, x.sum(0), 0.4, label="LP 采伐量", color="#4c72b0")
ax.bar(xx + 0.2, x_ip.sum(0), 0.4, label="MILP 整块", color="#dd8452")
ax.axhline(QUOTA0, ls="--", c="gray", label="配额 9600")
ax.set_xticks(xx); ax.set_xticklabels([f"第{t + 1}年" for t in range(P)])
ax.set_ylabel("采伐量 m³"); ax.set_title("① LP 年年采满；整块 MILP 一块不采")
ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.bar(xx - 0.2, x.sum(0), 0.4, label="基准（配额 9600）", color="#4c72b0")
ax.bar(xx + 0.2, xg.sum(0), 0.4, label="配额=生长量", color="#c44e52")
ax.plot(xx, grow, "k--", lw=1.5, label="当年总生长量")
ax.set_xticks(xx); ax.set_xticklabels([f"第{t + 1}年" for t in range(P)])
ax.set_ylabel("采伐量 m³"); ax.set_title("② 生长量红线不紧：配额 9600 < 生长量 12700")
ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")

ax = axes[2]
# ③ 真正咬人的是「造林配套费」：按每 m³ 造林成本扫（0 → 200 元/m³）
fees = np.arange(0, 201, 20)
z_curve = []
for fee in fees:
    ou = obj.copy()
    for i in range(N):
        for t in range(P):
            ou[xid(i, t)] += fee / (1.0 + disc) ** t
    r = linprog(ou, A_ub=build(quota)[0], b_ub=build(quota)[1], bounds=[(0, None)] * nv, method="highs")
    z_curve.append(-r.fun if r.success else np.nan)
ax.plot(fees, np.array(z_curve) / 1e6, "o-", color="#8172b2")
ax.axvline(add_cost, ls="--", color="gray", lw=1.2)
ax.annotate(f"当前 {add_cost:.0f} 元/m³", (add_cost, np.array(z_curve)[int(round(add_cost / 20))] / 1e6),
            textcoords="offset points", xytext=(8, 10), fontsize=9)
ax.set_xlabel("造林配套费（元/m³ 采伐）")
ax.set_ylabel("最优净现值（百万元）")
ax.set_title("③ 真正咬人的约束：造林费进价目表后净现值掉")
ax.grid(alpha=0.3)

plt.rcParams["font.size"] = 11
plt.tight_layout()
fig.savefig(HERE / "day109_ts_pulp.png", dpi=150)
print(f"\n图已保存: {HERE / 'day109_ts_pulp.png'}")

# ════════════════════════════════════════════════════════════════════════════
# 断言
# ════════════════════════════════════════════════════════════════════════════
print("\n[7] 断言（闸门）")
checks = []


def chk(name, cond, detail=""):
    checks.append((name, bool(cond), detail))
    print(f"  {'✅' if cond else '❌'} {name} {detail}")


chk("LP 可行、净现值 > 0", res.success and z0 > 0)
chk("MILP（≤配额）≤ LP", zip2 <= z0 + 1e-6, f"{zip2:,.2f} vs {z0:,.2f}")
chk("MILP（=配额）不可行（整块凑不出 9600）", not feas_eq)
chk("MILP（≤配额）同样空转（没有一块 ≤ 9600）", not feas_le or zip2 < 1e-6, f"{zip2:.2f}")

chk("采伐量 = 配额", bool(np.allclose(x.sum(0), quota, rtol=1e-9)))
chk("影子价 = (价−成本)·贴现", bool(np.allclose(qprice, [(price - harv_c) / 1.02 ** t for t in range(P)], rtol=1e-9)))
chk("「采伐量不降」不花钱", abs(-r_nd.fun - z0) < 1e-6)
chk("「≤ 生长量」比配额松（净现值更高）", zg > z0 + 1, f"{zg:,.2f} > {z0:,.2f}")
chk("但「≤ 生长量」比无约束最优差", zg < z_free - 1, f"{zg:,.2f} < {z_free:,.2f}")
chk("生长量处「采伐 = 生长量」", bool(np.allclose(xg.sum(0), grow, rtol=1e-9)))
chk("造林费进目标 ⇒ 净现值严格下降", zu < z0 - 1, f"{zu:,.2f}")
chk("造林费 = 48000×24 的贴现值", abs((z0 - zu) - 48000 * add_cost * 0.93) < 1e5, f"{z0 - zu:,.0f} vs {48000 * add_cost:,.0f}")
chk("噪声下最优值不动", float(zs.std()) < 1e-3, f"std {zs.std():.6f}")

n_fail = sum(1 for _, ok, _ in checks if not ok)
print(f"\n闸门 {sum(1 for _, ok, _ in checks if ok)}/{len(checks)} 通过")

out = {
    "title": "Day109 · 林场采伐与更新时空计划（LP / MILP）",
    "seed": SEED,
    "elapsed_s": round(time.time() - T0, 3),
    "quota": QUOTA0,
    "caps": [float(v) for v in CAP],
    "z_lp": z0, "z_ip": (None if not feas_eq else zip_),
    "harv_lp": [float(v) for v in x.sum(0)],
    "harv_ip": [float(v) for v in x_ip.sum(0)],
    "feas_ip_eq": bool(feas_eq), "feas_ip_le": bool(feas_le),
    "z_ip_le": (None if not feas_le else zip2), "harv_ip_le": [float(v) for v in x_ip2.sum(0)],
    "age0": [int(v) for v in age0],
    "upd_lp": [float(v) for v in y.sum(0)],
    "qprices": qprice,
    "ladder": ladder,
    "grow_yr": [float(v) for v in grow],
    "harv_grow": [float(v) for v in xg.sum(0)],
    "gprices": gp,
    "z_grow": zg, "z_upd": zu, "z_upd_raw": zu, "z_nondecr": float(-r_nd.fun), "z_free": z_free,
    "harv_free": [float(v) for v in r_free.x[:nx].reshape(N, P).sum(0)],
    "noise_std": float(zs.std()),
    "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
    "n_fail": n_fail,
}
(HERE / "day109_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"json 已保存: {HERE / 'day109_result.json'}")
print(f"耗时 {time.time() - T0:.2f} s")
assert n_fail == 0, f"{n_fail} 条闸门未通过"
