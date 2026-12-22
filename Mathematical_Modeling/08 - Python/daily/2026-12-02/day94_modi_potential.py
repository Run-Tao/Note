# -*- coding: utf-8 -*-
"""
day94_modi_potential.py — Day94 位势法 u_i+v_j / 退化人工零 / 运输问题的价格地图
subject : mathematical-modeling
level   : L5 算法（运输问题 · 表上作业法 · 位势 u_i+v_j · 对偶价格）· L4 优化对偶
anchor  : [[Day23 - 运输问题最小费用流与西北角Vogel法]]（同一张 3×4 表；那一讲用 MCMF 求数，没有价格）
          [[Day58 - 对偶单纯形与热启动右端项变动后的重优化]]（对偶 = 价格，本讲把它画在格子上）
          [[Day78 - LP多系数同时扰动的100%法则两城三库调水]]（边际价会跳：同族主题，对象不同）
goal    : Day23 交出去的是「一张运量表 + 388」。本讲回答的是评委/老板的下一句：
          1) 哪个仓库再要 1 件，要多付多少？（每个销地的边际价 v_j）
          2) 这几个价加起来为什么等于 388 全部分摊完了，而有些格子「便宜却一件不运」？
          3) 表上作业法跑着跑着遇上一格 0（退化），为什么位势方程解不出来，代价是什么？
做法：
  1) 西北角成本 vs 位势价（这个数不是价格，是「路线记忆」的算术和）；
  2) MODI 位势法：m+n-1 棵生成树上解 u_i+v_j=c_ij → 检验数 d_ij=c_ij-(u_i+v_j) → 沿闭合回路调整，至最优；
  3) 对签：linprog/HiGHS 的 row duals 与 (u,v) 逐项对上（差 ≤1e-9），强对偶 Σa_i u_i+Σb_j v_j = z；
  4) 价差检验 = 最优性证明：运的格 d=0，不运的格 d≥0；d_ij 就是「硬塞 1 件到这条线要多付的钱」；
  5) 退化实验：把 B3 需求从 12 改成 11（产量同步减 1）→ 7 行里只有 6 个非零 + 1 个零 → 位势解不出，看 MCMF 报什么；
  6) 灵敏度：逐个 c_ij 扫到「它从 0 变成运」的临界点（= 检验数 d_ij），与 Day78 的边际价跳台阶对照。
产出：day94_result.json / day94_modi.png
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-02/day94_modi_potential.py"
"""
from __future__ import annotations

import json
import time
import warnings
from collections import deque
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import maximum_flow  # noqa: E402

warnings.filterwarnings("error")

HERE = Path(__file__).resolve().parent
t0 = time.time()
rng = np.random.default_rng(20261202)

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

R: dict = {}
TOL = 1e-9

# ================================================================ 0. 数据（与 Day23 同一张表，一个数不改）
PLANTS = ["A1", "A2", "A3"]
WH = ["B1", "B2", "B3", "B4"]
C = np.array([
    [8, 6, 10, 9],
    [9, 7, 6, 12],
    [5, 11, 6, 7],
], dtype=float)
A = np.array([20, 25, 15], dtype=float)   # 产量
B = np.array([18, 22, 12, 8], dtype=float)  # 需求


# ================================================================ 1. 西北角：基本可行解（不是最优解）
def northwest(C, A, B):
    C, A, B = C.copy(), A.copy(), B.copy()
    X = np.zeros_like(C)
    i = j = 0
    while i < len(A) and j < len(B):
        t = min(A[i], B[j])
        X[i, j] = t
        A[i] -= t
        B[j] -= t
        if A[i] == 0 and j < len(B) - 1:          # 行用尽 → 下一行（列不再前移，避免多写一个基本格）
            i += 1
        elif B[j] == 0:
            j += 1
        else:
            i += 1
    return X


X_nw = northwest(C, A, B)


def cost(X, C):
    return float((X * C).sum())


def basis_mask(X):
    return X > TOL


# ================================================================ 2. 位势法（MODI）：在树上解 u_i+v_j=c_ij
def potentials(X, C):
    """返回 (u, v, ok)。ok=False 表示基本格 < m+n-1，位势方程不唯一（退化）→ 解不出来。"""
    m, n = C.shape
    basis = [(i, j) for i in range(m) for j in range(n) if X[i, j] > TOL]
    if len(basis) != m + n - 1:
        return None, None, False
    # BFS：u_0 = 0，沿树传播
    u = [None] * m
    v = [None] * n
    u[0] = 0.0
    adj = {}
    for (i, j) in basis:
        adj.setdefault(("u", i), []).append(("v", j))
        adj.setdefault(("v", j), []).append(("u", i))
    q = deque([("u", 0)])
    while q:
        kind, idx = q.popleft()
        for k2, i2 in adj.get((kind, idx), []):
            val = (C[idx, i2] if kind == "u" else C[i2, idx]) - (u[idx] if kind == "u" else v[idx])
            if k2 == "u":
                if u[i2] is None:
                    u[i2] = val
                    q.append(("u", i2))
            else:
                if v[i2] is None:
                    v[i2] = val
                    q.append(("v", i2))
    if any(x is None for x in u) or any(x is None for x in v):
        return None, None, False
    return np.array(u), np.array(v), True


def reduced(X, C, u, v):
    return C - (u[:, None] + v[None, :])


def find_cycle(basis, start):
    """在「基本格 + start」的图上找含 start 的唯一闭合回路（BFS 最短路，奇数长度）。"""
    nodes = set(basis) | {start}
    adj = {}
    for (i, j) in nodes:
        adj.setdefault(("r", i), []).append(("c", j))
        adj.setdefault(("c", j), []).append(("r", i))
    src_, target = ("r", start[0]), ("c", start[1])
    prev = {src_: None}
    q = deque([src_])
    while q:
        cur = q.popleft()
        if cur == target:
            break
        for nb in adj[cur]:
            if nb not in prev:
                prev[nb] = cur
                q.append(nb)
            elif cur != src_ and nb == src_:
                prev[nb] = cur
                q.clear()
                break
    if target not in prev:
        raise RuntimeError("回路没找到——基本格不是树")
    path = []
    cur = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    cells = []
    for k in range(len(path) - 1):
        a, b = path[k], path[k + 1]
        if a[0] == "r":                       # 行节点 → 列节点：这一跳就是格子 (行, 列)
            cells.append((a[1], b[1]))
    assert cells[0] == start and len(cells) % 2 == 0, (start, cells)
    return cells


def modi(C, X0, max_iter=200):
    """表上作业法：位势 → 检验数 → 最负格入基 → 闭合回路调整。返回历史。"""
    X = X0.copy()
    C = C.copy()
    hist = []
    for it in range(max_iter):
        u, v, ok = potentials(X, C)
        if not ok:
            return X, hist, False
        d = reduced(X, C, u, v)
        basis = basis_mask(X)
        d_masked = np.where(basis, 0.0, d)
        i, j = np.unravel_index(np.argmin(d_masked), d_masked.shape)
        z = cost(X, C)
        hist.append(dict(iter=it, z=z, u=u.tolist(), v=v.tolist(),
                         d=d.tolist(), enter=[int(i), int(j)], d_min=float(d_masked[i, j])))
        if d_masked[i, j] >= -TOL:
            return X, hist, True
        cells = find_cycle([(a, b) for a in range(3) for b in range(4) if basis[a, b]], (int(i), int(j)))
        signs = [1 if k % 2 == 0 else -1 for k in range(len(cells))]
        theta = min(X[a, b] for (a, b), s in zip(cells, signs) if s < 0)
        for (a, b), s in zip(cells, signs):
            X[a, b] += s * theta
    raise RuntimeError("MODI 不收敛")


X_m, hist, ok = modi(C, X_nw)
u_m, v_m, ok2 = potentials(X_m, C)
d_m = reduced(X_m, C, u_m, v_m)
z_m = cost(X_m, C)


# ================================================================ 3. 对签：HiGHS LP 的对偶价
def lp_solve(C, A, B):
    m, n = C.shape
    c = C.ravel()
    rows, rhs = [], []
    for i in range(m):
        r = np.zeros((m, n)); r[i, :] = 1; rows.append(r.ravel()); rhs.append(A[i])
    for j in range(n):
        r = np.zeros((m, n)); r[:, j] = 1; rows.append(r.ravel()); rhs.append(B[j])
    res = linprog(c, A_eq=np.vstack(rows), b_eq=np.array(rhs), bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    duals = res.eqlin.marginals
    return float(res.fun), res.x.reshape(m, n), duals[:m], duals[m:]


z_lp, X_lp, u_lp, v_lp = lp_solve(C, A, B)


# ================================================================ 4. 最小费用流（对照算法，Day23 的路子）
def mcmf2(C, A, B):
    m, n = C.shape
    N = 2 + m + n
    S, T = 0, N - 1
    src = lambda i: 1 + i
    snk = lambda j: 1 + m + j
    cost_ = {}
    cap_ = {}
    adj = [[] for _ in range(N)]

    def add(a, b, cp, co):
        adj[a].append(b); adj[b].append(a)
        cap_[(a, b)] = cp; cap_[(b, a)] = 0
        cost_[(a, b)] = co; cost_[(b, a)] = -co

    for i in range(m):
        add(S, src(i), A[i], 0)
    for i in range(m):
        for j in range(n):
            add(src(i), snk(j), min(A[i], B[j]), C[i, j])
    for j in range(n):
        add(snk(j), T, B[j], 0)
    flow = 0.0
    total = 0.0
    while True:
        dist = {S: 0.0}
        prev = {}
        inq = deque([S])
        while inq:
            u = inq.popleft()
            for w in adj[u]:
                if cap_[(u, w)] > TOL:
                    nd = dist[u] + cost_[(u, w)]
                    if nd < dist.get(w, np.inf) - TOL:
                        dist[w] = nd
                        prev[w] = u
                        inq.append(w)
        if T not in dist:
            break
        f, cur = np.inf, T
        while cur != S:
            p = prev[cur]
            f = min(f, cap_[(p, cur)])
            cur = p
        cur = T
        while cur != S:
            p = prev[cur]
            cap_[(p, cur)] -= f
            cap_[(cur, p)] += f
            cur = p
        flow += f
        total += f * dist[T]
    Xf = np.array([[cap_[(snk(j), src(i))] for j in range(n)] for i in range(m)])
    return flow, total, Xf


flow_m, z_mcmf, X_mcmf = mcmf2(C, A, B)


# ================================================================ 5. 退化实验：需求 12 → 11（产量同步 -1）
C2 = C.copy()
A2 = A.copy(); A2[2] = 14.0
B2 = B.copy(); B2[2] = 11.0
X_nw2 = northwest(C2, A2, B2)
nz2 = int((X_nw2 > TOL).sum())
u2, v2, ok2d = potentials(X_nw2, C2)
z_lp2, X_lp2, u_lp2, v_lp2 = lp_solve(C2, A2, B2)
flow2, z_mcmf2, X_mcmf2 = mcmf2(C2, A2, B2)


# ================================================================ 6. 灵敏度：每个格子的临界点 = 检验数
def test_number_scan(eps_list, cell_list):
    """把 c_ij 调低 eps，看它是否真的开始运；理论临界 = d_ij。"""
    out = []
    for (i, j) in cell_list:
        dd = d_m[i, j]
        grid = np.linspace(-0.5, max(dd, 0) + 2.0, 51)
        first = None
        for eps in grid:
            Cx = C.copy(); Cx[i, j] -= eps
            _, Xx, _, _ = lp_solve(Cx, A, B)
            if Xx[i, j] > 1e-6:
                first = float(eps); break
        out.append(dict(cell=[i, j], d_ij=float(dd), eps_first=first))
    return out


scan_cells = [(0, 3), (1, 0), (2, 1), (0, 0)]   # 两个零格 + 两个已在运的格
scan = test_number_scan(None, scan_cells)

# ================================================================ 7. 汇总 + 断言
R["data"] = dict(plants=PLANTS, warehouses=WH, C=C.tolist(), A=A.tolist(), B=B.tolist())
R["northwest"] = dict(z=cost(X_nw, C), X=X_nw.tolist(), basis=int((X_nw > TOL).sum()))
R["modi"] = dict(z=z_m, X=X_m.tolist(), u=u_m.tolist(), v=v_m.tolist(), d=d_m.tolist(),
                 iters=len(hist) - 1, path=[(h["z"], h["enter"], h["d_min"]) for h in hist])
R["lp"] = dict(z=z_lp, u=u_lp.tolist(), v=v_lp.tolist(), X=X_lp.tolist(),
               strong_duality=float(A @ u_lp + B @ v_lp))
R["mcmf"] = dict(z=z_mcmf, flow=flow_m, X=X_mcmf.tolist(),
                 upper=np.unique(u_lp).tolist())
R["degenerate"] = dict(A=A2.tolist(), B=B2.tolist(), X_nw=X_nw2.tolist(), basis=int(nz2),
                       potentials_ok=bool(ok2d), z_lp=z_lp2, z_mcmf=z_mcmf2,
                       u_lp=u_lp2.tolist(), v_lp=v_lp2.tolist(),
                       u_range=float(max(u_lp2) - min(u_lp2)),
                       v_range=float(max(v_lp2) - min(v_lp2)))
R["scan"] = scan
R["elapsed_s"] = None

# --- 闸门 1：MODI == LP == MCMF（目标值三签）
assert abs(z_m - z_lp) < 1e-7, (z_m, z_lp)
assert abs(z_mcmf - z_lp) < 1e-7, (z_mcmf, z_lp)
assert abs(z_m - 388.0) < 1e-9, z_m               # Day23 的落盘值：一个数不改
assert abs(z_mcmf - 388.0) < 1e-9, z_mcmf
# --- 闸门 2：强对偶
assert abs(A @ u_lp + B @ v_lp - z_lp) < 1e-7, (A @ u_lp + B @ v_lp, z_lp)
# --- 闸门 3：位势与 HiGHS 对偶对签（同一组价，可能在 u0 上有整体平移）
du = (u_m - u_lp); dv = (v_m - v_lp)
assert np.allclose(du - du[0], 0, atol=1e-7) and np.allclose(dv + du[0], 0, atol=1e-7), (du, dv)
# --- 闸门 4：检验数符号 —— 运的格 =0，不运的 ≥0
assert np.allclose(d_m[X_m > TOL], 0, atol=1e-9)
assert np.all(d_m[X_m <= TOL] >= -1e-9)
# --- 闸门 5：西北角基本格数 = m+n-1（非退化）
assert R["northwest"]["basis"] == 6, R["northwest"]["basis"]
# --- 闸门 6：退化实例的基本格数只有 6 —— 位势确实解不出来，但 LP/MCMF 照样给最优
assert nz2 == 6 and ok2d is False and abs(z_lp2 - z_mcmf2) < 1e-7
R["elapsed_s"] = round(time.time() - t0, 2)

(HERE / "day94_result.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[ok] NW {R['northwest']['z']:.1f} → MODI {z_m:.1f} / LP {z_lp:.1f} / MCMF {z_mcmf:.1f}")
print(f"[ok] u = {np.round(u_m,3).tolist()}  v = {np.round(v_m,3).tolist()}")
print(f"[ok] d =\n{np.round(d_m,2)}")
print(f"[ok] 退化实例: 非零基本格 {nz2}, 位势可解={ok2d}, LP {z_lp2:.1f} / MCMF {z_mcmf2:.1f}, "
      f"u 跨度 {R['degenerate']['u_range']:.2f}")
print(f"[ok] scan: {[(s['cell'], round(s['d_ij'],2), s['eps_first']) for s in scan]}")
print(f"[ok] elapsed {R['elapsed_s']} s")

# ================================================================ 8. 出图（四联：价目表 / 位势分解 / 退化 / 临界点）
fig, axs = plt.subplots(2, 2, figsize=(13.5, 10.5))
ax = axs[0, 0]
im = ax.imshow(d_m, cmap="RdYlGn_r", vmin=-1, vmax=max(4, float(d_m.max())), aspect="auto")
for i in range(3):
    for j in range(4):
        lbl = f"{d_m[i,j]:.0f}"
        ax.text(j, i, lbl, ha="center", va="center", fontsize=15, fontweight="bold",
                color="white" if d_m[i, j] > 2.5 else "black")
        if X_m[i, j] > TOL:
            ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, lw=3, ec="navy"))
ax.set_xticks(range(4), WH); ax.set_yticks(range(3), PLANTS)
ax.set_title("检验数 d=c-(u+v)：框住的是运的格(0)，其余为「硬塞 1 件要多付」")
fig.colorbar(im, ax=ax, shrink=0.85)

ax = axs[0, 1]
lab = PLANTS + WH
val = list(u_m) + list(v_m)
col = ["#4c72b0"] * 3 + ["#dd8452"] * 4
ax.bar(range(7), val, color=col)
ax.set_xticks(range(7), lab)
for k, vv in enumerate(val):
    ax.text(k, vv + (0.5 if vv >= 0 else -0.5), f"{vv:.0f}", ha="center")
ax.axhline(0, color="k", lw=0.8)
ax.set_title("位势：各厂「出厂价」u_i 与各仓「到货价」v_j（u_A1=0 为基准）")

ax = axs[1, 0]
ax.imshow(X_nw2, cmap="Blues", aspect="auto")
for i in range(3):
    for j in range(4):
        ax.text(j, i, f"{X_nw2[i,j]:.0f}", ha="center", va="center", fontsize=14, color="black")
ax.set_xticks(range(4), WH); ax.set_yticks(range(3), PLANTS)
ax.set_title(f"退化实例（B3=11）：基本格只有 {nz2} 个 < 7，位势方程无解")

ax = axs[1, 1]
for s in scan:
    i, j = s["cell"]
    ax.axvline(s["d_ij"], ls="--", lw=0.8)
    ax.plot([s["eps_first"]], [0], "o", ms=8)
    ax.annotate(f"{PLANTS[i]}→{WH[j]}\nd={s['d_ij']:.2f}", (s["eps_first"], 0),
                textcoords="offset points", xytext=(4, 6), fontsize=9)
ax.set_xlabel("c_ij 降价幅度 ε（元/件）")
ax.set_yticks([])
ax.set_title("临界点：降价 ε 超过检验数 d，这条线才开始运")
fig.tight_layout()
fig.savefig(HERE / "day94_modi.png", dpi=130)
plt.close(fig)
print("[ok] 图已保存 day94_modi.png")
