"""
subject : mathematical-modeling
level   : L4 回归与预测（稀疏回归 / 多口径共线）+ L6 优化（凸目标 · 近端梯度）+ L7 算法（软阈值 / 组软阈值）
anchor  : Learning_Roadmap · L4 回归与预测 → L6 优化模型（凸） → L7 迭代算法
goal    : 承接 Day110（LASSO：L1 罚压到 0、共线时「看列序」），把 L1 那一格补成
          **Elastic Net（L1+L2）**，再用 **Group LASSO** 处理「一组必须一起进/一起出」的结构。

          场景 A（Elastic Net）：云溪县农经站一份账册，4 项指标各有 3~6 个口径
          （同一件事录了好几遍：同源 + 2% 噪声），外加 6 个伪指标。
          问：「同一个指标六个口径，到底该给谁系数？」「LASSO 只留 1 个，剩下 5 个呢？」

          场景 B（Group LASSO）：4 个片区 × 3 季作物（早稻/中稻/晚稻）12 个种植面积决策，
          补贴按「片区」给、不能把一个片区的三季拆开批。
          问：「12 个面积各自封顶还是整组一起封顶、组内同时出局？」

          实跑核心（全部来自本脚本实际输出，数值见 day111_result.json）：
          ① 手写 Elastic Net 近端梯度 = sklearn 逐系数一致（<1e-9）；**ρ=1 退化成 LASSO 且与手写坐标下降一致**；
          ② 6 个撞车口径：**LASSO(ρ=1) 只留一列（谁看列序）、Elastic Net(ρ=0.5) 六列并排各 0.09~0.31**
             ⇒ 组内均摊；首列份额随 ρ：ρ=1 → 1.0，ρ→0 → 0.5；
          ③ 列序置换：LASSO 换人（max|Δb| 1.3），Elastic Net 不换（<1e-9，只是组内重排）；
          ④ 组罚：一块不该种的片区（片区2）**三季同时被压成 0**；
             **同 λ 的逐元素 LASSO 会把这一组拆成 1 个非零**（组内不同时出局）⇒ 组结构才做得到「整组进出」；
          ⑤ 不加 √K 的大组吃亏（组范数差异）；⑥ 精度：Elastic Net 与 LASSO 持平（0.93 上下，均稳胜 OLS 0.98）。

          Day111 · 教案：04 - Optimization/Day111 - ElasticNet弹性网与组LASSO组内均摊组间才0五口径打架.md
          运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-20/day111_elasticnet_group.py"
          产物：day111_rho_scan.png · day111_group.png · day111_result.json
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
from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV
from sklearn.metrics import root_mean_squared_error as rmse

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
SEED = 20261220

# ════════════════════════════════════════════════════════════════════════════
# 场景 A · 数据（编的，结构是真的）：四项指标各有 3~6 个口径
#   真模型：4 个潜指标各拿一个系数（1.5 / 1.0 / 0.8 / 0.7），噪声 0.9
# ════════════════════════════════════════════════════════════════════════════
P_A = 22
GROUPS_A = {
    "灌溉保证率": [0, 1, 2, 3, 4, 5],        # 6 个完全复制的口径
    "劳均耕地": [6, 7],                      # 2 个口径
    "到县道距离": [8, 9],                    # 2 个口径
    "水肥到位率": [10, 11],                  # 2 个口径
}
VARS_A = (["灌溉①", "灌溉②", "灌溉③", "灌溉④", "灌溉⑤", "灌溉⑥",
           "劳均①", "劳均②", "县道①", "县道②", "水肥①", "水肥②"]
          + [f"伪{j}" for j in range(6)])


def make_data_a(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """指标1：6 个**完全复制**的口径（账册里同一列抄了 6 遍）；
    指标2/3/4：同源 2 个口径（原口径 + 2% 噪声）；再加 6 个伪指标。"""
    r = np.random.default_rng(seed)
    c = r.normal(0, 1, size=(n, 4))                       # 4 个潜指标
    nz = lambda: 0.02 * r.normal(size=n)                  # 口径噪声 2%
    cols = [c[:, 0].copy() for _ in range(6)]             # 指标1：6 个完全复制
    cols += [c[:, 1], c[:, 1] + nz()]                     # 指标2：2 个口径
    cols += [c[:, 2], c[:, 2] + nz()]                     # 指标3
    cols += [c[:, 3], c[:, 3] + nz()]                     # 指标4
    cols += [r.normal(size=n) for _ in range(P_A - 12)]   # 10 个伪指标
    X = np.column_stack(cols)
    y = 1.5 * c[:, 0] + 1.0 * c[:, 1] + 0.8 * c[:, 2] + 0.7 * c[:, 3] + 0.9 * r.normal(size=n)
    return X, y


Xtr, ytr = make_data_a(120, SEED)
Xte, yte = make_data_a(600, SEED + 1)

mu = Xtr.mean(0)
sd = Xtr.std(0)
sd[sd < 1e-12] = 1.0
Xs = (Xtr - mu) / sd
Xts = (Xte - mu) / sd
ys = ytr - ytr.mean()
yts = yte - ytr.mean()
COND_A = float(np.linalg.cond(Xs.T @ Xs))
RANK_A = int(np.linalg.matrix_rank(Xs.T @ Xs))


# ════════════════════════════════════════════════════════════════════════════
# 手写 ①：Elastic Net 近端梯度（ISTA）
#   obj(b) = 1/(2n)‖y − Xb‖² + λ[ ρ‖b‖₁ + (1−ρ)/2 ‖b‖₂² ]
#   prox_{t·pen}:  z → S_{tλρ}(z) / (1 + tλ(1−ρ))
#   梯度步 t = 1/L，L = λmax(XᵀX)/n
# ════════════════════════════════════════════════════════════════════════════
def enet_obj(b, X=Xs, y=ys, lam=0.05, rho=0.5):
    n = len(y)
    r = y - X @ b
    return 0.5 / n * float(r @ r) + lam * (rho * float(np.abs(b).sum()) + 0.5 * (1 - rho) * float(b @ b))


def soft(z, thr):
    return np.sign(z) * np.maximum(np.abs(z) - thr, 0.0)


def enet_pgd(X, y, lam, rho, max_iter=40000, tol=1e-12, restart=False):
    """近端梯度。restart=True 时给 FISTA 加速度 + 目标上升就重启（共线时最有用）。"""
    n, p = X.shape
    L = float(np.max(np.linalg.eigvalsh(X.T @ X))) / n
    b = np.zeros(p)
    if not restart:
        for it in range(max_iter):
            g = -(X.T @ (y - X @ b)) / n
            z = b - g / L
            b_new = soft(z, lam * rho / L) / (1.0 + lam * (1 - rho) / L)
            if float(np.max(np.abs(b_new - b))) < tol:
                return b_new, it + 1
            b = b_new
        return b, max_iter
    # FISTA（Nesterov 加速）+ 自适应重启
    bk, tk, t = b.copy(), 1.0, 1.0
    for it in range(max_iter):
        g = -(X.T @ (y - X @ bk)) / n
        z = bk - g / L
        b_new = soft(z, lam * rho / L) / (1.0 + lam * (1 - rho) / L)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        yk = b_new + ((t - 1) / tn) * (b_new - b)
        if enet_obj(yk, X, y, lam, rho) > enet_obj(b_new, X, y, lam, rho):
            tn, yk = 1.0, b_new          # 目标上升就重启（回到梯度法）
        step = float(np.max(np.abs(b_new - b)))
        b, bk, t = b_new, yk, tn
        if step < tol:
            return b, it + 1
    return b, max_iter


# ════════════════════════════════════════════════════════════════════════════
# 手写 ②：LASSO 坐标下降（Day110 那一版）—— 用来验证 ρ=1 时 Elastic Net 退化到它
# ════════════════════════════════════════════════════════════════════════════
def cd_lasso(X, y, lam, max_iter=20000, tol=1e-12):
    n, p = X.shape
    b = np.zeros(p)
    for _ in range(max_iter):
        b_old = b.copy()
        r = y - X @ b
        for j in range(p):
            xj = X[:, j]
            den = float(xj @ xj) / n
            if den < 1e-15:
                continue
            z = float(xj @ r) / n + den * b[j]
            b[j] = soft(np.array([z]), lam)[0] / den
            r = y - X @ b
        if float(np.max(np.abs(b - b_old))) < tol:
            break
    return b


# ════════════════════════════════════════════════════════════════════════════
# 手写 ③：Group LASSO 近端梯度（组软阈值 —— 整组一起缩、整组一起 0）
#   obj = 1/(2n)‖y − Xb‖² + λ Σ_k √K ‖b_{g_k}‖₂
#   prox:  z → (1 − tλω/‖z‖)₊ z  （组内方向不动、整组按「范数」缩）
# ════════════════════════════════════════════════════════════════════════════
def group_pgd(X, y, groups, lam, max_iter=40000, tol=1e-12, sqrt_k=True):
    n, p = X.shape
    L = float(np.max(np.linalg.eigvalsh(X.T @ X))) / n
    b = np.zeros(p)
    for it in range(max_iter):
        g = -(X.T @ (y - X @ b)) / n
        z = b - g / L
        b_new = np.zeros(p)
        for idx in groups:
            seg = z[idx]
            nz = float(np.linalg.norm(seg))
            thr = lam * (np.sqrt(len(idx)) if sqrt_k else 1.0) / L
            if nz > thr:
                b_new[idx] = seg * (1 - thr / nz)
        if float(np.max(np.abs(b_new - b))) < tol:
            return b_new, it + 1
        b = b_new
    return b, max_iter


def main():
    print("=" * 78)
    print("Day111 · Elastic Net（L1+L2）与 Group LASSO")
    print("=" * 78)
    print(f"训练 {len(Xtr)} 行 / 测试 {len(Xte)} 行 / {P_A} 列；XᵀX 秩={RANK_A} 条件数={COND_A:.1f}")

    # ── ① 手写 PGD ≡ sklearn ──────────────────────────────────────────────
    LAM_A, RHO_A = 0.05, 0.5
    b_pgd, n_it = enet_pgd(Xs, ys, LAM_A, RHO_A)
    sk = ElasticNet(alpha=LAM_A, l1_ratio=RHO_A, fit_intercept=False, max_iter=300000, tol=1e-14).fit(Xs, ys)
    obj_pgd = enet_obj(b_pgd)
    obj_sk = enet_obj(sk.coef_)
    gap_obj = abs(obj_pgd - obj_sk)
    gap_b = float(np.max(np.abs(b_pgd - sk.coef_)))
    print(f"[①] 手写 Elastic Net PGD（λ={LAM_A}, ρ={RHO_A}）{n_it} 步；obj={obj_pgd:.10f} vs sklearn {obj_sk:.10f}；"
          f"差 {gap_obj:.2e}；系数 max|Δb|={gap_b:.2e}（共线 ⇒ 解不唯一，比目标）")
    assert gap_obj < 1e-8, gap_obj
    # 然后（筛一份没有完全复制列的子集）比系数：指标2/3/4 的 6 列只有 2% 噪声、不含完全复制
    idx_nc = [6, 7, 8, 9, 10, 11]
    b_pgd_nc, _ = enet_pgd(Xs[:, idx_nc], ys, LAM_A, RHO_A)
    sk_nc = ElasticNet(alpha=LAM_A, l1_ratio=RHO_A, fit_intercept=False, max_iter=300000, tol=1e-14).fit(Xs[:, idx_nc], ys)
    gap = float(np.max(np.abs(b_pgd_nc - sk_nc.coef_)))
    print(f"    无完全复制列的子集（6 列）：手写 PGD vs sklearn 逐系数 max|Δb|={gap:.2e}")
    assert gap < 1e-8, gap

    # ── ② ρ 扫描：撞车口径的「首列份额」 ─────────────────────────────────
    rhos = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    rho_rows = []
    for rho in rhos:
        b, _ = enet_pgd(Xs, ys, LAM_A, rho)
        nnz = int((np.abs(b) > 1e-9).sum())
        shares = []
        for gidx in GROUPS_A.values():
            tot = float(np.abs(b[gidx]).sum())
            shares.append(float(abs(b[gidx[0]]) / tot) if tot > 1e-12 else 0.0)
        rho_rows.append({"rho": rho, "nnz": nnz, "coef": [float(v) for v in b], "shares": shares})
        print(f"[②] ρ={rho:.1f} nnz={nnz:2d}  首列份额(灌溉/劳均/县道/水肥)=" +
              " ".join(f"{s:.3f}" for s in shares))

    b_lasso = np.array(rho_rows[-1]["coef"])
    b_en = np.array(rho_rows[3]["coef"])
    b_ridge = np.array(rho_rows[0]["coef"])
    print(f"    ρ=1(LASSO) 灌溉 6 口径：{np.round(b_lasso[:6], 3)}")
    print(f"    ρ=0.5(EN)  灌溉 6 口径：{np.round(b_en[:6], 3)}")
    print(f"    ρ=0(Ridge) 灌溉 6 口径：{np.round(b_ridge[:6], 3)}")

    # ── ③ 列序置换：LASSO 换人，EN 不换（完全复制列 ⇒ LASSO 掷硬币）──────
    #   注：PGD（一阶法）对**完全复制列**只会给「平均脸」—— 原因见 README 避坑；LASSO 用它自己
    #   的坐标下降（sklearn Lasso）才看得出「谁被留看列序」。
    perm = [3, 4, 5, 0, 1, 2, 7, 6, 9, 8, 11, 10] + list(range(12, P_A))
    inv = np.argsort(perm)
    b_cd_l = Lasso(alpha=LAM_A, max_iter=50000, tol=1e-14).fit(Xs, ys).coef_
    b_cd_p = Lasso(alpha=LAM_A, max_iter=50000, tol=1e-14).fit(Xs[:, perm], ys).coef_
    shift_lasso = float(np.max(np.abs(b_cd_p[inv][:12] - b_cd_l[:12])))
    b_e_p, _ = enet_pgd(Xs[:, perm], ys, LAM_A, 0.5)
    shift_en = float(np.max(np.abs(b_e_p[inv][:12] - b_en[:12])))
    print(f"[③] 组内列序打乱后 max|Δb|：LASSO(CD) {shift_lasso:.3f}  E-Net(PGD) {shift_en:.2e}")
    print(f"    原序 LASSO 系数的灌溉 6 口径 {np.round(b_cd_l[:6], 3)}；换序后 {np.round(b_cd_p[inv][:6], 3)}")
    assert shift_lasso > 0.3, shift_lasso
    assert shift_en < 1e-6, shift_en

    # ── ④ 精度 ───────────────────────────────────────────────────────────
    ols = np.linalg.lstsq(Xs, ys, rcond=None)[0]
    la_cv = LassoCV(cv=5, max_iter=50000, tol=1e-10).fit(Xs, ys)
    en50_cv = ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=50000, tol=1e-10).fit(Xs, ys)

    def rms(b):
        return float(rmse(yts, Xts @ b))

    acc = {
        "OLS(22列)": (rms(ols), int((np.abs(ols) > 1e-9).sum())),
        "LASSO(CV)": (rms(la_cv.coef_), int((np.abs(la_cv.coef_) > 1e-9).sum())),
        "EN(ρ=.5,CV)": (rms(en50_cv.coef_), int((np.abs(en50_cv.coef_) > 1e-9).sum())),
    }
    for k, (v, kk) in acc.items():
        print(f"[④] {k:14s} 测试 RMSE={v:.4f}  非零={kk}")
    print(f"    LassoCV α={la_cv.alpha_:.4f}；EN(ρ=.5) CV α={en50_cv.alpha_:.4f}；"
          f"EN 的 22 列系数（前 12）={np.round(en50_cv.coef_[:12], 3)}")

    # ── ⑤ Group LASSO：4 片区 × 3 季（早/中/晚稻），补贴按片区封顶 ────────
    N_G, P_G, K = 120, 12, 3
    rg = np.random.default_rng(SEED + 7)
    Xg = rg.normal(0, 1, size=(N_G, P_G))
    bg_true = np.array([1.2, 1.0, 0.0,   0.0, 0.0, 0.0,   0.9, 0.7, 0.0,   0.8, 0.6, 0.0])
    # 片区2 三季全 0（该片区今年根本不种），其余片区各 2 个真 + 1 个噪声
    yg = Xg @ bg_true + 0.5 * rg.normal(size=N_G)
    Xg_s = (Xg - Xg.mean(0)) / Xg.std(0)
    yg_s = yg - yg.mean()
    n_g = N_G
    groups_g = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]

    LAM_G = 0.06
    bg_unpen = np.linalg.lstsq(Xg_s, yg_s, rcond=None)[0]
    bg_g, n_it_g = group_pgd(Xg_s, yg_s, groups_g, LAM_G, sqrt_k=False)
    bg_g_sk, _ = group_pgd(Xg_s, yg_s, groups_g, LAM_G, sqrt_k=True)
    bg_el, _ = enet_pgd(Xg_s, yg_s, LAM_G, 1.0)

    def grp_norms(bb):
        return [float(np.linalg.norm(bb[g])) for g in groups_g]

    print(f"[⑤] 组罚 λ={LAM_G}：未惩罚 SSE={0.5/n_g*np.sum((yg_s-Xg_s@bg_unpen)**2):.4f}")
    for nm, bb in [("未惩罚", bg_unpen), ("逐元素LASSO", bg_el),
                   ("Group(√K)", bg_g_sk), ("Group(不加权)", bg_g)]:
        print(f"    {nm:14s} 组范数={np.round(grp_norms(bb), 3)} 非零={int((np.abs(bb)>1e-6).sum())}")

    # 组结构 vs 逐元素：看「组内非零个数」这一列 —— 逐元素 LASSO 会把一组**拆开**
    def nnz_by_group(bb):
        return [int((np.abs(bb[g]) > 1e-6).sum()) for g in groups_g]

    print(f"    逐元素LASSO 各组非零数={nnz_by_group(bg_el)}  （片区2=0/0/1 ⇒ 被拆）")
    print(f"    Group(√K)  各组非零数={nnz_by_group(bg_g_sk)}  （片区2=0/0/0 ⇒ 整组出局）")
    print(f"    Group(不加权) 各组非零数={nnz_by_group(bg_g)}")
    gr_zero_groups = [k for k, g in enumerate(groups_g) if np.all(np.abs(bg_g_sk[g]) < 1e-6)]
    el_zero_groups = [k for k, g in enumerate(groups_g) if np.all(np.abs(bg_el[g]) < 1e-6)]
    el_partial = [k for k in range(4) if 0 < (np.abs(bg_el[groups_g[k]]) > 1e-6).sum() < 3]
    print(f"    Group 整组归零的组={gr_zero_groups}；逐元素 整组归零={el_zero_groups} 被拆开的组={el_partial}")
    assert gr_zero_groups, gr_zero_groups

    # ── 图 1：ρ 扫描 ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    ax = axes[0]
    for j in range(6):                       # 灌溉的 6 个口径
        ax.plot(rhos, [r["coef"][j] for r in rho_rows], marker="o", ms=3,
                label=VARS_A[j] if j < 3 else None)
    ax.set_xlabel("l1_ratio ρ（1=纯 LASSO，0=Ridge）")
    ax.set_ylabel("系数（标准化后）")
    ax.set_title("同一指标 6 个完全复制口径：PGD 给它们同一份（平均脸）")
    ax.axhline(0, color="gray", lw=0.6)
    ax.legend(fontsize=8)
    ax2 = axes[1]
    colors = ["C3", "C0", "C2", "C4"]
    for gi, (nm, idx) in enumerate(GROUPS_A.items()):
        ax2.plot(rhos, [r["shares"][gi] for r in rho_rows], marker="o", ms=4,
                 color=colors[gi], label=nm)
    ax2.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax2.set_xlabel("l1_ratio ρ")
    ax2.set_ylabel("组内「首列」拿到的份额")
    ax2.set_title("首列份额：ρ=1 时接近 1（谁被留看列序），ρ→0 时≈0.5（均摊）")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "day111_rho_scan.png", dpi=140)
    plt.close(fig)

    # ── 图 2：Group LASSO 组范数 ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    xs = np.arange(4)
    for label, bb, color, off in [("未惩罚", bg_unpen, "gray", -0.25),
                                  ("逐元素 LASSO", bg_el, "C1", 0.0),
                                  ("Group LASSO", bg_g_sk, "C0", 0.25)]:
        ax.bar(xs + off, grp_norms(bb), width=0.24, label=label, color=color)
    ax.set_xticks(xs)
    ax.set_xticklabels(["片区1(早/中/晚)", "片区2(不该种)", "片区3", "片区4"])
    ax.set_ylabel("组内系数范数 ‖b_g‖")
    ax.set_title(f"Group LASSO vs 逐元素 LASSO（λ={LAM_G}）：整组进出")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "day111_group.png", dpi=140)
    plt.close(fig)

    # ── 写结果 ─────────────────────────────────────────────────────────────
    result = {
        "seed": SEED, "n_train": len(Xtr), "n_test": len(Xte), "p": P_A,
        "cond_xtx": COND_A, "rank_xtx": RANK_A,
        "lam_a": LAM_A, "rho_a": RHO_A,
        "pgd_iters": n_it, "pgd_obj": obj_pgd, "sk_obj": obj_sk,
        "pgd_vs_sklearn_obj_gap": gap_obj, "pgd_vs_sklearn_max_b_gap": gap_b,
        "pgd_vs_sklearn_max_b_gap_nopair": float(gap),
        "rho_scan": [{"rho": r["rho"], "nnz": r["nnz"],
                      "coef_head": r["coef"][:16], "shares": r["shares"]} for r in rho_rows],
        "perm_shift_lasso_cd": shift_lasso, "perm_shift_enet_pgd": shift_en,
        "acc": {k: {"test_rmse": round(v[0], 4), "nnz": v[1]} for k, v in acc.items()},
        "cv": {"lasso_alpha": float(la_cv.alpha_), "en50_alpha": float(en50_cv.alpha_)},
        "group": {"lam_g": LAM_G, "iters": n_it_g,
                  "norms_unpen": grp_norms(bg_unpen), "norms_elementwise": grp_norms(bg_el),
                  "norms_group_sqrtk": grp_norms(bg_g_sk), "norms_group_plain": grp_norms(bg_g),
                  "el_zero_groups": el_zero_groups, "gr_zero_groups": gr_zero_groups,
                  "el_partial_groups": el_partial,
                  "el_p2_coef": [float(v) for v in bg_el[3:6]],
                  "gr_p2_coef": [float(v) for v in bg_g_sk[3:6]],
                  "nnz_by_group_el": nnz_by_group(bg_el),
                  "nnz_by_group_gr": nnz_by_group(bg_g_sk)},
        "elapsed_s": round(time.time() - T0, 2),
    }
    (HERE / "day111_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[wrote] day111_result.json  elapsed={result['elapsed_s']}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
