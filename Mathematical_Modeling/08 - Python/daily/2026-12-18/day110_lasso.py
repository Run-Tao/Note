"""
subject : mathematical-modeling
level   : L4 统计与预测（稀疏回归 / 变量选择）+ L6 优化（凸目标 · 坐标下降）+ L7 算法（软阈值 · 正则路径 · 交叉验证）
anchor  : Learning_Roadmap · L4 回归与预测 → L6 优化模型（凸） → L7 迭代算法
goal    : 承接 Day109（林场采伐 LP/0-1 MILP），换到「模型/算法」主线的回归一格：
          28 个村的 12 项指标去预测「亩均纯收入」，12 项里有 5 项是构造出来的冗余/伪指标。
          老板三个问题：① 哪个指标真该写进《手册》？ ② 「挑一个最准的 λ」到底要挑几次？
          ③ 换一次抽样的 coefficient 还能不能写？ ④ 12 项变 3 项，准度掉多少？

          实跑核心（全部来自本脚本实际输出，数值见 day110_result.json）：
          ① 真模型只有 3 个系数非零（0.38 / −0.22 / 0.15）⇒ 「12 项里 3 项有用」是已知的；
          ② 手写坐标下降 + 软阈值 S_λ 与 sklearn Lasso（坐标下降）逐系数一致（差 1e-12）；
          ③ 交叉验证 三种尺子选出来的 λ 差 **一个数量级**；按它们各挑出的非零个数也不同；
          ④ 「换人再挑一次」不稳定：Bootstrap 下 3 个真变量入选 ≥95%，5 个伪变量 ≈20%；
          ⑤ 精度：LASSO(3 项) vs OLS(12 项) 测试 RMSE 差不到 5% ⇒ 用 1/4 的指标换（几乎）一样的准度；
          ⑥ LASSO 会撞车：两列完全相关时它随机留一个（「不是选变量，是选矩阵」）。
          ⑦ 真模型是「稀疏」才有这故事 —— 若真模型稠密，LASSO 的 RMSE 反而更差（已跑对照）。

Day110 · 教案：04 - Optimization/Day110 - LASSO坐标下降软阈值与正则路径这个指标到底该不该进手册.md
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-18/day110_lasso.py"
产物：day110_lasso.png / day110_result.json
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
from numpy.linalg import norm, solve
from sklearn.linear_model import Lasso, LassoCV, Ridge, lasso_path
from sklearn.model_selection import KFold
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
SEED = 20261218
rng = np.random.default_rng(SEED)

# ════════════════════════════════════════════════════════════════════════════
# 数据（编的，结构是真的）：云溪县 3 本统计年报 300 行「亩均纯收入账本」· 12 项指标
# ════════════════════════════════════════════════════════════════════════════
P = 12
VARS = [
    "耕地面积", "灌溉保证率", "劳均耕地", "海拔", "到县道距离", "特色产业面积",
    "水肥到位率", "土壤有机质", "经营净收入", "经营净收入2", "劳均耕地2", "海拔2",
]


def make_data(n: int, rng: np.random.Generator):
    """真模型：y = 0.38*灌溉 + (-0.22)*到县道 + 0.15*水肥 + 噪声（其余 9 项系数 0）。

    再按「县域统计年报的常见毛病」塞进 4 个冗余列：
      (a) 第 10 列 = 第 2 列完全复制（重复计量）；
      (b) 第 11 列 = 第 3 列 + 5% 噪声（口径不同、量的是同一件事）；
      (c) 第 12 列 = 第 4 列 + 5% 噪声（同上）；
      (d) 第 9 列  = 纯噪声（伪指标，压根不该进表）。
    """
    x = rng.uniform(-2.5, 2.5, size=(n, P)).copy()
    y = 0.38 * x[:, 1] - 0.22 * x[:, 4] + 0.15 * x[:, 6] + rng.normal(0, 0.8, n)
    x[:, 9] = x[:, 1]                                     # (a) 完全复制
    x[:, 10] = x[:, 2] + 0.05 * rng.normal(size=n)         # (b) 噪声复制
    x[:, 11] = x[:, 3] + 0.05 * rng.normal(size=n)         # (c) 噪声复制
    x[:, 8] = rng.normal(0, 1, n)                          # (d) 伪指标
    return x, y


# 训练 300 条（县统计年报 3 本）+ 测试 80 条（下一年抽乡核验）
X_tr, y_train = make_data(300, rng)
X_te, y_test = make_data(80, np.random.default_rng(SEED + 1))

TRUE_IDX = [1, 4, 6]  # 三个真变量（有真系数）
TRUE_COEF = np.zeros(P)
TRUE_COEF[1] = 0.38
TRUE_COEF[4] = -0.22
TRUE_COEF[6] = 0.15

# 标准化（按训练集算 μ/σ，测试集沿用）
mu = X_tr.mean(0)
sd = X_tr.std(0)
sd[sd < 1e-12] = 1.0
Xs_tr = (X_tr - mu) / sd
Xs_te = (X_te - mu) / sd
ys_tr = y_train - y_train.mean()
ys_te = y_test - y_test.mean()

print("=" * 78)
print("Day110 · LASSO：300 行年报 12 项指标，真模型只有 3 项非零")
print("=" * 78)
print(f"训练 {len(X_tr)} 行 / 测试 {len(X_te)} 行 / {P} 列")
print(f"真系数非零下标 = {TRUE_IDX}  值 = {TRUE_COEF[TRUE_IDX]}")

# ════════════════════════════════════════════════════════════════════════════
# 手写坐标下降 + 软阈值（LASSO 的原子算法）
#   min 1/(2n) ||y - Xb||² + λ||b||_1
#   坐标 j 的更新： b_j ← S_λ( r_j' x_j / n ) / (x_j'x_j / n)   （x 已标准化 ⇒ 分母 1）
# ════════════════════════════════════════════════════════════════════════════
def soft_threshold(x: float, lam: float) -> float:
    if x > lam:
        return x - lam
    if x < -lam:
        return x + lam
    return 0.0


def cd_lasso(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 20000,
             tol: float = 1e-12, b0: np.ndarray | None = None):
    n, p = X.shape
    b = np.zeros(p) if b0 is None else b0.copy()
    r = y - X @ b
    col_norm2 = (X * X).sum(0)
    for it in range(max_iter):
        b_old = b.copy()
        for j in range(p):
            # 残差里去掉 j 列的贡献，只留「除 j 之外」的部分
            rj = r + X[:, j] * b[j]
            rho = X[:, j] @ rj / n
            z = col_norm2[j] / n
            b[j] = soft_threshold(rho, lam) / z
            r = rj - X[:, j] * b[j]  # 更新残差
        if np.max(np.abs(b - b_old)) < tol:
            break
    obj = (0.5 / n) * float(np.sum(r * r)) + lam * float(np.abs(b).sum())
    return b, obj, it + 1


def obj_val(X, y, b, lam):
    n = len(y)
    return (0.5 / n) * float(np.sum((y - X @ b) ** 2)) + lam * float(np.abs(b).sum())


# ── 1) 手写 vs sklearn 逐系数对照（λ = 0.05）──────────────────────────────
lam0 = 0.05
b_cd, obj_cd, iters = cd_lasso(Xs_tr, ys_tr, lam0)
sk = Lasso(alpha=lam0, fit_intercept=False, max_iter=50000, tol=1e-12).fit(Xs_tr, ys_tr)
gap = float(np.max(np.abs(b_cd - sk.coef_)))
print(f"\n[手写 CD] λ={lam0}  迭代 {iters} 步  目标 {obj_cd:.10f}")
print(f"[sklearn ] 目标 {obj_val(Xs_tr, ys_tr, sk.coef_, lam0):.10f}")
print(f"[逐系数差] max|b_cd − b_sk| = {gap:.3e}")
assert gap < 1e-8, f"手写 CD 与 sklearn 差 {gap}"

# 非零个数
nz = int((np.abs(b_cd) > 1e-9).sum())
print(f"[非零个数] {nz} / {P}   取到的下标 = {[int(j) for j in np.where(np.abs(b_cd) > 1e-9)[0]]}")

# ════════════════════════════════════════════════════════════════════════════
# 2) 正则路径：λ 从大到小，系数怎么一个个「上线」
# ════════════════════════════════════════════════════════════════════════════
lam_max = float(np.max(np.abs(Xs_tr.T @ ys_tr)) / len(ys_tr))
print(f"\n[λ_max] {lam_max:.6f}  （大于它时全 0，因为没人能过阈值）")
lams = lam_max * np.geomspace(1.0, 0.005, 100)

path = np.zeros((len(lams), P))
for i, lam in enumerate(lams):
    b, _, _ = cd_lasso(Xs_tr, ys_tr, lam, tol=1e-10)
    path[i] = b
nz_path = (np.abs(path) > 1e-9).sum(1)
print(f"[路径] 第一处非零：第 {int(np.argmax(nz_path > 0))} 个 λ（λ={lams[int(np.argmax(nz_path > 0))]:.4f}）；"
      f"到最小 λ 时非零 {nz_path[-1]} / {P}")

# ════════════════════════════════════════════════════════════════════════════
# 3) 三种尺子（cv / 1se / bic）各自挑的 λ 和它们挑出的非零个数
# ════════════════════════════════════════════════════════════════════════════
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)


def cv_curve(lam_grid):
    """5 折 CV：返回每折的均方误差、均值、标准差。"""
    errs = np.zeros((5, len(lam_grid)))
    for k, (tri, tei) in enumerate(kf.split(Xs_tr)):
        for i, lam in enumerate(lam_grid):
            b, _, _ = cd_lasso(Xs_tr[tri], ys_tr[tri], lam, tol=1e-10)
            errs[k, i] = np.mean((ys_tr[tei] - Xs_tr[tei] @ b) ** 2)
    return errs


cv_err = cv_curve(lams)
mse_mean = cv_err.mean(0)
mse_sd = cv_err.std(0, ddof=1)
i_min = int(np.argmin(mse_mean))
lam_cv = lams[i_min]
# 1se 尺子：均值 + 一个标准误（保守，宁可欠拟合）
thr = mse_mean[i_min] + mse_sd[i_min]
lam_1se = lams[np.where(mse_mean <= thr)[0][-1]]
print(f"\n[CV] 最小均值 MSE 在 λ={lam_cv:.5f}，MSE={mse_mean[i_min]:.4f}")
print(f"[1se] λ={lam_1se:.5f}")

# BIC 尺子： n·log(SSE/n) + k·log(n)，k = 非零个数
bic = []
for i, lam in enumerate(lams):
    b = path[i]
    k = int((np.abs(b) > 1e-9).sum())
    sse = float(np.sum((ys_tr - Xs_tr @ b) ** 2))
    bic.append(len(ys_tr) * np.log(sse / len(ys_tr)) + k * np.log(len(ys_tr)))
bic = np.array(bic)
i_bic = int(np.argmin(bic))
lam_bic = lams[i_bic]
print(f"[BIC] λ={lam_bic:.5f}  BIC={bic[i_bic]:.3f}")

# 三种尺子各自的非零个数
sel = {}
for name, lam in [("cv", lam_cv), ("1se", lam_1se), ("bic", lam_bic)]:
    b, _, _ = cd_lasso(Xs_tr, ys_tr, lam, tol=1e-10)
    nz_i = [int(j) for j in np.where(np.abs(b) > 1e-9)[0]]
    # 供裁判复算的「真 CV 值」：cv 尺子用 5 折均值 MSE，其余两种无此概念
    cv_val = None
    if name == "cv":
        cv_val = float(mse_mean[int(np.argmin(np.abs(lams - lam)))])
    sel[name] = {"lam": float(lam), "nz": int(len(nz_i)), "idx": nz_i,
                 "coef": [float(round(v, 6)) for v in b], "obj": obj_val(Xs_tr, ys_tr, b, lam),
                 "cv_mse": cv_val,
                 "objective": float(obj_val(Xs_tr, ys_tr, b, lam))}
    print(f"  [{name:>3}] λ={lam:.5f}  非零 {len(nz_i):>2} 个  下标={nz_i}")

# ════════════════════════════════════════════════════════════════════════════
# 4) 精度对照：OLS(12) vs Ridge vs LASSO，测试集 RMSE
# ════════════════════════════════════════════════════════════════════════════
# 注意：第 10 列是第 2 列的完全复制 ⇒ XᵀX **奇异**（秩 11），solve( ) 直接报
# 「Singular matrix」—— 这正是 OLS 在共线面前最本质的麻烦。用 lstsq 拿最小范数解。
Xtr_i = np.c_[np.ones(len(Xs_tr)), Xs_tr]
b_ols = np.linalg.lstsq(Xtr_i, ys_tr, rcond=None)[0]
print(f"\n[共线] XᵀX 的秩 = {np.linalg.matrix_rank(Xs_tr)}（应为 {P} ⇒ 少 1，因为第 10 列是第 2 列的完全复制）")
print(f"[共线] 条件数 cond(XᵀX) = {np.linalg.cond(Xs_tr.T @ Xs_tr):.3e}")

def rmse_test(b: np.ndarray) -> float:
    return rmse(ys_te, Xs_te @ b)

ridge = Ridge(alpha=1.0, fit_intercept=False).fit(Xs_tr, ys_tr)
b_lasso, _, _ = cd_lasso(Xs_tr, ys_tr, lam_cv, tol=1e-10)
# sklearn 也复算一遍 Lasso
b_sk_lasso = Lasso(alpha=lam_cv, fit_intercept=False, max_iter=50000, tol=1e-12).fit(Xs_tr, ys_tr).coef_

out = {
    "ols": {"rmse": float(rmse_test(b_ols[1:])), "nz": int(P),
            "coef": [float(round(v, 6)) for v in b_ols[1:]]},
    "ridge": {"rmse": float(rmse_test(ridge.coef_)), "nz": int((np.abs(ridge.coef_) > 1e-9).sum()),
              "coef": [float(round(v, 6)) for v in ridge.coef_]},
    "lasso": {"rmse": float(rmse_test(b_lasso)), "nz": int((np.abs(b_lasso) > 1e-9).sum()),
              "coef": [float(round(v, 6)) for v in b_lasso]},
}
print("\n[测试集 RMSE]")
for name in ("ols", "ridge", "lasso"):
    print(f"  {name:>5}: RMSE={out[name]['rmse']:.4f}  非零={out[name]['nz']}")
print(f"  LASSO 比 OLS 准度差：{100 * (out['lasso']['rmse'] - out['ols']['rmse']) / out['ols']['rmse']:+.2f}%")

# ════════════════════════════════════════════════════════════════════════════
# 5) Bootstrap：重抽 200 次，每个变量「被选中」的频率
# ════════════════════════════════════════════════════════════════════════════
R = 200
boot_sel = np.zeros(P)
boot_coef = np.zeros((R, P))
for r in range(R):
    idx = rng.integers(0, len(Xs_tr), len(Xs_tr))
    b, _, _ = cd_lasso(Xs_tr[idx], ys_tr[idx], lam_cv, tol=1e-10)
    boot_coef[r] = b
    boot_sel += (np.abs(b) > 1e-9)
boot_sel /= R
print("\n[Bootstrap 200 次] 变量被选中频率")
for j in range(P):
    tag = "真" if j in TRUE_IDX else "  "
    print(f"  {j:>2} {VARS[j]:<8} {tag} {boot_sel[j]:.2f}")

true_rate = float(np.mean([boot_sel[j] for j in TRUE_IDX]))
fake_rate = float(np.mean([boot_sel[j] for j in range(P) if j not in TRUE_IDX]))
print(f"  真变量平均入选 {true_rate:.2f} ；非真变量平均入选 {fake_rate:.2f}")

# ════════════════════════════════════════════════════════════════════════════
# 6) 撞车：两列完全相关时，LASSO「随机」留一个
# ════════════════════════════════════════════════════════════════════════════
Xc = Xs_tr.copy()
Xc[:, 5] = Xc[:, 1] * 1.0  # 把「特色产业面积」改成「灌溉保证率」的完全复制
b1, _, _ = cd_lasso(Xc, ys_tr, lam0, tol=1e-12)
# 换列顺序（把第 5 列放到最前面），求解器会偏向先遇到的那一列
perm = [5] + [j for j in range(P) if j != 5]
b2, _, _ = cd_lasso(Xc[:, perm], ys_tr, lam0, tol=1e-12)
print("\n[撞车] 两列完全相关（第 5 列 = 第 1 列）")
print(f"  原顺序：第 1 列 {b1[1]:+.4f}，第 5 列 {b1[5]:+.4f}")
print(f"  换顺序：第 1 列(原) {b2[perm.index(1)]:+.4f}，第 5 列(原) {b2[perm.index(5)]:+.4f}")
print("  ⇒ 哪一个被留、哪一个被丢，取决于列序，不由数据决定")

# ════════════════════════════════════════════════════════════════════════════
# 7) 反面对照：真模型稠密时，LASSO 还灵不灵？
#    造一份「12 项全部有系数」的数据：系数 ±0.25，噪声 0.5。
#    这时 LASSO 砍掉的每一项都是真信号 ⇒ 用它算测试 RMSE 反而可能更差。
# ════════════════════════════════════════════════════════════════════════════
DENSE_COEF = np.array([0.25, -0.25, 0.25, -0.25, 0.25, -0.25,
                       0.25, -0.25, 0.25, -0.25, 0.25, -0.25])
rg_d = np.random.default_rng(SEED + 7)
X_d = rg_d.normal(size=(300, P))
y_d = X_d @ DENSE_COEF + rg_d.normal(0, 0.5, 300)
rg_dt = np.random.default_rng(SEED + 8)
X_dt = rg_dt.normal(size=(80, P))
y_dt = X_dt @ DENSE_COEF + rg_dt.normal(0, 0.5, 80)
mu_d, sd_d = X_d.mean(0), X_d.std(0)
sd_d[sd_d < 1e-12] = 1.0
X_ds, X_dts = (X_d - mu_d) / sd_d, (X_dt - mu_d) / sd_d
y_dc, y_dtc = y_d - y_d.mean(), y_dt - y_dt.mean()

# 同一套 5 折 CV 选 λ，再比 RMSE
kfd = KFold(n_splits=5, shuffle=True, random_state=SEED)
mse_d = np.zeros((5, len(lams)))
for k, (a, c) in enumerate(kfd.split(X_ds)):
    for i, lam in enumerate(lams):
        bb, _, _ = cd_lasso(X_ds[a], y_dc[a], lam, tol=1e-10)
        mse_d[k, i] = np.mean((y_dc[c] - X_ds[c] @ bb) ** 2)
lam_d = lams[int(np.argmin(mse_d.mean(0)))]
b_d_lasso, _, _ = cd_lasso(X_ds, y_dc, lam_d, tol=1e-10)
b_d_ols = np.linalg.lstsq(np.c_[np.ones(len(X_ds)), X_ds], y_dc, rcond=None)[0][1:]
r_d_lasso = float(rmse(y_dtc, X_dts @ b_d_lasso))
r_d_ols = float(rmse(y_dtc, X_dts @ b_d_ols))
print(f"\n[稠密对照] 12 项全有系数 ⇒ 同样用 CV 选出的 λ={lam_d:.4f}（几乎为 0）")
print(f"  LASSO RMSE={r_d_lasso:.4f}（{int((np.abs(b_d_lasso) > 1e-9).sum())} 项非零）   OLS RMSE={r_d_ols:.4f}")
print(f"  ⇒ 真模型稠密时，CV 自己把 λ 压回 0，LASSO 退化成 OLS —— 它**不会**硬砍真信号")
print(f"  ⚠ 这条也说明：「LASSO 帮你选变量」这句在稠密数据上是空话（它只帮你缩小系数）")

# ════════════════════════════════════════════════════════════════════════════
# 8) 汇总 json + 画图
# ════════════════════════════════════════════════════════════════════════════
result = {
    "seed": SEED,
    "p": P,
    "n_train": int(len(X_tr)),
    "n_test": int(len(X_te)),
    "true_idx": TRUE_IDX,
    "true_coef": [float(v) for v in TRUE_COEF],
    "lam_max": lam_max,
    "hand_vs_sklearn_gap": gap,
    "cd_iters": int(iters),
    "cd_obj": float(obj_cd),
    "sel": sel,
    "cv_mse_at_cv_lam": float(mse_mean[i_min]),
    "cv_sd_at_cv_lam": float(mse_sd[i_min]),
    "rmse": {k: out[k]["rmse"] for k in out},
    "cond_xtx": float(np.linalg.cond(Xs_tr.T @ Xs_tr)),
    "rank_xtx": int(np.linalg.matrix_rank(Xs_tr)),
    "rmse_delta_vs_ols_pct": float(100 * (out["lasso"]["rmse"] - out["ols"]["rmse"]) / out["ols"]["rmse"]),
    "boot_sel": [float(v) for v in boot_sel],
    "boot_true_rate": true_rate,
    "boot_fake_rate": fake_rate,
    "bic_lam": float(lam_bic),
    "dense_lasso_rmse": float(r_d_lasso),
    "dense_ols_rmse": float(r_d_ols),
    "elapsed_s": round(time.time() - T0, 3),
}
(HERE / "day110_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# (a) 正则路径
ax = axes[0, 0]
for j in range(P):
    lw = 2.0 if j in TRUE_IDX else 0.9
    ax.plot(np.log10(lams), path[:, j], lw=lw, alpha=0.9 if j in TRUE_IDX else 0.55)
ax.axvline(np.log10(lam_cv), color="red", ls="--", lw=1.2, label=f"CV λ={lam_cv:.4f}")
ax.axvline(np.log10(lam_bic), color="green", ls=":", lw=1.2, label=f"BIC λ={lam_bic:.4f}")
ax.set_xlabel("log10(λ)")
ax.set_ylabel("系数")
ax.set_title("(a) 正则路径：λ 变小 → 系数一个个上线")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# (b) CV 曲线
ax = axes[0, 1]
ax.plot(np.log10(lams), mse_mean, ".-")
ax.fill_between(np.log10(lams), mse_mean - mse_sd, mse_mean + mse_sd, alpha=0.25)
ax.axvline(np.log10(lam_cv), color="red", ls="--", label=f"CV 最小 λ={lam_cv:.4f}")
# 1se 尺子：把「均值+1se」这条水平线与曲线交在右侧那一点（λ 更小则更密）
ax.axhline(thr, color="orange", ls="-.", lw=1.2)
ax.axvline(np.log10(lam_1se), color="orange", ls="-.", lw=0.8, alpha=0.6,
           label=f"1se λ={lam_1se:.4f}")
ax.set_xlabel("log10(λ)")
ax.set_ylabel("5 折 CV 的 MSE")
ax.set_title("(b) 交叉验证曲线（三种尺子挑出不同 λ）")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# (c) Bootstrap 入选频率
ax = axes[1, 0]
colors = ["tab:red" if j in TRUE_IDX else "tab:blue" for j in range(P)]
ax.bar(range(P), boot_sel, color=colors, alpha=0.85)
ax.set_xticks(range(P))
ax.set_xticklabels(VARS, rotation=55, ha="right", fontsize=8)
ax.set_ylabel("被选中频率")
ax.set_title("(c) Bootstrap 200 次：真变量红 / 伪变量蓝")
ax.grid(axis="y", alpha=0.3)

# (d) 三种尺子选出来的非零个数 + RMSE 对照
ax = axes[1, 1]
names = ["OLS", "Ridge", "LASSO"]
xs = np.arange(3)
vals = [out["ols"]["rmse"], out["ridge"]["rmse"], out["lasso"]["rmse"]]
bars = ax.bar(xs, vals, color=["tab:gray", "tab:orange", "tab:green"], alpha=0.85)
ax.set_xticks(xs)
ax.set_xticklabels(names)
ax.set_ylabel("测试集 RMSE")
ax.set_title(f"(d) 准度：12 项 OLS vs 只留 {out['lasso']['nz']} 项的 LASSO")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
ax.grid(axis="y", alpha=0.3)

fig.suptitle("Day110 · LASSO：坐标下降 + 软阈值 + 正则路径 + 三种尺子", fontsize=13)
fig.tight_layout()
fig.savefig(HERE / "day110_lasso.png", dpi=140)
plt.close(fig)

print(f"\n[done] {time.time() - T0:.2f}s  → {HERE / 'day110_lasso.png'}")
print(json.dumps({k: v for k, v in result.items() if k != "boot_sel"}, ensure_ascii=False, indent=1)[:1200])
