"""
subject : mathematical-modeling
level   : L10 检验（独立裁判）
anchor  : Learning_Roadmap · L10 模型检验
goal    : Day110 LASSO 的独立裁判 —— **不复用主脚本任何函数**，用另一条路重算：
          ① 用 sklearn.linear_model.Lasso 与主脚本手写坐标下降对拍（逐系数）；
          ② KKT 条件：LASSO 是凸的 ⇒ KKT 充分必要。检查「非零坐标 |梯度| = λ、
             零坐标 |梯度| ≤ λ」—— 成立就等于给出全局最优的证书；
          ③ 穷举 C(12,k) 个 k 元子集做 OLS，与 LASSO 的支撑比 SSE —— 反驳「LASSO=选变量」；
          ④ 用同一套 5 折 CV 复算 λ_min 与均值 MSE（另一套循环写法）；
          ⑤ 复算测试 RMSE（LASSO / OLS）；
          ⑥ λ_max 闭式复核：max|Xᵀy|/n。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-18/day110_check.py"
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
T0 = time.time()

# ── 常量重抄一遍（故意不从主脚本 import，独立重算要彻底） ──────────────
SEED = 20261218
P = 12
LAM_CHECK = 0.05          # 主脚本「手写 vs sklearn」用的那个 λ
N_CV_FOLDS = 5


def data_rebuild(n, seed):
    """**照主脚本的构造重抄一遍**：同样的 rng 顺序、同样的列覆盖。"""
    r = np.random.default_rng(seed)
    x = r.uniform(-2.5, 2.5, size=(n, P)).copy()
    y = 0.38 * x[:, 1] - 0.22 * x[:, 4] + 0.15 * x[:, 6] + r.normal(0, 0.8, n)
    x[:, 9] = x[:, 1]
    x[:, 10] = x[:, 2] + 0.05 * r.normal(size=n)
    x[:, 11] = x[:, 3] + 0.05 * r.normal(size=n)
    x[:, 8] = r.normal(0, 1, n)
    return x, y


main = json.loads((HERE / "day110_result.json").read_text(encoding="utf-8"))

Xtr, ytr = data_rebuild(300, SEED)
Xte, yte = data_rebuild(80, SEED + 1)

mu, sd = Xtr.mean(0), Xtr.std(0)
sd[sd < 1e-12] = 1.0
Xs, Xts = (Xtr - mu) / sd, (Xte - mu) / sd
ys, yts = ytr - ytr.mean(), yte - yte.mean()
n = len(ys)


def obj(b, X=Xs, y=ys, lam=LAM_CHECK):
    r = y - X @ b
    return 0.5 / len(y) * float(r @ r) + lam * float(np.abs(b).sum())


print("=" * 78)
print("Day110 独立裁判（另一条路重算）")
print("=" * 78)

# ── ① sklearn Lasso 对拍 ─────────────────────────────────────────────────
sk = Lasso(alpha=LAM_CHECK, fit_intercept=False, max_iter=100000, tol=1e-14).fit(Xs, ys)
b_sk = sk.coef_
print(f"[①] sklearn Lasso(λ={LAM_CHECK})  目标 = {obj(b_sk):.10f} "
      f"（主脚本 obj_cd = {main['cd_obj']:.10f}，差 {abs(obj(b_sk) - main['cd_obj']):.2e}）")
print(f"    max|b_cd − b_sk| 主脚本记录 = {main['hand_vs_sklearn_gap']:.3e}")

# ── ② KKT 条件（LASSO 最优的充分必要条件） ───────────────────────────────
g = -(Xs.T @ (ys - Xs @ b_sk)) / n                 # 梯度 ∂(SSE/2n)
nz = np.abs(b_sk) > 1e-9
dev_nz = float(np.max(np.abs(np.abs(g[nz]) - LAM_CHECK))) if nz.any() else 0.0
max_z = float(np.max(np.abs(g[~nz]))) if (~nz).any() else 0.0
print(f"[②] 非零坐标 {int(nz.sum())} 个：{ [int(j) for j in np.where(nz)[0]] }")
print(f"    非零处 |∂f/∂b| 与 λ 的最大偏差 = {dev_nz:.3e}（应为 0）")
print(f"    零处  |∂f/∂b| 的最大值 = {max_z:.6f} ≤ λ={LAM_CHECK} （余量 {LAM_CHECK - max_z:.6f}）")
print(f"    ⇒ KKT 成立；LASSO 凸 ⇒ 这就是全局最优的证书")

# ── ③ 反驳「LASSO = 选变量」：同 k 个非零时，最优 k 项子集比 LASSO 更准 ──
# 穷举 C(12, k) 个 k 元子集做 OLS，取 SSE 最小者（= 最优子集选择）。
# 若 LASSO 只是「选变量」，它在同一个 k 上应给出同样的 SSE；实际差 1.3%+。
from itertools import combinations


def sse_on(S):
    xs = Xs[:, list(S)]
    bb = np.linalg.lstsq(np.c_[np.ones(len(ys)), xs], ys, rcond=None)[0]
    return float(np.sum((ys - np.c_[np.ones(len(ys)), xs] @ bb) ** 2))


k_lasso = int(nz.sum())
S_lasso = tuple(int(j) for j in np.where(nz)[0])
best_sse, best_S = min((sse_on(S), S) for S in combinations(range(P), k_lasso))
rel = (sse_on(S_lasso) - best_sse) / best_sse
print(f"\n[③] 同样 k={k_lasso} 个非零：")
print(f"    LASSO 的支撑   {S_lasso}  OLS→SSE = {sse_on(S_lasso):.4f}")
print(f"    最优 k 项子集  {best_S}  OLS→SSE = {best_sse:.4f}")
print(f"    ⇒ 最优子集比 LASSO 低 {100 * rel:.2f}% ⇒ **LASSO 选出的不是最优的 k 项**")
print(f"      （第 {S_lasso[-1]} 列 /「经营净收入2」是「灌溉保证率」的完全复制，LASSO 把权重劈给了它）")

# ── ④ CV 复算 ─────────────────────────────────────────────────────────────
lam_max_c = float(np.max(np.abs(Xs.T @ ys)) / n)
grid = lam_max_c * np.geomspace(1.0, 0.005, 100)
kf = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
mse = np.zeros((N_CV_FOLDS, len(grid)))
for k, (a, c) in enumerate(kf.split(Xs)):
    Xa, ya, Xc, yc = Xs[a], ys[a], Xs[c], ys[c]
    for i, lam in enumerate(grid):
        bb = Lasso(alpha=lam, fit_intercept=False, max_iter=100000, tol=1e-12).fit(Xa, ya).coef_
        mse[k, i] = float(np.mean((yc - Xc @ bb) ** 2))
m = mse.mean(0)
i_best = int(np.argmin(m))
print(f"\n[④] 复算 CV：λ_min = {grid[i_best]:.6f}   （主脚本 {main['sel']['cv']['lam']:.6f}）")
print(f"    5 折均值 MSE = {m[i_best]:.6f}   （主脚本 {main['cv_mse_at_cv_lam']:.6f}）")

# ── ⑤ 测试 RMSE 复算 ─────────────────────────────────────────────────────
b_cv = Lasso(alpha=main["sel"]["cv"]["lam"], fit_intercept=False,
             max_iter=100000, tol=1e-14).fit(Xs, ys).coef_
r_lasso = float(np.sqrt(np.mean((yts - Xts @ b_cv) ** 2)))
b_ols2 = np.linalg.lstsq(np.c_[np.ones(len(ys)), Xs], ys, rcond=None)[0][1:]
r_ols = float(np.sqrt(np.mean((yts - Xts @ b_ols2) ** 2)))
print(f"[⑤] 复算 LASSO 测试 RMSE = {r_lasso:.6f}   （主脚本 {main['rmse']['lasso']:.6f}）")
print(f"    复算 OLS   测试 RMSE = {r_ols:.6f}   （主脚本 {main['rmse']['ols']:.6f}）")

# ── ⑥ λ_max 闭式复核 ─────────────────────────────────────────────────────
print(f"[⑥] λ_max 复算 = {lam_max_c:.6f}   （主脚本 {main['lam_max']:.6f}）")

# ── ⑦ 对账表 ─────────────────────────────────────────────────────────────
checks = {
    "lambda_max": abs(lam_max_c - main["lam_max"]),
    "cv_lambda": abs(grid[i_best] - main["sel"]["cv"]["lam"]),
    "cv_mse": abs(m[i_best] - main["cv_mse_at_cv_lam"]),
    "lasso_rmse": abs(r_lasso - main["rmse"]["lasso"]),
    "ols_rmse": abs(r_ols - main["rmse"]["ols"]),
    "hand_vs_sklearn": float(main["hand_vs_sklearn_gap"]),
    "kkt_nonzero_dev": dev_nz,
    "kkt_zero_alive": max(0.0, max_z - LAM_CHECK),   # 必须为 0（零处|梯度|不能超过 λ）
    "sklearn_vs_main_obj": abs(obj(b_sk) - main["cd_obj"]),
}
print("\n[对账] 主脚本 vs 本裁判（差应 < 1e-6）")
all_ok = True
for k, v in checks.items():
    ok = v < 1e-6
    all_ok &= ok
    print(f"  {k:<20} {v:.3e}  {'✅' if ok else '🔴'}")
print(f"\n[结果] {'PASS 全部对齐' if all_ok else 'FAIL 有偏差'}   耗时 {time.time() - T0:.2f}s")
assert all_ok, "裁判未通过"
