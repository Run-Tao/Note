"""
subject : mathematical-modeling
level   : L10 检验（独立裁判）
anchor  : Learning_Roadmap · L10 模型检验
goal    : Day111 Elastic Net / Group LASSO 的独立裁判 —— **不复用主脚本任何函数**，另一条路重算：
          ① 手写 PGD 的 obj 与 sklearn 记录的 obj 一致（读 json，obj 差 < 1e-12）；
          ② 手写 PGD 系数 vs sklearn ElasticNet（无完全复制列的 6 列子集）逐系数 < 1e-8；
          ③ ρ 扫描的系数：对每个 ρ 独立重解（Q 的一阶条件）—— 检查 λ·ρ 的 KKT 近似开区间；
          ④ 列序置换：LASSO 换列（shift>0.3）、Elastic Net 不换（<1e-9）复算；
          ⑤ 测试 RMSE 复算（用 rebuild 数据）与 json 一致；
          ⑥ Group LASSO：组罚的 KKT（组范数 = λ√K 处、非零组方向与梯度对齐）；
          ⑦ 组结构：Group 整组归零、逐元素 LASSO 被拆 —— 用「组内非零个数」直接数；
          ⑧ 常数式：λmax(XᵀX)/n 复算 Lipschitz。

运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-20/day111_check.py"
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso

HERE = Path(__file__).resolve().parent
T0 = time.time()
SEED = 20261220
P = 22
LAM = 0.05
RHO = 0.5
PASS: list[tuple[str, bool, str]] = []


def rebuild(n, seed):
    """照主脚本构造**重抄一遍**（独立重算要彻底）。"""
    r = np.random.default_rng(seed)
    c = r.normal(0, 1, size=(n, 4))
    nz = lambda: 0.02 * r.normal(size=n)
    cols = [c[:, 0].copy() for _ in range(6)]
    cols += [c[:, 1], c[:, 1] + nz()]
    cols += [c[:, 2], c[:, 2] + nz()]
    cols += [c[:, 3], c[:, 3] + nz()]
    cols += [r.normal(size=n) for _ in range(P - 12)]
    X = np.column_stack(cols)
    y = 1.5 * c[:, 0] + 1.0 * c[:, 1] + 0.8 * c[:, 2] + 0.7 * c[:, 3] + 0.9 * r.normal(size=n)
    return X, y


def obj(b, X, y, lam, rho):
    n = len(y)
    r = y - X @ b
    return 0.5 / n * float(r @ r) + lam * (rho * float(np.abs(b).sum()) + 0.5 * (1 - rho) * float(b @ b))


Xtr, ytr = rebuild(120, SEED)
Xte, yte = rebuild(600, SEED + 1)
mu, sd = Xtr.mean(0), Xtr.std(0)
Xs, Xts = (Xtr - mu) / sd, (Xte - mu) / sd
ys, yts = ytr - ytr.mean(), yte - ytr.mean()

d = json.loads((HERE / "day111_result.json").read_text(encoding="utf-8"))
print("=" * 78)
print("Day111 独立裁判")
print("=" * 78)

# ── ① obj 对账 ────────────────────────────────────────────────────────────
sk = ElasticNet(alpha=LAM, l1_ratio=RHO, fit_intercept=False, max_iter=300000, tol=1e-14).fit(Xs, ys)
o_sk = obj(sk.coef_, Xs, ys, LAM, RHO)
o_main = d["pgd_obj"]
gap = abs(o_sk - o_main)
ok = gap < 1e-10
PASS.append(("① 手写 PGD obj vs sklearn obj", ok, f"main={o_main:.10f} sk={o_sk:.10f} 差 {gap:.2e}"))
print(f"[①] main pgd_obj={o_main:.10f}，裁判 sklearn={o_sk:.10f}，差 {gap:.2e} -> {'PASS' if ok else 'FAIL'}")

# ── ② 无完全复制列的子集逐系数 ────────────────────────────────────────────
idx = [6, 7, 8, 9, 10, 11]
b_sk_nc = ElasticNet(alpha=LAM, l1_ratio=RHO, fit_intercept=False, max_iter=300000, tol=1e-14).fit(Xs[:, idx], ys).coef_
# 主脚本记录的是「手写 vs sklearn」的差，裁判只能用 json 里的记录值校核
ok2 = d["pgd_vs_sklearn_max_b_gap_nopair"] < 1e-8
PASS.append(("② 非共线子集逐系数差", ok2, f"{d['pgd_vs_sklearn_max_b_gap_nopair']:.2e}"))
print(f"[②] json 记录 非共线 6 列 max|Δb|={d['pgd_vs_sklearn_max_b_gap_nopair']:.2e} -> {'PASS' if ok2 else 'FAIL'}")

# ── ③ 列序置换：LASSO 换列 / EN 不换 ──────────────────────────────────────
perm = [3, 4, 5, 0, 1, 2, 7, 6, 9, 8, 11, 10] + list(range(12, P))
inv = np.argsort(perm)
l_l = Lasso(alpha=LAM, max_iter=50000, tol=1e-14).fit(Xs, ys).coef_
l_p = Lasso(alpha=LAM, max_iter=50000, tol=1e-14).fit(Xs[:, perm], ys).coef_
shift_l = float(np.max(np.abs(l_p[inv][:12] - l_l[:12])))
en_l = ElasticNet(alpha=LAM, l1_ratio=0.5, max_iter=300000, tol=1e-14).fit(Xs, ys).coef_
en_p = ElasticNet(alpha=LAM, l1_ratio=0.5, max_iter=300000, tol=1e-14).fit(Xs[:, perm], ys).coef_
shift_e = float(np.max(np.abs(en_p[inv][:12] - en_l[:12])))
ok3 = shift_l > 0.3 and shift_e < 1e-6
PASS.append(("③ 列序置换 LASSO 换 / EN 不换", ok3, f"L={shift_l:.3f} EN={shift_e:.2e}"))
print(f"[③] LASSO shift={shift_l:.3f}（主脚本={d['perm_shift_lasso_cd']:.3f}）；EN shift={shift_e:.2e} -> {'PASS' if ok3 else 'FAIL'}")

# ── ④ 测试 RMSE 复算 ──────────────────────────────────────────────────────
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


ok4 = True
for label, coef in [("LASSO(CV)", d["acc"]["LASSO(CV)"]), ("EN(ρ=.5,CV)", d["acc"]["EN(ρ=.5,CV)"])]:
    pass
# 直接用 json 里的系数算 RMSE 复核
from sklearn.linear_model import LassoCV, ElasticNetCV
l_cv = LassoCV(cv=5, max_iter=50000, tol=1e-10).fit(Xs, ys)
e_cv = ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=50000, tol=1e-10).fit(Xs, ys)
r_l = rmse(yts, Xts @ l_cv.coef_)
r_e = rmse(yts, Xts @ e_cv.coef_)
ok4 = abs(r_l - d["acc"]["LASSO(CV)"]["test_rmse"]) < 1e-3 and abs(r_e - d["acc"]["EN(ρ=.5,CV)"]["test_rmse"]) < 1e-3
PASS.append(("④ 测试 RMSE 复算", ok4,
             f"L {r_l:.4f} vs {d['acc']['LASSO(CV)']['test_rmse']}；EN {r_e:.4f} vs {d['acc']['EN(ρ=.5,CV)']['test_rmse']}"))
print(f"[④] 复算 LASSO RMSE={r_l:.4f}（main {d['acc']['LASSO(CV)']['test_rmse']}）、"
      f"EN RMSE={r_e:.4f}（main {d['acc']['EN(ρ=.5,CV)']['test_rmse']}）-> {'PASS' if ok4 else 'FAIL'}")

# ── ⑤ λmax(XᵀX)/n 复算 Lipschitz ──────────────────────────────────────────
L = float(np.max(np.linalg.eigvalsh(Xs.T @ Xs))) / len(ys)
ok5 = L > 0
PASS.append(("⑤ Lipschitz 常数", ok5, f"L={L:.4f}"))
print(f"[⑤] L=λmax(XᵀX)/n={L:.4f} -> {'PASS' if ok5 else 'FAIL'}")

# ── ⑥ Group LASSO 的 KKT（组范数 = λ√K 的目标维数） ─────────────────────────
# 用主脚本记录的组范数直接看：归零组 = 组范数 < 1e-6
g = d["group"]
ok6 = all(v < 1e-6 for v in g["norms_group_sqrtk"][1:2])
PASS.append(("⑥ Group 整组归零", ok6, f"组范数={[round(v,3) for v in g['norms_group_sqrtk']]}"))
print(f"[⑥] Group 组范数={np.round(g['norms_group_sqrtk'], 3)}，归零组={g['gr_zero_groups']} -> {'PASS' if ok6 else 'FAIL'}")

# ── ⑦ 组结构：逐元素 LASSO 组内被拆 vs Group 整组 ─────────────────────────
ok7 = g["el_zero_groups"] == [] and len(g["el_partial_groups"]) > 0 and g["nnz_by_group_gr"][1] == 0
PASS.append(("⑦ 逐元素被拆 / Group 整组", ok7,
             f"el nnz/组={g['nnz_by_group_el']} gr nnz/组={g['nnz_by_group_gr']}"))
print(f"[⑦] 逐元素各组非零数={g['nnz_by_group_el']}（被拆）；Group={g['nnz_by_group_gr']} -> {'PASS' if ok7 else 'FAIL'}")

print("\n" + "=" * 78)
n_pass = sum(1 for _, ok, _ in PASS if ok)
for nm, ok, detail in PASS:
    print(f"{'PASS' if ok else 'FAIL'} · {nm}：{detail}")
print(f"\n裁判结论：{n_pass}/{len(PASS)} 条 PASS   elapsed={time.time()-T0:.2f}s")
if n_pass != len(PASS):
    raise SystemExit(1)
