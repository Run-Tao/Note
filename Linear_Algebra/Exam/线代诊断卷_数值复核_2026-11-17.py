"""线代启动诊断卷 2026-11-17 的数值复核：全部断言 PASS 才允许把答案写进卷子。

12 题 / 6 模块（只覆盖课堂已讲 + 有讲义的考点，未学章节不进卷）：
  A 行列式与代数余子式(LA-01)  B 方程组解的判别(LA-09)  C 矩阵运算与矩阵方程(LA-03)
  D 初等变换与矩阵的秩(LA-05)  E 伴随矩阵(LA-02)        F 线性相关性与线性表示(LA-06)

按 skill 硬规则：不利结果/边界（det=0 不等于无解、|A*|=|A|^{n-1}、表示不唯一等）
必须显式写成断言，不许只报喜。用 sympy 精确有理数，不用浮点。
"""
import sys
import sympy as sp

sys.stdout.reconfigure(encoding="utf-8")

PASS = 0
FAIL = 0


def chk(cond, label, detail=""):
    global PASS, FAIL
    if bool(cond):
        PASS += 1
        print(f"  PASS  {label}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {label}" + (f"  [{detail}]" if detail else ""))


print("=" * 64)
print("线代启动诊断卷 2026-11-17 · 数值复核")
print("=" * 64)

# ---------- 模块 A：行列式与代数余子式 (LA-01) ----------
print("\n[模块 A · 行列式与代数余子式]")
A1 = sp.Matrix([[2, 1, 3], [1, 3, 2], [3, 2, 1]])
a1_det = A1.det()
chk(a1_det == -18, "A1 行列式值", f"det={a1_det}")

A2 = sp.Matrix([[1, 2, 3], [0, 1, 4], [2, 3, 1]])
a2_det = A2.det()
# a12 的代数余子式 A12 = (-1)^{1+2} * M12 = -det([[0,4],[2,1]])
a2_cof12 = (-1) ** (1 + 2) * A2.minor_submatrix(0, 1).det()
chk(a2_det == -1, "A2 |A|", f"det={a2_det}")
chk(a2_cof12 == 8, "A2 代数余子式 A12", f"A12={a2_cof12}")
# 用伴随矩阵验证：A * adj(A) = |A| I
chk(sp.simplify(A2 * A2.adjugate() - a2_det * sp.eye(3)) == sp.zeros(3), "A2 A·adj=|A|I 一致")

# ---------- 模块 B：线性方程组解的判别 (LA-09) ----------
print("\n[模块 B · 线性方程组解的判别]")
lam = sp.symbols("lam")
# B1: x+y+lam*z=1; x+lam*y+z=1; lam*x+y+z=1
Cb = sp.Matrix([[1, 1, lam], [1, lam, 1], [lam, 1, 1]])
bb = sp.Matrix([1, 1, 1])
aug_b = Cb.row_join(bb)
det_b = sp.factor(Cb.det())
chk(det_b == -(lam - 1) ** 2 * (lam + 2), "B1 系数行列式因式分解", f"det={det_b}")
# λ=1：系数与增广秩都为 1 → 无穷多解
chk(Cb.subs(lam, 1).rank() == 1 and aug_b.subs(lam, 1).rank() == 1, "B1 λ=1 无穷多解", "rank=rank=1<3")
# λ=-2：系数秩 2、增广秩 3 → 无解（不利结果：det=0 不代表一定无解，也可能无穷多）
chk(Cb.subs(lam, -2).rank() == 2 and aug_b.subs(lam, -2).rank() == 3, "B1 λ=-2 无解", "rank(A)=2<rank(aug)=3")
# λ=0：det≠0 唯一解
sol0 = sp.linsolve((Cb.subs(lam, 0), bb), sp.symbols("x y z"))
chk(len(sol0) == 1, "B1 λ=0 唯一解", f"sol={sol0}")

# B2: 齐次 x+y+z=0; x-y+2z=0; 2x+y+3z=0
C2 = sp.Matrix([[1, 1, 1], [1, -1, 2], [2, 1, 3]])
det_b2 = C2.det()
chk(det_b2 == -1, "B2 齐次系数行列式", f"det={det_b2}")
chk(C2.rank() == 3, "B2 只有零解", "rank=3=未知数个数")

# ---------- 模块 C：矩阵运算与矩阵方程 (LA-03) ----------
print("\n[模块 C · 矩阵运算与矩阵方程]")
Ac = sp.Matrix([[1, 2], [1, 3]])
Bc = sp.Matrix([[1, 1], [0, 1]])
Xc = Ac.inv() * Bc
chk(sp.simplify(Ac * Xc - Bc) == sp.zeros(2), "C1 AX=B 解正确", f"X={Xc.tolist()}")
chk(Xc == sp.Matrix([[3, 1], [-1, 0]]), "C1 X 元素值")

An = sp.Matrix([[1, 1], [0, 1]])
for n in [1, 2, 3, 5]:
    chk(An**n == sp.Matrix([[1, n], [0, 1]]), f"C2 A^{n}=[[1,n],[0,1]]", f"got={An**n}")

# ---------- 模块 D：初等变换与矩阵的秩 (LA-05) ----------
print("\n[模块 D · 初等变换与矩阵的秩]")
D1 = sp.Matrix([[1, 2, 3], [2, 4, 6], [1, 1, 1]])
chk(D1.rank() == 2, "D1 秩", f"rank={D1.rank()}")

t = sp.symbols("t")
Dt = sp.Matrix([[1, 2, 3], [2, t, 4], [3, 6, t]])
det_dt = sp.factor(Dt.det())
chk(det_dt == (t - 4) * (t - 9), "D2 含参行列式因式分解", f"det={det_dt}")
# 不利结果：det=0 的两个值都要验证秩确实是 2（存在一个 2 阶非零子式），不是更低
for tv in [4, 9]:
    M = Dt.subs(t, tv)
    two_by_two_nonzero = any(
        M.extract([i, j], [k, l]).det() != 0
        for i in range(3) for j in range(i + 1, 3)
        for k in range(3) for l in range(k + 1, 3)
    )
    chk(M.rank() == 2 and two_by_two_nonzero, f"D2 t={tv} 秩恰为2", f"rank={M.rank()}")

# ---------- 模块 E：伴随矩阵 (LA-02) ----------
print("\n[模块 E · 伴随矩阵]")
Ae = sp.Matrix([[1, 2], [3, 4]])
e_det = Ae.det()
e_adj = Ae.adjugate()
e_inv = Ae.inv()
chk(e_det == -2, "E2 |A|", f"det={e_det}")
chk(e_adj == sp.Matrix([[4, -2], [-3, 1]]), "E2 伴随矩阵", f"adj={e_adj.tolist()}")
chk(e_inv == sp.Matrix([[-2, 1], [sp.Rational(3, 2), sp.Rational(-1, 2)]]), "E2 逆矩阵", f"A^-1={e_inv.tolist()}")
# E1: 3 阶 |A|=2 → |A*|=|A|^{n-1}=2^2=4（常见错：写成 |A|^n=8）
n = 3
detA = 2
chk(detA ** (n - 1) == 4, "E1 |A*|=|A|^{n-1}", f"=2^2=4, 若误用2^3=8")
chk(detA ** n == 8, "E1 不利结果：|A|^n=8 是错的", "用来对照，不是答案")
# (A*)^{-1} = A/|A|
chk(sp.simplify(Ae.adjugate().inv() - Ae / e_det) == sp.zeros(2), "E2 (A*)^-1=A/|A| 一致")

# ---------- 模块 F：线性相关性与线性表示 (LA-06) ----------
print("\n[模块 F · 线性相关性与线性表示]")
F = sp.Matrix([[1, 1, 0], [0, 1, 1], [1, 0, 1]])  # 三行向量
chk(F.det() == 2 and F.rank() == 3, "F1 向量组线性无关", f"det={F.det()}, rank={F.rank()}")

a1, a2, a3 = sp.Matrix([1, 0, 1]), sp.Matrix([0, 1, 1]), sp.Matrix([1, 1, 2])
beta = sp.Matrix([1, 2, 3])
Mf = a1.row_join(a2).row_join(a3)  # 列向量组
chk(a3 == a1 + a2, "F2 a3=a1+a2（向量组线性相关的根源）")
chk(Mf.rank() == 2, "F2 向量组秩=2<3（线性相关）", f"rank={Mf.rank()}")
chk(sp.Matrix.hstack(a1, a2).rank() == 2, "F2 a1,a2 自身线性无关")
# beta 可表示，且不唯一：两组不同系数都成立
chk(sp.simplify(1*a1 + 2*a2 + 0*a3 - beta) == sp.zeros(3, 1), "F2 表示① beta=a1+2a2")
chk(sp.simplify(0*a1 + 1*a2 + 1*a3 - beta) == sp.zeros(3, 1), "F2 表示② beta=a2+a3（不唯一）")
# 不利结果：表示不唯一，不能写"唯一表示"

# ---------- 汇总 ----------
print("\n" + "=" * 64)
print(f"汇总：{PASS} PASS / {FAIL} FAIL  （总计 {PASS + FAIL} 条断言）")
if FAIL:
    print("存在 FAIL —— 不允许把答案写进卷子，先查题目建模。")
    sys.exit(1)
else:
    print("全部 PASS —— 允许把答案写进诊断卷。")
print("=" * 64)
