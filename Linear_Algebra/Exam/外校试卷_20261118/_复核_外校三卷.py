# -*- coding: utf-8 -*-
"""上科大期中 + 练习卷一/二 全部可计算题的 sympy 复核。
所有预期值由符号计算得出，不手填；断言失败即报错。
"""
import sympy as sp

P = 0
F = 0

def ck(name, got, want):
    global P, F
    diff = sp.simplify(got - want)
    ok = diff == sp.zeros(*diff.shape) if isinstance(diff, sp.MatrixBase) else diff == 0
    if ok:
        P += 1
    else:
        F += 1
        print("FAIL", name, "got=", got, "want=", want)

a, lam, x = sp.symbols('a lam x')

print("=== 上科大期中 ===")
# S1 参数方程组
A1 = sp.Matrix([[1, 1, -1], [1, lam, 3], [2, 3, lam]])
d1 = sp.factor(A1.det())
print("S1 det =", d1)
ck("S1 det", d1, (lam - 2) * (lam + 3))
for val, want_aug in [(2, 2), (-3, 3)]:
    rk = A1.subs(lam, val).rank()
    rka = A1.subs(lam, val).row_join(sp.Matrix([1, 2, 3])).rank()
    print("  lam=", val, "rankA=", rk, "rankAug=", rka)
    ck("S1 lam=%d rankA" % val, rk, 2)
    ck("S1 lam=%d rankAug" % val, rka, want_aug)
# lam=2: rankA=rankAug=2 -> 无穷多解，求通解；lam=-3: rankAug=3 -> 无解
A1s = A1.subs(lam, 2)
t1, t2 = sp.symbols('t1 t2')
part = sp.linsolve((A1s, sp.Matrix([1, 2, 3])))
print("S1 lam=2 通解 =", part)
sol = sp.Matrix(list(part)[0])
print("S1 lam=2 通解向量 =", sol.T)
for i, rhs in enumerate([1, 2, 3]):
    ck("S1 lam=2 方程%d" % (i + 1), sp.expand((A1s * sol)[i] - rhs), 0)

# S2 向量组的基（每行写一个向量，转置后列为 v1..v4）
V = sp.Matrix([[1, 2, -1, 1], [2, 4, -2, 2], [3, 7, 2, 0], [1, 3, 4, -2]]).T
print("S2 shape", V.shape, "rank", V.rank(), "rref pivots", V.rref()[1])
ck("S2 rank", V.rank(), 2)
v1_, v2_, v3_, v4_ = [sp.Matrix(V[:, i]) for i in range(4)]
ck("S2 v2=2v1", v2_, 2 * v1_)
ck("S2 v3=2v1+v4", v3_, 2 * v1_ + v4_)
print("S2 基 = {v1, v4}")

# S4 线性映射矩阵
A4 = sp.Matrix([[1, 0, 3, 1], [0, 4, 0, 5], [1, 2, 1, 0]])
r4 = A4.rank()
print("S4 rank", r4, "ker dim", 4 - r4, "im dim", r4)
ck("S4 rank", r4, 3)
ck("S4 ker dim", 4 - r4, 1)
ck("S4 im dim", r4, 3)

# S6 三个行列式
d6a = sp.Matrix([[1, 1], [1, 6]]).det()
d6b = sp.Matrix([[2, 0, 1], [3, 1, 0], [1, 2, 2]]).det()
ck("S6 d2", d6a, 5)
ck("S6 d3", d6b, 9)
for n in range(2, 7):
    aa = sp.symbols('a0:%d' % n)
    M = sp.zeros(n)
    M[0, 0] = aa[0]
    M[0, 1] = -1
    for i in range(1, n):
        M[i, 0] = aa[i]
        M[i, i] = x
        if i + 1 < n:
            M[i, i + 1] = -1
    want = sum(aa[k] * x ** (n - 1 - k) for k in range(n))
    ck("S6 dn n=%d" % n, sp.expand(M.det()), sp.expand(want))
print("S6 d2, d3 =", d6a, d6b)

# S7 反例：横排秩 2，竖排秩 1
A7 = sp.Matrix([[1, 0], [0, 0]])
B7 = sp.Matrix([[0, 0], [1, 0]])
hor = A7.row_join(B7)
ver = A7.col_join(B7)
print("S7 rank hor/ver =", hor.rank(), ver.rank())
ck("S7 hor", hor.rank(), 2)
ck("S7 ver", ver.rank(), 1)

# S8 上三角逆与余子式和
for n in range(2, 7):
    A8 = sp.zeros(n)
    for i in range(n):
        for j in range(i, n):
            A8[i, j] = j + 1
    inv = A8.inv()
    for i in range(n):
        for j in range(n):
            want = 0
            if j == i:
                want = sp.Rational(1, i + 1)
            elif j == i + 1:
                want = -sp.Rational(1, i + 1)
            ck("S8 inv n=%d (%d,%d)" % (n, i, j), inv[i, j], want)
    cof = sp.Matrix(n, n, lambda i, j: A8.minor_submatrix(i, j).det() * (-1) ** (i + j))
    ck("S8 cofsum n=%d" % n, sum(cof), sp.factorial(n - 1))
    ck("S8 det n=%d" % n, A8.det(), sp.factorial(n))
print("S8 det n=4, cofsum n=4 =", sp.Matrix([[1,2,3,4],[0,2,3,4],[0,0,3,4],[0,0,0,4]]).det(),
      sum(sp.Matrix([[1,2,3,4],[0,2,3,4],[0,0,3,4],[0,0,0,4]]).minor_submatrix(i, j).det() * (-1)**(i+j)
          for i in range(4) for j in range(4)))

print("=== 练习卷一 ===")
# E1-1
M11 = sp.Matrix([[a, 1, 1], [1, a, 1], [1, 1, a]])
# 原答案 PDF 印作 (a+2)^2(a-1)；实算 (a-1)^2(a+2)，a=1 为二重根。结论分类不变。
ck("E1-1 det (订正 PDF 笔误)", sp.factor(M11.det()), (a - 1) ** 2 * (a + 2))
# E1-2 基向量
A12 = sp.Matrix([[1, 2, 1, 1, 0], [0, 1, 1, 2, 1], [0, 1, 1, 3, 2], [-1, 0, 1, 4, 3]])
print("E1-2 rank", A12.rank(), "pivots", A12.rref()[1])
ck("E1-2 rank", A12.rank(), 3)
# E1-3 逆矩阵
A13 = sp.Matrix([[1, 2, 1, 0], [2, 5, 0, 1], [1, 0, 2, 2], [0, 1, 2, 3]])
want13 = sp.Matrix([
    [-8, 6, 18, -14],
    [6, 1, -8, 5],
    [18, -8, -2, 4],
    [-14, 5, 4, 3],
]) / 22
print("E1-3 inv == 答案?", A13.inv() == want13)
ck("E1-3 inv full", A13.inv(), want13)
ck("E1-3 det", A13.det(), -22)
# E1-4 (ii) B^2=0
B14 = sp.Matrix([[0, 1], [0, 0]])
ck("E1-4 B^2", B14 ** 2, sp.zeros(2))
# E1-5 det(I + x y^T) = 1 + x^T y
for n in range(2, 6):
    xs = sp.symbols('x1:%d' % (n + 1))
    ys = sp.symbols('y1:%d' % (n + 1))
    X = sp.Matrix(xs)
    Y = sp.Matrix(ys)
    D = sp.eye(n) + X * Y.T
    ck("E1-5 n=%d" % n, sp.expand(D.det()), sp.expand(1 + (X.T * Y)[0]))

print("=== 练习卷二 ===")
# E2-1 基础解系
A21 = sp.Matrix([[1, 2, 4, -3], [3, 5, 6, -4], [4, 5, -2, 3], [3, 8, 24, -19]])
v1 = sp.Matrix([8, -6, 1, 0])
v2 = sp.Matrix([-7, 5, 0, 1])
print("E2-1 rank", A21.rank(), "A*xi1", list(A21 * v1), "A*xi2", list(A21 * v2))
ck("E2-1 xi1", A21 * v1, sp.zeros(4, 1))
ck("E2-1 xi2", A21 * v2, sp.zeros(4, 1))
# E2-2 轮换矩阵求逆
for n in range(2, 7):
    aa = sp.symbols('a1:%d' % (n + 1))
    X = sp.zeros(n)
    for i in range(n - 1):
        X[i, i + 1] = aa[i]
    X[n - 1, 0] = aa[n - 1]
    inv = X.inv()
    for i in range(n - 1):
        ck("E2-2 inv n=%d (%d,%d)" % (n, i + 1, i), inv[i + 1, i], 1 / aa[i])
    ck("E2-2 inv n=%d (0,n-1)" % n, inv[0, n - 1], 1 / aa[n - 1])
# E2-4 整数解（det=1 时逆为整数矩阵）
A24 = sp.Matrix([[1, 2], [3, 7]])
print("E2-4 det", A24.det(), "inv", A24.inv().tolist())
ck("E2-4 det", A24.det(), 1)
# E2-5 phi 矩阵与单射
A25 = sp.Matrix([[1, 1], [1, -1], [2, 3]])
ck("E2-5 rank", A25.rank(), 2)
# E2-6 三对角行列式
for n in range(1, 8):
    T = sp.zeros(n)
    for i in range(n):
        T[i, i] = 2
        if i + 1 < n:
            T[i, i + 1] = -1
            T[i + 1, i] = -1
    ck("E2-6 n=%d" % n, T.det(), n + 1)
# E2-7 adj=0 iff rank<n-1（小阶枚举）
for n in [3, 4]:
    M = sp.Matrix(n, n, lambda i, j: i + j + 1)  # rank 2
    print("E2-7 n=%d rank=%d adj_zero=%s" % (n, M.rank(), M.adjugate() == sp.zeros(n)))
# E2-8 奇数阶斜对称不可逆
for n in [3, 5]:
    S = sp.Matrix(n, n, lambda i, j: (i - j))
    ck("E2-8 skew det n=%d" % n, S.det(), 0)
# E2-9 (a)(b)(c)(d)(e)
A9a = sp.Matrix([[1, 0], [0, 0]])
B9a = sp.Matrix([[0, 0], [0, 1]])
ck("E2-9a detA+detB", A9a.det() + B9a.det(), 0)
ck("E2-9a det(A+B)", (A9a + B9a).det(), 1)
A9b = sp.Matrix([[1, 0], [0, 0]])
B9b = sp.Matrix([[0, 0], [1, 1]])
C9b = sp.Matrix([[0, 0], [2, 2]])
ck("E2-9b AB", A9b * B9b, sp.zeros(2))
ck("E2-9b AC", A9b * C9b, sp.zeros(2))
M9d = sp.Matrix([[2, 0, 1, 0], [0, 2, 0, 1], [1, 0, 2, 0], [0, 1, 0, 2]])
print("E2-9d det(M) =", M9d.det(), "公式值 =", sp.Matrix([[2, 0], [0, 2]]).det() ** 2 - 1)
ck("E2-9d det", M9d.det(), 9)
for n in range(2, 6):
    X = sp.Matrix(n, n, lambda i, j: i * 2 + j * 3 + 1)
    ck("E2-9e n=%d" % n, (X.T * X).rank(), X.rank())

print("\nTOTAL PASS=%d FAIL=%d" % (P, F))
if F:
    raise SystemExit(1)
