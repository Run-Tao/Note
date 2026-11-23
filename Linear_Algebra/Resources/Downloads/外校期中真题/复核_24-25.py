# -*- coding: utf-8 -*-
"""sympy 复核：西南交大 24-25 线性代数B 半期答案（整卷限时 D-3 用卷）。
公式以 _png/swjtu2425exam_p1..3.png 与 swjtu2425ans_p1..4.png 视觉核对为准（文本层有错序）。
答案键来源：24-25线性代数B半期考试答案.pdf（页头学年陈旧为22-23/100min，内容经逐题配对确认属24-25卷）。
"""
import sympy as sp

R = []
def check(name, cond):
    R.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

E3 = sp.eye(3)
# ---- 1 选择：对称矩阵命题（答案 B）----
a = sp.symbols('a1:10'); b = sp.symbols('b1:10')
A = sp.Matrix([[a[0], a[1], a[2]], [a[1], a[3], a[4]], [a[2], a[4], a[5]]])
B = sp.Matrix([[b[0], b[1], b[2]], [b[1], b[3], b[4]], [b[2], b[4], b[5]]])
Bi = B.inv()
opts = {'A': A*Bi - Bi*A, 'B': A*Bi + Bi*A, 'C': Bi*A*B, 'D': (A*B)**2}
sym = {k: sp.simplify(v.T - v) == sp.zeros(3, 3) for k, v in opts.items()}
check("1 仅B对称", sym == {'A': False, 'B': True, 'C': False, 'D': False})
# ---- 2 A³=O ⇒ E±A 均可逆（答案 D）----
N = sp.Matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
check("2 幂零例 E±A 可逆", (E3-N).det() != 0 and (E3+N).det() != 0)
t = sp.symbols('t1:10')
Ag = sp.Matrix(3, 3, list(t))
check("2  telescoping (E-A)(E+A+A²)=E-A³ 对任意A", sp.expand((E3-Ag)*(E3+Ag+Ag**2) - (E3-Ag**3)) == sp.zeros(3, 3))
# ---- 3 过渡矩阵（答案 A）----
g = sp.symbols('g1:10')
G = sp.Matrix(3, 3, list(g))
C = sp.Matrix.hstack(2*G[:, 0]-3*G[:, 1], G[:, 1]+G[:, 2], G[:, 2]-G[:, 0])
A3 = sp.simplify(G.inv()*C)
check("3 答案A矩阵", A3 == sp.Matrix([[2, 0, -1], [-3, 1, 0], [0, 1, 1]]))
# ---- 4 R(AB)=2（答案 B）----
B4 = sp.Matrix([[1, 0, 4], [0, 1, 4], [1, 0, 0]])
A4 = sp.Matrix([[1, 2, 3], [2, 4, 6], [0, 1, 1], [1, 3, 4], [2, 5, 7], [0, 2, 2]])
check("4 B可逆且R(A)=2⇒R(AB)=2", B4.det() != 0 and A4.rank() == 2 and (A4*B4).rank() == 2)
# ---- 5 B=PAQ（答案 C）----
s = sp.symbols('a11 a12 a13 a21 a22 a23 a31 a32 a33')
A5 = sp.Matrix(3, 3, list(s))
P = sp.Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
Q = sp.Matrix([[1, 0, 0], [0, 1, 0], [0, 1, 1]])
B5 = sp.Matrix([[s[3], s[4]+s[5], s[5]], [s[6], s[7]+s[8], s[8]], [s[0], s[1]+s[2], s[2]]])
check("5 B=PAQ", sp.simplify(P*A5*Q - B5) == sp.zeros(3, 3))
# ---- 6 填空 n-m ----
v = sp.symbols('v1:21')
V = sp.Matrix(4, 5, list(v))  # 列: α1 α2 α3 β1 β2
al1, al2, al3, be1, be2 = V[:, 0], V[:, 1], V[:, 2], V[:, 3], V[:, 4]
m = sp.Matrix.hstack(al1, al2, al3, be1).det()
n = sp.Matrix.hstack(al1, al2, be2, al3).det()
tgt = sp.Matrix.hstack(al3, al2, al1, be1+be2).det()
check("6 det(α3,α2,α1,β1+β2)=n-m", sp.simplify(tgt - (n - m)) == 0)
# ---- 7 R(A)=1 ⇒ R(A*)=0 ----
A7 = sp.Matrix([[1, 2, 3], [2, 4, 6], [3, 6, 9]])
check("7 R(A)=1例 A*=O", A7.rank() == 1 and A7.adjugate() == sp.zeros(3, 3))
# ---- 8 |(2A)⁻¹-5A*| = -16, |A|=1/2 ----
d = sp.symbols('d', positive=True)
Ai = sp.MatrixSymbol('Ai', 3, 3)
A8 = sp.diag(d, 1, 1)  # det=d；取 d=1/2 验证数值，另做符号恒等式
expr = (2*A8).inv() - 5*A8.adjugate()
val = sp.simplify(expr.det().subs(d, sp.Rational(1, 2)))
check("8 数值=-16", val == -16)
c = sp.symbols('c')
M = sp.diag(c, 1, 1)
ident = sp.simplify(((2*M).inv() - 5*M.adjugate()).det() - (sp.Rational(1, 2) - 5*M.det())**3/M.det())
check("8 符号恒等式 det=(1/2-5|A|)³/|A|", ident == 0)
# ---- 9 3AB-2A 与 AᵀB ----
A9 = sp.Matrix([[1, 1, 1], [1, 1, -1], [1, -1, 1]])
B9 = sp.Matrix([[1, 2, 3], [-1, -2, 4], [0, 5, 1]])
check("9 AB", A9*B9 == sp.Matrix([[0, 5, 8], [0, -5, 6], [2, 9, 0]]))
check("9 3AB-2A", 3*A9*B9-2*A9 == sp.Matrix([[-2, 13, 22], [-2, -17, 20], [4, 29, -2]]))
check("9 AᵀB=AB", A9.T*B9 == A9*B9)
# ---- 10 -M41+4A42+7M43+6M44 = 27 ----
D = sp.Matrix([[2, 1, -5, 1], [1, -3, 0, -6], [0, 2, -1, 2], [1, 0, 0, 0]])
def cof(M, i, j): return (-1)**(i+j) * M.minor_submatrix(i, j).det()
def minor(M, i, j): return M.minor_submatrix(i, j).det()
val10 = -minor(D, 3, 0) + 4*cof(D, 3, 1) + 7*minor(D, 3, 2) + 6*minor(D, 3, 3)
check("10 =27", val10 == 27)
# ---- 11 通解 ----
Aug = sp.Matrix([[2, 1, -1, 1, 1], [3, -2, 1, -3, 4], [1, 4, -3, 5, -2]])
M11 = Aug[:, :4]; b11 = Aug[:, 4]
eta1 = sp.Matrix([sp.Rational(1, 7), sp.Rational(5, 7), 1, 0])
eta2 = sp.Matrix([sp.Rational(1, 7), sp.Rational(-9, 7), 0, 1])
xp = sp.Matrix([sp.Rational(6, 7), sp.Rational(-5, 7), 0, 0])
check("11 特解满足", M11*xp == b11)
check("11 基础解系满足齐次", M11*eta1 == sp.zeros(3, 1) and M11*eta2 == sp.zeros(3, 1))
check("11 秩2且解系无关", M11.rank() == 2 and sp.Matrix.hstack(eta1, eta2).rank() == 2)
# ---- 12 含参秩 ----
kk = sp.symbols('k')
A12 = sp.Matrix([[1, -2, 3*kk], [-1, 2*kk, -3], [kk, -2, 3]])
check("12 |A|=-6(k-1)²(k+2)", sp.factor(A12.det()) == sp.factor(-6*(kk-1)**2*(kk+2)))
check("12 k=1⇒R1", A12.subs(kk, 1).rank() == 1)
check("12 k=-2⇒R2", A12.subs(kk, -2).rank() == 2)
check("12 k=0⇒R3", A12.subs(kk, 0).rank() == 3)
# ---- 13 A*X=A⁻¹B+2X, X=¼[[2,1],[1,-1],[1,0]] ----
A13 = sp.Matrix([[1, 1, -1], [-1, 1, 1], [1, -1, 1]])
B13 = sp.Matrix([[1, 1], [1, 0], [0, -1]])
X13 = sp.Rational(1, 4)*sp.Matrix([[2, 1], [1, -1], [1, 0]])
check("13 |A|=4", A13.det() == 4)
check("13 方程成立", sp.simplify(A13.adjugate()*X13 - (A13.inv()*B13 + 2*X13)) == sp.zeros(3, 2))
check("13 (2E-A)⁻¹=½[[1,1,0],[0,1,1],[1,0,1]]", (2*E3-A13).inv() == sp.Rational(1, 2)*sp.Matrix([[1, 1, 0], [0, 1, 1], [1, 0, 1]]))
# ---- 14 证明恒等式 (E-A)Σ_{i=0}^{k-1}A^i = E-A^k ----
ok14 = True
for kk2 in range(2, 7):
    Nn = sp.Matrix(kk2, kk2, lambda i, j: 1 if j == i+1 else 0)
    S = sum((Nn**i for i in range(kk2)), sp.zeros(kk2, kk2))
    ok14 &= sp.simplify((sp.eye(kk2)-Nn)*S - (sp.eye(kk2)-Nn**kk2)) == sp.zeros(kk2, kk2)
    ok14 &= Nn**kk2 == sp.zeros(kk2, kk2)
check("14 k=2..6 幂零 Jordan 块恒等式", ok14)

npass = sum(1 for _, ok in R if ok)
print("=== %d/%d PASS ===" % (npass, len(R)))
fails = [n for n, ok in R if not ok]
print("FAILS:", fails or "none")