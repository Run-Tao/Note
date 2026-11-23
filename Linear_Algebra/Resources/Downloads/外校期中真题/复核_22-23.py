# -*- coding: utf-8 -*-
"""sympy 复核：西南交大 22-23 线性代数B 半期答案（整卷限时 D-2 用卷）。
公式以 _png/swjtu2223exam_p1..3.png 与 swjtu2223ans_p1..3.png 视觉核对为准（文本层公式缺失）。
"""
import sympy as sp

R = []
def check(name, cond):
    R.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

E3 = sp.eye(3); E4 = sp.eye(4)
# ---- 1 命题（答案 D）----
t = sp.symbols('t1:10')
A = sp.Matrix(3, 3, list(t)); B = sp.Matrix(3, 3, list(sp.symbols('u1:10')))
check("1 A错: (A-B)²≠A²-2AB+B² 一般", sp.expand((A-B)**2 - (A**2-2*A*B+B**2)) != sp.zeros(3, 3))
Ac = sp.Matrix([[1, 1], [1, 1]])
check("1 C错: AX=O 但 X≠O 反例", Ac*sp.Matrix([[1], [-1]]) == sp.zeros(2, 1))
check("1 D对: (AB)ᵀ=BᵀAᵀ", sp.expand((A*B).T - B.T*A.T) == sp.zeros(3, 3))
# ---- 2 C=PAP⁻¹（答案 C）----
P = sp.Matrix([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
Bm = P*A                      # 第二行加到第一行
C = Bm*P.inv()                # 第一列的-1倍加到第二列
opts = {'A': P.inv()*A*P, 'B': P.T*A*P, 'C': P*A*P.inv(), 'D': P*A*P.T}
check("2 仅C成立", {k: sp.simplify(v-C) == sp.zeros(3, 3) for k, v in opts.items()} ==
      {'A': False, 'B': False, 'C': True, 'D': False})
# ---- 3 分块求逆（答案 D）----
A3 = sp.Matrix([[0, 0, 0, 0, 3], [1, 2, 0, 0, 0], [1, 3, 0, 0, 0],
                [0, 0, 2, 1, 0], [0, 0, 3, 1, 0]])
D3 = sp.Matrix([[0, 3, -2, 0, 0], [0, -1, 1, 0, 0], [0, 0, 0, -1, 1],
                [0, 0, 0, 3, -2], [sp.Rational(1, 3), 0, 0, 0, 0]])
check("3 A⁻¹=选项D", A3.inv() == D3)
# ---- 4 n阶行列式 = (-1)^{n(n-1)/2} n!（答案 A）----
ok4 = True
for n in range(2, 8):
    M = sp.Matrix(n, n, lambda i, j: (n-j) if j >= n-1-i else 0)
    ok4 &= M.det() == (-1)**(n*(n-1)//2)*sp.factorial(n)
check("4 n=2..7 反对角型行列式", ok4)
# ---- 5 |(3A)⁻¹-2A*| = 1/27（4阶, |A|=1/3）----
c = sp.symbols('c', positive=True)
M5 = sp.diag(c, 1, 1, 1)
ident5 = sp.simplify(((3*M5).inv()-2*M5.adjugate()).det() - (sp.Rational(1, 3)-2*M5.det())**4/M5.det())
val5 = ((3*M5).inv()-2*M5.adjugate()).det().subs(c, sp.Rational(1, 3))
check("5 恒等式+数值1/27", ident5 == 0 and sp.simplify(val5) == sp.Rational(1, 27))
# ---- 6 (A+3E)⁻¹ = A-E（A²+2A-4E=O）----
A6 = sp.Matrix([[0, 4], [1, -2]])   # 特征多项式 λ²+2λ-4
check("6 满足关系且逆=A-E", sp.expand(A6**2+2*A6-4*sp.eye(2)) == sp.zeros(2, 2)
      and (A6+3*sp.eye(2)).inv() == A6-sp.eye(2))
# ---- 7 x⁴ 系数 = -2 ----
x = sp.symbols('x')
F = sp.Matrix([[2*x+1, 1, 0, 2], [-3, x, 4, 5], [1, -1, x, x], [2, 3, x-1, 2]])
check("7 x⁴系数=-2", sp.Poly(F.det(), x).coeff_monomial(x**4) == -2)
# ---- 8 λ = n-1 ----
ok8 = True
for n in range(3, 7):
    J = sp.ones(n, n)
    An = (n-1+1)*sp.eye(n) - J
    ok8 &= An.rank() == n-1
    ok8 &= (-1+1)*sp.eye(n)-J != None and ((-1+1)*sp.eye(n)-J).rank() == 1
    ok8 &= (sp.eye(n)*2 - J).rank() == n
check("8 λ=n-1⇒R=n-1；λ=-1⇒R=1；其余满秩", ok8)
# ---- 9 四个矩阵 ----
A9 = sp.Matrix([[2, 0, 1, -1], [0, 2, -1, 1]])
B9 = sp.Matrix([[1, 0, 1, 1], [0, 1, 1, 1]])
check("9(1) A-2B", A9-2*B9 == sp.Matrix([[0, 0, -1, -3], [0, 0, -3, -1]]))
check("9(2) AᵀB", A9.T*B9 == sp.Matrix([[2, 0, 2, 2], [0, 2, 2, 2], [1, -1, 0, 0], [-1, 1, 0, 0]]))
check("9(3) ABᵀ", A9*B9.T == sp.Matrix([[2, 0], [0, 2]]))
check("9(4) (BAᵀB)", (B9*A9.T*B9).T == sp.Matrix([[2, 0], [0, 2], [2, 2], [2, 2]]))
# ---- 10 RREF / 秩 / 最高阶子式 ----
A10 = sp.Matrix([[-3, -2, -2, -2, 2], [2, 0, 4, 0, -1], [4, 1, 2, 1, 0], [3, 5, 0, -2, 2]])
B10 = sp.Matrix([[1, 0, 0, 0, sp.Rational(5, 8)], [0, 1, 0, 0, sp.Rational(-3, 8)],
                 [0, 0, 1, 0, sp.Rational(-9, 16)], [0, 0, 0, 1, -1]])
check("10 RREF=答案B", A10.rref()[0] == B10)
check("10 R(A)=4", A10.rank() == 4)
check("10 前四列子式非零", A10[:, :4].det() != 0)
# ---- 11 X=[[1,2,2],[0,-1,0],[0,0,-1]] ----
A11 = sp.Matrix([[2, 1, 1], [0, 2, 1], [0, 0, 2]])
B11 = sp.diag(-1, 1, 1)
X11 = sp.Matrix([[1, 2, 2], [0, -1, 0], [0, 0, -1]])
check("11 B*=-B", B11.adjugate() == -B11)
check("11 (A-E)⁻¹=答案", (A11-E3).inv() == sp.Matrix([[1, -1, 0], [0, 1, -1], [0, 0, 1]]))
check("11 方程成立", sp.simplify(A11*X11 + B11.adjugate() - (B11.adjugate()*A11 + X11)) == sp.zeros(3, 3))
# ---- 12 E+A-A²-A⁵+A = E ----
P12 = sp.Matrix([[4, 1, 1], [1, 4, 1], [1, 1, 4]])
L12 = sp.diag(-1, 0, 1)
A12 = P12*L12*P12.inv()
check("12 |P|=54", P12.det() == 54)
check("12 f(A)=E", sp.simplify(E3 + A12 - A12**2 - A12**5 + A12**8) == E3)
# ---- 13 |A|=36; M11-M12+M13-M14=18 ----
A13 = sp.Matrix([[1, -1, 1, -1], [1, 3, 3, 3], [1, 3, 6, 6], [1, 3, 6, 9]])
check("13(1) |A|=36", A13.det() == 36)
m13 = sum((-1)**j * A13.minor_submatrix(0, j).det() for j in range(4))
check("13(2) =18", m13 == 18)
# ---- 14 A=E-2Pᵀ(PPᵀ)⁻¹P 对称且 AAᵀ=E（符号 P 2×3）----
ps = sp.symbols('p1:7')
P14 = sp.Matrix(2, 3, list(ps))
A14 = E3 - 2*P14.T*(P14*P14.T).inv()*P14
check("14 对称", sp.simplify(A14.T - A14) == sp.zeros(3, 3))
check("14 AAᵀ=E", sp.simplify(A14*A14.T - E3) == sp.zeros(3, 3))

npass = sum(1 for _, ok in R if ok)
print("=== %d/%d PASS ===" % (npass, len(R)))
print("FAILS:", [n for n, ok in R if not ok] or "none")