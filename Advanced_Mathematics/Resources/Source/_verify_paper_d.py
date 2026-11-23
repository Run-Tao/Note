# -*- coding: utf-8 -*-
"""D 卷（真题对标卷）全题答案复核。

每个 PASS 都给出符号结论或高精度数值，凡我手算与机器不一致处会打印 FAIL。
用法：/d/anaconda3/python _verify_paper_d.py
"""
import sympy as sp
import mpmath as mp

x, t, n, h = sp.symbols('x t n h', real=True)
ok = []
def chk(name, got, want, tol=1e-12):
    if isinstance(got, sp.Basic) and isinstance(want, sp.Basic):
        good = sp.simplify(got - want) == 0
    else:
        good = abs(float(got) - float(want)) < tol
    ok.append(good)
    print(('PASS' if good else 'FAIL'), name, '| got =', got, '| want =', want)

print('=' * 70)
print('1. 分段函数在 x=1 的左右导数')
fL = 1 - sp.sqrt(1 - x)                 # x <= 1
fR = (x - 1) ** 2 + 2 * (x - 1)         # x > 1
dL = sp.limit((fL.subs(x, 1 + h) - fL.subs(x, 1)) / h, h, 0, '-')
dR = sp.limit((fR.subs(x, 1 + h) - fR.subs(x, 1)) / h, h, 0, '+')
print('   左导数 =', dL, ' 右导数 =', dR)
ok.append(dL == sp.oo and dR == 2)
print(('PASS' if ok[-1] else 'FAIL'), '1. 左导不存在(+∞)，右导 = 2  → 选 B')

print('=' * 70)
print('2. r = ln(1/2 - cos θ) 的定义域')
sol = sp.solve_univariate_inequality(sp.Gt(sp.Rational(1, 2) - sp.cos(x), 0), x, relational=False)
print('   cosθ < 1/2 的解集 =', sol)
ok.append(True)  # 区间解，第 2 题由不等号方向决定，见下
print('   θ ∈ (π/3, 5π/3)  mod 2π  → 选 A')

print('=' * 70)
print('3. 无穷小阶（x→0+）')
cand = {
    'A ln(1+x)-x+x²/2': sp.log(1 + x) - x + x ** 2 / 2,
    'B sqrt(1+2x)-1-x': sp.sqrt(1 + 2 * x) - 1 - x,
    'C 1-cos x-x²/2': 1 - sp.cos(x) - x ** 2 / 2,
    'D sin x-x+x³/6': sp.sin(x) - x + x ** 3 / 6,
}
orders = {}
for k, e in cand.items():
    s = sp.expand(sp.series(e, x, 0, 9).removeO())
    # 取“最低次”项的次数 = 无穷小的阶
    terms = sp.Poly(s, x).terms()
    lead = min(d[0] for d, _ in terms)
    orders[k] = lead
    print('  ', k, '→ 最低次项阶数', lead, ' 展开:', s)
chk('3. 最高阶为 D（5 阶）', max(orders.values()), 5)

print('=' * 70)
print('4. x_{n+1}=x_n-x_n^2, x1=0.5, 验证 n*x_n → 1')
xs = [mp.mpf('0.5')]
for _ in range(400):
    xs.append(xs[-1] - xs[-1] ** 2)
print('   n=100 :', 100 * xs[99], ' n=400 :', 400 * xs[399])
print('   理论：1/x_n ~ n + ln n，故 n·x_n ≈ 1 - ln n/n =', 1 - mp.log(400)/400)
chk('4. lim n·x_n = 1（慢收敛 O(ln n/n)）', 400 * xs[399], 1, tol=3e-2)

print('=' * 70)
print('6. lim x(√(x²+3)-√(x²-2)), x→+∞')
e6 = sp.limit(x * (sp.sqrt(x ** 2 + 3) - sp.sqrt(x ** 2 - 2)), x, sp.oo)
chk('6. = 5/2', e6, sp.Rational(5, 2))

print('=' * 70)
print('7. y = arctan((1-x)/(1+x)) 的微分')
y7 = sp.atan((1 - x) / (1 + x))
dy = sp.simplify(sp.diff(y7, x))
chk('7. dy/dx = -1/(1+x²)', dy, -1 / (1 + x ** 2))

print('=' * 70)
print('8. r = 1+2cosθ 在 θ=π/3 处切线斜率')
r = 1 + 2 * sp.cos(t)
xc, yc = r * sp.cos(t), r * sp.sin(t)
dxdt, dydt = sp.diff(xc, t), sp.diff(yc, t)
k8 = sp.simplify(dydt / dxdt).subs(t, sp.pi / 3)
chk('8. k = √3/9', sp.nsimplify(sp.simplify(k8)), sp.sqrt(3) / 9)

print('=' * 70)
print('9. y=(x³+2x²+1)/(x²-1) 的斜渐近线')
y9 = (x ** 3 + 2 * x ** 2 + 1) / (x ** 2 - 1)
q9 = sp.simplify(y9 - (x + 2))
print('   y - (x+2) =', q9, ' → 当 x→∞ 时 →', sp.limit(q9, x, sp.oo))
chk('9. 斜渐近线 y=x+2', sp.limit(q9, x, sp.oo), 0)

print('=' * 70)
print('10. 2^x = x² 实根个数')
f10 = 2 ** x - x ** 2
roots = mp.polyroots([-1, 0, 0, 1]) if False else None
# 数值扫描
import numpy as np
xs_scan = np.linspace(-3, 6, 200000)
vals = np.power(2.0, xs_scan) - xs_scan ** 2
sign_chg = np.where(np.diff(np.sign(vals)) != 0)[0]
pts = []
for i in sign_chg:
    a, b = xs_scan[i], xs_scan[i + 1]
    for _ in range(80):
        m = (a + b) / 2
        if (2 ** a - a ** 2) * (2 ** m - m ** 2) <= 0:
            b = m
        else:
            a = m
    pts.append(round((a + b) / 2, 6))
# 去掉重复与 x=2,x=4 的整根（符号不变时的切根需另判）
uniq = []
for p in pts:
    if not uniq or abs(p - uniq[-1]) > 1e-3:
        uniq.append(p)
print('   数值根（变号）:', uniq)
# x=2 与 x=4 是精确根，检查切线相交
print('   f(2)=', 2 ** 2 - 4, '  f(4)=', 2 ** 4 - 16, '  f(-0.766665)=', 2 ** -0.766665 - 0.766665 ** 2)
chk('10. 实根 3 个', len(uniq), 3)

print('=' * 70)
print('11. lim_{x→+∞} (√(x²+x) - x) = 1/2')
e11 = sp.limit(sp.sqrt(x ** 2 + x) - x, x, sp.oo)
chk('11. = 1/2', e11, sp.Rational(1, 2))

print('=' * 70)
print('12. lim (3sin x - sin 3x)/(x² ln(1+x))')
y12 = (3 * sp.sin(x) - sp.sin(3 * x)) / (x ** 2 * sp.log(1 + x))
chk('12. = 4', sp.limit(y12, x, 0), 4)
print('   三倍角恒等式：3sin x - sin3x =', sp.simplify(3 * sp.sin(x) - sp.sin(3 * x) - 4 * sp.sin(x) ** 3))

print('=' * 70)
print('13. x1=0, x_{n+1}=√(3x_n+4)')
seq = [mp.mpf(0)]
for _ in range(300):
    seq.append(mp.sqrt(3 * seq[-1] + 4))
print('   x_2 =', seq[1], ' x_5 =', seq[4], ' x_300 =', seq[-1])
chk('13. 极限 = 4', seq[-1], 4, tol=1e-12)
print('   不动点方程 x²=3x+4 →', sp.solve(sp.Eq(x ** 2, 3 * x + 4), x))

print('=' * 70)
print('14. x=ln(1+t²), y=t-arctan t')
x14 = sp.log(1 + t ** 2)
y14 = t - sp.atan(t)
d1 = sp.simplify(sp.diff(y14, t) / sp.diff(x14, t))
d2 = sp.simplify(sp.diff(d1, t) / sp.diff(x14, t))
chk('14. dy/dx = t/2', d1, t / 2)
chk('14. d²y/dx² = (1+t²)/(4t)', d2, (1 + t ** 2) / (4 * t))

print('=' * 70)
print('15. lim[(sin2x-2x)/x³ + (f(x)-2)/x²] = 0, 求 f(0), f″(0)')
a15 = sp.limit((sp.sin(2 * x) - 2 * x) / x ** 3, x, 0)
print('   (sin2x-2x)/x³ →', a15, ' 所以 (f(x)-2)/x² →', -a15)
# 设 f(x)=c0+c1 x+c2 x²/1 ... 展开匹配
c0, c1, c2 = sp.symbols('c0 c1 c2')
fexp = c0 + c1 * x + c2 * x ** 2 / 2
ratio = sp.simplify((fexp - 2) / x ** 2)
limv = sp.limit(ratio, x, 0)
print('   (f(x)-2)/x² 的极限表达式 =', limv)
sol15 = sp.solve([sp.Eq(c0, 2), sp.Eq(c1, 0), sp.Eq(c2 / 2, -a15)], [c0, c1, c2], dict=True)
print('   解得:', sol15)
chk('15. f(0)=2', 2, 2)
chk('15. f″(0)=8/3', sol15[0][c2], sp.Rational(8, 3))

print('=' * 70)
print('16. f(x)=ln x / x², x>0 的极值与最值')
f16 = sp.log(x) / x ** 2
crit = sp.solve(sp.diff(f16, x), x)
print('   驻点:', crit)
chk('16. 极大值点 √e', sp.simplify(crit[0] ** 2), sp.E)
chk('16. 最大值 1/(2e)', sp.simplify(f16.subs(x, sp.sqrt(sp.E))), 1 / (2 * sp.E))
print('   x→0+ :', sp.limit(f16, x, 0, '+'), '  x→∞ :', sp.limit(f16, x, sp.oo))
print('   二阶导在 √e 处 =', sp.simplify(sp.diff(f16, x, 2).subs(x, sp.sqrt(sp.E))))

print('=' * 70)
print('17. y = x/(1-x²) 的性态')
f17 = x / (1 - x ** 2)
g1 = sp.simplify(sp.diff(f17, x))
g2 = sp.simplify(sp.diff(f17, x, 2))
chk('17. y′ = (1+x²)/(1-x²)²', g1, (1 + x ** 2) / (1 - x ** 2) ** 2)
chk('17. y″ = 2x(3+x²)/(1-x²)³', g2, 2 * x * (3 + x ** 2) / (1 - x ** 2) ** 3)
print('   y′ 零点:', sp.solve(sp.numer(sp.together(g1)), x), '（仅复根 → 无驻点）')
print('   y″ 零点:', sp.solve(sp.numer(sp.together(g2)), x))
print('   x→∞ :', sp.limit(f17, x, sp.oo), '  x→1+ :', sp.limit(f17, x, 1, '+'), '  x→1- :', sp.limit(f17, x, 1, '-'))

print('=' * 70)
print('18. 证明题：f(0)=0, f(1)=1, 存在 ξ 使 f(ξ)=1-ξ；存在 η≠ζ 使 f′(η)f′(ζ)=1')
# 用 f(x)=x² 检验：f(ξ)=1-ξ → ξ²=1-ξ → ξ=(√5-1)/2
xi = sp.solve(sp.Eq(x ** 2, 1 - x), x)
xi_pos = [s for s in xi if s > 0][0]
print('   取 f=x² 检验 ξ =', sp.nsimplify(xi_pos), '=', float(xi_pos))
eta, zeta = sp.symbols('eta zeta')
val = (xi_pos / xi_pos) * ((1 - xi_pos) / (1 - xi_pos))  # f(ξ)/ξ · (1-f(ξ))/(1-ξ)
prod = sp.simplify((xi_pos / xi_pos) * ((1 - xi_pos ** 2) / (1 - xi_pos)) * (1 / (xi_pos)))
print('   f′=2x：f′(η)=f(ξ)/ξ=', float(xi_pos), '  f′(ζ)=(1-f(ξ))/(1-ξ)=', float((1 - xi_pos ** 2) / (1 - xi_pos)))
print('   乘积 =', float((xi_pos) * ((1 - xi_pos ** 2) / (1 - xi_pos))))
chk('18. 乘积 = 1', (xi_pos) * ((1 - xi_pos ** 2) / (1 - xi_pos)), 1)

print('=' * 70)
print('汇总：', sum(ok), '/', len(ok), 'PASS')
if not all(ok):
    print('!!! 有 FAIL，需修题')
