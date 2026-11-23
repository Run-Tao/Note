# -*- coding: utf-8 -*-
"""D 卷填空题 v2 复核：对齐 2023-24 / 2024-25 真题的谱系（两步链条 + 定参 + 高阶导）"""
import sympy as sp

x, t, h = sp.symbols('x t h', real=True)
ok = []

def chk(name, got, want, tol=1e-9):
    try:
        v = sp.simplify(sp.sympify(got) - sp.sympify(want))
        good = abs(complex(v.evalf())) < tol
    except Exception:
        good = abs(float(got) - float(want)) < tol
    ok.append(good)
    print(('PASS' if good else 'FAIL'), name, '| 实算=', got, ' 应为=', want)

print('=' * 60)
print('第 6 题  lim_{x→-∞} (√(4x²+x-1) + 2x) = -1/4')
# 有理化后取极限
num = (sp.sqrt(4*x**2 + x - 1) + 2*x)
rat = sp.simplify(((4*x**2 + x - 1) - 4*x**2) / (sp.sqrt(4*x**2 + x - 1) - 2*x))
chk('6. 有理化后等价式', sp.limit(rat, x, -sp.oo), sp.Rational(-1, 4))
# 数值：x = -1e6
import mpmath as mp
mp.mp.dps = 30
v = mp.sqrt(4*mp.mpf(-1e8)**2 + mp.mpf(-1e8) - 1) + 2*mp.mpf(-1e8)
print('   数值 x=-1e8 →', v)
chk('6. 数值', v, mp.mpf(-0.25), tol=1e-6)

print('=' * 60)
print('第 7 题  y=(sin x)^(tan x)，x=π/4 处 dy = (√2/2)(1-ln2) dx')
y = sp.sin(x)**sp.tan(x)
yp = sp.diff(y, x)
k = sp.simplify(yp.subs(x, sp.pi/4))
print('   y\'(π/4) =', sp.simplify(k), '=', sp.nsimplify(k))
want = sp.sqrt(2)/2 * (1 - sp.log(2))
chk('7. y\'(π/4)', k, want)
chk('7. y(π/4)', y.subs(x, sp.pi/4), sp.sqrt(2)/2)

print('=' * 60)
print('第 8 题  r=2sin3θ，θ=π/4 处切线方程 y = x/2 + 1/2')
th = sp.symbols('theta', real=True)
r = 2*sp.sin(3*th)
X = r*sp.cos(th); Y = r*sp.sin(th)
dX = sp.diff(X, th); dY = sp.diff(Y, th)
t0 = sp.pi/4
x0 = sp.simplify(X.subs(th, t0)); y0 = sp.simplify(Y.subs(th, t0))
slope = sp.simplify(dY.subs(th, t0) / dX.subs(th, t0))
print('   切点 (', x0, ',', y0, ')  斜率 =', slope)
chk('8. 切点 x0', x0, 1); chk('8. 切点 y0', y0, 1); chk('8. 斜率', slope, sp.Rational(1, 2))

print('=' * 60)
print('第 9 题  f={a√x+b (x≥1); sin(πx)/x (x<1)} 在 x=1 可导，求 a-b')
a, b = sp.symbols('a b', real=True)
fL = sp.sin(sp.pi*x)/x          # x<1 左支
# 连续
limL = sp.limit(fL, x, 1, '-')
dL = sp.limit(sp.diff(fL, x), x, 1, '-')      # 左导数
print('   左极限 =', limL, '  左导数 =', dL)
chk('9. 连续性条件 a+b=0 →', limL, 0)
# 右支 a√x+b 在 1：值 a+b，右导 a/2
dR = a/2
sol = sp.solve(sp.Eq(dR, dL), a)
print('   右导 = a/2 =', dL, ' → a =', sol)
chk('9. a', sol[0], -2*sp.pi)
bb = sp.solve(sp.Eq(a + b, limL).subs(a, sol[0]), b)[0]
print('   b =', bb)
chk('9. b', bb, 2*sp.pi)
chk('9. a-b', sol[0] - bb, -4*sp.pi)

print('=' * 60)
print('第 10 题  y=x³e^(-x)，y^(20) = e^(-x)(x³-60x²+1140x-6840)')
y10 = x**3 * sp.exp(-x)
d20 = sp.diff(y10, x, 20)
guess = sp.exp(-x) * (x**3 - 60*x**2 + 1140*x - 6840)
diffexpr = sp.simplify(d20 - guess)
print('   直接 20 阶导与猜测式之差 =', diffexpr)
chk('10. y^(20)', diffexpr, 0)
# 莱布尼茨逐项核对
print('   莱布尼茨逐项：')
tot = 0
for kk in range(4):
    term = sp.binomial(20, kk) * sp.diff(x**3, x, kk) * sp.diff(sp.exp(-x), x, 20-kk)
    tot += term
    print(f'     k={kk}: C(20,{kk})·(x³)^{kk}·(e^-x)^{20-kk} =', sp.simplify(term))
chk('10. 莱布尼茨求和', sp.simplify(tot - guess), 0)

print('=' * 60)
print(f'汇总: {sum(ok)}/{len(ok)} PASS')
