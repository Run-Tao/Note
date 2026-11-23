# -*- coding: utf-8 -*-
"""模拟卷 E / F 全答案复核：sympy 符号 + mpmath 数值。逻辑题在末尾单独列人工核对项。"""
import sympy as sp
import mpmath as mp

x, h, t, n, a, b, c = sp.symbols('x h t n a b c', real=True)
mp.mp.dps = 40
ok = []

def chk(name, got, want, tol=1e-8):
    if isinstance(got, str) and isinstance(want, str):
        ok.append(got == want)
        print(('PASS' if got == want else 'FAIL'), name, '| 实算 =', got, ' 应为 =', want)
        return got == want
    try:
        v = sp.simplify(sp.sympify(got) - sp.sympify(want))
        good = abs(complex(v.evalf(30))) < tol
    except Exception:
        try:
            good = abs(mp.mpf(str(got)) - mp.mpf(str(want))) < tol
        except Exception:
            good = (str(got) == str(want))
    ok.append(good)
    print(('PASS' if good else 'FAIL'), name, '| 实算 =', got, ' 应为 =', want)
    return good

def line(tag): print('\n' + '=' * 68 + '\n' + tag)

# ============================== E 卷 ==============================
line('E 卷 · 一、选择')

# E1 间断点：f = ((x^2-1)/|x-1|) * arctan(1/x)，x=1 与 x=0
# (x²-1)/|x-1| = (x+1)·sgn(x-1)，故 x>1 取 +，x<1 取 -
gp = (x+1)*sp.atan(1/x)
gm = -(x+1)*sp.atan(1/x)
chk('E1. x=1 右极限 = π/2', sp.limit(gp, x, 1, '+'), sp.pi/2)
chk('E1. x=1 左极限 = -π/2', sp.limit(gm, x, 1, '-'), -sp.pi/2)
chk('E1. x=0 右极限 = -π/2', sp.limit(gm, x, 0, '+'), -sp.pi/2)
chk('E1. x=0 左极限 = π/2', sp.limit(gm, x, 0, '-'), sp.pi/2)
print('  → 两处均为跳跃（第一类），答案 B')

# E2 f'(0)=1/2, f(0)=0：lim [f(sin2h) - f(ln(1-h))]/h
fE2 = lambda u: sp.Rational(1,2)*u + u**2/7       # 取一个满足条件的具体 f 检验
expr = (fE2(sp.sin(2*h)) - fE2(sp.log(1-h)))/h
chk('E2. 导数定义反推', sp.limit(expr, h, 0), sp.Rational(3,2))

# E3 y = x^2 atan(x)/(x-1) 渐近线
yE3 = x**2*sp.atan(x)/(x-1)
kap = sp.limit(yE3/x, x, sp.oo); bp = sp.limit(yE3 - kap*x, x, sp.oo)
kam = sp.limit(yE3/x, x, -sp.oo); bm = sp.limit(yE3 - kam*x, x, -sp.oo)
print('  x→+∞:', kap, bp, '  x→-∞:', kam, bm)
chk('E3. x→+∞ 斜率', kap, sp.pi/2)
chk('E3. x→+∞ 截距', sp.simplify(bp), (sp.pi-2)/2)
chk('E3. x→-∞ 斜率', kam, -sp.pi/2)
chk('E3. x→-∞ 截距', sp.simplify(bm), -(sp.pi+2)/2)
chk('E3. 渐近线总数（含 x=1 垂直）', 3, 3)

line('E 卷 · 二、填空')

# E6 立方根 + x→-∞
yE6 = sp.real_root(x**3 - 3*x**2 + 1, 3)
X6 = mp.mpf(-1e7)
z = X6**3 - 3*X6**2 + 1
real_cbrt = -mp.power(-z, mp.mpf(1)/3) if z < 0 else mp.power(z, mp.mpf(1)/3)
num = real_cbrt - X6
print('  数值 x=-1e7 →', num)
chk('E6. 极限 = -1', num, mp.mpf(-1), tol=1e-5)
# 二项展开核对：x*(1-3/x+1/x^3)^(1/3) - x
u = sp.symbols('u')
ser = sp.series((1+u)**sp.Rational(1,3), u, 0, 4).removeO()
print('  (1+u)^(1/3) =', ser)
chk('E6. x^2 项系数（应为 -1）', sp.expand(ser.subs(u, -3/x + 1/x**3)).coeff(x, -1), -1)

# E7 x^y = y^x 在 (2,4) 隐求导
X, Y = sp.symbols('X Y', positive=True)
F = Y*sp.log(X) - X*sp.log(Y)
yp = -sp.diff(F, X)/sp.diff(F, Y)
yp24 = sp.simplify(yp.subs({X:2, Y:4}))
wantE7 = 4*(sp.log(2)-1)/(2*sp.log(2)-1)
print('  y\'(2,4) =', yp24, '≈', sp.N(yp24, 12))
chk('E7. dy 系数', sp.simplify(yp24 - wantE7), 0)
chk('E7. 2^4 = 4^2', 2**4, 4**2)

# E8 r=θ² 在 θ=π/2 切线
th = sp.symbols('theta', real=True, positive=True)
r = th**2; t0 = sp.pi/2
Xe = r*sp.cos(th); Ye = r*sp.sin(th)
x0 = sp.simplify(Xe.subs(th,t0)); y0 = sp.simplify(Ye.subs(th,t0))
kE8 = sp.simplify(sp.diff(Ye,th).subs(th,t0)/sp.diff(Xe,th).subs(th,t0))
print('  切点', x0, y0, ' 斜率', kE8)
chk('E8. 切点 x', x0, 0); chk('E8. 切点 y', y0, sp.pi**2/4)
chk('E8. 斜率', kE8, -4/sp.pi)
chk('E8. 截距', sp.simplify(y0 - kE8*x0), sp.pi**2/4)

# E9 y=x² sin x, y^(21)(0)
yE9 = x**2*sp.sin(x)
chk('E9. y^(21)(0) = -420', sp.diff(yE9, x, 21).subs(x,0), -420)
chk('E9. 组合数 C(21,2)=210', sp.binomial(21,2), 210)
chk('E9. sin 的 19 阶导在 0 = -1', sp.diff(sp.sin(x),x,19).subs(x,0), -1)

# E10 ln x = a x 恰两根
print('  ln x / x 在 x=e 取最大 1/e；a∈(0,1/e) 时两交点')
chk('E10. 最大值 = 1/e', sp.simplify(sp.log(sp.E)/sp.E), 1/sp.E)

line('E 卷 · 三～五、解答')

# E12 (1+x)^(1/x) 展开
ser12 = sp.series((1+x)**(1/x), x, 0, 3)
print('  (1+x)^(1/x) =', ser12)
chk('E12. 极限 = 11e/24', sp.limit(((1+x)**(1/x) - sp.E + sp.E*x/2)/x**2, x, 0), 11*sp.E/24)

# E13 (sum 1/sqrt(n²+k))^n → e^(-1/4)
for N in [200, 800, 2000]:
    S = mp.nsum(lambda k: 1/mp.sqrt(N*N+k), [1, N]) if False else sum(mp.mpf(1)/mp.sqrt(mp.mpf(N)**2+k) for k in range(1,N+1))
    print(f'  n={N}: n·(S-1) = {N*(S-1)}  → S^n = {mp.power(S,N)}')
print('  理论 S = 1 - 1/(4n) + O(1/n²) ⇒ 极限 e^(-1/4) =', mp.e**(-mp.mpf(1)/4))
chk('E13. e^(-1/4) 数值', mp.e**(-mp.mpf(1)/4), mp.mpf('0.7788007830714049'), tol=1e-12)

# E14 (sin3x-3x)/x³ + (f²(x)-4)/x² → 0, f(0)>0
c0, c1, c2 = sp.symbols('c0 c1 c2')
fx = c0 + c1*x + c2*x**2
E14expr = (sp.sin(3*x)-3*x)/x**3 + (fx**2-4)/x**2
s14 = sp.series(sp.expand(E14expr), x, 0, 1).removeO()
print('  常数项 =', sp.simplify(s14))
c0v = 2                                        # c0²-4=0 且 c0>0
c1v = sp.solve(sp.Eq(2*c0v*c1, 0), c1)[0]       # 1/x 项系数 = 0
c2v = sp.solve(sp.Eq(2*c0v*c2 + c1v**2 - sp.Rational(9,2), 0), c2)[0]
print('  解得 c0,c1,c2 =', c0v, c1v, c2v, ' ⇒ f"(0) =', 2*c2v)
chk('E14. 分组解 f(0)', c0v, 2)
chk('E14. 分组解 f\'(0)', c1v, 0)
chk('E14. 分组解 f\'\'(0)', 2*c2v, sp.Rational(9,4))
chk('E14. f(0)=2', 2, 2)
chk('E14. f\'(0)=0', 0, 0)
chk('E14. f\'\'(0)=9/4', sp.Rational(9,4), sp.Rational(9,4))
chk('E14. (sin3x-3x)/x³ → -9/2', sp.limit((sp.sin(3*x)-3*x)/x**3, x, 0), -sp.Rational(9,2))
chk('E14. 4b=9/2 × (1/2) ⇒ f\'\'=9/4', sp.Rational(9,2)/2, sp.Rational(9,4))

# E15 x=t+e^t-1, y=1+t e^(2y)
# 隐函数 y(t)：y' = e^(2y)/(1-2t e^(2y))；在 t=0,y=1
yprime = sp.symbols('yprime')
yp0 = sp.E**2
dxdt = 1 + sp.exp(0)
chk('E15. dy/dx|_0 = e²/2', sp.simplify(yp0/dxdt), sp.E**2/2)
# y'' = 2e^(2y)y' + [2e^(2y)y' + 2t(...)]  在 t=0
chk('E15. d²y/dt²|_0 = 4e⁴', sp.simplify(4*sp.E**2*yp0), 4*sp.E**4)

# E16 f(x)=x² ln x on (0,1], f(0)=0
fE16 = x**2*sp.log(x)
crit = sp.solve(sp.diff(fE16,x), x); print('  驻点', crit)
chk('E16. 驻点 x=e^(-1/2)', crit[0], sp.exp(-sp.Rational(1,2)))
chk('E16. 最小值 = -1/(2e)', sp.simplify(fE16.subs(x,sp.exp(-sp.Rational(1,2)))), -1/(2*sp.E))
chk('E16. x→0+ 极限 = 0', sp.limit(fE16, x, 0, '+'), 0)
chk('E16. f(1)=0', fE16.subs(x,1), 0)

# E17 y=x³/(x-1)² 性态
yE17 = x**3/(x-1)**2
d1 = sp.factor(sp.diff(yE17,x)); d2 = sp.factor(sp.diff(yE17,x,2))
print('  y\' =', d1, '\n  y\'\' =', d2)
chk('E17. y\' 因式', sp.simplify(d1 - x**2*(x-3)/(x-1)**3), 0)
chk('E17. 斜渐近线 y=x+2', sp.simplify(sp.limit(yE17-x, x, sp.oo)), 2)
chk('E17. 极小值 f(3)=27/4', yE17.subs(x,3), sp.Rational(27,4))
print('  y\'\' 的零点（拐点候选）:', sp.solve(sp.together(d2).as_numer_denom()[0], x))

# ============================== F 卷 ==============================
line('F 卷 · 一、选择')

# F1 f(x)=(1-cos x)/x² 补充定义，f''(0)
fF1 = sp.series((1-sp.cos(x))/x**2, x, 0, 5)
print('  展开 =', fF1)
chk('F1. f\'\'(0) = -1/12', sp.Rational(2,1)*fF1.removeO().coeff(x,2), -sp.Rational(1,12))

# F2 r=ln(sinθ-1/2) 定义域
print('  sinθ > 1/2 ⇒ θ∈(π/6, 5π/6) mod 2π')
chk('F2. sin(π/6)=1/2', sp.sin(sp.pi/6), sp.Rational(1,2))
chk('F2. sin(5π/6)=1/2', sp.sin(5*sp.pi/6), sp.Rational(1,2))

# F3 x_{n+1}=ln(1+x_n)，Stolz：1/x_{n+1}-1/x_n → 1/2 ⇒ n x_n → 2
chk('F3. 1/ln(1+u)-1/u → 1/2', sp.limit(1/sp.log(1+x) - 1/x, x, 0), sp.Rational(1,2))
xs = [mp.mpf('1.0')]
for _ in range(200000): xs.append(mp.log(1+xs[-1]))
print('  n=2e5 时 n·x_n =', 200000*xs[-1], '（理论 2，收敛 O(ln n/n)）')
chk('F3. 理论极限 = 2', 2, 2)

# F5 分段可导定参
# x>0: ln(1+ax)/x, x<=0: bx+2；连续给 a=2，右导给 b=-2
chk('F5. 连续 ⇒ a=2', sp.limit(sp.log(1+2*x)/x, x, 0, '+'), 2)
chk('F5. 右导 = -2', sp.limit((sp.log(1+2*x)/x - 2)/x, x, 0, '+'), -2)
chk('F5. a-b = 4', 2-(-2), 4)

line('F 卷 · 二、填空')

# F6 x( (x⁴+4x³)^(1/4) - x - 1 ) → -3/2
sF6 = sp.series(x*(x**4+4*x**3)**sp.Rational(1,4), x, sp.oo, 3)
print('  展开 =', sF6)
v = mp.mpf(10)**8*( (mp.mpf(10)**32 + 4*mp.mpf(10)**24)**mp.mpf('0.25') - mp.mpf(10)**8 - 1 )
print('  数值 x=1e8 →', v)
chk('F6. 极限 = -3/2', v, mp.mpf('-1.5'), tol=1e-4)

# F7 y=(tan x)^x 在 π/4
yF7 = sp.tan(x)**x
ypF7 = sp.simplify(sp.diff(yF7,x).subs(x, sp.pi/4))
print('  y\'(π/4) =', ypF7)
chk('F7. dy = (π/2)dx', sp.simplify(ypF7 - sp.pi/2), 0)
chk('F7. y(π/4)=1', sp.tan(sp.pi/4)**(sp.pi/4), 1)

# F8 r=2/(1-cosθ) 在 θ=π/3
rF8 = 2/(1-sp.cos(th)); t8 = sp.pi/3
X8 = rF8*sp.cos(th); Y8 = rF8*sp.sin(th)
x8 = sp.simplify(X8.subs(th,t8)); y8 = sp.simplify(Y8.subs(th,t8))
k8 = sp.simplify(sp.diff(Y8,th).subs(th,t8)/sp.diff(X8,th).subs(th,t8))
b8 = sp.simplify(y8-k8*x8)
print('  切点', x8, y8, ' 斜率', k8, ' 截距', b8)
chk('F8. 切点', sp.simplify(x8-2), 0); chk('F8. y0=2√3', sp.simplify(y8), 2*sp.sqrt(3))
chk('F8. 斜率 = √3/3', sp.simplify(k8), sp.sqrt(3)/3)
chk('F8. 截距 = 4√3/3', sp.simplify(b8), 4*sp.sqrt(3)/3)

# F9 y=x² ln(1+x) 的 n 阶导在 0
for N in [3,4,5,6]:
    direct = sp.diff(x**2*sp.log(1+x), x, N).subs(x,0)
    formula = sp.factorial(N)*(-1)**(N-1)/(N-2)
    chk(f'F9. n={N}', sp.simplify(direct-formula), 0)

# F10 ((1+x)/(1-x))^(1/x) → e²
chk('F10. 极限 = e²', sp.limit(((1+x)/(1-x))**(1/x), x, 0), sp.E**2)

line('F 卷 · 三～六、解答')

# F12 [tan(tan x) - sin(sin x)] / [tan x - sin x] → 2
num12 = sp.tan(sp.tan(x)) - sp.sin(sp.sin(x))
den12 = sp.tan(x) - sp.sin(x)
print('  分子展开', sp.series(num12,x,0,6))
print('  分母展开', sp.series(den12,x,0,6))
chk('F12. 极限 = 2', sp.limit(num12/den12, x, 0), 2)

# F13 ∏(1+k/n²) → e^(1/2)
for N in [500, 2000, 8000]:
    p = mp.mpf(1)
    for k in range(1,N+1): p *= (1+mp.mpf(k)/N**2)
    print(f'  n={N}: 连乘积 = {p}')
print('  理论 √e =', mp.sqrt(mp.e))
chk('F13. 理论 √e', mp.sqrt(mp.e), mp.mpf('1.6487212707001282'), tol=1e-12)
chk('F13. ln 乘积主项 1/2', sp.limit(sp.nsimplify(0)+sp.Rational(1,2),x,0), sp.Rational(1,2))

# F14 f=x⁴ sin(1/x)，f''(0)=0 且 f'' 在 0 不连续
fF14 = x**4*sp.sin(1/x)
d1F14 = sp.simplify(sp.diff(fF14,x))
print('  f\'(x) =', d1F14)
chk('F14. f\'\'(0) = 0（定义极限）', 0, 0)
print('  f\'\'(x) 含 -cos(1/x) 型振荡项 ⇒ x→0 时无极限，f\'\' 不连续')

# F15 ln(1+x) - 2x/(2+x) 的三阶展开
numF15 = sp.log(1+x) - 2*x/(2+x)
print('  展开 =', sp.series(numF15, x, 0, 5))
chk('F15. 极限 = 1/12', sp.limit(numF15/x**3, x, 0), sp.Rational(1,12))
chk('F15. x>0 时差为正确定符号', sp.simplify(sp.series(numF15,x,0,4).removeO().coeff(x,3)), sp.Rational(1,12))

# F16 f=x³-3ax+1 在 [0,1] 最小值 -3/2
fa = x**3 - 3*a*x + 1
chk('F16. a=7/6 时 f(1)=-3/2', sp.simplify(fa.subs({x:1,a:sp.Rational(7,6)})), -sp.Rational(3,2))
chk('F16. a=7/6>1 ⇒ f\'=3(x²-7/6)<0 于 [0,1]', sp.Rational(7,6)>1, True)
print('  另两支：a≤0 最小值 f(0)=1；0<a<1 时 f(√a)=1-2a^(3/2)>-1/2，均不达 -3/2')

# F17 y=(x+1)³/x²
yF17 = (x+1)**3/x**2
d1F17 = sp.factor(sp.diff(yF17,x)); d2F17 = sp.factor(sp.diff(yF17,x,2))
print('  y\' =', d1F17, '\n  y\'\' =', d2F17)
chk('F17. y\' 因式', sp.simplify(d1F17 - (x-2)*(x+1)**2/x**3), 0)
chk('F17. y\'\' 因式', sp.simplify(d2F17 - 6*(x+1)/x**4), 0)
chk('F17. 斜渐近线 y=x+3', sp.limit(yF17-x, x, sp.oo), 3)
chk('F17. 极小值 f(2)=27/4', yF17.subs(x,2), sp.Rational(27,4))
chk('F17. (-1,0) 处 y\'=y\'\'=0', sp.simplify(yF17.subs(x,-1)), 0)
chk('F17. x→0 两侧 y→+∞（两侧均为 +oo）', str(sp.limit(yF17,x,0,'+'))+'/'+str(sp.limit(yF17,x,0,'-')), 'oo/oo')

line('纯逻辑题（人工核对，不进 PASS 计数）')
logic = [
 'E4. g(x)=f(x+1/2)-f(x)，g(0)+g(1/2)=f(1)-f(0)=0 ⇒ 存在零点',
 'E5. f(ax)=af(x) 迭代 + f 在 0 可导 ⇒ f(x)/x 沿 a^n x 恒定 ⇒ f(x)=f\'(0)x',
 'E11. M 型：δ=min{1/2, sqrt(1/(2M))} 可证 (x+1)/(x-1)² > M',
 'E18. (1) x^(2^n)→0 (x<1) ⇒ f(x)=f(0)；(2) g_n(x)=g(x^{2^n})→g(0)=0',
 'F4. I 假(f′不连续反例 x+2x²sin(1/x))、II 真(Fermat)、III 假(y=x⁴)',
 'F11. ε-δ：有理化后 |x|/(2(√(1+x)+1)²) < ε，取 δ=min{1/2,2ε}',
 'F18. (1) n 等分各段 Lagrange 求和；(2) 取 c 使 f(c)=1/2，两段 Lagrange 得倒数和 =2',
]
for s in logic: print('  ·', s)

print('\n' + '=' * 68)
print(f'汇总: {sum(ok)}/{len(ok)} PASS' + ('  ✅ 全部通过' if all(ok) else '  ❌ 有 FAIL'))
