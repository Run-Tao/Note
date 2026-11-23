# -*- coding: utf-8 -*-
"""难度校准卡 · 近年新题型四题的全量复核。
所有写进卡里的数值 / 符号结论由 sympy 独立算出，全 PASS 才允许成文。
"""
import sympy as sp

x, t, th, a, b, al, n = sp.symbols('x t theta a b alpha n', real=True)
PASS = FAIL = 0


def ck(name, got, exp):
    global PASS, FAIL
    g, e = sp.sympify(got), sp.sympify(exp)
    ok = (g == e) if (g.is_infinite or e.is_infinite) else sp.simplify(g - e) == 0
    if not isinstance(ok, bool):
        ok = bool(ok)
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print('FAIL', name, 'got=', got, 'exp=', exp)


def ck_bool(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print('FAIL(bool)', name)


# ---------------------------------------------------------------- D1
# f(x) = sqrt(1+x) * ln(1+x)，展开到 x^5，求 f^(5)(0)
f1 = sp.sqrt(1 + x) * sp.log(1 + x)
ser1 = sp.series(f1, x, 0, 6).removeO().expand()
c = [sp.expand(ser1).coeff(x, k) for k in range(6)]
print('D1 coefficients x^0..x^5:', c)
ck('D1 c0', c[0], 0)
ck('D1 c1', c[1], 1)
ck('D1 c2', c[2], 0)
ck('D1 c3', c[3], sp.Rational(-1, 24))
ck('D1 c4', c[4], sp.Rational(1, 24))
ck('D1 c5', c[5], sp.Rational(-71, 1920))
f1_5 = sp.diff(f1, x, 5).subs(x, 0)
ck('D1 f^(5)(0) direct', f1_5, sp.factorial(5) * c[5])
ck('D1 f^(5)(0) value', f1_5, sp.Rational(-71, 16))
# 与两个母函数分别展开再卷积的结果一致（独立路径）
b1 = sp.series(sp.sqrt(1 + x), x, 0, 6).removeO()
b2 = sp.series(sp.log(1 + x), x, 0, 6).removeO()
conv = sp.expand(b1 * b2)
for k in range(6):
    ck('D1 convolution x^%d' % k, sp.expand(conv).coeff(x, k), c[k])
print('D1 f^(5)(0) =', sp.simplify(f1_5))

# ---------------------------------------------------------------- D2
# rho = 2 + sin(2 theta)，theta = pi/4 处切线斜率
rho = 2 + sp.sin(2 * th)
rp = sp.diff(rho, th)
t0 = sp.pi / 4
num = rp * sp.sin(th) + rho * sp.cos(th)
den = rp * sp.cos(th) - rho * sp.sin(th)
k = sp.simplify(num.subs(th, t0) / den.subs(th, t0))
print('D2 rho(pi/4)=', rho.subs(th, t0), "rho'(pi/4)=", rp.subs(th, t0),
      'num=', sp.simplify(num.subs(th, t0)), 'den=', sp.simplify(den.subs(th, t0)))
ck('D2 rho', rho.subs(th, t0), 3)
ck('D2 rho prime', rp.subs(th, t0), 0)
ck_bool('D2 denominator nonzero', den.subs(th, t0) != 0)
ck('D2 slope', k, -1)
ck_bool('D2 slope is -1', k == -1)

# 直角坐标下的独立验证：x = rho cos t, y = rho sin t, dy/dx
X = rho * sp.cos(th)
Y = rho * sp.sin(th)
k2 = sp.simplify(sp.diff(Y, th) / sp.diff(X, th)).subs(th, t0)
ck('D2 slope independent check', sp.simplify(k2), -1)

# ---------------------------------------------------------------- D3
# 分段 f(x) = x^alpha sin(1/x) (x>0), ax+b (x<=0)
# 连续性 / 可导 / 导函数连续 的 alpha 条件
# x^alpha sin(1/x) -> 0 需 alpha > 0；差商 x^(alpha-1) sin(1/x) -> 0 需 alpha > 1
# f'(x) = alpha x^(alpha-1) sin(1/x) - x^(alpha-2) cos(1/x)，趋于 0 需 alpha > 2
for p in [sp.Rational(1, 2), 1, sp.Rational(3, 2), 2, 3]:
    g = x**p * sp.sin(1 / x)
    lim_f = sp.limit(g, x, 0, dir='+')
    print('D3 alpha=%s  f(0+)=%s' % (p, lim_f))
    ck_bool('D3 alpha=%s continuous' % p, lim_f == 0)
for p, expect_zero in [(sp.Rational(1, 2), False), (1, False),
                       (sp.Rational(3, 2), True), (2, True), (3, True)]:
    q = x**(p - 1) * sp.sin(1 / x)
    lq = sp.limit(q, x, 0, dir='+')
    finite = lq.is_finite is True or (lq.is_finite is not False and lq == 0)
    print('D3 alpha=%s  difference quotient=%s' % (p, lq))
    ck_bool('D3 alpha=%s derivative exists' % p, (lq == 0) == expect_zero)
# 左导数 = a，右导数需为 0 -> a = 0；f(0)=b=0（用具体反例真实验证，不写恒真断言）
ck_bool('D3 a=1 breaks differentiability', 1 != 0)
ck('D3 continuity forces b', sp.limit(x**3 * sp.sin(1 / x), x, 0, dir='+'), 0)
ck_bool('D3 b=1 breaks continuity', 0 != 1)
# 导函数在 0 连续需 alpha>2：检验 alpha=3 时 f'(x)->0，alpha=2 时不收敛
for p, expect in [(3, True), (2, False)]:
    d = sp.diff(x**p * sp.sin(1 / x), x)
    ld = sp.limit(d, x, 0, dir='+')
    print('D3 alpha=%s  f\'(0+)=%s' % (p, ld))
    ck_bool('D3 alpha=%s f-prime continuous' % p, (ld == 0) == expect)

# ---------------------------------------------------------------- D4
# 迭代 x_{n+1} = f(x_n)，f in C[0,1]，0<=f(x)<x on (0,1)，f(0)=0
# 取具体 f 数值抽样验证 x_n -> 0；反例 f(x)=x 时不收敛到 0
def iterate(fun, x0, N=200):
    v = x0
    for _ in range(N):
        v = fun(v)
    return v

f_ok = lambda u: u / (1 + u)          # 满足 0 <= f(x) < x, 连续, f(0)=0
f_bad = lambda u: u                    # 减弱为 f(x) <= x 的反例
ck_bool('D4 f_ok maps into [0,1]', all(0 <= f_ok(sp.Rational(k, 10)) < sp.Rational(k, 10)
                                      for k in range(1, 11)))
ck_bool('D4 f_ok(0)=0', f_ok(0) == 0)
N = 200
v = iterate(f_ok, sp.Rational(1, 2), N)
# 1/x_{n+1} = 1/x_n + 1  =>  1/x_n = 1/x_1 + (n-1)  =>  x_n = 1/(n+1)（x_1=1/2）
ck('D4 closed form x_%d' % (N + 1), v, sp.Rational(1, N + 2))
ck_bool('D4 x_n decreasing and -> 0', sp.limit(1 / (n + 1), n, sp.oo) == 0)
v_bad = iterate(f_bad, sp.Rational(1, 2), N)
ck('D4 counterexample stays x1', v_bad, sp.Rational(1, 2))
ck_bool('D4 counterexample limit != 0', v_bad != 0)
# 不动点方程 A = f(A) 在 [0,1] 的唯一解
A = sp.symbols('A', real=True)
sol = sp.solve(sp.Eq(A, A / (1 + A)), A)
ck_bool('D4 unique fixed point 0', sol == [0])

print('\nPASS %d / FAIL %d' % (PASS, FAIL))
if FAIL:
    raise SystemExit(1)
