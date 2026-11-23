# -*- coding: utf-8 -*-
"""复核 2024-2025 真题中答案册缺失或有争议的题。"""
import sympy as sp

x, t, th = sp.symbols('x t theta', real=True)
ok = fail = 0
def ck(name, got, want, tol=1e-9):
    global ok, fail
    d = sp.simplify(got - want) if not got.is_number else abs(complex(got) - complex(want))
    good = (abs(complex(d)) < tol) if not isinstance(d, (int, float, sp.Float)) else (abs(d) < tol)
    print(('PASS ' if good else 'FAIL ') + name + '  got=' + str(sp.nsimplify(got)) + ' want=' + str(want))
    ok += good; fail += (not good)

print('--- 第 6 题 lim_{x->-oo} x(sqrt(x^2+2024)+x) ---')
# x -> -oo, 用 t = -x -> +oo
expr6 = -t * (sp.sqrt(t**2 + 2024) - t)
lim6 = sp.limit(expr6, t, sp.oo)
ck('6 极限 = -1012', lim6, -1012)

print('\n--- 第 7 题 y=1/2 cot^2 x + ln sin x, dy ---')
y7 = sp.Rational(1,2)*sp.cot(x)**2 + sp.log(sp.sin(x))
d7 = sp.simplify(sp.diff(y7, x))
ck('7 y\' = -cot^3 x', sp.simplify(d7 + sp.cot(x)**3), 0)

print('\n--- 第 8 题 r=1+cos3th 在 th=pi/6 处切线斜率 ---')
r8 = 1 + sp.cos(3*th)
r8p = sp.diff(r8, th)
x8 = r8*sp.cos(th); y8 = r8*sp.sin(th)
k8 = sp.diff(y8, th)/sp.diff(x8, th)
kv = sp.simplify(k8.subs(th, sp.pi/6))
want8 = (5*sp.sqrt(3) - 6)/13
ck('8 斜率 = (5sqrt3-6)/13', sp.simplify(kv - want8), 0)

print('\n--- 第 9 题 分段可导 求 a-b ---')
a, b = sp.symbols('a b', real=True)
# 连续: a+b=0 ; 左导 = -pi/2 ; 右导 = 2a
left_der = sp.diff(x*sp.cos(sp.pi*x/2), x).subs(x, 1)
right_der = sp.diff(a*x**2 + b, x).subs(x, 1)
print('   左导 =', left_der, ' 右导 =', right_der)
eqs = [sp.Eq(a + b, 0), sp.Eq(right_der, left_der)]
sol = sp.solve(eqs, [a, b], dict=True)[0]
print('   a =', sol[a], ' b =', sol[b])
ck('9 a-b = -pi/2', sp.simplify(sol[a]-sol[b]), -sp.pi/2)

print('\n--- 第 12 题 lim_{x->0} (2sinx - arctan2x)/(x ln^2(1+x)) ---')
e12 = (2*sp.sin(x) - sp.atan(2*x))/(x*sp.log(1+x)**2)
lim12 = sp.limit(e12, x, 0)
ck('12 极限 = 7/3', lim12, sp.Rational(7,3))

print('\n--- 第 14 题 f(0)>0 且括号内极限为 0, 求 f\'\'(0) ---')
# 设 f(x) = a0 + a1 x + a2 x^2/2 (到二阶), f(0)=a0
a0, a1, a2 = sp.symbols('a0 a1 a2', real=True)
f = a0 + a1*x + a2*x**2/2
inner = sp.sin(3*x)/(3*x**3) + (f**2 - 2*f - 1)/x**2
ser = sp.series(inner, x, 0, 1).removeO()
num = sp.simplify(sp.together(ser))
print('   展开 =', num)
# 极限为 0 => 各幂次系数为 0
c_m2 = sp.simplify(sp.limit(inner*x**2, x, 0))
c_m1 = sp.simplify(sp.limit((inner - c_m2/x**2)*x, x, 0))
print('   1/x^2 系数 =', c_m2, '  1/x 系数 =', c_m1)
s14 = sp.solve([sp.Eq(c_m2, 0), sp.Eq(c_m1, 0)], [a0, a1], dict=True)
print('   解:', s14)
for s in s14:
    if s[a0] > 0:
        # 代回求常数项
        const = sp.simplify(sp.limit(inner.subs(s), x, 0))
        print('   a0=%s a1=%s, 常数项=%s' % (s[a0], s[a1], const))
        # 极限=0 => 常数项 = 0
        a2v = sp.solve(sp.Eq(const, 0), a2)
        print('   -> f\'\'(0) = a2 =', a2v)
        if a2v: ck('14 f\'\'(0) = 3/2', a2v[0], sp.Rational(3,2))

print('\n--- 第 16 题 f=lnlnx/lnx on [2,+oo): 极值与最值 ---')
y16 = sp.log(sp.log(x))/sp.log(x)
fp = sp.simplify(sp.diff(y16, x))
print('   f\' =', fp)
crit = sp.solve(sp.Eq(sp.numer(sp.together(fp)), 0), x)
print('   驻点:', crit)
for c in crit:
    if c.is_real and c > 2:
        print('   f(%s) = %s' % (c, sp.simplify(y16.subs(x, c))))
print('   f(2) =', sp.nsimplify(y16.subs(x, 2)), '=', float(y16.subs(x,2)))
print('   lim x->oo =', sp.limit(y16, x, sp.oo))

print('\n合计 PASS=%d FAIL=%d' % (ok, fail))
