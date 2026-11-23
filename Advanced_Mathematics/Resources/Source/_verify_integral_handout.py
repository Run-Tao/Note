# -*- coding: utf-8 -*-
"""期末复习讲义 · 不定积分（作业 20 的 12 道小题）复核。

用法：/d/anaconda3/python _verify_integral_handout.py
判据：sympy 符号求导 + mpmath 数值导数双重；另有域条件不利结果断言。
"""
from __future__ import annotations

import os
import sys

import mpmath as mp
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL_SCRIPTS = r'C:\Users\Taoli\.workbuddy\skills\gaoshu-exam-prep\scripts'
if SKILL_SCRIPTS not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS)
from verify_answers import chk, summary  # noqa: E402

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, ValueError):
    pass

x = sp.symbols('x', real=True)

# (编号, 原函数 F, 被积函数 f, 符号检验样点, 数值检验样点)
CASES = [
    ('(1)', -(5 - 3*x)**3/sp.Integer(9), (5 - 3*x)**2, 0, 0.7),
    ('(3)', sp.exp(x**2)/2, x*sp.exp(x**2), 0, 0.6),
    ('(6)', sp.log((sp.exp(x)-1)/(sp.exp(x)+1))/2,
     1/(sp.exp(x)-sp.exp(-x)), 1, 1.3),
    ('(8)', 2*sp.sin(sp.sqrt(x)), sp.cos(sp.sqrt(x))/sp.sqrt(x), 2, 1.7),
    ('(11)', -1/(x**2-5*x+8), (2*x-5)/(x**2-5*x+8)**2, 0, 0.4),
    ('(13)', -(1-2*x**3)**sp.Rational(2,3)/4,
     x**2/(1-2*x**3)**sp.Rational(1,3), 0, 0.5),
    ('(16)', sp.Rational(3,2)*(sp.sin(x)-sp.cos(x))**sp.Rational(2,3),
     (sp.sin(x)+sp.cos(x))/(sp.sin(x)-sp.cos(x))**sp.Rational(1,3), 1, 1.2),
    ('(18)', x-sp.log(1+sp.exp(x)), 1/(1+sp.exp(x)), 0, 0.8),
    ('第二组(1)', sp.sqrt(2*x)-sp.log(1+sp.sqrt(2*x)),
     1/(1+sp.sqrt(2*x)), 2, 1.1),
    ('第二组(3)', sp.acos(1/x), 1/(x*sp.sqrt(x**2-1)), 2, 1.8),
    ('第二组(6)', sp.sqrt(x**2-9)-3*sp.acos(3/x),
     sp.sqrt(x**2-9)/x, 4, 4.5),
    ('第二组(8)', (sp.sqrt(1-x**2)-1)/x+sp.asin(x),
     1/(1+sp.sqrt(1-x**2)), sp.Rational(1,2), 0.55),
    # 讲义自测变式（原创，不在作业 20 原题中）
    ('自测1', (1+x**2)**6/sp.Integer(12), x*(1+x**2)**5, 0, 0.6),
    ('自测2', -1/sp.log(x), 1/(x*sp.log(x)**2), 2, 2.3),
    ('自测3', sp.acos(2/x)/2, 1/(x*sp.sqrt(x**2-4)), 3, 3.4),
    ('自测4', sp.atan(sp.exp(x)), sp.exp(x)/(1+sp.exp(2*x)), 0, 0.4),
]


def numeric_derivative(fn, x0, h=mp.mpf('1e-7')):
    """中心差分，独立于符号推导。"""
    return (fn(x0 + h) - fn(x0 - h)) / (2*h)


def main() -> int:
    print('=== A. 符号复核：F\'(x) = f(x) ===')
    for tag, F, f, _, x0 in CASES:
        diff = sp.simplify(sp.diff(F, x) - f)
        if diff == 0:
            chk(f'{tag} 符号求导差为 0', '0', '0')
        else:
            # arccos 型在 sympy 下不自动合并 sqrt(1-1/x^2) 与 sqrt(x^2-1)/x
            # → 在定义域内取一点做符号表达式的数值判定，不是判题目错
            val = complex(sp.N(diff.subs(x, sp.Rational(str(x0)))))
            chk(f'{tag} 符号导数在 x={x0} 处为 0', abs(val), 0, tol=1e-9)
            print(f'   （符号式未自动合并，取 x={x0} 数值判定 |差|={abs(val):.2e}）')

    print('\n=== B. 数值交叉验证（mpmath 中心差分）===')
    mp.mp.dps = 40
    for tag, F, f, _, x0 in CASES:
        Fn = sp.lambdify(x, F, 'mpmath')
        fn = sp.lambdify(x, f, 'mpmath')
        point = mp.mpf(str(x0))
        got = numeric_derivative(Fn, point)
        want = fn(point)
        chk(f'{tag} 数值导数 @x={x0}', got, want, tol=1e-5)

    print('\n=== C. 不利结果：域条件必须在讲义里写清 ===')
    # 第二组(3)：x<-1 时 arccos(1/x) 的导数等于 -f，不是 f
    F10 = sp.lambdify(x, sp.acos(1/x), 'mpmath')
    f10 = sp.lambdify(x, 1/(x*sp.sqrt(x**2-1)), 'mpmath')
    p = mp.mpf('-2')
    d10 = numeric_derivative(F10, p)
    chk('第二组(3) x=-2：导数 = -f（原函数须换号）', d10, -f10(p), tol=1e-6)
    chk('第二组(3) x=-2：不是 +f', str(abs(d10 - f10(p)) > 1e-3), 'True')

    # 第二组(6)：x<-3 时原式不成立；把 -3 arccos(3/x) 改成 +3 arccos(3/x) 才对
    F11_bad = sp.lambdify(x, sp.sqrt(x**2-9)-3*sp.acos(3/x), 'mpmath')
    F11_fix = sp.lambdify(x, sp.sqrt(x**2-9)+3*sp.acos(3/x), 'mpmath')
    f11 = sp.lambdify(x, sp.sqrt(x**2-9)/x, 'mpmath')
    p = mp.mpf('-4.5')
    d_bad = numeric_derivative(F11_bad, p)
    chk('第二组(6) 原式在 x=-4.5 不成立', str(abs(d_bad - f11(p)) > 1e-3), 'True')
    d_fix = numeric_derivative(F11_fix, p)
    chk('第二组(6) 改用 +3 arccos(3/x) 后导数 = f', d_fix, f11(p), tol=1e-6)

    # (13)：1-2x^3<0 时 sympy 分数次幂走复根；实数域需限定 x < 2^(-1/3)
    chk('(13) 实数域上界 2^(-1/3) ≈ 0.7937',
        round(float(2**(-sp.Rational(1,3))), 4), 0.7937, tol=1e-4)

    # (16)：sin x = cos x 处被积函数无定义
    chk('(16) 奇点 x=pi/4', round(float(sp.pi/4), 4), 0.7854, tol=1e-4)

    print('\n=== D. 常数差校验（同一原函数两样点差 = 定积分）===')
    F18 = sp.lambdify(x, x-sp.log(1+sp.exp(x)), 'mpmath')
    f18 = sp.lambdify(x, 1/(1+sp.exp(x)), 'mpmath')
    delta = F18(mp.mpf('1.5')) - F18(mp.mpf('0.2'))
    integral = mp.quad(f18, [mp.mpf('0.2'), mp.mpf('1.5')])
    chk('(18) F(1.5)-F(0.2) = 定积分', delta, integral, tol=1e-8)

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
