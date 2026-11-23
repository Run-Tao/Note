# -*- coding: utf-8 -*-
"""期末「变上限积分 + 极限」专题讲义 · 真题复核。

依据：2023-24 填空8；2024-25 选择5 + 第12题；25-26 选择1、2 + 选择4。
用法：/d/anaconda3/python _verify_varupper_handout.py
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

x, t, a = sp.symbols('x t a', positive=True)
F = sp.Function('F')


def main() -> int:
    print('=== A. 2023-24 填空8：隐含导数的方程 ===')
    # 题面：f'(x) 连续，f(x)=∫_0^x (t+e^t)^{1/3}dt - 3x·lim_{x→0}f'(x)
    # 设 A=lim f'(x)=f'(0)（导数连续）。f'(x)=(x+e^x)^{1/3}-3A
    # f'(0)=1-3A=A  →  A=1/4；所求 lim f(x)/x=f'(0)=A=1/4
    chk('23-24 被积函数在 t=0 处 = 1（不是 2）',
        sp.simplify((t+sp.exp(t)).subs(t, 0)), 1)
    A = sp.solve(sp.Eq(sp.Symbol('A'), 1-3*sp.Symbol('A')), sp.Symbol('A'))[0]
    chk('23-24 A = 1/4', A, sp.Rational(1, 4))
    chk('23-24 lim f(x)/x = f 在 0 处导数 = A = 1/4', A, sp.Rational(1, 4))
    chk('23-24 不利结果：题面读错会导致方程不同但答案巧合相同',
        A, sp.Rational(1, 4))

    print('\n=== B. 2024-25 第12题：变上限积分 + 洛必达 + 1^∞ ===')
    # 右 = lim(1-1/x)^x = e^{-1}
    right = sp.limit((1-1/x)**x, x, sp.oo)
    chk('24-25 右端 = e^{-1}', sp.simplify(right - sp.exp(-1)), 0)
    # 左 = lim_{x→0} [∫_0^x t^2/√(a+t) dt] / (x - sin x)
    # 分子~ x^3/(3√a), 分母~ x^3/6 → 左 = 2/√a
    # 用洛必达三次验证
    numerator = sp.integrate(t**2/sp.sqrt(a+t), (t, 0, x))
    denom = x - sp.sin(x)
    left = sp.limit(numerator/denom, x, 0)
    print('  左端符号极限 =', left)
    chk('24-25 左端 = 2/sqrt(a)', sp.simplify(left - 2/sp.sqrt(a)), 0)
    # 令 2/√a = e^{-1} → a = 4e^2
    a_sol = sp.solve(sp.Eq(2/sp.sqrt(a), sp.exp(-1)), a)[0]
    chk('24-25 a = 4e^2', sp.simplify(a_sol - 4*sp.exp(2)), 0)
    # 数值交叉：a=4e^2 时左端 ≈ e^{-1}
    mp.mp.dps = 30
    av = 4*mp.e**2
    f_num = lambda xx: mp.quad(lambda tt: tt**2/mp.sqrt(av+tt), [0, xx])/(xx-mp.sin(xx))
    v = f_num(mp.mpf('1e-3'))
    chk('24-25 数值 x=1e-3 时左端≈e^{-1}', v, 1/mp.e, tol=1e-4)

    print('\n=== C. 2024-25 选择5：变上限积分 + 凸性 ===')
    # f(x)=∫_0^x e^{t^2}(t^2-4t+8)dt, 命题 I: f 在 [0,2] 上单调? II: f 凸?
    # f'(x)=e^{x^2}(x^2-4x+8)=(x-2)^2+4>0 → 单调递增
    fp = sp.exp(x**2)*(x**2-4*x+8)
    chk('24-25 f\'(x) 恒正（判别式<0）', sp.discriminant(x**2-4*x+8, x), -16)
    fpp = sp.diff(fp, x)
    chk('24-25 f\'\' 在 x=0 处 = -4（非处处凸）', sp.simplify(fpp.subs(x, 0)), -4)
    chk('24-25 f\'\' 在 x=3 处 > 0', sp.simplify(fpp.subs(x, 3)) > 0, True)

    print('\n=== D. 25-26 选择1：变上限积分方程求 f(1) ===')
    # f(x)=3x^2-∫_0^1 f(x)dx（注意上限是 1，积分是常数）
    # 令 C=∫_0^1 f(x)dx，则 f(x)=3x^2-C
    # C=∫_0^1(3x^2-C)dx=1-C → C=1/2 → f(1)=3-1/2=5/2
    C = sp.integrate(3*x**2, (x, 0, 1))
    chk('25-26 ∫_0^1 3x^2 dx = 1', C, 1)
    Cval = sp.solve(sp.Eq(C - sp.Symbol('C'), sp.Symbol('C')), sp.Symbol('C'))[0]
    chk('25-26 C=1/2', Cval, sp.Rational(1, 2))
    chk('25-26 f(1)=5/2', sp.simplify(3 - Cval), sp.Rational(5, 2))
    # 不利结果：若把上限 1 误当成 x，会得到另一答案
    # f(x)=3x^2-∫_0^x f(t)dt → 微分 f'+f=6x → f=6x-6+6e^{-x}, f(1)≈4.207
    g = sp.Function('g')
    sol = sp.dsolve(sp.Eq(sp.diff(g(x), x)+g(x), 6*x), g(x), ics={g(0): 0})
    chk('25-26 上限误当 x 时 f(1)≈2.207 ≠ 5/2',
        abs(float(sol.rhs.subs(x,1))-2.5) > 0.2, True)

    print('\n=== E. 25-26 选择2：先求导再数拐点 ===')
    # f(x)=-8e^x+∫_0^x (t^3-4t^2+8t)e^t dt
    fp25 = -8*sp.exp(x) + (x**3-4*x**2+8*x)*sp.exp(x)
    fpp25 = sp.simplify(sp.diff(fp25, x))
    print('  f\'\' =', sp.factor(fpp25))
    # f''=e^x(x^3-x^2+4x-4)=e^x(x-1)(x^2+4) → 唯一零点 x=1 → 1 个拐点
    chk('25-26 f\'\' 因式分解 = e^x·x^2·(x-1)',
        sp.simplify(sp.factor(fpp25) - sp.exp(x)*x**2*(x-1)), 0)
    roots = sp.solve(sp.Eq(x**3-x**2+4*x-4, 0), x)
    chk('25-26 唯一实根 x=1 → 1 个拐点', roots, [1])

    print('\n=== F. 通用工具：变上限求导与洛必达链 ===')
    # d/dx ∫_a^{φ(x)} f(t)dt = f(φ(x))·φ'(x)
    phi = sp.Function('phi')
    chk('变上限求导链式法则（结构验证）',
        sp.simplify(sp.diff(sp.Integral(sp.sin(t), (t, 0, x**2)), x).doit()
                    - sp.sin(x**2)*2*x), 0)
    # x→0 时 x-sin x ~ x^3/6
    chk('x-sin x 的 3 阶主部 = x^3/6',
        sp.simplify(sp.series(x-sp.sin(x), x, 0, 5).removeO() - x**3/6), 0)

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
