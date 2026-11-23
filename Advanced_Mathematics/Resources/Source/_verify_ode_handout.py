# -*- coding: utf-8 -*-
"""期末微分方程讲义 · 三年真题解答复核。

依据：2023-24 第17题（伯努利）、2024-25 第16题（可降阶）+第17题（分段衔接）、
      2025-26 第16题（齐次初值）+第17题（已知特解反求）。
用法：/d/anaconda3/python _verify_ode_handout.py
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

x = sp.symbols('x', positive=True)
y = sp.Function('y')
Y = sp.Function('Y')


def ode_residual(expr, y_sub, x_sym=x):
    """把候选解代入 ODE 左端，取残差。"""
    return sp.simplify(expr.subs(y(x_sym), y_sub).doit())


def main() -> int:
    print('=== A. 2023-24 第17题：伯努利方程 ===')
    # y' - (x + 2/x)y + (x/2)y^2 = 0, y(sqrt2)=e
    # 答案册: y = 1 / (2*e^(x^2/2)/x^2 - 1/x^2 + 1/2)
    y23 = 1/(2*sp.exp(-x**2/2)/x**2 - 1/x**2 + sp.Rational(1, 2))
    ode23 = sp.diff(y(x), x) - (x + 2/x)*y(x) + x/2*y(x)**2
    res23 = sp.simplify(ode23.subs(y(x), y23).doit())
    chk('23-24 伯努利：答案代入 ODE 残差=0', sp.simplify(res23), 0)
    # 初值 y(sqrt2)=e
    v0 = sp.simplify(y23.subs(x, sp.sqrt(2)))
    chk('23-24 初值 y(sqrt2)=e', sp.simplify(v0 - sp.E), 0)
    # 独立推导：z=1/y 满足 z'+(x+2/x)z=x/2
    z = sp.Function('z')
    zsol = (x**2-2)/(2*x**2) + 2*sp.exp(-x**2/2)/x**2
    ode_z = sp.diff(z(x), x) + (x+2/x)*z(x) - x/2
    chk('23-24 换元 z=1/y 的方程残差=0', sp.simplify(ode_z.subs(z(x), zsol).doit()), 0)

    print('\n=== B. 2024-25 第16题：可降阶方程 ===')
    # y'' - (1/x)y' - x*sin x = 0
    # 答案册: y = -x*sin x - cos x + C1*x^2 + C2
    C1, C2 = sp.symbols('C1 C2')
    y24 = -x*sp.sin(x) - sp.cos(x) + C1*x**2 + C2
    ode24 = sp.diff(y(x), x, 2) - sp.diff(y(x), x)/x - x*sp.sin(x)
    chk('24-25 可降阶：答案代入残差=0', sp.simplify(ode24.subs(y(x), y24).doit()), 0)
    # 降阶 t=y': t' - t/x = x sin x, 积分因子 e^{int -1/x dx}=1/x
    t = sp.Function('t')
    t24 = -x*sp.sin(x) - sp.cos(x) + 2*C1*x   # y'= -sin x - x cos x + sin x + 2C1x = -x cos x? 检查
    # 直接算 y' 作为 t 的候选
    t_true = sp.diff(y24, x)
    chk('24-25 t=y\' 满足 t\'-t/x=x sinx',
        sp.simplify(sp.diff(t_true, x) - t_true/x - x*sp.sin(x)), 0)

    print('\n=== C. 2024-25 第17题：分段微分方程 + 光滑衔接 ===')
    # x<=2: y'=x^3(1+y), y(0)=0 → ln(1+y)=x^4/4, y=e^{x^4/4}-1
    y_left = sp.exp(x**4/4) - 1
    chk('24-25 左段：y(0)=0', sp.simplify(y_left.subs(x, 0)), 0)
    chk('24-25 左段：满足 y\'=x^3(1+y)',
        sp.simplify(sp.diff(y_left, x) - x**3*(1+y_left)), 0)
    # y(2)=e^4-1, y'(2)= 2^3*e^4 = 8e^4
    y2 = sp.simplify(y_left.subs(x, 2))
    yp2 = sp.simplify(sp.diff(y_left, x).subs(x, 2))
    chk('24-25 衔接 y(2)=e^4-1', sp.simplify(y2-(sp.exp(4)-1)), 0)
    chk('24-25 衔接 y\'(2)=8e^4', sp.simplify(yp2-8*sp.exp(4)), 0)
    # x>=2: y''-4y'+4y+4=0 → y=C1*e^{2x}+C2*x*e^{2x}-1
    y_right = -11*sp.exp(2*x) + 6*x*sp.exp(2*x) - 1
    ode_right = sp.diff(y(x), x, 2) - 4*sp.diff(y(x), x) + 4*y(x) + 4
    chk('24-25 右段通解形式代入残差=0', sp.simplify(ode_right.subs(y(x), y_right).doit()), 0)
    chk('24-25 右段 y(2)=e^4-1', sp.simplify(y_right.subs(x, 2)-(sp.exp(4)-1)), 0)
    chk('24-25 右段 y\'(2)=8e^4', sp.simplify(sp.diff(y_right, x).subs(x, 2)-8*sp.exp(4)), 0)
    chk('24-25 y(4)=13e^8-1', sp.simplify(y_right.subs(x, 4)-(13*sp.exp(8)-1)), 0)

    print('\n=== D. 2025-26 第16题：齐次方程初值 ===')
    # dy/dx = (x^2 + 2y^2)/(xy), y(1)=1
    # 齐次：令 u=y/x, y=ux, y'=u+x u'
    # u + x u' = (1+2u^2)/u  → x u' = (1+u^2)/u → u du/(1+u^2) = dx/x
    # (1/2)ln(1+u^2)=ln x + C → 1+u^2 = C x^2 → x^2+y^2 = C x^4
    # y(1)=1 → C=2 → y^2 = 2x^4-x^2 → y = x*sqrt(2x^2-1)
    y25 = x*sp.sqrt(2*x**2-1)
    ode25 = sp.diff(y(x), x) - (x**2 + 2*y(x)**2)/(x*y(x))
    chk('25-26 齐次：候选解代入残差=0', sp.simplify(ode25.subs(y(x), y25).doit()), 0)
    chk('25-26 初值 y(1)=1', sp.simplify(y25.subs(x, 1)-1), 0)
    # 数值交叉：用 mpmath 积分方程验证（导数）
    mp.mp.dps = 30
    f = sp.lambdify(x, y25, 'mpmath')
    rhs = sp.lambdify(x, (x**2+2*y25**2)/(x*y25), 'mpmath')
    p = mp.mpf('1.3')
    got = (f(p+mp.mpf('1e-7'))-f(p-mp.mpf('1e-7')))/mp.mpf('2e-7')
    chk('25-26 数值导数=右端 @x=1.3', got, rhs(p), tol=1e-5)

    print('\n=== E. 2025-26 第17题：已知特解反求 ===')
    # 正确题面（400dpi 高倍重读）：x^2(x+2)y'' + p(x)y' - (x^2+4x+2)y = 0
    # 初版讲义误抄成 -(4x+2)y，导致 p 与第二基解全错——本段为修正版
    coef_y = x**2 + 4*x + 2
    yp = -1/x**2
    ypp = 2/x**3
    p_expr = sp.simplify((x**2*(x+2)*ypp - coef_y/x) * x**2)
    print('  推得 p(x) =', sp.factor(p_expr))
    chk('25-26 p(x) = -x(x^2+2x-2) = -x^3-2x^2+2x',
        sp.expand(p_expr + x**3 + 2*x**2 - 2*x), 0)
    # 降阶：y=u/x，A=x(x+2)，B=-(x^2+4x+2)
    u = sp.Function('u')
    y_sub = u(x)/x
    expr = x**2*(x+2)*sp.diff(y_sub, x, 2) + p_expr*sp.diff(y_sub, x) - coef_y*y_sub
    A = sp.expand(sp.simplify(expr)).coeff(sp.diff(u(x), x, 2))
    B = sp.expand(sp.simplify(expr)).coeff(sp.diff(u(x), x))
    chk('25-26 降阶 A=x(x+2)', sp.expand(A - x*(x+2)), 0)
    chk('25-26 降阶 B=-(x^2+4x+2)', sp.expand(B + x**2 + 4*x + 2), 0)
    ratio = sp.simplify(-B/A)
    chk('25-26 w 的对数导数积分 = x+ln(x^2+2x)',
        sp.simplify(sp.integrate(ratio, x) - (x + sp.log(x**2+2*x))), 0)
    w_sol = sp.simplify(sp.exp(x)*(x**2+2*x))
    u_sol = sp.integrate(w_sol, x)
    y2 = sp.simplify(u_sol/x)
    print('  第二基解 y2 =', y2)
    ode_gen = x**2*(x+2)*sp.diff(Y(x), x, 2) + p_expr*sp.diff(Y(x), x) - coef_y*Y(x)
    chk('25-26 基解 y=1/x 残差=0', sp.simplify(ode_gen.subs(Y(x), 1/x).doit()), 0)
    chk('25-26 第二基解 y=x*exp(x) 残差=0',
        sp.simplify(ode_gen.subs(Y(x), x*sp.exp(x)).doit()), 0)
    chk('25-26 第二基解等于 x*exp(x)（降阶积分结果化简）',
        sp.simplify(y2 - x*sp.exp(x)), 0)
    # 不利结果：dsolve 级数通解 C2*x+C1/x 中 y=x 不是解
    chk('25-26 y=x 不满足方程（dsolve 级数解不可用）',
        sp.simplify(ode_gen.subs(Y(x), x).doit()) != 0, True)

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
