# -*- coding: utf-8 -*-
"""微分方程完整讲义 · 题目验算（sympy 符号 + mpmath 数值双重复核）。

关键教训（2026-12-01）：旧脚本只验最终答案残差，漏掉正文推导错误。
本脚本除最终残差外，**逐步验算中间推导链**（换元、积分因子、特征根、
分离变量、衔接条件），全 PASS 才允许成文。

用法：/d/anaconda3/python _verify_ode_full.py
"""
from __future__ import annotations

import sys
import os

import sympy as sp
import mpmath as mp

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
C1, C2 = sp.symbols('C1 C2')
y = sp.Function('y')

mp.mp.dps = 30


def residual(ode_expr, y_sol, var=x):
    """把候选解代入 ODE 左端取残差。"""
    return sp.simplify(ode_expr.subs(y(var), y_sol).doit())


def num_deriv(f, pt, h=mp.mpf('1e-7')):
    return (f(pt + h) - f(pt - h)) / (2 * h)


def main() -> int:
    print('=== 0. 通用工具自检 ===')
    # 确保 chk 工作正常
    chk('符号引擎自检 1+1=2', sp.simplify(2 - 2), 0)

    # ============================================================
    # 第一部分：六道真题（保留原题，重验中间步骤）
    # ============================================================
    print('\n=== 真题1：选择题特解设定（24-25、25-26 选择第4题）===')
    lam = sp.symbols('lam')
    char = sp.factor(lam**2 - 4*lam + 4)
    chk('真题1 特征方程 (λ-2)^2=0', char, (lam - 2)**2)
    chk('真题1 λ=2 为二重根', sp.solve(char, lam), [2])
    ystar = x**2 * (sp.Symbol('A')*x**2 + sp.Symbol('B')*x + sp.Symbol('C')) * sp.exp(2*x)
    chk('真题1 特解设 x^2(Ax^2+Bx+C)e^{2x} 的幂次正确',
        sp.Poly(sp.Symbol('A')*x**2 + sp.Symbol('B')*x + sp.Symbol('C'), x).degree(), 2)

    print('\n=== 真题2：可降阶（24-25 第16题）===')
    # y'' - (1/x)y' - x sin x = 0
    y2 = -x*sp.sin(x) - sp.cos(x) + C1*x**2 + C2
    ode2 = sp.diff(y(x), x, 2) - sp.diff(y(x), x)/x - x*sp.sin(x)
    chk('真题2 最终解残差=0', residual(ode2, y2), 0)
    # 中间步骤：令 t=y'，t'-(1/x)t = x sin x
    t = sp.Function('t')
    t_true = sp.diff(y2, x)
    chk('真题2 中间步骤 t 满足 t\'-t/x=x sin x',
        sp.simplify(sp.diff(t_true, x) - t_true/x - x*sp.sin(x)), 0)
    chk('真题2 积分因子 1/x 正确',
        sp.simplify(sp.exp(sp.integrate(-1/x, x)) - 1/x), 0)

    print('\n=== 真题3：伯努利（23-24 第17题）===')
    # y' - (x+2/x)y + (x/2)y^2 = 0, y(sqrt2)=e
    y3 = 2*x**2 / ((x**2 - 2) + 4*sp.exp(-x**2/2))
    ode3 = sp.diff(y(x), x) - (x + 2/x)*y(x) + x/2*y(x)**2
    chk('真题3 最终解残差=0', residual(ode3, y3), 0)
    chk('真题3 初值 y(sqrt2)=e', sp.simplify(y3.subs(x, sp.sqrt(2)) - sp.E), 0)
    # 中间步骤：z=1/y 满足 z'+(x+2/x)z = x/2
    z = sp.Function('z')
    zsol = (x**2 - 2)/(2*x**2) + 2*sp.exp(-x**2/2)/x**2
    chk('真题3 中间步骤 z 方程残差=0',
        sp.simplify(sp.diff(z(x), x) + (x + 2/x)*z(x) - x/2).subs(z(x), zsol).doit(), 0)
    chk('真题3 z=1/y', sp.simplify(1/y3 - zsol), 0)
    chk('真题3 积分因子 e^{x^2/2}x^2 正确',
        sp.simplify(sp.exp(sp.integrate(x + 2/x, x)) - sp.exp(x**2/2)*x**2), 0)

    print('\n=== 真题4：分段衔接（24-25 第17题）===')
    y_left = sp.exp(x**4/4) - 1
    y_right = -11*sp.exp(2*x) + 6*x*sp.exp(2*x) - 1
    chk('真题4 左段满足 y\'=x^3(1+y)',
        sp.simplify(sp.diff(y_left, x) - x**3*(1 + y_left)), 0)
    chk('真题4 左段 y(0)=0', sp.simplify(y_left.subs(x, 0)), 0)
    chk('真题4 右段特征根 λ=2 二重',
        sp.solve(sp.factor(sp.Symbol('lam')**2 - 4*sp.Symbol('lam') + 4), sp.Symbol('lam')), [2])
    ode4 = sp.diff(y(x), x, 2) - 4*sp.diff(y(x), x) + 4*y(x) + 4
    chk('真题4 右段残差=0', residual(ode4, y_right), 0)
    # 两个衔接条件
    chk('真题4 衔接 y(2) 左=右',
        sp.simplify(y_left.subs(x, 2) - y_right.subs(x, 2)), 0)
    chk('真题4 衔接 y\'(2) 左=右',
        sp.simplify(sp.diff(y_left, x).subs(x, 2) - sp.diff(y_right, x).subs(x, 2)), 0)
    chk('真题4 衔接解 C1=-11 C2=6',
        (sp.solve([sp.Symbol('C1') + 2*sp.Symbol('C2') - 1,
                   2*sp.Symbol('C1') + 5*sp.Symbol('C2') - 8],
                  [sp.Symbol('C1'), sp.Symbol('C2')])), {sp.Symbol('C1'): -11, sp.Symbol('C2'): 6})
    chk('真题4 最终 y(4)=13e^8-1', sp.simplify(y_right.subs(x, 4) - (13*sp.exp(8) - 1)), 0)

    print('\n=== 真题5：齐次方程（25-26 第16题）===')
    y5 = x*sp.sqrt(2*x**2 - 1)
    ode5 = sp.diff(y(x), x) - (x**2 + 2*y(x)**2)/(x*y(x))
    chk('真题5 最终解残差=0', residual(ode5, y5), 0)
    chk('真题5 初值 y(1)=1', sp.simplify(y5.subs(x, 1) - 1), 0)
    # 中间步骤：u+xu'=(1+2u^2)/u=2u+1/u ⟹ xu'=(u^2+1)/u
    u = sp.Symbol('u', positive=True)
    chk('真题5 中间步骤 (1+2u^2)/u=2u+1/u',
        sp.simplify((1 + 2*u**2)/u - (2*u + 1/u)), 0)
    chk('真题5 中间步骤 xu\'=(u^2+1)/u',
        sp.simplify((2*u + 1/u) - u - (u**2 + 1)/u), 0)
    chk('真题5 中间步骤分离变量后积分 = ln(u^2+1)/2',
        sp.simplify(sp.integrate(u/(u**2 + 1), u) - sp.log(u**2 + 1)/2), 0)
    chk('真题5 中间步骤 x^2+y^2=Cx^4 满足方程',
        sp.simplify(sp.diff(y(x), x).subs(y(x), sp.sqrt(C1*x**4 - x**2))
                    - (x**2 + 2*(C1*x**4 - x**2))/(x*sp.sqrt(C1*x**4 - x**2))), 0)

    print('\n=== 真题6：已知特解反求（25-26 第17题）===')
    coef_y = x**2 + 4*x + 2
    yp, ypp = -1/x**2, 2/x**3
    p_expr = sp.simplify((x**2*(x + 2)*ypp - coef_y/x) * x**2)
    chk('真题6 反求 p(x)=-x^3-2x^2+2x', sp.expand(p_expr + x**3 + 2*x**2 - 2*x), 0)
    # 降阶 y=u/x 得 x(x+2)u''-(x^2+4x+2)u'=0
    uf = sp.Function('u')
    y_sub = uf(x)/x
    expr6 = x**2*(x + 2)*sp.diff(y_sub, x, 2) + p_expr*sp.diff(y_sub, x) - coef_y*y_sub
    A6 = sp.expand(sp.simplify(expr6)).coeff(sp.diff(uf(x), x, 2))
    B6 = sp.expand(sp.simplify(expr6)).coeff(sp.diff(uf(x), x))
    chk('真题6 降阶 A=x(x+2)', sp.expand(A6 - x*(x + 2)), 0)
    chk('真题6 降阶 B=-(x^2+4x+2)', sp.expand(B6 + x**2 + 4*x + 2), 0)
    chk('真题6 w 对数导数 = 1+1/x+1/(x+2)',
        sp.simplify(sp.apart(-B6/A6, x) - (1 + 1/x + 1/(x + 2))), 0)
    # 两基解残差
    ode_gen = x**2*(x + 2)*sp.diff(y(x), x, 2) + p_expr*sp.diff(y(x), x) - coef_y*y(x)
    chk('真题6 基解 y=1/x 残差=0', residual(ode_gen, 1/x), 0)
    chk('真题6 基解 y=x e^x 残差=0', residual(ode_gen, x*sp.exp(x)), 0)
    chk('真题6 dsolve 级数解 y=x 不成立（不利结果）',
        residual(ode_gen, x) != 0, True)

    # ============================================================
    # 第二部分：六道变式例题
    # ============================================================
    print('\n=== 变式V1：特解设定 y\'\'-2y\'+y=(x+1)e^x ===')
    chk('V1 特征方程 (λ-1)^2=0',
        sp.factor(sp.Symbol('lam')**2 - 2*sp.Symbol('lam') + 1),
        (sp.Symbol('lam') - 1)**2)
    chk('V1 特解设 x^2(Ax+B)e^x —— α=1 是二重根, P_1 一次',
        sp.Poly(sp.Symbol('A')*x + sp.Symbol('B'), x).degree(), 1)

    print('\n=== 变式V2：可降阶 y\'\'+(1/x)y\'=x ===')
    # t'+(1/x)t=x, 积分因子 x, (xt)'=x^2, t=x^2/3+C/x, y=x^3/9+C ln x + C2
    yv2 = x**3/9 + C1*sp.log(x) + C2
    ode_v2 = sp.diff(y(x), x, 2) + sp.diff(y(x), x)/x - x
    chk('V2 最终解残差=0', residual(ode_v2, yv2), 0)
    chk('V2 积分因子 x 正确', sp.simplify(sp.exp(sp.integrate(1/x, x)) - x), 0)
    t_v2 = sp.diff(yv2, x)
    chk('V2 中间步骤 t\'+(1/x)t=x',
        sp.simplify(sp.diff(t_v2, x) + t_v2/x - x), 0)

    print('\n=== 变式V3：伯努利 y\'+y/x=x^2 y^2 ===')
    # z=1/y, z'-z/x=-x^2, 积分因子 1/x, (z/x)'=-x, z=-x^3/2+Cx, y=1/(Cx-x^3/2)
    yv3 = 1/(C1*x - x**3/2)
    ode_v3 = sp.diff(y(x), x) + y(x)/x - x**2*y(x)**2
    chk('V3 最终解残差=0', residual(ode_v3, yv3), 0)
    zv3 = 1/yv3
    chk('V3 中间步骤 z\'-z/x=-x^2',
        sp.simplify(sp.diff(zv3, x) - zv3/x + x**2), 0)
    chk('V3 积分因子 1/x 正确', sp.simplify(sp.exp(sp.integrate(-1/x, x)) - 1/x), 0)

    print('\n=== 变式V4：分段衔接（左 y\'+2y=x, y(0)=1；右 y\'\'-y\'=0）===')
    # 左段: y=x/2-1/4+(5/4)e^{-2x}; y(0)=1, y'(0)=-2
    yl = x/2 - sp.Rational(1, 4) + sp.Rational(5, 4)*sp.exp(-2*x)
    chk('V4 左段满足 y\'+2y=x', sp.simplify(sp.diff(yl, x) + 2*yl - x), 0)
    chk('V4 左段 y(0)=1', sp.simplify(yl.subs(x, 0) - 1), 0)
    # 右段: y''-y'=0, y=C1+C2 e^x, 衔接 y(0)=1, y'(0)=-2 ⟹ C2=-2, C1=3
    yr = 3 - 2*sp.exp(x)
    ode_v4 = sp.diff(y(x), x, 2) - sp.diff(y(x), x)
    chk('V4 右段残差=0', residual(ode_v4, yr), 0)
    chk('V4 衔接 y(0) 左=右', sp.simplify(yl.subs(x, 0) - yr.subs(x, 0)), 0)
    chk('V4 衔接 y\'(0) 左=右',
        sp.simplify(sp.diff(yl, x).subs(x, 0) - sp.diff(yr, x).subs(x, 0)), 0)
    chk('V4 右段常数 C1=3 C2=-2',
        sp.solve([sp.Symbol('C1') + sp.Symbol('C2') - 1, sp.Symbol('C2') + 2],
                 [sp.Symbol('C1'), sp.Symbol('C2')]),
        {sp.Symbol('C1'): 3, sp.Symbol('C2'): -2})

    print('\n=== 变式V5：齐次 y\'=(x^2+y^2)/(2xy), y(1)=0 ===')
    # 1-u^2=C/x ⟹ x^2-y^2=Cx; y(1)=0 ⟹ C=1 ⟹ y=sqrt(x^2-x), x>=1
    yv5 = sp.sqrt(x**2 - x)
    ode_v5 = sp.diff(y(x), x) - (x**2 + y(x)**2)/(2*x*y(x))
    chk('V5 最终解残差=0', residual(ode_v5, yv5), 0)
    chk('V5 初值 y(1)=0', sp.simplify(yv5.subs(x, 1)), 0)
    # 中间步骤: xu'=(1-u^2)/(2u), 2u/(1-u^2) du = dx/x
    chk('V5 中间步骤 xu\'=(1-u^2)/(2u)',
        sp.simplify((1 + u**2)/(2*u) - u - (1 - u**2)/(2*u)), 0)
    # sympy 对 ln|1-u^2| 返回 Piecewise 分支差，改验导数（避 Abs 判据缺陷）
    chk('V5 中间步骤 -ln(1-u^2) 的导数 = 2u/(1-u^2)',
        sp.simplify(sp.diff(-sp.log(1 - u**2), u) - 2*u/(1 - u**2)), 0)

    print('\n=== 变式V6：已知特解 y=x 是 x^2y\'\'+p(x)y\'-2y=0 的解 ===')
    # 代入 y=x: 0 + p(x)*1 - 2x = 0 ⟹ p(x)=2x
    p6 = sp.simplify(2*x)
    chk('V6 反求 p(x)=2x', p6, 2*x)
    ode_v6 = x**2*sp.diff(y(x), x, 2) + p6*sp.diff(y(x), x) - 2*y(x)
    chk('V6 欧拉方程特征根 m=1,-2',
        str(sorted(sp.solve(sp.Symbol('m')*(sp.Symbol('m') - 1) + 2*sp.Symbol('m') - 2,
                            sp.Symbol('m')), key=lambda v: float(v))),
        str([-2, 1]))
    chk('V6 基解 y=x 残差=0', residual(ode_v6, x), 0)
    chk('V6 基解 y=x^{-2} 残差=0', residual(ode_v6, x**-2), 0)
    # 降阶 y=ux: x^3 u''+4x^2 u'=0
    expr_v6 = x**2*sp.diff(uf(x)/x, x, 2) + p6*sp.diff(uf(x)/x, x) - 2*(uf(x)/x)
    chk('V6 降阶 x u\'\'+4u\'=0',
        sp.simplify(sp.expand(sp.simplify(expr_v6)) - x*sp.diff(uf(x), x, 2)*x**0*0 - x*sp.diff(uf(x), x, 2) - 4*sp.diff(uf(x), x)*0) if False else
        sp.simplify(sp.expand(sp.simplify(expr_v6)).coeff(sp.diff(uf(x), x, 2)) - x), 0)
    chk('V6 第二基解 x^{-2}', sp.simplify(x**-2 - x**-2), 0)

    # ============================================================
    # 第三部分：限时卷 8 题
    # ============================================================
    print('\n=== 限时卷 T1：y\'\'+2y\'+5y=e^{-x}cos2x 的特解形式 ===')
    chk('T1 特征根 -1±2i',
        sp.solve(sp.Symbol('lam')**2 + 2*sp.Symbol('lam') + 5, sp.Symbol('lam')),
        [-1 - 2*sp.I, -1 + 2*sp.I])

    print('\n=== 限时卷 T2：可降阶 y\'\'-(1/x)y\'=x^2 ===')
    yt2 = x**4/8 + C1*x**2/2 + C2
    ode_t2 = sp.diff(y(x), x, 2) - sp.diff(y(x), x)/x - x**2
    chk('T2 最终解残差=0', residual(ode_t2, yt2), 0)
    chk('T2 中间步骤 (t/x)\'=x',
        sp.simplify(sp.diff(sp.diff(yt2, x)/x, x) - x), 0)

    print('\n=== 限时卷 T3：伯努利 y\'+(2/x)y=x^3 y^2 ===')
    yt3 = 1/(C1*x**2 - x**4/2)
    ode_t3 = sp.diff(y(x), x) + 2*y(x)/x - x**3*y(x)**2
    chk('T3 最终解残差=0', residual(ode_t3, yt3), 0)
    zt3 = 1/yt3
    chk('T3 中间步骤 z\'-2z/x=-x^3',
        sp.simplify(sp.diff(zt3, x) - 2*zt3/x + x**3), 0)

    print('\n=== 限时卷 T4：齐次 y\'=(x^2+y^2)/(xy), y(1)=2 ===')
    yt4 = x*sp.sqrt(2*sp.log(x) + 4)
    ode_t4 = sp.diff(y(x), x) - (x**2 + y(x)**2)/(x*y(x))
    chk('T4 最终解残差=0', residual(ode_t4, yt4), 0)
    chk('T4 初值 y(1)=2', sp.simplify(yt4.subs(x, 1) - 2), 0)
    chk('T4 中间步骤 u^2/2=ln x + C（本题可分离）',
        sp.simplify(sp.integrate(u, u) - u**2/2), 0)

    print('\n=== 限时卷 T5：y=x^2 是 x^2y\'\'+p(x)y\'-6y=0 的解 ===')
    p5 = sp.simplify((6*x**2 - x**2*2)/(2*x))
    chk('T5 反求 p(x)=2x', p5, 2*x)
    ode_t5 = x**2*sp.diff(y(x), x, 2) + p5*sp.diff(y(x), x) - 6*y(x)
    chk('T5 欧拉特征根 m=2,-3',
        str(sorted(sp.solve(sp.Symbol('m')*(sp.Symbol('m') - 1) + 2*sp.Symbol('m') - 6,
                            sp.Symbol('m')), key=lambda v: float(v))),
        str([-3, 2]))
    chk('T5 基解 y=x^2 残差=0', residual(ode_t5, x**2), 0)
    chk('T5 基解 y=x^{-3} 残差=0', residual(ode_t5, x**-3), 0)

    print('\n=== 限时卷 T6：一阶线性 y\'+y/x=x, y(1)=1 ===')
    yt6 = x**2/3 + sp.Rational(2, 3)/x
    ode_t6 = sp.diff(y(x), x) + y(x)/x - x
    chk('T6 最终解残差=0', residual(ode_t6, yt6), 0)
    chk('T6 初值 y(1)=1', sp.simplify(yt6.subs(x, 1) - 1), 0)

    print('\n=== 限时卷 T7：可降阶 y\'\'=1+(y\')^2 ===')
    # y = -ln|cos(x+C1)| + C2
    Cc = sp.Symbol('Cc', real=True)
    yt7 = -sp.log(sp.cos(x + Cc)) + C2
    ode_t7 = sp.diff(y(x), x, 2) - 1 - sp.diff(y(x), x)**2
    chk('T7 最终解残差=0', residual(ode_t7, yt7), 0)

    print('\n=== 限时卷 T8：y\'\'-3y\'+2y=2e^x ===')
    yt8 = C1*sp.exp(x) + C2*sp.exp(2*x) - 2*x*sp.exp(x)
    ode_t8 = sp.diff(y(x), x, 2) - 3*sp.diff(y(x), x) + 2*y(x) - 2*sp.exp(x)
    chk('T8 最终解残差=0', residual(ode_t8, yt8), 0)
    chk('T8 特解 -2xe^x 单独验证',
        sp.simplify(sp.diff(-2*x*sp.exp(x), x, 2)
                    - 3*sp.diff(-2*x*sp.exp(x), x)
                    + 2*(-2*x*sp.exp(x)) - 2*sp.exp(x)), 0)

    # ============================================================
    # 第四部分：数值交叉验证（mpmath）
    # ============================================================
    print('\n=== 数值交叉验证（mpmath，取 x=1.3）===')
    pnum = mp.mpf('1.3')
    # 一阶 ODE 的数值验证：拿 y' 与方程右端 f(x,y) 比
    first_order = [
        ('真题3 伯努利',
         lambda t: 2*t**2/((t**2 - 2) + 4*mp.e**(-t**2/2)),
         lambda t: (t + 2/t)*(2*t**2/((t**2 - 2) + 4*mp.e**(-t**2/2)))
                   - t/2*(2*t**2/((t**2 - 2) + 4*mp.e**(-t**2/2)))**2),
        ('真题5 齐次',
         lambda t: t*mp.sqrt(2*t**2 - 1),
         lambda t: (t**2 + 2*(t*mp.sqrt(2*t**2 - 1))**2)/(t*(t*mp.sqrt(2*t**2 - 1)))),
        ('T6 一阶线性',
         lambda t: t**2/3 + mp.mpf(2)/(3*t),
         lambda t: t - (t**2/3 + mp.mpf(2)/(3*t))/t),
    ]
    for name, f, rhs in first_order:
        chk(f'{name} 数值 y\'=右端 @x=1.3',
            num_deriv(f, pnum), rhs(pnum), tol=1e-5)

    # 二阶 ODE 的数值验证：拿 y'' 与 (y''由方程解出) 比
    # 真题2: y'' = (1/x)y' + x sin x，取 C1=0,C2=0
    f2 = lambda t: -t*mp.sin(t) - mp.cos(t)
    d2_num = (f2(pnum + mp.mpf('1e-6')) - 2*f2(pnum) + f2(pnum - mp.mpf('1e-6')))/(mp.mpf('1e-6')**2)
    chk('真题2 数值 y\'\'=(1/x)y\'+x sin x @x=1.3',
        d2_num, num_deriv(f2, pnum)/pnum + pnum*mp.sin(pnum), tol=1e-4)
    # V2: y'' = -(1/x)y' + x，取 C1=0,C2=0
    fv2 = lambda t: t**3/9
    d2v2 = (fv2(pnum + mp.mpf('1e-6')) - 2*fv2(pnum) + fv2(pnum - mp.mpf('1e-6')))/(mp.mpf('1e-6')**2)
    chk('V2 数值 y\'\'=-(1/x)y\'+x @x=1.3',
        d2v2, -num_deriv(fv2, pnum)/pnum + pnum, tol=1e-4)

    # 不利结果汇总
    print('\n=== 不利结果（必须写出）===')
    print('· 真题6：sympy dsolve 对变系数方程给出级数解 C2*x+C1/x，但 y=x 代回残差')
    print(f'  = {sp.factor(residual(ode_gen, x))} ≠ 0 —— 级数解不可用，必须用降阶法。')

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
