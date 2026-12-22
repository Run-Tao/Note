# -*- coding: utf-8 -*-
"""微分方程专题讲义（重构版 2026-12-20）全量验算脚本。

验证内容：
  0. 考情统计与限时卷分值（脚本重算，禁止手填）
  1. 原理推导（积分因子、伯努利、特征重根降阶、共振消零、变系数降阶消 u 项）
  2. 第 2–5 节全部 15 道例题（5 道热身 + 10 项/9 道真题）的每一步中间推导 + 最终残差 + 初值
  3. 第 6–7 节限时卷 8 题的每一步中间推导 + 最终残差 + 初值
  4. mpmath 独立高精度数值交叉验证
  5. 不利结果核验（25-26 Q17 dsolve 级数解不成立、共振漏乘 x 无解、漏 cos 项无解）

用法：D:/anaconda3/python.exe _verify_ode_refactor.py
"""
from __future__ import annotations

import os
import sys

import mpmath as mp
import sympy as sp

SKILL_SCRIPTS = r'C:\Users\Taoli\.gemini\config\skills\exam-prep\scripts'
if SKILL_SCRIPTS not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS)
from verify_answers import chk, summary  # noqa: E402

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, ValueError):
    pass

x = sp.symbols('x', positive=True)
xr = sp.symbols('xr', real=True)
C, C1, C2 = sp.symbols('C C1 C2')
y = sp.Function('y')
u_fn = sp.Function('u')

mp.mp.dps = 30


def residual(ode_expr, y_sol, var=x):
    return sp.simplify(ode_expr.subs(y(var), y_sol).doit())


def num_deriv(f, pt, h=mp.mpf('1e-7')):
    return (f(pt + h) - f(pt - h)) / (2 * h)


def num_deriv2(f, pt, h=mp.mpf('1e-6')):
    return (f(pt + h) - 2 * f(pt) + f(pt - h)) / (h * h)


def main() -> int:
    # ============================================================
    # 0. 考情统计与卷面分值（脚本重算，禁止手填）
    # ============================================================
    print('=== 0. 考情统计与限时卷分值校验 ===')
    exam_scores = {
        '2023-24': [('Q5', 3), ('Q10', 3), ('Q17', 10)],
        '2024-25': [('Q4', 3), ('Q16', 8), ('Q17', 10)],
        '2025-26': [('Q4', 3), ('Q8', 3), ('Q16', 8), ('Q17', 10)],
    }
    totals = {yr: sum(s for _, s in items) for yr, items in exam_scores.items()}
    counts = {yr: len(items) for yr, items in exam_scores.items()}
    chk('2023-24 微分方程总分 = 16', totals['2023-24'], 16)
    chk('2024-25 微分方程总分 = 21', totals['2024-25'], 21)
    chk('2025-26 微分方程总分 = 24', totals['2025-26'], 24)
    chk('近三年微分方程总题数 = 10', sum(counts.values()), 10)
    chk('近三年微分方程总分 = 61', sum(totals.values()), 61)

    timed_scores = [2, 2, 3, 3, 2, 2, 3, 3]
    chk('限时卷题数 = 8', len(timed_scores), 8)
    chk('限时卷满分 = 20', sum(timed_scores), 20)
    chk('验收线 16/20 = 80%', sp.Rational(16, 20), sp.Rational(4, 5))

    # ============================================================
    # 1. 核心原理推导自检
    # ============================================================
    print('\n=== 1. 核心原理推导自检 ===')
    # 1a. 二阶常系数重根降阶: y = u(x) e^{lam x} 代入 y'' - 2 lam y' + lam^2 y = 0
    lam = sp.Symbol('lam')
    y_rep = u_fn(x) * sp.exp(lam * x)
    rep_lhs = sp.simplify(sp.diff(y_rep, x, 2) - 2 * lam * sp.diff(y_rep, x) + lam**2 * y_rep)
    chk('重根降阶 y=u e^{λx} 化为 u\'\' e^{λx}', sp.simplify(rep_lhs - sp.diff(u_fn(x), x, 2) * sp.exp(lam * x)), 0)

    # 1b. 变系数一般降阶: 若 y1 满足 a y1'' + p y1' + q y1 = 0, 令 y = u y1 后 u 系数恒为 0
    a_f, p_f, q_f, y1_f = sp.Function('a'), sp.Function('p'), sp.Function('q'), sp.Function('y1')
    y_red = u_fn(x) * y1_f(x)
    red_lhs = sp.expand(a_f(x) * sp.diff(y_red, x, 2) + p_f(x) * sp.diff(y_red, x) + q_f(x) * y_red)
    u_coeff = sp.simplify(red_lhs.coeff(u_fn(x)))
    y1_ode = a_f(x) * sp.diff(y1_f(x), x, 2) + p_f(x) * sp.diff(y1_f(x), x) + q_f(x) * y1_f(x)
    chk('变系数降阶 y=u y1 后 u 的系数恰为原方程左端 L[y1]', sp.simplify(u_coeff - y1_ode), 0)

    # ============================================================
    # 2. 第 2 节：一阶微分方程（6 道例题）
    # ============================================================
    print('\n=== 例 2.1（热身·可分离变量）：y\'=2xy, y(0)=3 ===')
    ode_21 = sp.diff(y(xr), xr) - 2 * xr * y(xr)
    y21_gen = C * sp.exp(xr**2)
    y21_sol = 3 * sp.exp(xr**2)
    chk('例2.1 通解残差=0', residual(ode_21, y21_gen, xr), 0)
    chk('例2.1 零解 y=0 残差=0', residual(ode_21, 0, xr), 0)
    chk('例2.1 初值 y(0)=3', sp.simplify(y21_sol.subs(xr, 0) - 3), 0)
    # 绝对值分段导数验证（避 sympy log(Abs) 陷阱）
    yp_pos = sp.Symbol('yp_pos', positive=True)
    yp_neg = sp.Symbol('yp_neg', negative=True)
    chk('例2.1 分段导数 y>0: d/dy ln(y) = 1/y', sp.simplify(sp.diff(sp.log(yp_pos), yp_pos) - 1 / yp_pos), 0)
    chk('例2.1 分段导数 y<0: d/dy ln(-y) = 1/y', sp.simplify(sp.diff(sp.log(-yp_neg), yp_neg) - 1 / yp_neg), 0)

    print('\n=== 例 2.2（热身·一阶齐次）：y\'=(x+y)/x ===')
    ode_22 = sp.diff(y(x), x) - (x + y(x)) / x
    y22 = x * (sp.log(x) + C)
    chk('例2.2 通解残差=0', residual(ode_22, y22), 0)
    # 中间步：u + x u' = 1 + u => x u' = 1
    u = sp.Symbol('u', positive=True)
    chk('例2.2 中间步 (1+u)-u = 1', sp.simplify((1 + u) - u - 1), 0)

    print('\n=== 例 2.3（真题·25-26 Q16，8分·一阶齐次）：y\'=(x^2+2y^2)/(xy), y(1)=1 ===')
    ode_23 = sp.diff(y(x), x) - (x**2 + 2 * y(x)**2) / (x * y(x))
    y23 = x * sp.sqrt(2 * x**2 - 1)
    chk('例2.3 最终解残差=0', residual(ode_23, y23), 0)
    chk('例2.3 初值 y(1)=1', sp.simplify(y23.subs(x, 1) - 1), 0)
    chk('例2.3 中间步 (1+2u^2)/u = 2u+1/u', sp.simplify((1 + 2 * u**2) / u - (2 * u + 1 / u)), 0)
    chk('例2.3 中间步 x u\' = (u^2+1)/u', sp.simplify((2 * u + 1 / u) - u - (u**2 + 1) / u), 0)
    chk('例2.3 中间步 ∫u/(u^2+1)du = ln(u^2+1)/2',
        sp.simplify(sp.integrate(u / (u**2 + 1), u) - sp.log(u**2 + 1) / 2), 0)
    chk('例2.3 通解 x^2+y^2=Cx^4 残差=0',
        residual(ode_23, sp.sqrt(C1 * x**4 - x**2)), 0)

    print('\n=== 例 2.4（热身·一阶线性）：y\'+(2/x)y=x ===')
    ode_24 = sp.diff(y(x), x) + (2 / x) * y(x) - x
    mu_24 = sp.exp(sp.integrate(2 / x, x))
    y24 = x**2 / 4 + C / x**2
    chk('例2.4 积分因子 μ=x^2', sp.simplify(mu_24 - x**2), 0)
    chk('例2.4 左边凑导数 (x^2 y)\'=x^3', sp.simplify(sp.diff(x**2 * y24, x) - x**3), 0)
    chk('例2.4 通解残差=0', residual(ode_24, y24), 0)
    # 对比课本公式
    y24_formula = sp.exp(-sp.integrate(2 / x, x)) * (sp.integrate(x * sp.exp(sp.integrate(2 / x, x)), x) + C)
    chk('例2.4 与课本公式完全等价', sp.simplify(y24 - y24_formula), 0)

    print('\n=== 例 2.5（真题·25-26 Q8，3分·一阶线性）：y\'+y tan x = cos x ===')
    ode_25 = sp.diff(y(x), x) + y(x) * sp.tan(x) - sp.cos(x)
    # 在 (-pi/2, pi/2) 上 cos x > 0, ∫tan x dx = -ln(cos x), μ = 1/cos x
    chk('例2.5 d/dx(-ln(cos x)) = tan x', sp.simplify(sp.diff(-sp.log(sp.cos(x)), x) - sp.tan(x)), 0)
    mu_25 = 1 / sp.cos(x)
    y25 = (x + C) * sp.cos(x)
    chk('例2.5 (μ y)\' = 1', sp.simplify(sp.diff(mu_25 * y25, x) - 1), 0)
    chk('例2.5 通解残差=0', residual(ode_25, y25), 0)

    print('\n=== 例 2.6（真题·23-24 Q17，10分·伯努利）：y\'-(x+2/x)y+(x/2)y^2=0, y(√2)=e ===')
    ode_26 = sp.diff(y(x), x) - (x + 2 / x) * y(x) + (x / 2) * y(x)**2
    y26 = 2 * x**2 / ((x**2 - 2) + 4 * sp.exp(-x**2 / 2))
    z26 = (x**2 - 2) / (2 * x**2) + 2 * sp.exp(-x**2 / 2) / x**2
    mu_26 = x**2 * sp.exp(x**2 / 2)
    chk('例2.6 积分因子 μ=x^2 e^{x^2/2}',
        sp.simplify(sp.exp(sp.integrate(x + 2 / x, x)) - mu_26), 0)
    chk('例2.6 变换后 z 方程残差=0',
        sp.simplify(sp.diff(z26, x) + (x + 2 / x) * z26 - x / 2), 0)
    chk('例2.6 右端积分 ∫(x^3/2)e^{x^2/2}dx = (x^2/2 - 1)e^{x^2/2}',
        sp.simplify(sp.diff((x**2 / 2 - 1) * sp.exp(x**2 / 2), x) - (x**3 / 2) * sp.exp(x**2 / 2)), 0)
    chk('例2.6 z=1/y', sp.simplify(1 / y26 - z26), 0)
    chk('例2.6 最终解残差=0', residual(ode_26, y26), 0)
    chk('例2.6 初值 y(√2)=e', sp.simplify(y26.subs(x, sp.sqrt(2)) - sp.E), 0)

    # ============================================================
    # 3. 第 3 节：二阶可降阶（2 道例题）
    # ============================================================
    print('\n=== 例 3.1（热身·缺 y 可降阶）：y\'\'=1+(y\')^2 ===')
    ode_31 = sp.diff(y(xr), xr, 2) - 1 - sp.diff(y(xr), xr)**2
    Cc = sp.Symbol('Cc', real=True)
    # 分区间避 Abs 陷阱：cos > 0 分支写 -ln(cos), cos < 0 分支写 -ln(-cos)
    y31_pos = -sp.log(sp.cos(xr + Cc)) + C2
    y31_neg = -sp.log(-sp.cos(xr + Cc)) + C2
    chk('例3.1 cos>0 分支残差=0', residual(ode_31, y31_pos, xr), 0)
    chk('例3.1 cos<0 分支残差=0', residual(ode_31, y31_neg, xr), 0)
    # 数值断言 Abs 写法在两支点均相等
    chk('例3.1 Abs 与正分支数值一致 @x=0.3,C1=0',
        -mp.log(abs(mp.cos(mp.mpf('0.3')))), -mp.log(mp.cos(mp.mpf('0.3'))), tol=1e-15)
    chk('例3.1 Abs 与负分支数值一致 @x=2.2,C1=0',
        -mp.log(abs(mp.cos(mp.mpf('2.2')))), -mp.log(-mp.cos(mp.mpf('2.2'))), tol=1e-15)

    print('\n=== 例 3.2（真题·24-25 Q16，8分·缺 y 可降阶）：y\'\'-(1/x)y\'-x sin x=0 ===')
    ode_32 = sp.diff(y(x), x, 2) - sp.diff(y(x), x) / x - x * sp.sin(x)
    y32 = -x * sp.sin(x) - sp.cos(x) + C1 * x**2 + C2
    t32 = sp.diff(y32, x)
    chk('例3.2 积分因子 1/x', sp.simplify(sp.exp(sp.integrate(-1 / x, x)) - 1 / x), 0)
    chk('例3.2 中间步 (t/x)\' = sin x', sp.simplify(sp.diff(t32 / x, x) - sp.sin(x)), 0)
    chk('例3.2 分部积分 ∫(-x cos x)dx = -x sin x - cos x',
        sp.simplify(sp.diff(-x * sp.sin(x) - sp.cos(x), x) - (-x * sp.cos(x))), 0)
    chk('例3.2 最终解残差=0', residual(ode_32, y32), 0)

    # ============================================================
    # 4. 第 4 节：二阶常系数线性方程（5 道例题）
    # ============================================================
    print('\n=== 例 4.1（真题·23-24 Q10，3分·重根初值+反常积分）===')
    ode_41 = sp.diff(y(x), x, 2) + 4 * sp.diff(y(x), x) + 4 * y(x)
    chk('例4.1 特征方程 (λ+2)^2=0', sp.factor(lam**2 + 4 * lam + 4), (lam + 2)**2)
    y41 = x * sp.exp(-2 * x)
    chk('例4.1 解残差=0', residual(ode_41, y41), 0)
    chk('例4.1 初值 y(0)=0', sp.simplify(y41.subs(x, 0)), 0)
    chk('例4.1 初值 y\'(0)=1', sp.simplify(sp.diff(y41, x).subs(x, 0) - 1), 0)
    I41 = sp.integrate(y41 / x, (x, 0, sp.oo))
    chk('例4.1 反常积分 ∫_0^∞ (y/x)dx = 1/2', I41, sp.Rational(1, 2))

    print('\n=== 例 4.2（热身·非齐次完整求解）：y\'\'-3y\'+2y=2e^x ===')
    ode_42 = sp.diff(y(x), x, 2) - 3 * sp.diff(y(x), x) + 2 * y(x) - 2 * sp.exp(x)
    chk('例4.2 特征根 λ=1,2', sorted(sp.solve(lam**2 - 3 * lam + 2, lam)), [1, 2])
    A, B, D, E = sp.symbols('A B D E')
    # 演示共振不乘 x 会被左边吃成 0
    chk('例4.2 不乘 x 设 A e^x 代入左边恒为 0',
        sp.simplify(sp.diff(A * sp.exp(x), x, 2) - 3 * sp.diff(A * sp.exp(x), x) + 2 * A * sp.exp(x)), 0)
    y42_p = -2 * x * sp.exp(x)
    y42_gen = C1 * sp.exp(x) + C2 * sp.exp(2 * x) + y42_p
    chk('例4.2 特解 -2xe^x 残差=0', residual(ode_42, y42_p), 0)
    chk('例4.2 通解残差=0', residual(ode_42, y42_gen), 0)

    print('\n=== 例 4.3（真题·24-25 Q4，3分·特解设定叠加）：y\'\'-2y\'+2y=e^x(1+cos x) ===')
    ode_43 = sp.diff(y(x), x, 2) - 2 * sp.diff(y(x), x) + 2 * y(x) - sp.exp(x) * (1 + sp.cos(x))
    chk('例4.3 特征根 1±i', sp.solve(lam**2 - 2 * lam + 2, lam), [1 - sp.I, 1 + sp.I])
    # 验证选项 B 形式可解出精确特解
    y43_try = A * sp.exp(x) + x * sp.exp(x) * (B * sp.cos(x) + C * sp.sin(x))
    res_43 = sp.expand(sp.simplify(residual(ode_43, y43_try) / sp.exp(x)))
    # 提取常数、cos x、sin x 系数解出 A,B,C
    sol_43 = sp.solve([
        res_43.subs({sp.cos(x): 0, sp.sin(x): 0}),
        res_43.coeff(sp.cos(x)),
        res_43.coeff(sp.sin(x)),
    ], [A, B, C])
    chk('例4.3 选项 B 精确系数 A=1,B=0,C=1/2', sol_43, {A: 1, B: 0, C: sp.Rational(1, 2)})
    chk('例4.3 精确特解残差=0', residual(ode_43, y43_try.subs(sol_43)), 0)
    # 选项 A 不乘 x 对 cos x 项被齐次吃掉（不利结果验证）
    y43_A = A * sp.exp(x) + sp.exp(x) * (B * sp.cos(x) + C * sp.sin(x))
    res_43A = sp.simplify(residual(ode_43, y43_A) / sp.exp(x))
    chk('例4.3 选项 A 无法消去 cos x（残差含 -cos x 与 B,C 无关）',
        sp.simplify(res_43A - (A - 1 - sp.cos(x))), 0)

    print('\n=== 例 4.4（真题·25-26 Q4，3分·特解设定叠加）：y\'\'+y=x^2+1+sin x ===')
    ode_44 = sp.diff(y(x), x, 2) + y(x) - (x**2 + 1 + sp.sin(x))
    chk('例4.4 特征根 ±i', sp.solve(lam**2 + 1, lam), [-sp.I, sp.I])
    y44_D = A * x**2 + B * x + C + x * (D * sp.sin(x) + E * sp.cos(x))
    res_44 = sp.expand(residual(ode_44, y44_D))
    sol_44 = sp.solve([
        res_44.coeff(x, 2),
        res_44.subs({sp.sin(x): 0, sp.cos(x): 0}).coeff(x, 1),
        res_44.subs({x: 0, sp.sin(x): 0, sp.cos(x): 0}),
        res_44.coeff(sp.sin(x)),
        res_44.coeff(sp.cos(x)),
    ], [A, B, C, D, E])
    chk('例4.4 选项 D 精确系数 A=1,B=0,C=-1,D=0,E=-1/2',
        sol_44, {A: 1, B: 0, C: -1, D: 0, E: -sp.Rational(1, 2)})
    chk('例4.4 精确特解残差=0', residual(ode_44, y44_D.subs(sol_44)), 0)
    # 揭示选项 B 陷阱：只设 Dx sin x 产生 2D cos x，完全造不出 sin x！
    y44_B_trig = D * x * sp.sin(x)
    chk('例4.4 选项 B 漏 cos 项：(Dx sin x)\'\' + Dx sin x = 2D cos x（造不出 sin x）',
        sp.simplify(sp.diff(y44_B_trig, x, 2) + y44_B_trig - 2 * D * sp.cos(x)), 0)

    print('\n=== 例 4.5（真题·23-24 Q5，3分·解的有界性）：y\'\'+2ay\'+y=x^3 e^{λx} sin x ===')
    a_s = sp.Symbol('a', real=True)
    # 检查 5 个典型 a 值的特征根实部最大值
    def max_real_part(a_val):
        roots = sp.solve(lam**2 + 2 * a_val * lam + 1, lam)
        return max(float(sp.re(r).evalf()) for r in roots)

    chk('例4.5 a=-1 存在正实部根（无界）', max_real_part(-1) > 0, True)
    chk('例4.5 a=0 根实部=0 且为单根 ±i（有界）', max_real_part(0), 0.0, tol=1e-12)
    chk('例4.5 a=1/2 根实部=-1/2 < 0（有界）', max_real_part(sp.Rational(1, 2)), -0.5, tol=1e-12)
    chk('例4.5 a=1 重根 -1 < 0（x e^{-x} 有界）', max_real_part(1), -1.0, tol=1e-12)
    chk('例4.5 a=2 两负实根最大值 < 0（有界）', max_real_part(2) < 0, True)
    chk('例4.5 λ=-1 时 lim_{x->+∞} x^4 e^{-x} = 0', sp.limit(x**4 * sp.exp(-x), x, sp.oo), 0)
    chk('例4.5 λ=0 时 lim_{x->+∞} x^3 = +∞（无界）', sp.limit(x**3, x, sp.oo), sp.oo)

    # ============================================================
    # 5. 第 5 节：两种综合升级真题（2 道例题）
    # ============================================================
    print('\n=== 例 5.1（真题·24-25 Q17，10分·分段光滑衔接）===')
    y51_L = sp.exp(x**4 / 4) - 1
    y51_R = -11 * sp.exp(2 * x) + 6 * x * sp.exp(2 * x) - 1
    chk('例5.1 左段残差=0', sp.simplify(sp.diff(y51_L, x) - x**3 * (1 + y51_L)), 0)
    chk('例5.1 左段过原点 y(0)=0', sp.simplify(y51_L.subs(x, 0)), 0)
    chk('例5.1 左段 y(2)=e^4-1', sp.simplify(y51_L.subs(x, 2) - (sp.exp(4) - 1)), 0)
    chk('例5.1 左段 y\'(2)=8e^4', sp.simplify(sp.diff(y51_L, x).subs(x, 2) - 8 * sp.exp(4)), 0)
    ode_51R = sp.diff(y(x), x, 2) - 4 * sp.diff(y(x), x) + 4 * y(x) + 4
    chk('例5.1 右段常数特解 y*=-1 残差=0', residual(ode_51R, -1), 0)
    chk('例5.1 右段解残差=0', residual(ode_51R, y51_R), 0)
    chk('例5.1 光滑衔接 y(2) 左=右', sp.simplify(y51_L.subs(x, 2) - y51_R.subs(x, 2)), 0)
    chk('例5.1 光滑衔接 y\'(2) 左=右',
        sp.simplify(sp.diff(y51_L, x).subs(x, 2) - sp.diff(y51_R, x).subs(x, 2)), 0)
    chk('例5.1 联立方程解 C1=-11,C2=6',
        sp.solve([C1 + 2 * C2 - 1, 2 * C1 + 5 * C2 - 8], [C1, C2]), {C1: -11, C2: 6})
    chk('例5.1 最终 y(4)=13e^8-1', sp.simplify(y51_R.subs(x, 4) - (13 * sp.exp(8) - 1)), 0)

    print('\n=== 例 5.2（真题·25-26 Q17，10分·已知特解反求 + 降阶法）===')
    coef_y52 = x**2 + 4 * x + 2
    p52 = -x**3 - 2 * x**2 + 2 * x
    ode_52 = x**2 * (x + 2) * sp.diff(y(x), x, 2) + p52 * sp.diff(y(x), x) - coef_y52 * y(x)
    chk('例5.2 y1=1/x 代入反求 p(x)=-x^3-2x^2+2x', residual(ode_52, 1 / x), 0)
    # 完整检验降阶代入 y = u(x)/x 的展开系数
    y52_sub = u_fn(x) / x
    expr_52 = sp.expand(sp.simplify(
        x**2 * (x + 2) * sp.diff(y52_sub, x, 2) + p52 * sp.diff(y52_sub, x) - coef_y52 * y52_sub
    ))
    chk('例5.2 降阶后 u\'\' 系数 = x(x+2)',
        sp.expand(expr_52.coeff(sp.diff(u_fn(x), x, 2)) - x * (x + 2)), 0)
    chk('例5.2 降阶后 u\' 系数 = -(x^2+4x+2)',
        sp.expand(expr_52.coeff(sp.diff(u_fn(x), x)) + (x**2 + 4 * x + 2)), 0)
    chk('例5.2 降阶后 u 系数 = 0（自动消去！）', sp.simplify(expr_52.coeff(u_fn(x))), 0)
    chk('例5.2 分式拆项 (x^2+4x+2)/(x(x+2)) = 1 + 1/x + 1/(x+2)',
        sp.simplify((x**2 + 4 * x + 2) / (x * (x + 2)) - (1 + 1 / x + 1 / (x + 2))), 0)
    w52 = x * (x + 2) * sp.exp(x)
    chk('例5.2 w\'/w = 1+1/x+1/(x+2)',
        sp.simplify(sp.diff(w52, x) / w52 - (1 + 1 / x + 1 / (x + 2))), 0)
    u52 = x**2 * sp.exp(x)
    chk('例5.2 ∫x(x+2)e^x dx = x^2 e^x', sp.simplify(sp.diff(u52, x) - w52), 0)
    chk('例5.2 第二基解 y2=x e^x 残差=0', residual(ode_52, x * sp.exp(x)), 0)
    chk('例5.2 通解 C1/x + C2 x e^x 残差=0', residual(ode_52, C1 / x + C2 * x * sp.exp(x)), 0)
    chk('例5.2 不利结果：dsolve 级数解 y=x 残差 = -2x^2(x+3) ≠ 0',
        sp.simplify(residual(ode_52, x) - (-2 * x**2 * (x + 3))), 0)

    # ============================================================
    # 6. 限时卷 8 题（20 分钟，20 分）
    # ============================================================
    print('\n=== 限时卷 T1（可分离变量）：y\'=2x(1+y^2), y(0)=0 ===')
    ode_t1 = sp.diff(y(xr), xr) - 2 * xr * (1 + y(xr)**2)
    yt1 = sp.tan(xr**2)
    chk('T1 残差=0', residual(ode_t1, yt1, xr), 0)
    chk('T1 初值 y(0)=0', sp.simplify(yt1.subs(xr, 0)), 0)

    print('\n=== 限时卷 T2（一阶线性）：y\'+(1/x)y=x, y(1)=1 ===')
    ode_t2 = sp.diff(y(x), x) + y(x) / x - x
    yt2 = x**2 / 3 + sp.Rational(2, 3) / x
    chk('T2 积分因子 μ=x', sp.simplify(sp.exp(sp.integrate(1 / x, x)) - x), 0)
    chk('T2 (xy)\'=x^2', sp.simplify(sp.diff(x * yt2, x) - x**2), 0)
    chk('T2 残差=0', residual(ode_t2, yt2), 0)
    chk('T2 初值 y(1)=1', sp.simplify(yt2.subs(x, 1) - 1), 0)

    print('\n=== 限时卷 T3（一阶齐次）：y\'=(x^2+y^2)/(xy), y(1)=2 ===')
    ode_t3 = sp.diff(y(x), x) - (x**2 + y(x)**2) / (x * y(x))
    yt3 = x * sp.sqrt(2 * sp.log(x) + 4)
    chk('T3 中间步 (1+u^2)/u - u = 1/u', sp.simplify((1 + u**2) / u - u - 1 / u), 0)
    chk('T3 残差=0', residual(ode_t3, yt3), 0)
    chk('T3 初值 y(1)=2', sp.simplify(yt3.subs(x, 1) - 2), 0)

    print('\n=== 限时卷 T4（伯努利）：y\'+(2/x)y=x^3 y^2 ===')
    ode_t4 = sp.diff(y(x), x) + 2 * y(x) / x - x**3 * y(x)**2
    yt4 = 1 / (C * x**2 - x**4 / 2)
    zt4 = C * x**2 - x**4 / 2
    chk('T4 中间步 z\'-(2/x)z=-x^3', sp.simplify(sp.diff(zt4, x) - 2 * zt4 / x + x**3), 0)
    chk('T4 积分因子 x^{-2}', sp.simplify(sp.exp(sp.integrate(-2 / x, x)) - x**(-2)), 0)
    chk('T4 残差=0', residual(ode_t4, yt4), 0)
    chk('T4 奇解 y=0 残差=0', residual(ode_t4, 0), 0)

    print('\n=== 限时卷 T5（可降阶缺 y）：y\'\'-(1/x)y\'=x^2 ===')
    ode_t5 = sp.diff(y(x), x, 2) - sp.diff(y(x), x) / x - x**2
    yt5 = x**4 / 8 + C1 * x**2 + C2
    chk('T5 中间步 (t/x)\'=x', sp.simplify(sp.diff(sp.diff(yt5, x) / x, x) - x), 0)
    chk('T5 残差=0', residual(ode_t5, yt5), 0)

    print('\n=== 限时卷 T6（特解设定·叠加）：y\'\'+2y\'+5y=3+e^{-x}cos 2x ===')
    ode_t6 = sp.diff(y(x), x, 2) + 2 * sp.diff(y(x), x) + 5 * y(x) - (3 + sp.exp(-x) * sp.cos(2 * x))
    chk('T6 特征根 -1±2i', sp.solve(lam**2 + 2 * lam + 5, lam), [-1 - 2 * sp.I, -1 + 2 * sp.I])
    yt6_try = A + x * sp.exp(-x) * (B * sp.cos(2 * x) + C * sp.sin(2 * x))
    res_t6 = sp.expand(residual(ode_t6, yt6_try))
    # 分离常数项与 e^{-x} 项
    const_part = res_t6.subs(sp.exp(-x), 0)
    trig_part = sp.expand(sp.simplify((res_t6 - const_part) / sp.exp(-x)))
    sol_t6 = sp.solve([const_part, trig_part.coeff(sp.cos(2 * x)), trig_part.coeff(sp.sin(2 * x))], [A, B, C])
    chk('T6 设形精确系数 A=3/5,B=0,C=1/4', sol_t6, {A: sp.Rational(3, 5), B: 0, C: sp.Rational(1, 4)})
    chk('T6 精确特解残差=0', residual(ode_t6, yt6_try.subs(sol_t6)), 0)

    print('\n=== 限时卷 T7（二阶常系数非齐次通解）：y\'\'-4y\'+3y=2e^{3x} ===')
    ode_t7 = sp.diff(y(x), x, 2) - 4 * sp.diff(y(x), x) + 3 * y(x) - 2 * sp.exp(3 * x)
    chk('T7 特征根 1,3', sorted(sp.solve(lam**2 - 4 * lam + 3, lam)), [1, 3])
    yt7 = C1 * sp.exp(x) + C2 * sp.exp(3 * x) + x * sp.exp(3 * x)
    chk('T7 特解 x e^{3x} 残差=0', residual(ode_t7, x * sp.exp(3 * x)), 0)
    chk('T7 通解残差=0', residual(ode_t7, yt7), 0)

    print('\n=== 限时卷 T8（已知特解反求 + 通用降阶法）：y1=x^2, x^2y\'\'+p(x)y\'-6y=0 ===')
    p_t8 = 2 * x
    ode_t8 = x**2 * sp.diff(y(x), x, 2) + p_t8 * sp.diff(y(x), x) - 6 * y(x)
    chk('T8 y1=x^2 反求 p(x)=2x', residual(ode_t8, x**2), 0)
    # 通用降阶法 y = u(x) x^2
    expr_t8 = sp.expand(
        x**2 * sp.diff(u_fn(x) * x**2, x, 2) + p_t8 * sp.diff(u_fn(x) * x**2, x) - 6 * (u_fn(x) * x**2)
    )
    chk('T8 降阶后 u\'\' 系数 = x^4', sp.expand(expr_t8.coeff(sp.diff(u_fn(x), x, 2)) - x**4), 0)
    chk('T8 降阶后 u\' 系数 = 6x^3', sp.expand(expr_t8.coeff(sp.diff(u_fn(x), x)) - 6 * x**3), 0)
    chk('T8 降阶后 u 系数 = 0', sp.simplify(expr_t8.coeff(u_fn(x))), 0)
    chk('T8 第二基解 y2=x^{-3} 残差=0', residual(ode_t8, x**(-3)), 0)
    chk('T8 通解残差=0', residual(ode_t8, C1 * x**2 + C2 * x**(-3)), 0)

    # ============================================================
    # 7. mpmath 独立高精度数值交叉验证
    # ============================================================
    print('\n=== 7. mpmath 数值交叉验证 ===')
    pt = mp.mpf('1.3')
    pt_s = mp.mpf('0.6')  # 供 tan/cos 类方程在安全区间测试

    # 一阶数值验算
    first_tests = [
        ('例2.3 齐次(25-26 Q16)', pt,
         lambda t: t * mp.sqrt(2 * t**2 - 1),
         lambda t, val: (t**2 + 2 * val**2) / (t * val)),
        ('例2.5 一阶线性(25-26 Q8, C=1)', pt_s,
         lambda t: (t + 1) * mp.cos(t),
         lambda t, val: mp.cos(t) - val * mp.tan(t)),
        ('例2.6 伯努利(23-24 Q17)', pt,
         lambda t: 2 * t**2 / ((t**2 - 2) + 4 * mp.e**(-t**2 / 2)),
         lambda t, val: (t + 2 / t) * val - (t / 2) * val**2),
        ('T1 可分离', pt_s,
         lambda t: mp.tan(t**2),
         lambda t, val: 2 * t * (1 + val**2)),
        ('T2 一阶线性', pt,
         lambda t: t**2 / 3 + mp.mpf(2) / (3 * t),
         lambda t, val: t - val / t),
        ('T3 一阶齐次', pt,
         lambda t: t * mp.sqrt(2 * mp.log(t) + 4),
         lambda t, val: (t**2 + val**2) / (t * val)),
    ]
    for label, x0, fn, rhs_fn in first_tests:
        chk(f'{label} 数值 y\'=右端 @{x0}',
            num_deriv(fn, x0), rhs_fn(x0, fn(x0)), tol=1e-5)

    # 二阶数值验算
    # 例3.2 (C1=1, C2=2)
    f32 = lambda t: -t * mp.sin(t) - mp.cos(t) + t**2 + 2
    chk('例3.2 可降阶数值 y\'\'=(1/x)y\'+x sin x @1.3',
        num_deriv2(f32, pt), num_deriv(f32, pt) / pt + pt * mp.sin(pt), tol=1e-4)

    # 例4.1 数值积分验证
    i41_num = mp.quad(lambda t: mp.e**(-2 * t), [0, mp.inf])
    chk('例4.1 数值反常积分 = 0.5', i41_num, mp.mpf('0.5'), tol=1e-12)

    # 例5.2 第二基解数值验算
    f52 = lambda t: t * mp.e**t
    lhs52 = (pt**2 * (pt + 2) * num_deriv2(f52, pt)
             + (-pt**3 - 2 * pt**2 + 2 * pt) * num_deriv(f52, pt)
             - (pt**2 + 4 * pt + 2) * f52(pt))
    chk('例5.2 y2=x e^x 数值残差=0 @1.3', lhs52, 0, tol=1e-4)

    # T7 非齐次通解 (C1=1, C2=-1)
    ft7 = lambda t: mp.e**t - mp.e**(3 * t) + t * mp.e**(3 * t)
    lhs_t7 = num_deriv2(ft7, pt_s) - 4 * num_deriv(ft7, pt_s) + 3 * ft7(pt_s) - 2 * mp.e**(3 * pt_s)
    chk('T7 数值残差=0 @0.6', lhs_t7, 0, tol=1e-3)

    # T8 第二基解数值验算
    ft8 = lambda t: t**(-3)
    lhs_t8 = pt**2 * num_deriv2(ft8, pt) + 2 * pt * num_deriv(ft8, pt) - 6 * ft8(pt)
    chk('T8 y2=x^{-3} 数值残差=0 @1.3', lhs_t8, 0, tol=1e-4)

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
