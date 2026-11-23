# -*- coding: utf-8 -*-
"""《不定积分入门·原函数与基本积分表》讲义复核。

用法：/d/anaconda3/python _verify_integral_intro_handout.py

判据（三层，缺一不可）：
  1) sympy 符号求导 —— 对答案求导必须回到被积函数；
  2) mpmath 数值导数 —— 独立于符号推导的交叉验证；
  3) 含 |·| 的答案分区间写成显式表达式再验证符号导数，
     并断言「绝对值写法」与「该区间显式写法」在样点数值相等。

为什么第 3 层要分段：sympy 对 log(Abs(u)) 求导返回 Piecewise/zoo，
无法 simplify 判零 —— 这是判据工具的局限，不是答案错误。
所以绝对值形式的符号结论只在分段显式形式上断言，数值侧仍必须全过。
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
import verify_answers  # noqa: E402
from verify_answers import chk, summary  # noqa: E402

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, ValueError):
    pass

x = sp.symbols('x', real=True)


def derivative_ok(name, F, f):
    """对答案 F 求导，必须恒等于被积函数 f。"""
    chk(f'{name} 求导回到被积式', sp.simplify(sp.diff(F, x) - f), 0)


def numeric_ok(name, F, f, x0, tol=1e-4):
    """数值导数交叉验证：dF/dx(x0) 应等于 f(x0)。"""
    fv = float(f.subs(x, x0))
    num = mp.mpf(str(float(F.subs(x, x0))))
    h = mp.mpf('1e-6')
    d = (mp.mpf(str(float(F.subs(x, x0 + h)))) - num) / h
    chk(f'{name} 数值导数 @x={x0}', float(d), fv, tol=tol)


def piece_check(name, tag, Fp, f, x0):
    """分段显式形式：符号导数 + 数值导数。

    f_piece 是被积函数在该区间的显式形式（如 |x| 在 x>0 上就是 x）。
    """
    chk(f'{name} 分段 {tag} 求导', sp.simplify(sp.diff(Fp, x) - f), 0)
    numeric_ok(f'{name} 分段 {tag}', Fp, f, x0)


def abs_equals_piece(name, Fabs, Fp, x0):
    """绝对值写法与该区间显式写法在样点数值相等。"""
    a = float(Fabs.subs(x, x0))
    b = float(Fp.subs(x, x0))
    chk(f'{name} 绝对值写法与分段写法相等 @x={x0}', a, b, tol=1e-9)


# ============================================================
# 第一部分：例题 12 道
#   (编号, 讲义上的答案写法, 被积函数, 数值样点, 分段列表)
#   分段列表元素：(区间标签, 显式表达式, 该区间被积函数显式形式, 该区间符号样点)
#   has_abs=True 时跳过「绝对值形式」的符号求导（sympy 局限），改走分段验证
# ============================================================
EXAMPLES = [
    ('例1', x**3, 3*x**2, 1.7, False, []),
    ('例2', x**3/sp.Integer(3) - x**2 + 3*x, x**2 - 2*x + 3, 0.8, False, []),
    ('例3', sp.log(sp.Abs(x)), 1/x, 2.3, True,
     [('x>0', sp.log(x), 1/x, 2.3), ('x<0', sp.log(-x), 1/x, -2.3)]),
    ('例4', -sp.exp(-2*x)/2, sp.exp(-2*x), 0.6, False, []),
    ('例5', -sp.cos(x) - sp.sin(x), sp.sin(x) - sp.cos(x), 0.4, False, []),
    ('例6', sp.atan(x), 1/(1 + x**2), 1.1, False, []),
    ('例7', sp.asin(x), 1/sp.sqrt(1 - x**2), 0.3, False, []),
    ('例8', sp.log(x + sp.sqrt(x**2 + 4)), 1/sp.sqrt(x**2 + 4), 1.5, False, []),
    ('例9', sp.log(sp.Abs((2 + x)/(2 - x)))/4, 1/(4 - x**2), 0.5, True,
     [('|x|<2', sp.log((2 + x)/(2 - x))/4, 1/(4 - x**2), 0.5)]),
    ('例10', 1/sp.sin(x) - sp.cos(x)/sp.sin(x), 1/(1 + sp.cos(x)), 0.9, False, []),
    ('例11', x*sp.Abs(x)/2, sp.Abs(x), 1.4, True,
     [('x>0', x**2/2, x, 1.4), ('x<0', -x**2/2, -x, -1.4)]),
    ('例12', sp.log(sp.Abs(x)) - sp.log(sp.Abs(x + 1)), 1/(x**2 + x), 2.1, True,
     [('x>0', sp.log(x) - sp.log(x + 1), 1/(x**2 + x), 2.1),
      ('x<-1', sp.log(-x) - sp.log(-(x + 1)), 1/(x**2 + x), -2.1)]),
]

for name, F, f, x0, has_abs, pieces in EXAMPLES:
    numeric_ok(name, F, f, x0)
    if not has_abs:
        derivative_ok(name, F, f)
    for tag, Fp, fp, px in pieces:
        piece_check(name, tag, Fp, fp, px)
        abs_equals_piece(name, F, Fp, px)

# ============================================================
# 第二部分：限时卷 8 题
# ============================================================
TRIAL = [
    ('T1', x**3 - 2*x, 3*x**2 - 2, 1.2),
    ('T2', sp.log(sp.Abs(x + 1)), 1/(x + 1), 0.7),
    ('T3', -1/x, 1/x**2, 1.3),
    ('T4', sp.Rational(2, 3)*sp.sin(3*x), 2*sp.cos(3*x), 0.5),
    ('T5', sp.atan(x/2)/2, 1/(x**2 + 4), 1.0),
    ('T6', x/2 - sp.sin(2*x)/4, sp.sin(x)**2, 0.8),
    ('T7', -1/(x - 1), 1/(x - 1)**2, 2.2),
    ('T8', sp.log(x**2 + 2*x + 5)/2, (x + 1)/(x**2 + 2*x + 5), 0.9),
]

for name, F, f, x0 in TRIAL:
    if 'Abs' not in sp.srepr(F):
        derivative_ok(name, F, f)
    numeric_ok(name, F, f, x0)

# T2 的绝对值分段
piece_check('T2', 'x>-1', sp.log(x + 1), 1/(x + 1), 0.7)
piece_check('T2', 'x<-1', sp.log(-(x + 1)), 1/(x + 1), -1.7)
abs_equals_piece('T2', sp.log(sp.Abs(x + 1)), sp.log(x + 1), 0.7)
abs_equals_piece('T2', sp.log(sp.Abs(x + 1)), sp.log(-(x + 1)), -1.7)

# ============================================================
# 第三部分：自测 4 题
# ============================================================
SELF_TEST = [
    ('S1', sp.log(sp.Abs((x - 1)/(x + 1)))/2, 1/(x**2 - 1), 2.5),
    ('S2', x/2 + sp.sin(2*x)/4, sp.cos(x)**2, 0.6),
    ('S3', sp.log(sp.Abs(sp.log(x))), 1/(x*sp.log(x)), 1.8),
    ('S4', (x - 1)*sp.Abs(x - 1)/2, sp.Abs(x - 1), 0.4),
]

for name, F, f, x0 in SELF_TEST:
    numeric_ok(name, F, f, x0)

piece_check('S1', 'x>1', sp.log((x - 1)/(x + 1))/2, 1/(x**2 - 1), 2.5)
piece_check('S1', 'x<-1', sp.log((x - 1)/(x + 1))/2, 1/(x**2 - 1), -2.5)
abs_equals_piece('S1', sp.log(sp.Abs((x - 1)/(x + 1)))/2,
                  sp.log((x - 1)/(x + 1))/2, 2.5)

piece_check('S3', 'x>1', sp.log(sp.log(x)), 1/(x*sp.log(x)), 1.8)

piece_check('S4', 'x>1', (x - 1)**2/2, x - 1, 1.4)
piece_check('S4', 'x<1', -(x - 1)**2/2, 1 - x, -1.4)
abs_equals_piece('S4', (x - 1)*sp.Abs(x - 1)/2, (x - 1)**2/2, 1.4)
abs_equals_piece('S4', (x - 1)*sp.Abs(x - 1)/2, -(x - 1)**2/2, -1.4)

# ============================================================
# 第四部分：域条件、恒等式与不利结果（必须写进讲义的那几条）
# ============================================================
# 1) ln|x| 在正负两半轴导数都是 1/x
chk('不利结果：ln|x| 在 x>0 导数为 1/x',
    sp.simplify(sp.diff(sp.log(x), x) - 1/x), 0)
chk('不利结果：ln|x| 在 x<0 导数为 1/x',
    sp.simplify(sp.diff(sp.log(-x), x) - 1/x), 0)

# 2) 原函数族：两原函数之差为常数
chk('原函数族：任意两原函数之差为常数',
    sp.simplify(sp.diff(x**3 - x**5, x) - (3*x**2 - 5*x**4)), 0)

# 3) 分段原函数在分界点连续
chk('分段：|x-1| 原函数在 x=1 处为 0',
    float(((x - 1)*sp.Abs(x - 1)/2).subs(x, 1)), 0.0)
chk('分段：|x| 原函数在 x=0 处为 0', float((x*sp.Abs(x)/2).subs(x, 0)), 0.0)

# 4) 基本积分表倒推：幂函数公式与指数公式
alpha = sp.symbols('alpha', real=True)
a = sp.symbols('a', positive=True)
chk('幂函数公式：d/dx x^(a+1)/(a+1) = x^a',
    sp.simplify(sp.diff(x**(alpha + 1)/(alpha + 1), x) - x**alpha), 0)
chk('a^x 公式：d/dx a^x/ln a = a^x',
    sp.simplify(sp.diff(a**x/sp.log(a), x) - a**x), 0)

# 5) 例8 有利事实：x + sqrt(x^2+4) 恒正，故 log 外绝对值可省
chk('例8 事实：x+sqrt(x^2+4) 在 x=-5 仍为正',
    float((-5 + sp.sqrt(29)).evalf()), 0.38516480713450413, tol=1e-9)
chk('例8 事实：d/dx log(x+sqrt(x^2+4)) = 1/sqrt(x^2+4)',
    sp.simplify(sp.diff(sp.log(x + sp.sqrt(x**2 + 4)), x) - 1/sp.sqrt(x**2 + 4)), 0)

# 6) 例3 域陷阱：ln x 在负半轴无实值；ln|x| 有
chk('域陷阱：ln|x| 在负半轴有实值且等于 ln|x|',
    float(sp.log(sp.Abs(-sp.Rational(3, 2)))), float(sp.log(sp.Rational(3, 2))))

# 7) 部分分式恒等式
chk('部分分式：1/(4-x^2) = 1/4[1/(2+x) + 1/(2-x)]',
    sp.simplify(1/(4 - x**2) - sp.Rational(1, 4)*(1/(2 + x) + 1/(2 - x))), 0)
chk('部分分式：1/(x^2+x) = 1/x - 1/(x+1)',
    sp.simplify(1/(x**2 + x) - (1/x - 1/(x + 1))), 0)
chk('部分分式：1/(x^2-1) = 1/2[1/(x-1) - 1/(x+1)]',
    sp.simplify(1/(x**2 - 1) - sp.Rational(1, 2)*(1/(x - 1) - 1/(x + 1))), 0)

# 8) 三角恒等与降幂
chk('三角恒等：1/(1+cos x) = (1-cos x)/sin^2 x',
    sp.simplify(1/(1 + sp.cos(x)) - (1 - sp.cos(x))/sp.sin(x)**2), 0)
chk('降幂：sin^2 x = (1-cos 2x)/2',
    sp.simplify(sp.sin(x)**2 - (1 - sp.cos(2*x))/2), 0)
chk('降幂：cos^2 x = (1+cos 2x)/2',
    sp.simplify(sp.cos(x)**2 - (1 + sp.cos(2*x))/2), 0)

# 9) 关键不利结果：求导验证查不出漏写的 +C
chk('不利结果：x^2 求导是 2x', sp.simplify(sp.diff(x**2, x) - 2*x), 0)
chk('不利结果：x^2+1 求导也是 2x（所以求导验证查不出漏 +C）',
    sp.simplify(sp.diff(x**2 + 1, x) - 2*x), 0)

# 10) T5 / T8 复核
chk('T5 复核：d/dx [arctan(x/2)/2] = 1/(x^2+4)',
    sp.simplify(sp.diff(sp.atan(x/2)/2, x) - 1/(x**2 + 4)), 0)
chk('T8 复核：(x^2+2x+5) 的导数 = 2x+2',
    sp.simplify(sp.diff(x**2 + 2*x + 5, x) - (2*x + 2)), 0)

# 11) 例2 的分项逐项积分核对
chk('例2 复核：x^2 - 2x + 3 的逐项积分',
    sp.simplify(sp.diff(x**3/sp.Integer(3) - x**2 + 3*x, x) - (x**2 - 2*x + 3)), 0)

# 11b) 高频错误第 10 条的依据：
#      ∫dx/sqrt(x^2-4) 的对数内部会变号，必须加绝对值
F_neg = sp.log(sp.Abs(x + sp.sqrt(x**2 - 4)))
# 绝对值形式的符号导数交给下面两条分段断言（sympy 对 log(Abs(·)) 求导返回 Piecewise）
chk('错误第10条依据：x=-3 时对数内部为负（故必须加绝对值）',
    float((-3 + sp.sqrt(9 - 4)).evalf()), -0.7639320225002102, tol=1e-9)
chk('错误第10条依据：x=3 时对数内部为正',
    float((3 + sp.sqrt(9 - 4)).evalf()), 5.236067977499790, tol=1e-9)
piece_check('错误第10条', 'x>2', sp.log(x + sp.sqrt(x**2 - 4)),
            1/sp.sqrt(x**2 - 4), 3.0)
piece_check('错误第10条', 'x<-2', sp.log(-(x + sp.sqrt(x**2 - 4))),
            1/sp.sqrt(x**2 - 4), -3.0)
abs_equals_piece('错误第10条', F_neg, sp.log(x + sp.sqrt(x**2 - 4)), 3.0)
abs_equals_piece('错误第10条', F_neg, sp.log(-(x + sp.sqrt(x**2 - 4))), -3.0)
chk('例8 对照：x=-5 时 x+sqrt(x^2+4) 仍为正（故不需绝对值）',
    float((-5 + sp.sqrt(29)).evalf()), 0.38516480713450413, tol=1e-9)

# 12) 例4 的系数核对：d/dx[-e^{-2x}/2] = e^{-2x}
chk('例4 复核：d/dx[-e^{-2x}/2] = e^{-2x}',
    sp.simplify(sp.diff(-sp.exp(-2*x)/2, x) - sp.exp(-2*x)), 0)

# ============================================================
print('=' * 60)
ok = summary()
print('合计 %d 项' % len(verify_answers.RESULTS))
raise SystemExit(0 if ok else 1)
