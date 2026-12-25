# -*- coding: utf-8 -*-
"""《微分方程真题与分级题库（空白卷 + 答案册）》全量验算与统计脚本。

核验范围：
  0. 18 套期末真题（08-09 ~ 25-26）统计指标（题数、分值、模块分布、覆盖卷数、卷 A/B 分值）
  1. 模块 1–7 全部 54 道真题 + 8 道梯度补题 = 62 题（逐题符号残差 / 初值 / 关键中间步 / 反例）
  2. 混合限时卷 A（8 题，40 分）与混合限时卷 B（8 题，40 分）= 16 题
  3. mpmath 独立高精度数值交叉验证
  4. 民间/自编参考答案勘误实证（12-13 Q9、08-09 Q16 附带 x(t)、24-25 Q4 等）

用法：D:/anaconda3/python.exe _verify_ode_workbook.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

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
t = sp.symbols('t', real=True)
u = sp.symbols('u', positive=True)
yp = sp.symbols('yp', positive=True)
C, C1, C2, a_s, b_s = sp.symbols('C C1 C2 a_s b_s', real=True)
lam = sp.Symbol('lam')
A, B, D, E = sp.symbols('A B D E')
y = sp.Function('y')
u_fn = sp.Function('u')

mp.mp.dps = 30


def res(ode_expr, y_sol, var=x):
    return sp.simplify(ode_expr.subs(y(var), y_sol).doit())


def nd1(f, pt, h=mp.mpf('1e-7')):
    return (f(pt + h) - f(pt - h)) / (2 * h)


def nd2(f, pt, h=mp.mpf('1e-6')):
    return (f(pt + h) - 2 * f(pt) + f(pt - h)) / (h * h)


# ============================================================
# 18 套真题元数据表（54 题核心主池，脚本统计唯一真源）
# ============================================================
REAL_EXAM_ITEMS = [
    # (year, qno, module, pts, qtype)
    # 08-09
    ('08-09', 'Q5',  'M5', 3,  '选择'),
    ('08-09', 'Q9',  'M2', 3,  '填空'),
    ('08-09', 'Q16', 'M4', 8,  '解答'),
    # 09-10
    ('09-10', 'Q3',  'M5', 3,  '选择'),
    ('09-10', 'Q8',  'M7', 3,  '填空'),
    ('09-10', 'Q18', 'M4', 9,  '解答'),
    # 10-11
    ('10-11', 'Q9',  'M6', 3,  '填空'),
    ('10-11', 'Q16', 'M7', 10, '解答'),
    # 11-12
    ('11-12', 'Q2',  'M7', 3,  '选择'),
    ('11-12', 'Q9',  'M2', 3,  '填空'),
    ('11-12', 'Q15', 'M3', 8,  '解答'),
    ('11-12', 'Q16', 'M5', 8,  '解答'),
    # 12-13
    ('12-13', 'Q9',  'M1', 3,  '填空'),
    ('12-13', 'Q15', 'M3', 8,  '解答'),
    ('12-13', 'Q16', 'M4', 8,  '解答'),
    # 13-14
    ('13-14', 'Q4',  'M5', 3,  '选择'),
    ('13-14', 'Q8',  'M2', 3,  '填空'),
    ('13-14', 'Q15', 'M6', 10, '解答'),
    # 14-15
    ('14-15', 'Q10', 'M1', 3,  '填空'),
    ('14-15', 'Q17', 'M5', 10, '解答'),
    # 15-16
    ('15-16', 'Q9',  'M2', 3,  '填空'),
    ('15-16', 'Q14', 'M4', 9,  '解答'),
    ('15-16', 'Q15', 'M6', 9,  '解答'),
    # 16-17
    ('16-17', 'Q8',  'M5', 3,  '填空'),
    ('16-17', 'Q16', 'M2', 8,  '解答'),
    ('16-17', 'Q17', 'M7', 12, '解答'),
    # 17-18
    ('17-18', 'Q4',  'M5', 3,  '选择'),
    ('17-18', 'Q8',  'M4', 3,  '填空'),
    ('17-18', 'Q16', 'M7', 10, '解答'),
    ('17-18', 'Q17', 'M7', 10, '解答'),
    # 18-19
    ('18-19', 'Q9',  'M2', 3,  '填空'),
    ('18-19', 'Q10', 'M5', 3,  '填空'),
    ('18-19', 'Q16', 'M4', 10, '解答'),
    # 19-20
    ('19-20', 'Q10', 'M2', 3,  '填空'),
    ('19-20', 'Q14', 'M4', 8,  '解答'),
    # 20-21
    ('20-21', 'Q9',  'M2', 3,  '填空'),
    ('20-21', 'Q10', 'M5', 3,  '填空'),
    ('20-21', 'Q17', 'M7', 10, '解答'),
    # 21-22
    ('21-22', 'Q9',  'M6', 3,  '填空'),
    ('21-22', 'Q17', 'M4', 10, '解答'),
    # 22-23 (全五选一单选卷)
    ('22-23', 'Q7',  'M1', 2,  '选择'),
    ('22-23', 'Q27', 'M4', 4,  '选择'),
    ('22-23', 'Q30', 'M7', 4,  '选择'),
    ('22-23', 'Q31', 'M7', 4,  '选择'),
    # 23-24
    ('23-24', 'Q5',  'M5', 3,  '选择'),
    ('23-24', 'Q10', 'M4', 3,  '填空'),
    ('23-24', 'Q17', 'M2', 10, '解答'),
    # 24-25
    ('24-25', 'Q4',  'M4', 3,  '选择'),
    ('24-25', 'Q16', 'M3', 8,  '解答'),
    ('24-25', 'Q17', 'M6', 10, '解答'),
    # 25-26
    ('25-26', 'Q4',  'M4', 3,  '选择'),
    ('25-26', 'Q8',  'M2', 3,  '填空'),
    ('25-26', 'Q16', 'M1', 8,  '解答'),
    ('25-26', 'Q17', 'M6', 10, '解答'),
]


def compute_stats():
    years = sorted({yr for yr, *_ in REAL_EXAM_ITEMS})
    by_mod = defaultdict(list)
    by_yr = defaultdict(list)
    for item in REAL_EXAM_ITEMS:
        by_mod[item[2]].append(item)
        by_yr[item[0]].append(item)
    mod_stats = {}
    for m in ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7']:
        items = by_mod[m]
        mod_stats[m] = {
            'count': len(items),
            'pts': sum(i[3] for i in items),
            'years': len({i[0] for i in items}),
            'pct': round(100.0 * len(items) / len(REAL_EXAM_ITEMS), 1),
        }
    yr_stats = {
        yr: {'count': len(by_yr[yr]), 'pts': sum(i[3] for i in by_yr[yr])}
        for yr in years
    }
    return {
        'total_papers': len(years),
        'total_real': len(REAL_EXAM_ITEMS),
        'total_pts': sum(i[3] for i in REAL_EXAM_ITEMS),
        'avg_pts_per_paper': round(sum(i[3] for i in REAL_EXAM_ITEMS) / len(years), 1),
        'min_count': min(v['count'] for v in yr_stats.values()),
        'max_count': max(v['count'] for v in yr_stats.values()),
        'min_pts': min(v['pts'] for v in yr_stats.values()),
        'max_pts': max(v['pts'] for v in yr_stats.values()),
        'by_module': mod_stats,
        'by_year': yr_stats,
        'supp_counts': {'M1': 3, 'M2': 1, 'M3': 2, 'M4': 1, 'M5': 0, 'M6': 1, 'M7': 0},
        'mock_A_scores': [3, 3, 3, 3, 6, 7, 7, 8],
        'mock_B_scores': [3, 3, 3, 3, 6, 7, 7, 8],
    }


def main() -> int:
    # ============================================================
    # 0. 统计一致性校验
    # ============================================================
    print('=== 0. 18 套真题与题库体量统计 ===')
    st = compute_stats()
    chk('覆盖套数 = 18', st['total_papers'], 18)
    chk('核心真题总数 = 54', st['total_real'], 54)
    chk('核心真题无重复 (year, qno)', len({(a, b) for a, b, *_ in REAL_EXAM_ITEMS}), 54)
    chk('分模块真题合计 = 54', sum(v['count'] for v in st['by_module'].values()), 54)
    chk('梯度补题合计 = 8', sum(st['supp_counts'].values()), 8)
    chk('模块总题数 = 62', st['total_real'] + sum(st['supp_counts'].values()), 62)
    chk('卷 A 满分 = 40', sum(st['mock_A_scores']), 40)
    chk('卷 B 满分 = 40', sum(st['mock_B_scores']), 40)
    chk('全册总题数 = 78', 62 + len(st['mock_A_scores']) + len(st['mock_B_scores']), 78)
    print(f"  18套真题总分={st['total_pts']}，卷均={st['avg_pts_per_paper']}分，"
          f"单卷题数 {st['min_count']}–{st['max_count']}，单卷分值 {st['min_pts']}–{st['max_pts']}")
    for m, d in st['by_module'].items():
        print(f"  {m}: 真题 {d['count']} 题 ({d['pct']}%), {d['pts']} 分, 覆盖 {d['years']}/18 套, 补题 {st['supp_counts'][m]}")

    # 写出统计 JSON 供生成器读取（禁止手填数字）
    out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ode_workbook_stats.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(st, f, ensure_ascii=False, indent=2)

    # ============================================================
    # 1. 模块 1：可分离变量 · 线性代换 · 一阶齐次（4 真题 + 3 补题 = 7 题）
    # ============================================================
    print('\n=== 模块 1：可分离 · 线性代换 · 一阶齐次 ===')
    # 1.1 补1-1：y' = e^{x-y}(1+x), y(0)=0 => e^y = x e^x + 1 => y = ln(x e^x + 1)
    ode_s11 = sp.diff(y(xr), xr) - sp.exp(xr - y(xr)) * (1 + xr)
    ys11 = sp.log(xr * sp.exp(xr) + 1)
    chk('M1-1(补) 残差=0', res(ode_s11, ys11, xr), 0)
    chk('M1-1(补) y(0)=0', sp.simplify(ys11.subs(xr, 0)), 0)

    # 1.2 真题 12-13 Q9：y y' - e^{y^2 - 2x} = 0, y(2)=2 => y = sqrt(2x)
    ode_1213_9 = y(x) * sp.diff(y(x), x) - sp.exp(y(x)**2 - 2 * x)
    y_1213_9 = sp.sqrt(2 * x)
    chk('M1-2(12-13 Q9) 订正解 y=sqrt(2x) 残差=0', res(ode_1213_9, y_1213_9), 0)
    chk('M1-2(12-13 Q9) y(2)=2', sp.simplify(y_1213_9.subs(x, 2) - 2), 0)
    # 实证民间参考答案错：e^{2x} + e^{-y^2} = e^4 + e^{-4}
    # 隐函数求导: 2 e^{2x} - 2 y y' e^{-y^2} = 0 => y y' = e^{y^2 + 2x} != e^{y^2 - 2x}
    chk('M1-2(不利实证) 民间答案对应 y y\'=e^{y^2+2x} != e^{y^2-2x}',
        sp.simplify(sp.exp(y(x)**2 + 2 * x) - sp.exp(y(x)**2 - 2 * x)) != 0, True)

    # 1.3 真题 22-23 Q7：y' = y(y/2 - 1), y(0)=2/5 => y(t) = 4/(8 e^t + 2) = 2/(4 e^t + 1)
    ode_2223_7 = sp.diff(y(t), t) - y(t) * (y(t) / 2 - 1)
    y_2223_7 = sp.Rational(4, 1) / (8 * sp.exp(t) + 2)
    chk('M1-3(22-23 Q7) 选项D残差=0', res(ode_2223_7, y_2223_7, t), 0)
    chk('M1-3(22-23 Q7) y(0)=2/5', sp.simplify(y_2223_7.subs(t, 0) - sp.Rational(2, 5)), 0)

    # 1.4 补1-3：y' = (x+y-1)/(x+y+1), y(0)=1
    # 令 u=x+y, u'=1+y'=2u/(u+1) => (1 + 1/u) du = 2 dx => u + ln|u| = 2x + C
    # u(0)=1 => C=1 => x + y + ln|x+y| = 2x + 1 => y - x + ln|x+y| = 1
    u_s13 = x + y(x)
    impl_s13 = y(x) - x + sp.log(u_s13) - 1
    dy_s13 = sp.solve(sp.diff(impl_s13, x), sp.diff(y(x), x))[0]
    chk('M1-4(补) 隐式解满足 y\'=(x+y-1)/(x+y+1)',
        sp.simplify(dy_s13 - (x + y(x) - 1) / (x + y(x) + 1)), 0)
    chk('M1-4(补) 初值 (0,1) 满足', sp.simplify(1 - 0 + sp.log(1) - 1), 0)

    # 1.5 真题 14-15 Q10：x dy + [(y+x)^2 + x] dx = 0 => -1/(x+y) + ln|x| = C
    impl_1415_10 = -1 / (x + y(x)) + sp.log(x) - C
    dy_1415_10 = sp.solve(sp.diff(impl_1415_10, x), sp.diff(y(x), x))[0]
    chk('M1-5(14-15 Q10) 隐式解残差=0',
        sp.simplify(x * dy_1415_10 + (y(x) + x)**2 + x), 0)
    chk('M1-5(14-15 Q10) 特解 y=-x 残差=0',
        sp.simplify(x * (-1) + (-x + x)**2 + x), 0)

    # 1.6 补1-2：x^2 y' = y^2 + xy + x^2, y(1)=1 => y = x tan(ln x + pi/4)
    ode_s12 = x**2 * sp.diff(y(x), x) - (y(x)**2 + x * y(x) + x**2)
    ys12 = x * sp.tan(sp.log(x) + sp.pi / 4)
    chk('M1-6(补) 一阶齐次残差=0', res(ode_s12, ys12), 0)
    chk('M1-6(补) y(1)=1', sp.simplify(ys12.subs(x, 1) - 1), 0)

    # 1.7 真题 25-26 Q16：y' = (x^2 + 2y^2)/(xy), y(1)=1 => y = x sqrt(2x^2 - 1)
    ode_2526_16 = sp.diff(y(x), x) - (x**2 + 2 * y(x)**2) / (x * y(x))
    y_2526_16 = x * sp.sqrt(2 * x**2 - 1)
    chk('M1-7(25-26 Q16) 残差=0', res(ode_2526_16, y_2526_16), 0)
    chk('M1-7(25-26 Q16) y(1)=1', sp.simplify(y_2526_16.subs(x, 1) - 1), 0)

    # ============================================================
    # 2. 模块 2：一阶线性（含反视 x(y)）与伯努利（10 真题 + 1 补题 = 11 题）
    # ============================================================
    print('\n=== 模块 2：一阶线性与伯努利 ===')
    # 2.1 补2-1：x y' + 2y = cos x (x>0), y(pi)=0 => (x^2 y)' = x cos x => x^2 y = x sin x + cos x + C
    # y(pi)=0 => 0 = 0 - 1 + C => C = 1 => y = (x sin x + cos x + 1)/x^2
    ode_s21 = x * sp.diff(y(x), x) + 2 * y(x) - sp.cos(x)
    ys21 = (x * sp.sin(x) + sp.cos(x) + 1) / x**2
    chk('M2-1(补) 残差=0', res(ode_s21, ys21), 0)
    chk('M2-1(补) y(pi)=0', sp.simplify(ys21.subs(x, sp.pi)), 0)

    # 2.2 真题 11-12 Q9：y'+y=e^{-x} cos x, y(0)=1 => y = e^{-x}(1+sin x)
    ode_1112_9 = sp.diff(y(xr), xr) + y(xr) - sp.exp(-xr) * sp.cos(xr)
    y_1112_9 = sp.exp(-xr) * (1 + sp.sin(xr))
    chk('M2-2(11-12 Q9) 残差=0', res(ode_1112_9, y_1112_9, xr), 0)
    chk('M2-2(11-12 Q9) y(0)=1', sp.simplify(y_1112_9.subs(xr, 0) - 1), 0)

    # 2.3 真题 25-26 Q8：y'+y tan x = cos x => y = (x+C) cos x
    ode_2526_8 = sp.diff(y(x), x) + y(x) * sp.tan(x) - sp.cos(x)
    chk('M2-3(25-26 Q8) 残差=0', res(ode_2526_8, (x + C) * sp.cos(x)), 0)

    # 反视 x(y) 五连（全部将 x 写为 y 的函数检验 dx/dy）
    xf = sp.Function('xf')
    # 2.4 真题 13-14 Q8：x dy - y dx = 2 y^2 e^y dy => x' - x/y = -2 y e^y => x = -2 y e^y + C y
    x_1314_8 = -2 * yp * sp.exp(yp) + C * yp
    chk('M2-4(13-14 Q8) 反视 x(y) 残差=0',
        sp.simplify(x_1314_8 - yp * sp.diff(x_1314_8, yp) - 2 * yp**2 * sp.exp(yp)), 0)

    # 2.5 真题 15-16 Q9：y' = y/(2y ln y + x) => dx/dy - x/y = 2 ln y => x = y (ln y)^2 + C y
    x_1516_9 = yp * sp.log(yp)**2 + C * yp
    chk('M2-5(15-16 Q9) 反视 x(y) 残差=0',
        sp.simplify(sp.diff(x_1516_9, yp) - (2 * yp * sp.log(yp) + x_1516_9) / yp), 0)

    # 2.6 真题 18-19 Q9：(x + 3y^2) y' = y => dx/dy - x/y = 3y => x = 3y^2 + C y
    x_1819_9 = 3 * yp**2 + C * yp
    chk('M2-6(18-19 Q9) 反视 x(y) 残差=0',
        sp.simplify(sp.diff(x_1819_9, yp) - (x_1819_9 + 3 * yp**2) / yp), 0)

    # 2.7 真题 19-20 Q10：y' = y/(x + y^2) => x = y^2 + C y
    x_1920_10 = yp**2 + C * yp
    chk('M2-7(19-20 Q10) 反视 x(y) 残差=0',
        sp.simplify(sp.diff(x_1920_10, yp) - (x_1920_10 + yp**2) / yp), 0)

    # 2.8 真题 20-21 Q9：dy/dx = y/(3y^2 - x) => dx/dy + x/y = 3y => x = y^2 + C/y
    x_2021_9 = yp**2 + C / yp
    chk('M2-8(20-21 Q9) 反视 x(y) 残差=0',
        sp.simplify(sp.diff(x_2021_9, yp) - (3 * yp**2 - x_2021_9) / yp), 0)

    # 2.9 真题 08-09 Q9：y y' + x y^2 = 5x => y^2 = 5 + C e^{-x^2}
    ode_0809_9 = y(xr) * sp.diff(y(xr), xr) + xr * y(xr)**2 - 5 * xr
    y_0809_9 = sp.sqrt(5 + C * sp.exp(-xr**2))
    chk('M2-9(08-09 Q9) 残差=0', res(ode_0809_9, y_0809_9, xr), 0)

    # 2.10 真题 16-17 Q16：y' + (1/3)y + (1/3)(x-3)y^4 = 0 => y^3(2-x+Ce^x) = 1
    ode_1617_16 = sp.diff(y(xr), xr) + y(xr) / 3 + (xr - 3) * y(xr)**4 / 3
    y_1617_16 = (2 - xr + C * sp.exp(xr))**(-sp.Rational(1, 3))
    chk('M2-10(16-17 Q16) 残差=0', res(ode_1617_16, y_1617_16, xr), 0)
    chk('M2-10(16-17 Q16) 零解 y=0 残差=0', res(ode_1617_16, 0, xr), 0)

    # 2.11 真题 23-24 Q17：y' - (x+2/x)y + (x/2)y^2 = 0, y(sqrt2)=e
    ode_2324_17 = sp.diff(y(x), x) - (x + 2 / x) * y(x) + (x / 2) * y(x)**2
    y_2324_17 = 2 * x**2 / (x**2 - 2 + 4 * sp.exp(-x**2 / 2))
    chk('M2-11(23-24 Q17) 残差=0', res(ode_2324_17, y_2324_17), 0)
    chk('M2-11(23-24 Q17) y(sqrt2)=e', sp.simplify(y_2324_17.subs(x, sp.sqrt(2)) - sp.E), 0)

    # ============================================================
    # 3. 模块 3：二阶可降阶（3 真题 + 2 补题 = 5 题）
    # ============================================================
    print('\n=== 模块 3：二阶可降阶 ===')
    # 3.1 真题 11-12 Q15：x y'' - 3 y' = x^2, y(1)=-1/12, y'(1)=0 => y = x^4/4 - x^3/3
    ode_1112_15 = x * sp.diff(y(x), x, 2) - 3 * sp.diff(y(x), x) - x**2
    y_1112_15 = x**4 / 4 - x**3 / 3
    chk('M3-1(11-12 Q15) 残差=0', res(ode_1112_15, y_1112_15), 0)
    chk('M3-1(11-12 Q15) y(1)=-1/12', sp.simplify(y_1112_15.subs(x, 1) + sp.Rational(1, 12)), 0)
    chk('M3-1(11-12 Q15) y\'(1)=0', sp.simplify(sp.diff(y_1112_15, x).subs(x, 1)), 0)

    # 3.2 真题 12-13 Q15：x y'' - y' = 2 ln x => y = -2x ln x + C1 x^2 + C2
    ode_1213_15 = x * sp.diff(y(x), x, 2) - sp.diff(y(x), x) - 2 * sp.log(x)
    y_1213_15 = -2 * x * sp.log(x) + C1 * x**2 + C2
    chk('M3-2(12-13 Q15) 残差=0', res(ode_1213_15, y_1213_15), 0)

    # 3.3 真题 24-25 Q16：y'' - y'/x - x sin x = 0 => y = -x sin x - cos x + C1 x^2 + C2
    ode_2425_16 = sp.diff(y(x), x, 2) - sp.diff(y(x), x) / x - x * sp.sin(x)
    y_2425_16 = -x * sp.sin(x) - sp.cos(x) + C1 * x**2 + C2
    chk('M3-3(24-25 Q16) 残差=0', res(ode_2425_16, y_2425_16), 0)

    # 3.4 补3-1（缺 x 型）：2 y y'' = 1 + (y')^2, y(0)=1, y'(0)=0 => y = 1 + x^2/4
    ode_s31 = 2 * y(xr) * sp.diff(y(xr), xr, 2) - 1 - sp.diff(y(xr), xr)**2
    ys31 = 1 + xr**2 / 4
    chk('M3-4(补·缺x) 残差=0', res(ode_s31, ys31, xr), 0)
    chk('M3-4(补·缺x) y(0)=1', sp.simplify(ys31.subs(xr, 0) - 1), 0)
    chk('M3-4(补·缺x) y\'(0)=0', sp.simplify(sp.diff(ys31, xr).subs(xr, 0)), 0)

    # 3.5 补3-2（缺 x 型）：y'' = 2 y y', y(0)=1, y'(0)=1 => y = 1/(1-x)
    ode_s32 = sp.diff(y(xr), xr, 2) - 2 * y(xr) * sp.diff(y(xr), xr)
    ys32 = 1 / (1 - xr)
    chk('M3-5(补·缺x) 残差=0', res(ode_s32, ys32, xr), 0)
    chk('M3-5(补·缺x) y(0)=1', sp.simplify(ys32.subs(xr, 0) - 1), 0)
    chk('M3-5(补·缺x) y\'(0)=1', sp.simplify(sp.diff(ys32, xr).subs(xr, 0) - 1), 0)

    # ============================================================
    # 4. 模块 4：二阶常系数线性方程（12 真题 + 1 补题 = 13 题）
    # ============================================================
    print('\n=== 模块 4：二阶常系数线性 ===')
    # 4.1 24-25 Q4：y''-2y'+2y = e^x(1+cos x) -> B: A e^x + x e^x(B cos x + C sin x)
    ode_2425_4 = sp.diff(y(x), x, 2) - 2 * sp.diff(y(x), x) + 2 * y(x) - sp.exp(x) * (1 + sp.cos(x))
    y_2425_4_exact = sp.exp(x) + sp.Rational(1, 2) * x * sp.exp(x) * sp.sin(x)
    chk('M4-1(24-25 Q4) 选项B精解残差=0', res(ode_2425_4, y_2425_4_exact), 0)

    # 4.2 25-26 Q4：y''+y = x^2+1+sin x -> D: Ax^2+Bx+C + x(D sin x + E cos x)
    ode_2526_4 = sp.diff(y(x), x, 2) + y(x) - (x**2 + 1 + sp.sin(x))
    y_2526_4_exact = x**2 - 1 - sp.Rational(1, 2) * x * sp.cos(x)
    chk('M4-2(25-26 Q4) 选项D精解残差=0', res(ode_2526_4, y_2526_4_exact), 0)

    # 4.3 23-24 Q10：y''+4y'+4y=0, y(0)=0, y'(0)=1 => ∫_0^∞ (y/x)dx = 1/2
    y_2324_10 = x * sp.exp(-2 * x)
    chk('M4-3(23-24 Q10) 积分=1/2', sp.integrate(y_2324_10 / x, (x, 0, sp.oo)), sp.Rational(1, 2))

    # 4.4 17-18 Q8：y''-2y'+y=2x => y = (C1+C2 x)e^x + 2x + 4
    ode_1718_8 = sp.diff(y(xr), xr, 2) - 2 * sp.diff(y(xr), xr) + y(xr) - 2 * xr
    y_1718_8 = (C1 + C2 * xr) * sp.exp(xr) + 2 * xr + 4
    chk('M4-4(17-18 Q8) 残差=0', res(ode_1718_8, y_1718_8, xr), 0)

    # 4.5 19-20 Q14：y''+6y'+8y=e^{-2x} => y = C1 e^{-4x} + C2 e^{-2x} + (1/2) x e^{-2x}
    ode_1920_14 = sp.diff(y(xr), xr, 2) + 6 * sp.diff(y(xr), xr) + 8 * y(xr) - sp.exp(-2 * xr)
    y_1920_14 = C1 * sp.exp(-4 * xr) + C2 * sp.exp(-2 * xr) + sp.Rational(1, 2) * xr * sp.exp(-2 * xr)
    chk('M4-5(19-20 Q14) 残差=0', res(ode_1920_14, y_1920_14, xr), 0)

    # 4.6 补4-1（二重根共振乘 x^2）：y''+4y'+4y = 6x e^{-2x} => y = (C1+C2 x)e^{-2x} + x^3 e^{-2x}
    ode_s41 = sp.diff(y(xr), xr, 2) + 4 * sp.diff(y(xr), xr) + 4 * y(xr) - 6 * xr * sp.exp(-2 * xr)
    ys41 = (C1 + C2 * xr + xr**3) * sp.exp(-2 * xr)
    chk('M4-6(补·二重根共振) 残差=0', res(ode_s41, ys41, xr), 0)

    # 4.7 09-10 Q18：y=e^{αx}cos(√2 x) 解 y''+4y'+βy=0 => α=-2, β=6; 非齐次右端 xe^{-2x}
    ode_0910_18h = sp.diff(y(xr), xr, 2) + 4 * sp.diff(y(xr), xr) + 6 * y(xr)
    chk('M4-7(09-10 Q18) (1)特解残差=0',
        res(ode_0910_18h, sp.exp(-2 * xr) * sp.cos(sp.sqrt(2) * xr), xr), 0)
    ode_0910_18n = ode_0910_18h - xr * sp.exp(-2 * xr)
    y_0910_18 = sp.exp(-2 * xr) * (C1 * sp.cos(sp.sqrt(2) * xr) + C2 * sp.sin(sp.sqrt(2) * xr)) + sp.Rational(1, 2) * xr * sp.exp(-2 * xr)
    chk('M4-7(09-10 Q18) (2)通解残差=0', res(ode_0910_18n, y_0910_18, xr), 0)

    # 4.8 18-19 Q16：y''-2y'-3y = 5e^{-x} + cos x
    ode_1819_16 = sp.diff(y(xr), xr, 2) - 2 * sp.diff(y(xr), xr) - 3 * y(xr) - 5 * sp.exp(-xr) - sp.cos(xr)
    y_1819_16 = C1 * sp.exp(3 * xr) + C2 * sp.exp(-xr) - sp.Rational(5, 4) * xr * sp.exp(-xr) - sp.Rational(1, 5) * sp.cos(xr) - sp.Rational(1, 10) * sp.sin(xr)
    chk('M4-8(18-19 Q16) 残差=0', res(ode_1819_16, y_1819_16, xr), 0)

    # 4.9 21-22 Q17：y''+y = 1 + cos 2x, y(0)=0, y'(0)=1
    ode_2122_17 = sp.diff(y(xr), xr, 2) + y(xr) - (1 + sp.cos(2 * xr))
    y_2122_17 = -sp.Rational(2, 3) * sp.cos(xr) + sp.sin(xr) + 1 - sp.Rational(1, 3) * sp.cos(2 * xr)
    chk('M4-9(21-22 Q17) 残差=0', res(ode_2122_17, y_2122_17, xr), 0)
    chk('M4-9(21-22 Q17) y(0)=0', sp.simplify(y_2122_17.subs(xr, 0)), 0)
    chk('M4-9(21-22 Q17) y\'(0)=1', sp.simplify(sp.diff(y_2122_17, xr).subs(xr, 0) - 1), 0)

    # 4.10 22-23 Q27：2y''-2y'-4y = (-12x+4)e^{-x}, y(0)=5, y'(0)=2√2
    ode_2223_27 = 2 * sp.diff(y(xr), xr, 2) - 2 * sp.diff(y(xr), xr) - 4 * y(xr) - (-12 * xr + 4) * sp.exp(-xr)
    c2_2223 = (5 + 2 * sp.sqrt(2)) / 3
    c1_2223 = 5 - c2_2223
    y_2223_27 = c1_2223 * sp.exp(-xr) + c2_2223 * sp.exp(2 * xr) + xr**2 * sp.exp(-xr)
    chk('M4-10(22-23 Q27) 残差=0', res(ode_2223_27, y_2223_27, xr), 0)
    chk('M4-10(22-23 Q27) y(0)=5', sp.simplify(y_2223_27.subs(xr, 0) - 5), 0)
    chk('M4-10(22-23 Q27) y\'(0)=2√2', sp.simplify(sp.diff(y_2223_27, xr).subs(xr, 0) - 2 * sp.sqrt(2)), 0)
    chk('M4-10(22-23 Q27) 极限=(10+4√2)/6',
        sp.simplify(sp.limit(sp.exp(-2 * xr) * y_2223_27, xr, sp.oo) - (10 + 4 * sp.sqrt(2)) / 6), 0)

    # 4.11 12-13 Q16：y''-2y'-3y = e^x sin^2 x
    ode_1213_16 = sp.diff(y(xr), xr, 2) - 2 * sp.diff(y(xr), xr) - 3 * y(xr) - sp.exp(xr) * sp.sin(xr)**2
    y_1213_16 = C1 * sp.exp(3 * xr) + C2 * sp.exp(-xr) - sp.Rational(1, 8) * sp.exp(xr) + sp.Rational(1, 16) * sp.exp(xr) * sp.cos(2 * xr)
    chk('M4-11(12-13 Q16) 残差=0', res(ode_1213_16, y_1213_16, xr), 0)

    # 4.12 15-16 Q14：y''+2y'-3y = 2 e^x cos^2 x
    ode_1516_14 = sp.diff(y(xr), xr, 2) + 2 * sp.diff(y(xr), xr) - 3 * y(xr) - 2 * sp.exp(xr) * sp.cos(xr)**2
    y_1516_14 = C1 * sp.exp(-3 * xr) + C2 * sp.exp(xr) + sp.Rational(1, 4) * xr * sp.exp(xr) + sp.Rational(1, 20) * sp.exp(xr) * (2 * sp.sin(2 * xr) - sp.cos(2 * xr))
    chk('M4-12(15-16 Q14) 残差=0', res(ode_1516_14, y_1516_14, xr), 0)

    # 4.13 08-09 Q16：方程组 x'=x+y, y'=3x-y+e^{2t} => y''-4y=e^{2t}
    ode_0809_16 = sp.diff(y(t), t, 2) - 4 * y(t) - sp.exp(2 * t)
    y_0809_16 = C1 * sp.exp(-2 * t) + C2 * sp.exp(2 * t) + sp.Rational(1, 4) * t * sp.exp(2 * t)
    chk('M4-13(08-09 Q16) y(t) 残差=0', res(ode_0809_16, y_0809_16, t), 0)
    # 实证正确 x(t) 与答案页错误 x(t)
    x_0809_ok = (sp.diff(y_0809_16, t) + y_0809_16 - sp.exp(2 * t)) / 3
    chk('M4-13(08-09 Q16) 正确 x(t) 满足 x\'=x+y',
        sp.simplify(sp.diff(x_0809_ok, t) - (x_0809_ok + y_0809_16)), 0)
    x_0809_bad = -C1 * sp.exp(-2 * t) / 3 + C2 * sp.exp(2 * t) + (sp.Rational(1, 4) * t + sp.Rational(1, 12)) * sp.exp(2 * t)
    chk('M4-13(不利实证) 答案册附带 x(t) 不满足 x\'=x+y',
        sp.simplify(sp.diff(x_0809_bad, t) - (x_0809_bad + y_0809_16)) != 0, True)

    # ============================================================
    # 5. 模块 5：解的结构、概念辨析与定性性质（10 真题）
    # ============================================================
    print('\n=== 模块 5：解的结构与定性性质 ===')
    # 5.1 13-14 Q4：sin^2 x 与 cos^2 x 朗斯基行列式 != 0（线性无关）
    W_1314_4 = sp.simplify(sp.Matrix([[sp.sin(xr)**2, sp.cos(xr)**2],
                                      [sp.diff(sp.sin(xr)**2, xr), sp.diff(sp.cos(xr)**2, xr)]]).det())
    chk('M5-1(13-14 Q4) W(sin^2, cos^2) = -sin(2x) != 0',
        sp.simplify(W_1314_4 + sp.sin(2 * xr)), 0)

    # 5.2 09-10 Q3：缩放验证（取具体 f(x,y)=x+y 验证 y=g(ax,C)/a 满足 y'=f(ax,ay)）
    g_demo = C * sp.exp(xr) - xr - 1
    chk('M5-2(09-10 Q3) g(x,C) 满足 y\'=x+y',
        sp.simplify(sp.diff(g_demo, xr) - (xr + g_demo)), 0)
    y_scaled = g_demo.subs(xr, a_s * xr) / a_s
    chk('M5-2(09-10 Q3) (1/a)g(ax,C) 满足 y\'=ax+ay',
        sp.simplify(sp.diff(y_scaled, xr) - (a_s * xr + a_s * y_scaled)), 0)

    # 5.3 20-21 Q10：y1-y2 = -3 e^{2x} => 齐次通解 C e^{2x}
    y1_2021 = sp.exp(2 * xr) * (sp.sin(xr) - 1)
    y2_2021 = sp.exp(2 * xr) * (sp.sin(xr) + 2)
    chk('M5-3(20-21 Q10) y1-y2 = -3 e^{2x}', sp.simplify(y1_2021 - y2_2021 + 3 * sp.exp(2 * xr)), 0)

    # 5.4 16-17 Q8：y1-y3=e^{3x}, y2-y3=e^x
    y1_1617 = sp.exp(3 * xr) - xr * sp.exp(2 * xr)
    y2_1617 = sp.exp(xr) - xr * sp.exp(2 * xr)
    y3_1617 = -xr * sp.exp(2 * xr)
    chk('M5-4(16-17 Q8) y1-y3=e^{3x}', sp.simplify(y1_1617 - y3_1617 - sp.exp(3 * xr)), 0)
    chk('M5-4(16-17 Q8) y2-y3=e^x', sp.simplify(y2_1617 - y3_1617 - sp.exp(xr)), 0)

    # 5.5 18-19 Q10：y1=e^{-3x}, y2=(2x+1)e^{-3x} => p=6, q=9, pq=54
    ode_1819_10 = sp.diff(y(xr), xr, 2) + 6 * sp.diff(y(xr), xr) + 9 * y(xr)
    chk('M5-5(18-19 Q10) y1 残差=0', res(ode_1819_10, sp.exp(-3 * xr), xr), 0)
    chk('M5-5(18-19 Q10) y2 残差=0', res(ode_1819_10, (2 * xr + 1) * sp.exp(-3 * xr), xr), 0)
    chk('M5-5(18-19 Q10) pq=54', 6 * 9, 54)

    # 5.6 17-18 Q4：检验 A/B/C 均构成某二阶常系数方程的解，D 需 3 阶
    # A: y''+y'-2y = -2x+1
    ode_A = sp.diff(y(xr), xr, 2) + sp.diff(y(xr), xr) - 2 * y(xr) - (-2 * xr + 1)
    for sol in [sp.exp(xr) + xr, xr - 2 * sp.exp(-2 * xr), sp.exp(-2 * xr) + xr]:
        chk('M5-6(17-18 Q4) A 组满足二阶常系数', res(ode_A, sol, xr), 0)
    # B: y''-2y'+y = (4x-4)e^{-x}
    ode_B = sp.diff(y(xr), xr, 2) - 2 * sp.diff(y(xr), xr) + y(xr) - (4 * xr - 4) * sp.exp(-xr)
    for sol in [sp.exp(xr) + xr * sp.exp(-xr), 2 * xr * sp.exp(xr) + xr * sp.exp(-xr), xr * sp.exp(xr) + xr * sp.exp(-xr)]:
        chk('M5-6(17-18 Q4) B 组满足二阶常系数', res(ode_B, sol, xr), 0)
    # C: y''-y' = 1
    ode_C = sp.diff(y(xr), xr, 2) - sp.diff(y(xr), xr) - 1
    for sol in [sp.exp(xr) - xr + 1, 2 - xr, sp.exp(xr) - xr]:
        chk('M5-6(17-18 Q4) C 组满足二阶常系数', res(ode_C, sol, xr), 0)
    # D: 两差均为 k(x + 2 e^{-x})，需至少 3 个特征根 (0,0,-1)，不存在二阶常系数齐次方程满足 (x+2e^{-x})''+p(x+2e^{-x})'+q(x+2e^{-x})=0
    p_s, q_s = sp.symbols('p_s q_s')
    d_diff = xr + 2 * sp.exp(-xr)
    d_res = sp.expand(sp.diff(d_diff, xr, 2) + p_s * sp.diff(d_diff, xr) + q_s * d_diff)
    sol_D = sp.solve([d_res.coeff(xr), d_res.subs({xr: 0, sp.exp(-xr): 0}), d_res.coeff(sp.exp(-xr))], [p_s, q_s])
    chk('M5-6(17-18 Q4) D 组无二阶常系数解 (solve为空)', sol_D, [])

    # 5.7 11-12 Q16：y''-y'-2y = (1-2x)e^x
    ode_1112_16 = sp.diff(y(xr), xr, 2) - sp.diff(y(xr), xr) - 2 * y(xr) - (1 - 2 * xr) * sp.exp(xr)
    for sol in [xr * sp.exp(xr) + sp.exp(2 * xr),
                xr * sp.exp(xr) + sp.exp(-xr),
                xr * sp.exp(xr) + sp.exp(2 * xr) - sp.exp(-xr)]:
        chk('M5-7(11-12 Q16) 三个已知解残差=0', res(ode_1112_16, sol, xr), 0)

    # 5.8 08-09 Q5：y''+2y'+ay=0 所有解趋于 0 <=> a>0
    def max_re_0809(av):
        return max(float(sp.re(r).evalf()) for r in sp.solve(lam**2 + 2 * lam + av, lam))
    chk('M5-8(08-09 Q5) a=0 有 0 根(常值解不趋0)', max_re_0809(0), 0.0, tol=1e-12)
    chk('M5-8(08-09 Q5) a=0.5 两根全负', max_re_0809(sp.Rational(1, 2)) < 0, True)
    chk('M5-8(08-09 Q5) a=1 重根-1<0', max_re_0809(1), -1.0, tol=1e-12)
    chk('M5-8(08-09 Q5) a=5 复根实部-1<0', max_re_0809(5), -1.0, tol=1e-12)
    chk('M5-8(08-09 Q5) a=-1 存在正根', max_re_0809(-1) > 0, True)

    # 5.9 23-24 Q5：y''+2ay'+y = x^3 e^{λx} sin x 所有解在 (0,+∞) 有界 <=> a>=0, λ<0
    def max_re_2324(av):
        return max(float(sp.re(r).evalf()) for r in sp.solve(lam**2 + 2 * av * lam + 1, lam))
    chk('M5-9(23-24 Q5) a=0 根实部=0 单根有界', max_re_2324(0), 0.0, tol=1e-12)
    chk('M5-9(23-24 Q5) a=-0.5 存在正实部根', max_re_2324(-sp.Rational(1, 2)) > 0, True)
    chk('M5-9(23-24 Q5) λ<0 时 x^4 e^{-x}->0', sp.limit(x**4 * sp.exp(-x), x, sp.oo), 0)

    # 5.10 14-15 Q17：y''+py'+qy=φ(x) 所有解 2π 周期且 φ 也是解，φ(0)=6 => φ=6, y=6+C1 cos x+C2 sin x
    ode_1415_17 = sp.diff(y(xr), xr, 2) + y(xr) - 6
    chk('M5-10(14-15 Q17) φ=6 为解', res(ode_1415_17, 6, xr), 0)
    chk('M5-10(14-15 Q17) 通解残差=0', res(ode_1415_17, 6 + C1 * sp.cos(xr) + C2 * sp.sin(xr), xr), 0)
    # 验证 k>=2 时 sqrt(k^2-1) 永非整数（相邻完全平方差 >= 3 > 1）
    chk('M5-10(14-15 Q17) k=2..10 时 sqrt(k^2-1) 均非整数',
        all(not sp.sqrt(k**2 - 1).is_integer for k in range(2, 11)), True)

    # ============================================================
    # 6. 模块 6：变系数（欧拉 / 已知特解降阶）与分段光滑衔接（6 真题 + 1 补题 = 7 题）
    # ============================================================
    print('\n=== 模块 6：变系数与分段光滑 ===')
    # 6.1 21-22 Q9：x^2 y'' + 2x y' - 2y = 0 => y = C1 x + C2 / x^2
    ode_2122_9 = x**2 * sp.diff(y(x), x, 2) + 2 * x * sp.diff(y(x), x) - 2 * y(x)
    chk('M6-1(21-22 Q9) 欧拉通解残差=0', res(ode_2122_9, C1 * x + C2 / x**2), 0)

    # 6.2 补6-1（非齐次欧拉含重根共振）：x^2 y'' - 3x y' + 4y = x^2 (x>0)
    # 令 x=e^t: (D^2 - 4D + 4)y = e^{2t} => 特征根 2,2 重根 => 特解 (1/2) t^2 e^{2t} = (1/2) x^2 (ln x)^2
    ode_s61 = x**2 * sp.diff(y(x), x, 2) - 3 * x * sp.diff(y(x), x) + 4 * y(x) - x**2
    ys61 = (C1 + C2 * sp.log(x) + sp.Rational(1, 2) * sp.log(x)**2) * x**2
    chk('M6-2(补·非齐次欧拉重根) 残差=0', res(ode_s61, ys61), 0)

    # 6.3 10-11 Q9：(x^2+4)y'' - 2x y' + 2y = 0, y1=x => y = C1 x + C2(x^2 - 4)
    ode_1011_9 = (x**2 + 4) * sp.diff(y(x), x, 2) - 2 * x * sp.diff(y(x), x) + 2 * y(x)
    chk('M6-3(10-11 Q9) 残差=0', res(ode_1011_9, C1 * x + C2 * (x**2 - 4)), 0)

    # 6.4 13-14 Q15：(1-x)y'' + 2x y' - 4y = 0, y1=e^{ax} => a=2, y = C1 e^{2x} + C2(2x^2-2x+1)
    ode_1314_15 = (1 - xr) * sp.diff(y(xr), xr, 2) + 2 * xr * sp.diff(y(xr), xr) - 4 * y(xr)
    chk('M6-4(13-14 Q15) 通解残差=0', res(ode_1314_15, C1 * sp.exp(2 * xr) + C2 * (2 * xr**2 - 2 * xr + 1), xr), 0)

    # 6.5 15-16 Q15：(1-x^2)y'' + p(x)y' + y = 0, y1=x => p(x)=-x, y(0)=1, y'(0)=2 => y = 2x + sqrt(1-x^2)
    xt = sp.symbols('xt', real=True)
    ode_1516_15 = (1 - xt**2) * sp.diff(y(xt), xt, 2) - xt * sp.diff(y(xt), xt) + y(xt)
    y_1516_15 = 2 * xt + sp.sqrt(1 - xt**2)
    chk('M6-5(15-16 Q15) 特解残差=0', res(ode_1516_15, y_1516_15, xt), 0)
    chk('M6-5(15-16 Q15) y(0)=1', sp.simplify(y_1516_15.subs(xt, 0) - 1), 0)
    chk('M6-5(15-16 Q15) y\'(0)=2', sp.simplify(sp.diff(y_1516_15, xt).subs(xt, 0) - 2), 0)

    # 6.6 25-26 Q17：x^2(x+2)y'' + p(x)y' - (x^2+4x+2)y = 0, y1=1/x => p=-x^3-2x^2+2x, y=C1/x + C2 x e^x
    p_2526_17 = -x**3 - 2 * x**2 + 2 * x
    ode_2526_17 = x**2 * (x + 2) * sp.diff(y(x), x, 2) + p_2526_17 * sp.diff(y(x), x) - (x**2 + 4 * x + 2) * y(x)
    chk('M6-6(25-26 Q17) 通解残差=0', res(ode_2526_17, C1 / x + C2 * x * sp.exp(x)), 0)

    # 6.7 24-25 Q17：分段光滑衔接 => y(4) = 13 e^8 - 1
    yL_2425 = sp.exp(xr**4 / 4) - 1
    yR_2425 = (6 * xr - 11) * sp.exp(2 * xr) - 1
    chk('M6-7(24-25 Q17) 左段残差=0', sp.simplify(sp.diff(yL_2425, xr) - xr**3 * (1 + yL_2425)), 0)
    chk('M6-7(24-25 Q17) 右段残差=0', sp.simplify(sp.diff(yR_2425, xr, 2) - 4 * sp.diff(yR_2425, xr) + 4 * yR_2425 + 4), 0)
    chk('M6-7(24-25 Q17) x=2 光滑衔接',
        [sp.simplify(yL_2425.subs(xr, 2) - yR_2425.subs(xr, 2)),
         sp.simplify(sp.diff(yL_2425, xr).subs(xr, 2) - sp.diff(yR_2425, xr).subs(xr, 2))], [0, 0])
    chk('M6-7(24-25 Q17) y(4)=13e^8-1', sp.simplify(yR_2425.subs(xr, 4) - (13 * sp.exp(8) - 1)), 0)

    # ============================================================
    # 7. 模块 7：积分方程、泛函方程与几何/极限建模（9 真题）
    # ============================================================
    print('\n=== 模块 7：积分方程、泛函与建模 ===')
    # 7.1 11-12 Q2：f(x) = x + 1 + ∫_0^x f(t)dt => f(x) = 2e^x - 1, f^{(n)}(0)=2
    f_1112_2 = 2 * sp.exp(xr) - 1
    chk('M7-1(11-12 Q2) 满足原积分方程',
        sp.simplify(f_1112_2 - (xr + 1 + sp.integrate(f_1112_2.subs(xr, t), (t, 0, xr)))), 0)
    chk('M7-1(11-12 Q2) f\'\'(0)=2, f\'\'\'(0)=2',
        [sp.diff(f_1112_2, xr, 2).subs(xr, 0), sp.diff(f_1112_2, xr, 3).subs(xr, 0)], [2, 2])

    # 7.2 09-10 Q8：f(x) = ∫_0^{2x} f(t/2)dt + 3 e^x => f(x) = 6 e^{2x} - 3 e^x
    f_0910_8 = 6 * sp.exp(2 * xr) - 3 * sp.exp(xr)
    chk('M7-2(09-10 Q8) 满足原积分方程',
        sp.simplify(f_0910_8 - (sp.integrate(f_0910_8.subs(xr, t / 2), (t, 0, 2 * xr)) + 3 * sp.exp(xr))), 0)

    # 7.3 10-11 Q16：f(x) = e^{π(x-1)} + π^2 ∫_1^x (t-x) f(t) dt => (e^{π(x-1)} - cos πx - sin πx)/2
    f_1011_16 = (sp.exp(sp.pi * (xr - 1)) - sp.cos(sp.pi * xr) - sp.sin(sp.pi * xr)) / 2
    chk('M7-3(10-11 Q16) 满足原积分方程',
        sp.simplify(f_1011_16 - (sp.exp(sp.pi * (xr - 1)) + sp.pi**2 * sp.integrate((t - xr) * f_1011_16.subs(xr, t), (t, 1, xr)))), 0)

    # 7.4 22-23 Q31：∫_0^x t y(x-t)dt = 3 sin(2x) - 5 - y(x) => y = -5 cos x - 2 sin x + 4 sin 2x, y(π/4)=4-7/√2
    y_2223_31 = -5 * sp.cos(xr) - 2 * sp.sin(xr) + 4 * sp.sin(2 * xr)
    chk('M7-4(22-23 Q31) 满足原卷积积分方程',
        sp.simplify(sp.integrate(t * y_2223_31.subs(xr, xr - t), (t, 0, xr)) - (3 * sp.sin(2 * xr) - 5 - y_2223_31)), 0)
    chk('M7-4(22-23 Q31) y(π/4)=4-7/√2',
        sp.simplify(y_2223_31.subs(xr, sp.pi / 4) - (4 - 7 / sp.sqrt(2))), 0)

    # 7.5 20-21 Q17：a<0, f(x) = 1+x+∫_0^x (a-x+t)f(t)dt => f''-af'+f=0, lim=0, ∫_0^∞ f = 1
    # 取 a=-2 (重根 -1, f'(0)=1+a=-1 => f=e^{-x}) 与 a=-1 (复根实部 -1/2) 验证全部三问
    f_2021_m2 = sp.exp(-xr)
    chk('M7-5(20-21 Q17, a=-2) 满足原积分方程',
        sp.simplify(f_2021_m2 - (1 + xr + sp.integrate((-2 - xr + t) * f_2021_m2.subs(xr, t), (t, 0, xr)))), 0)
    chk('M7-5(20-21 Q17, a=-2) 极限=0 & 积分=1',
        [sp.limit(f_2021_m2, xr, sp.oo), sp.integrate(f_2021_m2, (xr, 0, sp.oo))], [0, 1])
    # a = -1: f''+f'+f=0, f(0)=1, f'(0)=0 => e^{-x/2}(cos(√3/2 x) + (1/√3) sin(√3/2 x))
    w3 = sp.sqrt(3) / 2
    f_2021_m1 = sp.exp(-xr / 2) * (sp.cos(w3 * xr) + sp.sin(w3 * xr) / sp.sqrt(3))
    chk('M7-5(20-21 Q17, a=-1) 满足原积分方程',
        sp.simplify(f_2021_m1 - (1 + xr + sp.integrate((-1 - xr + t) * f_2021_m1.subs(xr, t), (t, 0, xr)))), 0)
    chk('M7-5(20-21 Q17, a=-1) ∫_0^∞ f = 1',
        sp.simplify(sp.integrate(f_2021_m1, (xr, 0, sp.oo)) - 1), 0)

    # 7.6 22-23 Q30：y(0)=e^{1/6}, y y' = ∫_0^x y(t)^3 dt + 2 => (y')^2 = (2/5)y^3 + (4 - (2/5)e^{5/6}) y^{-2}
    P2 = sp.Rational(2, 5) * yp**3 + (4 - sp.Rational(2, 5) * sp.exp(sp.Rational(5, 6))) * yp**(-2)
    # 由 y y'' + (y')^2 = y^3 => y * (1/2) d(p^2)/dy + p^2 = y^3
    chk('M7-6(22-23 Q30) 满足 y*(1/2)d(p^2)/dy + p^2 = y^3',
        sp.simplify(yp * sp.Rational(1, 2) * sp.diff(P2, yp) + P2 - yp**3), 0)
    # 初值 y(0)y'(0)=2 => p^2(e^{1/6}) = 4 e^{-1/3}
    chk('M7-6(22-23 Q30) 初值 p^2(e^{1/6}) = 4 e^{-1/3}',
        sp.simplify(P2.subs(yp, sp.exp(sp.Rational(1, 6))) - 4 * sp.exp(-sp.Rational(1, 3))), 0)

    # 7.7 16-17 Q17：f(x) + f'(π-x) = sin x, f(π/2)=0
    f_1617_17 = (xr * sp.sin(xr) / 2 - xr * sp.cos(xr) / 2
                 - sp.pi * sp.sin(xr) / 4 + (sp.pi - 2) * sp.cos(xr) / 4)
    fp_1617_17 = sp.diff(f_1617_17, xr)
    chk('M7-7(16-17 Q17) 满足原泛函方程 f(x)+f\'(π-x)=sin x',
        sp.simplify(f_1617_17 + fp_1617_17.subs(xr, sp.pi - xr) - sp.sin(xr)), 0)
    chk('M7-7(16-17 Q17) f(π/2)=0', sp.simplify(f_1617_17.subs(xr, sp.pi / 2)), 0)

    # 7.8 17-18 Q16：y'(x) = ∫_0^x sqrt(1+(y')^2)dt, y(0)=0 => y = cosh x - 1
    y_1718_16 = sp.cosh(x) - 1
    chk('M7-8(17-18 Q16) 弧长积分方程成立',
        sp.simplify(sp.diff(y_1718_16, x) - sp.integrate(sp.cosh(t), (t, 0, x))), 0)
    chk('M7-8(17-18 Q16) sqrt(1+sinh^2)=cosh & y(0)=0',
        [sp.simplify(1 + sp.sinh(x)**2 - sp.cosh(x)**2), sp.simplify(y_1718_16.subs(x, 0))], [0, 0])

    # 7.9 17-18 Q17：f(x) = e^{x+1} 满足极限恒等式及最小值为 e
    h_s = sp.symbols('h_s', real=True)
    f_1718_17 = sp.exp(x + 1)
    lim_1718 = sp.limit((f_1718_17.subs(x, x + h_s + h_s * x)**(1 / h_s)) / (f_1718_17**(1 / h_s + 1)), h_s, 0)
    chk('M7-9(17-18 Q17) 极限恒等式 = 1', sp.simplify(lim_1718 - 1), 0)
    chk('M7-9(17-18 Q17) x=0 处最小值 = e', sp.simplify(f_1718_17.subs(x, 0) - sp.E), 0)

    # ============================================================
    # 8. 混合限时卷 A（8 题，40 分，全原创零重复）
    # ============================================================
    print('\n=== 混合限时卷 A（标准保底卷 · 8 题 40 分）===')
    # A1(选3)：y''+4y'+5y = x + e^{-2x} sin x 特解形式 -> Ax+B + x e^{-2x}(C cos x + D sin x)
    ode_A1 = sp.diff(y(xr), xr, 2) + 4 * sp.diff(y(xr), xr) + 5 * y(xr) - (xr + sp.exp(-2 * xr) * sp.sin(xr))
    yA1_try = A * xr + B + xr * sp.exp(-2 * xr) * (C * sp.cos(xr) + D * sp.sin(xr))
    rA1 = sp.expand(res(ode_A1, yA1_try, xr))
    poly_A1 = rA1.subs(sp.exp(-2 * xr), 0)
    trig_A1 = sp.expand(sp.simplify((rA1 - poly_A1) / sp.exp(-2 * xr)))
    sol_A1 = sp.solve([poly_A1.coeff(xr), poly_A1.subs(xr, 0),
                       trig_A1.coeff(sp.cos(xr)), trig_A1.coeff(sp.sin(xr))], [A, B, C, D])
    chk('A1 特解设定精解 A=1/5,B=-4/25,C=-1/2,D=0',
        sol_A1, {A: sp.Rational(1, 5), B: -sp.Rational(4, 25), C: -sp.Rational(1, 2), D: 0})
    chk('A1 精解残差=0', res(ode_A1, yA1_try.subs(sol_A1), xr), 0)

    # A2(选3)：已知 y1=x^2+e^x, y2=x^2+e^{-2x}, y3=x^2+e^x+2e^{-2x} 是某二阶常系数非齐次方程 3 个解，求该方程自由项
    # 特征根 1,-2 => y''+y'-2y = f(x); 特解 y*=x^2 => f(x)=2+2x-2x^2
    ode_A2 = sp.diff(y(xr), xr, 2) + sp.diff(y(xr), xr) - 2 * y(xr) - (2 + 2 * xr - 2 * xr**2)
    for sol in [xr**2 + sp.exp(xr), xr**2 + sp.exp(-2 * xr), xr**2 + sp.exp(xr) + 2 * sp.exp(-2 * xr)]:
        chk('A2 三解残差=0', res(ode_A2, sol, xr), 0)

    # A3(填3)：(2x - y^3) y' = y => dx/dy - (2/y)x = -y^2 => x = -y^3 + C y^2
    x_A3 = -yp**3 + C * yp**2
    chk('A3 反视 x(y) 残差=0', sp.simplify(sp.diff(x_A3, yp) - (2 * x_A3 - yp**3) / yp), 0)

    # A4(填3)：y' = x e^{x^2 - y}, y(0)=0 => e^y = (1/2)e^{x^2} + 1/2 => y = ln((e^{x^2}+1)/2)
    ode_A4 = sp.diff(y(xr), xr) - xr * sp.exp(xr**2 - y(xr))
    yA4 = sp.log((sp.exp(xr**2) + 1) / 2)
    chk('A4 残差=0', res(ode_A4, yA4, xr), 0)
    chk('A4 y(0)=0', sp.simplify(yA4.subs(xr, 0)), 0)

    # A5(解6)：x y' = y + sqrt(x^2+y^2) (x>0), y(1)=0 => u=y/x, xu'=sqrt(1+u^2) => ln(u+sqrt(1+u^2))=ln x => u=(x^2-1)/(2x) => y=(x^2-1)/2
    ode_A5 = x * sp.diff(y(x), x) - y(x) - sp.sqrt(x**2 + y(x)**2)
    yA5 = (x**2 - 1) / 2
    chk('A5 (x=2 与 x=0.5 分支) 残差=0',
        [sp.simplify(res(ode_A5, yA5).subs(x, 2)),
         sp.simplify(res(ode_A5, yA5).subs(x, sp.Rational(1, 2)))], [0, 0])
    # 验证 sqrt(x^2 + ((x^2-1)/2)^2) = (x^2+1)/2
    chk('A5 恒等 sqrt(x^2+y^2)=(x^2+1)/2',
        sp.simplify((x**2 + yA5**2) - ((x**2 + 1) / 2)**2), 0)
    chk('A5 x y\' - y = (x^2+1)/2', sp.simplify(x * sp.diff(yA5, x) - yA5 - (x**2 + 1) / 2), 0)
    chk('A5 y(1)=0', sp.simplify(yA5.subs(x, 1)), 0)

    # A6(解7)：(1+x^2)y'' + 2x y' = 4 x^3, y(0)=1, y'(0)=0
    # ((1+x^2)y')' = 4x^3 => (1+x^2)y' = x^4 + C1; y'(0)=0 => C1=0
    # y' = x^4/(1+x^2) = x^2 - 1 + 1/(1+x^2) => y = x^3/3 - x + arctan x + 1
    ode_A6 = (1 + xr**2) * sp.diff(y(xr), xr, 2) + 2 * xr * sp.diff(y(xr), xr) - 4 * xr**3
    yA6 = xr**3 / 3 - xr + sp.atan(xr) + 1
    chk('A6 残差=0', res(ode_A6, yA6, xr), 0)
    chk('A6 y(0)=1, y\'(0)=0', [sp.simplify(yA6.subs(xr, 0) - 1), sp.simplify(sp.diff(yA6, xr).subs(xr, 0))], [0, 0])

    # A7(解7)：y'' - 3y' + 2y = 2 e^x + 4x, y(0)=3, y'(0)=4
    # 齐次 C1 e^x + C2 e^{2x}; 特解 -2x e^x + 2x + 3
    # y(0) = C1 + C2 + 3 = 3 => C1+C2=0; y'(0)=C1+2C2-2+2=4 => C1+2C2=4 => C2=4, C1=-4
    ode_A7 = sp.diff(y(xr), xr, 2) - 3 * sp.diff(y(xr), xr) + 2 * y(xr) - (2 * sp.exp(xr) + 4 * xr)
    yA7 = -4 * sp.exp(xr) + 4 * sp.exp(2 * xr) - 2 * xr * sp.exp(xr) + 2 * xr + 3
    chk('A7 残差=0', res(ode_A7, yA7, xr), 0)
    chk('A7 y(0)=3, y\'(0)=4',
        [sp.simplify(yA7.subs(xr, 0) - 3), sp.simplify(sp.diff(yA7, xr).subs(xr, 0) - 4)], [0, 0])

    # A8(解8)：x y' + y = y^2 ln x (x>0), y(1)=1
    # y'+y/x = (ln x / x) y^2; z=1/y => z'-z/x = -(ln x)/x; (z/x)' = -ln x / x^2 => z/x = (ln x + 1)/x + C => z = ln x + 1 + C x
    # y(1)=1 => z(1)=1 => 0+1+C=1 => C=0 => y = 1/(ln x + 1)
    ode_A8 = x * sp.diff(y(x), x) + y(x) - y(x)**2 * sp.log(x)
    yA8 = 1 / (sp.log(x) + 1)
    chk('A8 残差=0', res(ode_A8, yA8), 0)
    chk('A8 y(1)=1', sp.simplify(yA8.subs(x, 1) - 1), 0)

    # ============================================================
    # 9. 混合限时卷 B（真题压轴冲高卷 · 8 题 40 分，全原创零重复）
    # ============================================================
    print('\n=== 混合限时卷 B（压轴冲高卷 · 8 题 40 分）===')
    # B1(选3)：y'' - 2a y' + (a^2 + 1)y = x^2 e^{b x} cos x 每个解在 (0,+∞) 有界 <=> a<=0, b<0
    # 特征根 a ± i: 实部 a<=0 有界 (a=0 单根 ±i 仍有界); 右端多项式 x^2 => 必 b<0
    roots_B1 = sp.solve(lam**2 - 2 * a_s * lam + a_s**2 + 1, lam)
    chk('B1 特征根为 a ± i', sorted(roots_B1, key=str), sorted([a_s - sp.I, a_s + sp.I], key=str))

    # B2(选3)：连续函数 f(x) 满足 f(x) = e^{2x} - 1 - ∫_0^x f(t)dt，求 f(x) 与 f'''(0)
    # f' + f = 2 e^{2x}, f(0)=0 => (e^x f)' = 2 e^{3x} => e^x f = (2/3)e^{3x} - 2/3 => f = (2/3)(e^{2x} - e^{-x})
    # f'''(0) = (2/3)(8 - (-1)) = 6
    fB2 = sp.Rational(2, 3) * (sp.exp(2 * xr) - sp.exp(-xr))
    chk('B2 满足原积分方程',
        sp.simplify(fB2 - (sp.exp(2 * xr) - 1 - sp.integrate(fB2.subs(xr, t), (t, 0, xr)))), 0)
    chk('B2 f\'\'\'(0) = 6', sp.diff(fB2, xr, 3).subs(xr, 0), 6)

    # B3(填3)：欧拉方程 x^2 y'' - x y' + 2y = 0 (x>0)
    # (D(D-1) - D + 2)y = (D^2 - 2D + 2)y = 0 => r = 1 ± i => y = x(C1 cos(ln x) + C2 sin(ln x))
    ode_B3 = x**2 * sp.diff(y(x), x, 2) - x * sp.diff(y(x), x) + 2 * y(x)
    yB3 = x * (C1 * sp.cos(sp.log(x)) + C2 * sp.sin(sp.log(x)))
    chk('B3 欧拉复根通解残差=0', res(ode_B3, yB3), 0)

    # B4(填3)：缺 x 型 y'' = e^{2y}, y(0)=0, y'(0)=1
    # p dp/dy = e^{2y} => p^2 = e^{2y} + C1; y(0)=0, y'(0)=1 => C1=0 => y' = e^y (取正支)
    # e^{-y} dy = dx => -e^{-y} = x - 1 => e^{-y} = 1 - x => y = -ln(1-x) (x<1)
    ode_B4 = sp.diff(y(xr), xr, 2) - sp.exp(2 * y(xr))
    yB4 = -sp.log(1 - xr)
    chk('B4 缺 x 型初值残差=0', res(ode_B4, yB4, xr), 0)
    chk('B4 y(0)=0, y\'(0)=1',
        [sp.simplify(yB4.subs(xr, 0)), sp.simplify(sp.diff(yB4, xr).subs(xr, 0) - 1)], [0, 0])

    # B5(解6)：y'' - y' - 2y = 4 e^{-x} sin^2 x
    # 4 e^{-x} sin^2 x = 2 e^{-x} - 2 e^{-x} cos 2x; 特征根 -1, 2
    # (1) 2 e^{-x} (-1单根): 设 Ax e^{-x} => -3A = 2 => A = -2/3
    # (2) -2 e^{-x} cos 2x: 设 e^{-x}(B cos 2x + D sin 2x)
    # 代入 L[e^{-x} u] = e^{-x}(u'' - 3u') => (-4B - 6D)cos 2x + (-4D + 6B)sin 2x = -2 cos 2x
    # -4B - 6D = -2, 6B - 4D = 0 => B=2/13, D=3/13
    ode_B5 = sp.diff(y(xr), xr, 2) - sp.diff(y(xr), xr) - 2 * y(xr) - 4 * sp.exp(-xr) * sp.sin(xr)**2
    yB5 = (C1 * sp.exp(2 * xr) + C2 * sp.exp(-xr)
           - sp.Rational(2, 3) * xr * sp.exp(-xr)
           + sp.exp(-xr) * (sp.Rational(2, 13) * sp.cos(2 * xr) + sp.Rational(3, 13) * sp.sin(2 * xr)))
    chk('B5 降幂+共振+叠加通解残差=0', res(ode_B5, yB5, xr), 0)

    # B6(解7)：卷积积分方程 y(x) = 2x + ∫_0^x (x-t) y(t) dt => y'' - y = 0, y(0)=0, y'(0)=2 => y = e^x - e^{-x} = 2 sinh x
    yB6 = sp.exp(xr) - sp.exp(-xr)
    chk('B6 满足卷积积分方程',
        sp.simplify(yB6 - (2 * xr + sp.integrate((xr - t) * yB6.subs(xr, t), (t, 0, xr)))), 0)

    # B7(解7)：分段光滑衔接：x<=1 时 y'+2xy=2x；x>=1 时 y''-2y'+y=1；过 (0,2)，求 y(2)
    # 左段：(e^{x^2} y)' = 2x e^{x^2} => y = 1 + C e^{-x^2}; y(0)=2 => C=1 => yL = 1 + e^{-x^2}
    # yL(1) = 1 + e^{-1}, yL'(1) = -2 e^{-1}
    # 右段：yR = 1 + (C1 + C2 x) e^x
    # yR(1)=1+(C1+C2)e = 1+e^{-1} => C1+C2 = e^{-2}
    # yR'(1)=(C1+2C2)e = -2e^{-1} => C1+2C2 = -2e^{-2}
    # => C2 = -3 e^{-2}, C1 = 4 e^{-2} => yR = 1 + (4 - 3x) e^{x-2} => y(2) = 1 - 2 = -1 !!
    yB7_L = 1 + sp.exp(-xr**2)
    yB7_R = 1 + (4 - 3 * xr) * sp.exp(xr - 2)
    chk('B7 左段残差=0', sp.simplify(sp.diff(yB7_L, xr) + 2 * xr * yB7_L - 2 * xr), 0)
    chk('B7 左段 y(0)=2', sp.simplify(yB7_L.subs(xr, 0) - 2), 0)
    chk('B7 右段残差=0', sp.simplify(sp.diff(yB7_R, xr, 2) - 2 * sp.diff(yB7_R, xr) + yB7_R - 1), 0)
    chk('B7 x=1 光滑衔接',
        [sp.simplify(yB7_L.subs(xr, 1) - yB7_R.subs(xr, 1)),
         sp.simplify(sp.diff(yB7_L, xr).subs(xr, 1) - sp.diff(yB7_R, xr).subs(xr, 1))], [0, 0])
    chk('B7 y(2) = -1', sp.simplify(yB7_R.subs(xr, 2) + 1), 0)

    # B8(解8)：已知 y1 = x^2 是 x(x-1)y'' + p(x)y' + 2y = 0 (x>1) 的解，求 p(x) 及通解
    p_B8 = 1 - 2 * x
    ode_B8 = x * (x - 1) * sp.diff(y(x), x, 2) + p_B8 * sp.diff(y(x), x) + 2 * y(x)
    chk('B8 y1=x^2 反求 p(x)=1-2x 残差=0', res(ode_B8, x**2), 0)
    # 通用降阶 y = u x^2
    expr_B8 = sp.expand(x * (x - 1) * sp.diff(u_fn(x) * x**2, x, 2) + p_B8 * sp.diff(u_fn(x) * x**2, x) + 2 * u_fn(x) * x**2)
    chk('B8 降阶 u 系数=0', sp.simplify(expr_B8.coeff(u_fn(x))), 0)
    chk('B8 第二基解 y2=2x-1 残差=0', res(ode_B8, 2 * x - 1), 0)
    chk('B8 通解残差=0', res(ode_B8, C1 * x**2 + C2 * (2 * x - 1)), 0)

    # ============================================================
    # 10. mpmath 独立高精度数值交叉验证（覆盖代表性真题、补题与卷 A/B）
    # ============================================================
    print('\n=== 10. mpmath 独立数值交叉验证 ===')
    pt = mp.mpf('1.3')
    pt0 = mp.mpf('0.4')

    # M1-2 (12-13 Q9)
    f_1213 = lambda s: mp.sqrt(2 * s)
    chk('数值 12-13 Q9 @1.3', f_1213(pt) * nd1(f_1213, pt), mp.e**(f_1213(pt)**2 - 2 * pt), tol=1e-5)

    # M1-6 (补1-2)
    f_s12 = lambda s: s * mp.tan(mp.log(s) + mp.pi / 4)
    chk('数值 补1-2 @1.1', mp.mpf('1.1')**2 * nd1(f_s12, mp.mpf('1.1')),
        f_s12(mp.mpf('1.1'))**2 + mp.mpf('1.1') * f_s12(mp.mpf('1.1')) + mp.mpf('1.1')**2, tol=1e-4)

    # M2-10 (16-17 Q16, C=2)
    f_1617 = lambda s: (2 - s + 2 * mp.e**s)**(-mp.mpf(1) / 3)
    chk('数值 16-17 Q16 @0.4', nd1(f_1617, pt0) + f_1617(pt0) / 3 + (pt0 - 3) * f_1617(pt0)**4 / 3, 0, tol=1e-5)

    # M4-12 (15-16 Q14, C1=1, C2=-1)
    f_1516 = lambda s: mp.e**(-3 * s) - mp.e**s + s * mp.e**s / 4 + mp.e**s * (2 * mp.sin(2 * s) - mp.cos(2 * s)) / 20
    chk('数值 15-16 Q14 @0.4',
        nd2(f_1516, pt0) + 2 * nd1(f_1516, pt0) - 3 * f_1516(pt0) - 2 * mp.e**pt0 * mp.cos(pt0)**2, 0, tol=1e-3)

    # M6-2 (补6-1, C1=1, C2=2)
    f_s61 = lambda s: (1 + 2 * mp.log(s) + mp.log(s)**2 / 2) * s**2
    chk('数值 补6-1 欧拉重根 @1.3',
        pt**2 * nd2(f_s61, pt) - 3 * pt * nd1(f_s61, pt) + 4 * f_s61(pt) - pt**2, 0, tol=1e-3)

    # M7-4 (22-23 Q31) 数值卷积积分
    f_31 = lambda s: -5 * mp.cos(s) - 2 * mp.sin(s) + 4 * mp.sin(2 * s)
    conv_31 = mp.quad(lambda s: s * f_31(pt0 - s), [0, pt0])
    chk('数值 22-23 Q31 卷积方程 @0.4', conv_31, 3 * mp.sin(2 * pt0) - 5 - f_31(pt0), tol=1e-12)

    # M7-7 (16-17 Q17) 泛函方程数值验算
    f_17 = lambda s: s * mp.sin(s) / 2 - s * mp.cos(s) / 2 - mp.pi * mp.sin(s) / 4 + (mp.pi - 2) * mp.cos(s) / 4
    chk('数值 16-17 Q17 泛函方程 @0.4', f_17(pt0) + nd1(f_17, mp.pi - pt0), mp.sin(pt0), tol=1e-5)

    # A6 数值
    f_A6 = lambda s: s**3 / 3 - s + mp.atan(s) + 1
    chk('数值 卷A6 @0.4', (1 + pt0**2) * nd2(f_A6, pt0) + 2 * pt0 * nd1(f_A6, pt0) - 4 * pt0**3, 0, tol=1e-4)

    # A8 数值
    f_A8 = lambda s: 1 / (mp.log(s) + 1)
    chk('数值 卷A8 @1.3', pt * nd1(f_A8, pt) + f_A8(pt) - f_A8(pt)**2 * mp.log(pt), 0, tol=1e-5)

    # B5 数值 (C1=1, C2=1)
    f_B5 = lambda s: mp.e**(2 * s) + mp.e**(-s) - mp.mpf(2) / 3 * s * mp.e**(-s) + mp.e**(-s) * (2 * mp.cos(2 * s) + 3 * mp.sin(2 * s)) / 13
    chk('数值 卷B5 @0.4', nd2(f_B5, pt0) - nd1(f_B5, pt0) - 2 * f_B5(pt0) - 4 * mp.e**(-pt0) * mp.sin(pt0)**2, 0, tol=1e-3)

    # B8 数值 (C1=1, C2=2)
    f_B8 = lambda s: s**2 + 2 * (2 * s - 1)
    chk('数值 卷B8 @1.3', pt * (pt - 1) * nd2(f_B8, pt) + (1 - 2 * pt) * nd1(f_B8, pt) + 2 * f_B8(pt), 0, tol=1e-4)

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
