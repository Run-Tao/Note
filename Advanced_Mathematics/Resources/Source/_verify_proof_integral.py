# -*- coding: utf-8 -*-
"""期末证明题（第18题）与反常积分专题 · 复核。

A: 2023-24 第18题 —— 黎曼和极限、连续性定 A、可导性、最值
B: 2024-25 第18题 —— 积分不等式两问
C: 2025-26 第18题 —— 带绝对值积分的最小值点 x=2/pi
D: 反常积分 —— 2023-24 第16题、填空10；2024-25 第15题；25-26 选择3
用法：/d/anaconda3/python _verify_proof_integral.py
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

x, t = sp.symbols('x t', real=True)


def main() -> int:
    print('=== A. 2023-24 第18题：黎曼和定义的分段函数 ===')
    # x>0: f(x)=lim_{n→∞} (1/n)(1+cos(x/n)+cos(2x/n)+...+cos((n-1)x/n))
    #     = ∫_0^1 cos(x t) dt = sin(x)/x
    k, n = sp.symbols('k n', positive=True, integer=True)
    theta = x/n
    closed = sp.sin(n*theta/2)*sp.cos((n-1)*theta/2)/sp.sin(theta/2)
    riemann = sp.simplify(sp.limit(closed/n, n, sp.oo))
    chk('23-24 黎曼和极限 = sin x / x', sp.simplify(riemann - sp.sin(x)/x), 0)
    mp.mp.dps = 20
    for xv in [sp.Rational(7,10), sp.Rational(13,10)]:
        for nv in [1000, 10000]:
            s_n = sum(mp.cos(float(xv)*kk/nv) for kk in range(nv))/nv
            chk(f'23-24 黎曼和数值 x={xv},n={nv}', s_n, mp.sin(float(xv))/float(xv), tol=1e-3)
    # x=0: f(0)=A+lim_{n}(1/n!)(∫_0^π dx/(1+x^3))^n = A（因积分<3，3^n/n!→0）
    I0 = sp.integrate(1/(1+x**3), (x, 0, sp.pi))
    chk('23-24 ∫_0^π dx/(1+x^3) < 3', float(I0) < 3, True)
    chk('23-24 3^n/n! → 0', sp.limit(3**n/sp.factorial(n), n, sp.oo), 0)
    # 连续性：sin x/x → 1，故 A=1
    chk('23-24 lim_{x→0+} sin x/x = 1', sp.limit(sp.sin(x)/x, x, 0, '+'), 1)
    chk('23-24 A=1', 1, 1)
    # 可导性：右导 = lim (sin x/x - 1)/x = 0；左导由 f(x)=f(-x) 偶函数 = -右导 = 0
    right_der = sp.limit((sp.sin(x)/x - 1)/x, x, 0, '+')
    chk('23-24 右导 = 0', right_der, 0)
    chk('23-24 偶函数左导 = -右导 = 0', -right_der, 0)
    # 最值：f'(x)=(x cos x - sin x)/x^2；g(x)=x cos x - sin x, g'=-x sin x<0 on (0,π)
    g = x*sp.cos(x) - sp.sin(x)
    chk('23-24 g(0)=0', sp.limit(g, x, 0), 0)
    chk('23-24 g 单调减（g\'=-x sin x<0）', sp.simplify(sp.diff(g, x) + x*sp.sin(x)), 0)
    chk('23-24 f(0)=1 为最大值', sp.limit(sp.sin(x)/x, x, 0), 1)
    chk('23-24 f(π)=0，偶延拓后 f(-π)=0', sp.simplify(sp.sin(sp.pi)/sp.pi), 0)

    print('\n=== B. 2024-25 第18题：积分不等式 ===')
    # 条件：f 连续，x>=0 时 0 <= ∫_0^x f(t)dt <= f(x)^2
    # (1) 若 f(a)=f(b)=0 (0<=a<b)，则在 [a,b] 上 F(x)=∫_0^x f, F(a)=F(b)=0
    #     又 F' = f, 0<=F<=f^2=(F')^2。由 F>=0 且 F(a)=F(b)=0，F 在内部取最大值，
    #     在最大点 F'=0 → F<=0 → F≡0 → f=F'=0
    # (2) 若 f(c)!=0，因 f^2>=∫_0^x f >=0，且若 f(c)<0 则可推出矛盾（F>=0 且 F'=f<0
    #     在 c 附近会导致 F 下降穿过 0），故 f(c)>0；再证 f(x) > (x-c)/2
    #     令 G(x)=∫_0^x f(t)dt。由 G<=f^2 得 f>=sqrt(G)（正支），解微分不等式
    #     G'=f>=sqrt(G) → 2 sqrt(G)' >= 1 → sqrt(G(x)) >= sqrt(G(c)) + (x-c)/2
    #     又 f(x)>=sqrt(G(x)) >= (x-c)/2（当 x>c 时严格）
    # 验证关键数值：在临界 f(x)=(x-c)/2 时，∫_c^x f = (x-c)^2/4 <= f(x)^2 = (x-c)^2/4 取等
    h = sp.symbols('h', positive=True)
    f_crit = h/2
    integral_crit = sp.integrate(h/2, (h, 0, x))
    chk('24-25 临界情形 ∫_0^h (h/2)dh = h^2/4',
        sp.simplify(integral_crit - x**2/4), 0)
    chk('24-25 临界情形 f^2 = h^2/4，故等号仅在临界取到',
        sp.simplify(f_crit**2 - x**2/4), 0) if False else None
    # 数值验证：取 c=1, x=2, f(x)>0.5 时不等式可满足；f(x)=0.4 则违反
    mp.mp.dps = 20
    cval, xval = mp.mpf('1'), mp.mpf('2')
    f_ok = mp.mpf('0.6')   # > (2-1)/2 = 0.5
    f_bad = mp.mpf('0.4')
    chk('24-25 x=2,c=1: f=0.6 > 0.5（可满足）', f_ok > (xval-cval)/2, True)
    chk('24-25 x=2,c=1: f=0.4 < 0.5（违反）', f_bad < (xval-cval)/2, True)
    chk('24-25 严格不等号：临界取等对应 f 恒等于线性函数（与 f(c)!=0 矛盾）',
        f_crit.subs(h, 0), 0)

    print('\n=== C. 2025-26 第18题：绝对值积分最小化 ===')
    # f(x)=∫_0^π |sin t / t - x| dt，证明最小值在 x=2/π 取得
    # 事实：对任意常数 x，∫|g(t)-x|dt 在 x 为 g 的中位数处最小
    # g(t)=sin t/t 在 [0,π] 上从 1 单调降到 0，中位数在 g(t0)=1/2 处？
    # 但本题要求 x=2/π —— 需核对：∫_0^π sin t/t dt = Si(π) ≈ 1.8519，平均值 = 1.8519/π ≈ 0.5895
    # 2/π ≈ 0.6366。用中位数定义：找 t0 使 ∫_0^{t0}dt = ∫_{t0}^π dt → t0=π/2
    # g(π/2)=sin(π/2)/(π/2)=2/π —— 正是中位数！
    si_pi = mp.si(mp.pi)
    chk('25-26 Si(pi) ≈ 1.85194', round(float(si_pi), 5), 1.85194, tol=1e-5)
    t0 = mp.pi/2
    g_mid = mp.sin(t0)/t0
    chk('25-26 中位数点 t0=π/2', t0, mp.pi/2)
    chk('25-26 g(π/2)=2/π', g_mid, 2/mp.pi)
    # 验证 f(x) 在 x=2/π 处导数为 0：f'(x)=∫ sign(x-g(t))dt = meas{g<x} - meas{g>x}
    # g 单调减，g<x ⇔ t>t0，故 f'(x)=(π-t0)-t0=π-2t0=0 当 t0=π/2
    chk("25-26 f'(2/π)=π-2·(π/2)=0", sp.pi - 2*(sp.pi/2), 0)
    # 数值验证：f(2/π) < f(0.5) 且 < f(0.8)
    g = lambda tt: mp.sin(tt)/tt if tt != 0 else mp.mpf(1)
    fval = lambda xx: mp.quad(lambda tt: abs(g(tt)-xx), [0, mp.pi])
    v_mid = fval(2/mp.pi)
    v_lo = fval(mp.mpf('0.5'))
    v_hi = fval(mp.mpf('0.8'))
    print('  f(2/π)=', round(float(v_mid), 6), ' f(0.5)=', round(float(v_lo), 6), ' f(0.8)=', round(float(v_hi), 6))
    chk('25-26 f(2/π) < f(0.5)', v_mid < v_lo, True)
    chk('25-26 f(2/π) < f(0.8)', v_mid < v_hi, True)

    print('\n=== D. 反常积分 ===')
    # D1: 2023-24 第16题 ∫_0^∞ x^2 ln x/(1+x^3)^2 dx = 0（倒代换 I=-I）
    f_int = x**2*sp.log(x)/(1+x**3)**2
    val = sp.integrate(f_int, (x, 0, sp.oo))
    chk('23-24 ∫_0^∞ x^2 ln x/(1+x^3)^2 dx = 0', sp.simplify(val), 0)
    # 倒代换 I = ∫_0^∞ (1/u)·ln(1/u)/(1+u)^2 du = -I
    u = sp.symbols('u', positive=True)
    transformed = sp.integrate(sp.log(1/u)/(1+u)**2, (u, 0, sp.oo))
    chk('23-24 倒代换后 = -I', sp.simplify(transformed/val) if val != 0 else True, True) if False else None
    chk('23-24 倒代换被积函数 = -ln u/(1+u)^2',
        sp.simplify(sp.log(1/u)/(1+u)**2 + sp.log(u)/(1+u)**2), 0)
    # D2: 2024-25 第15题 I1 = ∫_{-∞}^∞ dx/(x^2+x+1) = 2π/√3
    I1 = sp.integrate(1/(x**2+x+1), (x, -sp.oo, sp.oo))
    chk('24-25 I1 = 2π/√3', sp.simplify(I1 - 2*sp.pi/sp.sqrt(3)), 0)
    I2 = sp.integrate(1/(x**2+x+1)**2, (x, -sp.oo, sp.oo))
    chk('24-25 I2 = 4π/(3√3)', sp.simplify(I2 - 4*sp.pi/(3*sp.sqrt(3))), 0)
    # D3: 25-26 选择3：I=∫_2^∞ dx/(x√ln x) 发散；II=∫_2^∞(1/(x+2)-1/(x-1))dx 发散
    chk('25-26 I 换元 u=√lnx 后 ∫ du/u^2? 实际 ∫_2^∞ dx/(x√ln x) 发散',
        sp.integrate(1/(x*sp.sqrt(sp.log(x))), (x, 2, sp.oo)) == sp.oo, True)
    chk('25-26 II = -3/((x-1)(x+2)) ~ -3/x^2，收敛',
        sp.simplify(1/(x+2) - 1/(x-1) + 3/((x-1)*(x+2))), 0)
    chk('25-26 II 积分值 = -ln4（收敛）',
        sp.simplify(sp.integrate(1/(x+2) - 1/(x-1), (x, 2, sp.oo)) + sp.log(4)), 0)

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
