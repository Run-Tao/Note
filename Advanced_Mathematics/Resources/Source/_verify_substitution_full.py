"""换元法讲义（真题例题版）验算：sympy 符号求导 + mpmath 数值积分。
题面来源：_transcribe/ 各年抄录（200 DPI 逐字核对，关键公式 600 DPI 复核）。
铁律：FAIL 先怀疑判据自身，不是先怀疑答案。数字不手填，全部脚本算。"""
import sympy as sp
from mpmath import mp
mp.dps = 30

ok = fail = 0
def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"PASS {name} {detail}")
    else:
        fail += 1
        print(f"FAIL {name} {detail}")

x = sp.symbols('x', real=True)

# ---------- 例题（真题）----------
# E1 08-09 Q13: ∫4x/(2x+1)^3 dx = -1/(2x+1) + 1/(2(2x+1)^2)
f1 = 4*x/(2*x+1)**3
F1 = -1/(2*x+1) + 1/(2*(2*x+1)**2)
check("E1 08-09Q13 求导回原函数", sp.simplify(sp.diff(F1, x) - f1) == 0)

# E2 17-18 Q12: ∫x^9/√(1+x^5) dx = (2/15)(1+x^5)^{3/2} - (2/5)(1+x^5)^{1/2}
f2 = x**9/sp.sqrt(1+x**5)
F2 = sp.Rational(2,15)*(1+x**5)**sp.Rational(3,2) - sp.Rational(2,5)*sp.sqrt(1+x**5)
check("E2 17-18Q12 求导回原函数", sp.simplify(sp.diff(F2, x) - f2) == 0)

# E3 20-21 Q14: ∫ e^{sin x} sin2x/(1+sin x)^2 dx = 2 e^{sin x}/(1+sin x)
f3 = sp.exp(sp.sin(x))*sp.sin(2*x)/(1+sp.sin(x))**2
F3 = 2*sp.exp(sp.sin(x))/(1+sp.sin(x))
check("E3 20-21Q14 求导回原函数", sp.simplify(sp.trigsimp(sp.diff(F3, x) - f3)) == 0,
      f"残差={sp.simplify(sp.trigsimp(sp.diff(F3,x)-f3))}")

# E4 16-17 Q12: ∫(1/2)(1+√x)^2017 dx = (1+√x)^2019/2019 - (1+√x)^2018/2018
f4 = sp.Rational(1,2)*(1+sp.sqrt(x))**2017
F4 = (1+sp.sqrt(x))**2019/2019 - (1+sp.sqrt(x))**2018/2018
check("E4 16-17Q12 求导回原函数", sp.simplify(sp.diff(F4, x) - f4) == 0)

# E5 18-19 Q14: ∫5(2x+sin2x)cos²x dx = (5/2)x² + (5/2)x sin2x + (5/8)sin²(2x)
f5 = 5*(2*x+sp.sin(2*x))*sp.cos(x)**2
F5 = sp.Rational(5,2)*x**2 + sp.Rational(5,2)*x*sp.sin(2*x) + sp.Rational(5,8)*sp.sin(2*x)**2
check("E5 18-19Q14 求导回原函数", sp.simplify(sp.trigsimp(sp.diff(F5, x) - f5)) == 0,
      f"残差={sp.simplify(sp.trigsimp(sp.diff(F5,x)-f5))}")

# E6 23-24 Q14: ∫x/√(1+x^{2/3}) dx, u=1+x^{2/3}
# F = (3/5)u^{5/2} - 2u^{3/2} + 3u^{1/2}
u6 = 1 + x**sp.Rational(2,3)
f6 = x/sp.sqrt(u6)
F6 = sp.Rational(3,5)*u6**sp.Rational(5,2) - 2*u6**sp.Rational(3,2) + 3*u6**sp.Rational(1,2)
check("E6 23-24Q14 求导回原函数(x>0)", sp.simplify(sp.diff(F6, x) - f6) == 0,
      f"残差={sp.simplify(sp.diff(F6,x)-f6)}")

# E7 18-19 Q15: ∫_1^√2 dx/(x√(1+x²)) = ln((2+√2)/(1+√3))
f7 = 1/(x*sp.sqrt(1+x**2))
I7 = mp.quad(lambda t: 1/(t*mp.sqrt(1+t*t)), [1, mp.sqrt(2)])
want7 = mp.log((2+mp.sqrt(2))/(1+mp.sqrt(3)))
check("E7 18-19Q15 数值积分", abs(I7 - want7) < 1e-25, f"I={I7}, want={want7}")
# 中间步骤：倒代换 t=1/x 得 -∫dt/√(1+t²)
check("E7 中间步骤 反导数 -ln(t+√(1+t²)) 求导",
      sp.simplify(sp.diff(-sp.log(sp.Symbol('t')+sp.sqrt(1+sp.Symbol('t')**2)), sp.Symbol('t'))
                  + 1/sp.sqrt(1+sp.Symbol('t')**2)) == 0)

# E8 10-11 Q12: ∫x²/√(4-x²) dx = 2 arcsin(x/2) - x√(4-x²)/2
f8 = x**2/sp.sqrt(4-x**2)
F8 = 2*sp.asin(x/2) - x*sp.sqrt(4-x**2)/2
check("E8 10-11Q12 求导回原函数", sp.simplify(sp.diff(F8, x) - f8) == 0)

# E9 25-26 Q12: ∫_{3√2/4}^{√2} dx/(x²√(x²-1)) = √2/2 - 1/3
f9 = 1/(x**2*sp.sqrt(x**2-1))
F9 = sp.sqrt(x**2-1)/x
check("E9 25-26Q12 反导数求导", sp.simplify(sp.diff(F9, x) - f9) == 0)
lo9 = 3*sp.sqrt(2)/4
hi9 = sp.sqrt(2)
I9 = sp.simplify(F9.subs(x, hi9) - F9.subs(x, lo9))
check("E9 25-26Q12 定积分", sp.simplify(I9 - (sp.sqrt(2)/2 - sp.Rational(1,3))) == 0, f"I={I9}")
check("E9 数值交叉", abs(mp.quad(lambda t: 1/(t*t*mp.sqrt(t*t-1)),
      [3*mp.sqrt(2)/4, mp.sqrt(2)]) - (mp.sqrt(2)/2 - mp.mpf(1)/3)) < 1e-25)

# ---------- 限时卷 ----------
T = [
    ("T1 ∫2x(1+x²)^3 dx", 2*x*(1+x**2)**3, (1+x**2)**4/4),
    ("T2 ∫dx/(x ln x)", 1/(x*sp.log(x)), sp.log(sp.log(x))),
    ("T3 ∫e^{2x}/(1+e^{2x}) dx", sp.exp(2*x)/(1+sp.exp(2*x)), sp.log(1+sp.exp(2*x))/2),
    ("T4 ∫dx/√(9-x²)", 1/sp.sqrt(9-x**2), sp.asin(x/3)),
    ("T5 ∫x/√(x²+3) dx", x/sp.sqrt(x**2+3), sp.sqrt(x**2+3)),
    ("T6 ∫dx/(1+√x)", 1/(1+sp.sqrt(x)), 2*sp.sqrt(x)-2*sp.log(1+sp.sqrt(x))),
    ("T7 ∫x²√(x³+1) dx", x**2*sp.sqrt(x**3+1), sp.Rational(2,9)*(x**3+1)**sp.Rational(3,2)),
]
for name, f, F in T:
    check(name, sp.simplify(sp.diff(F, x) - f) == 0)

# T8 定积分 ∫_0^1 x/(1+x²)² dx = 1/4
I8 = sp.integrate(x/(1+x**2)**2, (x, 0, 1))
check("T8 ∫₀¹x/(1+x²)² dx", sp.simplify(I8 - sp.Rational(1,4)) == 0, f"I={I8}")

# ---------- 中间步骤：补系数判据 ----------
# ∫x e^{x²} dx: x dx = du/2, u=x² → (1/2)e^{x²}
check("补系数判据 ∫x e^{x²}=(1/2)e^{x²}", sp.simplify(sp.diff(sp.exp(x**2)/2, x) - x*sp.exp(x**2)) == 0)

print(f"\nTOTAL {ok}/{ok+fail} PASS")
