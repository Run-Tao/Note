"""定积分讲义（第4讲）验算：sympy 符号反导数 + mpmath 数值定积分双重复核。
题面来源：_transcribe/ 真题抄录 + Paul's Online Math Notes Section 5.7。
原则：先修判据再判答案；含 Abs 的用显式分段，不让 sympy 卡在 Piecewise。
"""
import sympy as sp
from mpmath import mp
mp.dps = 30

ok = fail = 0
def chk(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"PASS {name} {detail}")
    else:
        fail += 1
        print(f"FAIL {name} {detail}")

x = sp.symbols('x', real=True)

def num_int(name, f, pts, expected, tol=1e-10):
    val = mp.quad(f, pts)
    chk(name, abs(val - expected) < tol,
        f"数值={mp.nstr(val,15)}, 期望={mp.nstr(expected,15)}, 差={mp.nstr(abs(val-expected),6)}")

def antideriv(name, f_expr, F_expr, var=x):
    chk(name, sp.simplify(sp.diff(F_expr, var) - f_expr) == 0,
        f"F'={sp.simplify(sp.diff(F_expr,var))}")

print("=== 一、真题例题（答案 + 关键中间步） ===")

# E1 11-12 Q13 ∫_0^π x sinx/(1+sin^2 x) dx = π/√2 ln(1+√2)  [对称配凑]
f = lambda t: t*sp.sin(t)/(1+sp.sin(t)**2) if False else None  # 占位
num_int("E1 11-12Q13 对称配凑", lambda t: t*mp.sin(t)/(1+mp.sin(t)**2),
        [0, mp.pi/2, mp.pi], mp.pi/mp.sqrt(2)*mp.log(1+mp.sqrt(2)))
# 中间步：∫_0^π sinx/(1+sin^2x) dx = √2 ln(1+√2)
num_int("E1 中间步 ∫g", lambda t: mp.sin(t)/(1+mp.sin(t)**2),
        [0, mp.pi/2, mp.pi], mp.sqrt(2)*mp.log(1+mp.sqrt(2)))
# u=cosx: ∫_{-1}^{1} du/(2-u^2) = √2 ln(1+√2)
u = sp.symbols('u')
Fu = 1/(2*sp.sqrt(2))*sp.log((sp.sqrt(2)+u)/(sp.sqrt(2)-u))
antideriv("E1 u代换反导数 dF/du=1/(2-u^2)", 1/(2-u**2), Fu, u)
chk("E1 中间步 [-1,1] 代入",
    abs(float((Fu.subs(u,1)-Fu.subs(u,-1)) - sp.sqrt(2)*sp.log(1+sp.sqrt(2)))) < 1e-10)

# E2 11-12 Q14 ∫_0^1 arctan√x dx = π/2 - 1  [换元+分部]
num_int("E2 11-12Q14 换元+分部", lambda t: mp.atan(mp.sqrt(t)),
        [0, 1], mp.pi/2 - 1)
# 中间步 2∫_0^1 t arctan t dt = π/2-1
num_int("E2 中间步 2∫t·arctan t", lambda t: 2*t*mp.atan(t), [0,1], mp.pi/2-1)
Farctan = sp.Rational(1,2)*x**2*sp.atan(x) - sp.Rational(1,2)*x + sp.Rational(1,2)*sp.atan(x)
antideriv("E2 反导数 ∫t arctan t dt", x*sp.atan(x), sp.Rational(1,2)*x**2*sp.atan(x)-x/2+sp.atan(x)/2)

# E3 20-21 Q13 ∫_{-1}^1 2x^4√(1-x^2) dx = π/8  [偶函数+Wallis]
num_int("E3 20-21Q13 偶函数", lambda t: 2*t**4*mp.sqrt(1-t**2), [-1,0,1], mp.pi/8)
num_int("E3 中间步 4∫_0^1 x^4√(1-x^2)", lambda t: 4*t**4*mp.sqrt(1-t**2), [0,1], mp.pi/8)
# Wallis ∫_0^{π/2} sin^4 t cos^2 t dt = π/32
num_int("E3 Wallis ∫sin^4cos^2", lambda t: mp.sin(t)**4*mp.cos(t)**2,
        [0, mp.pi/2], mp.pi/32)

# E4 13-14 Q13 ∫_0^1 arcsin x^{1/3} dx = π/2 - 2/3  [换元+分部]
num_int("E4 13-14Q13", lambda t: mp.asin(t**(mp.mpf(1)/3)), [0,1], mp.pi/2 - mp.mpf(2)/3)
num_int("E4 中间步 3∫_0^1 t^2 arcsin t", lambda t: 3*t**2*mp.asin(t), [0,1], mp.pi/2-mp.mpf(2)/3)
num_int("E4 中间步 ∫_0^1 t^3/√(1-t^2)", lambda t: t**3/mp.sqrt(1-t**2), [0,1], mp.mpf(2)/3)

# E5 13-14 Q14 ∫_0^{-ln2} √(1-e^{2x}) dx = √3/2 - ln(2+√3)  [上限为负]
num_int("E5 13-14Q14 上限为负", lambda t: mp.sqrt(1-mp.e**(2*t)),
        [0, -mp.log(2)], mp.sqrt(3)/2 - mp.log(2+mp.sqrt(3)))
# t=√(1-e^{2x}): ∫_0^{√3/2} t^2/(t^2-1) dt
num_int("E5 中间步 ∫t^2/(t^2-1)", lambda t: t**2/(t**2-1),
        [0, mp.sqrt(3)/2], mp.sqrt(3)/2 - mp.log(2+mp.sqrt(3)))

# E6 25-26 Q12 ∫_{3√2/4}^{√2} dx/(x^2√(x^2-1)) = √2/2 - 1/3  [三角代换+倒代换]
num_int("E6 25-26Q12 三角代换", lambda t: 1/(t**2*mp.sqrt(t**2-1)),
        [3*mp.sqrt(2)/4, mp.sqrt(2)], mp.sqrt(2)/2 - mp.mpf(1)/3)
Fsec = sp.sqrt(x**2-1)/x  # d/dx = 1/(x^2 sqrt(x^2-1))  （11-30 已验）
antideriv("E6 反导数 √(x^2-1)/x", 1/(x**2*sp.sqrt(x**2-1)), Fsec)

# E7 15-16 Q12 ∫_0^2 (2x+1)√(2x-x^2) dx = 3π/2  [配方三角代换]
num_int("E7 15-16Q12 配方", lambda t: (2*t+1)*mp.sqrt(2*t-t**2),
        [0,1,2], 3*mp.pi/2)

# E8 14-15 Q12 ∫_0^4 (3/4)x^2√(4x-x^2) dx = 15π/2
num_int("E8 14-15Q12 配方", lambda t: mp.mpf(3)/4*t**2*mp.sqrt(4*t-t**2),
        [0,2,4], 15*mp.pi/2)

# E9 16-17 Q13 ∫_0^π x/(1+|cos x|) dx = π  [对称配凑+绝对值]
num_int("E9 16-17Q13 对称配凑", lambda t: t/(1+abs(mp.cos(t))),
        [0, mp.pi/2, mp.pi], mp.pi)
# 中间步 ∫_0^π dx/(1+|cos x|) = 2∫_0^{π/2} dx/(1+cos x) = 2
num_int("E9 中间步 ∫dx/(1+|cos|)", lambda t: 1/(1+abs(mp.cos(t))),
        [0, mp.pi/2, mp.pi], 2)

# E10 17-18 Q7 ∫_{-1}^1 (6^x-1)/(3^x+2^x) dx  [对称配凑]
# 换 t=2^x, 6^x=(2·3)^x; 已知答案 0（被积函数 f(-x)=-f(x)? 验证）
num_int("E10 17-18Q7 对称配凑", lambda t: (6**t-1)/(3**t+2**t), [-1,0,1], 0)

print("=== 二、网题（Paul's Notes Section 5.7） ===")

# W1 Prob17 ∫_3^6 |2x-10| dx = 5 （官方解答页已核对）
num_int("W1 Prob17 |2x-10|", lambda t: abs(2*t-10), [3,5,6], 5)
# 分段验证 ∫_3^5 -(2x-10) + ∫_5^6 (2x-10) = 4+1
chk("W1 分段 4+1=5", abs(float(sp.integrate(-(2*x-10),(x,3,5)) + sp.integrate(2*x-10,(x,5,6))) - 5) < 1e-12)

# W2 Prob13 ∫_0^2 (e^x + 1/(x^2+1)) dx = e^2-1+arctan2
num_int("W2 Prob13", lambda t: mp.e**t + 1/(t**2+1), [0,2], mp.e**2-1+mp.atan(2))
antideriv("W2 反导数 e^x+arctan x", sp.exp(x)+1/(1+x**2), sp.exp(x)+sp.atan(x))

# W3 Prob15 ∫_0^4 f(t)dt, f=1-3t^2 (t≤1), 2t (t>1) = 15
f15 = lambda t: (1-3*t**2) if t <= 1 else (2*t)
num_int("W3 Prob15 分段函数", f15, [0,1,4], 15)
chk("W3 分段 0+15=15",
    abs(float(sp.integrate(1-3*x**2,(x,0,1)) + sp.integrate(2*x,(x,1,4))) - 15) < 1e-12)

print("=== 三、限时卷 8 题 ===")
# T1 ∫_0^π x sin x dx = π
num_int("T1 ∫x sinx", lambda t: t*mp.sin(t), [0,mp.pi], mp.pi)
antideriv("T1 反导数 -xcosx+sinx", x*sp.sin(x), -x*sp.cos(x)+sp.sin(x))
# T2 ∫_0^1 x^2√(1-x) dx = 16/105
num_int("T2 ∫x^2√(1-x)", lambda t: t**2*mp.sqrt(1-t), [0,1], mp.mpf(16)/105)
# T3 ∫_1^e dx/x = 1
num_int("T3 ∫dx/x", lambda t: 1/t, [1,mp.e], 1)
# T4 ∫_0^π sin^2 x dx = π/2
num_int("T4 ∫sin^2", lambda t: mp.sin(t)**2, [0,mp.pi], mp.pi/2)
# T5 ∫_{-1}^1 x^3 e^{x^2} dx = 0 (奇函数)
num_int("T5 奇函数", lambda t: t**3*mp.e**(t**2), [-1,0,1], 0)
# T6 ∫_0^{π/2} sinx cosx dx = 1/2
num_int("T6 ∫sin cos", lambda t: mp.sin(t)*mp.cos(t), [0,mp.pi/2], mp.mpf(1)/2)
# T7 ∫_0^2 |x-1| dx = 1
num_int("T7 ∫|x-1|", lambda t: abs(t-1), [0,1,2], 1)
# T8 ∫_0^π x cos x dx = -2
num_int("T8 ∫x cosx", lambda t: t*mp.cos(t), [0,mp.pi], -2)

print("=== 四、几何应用：面积与旋转体（08-09 Q18 原型） ===")
# D: y=x^2 与 y=sin(πx/2) 在 [0,1] 围成
# S = 2/π - 1/3
num_int("G1 面积 ∫(sin(πx/2)-x^2)", lambda t: mp.sin(mp.pi*t/2)-t**2,
        [0,1], 2/mp.pi-mp.mpf(1)/3)
# V = π∫_0^1[(1-x^2)^2 - (1-sin(πx/2))^2] dx = 4 - 29π/30
num_int("G2 旋转体 π∫垫圈", lambda t: mp.pi*((1-t**2)**2-(1-mp.sin(mp.pi*t/2))**2),
        [0,1], 4-29*mp.pi/30)

print(f"\nTOTAL {ok}/{ok+fail} PASS")
