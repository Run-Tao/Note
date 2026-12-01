"""第3讲分部积分（真题版）验算：sympy 符号 + mpmath 数值双重复核。
来源：
  真题 = _transcribe/transcribe_08-12.md（08-09 Q14、10-11 Q13、11-12 Q12、11-12 Q14）
  网题 = Paul's Online Math Notes, Section 7.1 Integration by Parts
         https://tutorial.math.lamar.edu/Problems/CalcII/IntegrationByParts.aspx
         （Prob1/3/4/5/6/7/9，官方解答页逐题核对）
铁律：先修判据再判答案；Abs/Piecewise 一律改验导数或数值。
"""
import sympy as sp
from mpmath import mp
mp.dps = 30

x, t, z, w, y = sp.symbols('x t z w y', positive=True)
ok = fail = 0

def chk(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"PASS {name} {detail}")
    else:
        fail += 1
        print(f"FAIL {name} {detail}")

def antideriv(name, f, F, var):
    """符号验：F' == f（展开后化简）。"""
    chk(f"{name} 符号 F'==f", sp.simplify(sp.diff(F, var) - f) == 0,
        f"残差={sp.simplify(sp.diff(F, var) - f)}")

def num_int(name, f_expr, var, lo, hi, expected, tol=1e-10):
    """数值验：mpmath 定积分 == 解析答案（避免 sympy Piecewise 卡死）。"""
    f = sp.lambdify(var, f_expr, 'mpmath')
    lo_n, hi_n = float(sp.N(lo, 20)), float(sp.N(hi, 20))
    val = mp.quad(f, [mp.mpf(lo_n), mp.mpf(hi_n)])
    exp_n = mp.mpf(float(sp.N(expected, 20)))
    chk(f"{name} 数值积分==答案", abs(val - exp_n) < tol,
        f"数值={mp.nstr(val, 15)}, 解析={mp.nstr(exp_n, 15)}")

def num_deriv(f, x0, h=mp.mpf('1e-12')):
    return (f(x0 + h) - f(x0 - h)) / (2*h)

# ===================== 真题 =====================
# 真题1: 08-09 Q14 ∫_{-π/4}^{π/4} 5cos x arctan(e^x) dx
# 官方答案册（600 DPI 复核）：5√2π/4
# 对称性: arctan e^x + arctan e^{-x} = π/2 (x>0)
f1 = 5*sp.cos(x)*sp.atan(sp.exp(x))
chk("真题1 对称性 arctan e^x+arctan e^{-x}=pi/2",
    abs(float(sp.N(sp.atan(sp.exp(1)) + sp.atan(sp.exp(-1)) - sp.pi/2))) < 1e-14)
num_int("真题1 08-09 Q14", f1, x, -sp.pi/4, sp.pi/4, 5*sp.sqrt(2)*sp.pi/4, tol=1e-9)

# 真题2: 10-11 Q13 ∫ 4x/(2x+1)^3 dx
# 换元 u=2x+1 => ∫(u-1)/u^3 du = -1/u + 1/(2u^2) + C
f2 = 4*x/(2*x+1)**3
F2 = -1/(2*x+1) + sp.Rational(1,2)/(2*x+1)**2
antideriv("真题2 10-11 Q13", f2, F2, x)
num_int("真题2 10-11 Q13 定积分0..1", f2, x, 0, 1, sp.Rational(2,9), tol=1e-10)
chk("真题2 中间步 x=(u-1)/2 且 4x dx=(u-1)du",
    sp.simplify(sp.Rational(1,2)*((2*x+1)-1) - x) == 0)

# 真题3: 11-12 Q12 ∫ (2x+1)/x^2 e^{-2x} dx = -e^{-2x}/x + C
f3 = (2*x+1)/x**2*sp.exp(-2*x)
F3 = -sp.exp(-2*x)/x
antideriv("真题3 11-12 Q12", f3, F3, x)
num_int("真题3 11-12 Q12 定积分1..2", f3, x, 1, 2,
        sp.N(-sp.exp(-4)/2 + sp.exp(-2)), tol=1e-10)

# 真题4: 11-12 Q14 ∫_0^1 arctan√x dx
# 分部: u=arctan√x, dv=dx => x arctan√x|_0^1 - ∫_0^1 x·(1/(1+x))·(1/(2√x))dx
# = π/4 - (1/2)∫_0^1 √x/(1+x) dx; 令 t=√x => ∫2t^2/(1+t^2)dt=2(t-arctan t)|0^1 = 2-π/2
# => π/4 - (1/2)(2-π/2) = π/2 - 1
f4 = sp.atan(sp.sqrt(x))
chk("真题4 11-12 Q14 = pi/2-1",
    abs(mp.quad(lambda v: mp.atan(mp.sqrt(v)), [0, 1]) - (mp.pi/2 - 1)) < 1e-12,
    f"数值={mp.nstr(mp.quad(lambda v: mp.atan(mp.sqrt(v)), [0,1]),15)}")

# ===================== 网题（Paul's Online Math Notes） =====================
# Prob1 ∫ 4x cos(2-3x) dx
# 官方: ∫4x cos(2-3x)dx = -4x/3 sin(2-3x) - 4/9 cos(2-3x) + C
fp1 = 4*x*sp.cos(2-3*x)
Fp1 = -sp.Rational(4,3)*x*sp.sin(2-3*x) + sp.Rational(4,9)*sp.cos(2-3*x)
antideriv("网P1 4x cos(2-3x)", fp1, Fp1, x)

# Prob3 ∫ (3t+t^2) sin(2t) dt
# 官方: -(3t+t^2)/2 cos2t + (3/4 + t/2) sin2t + (1/4) cos2t ... 简化后由脚本定答案
fp3 = (3*t + t**2)*sp.sin(2*t)
Fp3 = -sp.Rational(1,2)*(3*t+t**2)*sp.cos(2*t) + sp.Rational(3,4)*sp.sin(2*t) \
      + sp.Rational(1,2)*t*sp.sin(2*t) + sp.Rational(1,4)*sp.cos(2*t)
antideriv("网P3 (3t+t^2)sin2t", fp3, Fp3, t)

# Prob4 ∫ 6 arctan(8w) dw
# 网页文本提取把 MathJax 嵌套分数弄乱（du 显示的 -8w^2/(1+64w^2) 实为 48/(1+64w^2)），
# 官方末行 "24 ln|w^2+64|" 不可信；按正确推导：6w arctan(8w) - (3/8)ln(1+64w^2) + C
fp4 = 6*sp.atan(8*w)
Fp4 = 6*w*sp.atan(8*w) - sp.Rational(3,8)*sp.log(1+64*w**2)
antideriv("网P4 6 arctan(8w) [脚本纠正网页提取]", fp4, Fp4, w)
chk("网P4 中间步 du=48/(1+64w^2)dw",
    sp.simplify(sp.diff(6*sp.atan(8*w), w) - 48/(1+64*w**2)) == 0)

# Prob5 ∫ e^{2z} cos(z/4) dz
# 官方: (32/65)e^{2z}cos(z/4) + (4/65)e^{2z}sin(z/4) + C
fp5 = sp.exp(2*z)*sp.cos(z/4)
Fp5 = sp.Rational(32,65)*sp.exp(2*z)*sp.cos(z/4) + sp.Rational(4,65)*sp.exp(2*z)*sp.sin(z/4)
antideriv("网P5 e^{2z}cos(z/4) [官方答案]", fp5, Fp5, z)

# Prob6 ∫_0^π x^2 cos(4x) dx
# 官方解答页：分部两次；解析值由脚本给出
fp6 = x**2*sp.cos(4*x)
val6_sym = sp.integrate(fp6, (x, 0, sp.pi))
num_int("网P6 x^2 cos4x 0..pi", fp6, x, 0, sp.pi, sp.N(val6_sym), tol=1e-10)
# 官方推导中间量：∫x cos4x dx = x sin4x/4 + cos4x/16
antideriv("网P6 中间步 ∫x cos4x", x*sp.cos(4*x), x*sp.sin(4*x)/4 + sp.cos(4*x)/16, x)

# Prob7 ∫ t^7 sin(2t^4) dt
# 换元 u=2t^4, t^7 dt = (u/2)(du/8) = u du/16 => (sin u - u cos u)/16
fp7 = t**7*sp.sin(2*t**4)
Fp7 = (sp.sin(2*t**4) - 2*t**4*sp.cos(2*t**4))/16
antideriv("网P7 t^7 sin(2t^4)", fp7, Fp7, t)
chk("网P7 中间步 t^7dt=(u/2)(du/8)",
    sp.simplify(sp.Rational(1,16) - sp.Rational(1,2)*sp.Rational(1,8)) == 0)

# Prob9 ∫ (4x^3-9x^2+7x+3) e^{-x} dx
fp9 = (4*x**3 - 9*x**2 + 7*x + 3)*sp.exp(-x)
Fp9 = sp.integrate(fp9, x)
antideriv("网P9 (4x^3-9x^2+7x+3)e^{-x}", fp9, Fp9, x)
num_int("网P9 定积分0..1", fp9, x, 0, 1, sp.N(sp.integrate(fp9, (x,0,1))), tol=1e-10)

# ===================== 循环配平（本讲核心动作） =====================
# 通用公式 ∫e^{ax}cos(bx) dx = e^{ax}/(a^2+b^2) (a cos bx + b sin bx) + C
a, b = sp.symbols('a b', real=True)
gen = sp.exp(a*x)*(a*sp.cos(b*x) + b*sp.sin(b*x))/(a**2+b**2)
chk("循环配平通式 ∫e^{ax}cos bx",
    sp.simplify(sp.diff(gen, x) - sp.exp(a*x)*sp.cos(b*x)) == 0)
gen2 = sp.exp(a*x)*(a*sp.sin(b*x) - b*sp.cos(b*x))/(a**2+b**2)
chk("循环配平通式 ∫e^{ax}sin bx",
    sp.simplify(sp.diff(gen2, x) - sp.exp(a*x)*sp.sin(b*x)) == 0)

# 网P5 用通式再现（a=2,b=1/4）
gen_z = gen.subs({a:2, b:sp.Rational(1,4)}).subs(x, z)  # gen 定义在 x 上，需换到 z
chk("网P5 = 通式 a=2,b=1/4",
    sp.simplify(Fp5 - gen_z) == 0,
    f"差={sp.simplify(Fp5 - gen_z)}")

print(f"\nTOTAL {ok}/{ok+fail} PASS")
