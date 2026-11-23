# -*- coding: utf-8 -*-
"""期末几何题 8 分专题 · 空间解析几何结论复核。

依据：2023-24 / 2024-25 / 25-26 期末卷几何题（第 11 题，8 分，3/3 必考）。
用法：/d/anaconda3/python _verify_geometry_handout.py
"""
from __future__ import annotations

import os
import sys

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


def dot(u, v):
    return sp.simplify(sum(a*b for a, b in zip(u, v)))


def cross(u, v):
    return sp.Matrix(u).cross(sp.Matrix(v))


def norm2(v):
    return sp.simplify(dot(v, v))


def main() -> int:
    print('=== A. 2023-24：点关于平面对称 ===')
    # P(2,1,0)，平面 x - y + 2z - 7 = 0，法向量 n=(1,-1,2)
    P = sp.Matrix([2, 1, 0])
    n = sp.Matrix([1, -1, 2])
    d0 = sp.simplify((dot(n, P) - 7) / norm2(n))   # (Ax0+By0+Cz0+D)/|n|^2
    chk('23-24 参数 lambda = (n·P-7)/|n|^2 = -1', d0, -1)
    M = sp.simplify(P - 2*d0*n)                     # 对称点 = P - 2·lambda·n
    chk('23-24 对称点 x=4', M[0], 4)
    chk('23-24 对称点 y=-1', M[1], -1)
    chk('23-24 对称点 z=4', M[2], 4)
    # 验证：中点在平面上 + PM 垂直平面
    mid = sp.simplify((P + M)/2)
    chk('23-24 中点在平面上', dot(n, mid) - 7, 0)
    PM = sp.simplify(M - P)
    chk('23-24 PM 平行法向量（叉积为 0）', list(cross(PM, n)), [0, 0, 0])
    chk('23-24 点面距离 = |lambda|·|n| = sqrt6', abs(d0)*sp.sqrt(norm2(n)), sp.sqrt(6))

    print('\n=== B. 2024-25：点到两平面交线的距离 ===')
    # 两平面 x-y+z-3=0 与 2x+y-z-3=0 的交线，点 Q(1,-1,3)
    Q = sp.Matrix([1, -1, 3])
    n1, n2 = sp.Matrix([1, -1, 1]), sp.Matrix([2, 1, -1])
    s = sp.simplify(n1.cross(n2))
    chk('24-25 交线方向向量 s = n1×n2', list(s), [0, 3, 3])
    # 交线上一点：令 z=0，解 x-y-3=0, 2x+y-3=0
    x0, y0 = sp.symbols('x0 y0')
    sol = sp.solve([x0-y0-3, 2*x0+y0-3], [x0, y0], dict=True)[0]
    Q0 = sp.Matrix([sol[x0], sol[y0], 0])
    chk('24-25 交线上一点 Q0=(2,-1,0)', list(Q0), [2, -1, 0])
    # 距离 = |(Q-Q0)×s| / |s|
    cross_v = sp.simplify((Q-Q0).cross(s))
    dist = sp.sqrt(norm2(cross_v)) / sp.sqrt(norm2(s))
    chk('24-25 距离平方 = 11/2（答案册 sqrt22/2）',
        sp.simplify(dist**2), sp.Rational(11, 2))
    chk('24-25 距离 = sqrt22/2', sp.simplify(dist - sp.sqrt(22)/2), 0)
    chk('24-25 距离数值 2.345208', round(float(dist), 6), 2.345208, tol=1e-6)

    print('\n=== C. 2025-26：过定点、与 l1 垂直且与平面平行 ===')
    # l1: (x-1)/1 = (y-2)/(-2) = (z-1)/1，方向向量 a=(1,-2,1)
    # 平面 pi: x-3y+z-2=0，法向量 n=(1,-3,1)
    a = sp.Matrix([1, -2, 1])
    n3 = sp.Matrix([1, -3, 1])
    s3 = sp.simplify(a.cross(n3))
    chk('25-26 所求方向 s = a×n', list(s3), [1, 0, -1])
    chk('25-26 s⊥a', dot(s3, a), 0)
    chk('25-26 s⊥n（故平行平面）', dot(s3, n3), 0)
    # 同型：过 M0(1,2,-3) 且与两平面平行的直线（23-24 答案册选择题第3题）
    m1, m2 = sp.Matrix([1, -2, 1]), sp.Matrix([1, 0, 2])
    s4 = sp.simplify(m1.cross(m2))
    chk('同型：两平面法向量叉积 = (-4,-1,2)', list(s4), [-4, -1, 2])

    print('\n=== D. 通用公式自洽性（避免记错）===')
    # 直线夹角取锐角，用 |cos|；直线与平面夹角 sin = |s·n|/(|s||n|)
    s5, n5 = sp.Matrix([1, 3, 5]), sp.Matrix([1, -2, 2])
    sin_theta = sp.Abs(dot(s5, n5)) / (sp.sqrt(norm2(s5))*sp.sqrt(norm2(n5)))
    chk('线面夹角 sin = |5|/(sqrt35·3)', sp.simplify(sin_theta), sp.Rational(5, 3)/sp.sqrt(35))
    chk('线面夹角 sin 数值 0.2817', round(float(sin_theta), 4), 0.2817, tol=1e-4)

    print('\n=== E. 讲义自测三题 ===')
    # 自测1：A(1,0,-2) 关于 2x-y+3z-1=0 对称
    A = sp.Matrix([1, 0, -2]); nA = sp.Matrix([2, -1, 3])
    tA = sp.simplify((dot(nA, A)-1)/norm2(nA))
    A2 = sp.simplify(A-2*tA*nA)
    chk('自测1 对称点 x=17/7', A2[0], sp.Rational(17, 7))
    chk('自测1 对称点 y=-5/7', A2[1], -sp.Rational(5, 7))
    chk('自测1 对称点 z=1/7', A2[2], sp.Rational(1, 7))
    chk('自测1 中点在平面上', dot(nA, (A+A2)/2)-1, 0)

    # 自测2：B(0,1,2) 到 (x-1)/1 = y/(-1) = (z+1)/2
    B = sp.Matrix([0, 1, 2]); P0 = sp.Matrix([1, 0, -1]); sB = sp.Matrix([1, -1, 2])
    cvB = sp.simplify((B-P0).cross(sB))
    dB = sp.sqrt(norm2(cvB))/sp.sqrt(norm2(sB))
    chk('自测2 距离 d=5sqrt3/3', sp.simplify(dB-5*sp.sqrt(3)/3), 0)
    chk('自测2 距离数值 2.886751', round(float(dB), 6), 2.886751, tol=1e-6)

    # 自测3：过原点，垂直 a=(1,2,3)，平行平面 x+y+z=1
    aB = sp.Matrix([1, 2, 3]); nB = sp.Matrix([1, 1, 1])
    sC = sp.simplify(aB.cross(nB))
    chk('自测3 方向 = (-1,2,-1)', list(sC), [-1, 2, -1])
    chk('自测3 s⊥a', dot(sC, aB), 0)
    chk('自测3 s⊥n', dot(sC, nB), 0)

    return 0 if summary() else 1


if __name__ == '__main__':
    raise SystemExit(main())
