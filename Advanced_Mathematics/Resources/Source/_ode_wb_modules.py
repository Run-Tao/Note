# -*- coding: utf-8 -*-
"""微分方程真题与分级题库 · 模块 1–7 数据（54 道 18 年交大期末真题 + 8 道梯度补题 = 62 题）。

全部题面经 18 套期末原卷 PNG 视觉核对；全部结论经 _verify_ode_workbook.py 180/180 PASS。
"""

MODULES = [
    # ============================================================
    # 模块 1：可分离变量 · 线性代换 · 一阶齐次
    # ============================================================
    {
        'key': 'M1',
        'title': r"模块一 · 一阶可分离变量、线性代换与一阶齐次方程",
        'toc_title': '模块一 · 一阶可分离变量、线性代换与一阶齐次方程',
        'ref_sec': r"12-20 重构版 \S 2.1--\S 2.2",
        'brief': r"先判能否直接分离变量；遇 $ax+by+c$ 整体设 $u$；分子分母同次令 $u=y/x$。注意零解与显式分支定义域。",
        'gate': r"共 7 题（4 真题 + 3 补题），建议限时 30 分钟；对 6 题以上过关。失分点集中在「绝对值与符号」「$u=y/x$ 代数化简」的，回炉 12-20 重构版 \S 2.1--\S 2.2。",
        'problems': [
            {
                'code': '1.1',
                'src': r"补题 · 基础热身（可分离变量）",
                'star': 0,
                'tag': '可分离变量 + 分部积分',
                'stmt': r"求微分方程 $y'=\ee^{x-y}(1+x)$ 满足初始条件 $y(0)=0$ 的特解。",
                'ans': r"y=\ln(x\ee^x+1)\quad(x\ee^x>-1)",
                'sol': (
                    r"把右端拆成 $\ee^x\ee^{-y}(1+x)$，分离变量得 $\ee^y\,\D y=(1+x)\ee^x\,\D x$。"
                    r"两边积分：左边为 $\ee^y$；右边用分部积分 $\int(1+x)\ee^x\,\D x=\int\ee^x\,\D x+\int x\,\D(\ee^x)=\ee^x+x\ee^x-\ee^x+C=x\ee^x+C$。"
                    r"故 $\ee^y=x\ee^x+C$。代入 $y(0)=0$ 得 $1=0+C\Rightarrow C=1$，从而 $\ee^y=x\ee^x+1$，取对数得 $y=\ln(x\ee^x+1)$。"
                ),
                'tip': r"先用指数法则把 $\ee^{x-y}$ 拆开，不要被混合指数吓住；右端积分恰好凑出 $(x\ee^x)'=(1+x)\ee^x$。",
            },
            {
                'code': '1.2',
                'src': r"12--13 Q9 · 填空 3 分",
                'star': 1,
                'tag': '可分离变量初值',
                'stmt': r"微分方程 $yy'-\ee^{y^2-2x}=0$ 满足初始条件 $y(2)=2$ 的特解为 \blank[2.6cm]。",
                'ans': r"y=\sqrt{2x}\quad(x>0)",
                'sol': (
                    r"改写为 $y\dfrac{\D y}{\D x}=\ee^{y^2}\ee^{-2x}$，分离变量得 $y\ee^{-y^2}\,\D y=\ee^{-2x}\,\D x$。"
                    r"两边积分：$-\dfrac12\ee^{-y^2}=-\dfrac12\ee^{-2x}+C_1$，即 $\ee^{-y^2}-\ee^{-2x}=C$。"
                    r"代入 $y(2)=2$ 得 $C=\ee^{-4}-\ee^{-4}=0$，故 $\ee^{-y^2}=\ee^{-2x}\Rightarrow y^2=2x$。"
                    r"由初值 $y(2)=2>0$ 取正支，得 $y=\sqrt{2x}$（$x>0$）。"
                ),
                'tip': r"\textbf{民间参考答案勘误}：12--13 答案册 p4 误把 $\ee^{-2x}\,\D x$ 抄成 $\ee^{2x}\,\D x$，算出错误结果 $\ee^{2x}+\ee^{-y^2}=\ee^4+\ee^{-4}$；SymPy 与数值验算确认正确特解为 $y=\sqrt{2x}$。",
            },
            {
                'code': '1.3',
                'src': r"22--23 Q7 · 单选 2 分（五选一）",
                'star': 1,
                'tag': 'Logistic 型可分离（兼伯努利）',
                'stmt': r"已知函数 $y=y(t)$ 满足微分方程 $y'=y\!\left(\dfrac12 y-1\right)$，且 $y(0)=\dfrac25$，则 $y(t)=$（\quad）",
                'choices': [
                    r"$\dfrac{4}{6\ee^t+4}$",
                    r"$\dfrac{4}{7\ee^t+3}$",
                    r"$\dfrac{2\ee^{-t}}{5}$",
                    r"$\dfrac{4}{8\ee^t+2}$",
                    r"$\dfrac{4}{9\ee^t+1}$",
                ],
                'choices_cols': 3,
                'ans': r"\text{D，即 } y(t)=\frac{4}{8\ee^t+2}",
                'sol': (
                    r"当 $y\ne 0,2$ 时分离变量：$\dfrac{2\,\D y}{y(y-2)}=\D t$。部分分式拆分得 "
                    r"$\left(\dfrac{1}{y-2}-\dfrac{1}{y}\right)\D y=\D t$，积分得 $\ln\abs{\dfrac{y-2}{y}}=t+C_1$，"
                    r"即 $\dfrac{y-2}{y}=C\ee^t$。代入 $t=0,\ y=\dfrac25$ 得 $C=\dfrac{2/5-2}{2/5}=-4$，"
                    r"故 $1-\dfrac2y=-4\ee^t\Rightarrow \dfrac2y=1+4\ee^t\Rightarrow y(t)=\dfrac{2}{1+4\ee^t}=\dfrac{4}{8\ee^t+2}$，选 D。"
                ),
                'tip': r"也可把方程看成伯努利方程 $y'+y=\frac12 y^2$，令 $z=1/y$ 化为一阶线性 $z'-z=-\frac12$，免去部分分式拆项。",
            },
            {
                'code': '1.4',
                'src': r"补题 · 线性代换化可分离",
                'star': 1,
                'tag': '线性整体代换 $u=x+y$',
                'stmt': r"求微分方程 $y'=\dfrac{x+y-1}{x+y+1}$ 满足初始条件 $y(0)=1$ 的特解（隐式表示即可）。",
                'ans': r"y-x+\ln\abs{x+y}=1",
                'sol': (
                    r"分子分母都以 $x+y$ 出现，令 $u=x+y$，则 $u'=1+y'=1+\dfrac{u-1}{u+1}=\dfrac{2u}{u+1}$。"
                    r"检查零解：$u\equiv 0$（即 $y=-x$）满足方程，但不满足 $y(0)=1$。"
                    r"当 $u\ne 0$ 时分离变量：$\dfrac{u+1}{u}\,\D u=2\,\D x\Rightarrow \left(1+\dfrac1u\right)\D u=2\,\D x$。"
                    r"积分得 $u+\ln\abs{u}=2x+C$，回代 $u=x+y$ 得 $x+y+\ln\abs{x+y}=2x+C$，整理为 $y-x+\ln\abs{x+y}=C$。"
                    r"代入 $x=0,\ y=1$ 得 $C=1$，故所求特解为 $y-x+\ln\abs{x+y}=1$。"
                ),
                'tip': r"右端只含同一线性组合 $ax+by$ 时，不要硬套一阶齐次，直接令 $u=ax+by$ 两行变分离。",
            },
            {
                'code': '1.5',
                'src': r"14--15 Q10 · 填空 3 分",
                'star': 1,
                'tag': '线性整体代换 $u=x+y$',
                'stmt': r"微分方程 $x\,\D y+[(y+x)^2+x]\,\D x=0$ 的通解为 \blank[3.0cm]。",
                'ans': r"-\frac{1}{x+y}+\ln\abs{x}=C\quad(\text{另含特解 }x+y=0)",
                'sol': (
                    r"把 $x\,\D y+x\,\D x$ 合并为 $x\,\D(x+y)$，原方程立刻变为 $x\,\D(x+y)+(x+y)^2\,\D x=0$。"
                    r"令 $u=x+y$，得 $x\,\D u+u^2\,\D x=0$。当 $u\ne 0,\ x\ne 0$ 时分离变量："
                    r"$\dfrac{\D u}{u^2}=-\dfrac{\D x}{x}$，两边积分得 $-\dfrac1u=-\ln\abs{x}+C_1$，"
                    r"即 $-\dfrac{1}{x+y}+\ln\abs{x}=C$（此外 $x+y=0$ 与 $x=0$ 亦满足原微分形式）。"
                ),
                'tip': r"看到 $x\,\D y+x\,\D x$ 与 $(y+x)^2$ 同时出现，合并成 $x\,\D(x+y)$ 一步到位。",
            },
            {
                'code': '1.6',
                'src': r"补题 · 基础热身（一阶齐次）",
                'star': 1,
                'tag': '一阶齐次 $u=y/x$',
                'stmt': r"求微分方程 $x^2y'=y^2+xy+x^2$（$x>0$）满足初始条件 $y(1)=1$ 的特解。",
                'ans': r"y=x\tan\!\left(\ln x+\frac{\pi}{4}\right)\quad(\ee^{-3\pi/4}<x<\ee^{\pi/4})",
                'sol': (
                    r"两边同除以 $x^2$ 得 $y'=\left(\dfrac{y}{x}\right)^2+\dfrac{y}{x}+1$，为一阶齐次方程。"
                    r"令 $u=\dfrac{y}{x}$，则 $y'=u+xu'$，代入得 $u+xu'=u^2+u+1\Rightarrow xu'=u^2+1$。"
                    r"分离变量 $\dfrac{\D u}{1+u^2}=\dfrac{\D x}{x}$，积分得 $\arctan u=\ln x+C$（$x>0$）。"
                    r"代入 $x=1,\ y=1\Rightarrow u(1)=1$，得 $C=\arctan 1=\dfrac{\pi}{4}$。"
                    r"故 $u=\tan\!\left(\ln x+\dfrac{\pi}{4}\right)$，回代得 $y=x\tan\!\left(\ln x+\dfrac{\pi}{4}\right)$。"
                ),
                'tip': r"齐次换元后 $u$ 项恰好消掉；解出 $\tan$ 后别忘注明保证 $\ln x+\frac{\pi}{4}\in(-\frac{\pi}{2},\frac{\pi}{2})$ 的定义域。",
            },
            {
                'code': '1.7',
                'src': r"25--26 Q16 · 解答 8 分（同 12-20 讲义）",
                'star': 2,
                'tag': '一阶齐次初值',
                'stmt': r"求微分方程 $\dfrac{\D y}{\D x}=\dfrac{x^2+2y^2}{xy}$ 满足初值条件 $y(1)=1$ 的解。",
                'ans': r"x^2+y^2=2x^4\quad\left(\text{显式：}y=x\sqrt{2x^2-1},\ x>\frac{\sqrt{2}}{2}\right)",
                'sol': (
                    r"方程右端分子分母均为二次齐次式，令 $u=\dfrac{y}{x}$，则 $u+xu'=\dfrac{1+2u^2}{u}=2u+\dfrac1u$，"
                    r"移项得 $xu'=u+\dfrac1u=\dfrac{u^2+1}{u}$。分离变量 $\dfrac{u\,\D u}{u^2+1}=\dfrac{\D x}{x}$，"
                    r"两边积分得 $\dfrac12\ln(u^2+1)=\ln\abs{x}+C_1$，整理为 $u^2+1=Cx^2$，回代 $u=y/x$ 得 $x^2+y^2=Cx^4$。"
                    r"代入 $x=1,\ y=1$ 得 $1+1=C\Rightarrow C=2$，故 $x^2+y^2=2x^4$，结合 $y(1)=1>0$ 显式为 $y=x\sqrt{2x^2-1}$（$x>\frac{\sqrt{2}}{2}$）。"
                ),
                'tip': r"警惕两处易跳步点：① $\frac{1+2u^2}{u}=2u+\frac1u$ 不是 $u+\frac1u$；② $\int\frac{u}{u^2+1}\D u=\frac12\ln(u^2+1)$ 别漏 $\frac12$。",
            },
        ],
    },

    # ============================================================
    # 模块 2：一阶线性微分方程（含反视 x(y)）与伯努利方程
    # ============================================================
    {
        'key': 'M2',
        'title': r"模块二 · 一阶线性微分方程（含反视 $x(y)$）与伯努利方程",
        'toc_title': '模块二 · 一阶线性微分方程（含反视 x(y)）与伯努利方程',
        'ref_sec': r"12-20 重构版 \S 2.3--\S 2.4",
        'brief': r"18 套真题里「把 $x$ 视为 $y$ 的函数」化一阶线性连考 5 次（全在填空题！）。标准一阶线性先化首一再乘 $\mu=\ee^{\int P\D x}$；伯努利同除 $y^n$ 令 $z=y^{1-n}$。",
        'gate': r"共 11 题（10 真题 + 1 补题），建议限时 45 分钟；对 9 题以上过关。看到 $y'=\frac{y}{x+\dots}$ 反应不过来倒过来看 $\frac{\D x}{\D y}$ 的，集中重刷 2.4--2.8。",
        'problems': [
            {
                'code': '2.1',
                'src': r"补题 · 基础热身（一阶线性先化首一）",
                'star': 0,
                'tag': '一阶线性初值',
                'stmt': r"求微分方程 $xy'+2y=\cos x$（$x>0$）满足初始条件 $y(\pi)=0$ 的特解。",
                'ans': r"y=\frac{x\sin x+\cos x+1}{x^2}\quad(x>0)",
                'sol': (
                    r"先除以 $x$ 化首一标准形：$y'+\dfrac2x y=\dfrac{\cos x}{x}$。"
                    r"积分因子 $\mu=\ee^{\int\frac2x\D x}=x^2$（$x>0$），方程两边同乘 $x^2$ 得 $(x^2y)'=x\cos x$。"
                    r"右端分部积分：$\int x\cos x\,\D x=x\sin x-\int\sin x\,\D x=x\sin x+\cos x+C$。"
                    r"故 $x^2y=x\sin x+\cos x+C$。代入 $x=\pi,\ y=0$ 得 $0=0+(-1)+C\Rightarrow C=1$，"
                    r"从而 $y=\dfrac{x\sin x+\cos x+1}{x^2}$。"
                ),
                'tip': r"也可以直接观察左边 $x(xy'+2y)=x^2y'+2xy=(x^2y)'$，但稳妥习惯永远是先化首一再算 $\mu$。",
            },
            {
                'code': '2.2',
                'src': r"11--12 Q9 · 填空 3 分",
                'star': 1,
                'tag': '一阶线性初值',
                'stmt': r"微分方程 $y'+y=\ee^{-x}\cos x$ 满足条件 $y(0)=1$ 的特解为 \blank[2.8cm]。",
                'ans': r"y=\ee^{-x}(1+\sin x)",
                'sol': (
                    r"这里 $P(x)=1$，积分因子 $\mu=\ee^x$。两边同乘 $\ee^x$ 得 $(\ee^x y)'=\cos x$，"
                    r"两边积分得 $\ee^x y=\sin x+C$。代入 $y(0)=1$ 得 $1=0+C\Rightarrow C=1$，故 $y=\ee^{-x}(1+\sin x)$。"
                ),
                'tip': r"乘完积分因子右端 $\ee^x\cdot\ee^{-x}$ 恰好抵消，15 秒心算即可完成。",
            },
            {
                'code': '2.3',
                'src': r"25--26 Q8 · 填空 3 分（同 12-20 讲义）",
                'star': 1,
                'tag': '一阶线性通解',
                'stmt': r"微分方程 $y'+y\tan x=\cos x$ 的通解为 \blank[2.8cm]。",
                'ans': r"y=(x+C)\cos x",
                'sol': (
                    r"$P(x)=\tan x$，$\int\tan x\,\D x=-\ln\abs{\cos x}$，取积分因子 $\mu=\dfrac{1}{\cos x}=\sec x$。"
                    r"两边同乘 $\sec x$ 得 $(y\sec x)'=\sec x\cdot\cos x=1$，积分得 $y\sec x=x+C$，故 $y=(x+C)\cos x$。"
                ),
                'tip': r"记住 $\int\tan x\,\D x=-\ln\abs{\cos x}$ 带负号！漏负号会算成 $\mu=\cos x$ 导致全盘皆错。",
            },
            {
                'code': '2.4',
                'src': r"13--14 Q8 · 填空 3 分",
                'star': 1,
                'tag': '反视 $x(y)$ 一阶线性',
                'stmt': r"微分方程 $x\,\D y-y\,\D x=2y^2\ee^y\,\D y$ 的通解为 \blank[2.8cm]。",
                'ans': r"x=-2y\ee^y+Cy\quad(\text{或 }\frac{x}{y}+2\ee^y=C)",
                'sol': (
                    r"关于 $y$ 是非线性（含 $y^2\ee^y$），但关于 $x$ 只有一次项！将 $x$ 视为 $y$ 的函数，"
                    r"两边除以 $y\,\D y$（$y\ne 0$）得 $\dfrac{\D x}{\D y}-\dfrac1y x=-2y\ee^y$。"
                    r"积分因子 $\mu(y)=\ee^{-\int\frac1y\D y}=\dfrac1y$，同乘 $\dfrac1y$ 得 $\left(\dfrac{x}{y}\right)'=-2\ee^y$。"
                    r"积分得 $\dfrac{x}{y}=-2\ee^y+C$，即 $x=-2y\ee^y+Cy$（另 $y=0$ 亦满足原微分形式）。"
                ),
                'tip': r"也可以直接把原式同除 $y^2$ 凑商的微分：$-\D\!\left(\frac{x}{y}\right)=2\ee^y\,\D y$，两行出答案。",
            },
            {
                'code': '2.5',
                'src': r"15--16 Q9 · 填空 3 分",
                'star': 1,
                'tag': '反视 $x(y)$ 一阶线性',
                'stmt': r"微分方程 $y'=\dfrac{y}{2y\ln y+x}$ 的通解为 \blank[2.8cm]。",
                'ans': r"x=y\ln^2 y+Cy",
                'sol': (
                    r"分母出现 $x$ 的一次项而分子只有 $y$，立刻取倒数把 $x$ 看成 $y$ 的函数："
                    r"$\dfrac{\D x}{\D y}=\dfrac{2y\ln y+x}{y}\Rightarrow \dfrac{\D x}{\D y}-\dfrac1y x=2\ln y$。"
                    r"积分因子 $\mu=\dfrac1y$，得 $\left(\dfrac{x}{y}\right)'=\dfrac{2\ln y}{y}$。"
                    r"右边凑微分 $\int 2\ln y\,\D(\ln y)=\ln^2 y+C$，故 $\dfrac{x}{y}=\ln^2 y+C$，即 $x=y\ln^2 y+Cy$。"
                ),
                'tip': r"交大填空高频固定套路：$y'=\dfrac{y}{x+g(y)}$ 一律翻过来写 $\dfrac{\D x}{\D y}-\dfrac1y x=\dfrac{g(y)}{y}$！",
            },
            {
                'code': '2.6',
                'src': r"18--19 Q9 · 填空 3 分",
                'star': 1,
                'tag': '反视 $x(y)$ 一阶线性',
                'stmt': r"微分方程 $(x+3y^2)y'=y$ 的通解为 \blank[2.8cm]。",
                'ans': r"x=3y^2+Cy\quad(\text{另含 }y=0)",
                'sol': (
                    r"当 $y\ne 0$ 时改写为 $\dfrac{\D x}{\D y}-\dfrac1y x=3y$。"
                    r"同乘积分因子 $\dfrac1y$ 得 $\left(\dfrac{x}{y}\right)'=3$，积分得 $\dfrac{x}{y}=3y+C$，"
                    r"即 $x=3y^2+Cy$（$y\equiv 0$ 也是原方程的解）。"
                ),
                'tip': r"注：18--19 民间答案页口误称之为「齐次方程」，实际它是关于 $x(y)$ 的一阶线性方程。",
            },
            {
                'code': '2.7',
                'src': r"19--20 Q10 · 填空 3 分",
                'star': 1,
                'tag': '反视 $x(y)$ 一阶线性',
                'stmt': r"一阶常微分方程 $y'(x)=\dfrac{y}{x+y^2}$ 的通解为 \blank[2.8cm]。",
                'ans': r"x=y^2+Cy\quad(\text{另含 }y=0)",
                'sol': (
                    r"取倒数化为关于 $x(y)$ 的一阶线性方程：$\dfrac{\D x}{\D y}-\dfrac1y x=y$。"
                    r"同乘积分因子 $\dfrac1y$ 得 $\left(\dfrac{x}{y}\right)'=1$，积分得 $\dfrac{x}{y}=y+C$，即 $x=y^2+Cy$（另含 $y=0$）。"
                ),
                'tip': r"与 18--19 Q9 仅差一个系数 3，交大相邻两年连考同一套路，务必做到 20 秒秒杀。",
            },
            {
                'code': '2.8',
                'src': r"20--21 Q9 · 填空 3 分",
                'star': 1,
                'tag': '反视 $x(y)$ 一阶线性',
                'stmt': r"微分方程 $\dfrac{\D y}{\D x}=\dfrac{y}{3y^2-x}$ 的通解为 \blank[2.8cm]。",
                'ans': r"xy=y^3+C\quad\left(\text{即 }x=y^2+\frac{C}{y}\right)",
                'sol': (
                    r"取倒数得 $\dfrac{\D x}{\D y}=\dfrac{3y^2-x}{y}\Rightarrow \dfrac{\D x}{\D y}+\dfrac1y x=3y$。"
                    r"注意这次 $x$ 项系数为 $+\dfrac1y$，积分因子是 $\mu=y$（不是 $1/y$！）。"
                    r"同乘 $y$ 得 $(xy)'=3y^2$，积分得 $xy=y^3+C$（另含 $y=0$）。"
                ),
                'tip': r"18--19、19--20、20--21 连续三年填空考反视 $x(y)$！注意本题分母是 $3y^2-x$（减号），积分因子变成 $y$。",
            },
            {
                'code': '2.9',
                'src': r"08--09 Q9 · 填空 3 分",
                'star': 1,
                'tag': '伯努利 $n=-1$（兼可分离）',
                'stmt': r"微分方程 $yy'+xy^2=5x$ 的通解为 \blank[2.8cm]。",
                'ans': r"y^2=5+C\ee^{-x^2}",
                'sol': (
                    r"\textbf{解法一（伯努利 / 令 $z=y^2$）}：注意 $2yy'=(y^2)'$，方程同乘 2 得 $(y^2)'+2xy^2=10x$。"
                    r"令 $z=y^2$ 得 $z'+2xz=10x$，乘积分因子 $\ee^{x^2}$ 得 $(z\ee^{x^2})'=10x\ee^{x^2}$，"
                    r"积分得 $z\ee^{x^2}=5\ee^{x^2}+C\Rightarrow y^2=5+C\ee^{-x^2}$。"
                    r"\textbf{解法二（分离变量）}：$yy'=x(5-y^2)\Rightarrow \dfrac{y\,\D y}{y^2-5}=-x\,\D x$，同样立得 $y^2=5+C\ee^{-x^2}$。"
                ),
                'tip': r"看到 $yy'$ 与 $y^2$ 配对出现，立刻把 $z=y^2$ 当成整体，一步退回一阶线性。",
            },
            {
                'code': '2.10',
                'src': r"16--17 Q16 · 解答 8 分",
                'star': 2,
                'tag': '伯努利方程（$n=4$）',
                'stmt': r"求微分方程 $\dfrac{\D y}{\D x}+\dfrac13 y+\dfrac13(x-3)y^4=0$ 的通解。",
                'ans': r"y^3(2-x+C\ee^x)=1\quad(\text{另含常值解 }y\equiv 0)",
                'sol': (
                    r"这是 $n=4$ 的伯努利方程，先检验 $y\equiv 0$ 是方程的解。当 $y\ne 0$ 时两边同除以 $y^4$："
                    r"$y^{-4}y'+\dfrac13 y^{-3}=-\dfrac13(x-3)$。令 $z=y^{1-4}=y^{-3}$，则 $z'=-3y^{-4}y'\Rightarrow y^{-4}y'=-\dfrac13 z'$，"
                    r"代入并两边同乘 $-3$ 得一阶线性方程 $z'-z=x-3$。"
                    r"积分因子 $\mu=\ee^{-x}$，同乘得 $(\ee^{-x}z)'=(x-3)\ee^{-x}$。"
                    r"分部积分：$\int(x-3)\ee^{-x}\,\D x=-(x-3)\ee^{-x}+\int\ee^{-x}\,\D x=(2-x)\ee^{-x}+C$。"
                    r"故 $z=2-x+C\ee^x$，回代 $z=y^{-3}$ 得 $y^3(2-x+C\ee^x)=1$（另含 $y\equiv 0$）。"
                ),
                'tip': r"16--17 民间答案页换元中间步把 $-\frac13 z'$ 笔误写成 $-3z'$，最终通解正确。记住口诀：$z=y^{1-n}\Rightarrow z'=(1-n)y^{-n}y'$。",
            },
            {
                'code': '2.11',
                'src': r"23--24 Q17 · 解答 10 分（同 12-20 讲义）",
                'star': 2,
                'tag': '伯努利方程初值（$n=2$）',
                'stmt': r"求解微分方程定解问题 $\begin{cases} y'-\left(x+\dfrac2x\right)y+\dfrac{x}{2}y^2=0,\\[4pt] y(\sqrt{2})=\ee.\end{cases}$",
                'ans': r"y=\frac{2x^2}{x^2-2+4\ee^{-x^2/2}}",
                'sol': (
                    r"伯努利方程（$n=2$），初值 $y(\sqrt2)=\ee\ne 0$。同除 $y^2$ 并令 $z=\dfrac1y$（$z'=-y^{-2}y'$），"
                    r"化为一阶线性方程 $z'+\left(x+\dfrac2x\right)z=\dfrac{x}{2}$。"
                    r"积分因子 $\mu=\ee^{\int(x+2/x)\D x}=x^2\ee^{x^2/2}$（$x>0$），同乘得 $(x^2\ee^{x^2/2}z)'=\dfrac12 x^3\ee^{x^2/2}$。"
                    r"右端令 $s=\frac12 x^2$（$\D s=x\,\D x$）分部积分：$\int s\ee^s\,\D s=(s-1)\ee^s+C=\left(\frac12 x^2-1\right)\ee^{x^2/2}+C$。"
                    r"故 $z=\dfrac{x^2-2}{2x^2}+\dfrac{C\ee^{-x^2/2}}{x^2}$。由 $z(\sqrt2)=\ee^{-1}$ 得 $\ee^{-1}=0+\dfrac{C\ee^{-1}}{2}\Rightarrow C=2$，"
                    r"整理取倒数得 $y=\dfrac{2x^2}{x^2-2+4\ee^{-x^2/2}}$。"
                ),
                'tip': r"算积分因子后右端 $\frac12 x^3\ee^{x^2/2}$ 立刻换元 $s=\frac12 x^2$，一步分部即可不出错。",
            },
        ],
    },

    # ============================================================
    # 模块 3：二阶可降阶微分方程（缺 y 型与缺 x 型）
    # ============================================================
    {
        'key': 'M3',
        'title': r"模块三 · 二阶可降阶微分方程（缺 $y$ 型与缺 $x$ 型）",
        'toc_title': '模块三 · 二阶可降阶微分方程（缺 y 型与缺 x 型）',
        'ref_sec': r"12-20 重构版 \S 3",
        'brief': r"缺 $y$ 型（$y''=f(x,y')$）令 $p=y'$ 化关于 $x$ 的一阶；缺 $x$ 型（$y''=f(y,y')$）令 $p=y',\ y''=p\frac{\D p}{\D y}$ 化关于 $y$ 的一阶。",
        'gate': r"共 5 题（3 真题 + 2 补题），建议限时 30 分钟；对 4 题以上过关。错题若在二次积分漏常数或误用 $y''=\frac{\D p}{\D x}$，回炉 \S 3。",
        'problems': [
            {
                'code': '3.1',
                'src': r"11--12 Q15 · 解答 8 分",
                'star': 1,
                'tag': '缺 $y$ 型可降阶初值',
                'stmt': r"求微分方程 $xy''-3y'=x^2$ 满足初始条件 $y(1)=-\dfrac{1}{12},\ y'(1)=0$ 的特解。",
                'ans': r"y=\frac14 x^4-\frac13 x^3",
                'sol': (
                    r"方程缺 $y$，令 $p=y'$，在 $x>0$ 上化为一阶线性方程 $p'-\dfrac3x p=x$。"
                    r"积分因子 $\mu=x^{-3}$，同乘得 $(x^{-3}p)'=x^{-2}$，积分得 $x^{-3}p=-\dfrac1x+C_1\Rightarrow p=C_1x^3-x^2$。"
                    r"趁热代入 $y'(1)=p(1)=0$，得 $C_1-1=0\Rightarrow C_1=1$，故 $y'=x^3-x^2$。"
                    r"再积分得 $y=\dfrac14 x^4-\dfrac13 x^3+C_2$。代入 $y(1)=-\dfrac{1}{12}$ 得 $\dfrac14-\dfrac13+C_2=-\dfrac{1}{12}\Rightarrow C_2=0$，"
                    r"所求特解为 $y=\dfrac14 x^4-\dfrac13 x^3$。"
                ),
                'tip': r"有初值条件时，解出 $p=y'$ 后\textbf{立刻用 $y'(x_0)$ 定出 $C_1$}，千万别拖着 $C_1$ 再积分！",
            },
            {
                'code': '3.2',
                'src': r"12--13 Q15 · 解答 8 分",
                'star': 1,
                'tag': '缺 $y$ 型可降阶通解',
                'stmt': r"求二阶微分方程 $xy''-y'=2\ln x$ 的通解。",
                'ans': r"y=-2x\ln x+C_1x^2+C_2",
                'sol': (
                    r"方程缺 $y$（隐含 $x>0$），令 $p=y'$ 得 $p'-\dfrac1x p=\dfrac{2\ln x}{x}$。"
                    r"积分因子 $\mu=\dfrac1x$，同乘得 $\left(\dfrac{p}{x}\right)'=\dfrac{2\ln x}{x^2}$。"
                    r"分部积分：$\int\dfrac{2\ln x}{x^2}\,\D x=-\dfrac{2\ln x}{x}+\int\dfrac{2}{x^2}\,\D x=-\dfrac{2\ln x+2}{x}+2C_1$。"
                    r"乘 $x$ 得 $y'=p=-2\ln x-2+2C_1x$。再积分：$\int(-2\ln x-2)\,\D x=-2(x\ln x-x)-2x=-2x\ln x$，"
                    r"故通解为 $y=-2x\ln x+C_1x^2+C_2$。"
                ),
                'tip': r"第二次积分里 $\int(-2\ln x)\,\D x=-2x\ln x+2x$ 的 $+2x$ 恰好和 $-2x$ 抵消，结果非常简洁！",
            },
            {
                'code': '3.3',
                'src': r"24--25 Q16 · 解答 8 分（同 12-20 讲义）",
                'star': 1,
                'tag': '缺 $y$ 型可降阶通解',
                'stmt': r"求可降阶的微分方程 $y''-\dfrac1x y'-x\sin x=0$ 的通解。",
                'ans': r"y=-x\sin x-\cos x+C_1x^2+C_2",
                'sol': (
                    r"缺 $y$ 型，令 $p=y'$ 得 $p'-\dfrac1x p=x\sin x$。积分因子 $\mu=\dfrac1x$，同乘得 "
                    r"$\left(\dfrac{p}{x}\right)'=\sin x$，积分得 $\dfrac{p}{x}=-\cos x+2C_1\Rightarrow y'=-x\cos x+2C_1x$。"
                    r"再积分（分部积分 $\int(-x\cos x)\,\D x=-x\sin x-\cos x$）得 $y=-x\sin x-\cos x+C_1x^2+C_2$。"
                ),
                'tip': r"注意积分因子是 $1/x$ 不是 $x$；二次积分务必把 $C_1,C_2$ 两个独立常数写清楚。",
            },
            {
                'code': '3.4',
                'src': r"补题 · 缺 $x$ 型可降阶（补齐课内常考形态）",
                'star': 1,
                'tag': '缺 $x$ 型可降阶初值',
                'stmt': r"求微分方程 $2yy''=1+(y')^2$ 满足初始条件 $y(0)=1,\ y'(0)=0$ 的特解。",
                'ans': r"y=1+\frac{x^2}{4}",
                'sol': (
                    r"方程不含自变量 $x$，令 $p=y'$ 并视 $p$ 为 $y$ 的函数，则 $y''=p\dfrac{\D p}{\D y}$，代入得 "
                    r"$2yp\dfrac{\D p}{\D y}=1+p^2$。分离变量 $\dfrac{2p\,\D p}{1+p^2}=\dfrac{\D y}{y}$，"
                    r"积分得 $\ln(1+p^2)=\ln\abs{y}+C_1\Rightarrow 1+p^2=Cy$。"
                    r"由初值 $y(0)=1,\ y'(0)=0$ 得 $1+0=C\cdot 1\Rightarrow C=1$，故 $p^2=y-1$（$y\ge 1$），"
                    r"即 $\dfrac{\D y}{\D x}=\pm\sqrt{y-1}$。在 $y>1$ 上分离变量 $\dfrac{\D y}{\sqrt{y-1}}=\pm\D x$，"
                    r"积分得 $2\sqrt{y-1}=\pm x+C_2$。代入 $x=0,\ y=1$ 得 $C_2=0$，平方即得 $y=1+\dfrac{x^2}{4}$"
                    r"（直接验证 $y=1+\frac{x^2}{4}$ 在 $x=0$ 处也满足原方程与初值，而常值 $y\equiv 1$ 代入得 $0=1$ 矛盾）。"
                ),
                'tip': r"缺 $x$ 型核心替换是 $y''=p\dfrac{\D p}{\D y}$，而不是 $\dfrac{\D p}{\D x}$！",
            },
            {
                'code': '3.5',
                'src': r"补题 · 缺 $x$ 型可降阶进阶",
                'star': 1,
                'tag': '缺 $x$ 型可降阶初值',
                'stmt': r"求微分方程 $y''=2yy'$ 满足初始条件 $y(0)=1,\ y'(0)=1$ 的特解。",
                'ans': r"y=\frac{1}{1-x}\quad(x<1)",
                'sol': (
                    r"\textbf{解法一（直接凑导数）}：观察 $2yy'=(y^2)'$，直接积分一次得 $y'=y^2+C_1$；"
                    r"代入 $y(0)=1,\ y'(0)=1$ 得 $1=1+C_1\Rightarrow C_1=0$，故 $y'=y^2$。"
                    r"分离变量 $\dfrac{\D y}{y^2}=\D x\Rightarrow -\dfrac1y=x+C_2$，代入 $y(0)=1$ 得 $C_2=-1$，即 $y=\dfrac{1}{1-x}$（$x<1$）。"
                    r"\textbf{解法二（缺 $x$ 通法）}：令 $p=y',\ y''=p\frac{\D p}{\D y}$，在 $p\ne 0$ 时约去 $p$ 得 $\frac{\D p}{\D y}=2y\Rightarrow p=y^2+C_1$，后续同上。"
                ),
                'tip': r"遇到 $y''=f(y)y'$ 这种既能直接积分又能缺 $x$ 降阶的方程，直接积分更快更不容易出错。",
            },
        ],
    },

    # ============================================================
    # 模块 4：二阶常系数线性微分方程
    # ============================================================
    {
        'key': 'M4',
        'title': r"模块四 · 二阶常系数线性方程（特解设定 · 叠加 · 降幂 · 方程组）",
        'toc_title': '模块四 · 二阶常系数线性方程',
        'ref_sec': r"12-20 重构版 \S 4",
        'brief': r"18 套真题第一大板块（12 题 / 78 分，占全题池 22.2\%）。重点攻克：特解叠加与共振乘 $x^k$、右端 $\sin^2 x/\cos^2 x$ 先降幂再拆项、方程组消元化二阶。",
        'gate': r"共 13 题（12 真题 + 1 补题），建议分两次刷完（4.1--4.6 限时 25 分钟，4.7--4.13 限时 45 分钟）；总正确率 $\ge 11/13$ 过关。",
        'problems': [
            {
                'code': '4.1',
                'src': r"24--25 Q4 · 单选 3 分（同 12-20 讲义）",
                'star': 1,
                'tag': '特解形式设定（叠加 + 复根共振）',
                'stmt': r"微分方程 $y''-2y'+2y=\ee^x(1+\cos x)$ 的特解可以设为（\quad）",
                'choices': [
                    r"$A\ee^x+\ee^x(B\cos x+C\sin x)$",
                    r"$A\ee^x+x\ee^x(B\cos x+C\sin x)$",
                    r"$Ax\ee^x+\ee^x(B\cos x+C\sin x)$",
                    r"$Ax\ee^x+x\ee^x(B\cos x+C\sin x)$",
                ],
                'choices_cols': 2,
                'ans': r"\text{B}",
                'sol': (
                    r"特征方程 $\lambda^2-2\lambda+2=0$，根为 $\lambda=1\pm\mathrm{i}$。"
                    r"将右端拆为 $\ee^x+\ee^x\cos x$ 分别设形再叠加："
                    r"① 对 $\ee^x$，$\alpha=1$ 不是特征根（$k_1=0$），设 $y_1^*=A\ee^x$；"
                    r"② 对 $\ee^x\cos x$，$1\pm\mathrm{i}$ 恰是特征单根（$k_2=1$），设 $y_2^*=x\ee^x(B\cos x+C\sin x)$。"
                    r"合并得 B（精确系数验证：$A=1,\ B=0,\ C=\frac12$）。"
                ),
                'tip': r"\textbf{自编答案勘误}：24--25 自编参考答案 p1 解析式写对但结尾误标选项为 D，正确选项是 \textbf{B}。",
            },
            {
                'code': '4.2',
                'src': r"25--26 Q4 · 单选 3 分（同 12-20 讲义）",
                'star': 1,
                'tag': '特解形式设定（叠加 + 纯虚根共振）',
                'stmt': r"二阶常系数微分方程 $y''+y=x^2+1+\sin x$ 的特解可以表示为（\quad）",
                'choices': [
                    r"$y=Ax^2+Bx+C+D\sin x$",
                    r"$y=Ax^2+Bx+C+Dx\sin x$",
                    r"$y=x(Ax^2+Bx+C+D\sin x+E\cos x)$",
                    r"$y=Ax^2+Bx+C+x(D\sin x+E\cos x)$",
                ],
                'choices_cols': 1,
                'ans': r"\text{D}",
                'sol': (
                    r"特征方程 $\lambda^2+1=0\Rightarrow\lambda=\pm\mathrm{i}$。右端拆为 $(x^2+1)+\sin x$："
                    r"① 对 $x^2+1$，$\alpha=0$ 非特征根，二次多项式写满 $Ax^2+Bx+C$；"
                    r"② 对 $\sin x$，$\pm\mathrm{i}$ 是特征单根（$k=1$），且 $\sin,\cos$ 必须成对设 $x(D\sin x+E\cos x)$。"
                    r"选 D（若按 B 只设 $Dx\sin x$，代入左端得 $2D\cos x$，根本造不出 $\sin x$）。"
                ),
                'tip': r"叠加原理切记两件事：多项式必须降幂写满；三角项即使右端只有 $\sin$，特解也必须 $\sin,\cos$ 成对设！",
            },
            {
                'code': '4.3',
                'src': r"23--24 Q10 · 填空 3 分（同 12-20 讲义）",
                'star': 1,
                'tag': '齐次重根初值 + 反常积分',
                'stmt': r"设 $y=y(x)$ 满足 $y''+4y'+4y=0$，且 $y(0)=0,\ y'(0)=1$，则 $\displaystyle\int_0^{+\infty}\frac{y(x)}{x}\,\D x=$ \blank[2.0cm]。",
                'ans': r"\frac{1}{2}",
                'sol': (
                    r"特征方程 $(\lambda+2)^2=0$ 有二重根 $\lambda=-2$，通解 $y=(C_1+C_2x)\ee^{-2x}$。"
                    r"由 $y(0)=0$ 得 $C_1=0$；由 $y'(x)=C_2(1-2x)\ee^{-2x}$ 与 $y'(0)=1$ 得 $C_2=1$，故 $y=x\ee^{-2x}$。"
                    r"因此 $\int_0^{+\infty}\dfrac{y(x)}{x}\,\D x=\int_0^{+\infty}\ee^{-2x}\,\D x=\left[-\dfrac12\ee^{-2x}\right]_0^{+\infty}=\dfrac12$。"
                ),
                'tip': r"注：23--24 自编答案 p5 抄题误印为 $y(0)=1$，原卷清晰为 $y(0)=0$。",
            },
            {
                'code': '4.4',
                'src': r"17--18 Q8 · 填空 3 分",
                'star': 1,
                'tag': '重根齐次 + 多项式特解',
                'stmt': r"微分方程 $y''-2y'+y=2x$ 的通解为 \blank[3.2cm]。",
                'ans': r"y=(C_1+C_2x)\ee^x+2x+4",
                'sol': (
                    r"特征方程 $(\lambda-1)^2=0\Rightarrow\lambda_{1,2}=1$，齐次通解 $Y=(C_1+C_2x)\ee^x$。"
                    r"右端 $2x$ 对应 $\alpha=0$ 非特征根，设特解 $y^*=Ax+B$，代入得 $-2A+(Ax+B)=2x$，"
                    r"比较系数得 $A=2,\ B-2A=0\Rightarrow B=4$。故通解为 $y=(C_1+C_2x)\ee^x+2x+4$。"
                ),
                'tip': r"多项式右端设特解要带齐常数项 $B$，哪怕右端没有常数项！",
            },
            {
                'code': '4.5',
                'src': r"19--20 Q14 · 解答 8 分",
                'star': 1,
                'tag': '单根共振非齐次通解',
                'stmt': r"求微分方程 $y''+6y'+8y=\ee^{-2x}$ 的通解。",
                'ans': r"y=C_1\ee^{-4x}+C_2\ee^{-2x}+\frac12 x\ee^{-2x}",
                'sol': (
                    r"特征方程 $\lambda^2+6\lambda+8=(\lambda+4)(\lambda+2)=0\Rightarrow \lambda_1=-4,\ \lambda_2=-2$，"
                    r"齐次通解 $Y=C_1\ee^{-4x}+C_2\ee^{-2x}$。"
                    r"右端 $\alpha=-2$ 是特征单根（$k=1$），设特解 $y^*=Ax\ee^{-2x}$。"
                    r"求导：$(y^*)'=A(1-2x)\ee^{-2x}$，$(y^*)''=A(4x-4)\ee^{-2x}$，代入左端得 "
                    r"$A[(4x-4)+6(1-2x)+8x]\ee^{-2x}=2A\ee^{-2x}=\ee^{-2x}\Rightarrow A=\dfrac12$。"
                    r"故通解为 $y=C_1\ee^{-4x}+C_2\ee^{-2x}+\dfrac12 x\ee^{-2x}$。"
                ),
                'tip': r"单根共振代入后，所有含 $x\ee^{-2x}$ 的项必然自动消零，这是现场自检算没算错的最好标志。",
            },
            {
                'code': '4.6',
                'src': r"补题 · 二重特征根共振（乘 $x^2$，补齐真题缺口）",
                'star': 1,
                'tag': '二重根共振非齐次通解',
                'stmt': r"求微分方程 $y''+4y'+4y=6x\ee^{-2x}$ 的通解。",
                'ans': r"y=(C_1+C_2x+x^3)\ee^{-2x}",
                'sol': (
                    r"特征方程 $(\lambda+2)^2=0$ 有二重根 $\lambda_{1,2}=-2$，齐次通解 $Y=(C_1+C_2x)\ee^{-2x}$。"
                    r"右端 $\alpha=-2$ 为二重根（$k=2$），应设特解 $y^*=x^2(Ax+B)\ee^{-2x}=(Ax^3+Bx^2)\ee^{-2x}$。"
                    r"利用二重根平移恒等式 $L[u\ee^{-2x}]=u''\ee^{-2x}$（设 $u=Ax^3+Bx^2$），直接得 "
                    r"$u''\ee^{-2x}=(6Ax+2B)\ee^{-2x}=6x\ee^{-2x}\Rightarrow A=1,\ B=0$。"
                    r"故 $y^*=x^3\ee^{-2x}$，通解为 $y=(C_1+C_2x+x^3)\ee^{-2x}$。"
                ),
                'tip': r"遇到二重根 $(\lambda-\alpha)^2=0$ 配右端 $P(x)\ee^{\alpha x}$，令 $y=u\ee^{\alpha x}$ 直接化为 $u''=P(x)$ 两次积分秒杀，绝不展开求导！",
            },
            {
                'code': '4.7',
                'src': r"09--10 Q18 · 解答 9 分",
                'star': 2,
                'tag': '已知特解反求常系数 + 非齐次通解',
                'stmt': r"设 $y=\ee^{\alpha x}\cos\sqrt{2}\,x$ 是二阶微分方程 $y''+4y'+\beta y=0$ 的一个特解，求：(1) 实常数 $\alpha,\beta$；(2) 方程 $y''+4y'+\beta y=x\ee^{-2x}$ 的通解。",
                'ans': r"(1)\ \alpha=-2,\ \beta=6\text{；}\quad (2)\ y=\ee^{-2x}(C_1\cos\sqrt{2}\,x+C_2\sin\sqrt{2}\,x)+\frac12 x\ee^{-2x}",
                'sol': (
                    r"(1) 由特解形式知 $\lambda=\alpha\pm\sqrt{2}\,\mathrm{i}$ 是实系数特征方程 $\lambda^2+4\lambda+\beta=0$ 的一对共轭复根。"
                    r"由韦达定理：$2\alpha=-4\Rightarrow\alpha=-2$；$\beta=\alpha^2+2=4+2=6$。"
                    r"(2) 方程为 $y''+4y'+6y=x\ee^{-2x}$，齐次通解 $Y=\ee^{-2x}(C_1\cos\sqrt{2}\,x+C_2\sin\sqrt{2}\,x)$。"
                    r"右端 $\alpha=-2$ 不是特征根（特征根为 $-2\pm\sqrt{2}\,\mathrm{i}$），设特解 $y^*=(Ax+B)\ee^{-2x}$。"
                    r"令 $y^*=u\ee^{-2x}$，因 $(\lambda+2)^2+2=0$，代入得 $(u''+2u)\ee^{-2x}=x\ee^{-2x}$，"
                    r"即 $0+2(Ax+B)=x\Rightarrow A=\dfrac12,\ B=0$。故通解为 $y=\ee^{-2x}(C_1\cos\sqrt{2}\,x+C_2\sin\sqrt{2}\,x)+\dfrac12 x\ee^{-2x}$。"
                ),
                'tip': r"注意 $-2$ 不是 $-2\pm\sqrt{2}\,\mathrm{i}$ 的特征根，不要误以为共振乘 $x$！",
            },
            {
                'code': '4.8',
                'src': r"18--19 Q16 · 解答 10 分",
                'star': 2,
                'tag': '叠加原理 + 单根共振 + 三角特解',
                'stmt': r"求二阶非齐次线性微分方程 $y''-2y'-3y=5\ee^{-x}+\cos x$ 的通解。",
                'ans': r"y=C_1\ee^{3x}+C_2\ee^{-x}-\frac54 x\ee^{-x}-\frac15\cos x-\frac{1}{10}\sin x",
                'sol': (
                    r"特征方程 $\lambda^2-2\lambda-3=(\lambda-3)(\lambda+1)=0\Rightarrow \lambda_1=3,\ \lambda_2=-1$，齐次通解 $Y=C_1\ee^{3x}+C_2\ee^{-x}$。"
                    r"用叠加原理分求两特解："
                    r"① 对 $5\ee^{-x}$：$-1$ 是单特征根，设 $y_1^*=Ax\ee^{-x}$，代入得 $-4A\ee^{-x}=5\ee^{-x}\Rightarrow A=-\dfrac54$；"
                    r"② 对 $\cos x$：$\pm\mathrm{i}$ 非特征根，设 $y_2^*=B\cos x+C\sin x$，代入得 $(-4B-2C)\cos x+(2B-4C)\sin x=\cos x$，"
                    r"解得 $B=-\dfrac15,\ C=-\dfrac{1}{10}$。叠加即得通解。"
                ),
                'tip': r"求 $y_2^*$ 时 $(-B\cos-C\sin)-2(-B\sin+C\cos)-3(B\cos+C\sin)$，按 $\cos x$ 与 $\sin x$ 分别合并最不易丢负号。",
            },
            {
                'code': '4.9',
                'src': r"21--22 Q17 · 解答 10 分",
                'star': 2,
                'tag': '叠加原理 + 几何相切给初值',
                'stmt': r"求微分方程 $y''+y=1+\cos 2x$ 的一个特解 $y=y(x)$，使得该特解所表示的曲线在原点处与直线 $y=x$ 相切。",
                'ans': r"y=-\frac23\cos x+\sin x+1-\frac13\cos 2x",
                'sol': (
                    r"特征根 $\lambda=\pm\mathrm{i}$，齐次通解 $Y=C_1\cos x+C_2\sin x$。"
                    r"右端拆为 $1+\cos 2x$（$0$ 与 $\pm 2\mathrm{i}$ 均非特征根），设特解 $y^*=A+B\cos 2x+D\sin 2x$，"
                    r"代入 $y''+y$ 得 $A-3B\cos 2x-3D\sin 2x=1+\cos 2x\Rightarrow A=1,\ B=-\dfrac13,\ D=0$。"
                    r"故通解 $y=C_1\cos x+C_2\sin x+1-\dfrac13\cos 2x$。"
                    r"「在原点与 $y=x$ 相切」翻译为初值 $y(0)=0,\ y'(0)=1$："
                    r"由 $y(0)=C_1+1-\frac13=0\Rightarrow C_1=-\dfrac23$；由 $y'(0)=C_2=1$，得所求特解。"
                ),
                'tip': r"看到「在点 $(x_0,y_0)$ 与直线 $y=kx+b$ 相切」，立即翻译成两个初值：$y(x_0)=y_0,\ y'(x_0)=k$。",
            },
            {
                'code': '4.10',
                'src': r"22--23 Q27 · 单选 4 分（五选一）",
                'star': 2,
                'tag': '单根共振 + 初值 + 渐近极限',
                'stmt': r"已知函数 $y=y(x)$ 是微分方程 $2y''-2y'-4y=(-12x+4)\ee^{-x}$ 满足 $y(0)=5,\ y'(0)=2\sqrt{2}$ 的解，则 $\displaystyle\lim_{x\to+\infty}\ee^{-2x}y(x)=$（\quad）",
                'choices': [
                    r"$\dfrac16(10+2\sqrt{2})$",
                    r"$\dfrac16(5+2\sqrt{2})$",
                    r"$\dfrac16(5+4\sqrt{2})$",
                    r"$\dfrac16(10+4\sqrt{2})$",
                    r"$\dfrac16(10+6\sqrt{2})$",
                ],
                'choices_cols': 3,
                'ans': r"\text{D，即 }\frac16(10+4\sqrt{2})",
                'sol': (
                    r"先同除 2 得 $y''-y'-2y=(-6x+2)\ee^{-x}$，特征根 $\lambda_1=-1,\ \lambda_2=2$，齐次通解 $Y=C_1\ee^{-x}+C_2\ee^{2x}$。"
                    r"$-1$ 是单特征根，设特解 $y^*=x(Ax+B)\ee^{-x}=(Ax^2+Bx)\ee^{-x}$。"
                    r"令 $y^*=u\ee^{-x}$，利用 $L[u\ee^{-x}]=(u''-3u')\ee^{-x}$ 得 $[2A-3(2Ax+B)]\ee^{-x}=(-6x+2)\ee^{-x}$，"
                    r"比较系数得 $-6A=-6\Rightarrow A=1$，$2A-3B=2\Rightarrow B=0$，即 $y^*=x^2\ee^{-x}$。"
                    r"通解 $y=C_1\ee^{-x}+C_2\ee^{2x}+x^2\ee^{-x}$。代入初值：$y(0)=C_1+C_2=5$，$y'(0)=-C_1+2C_2=2\sqrt{2}$。"
                    r"两式相加得 $3C_2=5+2\sqrt{2}\Rightarrow C_2=\dfrac{5+2\sqrt{2}}{3}=\dfrac{10+4\sqrt{2}}{6}$。"
                    r"因 $x\to+\infty$ 时 $\ee^{-2x}y(x)=C_2+(C_1+x^2)\ee^{-3x}\to C_2$，故选 D。"
                ),
                'tip': r"先同除首项系数 2 再设特解，且直接利用 $L[u\ee^{\alpha x}]$ 平移公式能把计算量砍掉一半！",
            },
            {
                'code': '4.11',
                'src': r"12--13 Q16 · 解答 8 分",
                'star': 2,
                'tag': '三角降幂 + 叠加原理',
                'stmt': r"求微分方程 $y''-2y'-3y=\ee^x\sin^2 x$ 的通解。",
                'ans': r"y=C_1\ee^{3x}+C_2\ee^{-x}-\frac18\ee^x+\frac{1}{16}\ee^x\cos 2x",
                'sol': (
                    r"特征根 $\lambda_1=3,\ \lambda_2=-1$，齐次通解 $Y=C_1\ee^{3x}+C_2\ee^{-x}$。"
                    r"右端先用降幂公式：$\ee^x\sin^2 x=\dfrac12\ee^x-\dfrac12\ee^x\cos 2x$。"
                    r"① 对 $\dfrac12\ee^x$（$1$ 非根）：设 $y_1^*=A\ee^x$，代入得 $(1-2-3)A=\frac12\Rightarrow A=-\dfrac18$；"
                    r"② 对 $-\dfrac12\ee^x\cos 2x$（$1\pm 2\mathrm{i}$ 非根）：令 $y_2^*=\ee^x u(x)$，"
                    r"利用 $L[\ee^x u]=\ee^x(u''-4u)$（$u=B\cos 2x+D\sin 2x$），得 $-8B\cos 2x-8D\sin 2x=-\dfrac12\cos 2x$，"
                    r"故 $B=\dfrac{1}{16},\ D=0$。合并得通解 $y=C_1\ee^{3x}+C_2\ee^{-x}-\dfrac18\ee^x+\dfrac{1}{16}\ee^x\cos 2x$。"
                ),
                'tip': r"待定系数法不认 $\sin^2 x$、$\cos^2 x$、$\sin x\cos x$，凡遇三角乘方或乘积，\textbf{第一动作一律降幂/积化和差}！",
            },
            {
                'code': '4.12',
                'src': r"15--16 Q14 · 解答 9 分",
                'star': 2,
                'tag': '三角降幂 + 叠加 + 单根共振',
                'stmt': r"求微分方程 $y''+2y'-3y=2\ee^x\cos^2 x$ 的通解。",
                'ans': r"y=C_1\ee^{-3x}+C_2\ee^x+\frac14 x\ee^x+\frac{\ee^x}{20}(2\sin 2x-\cos 2x)",
                'sol': (
                    r"特征方程 $\lambda^2+2\lambda-3=(\lambda+3)(\lambda-1)=0\Rightarrow \lambda_1=-3,\ \lambda_2=1$，齐次通解 $Y=C_1\ee^{-3x}+C_2\ee^x$。"
                    r"右端降幂：$2\ee^x\cos^2 x=\ee^x+\ee^x\cos 2x$。"
                    r"① 对 $\ee^x$：$1$ 为单特征根，设 $y_1^*=Ax\ee^x$，由 $L[u\ee^x]=(u''+4u')\ee^x$ 得 $4A=1\Rightarrow A=\dfrac14$；"
                    r"② 对 $\ee^x\cos 2x$：$1\pm 2\mathrm{i}$ 非根，设 $y_2^*=\ee^x(B\cos 2x+D\sin 2x)$，代入 $u''+4u'=\cos 2x$ 得 "
                    r"$(-4B+8D)\cos 2x+(-4D-8B)\sin 2x=\cos 2x$，解得 $B=-\dfrac{1}{20},\ D=\dfrac{2}{20}=\dfrac{1}{10}$。"
                    r"叠加得通解 $y=C_1\ee^{-3x}+C_2\ee^x+\dfrac14 x\ee^x+\dfrac{\ee^x}{20}(2\sin 2x-\cos 2x)$。"
                ),
                'tip': r"与 12--13 Q16 对比：本题 $1$ 是特征根，降幂后的 $\ee^x$ 项触发共振必须乘 $x$！",
            },
            {
                'code': '4.13',
                'src': r"08--09 Q16 · 解答 8 分",
                'star': 2,
                'tag': '一阶线性方程组消元化二阶常系数',
                'stmt': r"将微分方程组 $\begin{cases} x'(t)=x(t)+y(t),\\ y'(t)=3x(t)-y(t)+\ee^{2t}\end{cases}$ 化为 $y(t)$ 关于 $t$ 的一个二阶常系数线性方程，然后求出该二阶方程的通解。",
                'ans': r"y''-4y=\ee^{2t}\text{；}\quad y(t)=C_1\ee^{-2t}+C_2\ee^{2t}+\frac14 t\ee^{2t}",
                'sol': (
                    r"由第二式解出 $3x=y'+y-\ee^{2t}$。对第二式两边关于 $t$ 求导："
                    r"$y''=3x'-y'+2\ee^{2t}=3(x+y)-y'+2\ee^{2t}=(y'+y-\ee^{2t})+3y-y'+2\ee^{2t}=4y+\ee^{2t}$，"
                    r"即得二阶常系数非齐次方程 $y''-4y=\ee^{2t}$。"
                    r"特征根 $\lambda=\pm 2$，齐次通解 $Y=C_1\ee^{-2t}+C_2\ee^{2t}$。"
                    r"因 $2$ 为单特征根，设特解 $y^*=At\ee^{2t}$，代入得 $4A\ee^{2t}=\ee^{2t}\Rightarrow A=\dfrac14$。"
                    r"故通解为 $y(t)=C_1\ee^{-2t}+C_2\ee^{2t}+\dfrac14 t\ee^{2t}$。"
                ),
                'tip': r"\textbf{民间答案勘误}：08--09 答案页 p6 额外附带的 $x(t)$ 常数项误算为 $+\frac{1}{12}$（正确应为 $x(t)=-\frac13 C_1\ee^{-2t}+C_2\ee^{2t}+(\frac14 t-\frac14)\ee^{2t}$）；正题所求 $y(t)$ 无误。",
            },
        ],
    },

    # ============================================================
    # 模块 5：解的结构、概念辨析与定性性质
    # ============================================================
    {
        'key': 'M5',
        'title': r"模块五 · 解的结构、概念辨析与定性性质（有界性 · 周期性）",
        'toc_title': '模块五 · 解的结构、概念辨析与定性性质',
        'ref_sec': r"12-20 重构版 \S 1 与 \S 4.1",
        'brief': r"18 套真题共考 10 题（占 18.5\%），高频聚焦四条铁律：① $n$ 阶通解含 $n$ 个独立常数；② 非齐次两解之差必是齐次解；③ 反求系数看特征根；④ 有界/趋零看特征根实部与右端指数符号。",
        'gate': r"共 10 题（全为历年真题），建议限时 35 分钟；对 8 题以上过关。错题集中在 5.8--5.10 的，重温特征根实部符号判据表。",
        'problems': [
            {
                'code': '5.1',
                'src': r"13--14 Q4 · 单选 3 分",
                'star': 0,
                'tag': '通解定义（独立任意常数个数）',
                'stmt': r"以下可以看作是某个二阶微分方程通解的是（\quad）",
                'choices': [
                    r"$y=C_1x^2+C_2x+C_3$",
                    r"$x^2+2y^2=C$",
                    r"$y=C_1\sin^2 x+C_2\cos^2 x$",
                    r"$y=\ln(C_1x)+\ln(C_2x)$",
                ],
                'choices_cols': 2,
                'ans': r"\text{C}",
                'sol': (
                    r"二阶方程通解必须含 2 个\textbf{相互独立}的任意常数。"
                    r"A 含 3 个独立常数（对应三阶）；B 仅 1 个（对应一阶）；"
                    r"D 可合并为 $y=2\ln\abs{x}+\ln\abs{C_1C_2}=2\ln\abs{x}+\widetilde{C}$，实质只有 1 个独立常数；"
                    r"C 中 $\sin^2 x$ 与 $\cos^2 x$ 线性无关（朗斯基行列式 $W=-\sin 2x\not\equiv 0$），含 2 个独立常数，选 C。"
                ),
                'tip': r"判别常数是否独立：试着合并常数（如 D 的对数乘法）；对线性组合 $C_1y_1+C_2y_2$，检查 $y_1/y_2$ 是否为常数。",
            },
            {
                'code': '5.2',
                'src': r"09--10 Q3 · 单选 3 分",
                'star': 1,
                'tag': '一阶方程缩放变量替换',
                'stmt': r"已知一阶微分方程 $y'=f(x,y)$ 的通解为 $y=g(x,C)$，若 $a\ne 0$，则一阶微分方程 $y'=f(ax,ay)$ 的通解是（\quad）",
                'choices': [
                    r"$y=ag(ax,C)$",
                    r"$y=ag\!\left(\dfrac{x}{a},C\right)$",
                    r"$y=\dfrac1a g(ax,C)$",
                    r"$y=\dfrac1a g\!\left(\dfrac{x}{a},C\right)$",
                ],
                'choices_cols': 2,
                'ans': r"\text{C}",
                'sol': (
                    r"作变量替换 $s=ax,\ t=ay$，则 $\dfrac{\D t}{\D s}=\dfrac{\D(ay)}{\D(ax)}=\dfrac{\D y}{\D x}=f(ax,ay)=f(s,t)$。"
                    r"由已知条件，该方程关于 $(s,t)$ 的通解为 $t=g(s,C)$，代回得 $ay=g(ax,C)\Rightarrow y=\dfrac1a g(ax,C)$，选 C。"
                ),
                'tip': r"考场快验法：取特例 $f(x,y)=x$（$y=\frac12 x^2+C$），则 $y'=ax$ 通解 $y=\frac12 a x^2+\tilde C=\frac1a(\frac12(ax)^2+a\tilde C)$，立刻锁死 C。",
            },
            {
                'code': '5.3',
                'src': r"20--21 Q10 · 填空 3 分",
                'star': 0,
                'tag': '一阶线性解的结构',
                'stmt': r"设 $y_1=\ee^{2x}(\sin x-1)$，$y_2=\ee^{2x}(\sin x+2)$ 为一阶线性方程 $y'+P(x)y=Q(x)$ 的两个特解，则一阶线性齐次方程 $y'+P(x)y=0$ 的通解为 \blank[2.4cm]。",
                'ans': r"y=C\ee^{2x}",
                'sol': (
                    r"由线性方程解的结构，两个非齐次特解之差 $y_2-y_1=3\ee^{2x}$ 是对应齐次方程 $y'+P(x)y=0$ 的非零特解。"
                    r"一阶齐次方程解空间为一维，故其通解为 $y=C\ee^{2x}$。"
                ),
                'tip': r"不必反求 $P(x)$！两特解相减消去 $Q(x)$ 与 $\sin x$，5 秒直接出答案。",
            },
            {
                'code': '5.4',
                'src': r"16--17 Q8 · 填空 3 分",
                'star': 1,
                'tag': '二阶非齐次解的结构（三特解写通解）',
                'stmt': r"已知 $y_1=\ee^{3x}-x\ee^{2x}$，$y_2=\ee^x-x\ee^{2x}$，$y_3=-x\ee^{2x}$ 是某二阶常系数非齐次线性微分方程的 3 个解，则该方程的通解是 $y=$ \blank[3.2cm]。",
                'ans': r"y=-x\ee^{2x}+C_1\ee^{3x}+C_2\ee^x",
                'sol': (
                    r"作差得对应齐次方程的两个解：$Y_1=y_1-y_3=\ee^{3x}$，$Y_2=y_2-y_3=\ee^x$。"
                    r"因 $\ee^{3x}/\ee^x=\ee^{2x}$ 非恒为常数，二者线性无关；取特解 $y^*=y_3=-x\ee^{2x}$，"
                    r"由通解结构「齐次通解 + 一个特解」即得 $y=-x\ee^{2x}+C_1\ee^{3x}+C_2\ee^x$。"
                ),
                'tip': r"三特解里先找最干净的那个当特解 $y^*$，另两个减它得齐次基解，不要忘了验证两个差线性无关。",
            },
            {
                'code': '5.5',
                'src': r"18--19 Q10 · 填空 3 分",
                'star': 1,
                'tag': '由齐次两解反求系数 $p,q$',
                'stmt': r"设 $p,q$ 是常数，函数 $y_1(x)=\ee^{-3x}$ 和 $y_2(x)=(2x+1)\ee^{-3x}$ 是微分方程 $y''+py'+qy=0$ 的两个解，则 $p\cdot q=$ \blank[2.0cm]。",
                'ans': r"54",
                'sol': (
                    r"由叠加性，$\dfrac12(y_2-y_1)=x\ee^{-3x}$ 与 $y_1=\ee^{-3x}$ 均为该齐次方程的解，"
                    r"说明特征方程有二重根 $\lambda_1=\lambda_2=-3$，即 $(\lambda+3)^2=\lambda^2+6\lambda+9=0$。"
                    r"故 $p=6,\ q=9$，$p\cdot q=54$。"
                ),
                'tip': r"看到 $\ee^{rx}$ 与 $x\ee^{rx}$ 同为齐次解，直接写出特征方程 $(\lambda-r)^2=0$。",
            },
            {
                'code': '5.6',
                'src': r"17--18 Q4 · 单选 3 分",
                'star': 2,
                'tag': '二阶常系数解族辨析',
                'stmt': r"下列选项中，肯定不是某个二阶常系数线性微分方程的一组解的是（\quad）",
                'choices': [
                    r"$\ee^x+x,\; x-2\ee^{-2x},\; \ee^{-2x}+x$",
                    r"$\ee^x+x\ee^{-x},\; 2x\ee^x+x\ee^{-x},\; x\ee^x+x\ee^{-x}$",
                    r"$\ee^x-x+1,\; 2-x,\; \ee^x-x$",
                    r"$x(\ee^x+1),\; x\ee^x-2\ee^{-x},\; x\ee^x+2x+2\ee^{-x}$",
                ],
                'choices_cols': 1,
                'ans': r"\text{D}",
                'sol': (
                    r"把每组三个解两两相减，所得差必须全落在同一个\textbf{二阶常系数齐次}方程的解空间内（至多对应 2 个特征根，计重数）："
                    r"A 组差为 $\ee^x+2\ee^{-2x},\ -3\ee^{-2x}$，由特征根 $1,-2$ 张成（可行）；"
                    r"B 组差为 $(1-2x)\ee^x,\ x\ee^x$，由重特征根 $1,1$ 张成（可行）；"
                    r"C 组差为 $\ee^x-1,\ 2-\ee^x$，由特征根 $0,1$ 张成（可行）；"
                    r"D 组差为 $y_1-y_2=x+2\ee^{-x}$，$y_3-y_2=2(x+2\ee^{-x})$。若 $x+2\ee^{-x}$ 是某常系数齐次方程的解，"
                    r"其中的 $x$ 要求 $0$ 至少为\textbf{二重}特征根，$\ee^{-x}$ 要求 $-1$ 也是特征根，共需至少 3 个特征根，不可能为二阶！故选 D。"
                ),
                'tip': r"极其经典的概念好题！记住 $x=x\cdot\ee^{0\cdot x}$ 进齐次解必须消耗\textbf{两个}零特征根（$0,0$），绝不是一个！",
            },
            {
                'code': '5.7',
                'src': r"11--12 Q16 · 解答 8 分",
                'star': 2,
                'tag': '由三特解反求二阶常系数方程与通解',
                'stmt': r"已知 $y_1=x\ee^x+\ee^{2x},\ y_2=x\ee^x+\ee^{-x},\ y_3=x\ee^x+\ee^{2x}-\ee^{-x}$ 是某二阶常系数线性非齐次微分方程的三个解。求此微分方程，并求此微分方程的通解。",
                'ans': r"y''-y'-2y=(1-2x)\ee^x\text{；}\quad y=x\ee^x+C_1\ee^{2x}+C_2\ee^{-x}",
                'sol': (
                    r"第一步：由两两作差得对应齐次方程的解：$y_1-y_3=\ee^{-x}$，$y_3-y_2=\ee^{2x}-2\ee^{-x}$，"
                    r"从而线性组合 $\ee^{2x},\ \ee^{-x}$ 为对应齐次方程的基本解组。"
                    r"第二步：特征根为 $\lambda_1=2,\ \lambda_2=-1$，特征方程为 $(\lambda-2)(\lambda+1)=\lambda^2-\lambda-2=0$，"
                    r"故方程左端为 $y''-y'-2y$，齐次通解 $Y=C_1\ee^{2x}+C_2\ee^{-x}$。"
                    r"第三步：取非齐次特解 $y^*=y_1-\ee^{2x}=x\ee^x$（因减去了齐次解仍是原方程特解），"
                    r"求导 $(y^*)'=(x+1)\ee^x,\ (y^*)''=(x+2)\ee^x$，代入左端得右端自由项："
                    r"$f(x)=(x+2)\ee^x-(x+1)\ee^x-2x\ee^x=(1-2x)\ee^x$。"
                    r"故所求方程为 $y''-y'-2y=(1-2x)\ee^x$，通解为 $y=x\ee^x+C_1\ee^{2x}+C_2\ee^{-x}$。"
                ),
                'tip': r"别用笨重的 $y_1$ 直接代入求右端！先减去齐次解 $\ee^{2x}$ 留下最简特解 $x\ee^x$ 再代，省一半计算。",
            },
            {
                'code': '5.8',
                'src': r"08--09 Q5 · 单选 3 分",
                'star': 1,
                'tag': '齐次解趋于零的充要条件',
                'stmt': r"微分方程 $y''+2y'+ay=0$ 通解中所有解 $y(x)$ 都具有性质 $\displaystyle\lim_{x\to+\infty}y(x)=0$，则常数 $a$ 必须满足（\quad）",
                'choices': [r"$a>0$", r"$a<0$", r"$a\ge 0$", r"$a\le 0$"],
                'choices_cols': 4,
                'ans': r"\text{A（即 }a>0\text{）}",
                'sol': (
                    r"所有齐次解在 $x\to+\infty$ 时趋于 $0$，当且仅当特征方程 $\lambda^2+2\lambda+a=0$ 的\textbf{所有特征根实部严格小于 $0$}。"
                    r"分情况讨论判别式 $\Delta=4-4a$："
                    r"① 当 $a>1$ 时，共轭复根 $\lambda=-1\pm\mathrm{i}\sqrt{a-1}$，实部 $-1<0$，满足；"
                    r"② 当 $a=1$ 时，二重实根 $\lambda=-1<0$（$(C_1+C_2x)\ee^{-x}\to 0$），满足；"
                    r"③ 当 $a<1$ 时，两实根和 $\lambda_1+\lambda_2=-2<0$，要使两根均严格小于 $0$ 需且仅需 $\lambda_1\lambda_2=a>0$（$a=0$ 时有根 $\lambda=0$，常值解 $y\equiv C\not\to 0$）。"
                    r"综上 $a>0$，选 A。"
                ),
                'tip': r"区分「趋于 $0$」与「有界」：$a=0$ 时 $y\equiv C$ 有界但不趋于 $0$，所以本题必须严格 $a>0$。",
            },
            {
                'code': '5.9',
                'src': r"23--24 Q5 · 单选 3 分（同 12-20 讲义）",
                'star': 2,
                'tag': '非齐次全部解有界的充要条件',
                'stmt': r"设二阶常系数线性微分方程 $y''+2ay'+y=x^3\ee^{\lambda x}\sin x$ 的每一个解 $y(x)$ 在区间 $(0,+\infty)$ 上有界，则实数 $a,\lambda$ 的取值范围是（\quad）",
                'choices': [
                    r"$a\ge 0,\ \lambda<0$",
                    r"$a\le 0,\ \lambda<0$",
                    r"$\abs{a}<1,\ \lambda<-3$",
                    r"$\abs{a}\ge 1,\ \abs{\lambda}<3$",
                ],
                'choices_cols': 2,
                'ans': r"\text{A}",
                'sol': (
                    r"任意解 $y=Y+y^*$ 都有界 $\iff$ 齐次通解 $Y$ 有界且特解 $y^*$ 有界。"
                    r"① 齐次特征方程 $r^2+2ar+1=0\Rightarrow r=-a\pm\sqrt{a^2-1}$："
                    r"$a<0$ 时必有正实部特征根（无界）；$a=0$ 时为单根 $\pm\mathrm{i}$（$\cos x,\sin x$ 有界！）；"
                    r"$0<a<1$ 时复根实部 $-a<0$（有界）；$a=1$ 时重根 $-1$（$x\ee^{-x}$ 有界）；$a>1$ 时两负实根（有界）。故 $a\ge 0$。"
                    r"② 非齐次特解含多项式因子 $x^{3+k}\ee^{\lambda x}(\cdots)$：当 $\lambda\ge 0$ 时 $x^{3+k}\ee^{\lambda x}$ 在 $(0,+\infty)$ 上无界；"
                    r"当 $\lambda<0$ 时 $\lim_{x\to+\infty}x^m\ee^{\lambda x}=0$，必有界。综上 $a\ge 0,\ \lambda<0$，选 A。"
                ),
                'tip': r"警惕两个边界：$a=0$ 单纯虚根 $\pm\mathrm{i}$ 有界（闭区间 $a\ge 0$）；右端带 $x^3$ 使得 $\lambda=0$ 无界（开区间 $\lambda<0$）。",
            },
            {
                'code': '5.10',
                'src': r"14--15 Q17 · 解答 10 分",
                'star': 2,
                'tag': '周期解性质反推方程系数与自由项',
                'stmt': r"设二阶常系数线性微分方程 $y''(x)+py'(x)+qy(x)=\varphi(x)$ 的解均满足 $y(x)=y(x+2\pi)$，且 $\varphi(x)$ 也是该方程的解。若 $\varphi(0)=6$，求 $\varphi(x)$ 及该微分方程的通解。",
                'ans': r"\varphi(x)=6\text{；}\quad y=6+C_1\cos x+C_2\sin x",
                'sol': (
                    r"第一步：任意两解之差是对应齐次方程的解，故齐次方程 $y''+py'+qy=0$ 的所有解都以 $2\pi$ 为周期。"
                    r"由此特征根不能有非零实部，也不能有重根 $0$（否则含 $x$ 无界），且不能有单根 $0$ 与非零实根的组合，"
                    r"故特征根只能是一对纯虚根 $\lambda=\pm k\mathrm{i}$（$k\in\Z_{>0}$），从而 $p=0,\ q=k^2$，方程为 $y''+k^2y=\varphi(x)$。"
                    r"第二步：因 $\varphi(x)$ 也是该方程的解，代入得 $\varphi''(x)+k^2\varphi(x)=\varphi(x)$，即 $\varphi''+(k^2-1)\varphi=0$，"
                    r"且 $\varphi(x)$ 须以 $2\pi$ 为周期并满足 $\varphi(0)=6\ne 0$。"
                    r"若整数 $k\ge 2$，则 $\varphi(x)=A\cos(\sqrt{k^2-1}\,x)+B\sin(\sqrt{k^2-1}\,x)$，"
                    r"由于相邻完全平方差 $(k)^2-(k-1)^2=2k-1\ge 3>1$，$\sqrt{k^2-1}$ 绝非整数，非零解不可能以 $2\pi$ 为周期，矛盾！"
                    r"故唯一可能是 $k=1$。此时 $\varphi''=0\Rightarrow\varphi(x)=ax+b$，由周期性得 $a=0$，结合 $\varphi(0)=6$ 得 $\varphi(x)\equiv 6$。"
                    r"第三步：方程为 $y''+y=6$，通解为 $y=6+C_1\cos x+C_2\sin x$。"
                ),
                'tip': r"高分压轴好题！注意 14--15 民间答案直接默认 $k=1$ 略去了对 $k\ge 2$ 的排除，考场必须补上「$\sqrt{k^2-1}$ 非整数」这一步才拿满分。",
            },
        ],
    },

    # ============================================================
    # 模块 6：变系数二阶方程（欧拉 / 已知特解降阶）与分段光滑衔接
    # ============================================================
    {
        'key': 'M6',
        'title': r"模块六 · 变系数二阶方程（欧拉 · 已知特解降阶）与分段光滑衔接",
        'toc_title': '模块六 · 变系数二阶方程与分段光滑衔接',
        'ref_sec': r"12-20 重构版 \S 5",
        'brief': r"两类期末 10 分压轴主力：① 已知特解 $y_1$ 先代回反求系数，再用降阶法 $y=uy_1$（或刘维尔公式 $y_2=y_1\int\frac{\ee^{-\int P\D x}}{y_1^2}\D x$）求第二基解；② 欧拉方程令 $x=\ee^t$ 化常系数；③ 分段光滑 = $y,y'$ 在分段点同时连续。",
        'gate': r"共 7 题（6 真题 + 1 补题），建议限时 50 分钟；对 5 题以上过关。每题解完务必把通解代回原方程验残差！",
        'problems': [
            {
                'code': '6.1',
                'src': r"21--22 Q9 · 填空 3 分",
                'star': 1,
                'tag': '齐次欧拉方程',
                'stmt': r"微分方程 $x^2y''+2xy'-2y=0$ 的通解为 \blank[3.0cm]。",
                'ans': r"y=C_1x+\frac{C_2}{x^2}",
                'sol': (
                    r"欧拉方程，设 $x=\ee^t$（$x>0$；$x<0$ 设 $-x=\ee^t$ 得同形解），记 $D=\dfrac{\D}{\D t}$，"
                    r"则 $xy'=Dy,\ x^2y''=D(D-1)y$，原方程化为 $[D(D-1)+2D-2]y=(D^2+D-2)y=0$。"
                    r"特征方程 $r^2+r-2=(r-1)(r+2)=0\Rightarrow r_1=1,\ r_2=-2$，"
                    r"故 $y=C_1\ee^t+C_2\ee^{-2t}=C_1x+\dfrac{C_2}{x^2}$。"
                ),
                'tip': r"齐次欧拉方程也可用试探解 $y=x^r$ 快速写出特征方程 $r(r-1)+2r-2=0$。",
            },
            {
                'code': '6.2',
                'src': r"补题 · 非齐次欧拉方程（含重根共振，补齐课内作业覆盖型）",
                'star': 2,
                'tag': '非齐次欧拉方程（重根共振）',
                'stmt': r"求欧拉方程 $x^2y''-3xy'+4y=x^2$（$x>0$）的通解。",
                'ans': r"y=\left(C_1+C_2\ln x+\frac12\ln^2 x\right)x^2",
                'sol': (
                    r"令 $x=\ee^t$（$t=\ln x$），则 $xy'=Dy,\ x^2y''=D(D-1)y$，方程化为常系数非齐次方程："
                    r"$[D(D-1)-3D+4]y=\ee^{2t}\Rightarrow (D^2-4D+4)y=\ee^{2t}$。"
                    r"特征方程 $(r-2)^2=0$ 有二重根 $r_{1,2}=2$，齐次通解 $Y=(C_1+C_2t)\ee^{2t}$。"
                    r"右端 $\ee^{2t}$ 触发二重根共振，设特解 $y^*=At^2\ee^{2t}$，由 $(D-2)^2[u\ee^{2t}]=u''\ee^{2t}$ 得 "
                    r"$2A=1\Rightarrow A=\dfrac12$。故 $y=(C_1+C_2t+\frac12 t^2)\ee^{2t}$，"
                    r"回代 $t=\ln x,\ \ee^{2t}=x^2$ 得通解 $y=\left(C_1+C_2\ln x+\dfrac12\ln^2 x\right)x^2$。"
                ),
                'tip': r"非齐次欧拉方程\textbf{切忌}直接套 $x^r$ 猜特解，老老实实换 $x=\ee^t$ 变成常系数方程，共振一目了然。",
            },
            {
                'code': '6.3',
                'src': r"10--11 Q9 · 填空 3 分",
                'star': 1,
                'tag': '变系数已知 $y_1$ 求通解（刘维尔公式）',
                'stmt': r"已知 $y_1=x$ 是微分方程 $(x^2+4)y''-2xy'+2y=0$ 的一个解，则方程的通解为 \blank[3.0cm]。",
                'ans': r"y=C_1x+C_2(x^2-4)",
                'sol': (
                    r"化首一标准形：$y''-\dfrac{2x}{x^2+4}y'+\dfrac{2}{x^2+4}y=0$，这里 $P(x)=-\dfrac{2x}{x^2+4}$。"
                    r"计算 $\ee^{-\int P(x)\D x}=\ee^{\int\frac{2x}{x^2+4}\D x}=x^2+4$。"
                    r"由刘维尔公式得第二线性无关解："
                    r"$y_2=y_1\int\dfrac{\ee^{-\int P\D x}}{y_1^2}\,\D x=x\int\dfrac{x^2+4}{x^2}\,\D x=x\left(x-\dfrac{4}{x}\right)=x^2-4$。"
                    r"故通解为 $y=C_1x+C_2(x^2-4)$。"
                ),
                'tip': r"填空题用刘维尔公式极快，但务必先把 $y''$ 系数化为 $1$ 再读 $P(x)$！",
            },
            {
                'code': '6.4',
                'src': r"13--14 Q15 · 解答 10 分",
                'star': 2,
                'tag': '反求指数特解参数 + 降阶/刘维尔求通解',
                'stmt': r"找出常数 $a$ 的取值，使得 $\ee^{ax}$ 是微分方程 $(1-x)y''+2xy'-4y=0$ 的解，并求上述微分方程的通解。",
                'ans': r"a=2\text{；}\quad y=C_1\ee^{2x}+C_2(2x^2-2x+1)",
                'sol': (
                    r"第一步：将 $y=\ee^{ax}$ 代入原方程并消去 $\ee^{ax}$ 得 $(1-x)a^2+2ax-4=(a^2-4)+a(2-a)x=0$。"
                    r"对所有 $x$ 恒成立 $\Rightarrow a^2-4=0$ 且 $a(2-a)=0\Rightarrow a=2$，即特解 $y_1=\ee^{2x}$。"
                    r"第二步：化首一得 $P(x)=\dfrac{2x}{1-x}=-2+\dfrac{2}{1-x}$，"
                    r"故 $-\int P(x)\,\D x=2x+2\ln\abs{1-x}$，取 $\ee^{-\int P\D x}=(1-x)^2\ee^{2x}$。"
                    r"由刘维尔公式：$y_2=\ee^{2x}\int\dfrac{(1-x)^2\ee^{2x}}{\ee^{4x}}\,\D x=\ee^{2x}\int(x-1)^2\ee^{-2x}\,\D x$。"
                    r"两次分部积分：$\int(x-1)^2\ee^{-2x}\,\D x=-\dfrac14(2x^2-2x+1)\ee^{-2x}$。"
                    r"去掉非零常数因子 $-\frac14$ 取 $y_2=2x^2-2x+1$，故通解为 $y=C_1\ee^{2x}+C_2(2x^2-2x+1)$。"
                ),
                'tip': r"注：13--14 答案页 p5 中间步曾将 $y_2$ 符号笔误写为 $2x^2+2x-1$（代入残差非零），末行通解正确；解出多项式 $y_2$ 后代入原方程验证只需 10 秒。",
            },
            {
                'code': '6.5',
                'src': r"15--16 Q15 · 解答 9 分",
                'star': 2,
                'tag': '已知特解反求 $p(x)$ + 降阶初值',
                'stmt': r"设 $y=x$ 是方程 $(1-x^2)y''+p(x)y'+y=0$ 的解，其中 $x\in(-1,1)$。(1) 求函数 $p(x)$ 的表达式；(2) 求原方程满足初始条件 $y(0)=1,\ y'(0)=2$ 的特解。",
                'ans': r"(1)\ p(x)=-x\text{；}\quad (2)\ y=2x+\sqrt{1-x^2}",
                'sol': (
                    r"(1) 将 $y_1=x,\ y_1'=1,\ y_1''=0$ 代入得 $0+p(x)\cdot 1+x=0\Rightarrow p(x)=-x$。"
                    r"(2) 方程化首一：$y''-\dfrac{x}{1-x^2}y'+\dfrac{1}{1-x^2}y=0$，这里 $P(x)=-\dfrac{x}{1-x^2}$。"
                    r"计算 $-\int P(x)\,\D x=\int\dfrac{x}{1-x^2}\,\D x=-\dfrac12\ln(1-x^2)$，故 $\ee^{-\int P\D x}=\dfrac{1}{\sqrt{1-x^2}}$。"
                    r"由刘维尔公式：$y_2=x\int\dfrac{\D x}{x^2\sqrt{1-x^2}}$。令 $x=\sin\theta$ 得 $\int\csc^2\theta\,\D\theta=-\cot\theta=-\dfrac{\sqrt{1-x^2}}{x}$，"
                    r"故取 $y_2=\sqrt{1-x^2}$，通解 $y=C_1x+C_2\sqrt{1-x^2}$（在 $(-1,1)$ 上均成立）。"
                    r"代入 $y(0)=1\Rightarrow C_2=1$；由 $y'(x)=C_1-\dfrac{C_2x}{\sqrt{1-x^2}}$ 及 $y'(0)=2\Rightarrow C_1=2$，得 $y=2x+\sqrt{1-x^2}$。"
                ),
                'tip': r"算 $\int\frac{\D x}{x^2\sqrt{1-x^2}}$ 也可以直接倒代换 $t=1/x$，瞬间变成 $-\int\frac{\D t}{\sqrt{t^2-1}}$？注意是 $-\int\frac{t\,\D t}{\sqrt{t^2-1}}=-\sqrt{t^2-1}$！",
            },
            {
                'code': '6.6',
                'src': r"25--26 Q17 · 解答 10 分（同 12-20 讲义）",
                'star': 2,
                'tag': '已知特解反求 $p(x)$ + 降阶/刘维尔',
                'stmt': r"设 $y=\dfrac1x$ 是微分方程 $x^2(x+2)y''+p(x)y'-(x^2+4x+2)y=0$ 的解，求该微分方程的通解。",
                'ans': r"p(x)=-x^3-2x^2+2x\text{；}\quad y=\frac{C_1}{x}+C_2x\ee^x",
                'sol': (
                    r"第一步：把 $y_1=x^{-1},\ y_1'=-x^{-2},\ y_1''=2x^{-3}$ 代入得 "
                    r"$\dfrac{2(x+2)}{x}-\dfrac{p(x)}{x^2}-\dfrac{x^2+4x+2}{x}=0$，乘 $x^2$ 解得 $p(x)=-x^3-2x^2+2x$。"
                    r"第二步：令 $y=\dfrac{u(x)}{x}$ 代入（或用刘维尔公式），$u$ 项系数自动消零，化为 "
                    r"$x(x+2)u''-(x^2+4x+2)u'=0$。记 $w=u'$，分离变量："
                    r"$\dfrac{w'}{w}=\dfrac{x^2+4x+2}{x(x+2)}=1+\dfrac{1}{x}+\dfrac{1}{x+2}$，"
                    r"积分取特解 $w=x(x+2)\ee^x=(x^2+2x)\ee^x=(x^2\ee^x)'$，再积分得 $u=x^2\ee^x$，"
                    r"从而第二基解 $y_2=\dfrac{u}{x}=x\ee^x$，通解为 $y=\dfrac{C_1}{x}+C_2x\ee^x$。"
                ),
                'tip': r"拆项后 $w=(x^2+2x)\ee^x$ 恰好是 $(x^2\ee^x)'$ 的精确导数，认出它就不用两次分部积分！",
            },
            {
                'code': '6.7',
                'src': r"24--25 Q17 · 解答 10 分（同 12-20 讲义）",
                'star': 2,
                'tag': '分段微分方程 + 光滑衔接',
                'stmt': r"已知当 $x\le 2$ 时，$y(x)$ 满足方程 $y'=x^3(1+y)$，当 $x\ge 2$ 时满足方程 $y''-4y'+4y+4=0$，若 $y=y(x)$ 为光滑曲线且经过原点，求 $x=4$ 时 $y$ 的值。",
                'ans': r"y(4)=13\ee^8-1",
                'sol': (
                    r"左段（$x\le 2$）：分离变量 $\dfrac{\D y}{1+y}=x^3\,\D x\Rightarrow 1+y=C\ee^{x^4/4}$。"
                    r"过原点 $y(0)=0\Rightarrow C=1$，故 $y=\ee^{x^4/4}-1$。算出衔接点数据：$y(2)=\ee^4-1$，$y'(2)=8\ee^4$。"
                    r"右段（$x\ge 2$）：$y''-4y'+4y=-4$，二重特征根 $\lambda=2$，常特解 $y^*=-1$，通解 $y=(C_1+C_2x)\ee^{2x}-1$。"
                    r"由「光滑曲线」知 $y,y'$ 在 $x=2$ 处均连续："
                    r"$y(2)=(C_1+2C_2)\ee^4-1=\ee^4-1\Rightarrow C_1+2C_2=1$；"
                    r"$y'(2)=(2C_1+5C_2)\ee^4=8\ee^4\Rightarrow 2C_1+5C_2=8$。"
                    r"联立解得 $C_2=6,\ C_1=-11$，即 $y=(6x-11)\ee^{2x}-1$。代入 $x=4$ 得 $y(4)=13\ee^8-1$。"
                ),
                'tip': r"「光滑」包含两层含义：函数值连续 $y(2^-)=y(2^+)$ 且一阶导数连续 $y'(2^-)=y'(2^+)$，刚好定出右段两个常数。",
            },
        ],
    },

    # ============================================================
    # 模块 7：积分方程、泛函方程与几何/极限建模化微分方程
    # ============================================================
    {
        'key': 'M7',
        'title': r"模块七 · 积分方程、泛函方程与几何/极限建模化微分方程",
        'toc_title': '模块七 · 积分方程、泛函方程与建模化微分方程',
        'ref_sec': r"12-20 重构版 \S 2--\S 4 综合应用",
        'brief': r"18 套真题共考 9 题（66 分，覆盖 7/18 套），是交大最爱出的跨章压轴形式！核心动作：先换元把 $x$ 从被积函数里提出来，再逐次求导化微分方程，并顺手取积分下限读出全部初值。",
        'gate': r"共 9 题（全为历年真题），建议分两次做完（7.1--7.5 限时 40 分钟，7.6--7.9 限时 45 分钟）；总正确率 $\ge 7/9$ 过关。",
        'problems': [
            {
                'code': '7.1',
                'src': r"11--12 Q2 · 单选 3 分",
                'star': 0,
                'tag': '变上限积分方程化一阶线性',
                'stmt': r"已知在 $(-\infty,+\infty)$ 上连续的函数 $f(x)$ 满足 $f(x)=x+1+\displaystyle\int_0^x f(t)\,\D t$，则当 $n\ge 2$ 时，$f^{(n)}(0)=$（\quad）",
                'choices': [r"$3$", r"$2$", r"$1$", r"$0$"],
                'choices_cols': 4,
                'ans': r"\text{B（即 }2\text{）}",
                'sol': (
                    r"先在原式令 $x=0$ 得初值 $f(0)=1$。因 $f$ 连续，两边对 $x$ 求导得 $f'(x)=1+f(x)$，"
                    r"即 $f'-f=1$。同乘 $\ee^{-x}$ 得 $(\ee^{-x}f)'=\ee^{-x}\Rightarrow f(x)=-1+C\ee^x$。"
                    r"代入 $f(0)=1$ 得 $C=2$，故 $f(x)=2\ee^x-1$。当 $n\ge 2$ 时 $f^{(n)}(x)=2\ee^x\Rightarrow f^{(n)}(0)=2$，选 B。"
                ),
                'tip': r"也可以不解方程：直接由 $f'(x)=1+f(x)$ 递推得 $f'(0)=2,\ f''(x)=f'(x)\Rightarrow f^{(n)}(0)=2$，10 秒出结果！",
            },
            {
                'code': '7.2',
                'src': r"09--10 Q8 · 填空 3 分",
                'star': 1,
                'tag': '含缩放变上限积分方程化一阶线性',
                'stmt': r"若连续函数 $f(x)$ 满足关系式 $f(x)=\displaystyle\int_0^{2x}f\!\left(\frac{t}{2}\right)\D t+3\ee^x$，则 $f(x)=$ \blank[2.0cm]。",
                'ans': r"f(x)=6\ee^{2x}-3\ee^x",
                'sol': (
                    r"在积分中令 $u=\dfrac{t}{2}$（$\D t=2\,\D u$），原式化为 $f(x)=2\int_0^x f(u)\,\D u+3\ee^x$。"
                    r"令 $x=0$ 得 $f(0)=3$；两边求导得 $f'(x)=2f(x)+3\ee^x$，即 $f'-2f=3\ee^x$。"
                    r"同乘积分因子 $\ee^{-2x}$ 得 $(\ee^{-2x}f)'=3\ee^{-x}\Rightarrow \ee^{-2x}f=-3\ee^{-x}+C$，"
                    r"即 $f(x)=C\ee^{2x}-3\ee^x$。由 $f(0)=3$ 得 $C=6$，故 $f(x)=6\ee^{2x}-3\ee^x$。"
                ),
                'tip': r"看到 $\int_0^{2x}f(t/2)\,\D t$ 先换元 $u=t/2$ 把自变量对齐，求导更稳；若直接对 $2x$ 复合求导，系数 $2$ 同样来自链式法则。",
            },
            {
                'code': '7.3',
                'src': r"10--11 Q16 · 解答 10 分",
                'star': 2,
                'tag': '含参变上限积分方程化二阶常系数初值',
                'stmt': r"求可积函数 $f(x)$，使得 $f(x)=\ee^{\pi(x-1)}+\pi^2\displaystyle\int_1^x(t-x)f(t)\,\D t$。",
                'ans': r"f(x)=\frac12\bigl(\ee^{\pi(x-1)}-\cos\pi x-\sin\pi x\bigr)",
                'sol': (
                    r"把 $x$ 提到积分号外：$f(x)=\ee^{\pi(x-1)}+\pi^2\int_1^x tf(t)\,\D t-\pi^2 x\int_1^x f(t)\,\D t$。"
                    r"由 $f$ 可积知积分连续，故 $f$ 连续，从而积分可导、$f$ 可导（进而二阶可导）。"
                    r"令 $x=1$ 得 $f(1)=1$。求一次导："
                    r"$f'(x)=\pi\ee^{\pi(x-1)}+\pi^2 xf(x)-\pi^2\int_1^x f(t)\,\D t-\pi^2 xf(x)=\pi\ee^{\pi(x-1)}-\pi^2\int_1^x f(t)\,\D t$，"
                    r"令 $x=1$ 得 $f'(1)=\pi$。再求一次导：$f''(x)=\pi^2\ee^{\pi(x-1)}-\pi^2 f(x)$，即 $f''+\pi^2 f=\pi^2\ee^{\pi(x-1)}$。"
                    r"齐次通解 $C_1\cos\pi x+C_2\sin\pi x$，设特解 $A\ee^{\pi(x-1)}$ 得 $2\pi^2 A=\pi^2\Rightarrow A=\dfrac12$。"
                    r"代入 $f(1)=1,\ f'(1)=\pi$ 得 $\frac12-C_1=1\Rightarrow C_1=-\frac12$，$\frac{\pi}{2}-\pi C_2=\pi\Rightarrow C_2=-\frac12$，"
                    r"故 $f(x)=\dfrac12\bigl(\ee^{\pi(x-1)}-\cos\pi x-\sin\pi x\bigr)$。"
                ),
                'tip': r"下限是 $x=1$ 不是 $0$！千万注意 $\cos\pi=-1$，代入 $x=1$ 时符号别当成 $+1$。",
            },
            {
                'code': '7.4',
                'src': r"22--23 Q31 · 单选 4 分（五选一）",
                'star': 2,
                'tag': '卷积型积分方程化二阶常系数初值',
                'stmt': r"若连续函数 $y=y(x)$ 满足 $\displaystyle\int_0^x t\,y(x-t)\,\D t=3\sin(2x)-5-y(x)$，则 $y\!\left(\dfrac{\pi}{4}\right)=$（\quad）",
                'choices': [
                    r"$2-3\sqrt{2}$",
                    r"$2-\dfrac{7}{\sqrt{2}}$",
                    r"$4-3\sqrt{2}$",
                    r"$4-\dfrac{7}{\sqrt{2}}$",
                    r"$4-6\sqrt{2}$",
                ],
                'choices_cols': 3,
                'ans': r"\text{D，即 }4-\frac{7}{\sqrt{2}}",
                'sol': (
                    r"在积分中作卷积换元 $u=x-t$（$\D t=-\D u$），得 "
                    r"$\int_0^x(x-u)y(u)\,\D u=x\int_0^x y(u)\,\D u-\int_0^x uy(u)\,\D u=3\sin 2x-5-y(x)$。"
                    r"令 $x=0$ 得 $y(0)=-5$。两边求一次导得 $\int_0^x y(u)\,\D u=6\cos 2x-y'(x)$，令 $x=0$ 得 $y'(0)=6$。"
                    r"再求导得 $y(x)=-12\sin 2x-y''(x)$，即 $y''+y=-12\sin 2x$。"
                    r"齐次通解 $C_1\cos x+C_2\sin x$；设特解 $A\sin 2x+B\cos 2x$ 得 $-3A=-12,\ B=0\Rightarrow y^*=4\sin 2x$。"
                    r"由 $y(0)=C_1=-5$，$y'(0)=C_2+8=6\Rightarrow C_2=-2$，故 $y(x)=-5\cos x-2\sin x+4\sin 2x$。"
                    r"代入 $x=\dfrac{\pi}{4}$ 得 $y(\pi/4)=-\dfrac{7}{\sqrt{2}}+4$，选 D。"
                ),
                'tip': r"遇到 $\int_0^x g(t)y(x-t)\,\D t$ 永远第一动作令 $u=x-t$，把 $x$ 从未知函数内部挪出来！",
            },
            {
                'code': '7.5',
                'src': r"20--21 Q17 · 解答 10 分",
                'star': 2,
                'tag': '积分方程化二阶齐次 + 特征根渐近 + 反常积分',
                'stmt': r"已知常数 $a<0$，二阶可导函数 $f(x)$ 满足 $f(x)=1+x+\displaystyle\int_0^x(a-x+t)f(t)\,\D t$。(1) 求 $f(x)$ 所满足的二阶微分方程；(2) 求 $\displaystyle\lim_{x\to+\infty}f(x)$ 和 $\displaystyle\lim_{x\to+\infty}f'(x)$；(3) 计算广义积分 $\displaystyle\int_0^{+\infty}f(x)\,\D x$。",
                'ans': r"(1)\ f''-af'+f=0\text{；}\quad (2)\ \text{均为 }0\text{；}\quad (3)\ 1",
                'sol': (
                    r"(1) 拆开积分：$f(x)=1+x+(a-x)\int_0^x f(t)\,\D t+\int_0^x tf(t)\,\D t$。"
                    r"求一次导得 $f'(x)=1+af(x)-\int_0^x f(t)\,\D t$（记为式 $\ast$）；再求导得 $f''(x)=af'(x)-f(x)$，"
                    r"即 $f''-af'+f=0$（附初值 $f(0)=1,\ f'(0)=1+a$）。"
                    r"(2) 特征方程 $r^2-ar+1=0$，判别式 $\Delta=a^2-4$，已知 $a<0$："
                    r"① $a<-2$ 时两实根和 $r_1+r_2=a<0$、积 $r_1r_2=1>0$，故两根均严格为负；"
                    r"② $a=-2$ 时二重负实根 $r=-1<0$；"
                    r"③ $-2<a<0$ 时共轭复根 $r=\frac{a}{2}\pm\mathrm{i}\frac{\sqrt{4-a^2}}{2}$，实部 $\frac{a}{2}<0$。"
                    r"三种情形下通解及其一阶导数当 $x\to+\infty$ 时均指数衰减到 $0$，故两极限均为 $0$。"
                    r"(3) 在式 $\ast$ 中移项得 $\int_0^x f(t)\,\D t=1+af(x)-f'(x)$，令 $x\to+\infty$ 并代入 (2)，立刻得 $\int_0^{+\infty}f(x)\,\D x=1$。"
                ),
                'tip': r"第 (3) 问神来之笔：根本不需要解出 $f(x)$ 显式表达式，直接回头看一阶导式 $\ast$ 取极限一步出 1！",
            },
            {
                'code': '7.6',
                'src': r"22--23 Q30 · 单选 4 分（五选一）",
                'star': 2,
                'tag': '变上限积分方程化缺 $x$ 型二阶',
                'stmt': r"设函数 $y=y(x)$ 二阶可导，$y(0)=\sqrt[6]{\ee}$，且满足 $yy'=\displaystyle\int_0^x[y(t)]^3\,\D t+2$，则 $(y')^2$ 满足（\quad）",
                'choices': [
                    r"$(y')^2=-\dfrac{y^3}{5}+\left(4+\dfrac{\ee^{5/6}}{5}\right)y^{-2}$",
                    r"$(y')^2=-\dfrac{2y^3}{5}+\left(4+\dfrac{2\ee^{5/6}}{5}\right)y^{-2}$",
                    r"$(y')^2=\dfrac{y^3}{5}+\left(4-\dfrac{\ee^{5/6}}{5}\right)y^{-2}$",
                    r"$(y')^2=\dfrac{3y^3}{5}+\left(4-\dfrac{3\ee^{5/6}}{5}\right)y^{-2}$",
                    r"$(y')^2=\dfrac{2y^3}{5}+\left(4-\dfrac{2\ee^{5/6}}{5}\right)y^{-2}$",
                ],
                'choices_cols': 1,
                'ans': r"\text{E}",
                'sol': (
                    r"原式令 $x=0$ 得 $y(0)y'(0)=2$。两边对 $x$ 求导得 $yy''+(y')^2=y^3$（缺 $x$ 型二阶方程）。"
                    r"令 $p=y',\ y''=p\dfrac{\D p}{\D y}$，记 $z=p^2=(y')^2$，则 $p\dfrac{\D p}{\D y}=\dfrac12\dfrac{\D z}{\D y}$，"
                    r"方程化为关于 $z(y)$ 的一阶线性方程：$\dfrac12 y\dfrac{\D z}{\D y}+z=y^3\Rightarrow \dfrac{\D z}{\D y}+\dfrac2y z=2y^2$。"
                    r"同乘积分因子 $y^2$ 得 $(y^2z)'=2y^4$，积分得 $y^2z=\dfrac25 y^5+C\Rightarrow (y')^2=\dfrac25 y^3+Cy^{-2}$。"
                    r"由初值 $y(0)=\ee^{1/6}$ 与 $[y(0)y'(0)]^2=y(0)^2z(0)=4$，得 $4=\dfrac25\ee^{5/6}+C\Rightarrow C=4-\dfrac25\ee^{5/6}$，选 E。"
                ),
                'tip': r"也可以直接在 $yy''+(y')^2=y^3$ 两边同乘 $2y^2y'$ 凑导数 $\bigl(y^2(y')^2\bigr)'=2y^4y'=(\frac25 y^5)'$！另注：22--23 答案册 p24 解法一末行误粘了 A 项公式，标答 E 正确。",
            },
            {
                'code': '7.7',
                'src': r"16--17 Q17 · 解答 12 分",
                'star': 2,
                'tag': '泛函微分方程消元化二阶常系数初值',
                'stmt': r"设 $f(x)$ 具有二阶导数，且 $f(x)+f'(\pi-x)=\sin x$，$f\!\left(\dfrac{\pi}{2}\right)=0$。(1) 证明：$f''(x)-f'(\pi-x)=\cos x$；(2) 求 $f(x)$ 的表达式。",
                'ans': r"f(x)=\frac12 x\sin x-\frac12 x\cos x-\frac{\pi}{4}\sin x+\frac{\pi-2}{4}\cos x",
                'sol': (
                    r"(1) 在已知等式中用 $\pi-x$ 替换 $x$，因 $\sin(\pi-x)=\sin x$，得 $f(\pi-x)+f'(x)=\sin x$（式 $\ast$）。"
                    r"式 $\ast$ 两边对 $x$ 求导，注意链式法则 $\frac{\D}{\D x}f(\pi-x)=-f'(\pi-x)$，即得 $-f'(\pi-x)+f''(x)=\cos x$，证毕。"
                    r"(2) 将已知等式与 (1) 结论相加消去 $f'(\pi-x)$，得二阶常系数非齐次方程 $f''(x)+f(x)=\sin x+\cos x$。"
                    r"初值：已知 $f(\frac{\pi}{2})=0$，代入原等式得 $0+f'(\frac{\pi}{2})=\sin\frac{\pi}{2}=1$。"
                    r"齐次通解 $C_1\sin x+C_2\cos x$；因 $\pm\mathrm{i}$ 为特征单根，设特解 $y^*=x(A\sin x+B\cos x)$，"
                    r"由 $(y^*)''+y^*=2A\cos x-2B\sin x=\sin x+\cos x$ 得 $A=\dfrac12,\ B=-\dfrac12$。"
                    r"通解 $f(x)=\dfrac12 x\sin x-\dfrac12 x\cos x+C_1\sin x+C_2\cos x$。"
                    r"代入 $f(\frac{\pi}{2})=0$ 得 $\frac{\pi}{4}+C_1=0\Rightarrow C_1=-\dfrac{\pi}{4}$；"
                    r"代入 $f'(\frac{\pi}{2})=1$ 得 $\frac12+\frac{\pi}{4}-C_2=1\Rightarrow C_2=\dfrac{\pi-2}{4}$，即得所求。"
                ),
                'tip': r"反射型泛函微分方程（含 $x$ 与 $a-x$）通法：先做对称替换 $x\mapsto a-x$，再求导消去反射项！",
            },
            {
                'code': '7.8',
                'src': r"17--18 Q16 · 解答 10 分",
                'star': 2,
                'tag': '几何弧长建模化缺 $y$ 型二阶',
                'stmt': r"设函数 $y(x)$ 具有连续的导函数，曲线段 $y=y(x)$（$x\in[0,1]$）过原点 $O$，且曲线上任意点 $P$ 处的切线的斜率恒等于曲线段 $OP$ 的弧长，求 $y(x)$。",
                'ans': r"y(x)=\cosh x-1=\frac{\ee^x+\ee^{-x}}{2}-1\quad(x\in[0,1])",
                'sol': (
                    r"由弧长公式与题意列出积分方程：$y'(x)=\displaystyle\int_0^x\sqrt{1+[y'(t)]^2}\,\D t$，"
                    r"过原点得 $y(0)=0$，在方程令 $x=0$ 得 $y'(0)=0$。"
                    r"两边对 $x$ 求导得缺 $y$ 型二阶方程 $y''=\sqrt{1+(y')^2}$。令 $p=y'$，分离变量："
                    r"$\dfrac{\D p}{\sqrt{1+p^2}}=\D x\Rightarrow \ln\!\left(p+\sqrt{1+p^2}\right)=x+C_1$。"
                    r"代入 $p(0)=y'(0)=0$ 得 $C_1=0$，故 $p+\sqrt{1+p^2}=\ee^x$，取倒数得 $\sqrt{1+p^2}-p=\ee^{-x}$，"
                    r"两式相减除以 2 得 $y'=p=\dfrac{\ee^x-\ee^{-x}}{2}=\sinh x$。"
                    r"再积分得 $y=\cosh x+C_2$，由 $y(0)=0$ 得 $C_2=-1$，故 $y(x)=\cosh x-1=\dfrac{\ee^x+\ee^{-x}}{2}-1$。"
                ),
                'tip': r"由 $p+\sqrt{1+p^2}=\ee^x$ 反解 $p$ 时，利用 $(\sqrt{1+p^2}+p)(\sqrt{1+p^2}-p)=1$ 取倒数相减，两行秒解！",
            },
            {
                'code': '7.9',
                'src': r"17--18 Q17 · 解答 10 分",
                'star': 2,
                'tag': '函数极限恒等式导出一阶可分离',
                'stmt': r"已知函数 $f(x)$ 在 $[0,+\infty)$ 上连续且最小值为 $\ee$，又对于任意的正数 $x$ 成立 $\displaystyle\lim_{h\to 0}\frac{[f(x+h+hx)]^{\frac1h}}{[f(x)]^{\frac1h+1}}=1$，试求出所有满足前述条件的函数 $f(x)$。",
                'ans': r"f(x)=\ee^{x+1}\quad(x\ge 0)",
                'sol': (
                    r"因 $f(x)\ge\ee>1$，取对数有意义。对极限式两边取自然对数（利用 $\ln$ 连续性）："
                    r"\[\lim_{h\to 0}\left[\frac{\ln f(x+h(1+x))-\ln f(x)}{h}-\ln f(x)\right]=0.\]"
                    r"令 $g(x)=\ln f(x)\ge 1$，上式说明 $g(x)$ 在 $x>0$ 处可导，且 $(1+x)g'(x)=g(x)$！"
                    r"（注意极限变量增量是 $\Delta x=h(1+x)$，故 $\frac{g(x+h(1+x))-g(x)}{h}=(1+x)\frac{g(x+\Delta x)-g(x)}{\Delta x}\to(1+x)g'(x)$。）"
                    r"分离变量 $\dfrac{\D g}{g}=\dfrac{\D x}{1+x}$，积分得 $\ln g(x)=\ln(1+x)+C_1\Rightarrow g(x)=C(x+1)$（$x>0$）。"
                    r"由连续性延拓至 $x=0$，得 $f(x)=\ee^{C(x+1)}$（$x\ge 0$）。"
                    r"若 $C<0$ 则 $x\to+\infty$ 时 $f(x)\to 0<\ee$，矛盾；故 $C\ge 0$，最小值为 $f(0)=\ee^C=\ee\Rightarrow C=1$。"
                    r"因此唯一满足条件的函数是 $f(x)=\ee^{x+1}$。"
                ),
                'tip': r"遇 $1^\infty$ 型含未知函数的极限恒等式，一律先取对数把它还原成导数定义，再解微分方程！注：17--18 答案页末段曾笔误把 $\ee^{C(x+1)}$ 写成 $C\ee^{x+1}$，切勿仿照。",
            },
        ],
    },
]
