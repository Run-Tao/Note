# -*- coding: utf-8 -*-
"""微分方程真题与分级题库 · 两套不标类型的混合限时卷（卷 A 8 题 40 分 + 卷 B 8 题 40 分 = 16 题）。

全部原创零重复（不与 54 真题、8 补题、12-20 讲义限时卷、作业 30–34 重合）；
全部题解经 _verify_ode_workbook.py 180/180 PASS。
"""

MOCK_SETS = [
    {
        'key': 'MockA',
        'title': r"混合限时卷 A · 标准保底盲判卷（35 分钟 · 8 题 · 40 分）",
        'toc_title': '混合限时卷 A · 标准保底盲判卷（35 分钟 · 40 分）',
        'duration': '35 分钟',
        'full_score': 40,
        'pass_score': 32,
        'intro': (
            r"\textbf{本卷刻意不标任何题型}，专门训练考场「拿到题 5 秒内判型」的能力。"
            r"结构：2 道选择（各 3 分）+ 2 道填空（各 3 分）+ 4 道解答（6+7+7+8 分）= 40 分。"
            r"请掐表 \textbf{35 分钟} 闭卷完成，做完再翻答案册核对「判型揭晓 + 分步给分 + 验收线（$\ge 32/40$）」。"
        ),
        'problems': [
            {
                'code': 'A1',
                'pts': 3,
                'qtype': '单选',
                'tag': '二阶常系数特解设定（叠加 + 复根共振）',
                'backref': r"模块四（4.1--4.2）/ 重构版 \S 4.3",
                'stmt': r"微分方程 $y''+4y'+5y=x+\ee^{-2x}\sin x$ 的特解形式可以设为（\quad）",
                'choices': [
                    r"$Ax+B+\ee^{-2x}(C\cos x+D\sin x)$",
                    r"$Ax+B+x\ee^{-2x}(C\cos x+D\sin x)$",
                    r"$Ax+x\ee^{-2x}(C\cos x+D\sin x)$",
                    r"$x(Ax+B)+x\ee^{-2x}(C\cos x+D\sin x)$",
                ],
                'choices_cols': 2,
                'ans': r"\text{B}",
                'sol': (
                    r"\textbf{判型}：二阶常系数非齐次特解设定（叠加原理）。"
                    r"特征方程 $\lambda^2+4\lambda+5=0\Rightarrow\lambda=-2\pm\mathrm{i}$。"
                    r"右端拆两项：① $x$ 对应 $\alpha=0$ 非特征根，一次多项式须写满 $Ax+B$（排除 C、D）；"
                    r"② $\ee^{-2x}\sin x$ 对应 $-2\pm\mathrm{i}$ 恰是特征单根，必须乘 $x$ 且 $\cos,\sin$ 成对设 $x\ee^{-2x}(C\cos x+D\sin x)$（排除 A）。选 B。"
                    r"（精解核验：$A=\frac15,\ B=-\frac{4}{25},\ C=-\frac12,\ D=0$。）"
                ),
                'tip': r"给分点：特征根 1 分 + 多项式写满 $Ax+B$ 1 分 + 共振乘 $x$ 1 分。",
            },
            {
                'code': 'A2',
                'pts': 3,
                'qtype': '单选',
                'tag': '二阶常系数解的结构（由三解反求自由项）',
                'backref': r"模块五（5.4、5.7）/ 重构版 \S 4.1",
                'stmt': r"已知 $y_1=x^2+\ee^x,\ y_2=x^2+\ee^{-2x},\ y_3=x^2+\ee^x+2\ee^{-2x}$ 是某二阶常系数线性非齐次微分方程 $y''+py'+qy=f(x)$ 的三个解，则自由项 $f(x)=$（\quad）",
                'choices': [
                    r"$2+2x-2x^2$",
                    r"$2-2x-2x^2$",
                    r"$2+2x+2x^2$",
                    r"$2-2x+2x^2$",
                ],
                'choices_cols': 4,
                'ans': r"\text{A（即 }2+2x-2x^2\text{）}",
                'sol': (
                    r"\textbf{判型}：解的结构反求方程。"
                    r"作差得齐次解：$y_3-y_1=2\ee^{-2x}$，$y_1-y_2=\ee^x-\ee^{-2x}$，故齐次基解为 $\ee^x,\ \ee^{-2x}$，"
                    r"特征方程 $(\lambda-1)(\lambda+2)=\lambda^2+\lambda-2=0\Rightarrow p=1,\ q=-2$。"
                    r"又 $y^*=y_1-\ee^x=x^2$ 是原方程特解，代入 $y''+y'-2y$ 得 $f(x)=2+2x-2x^2$，选 A。"
                ),
                'tip': r"给分点：作差定特征根 $1,-2$ 得 2 分 + 简取特解 $x^2$ 代入得 1 分。",
            },
            {
                'code': 'A3',
                'pts': 3,
                'qtype': '填空',
                'tag': '反视 $x(y)$ 的一阶线性方程',
                'backref': r"模块二（2.4--2.8）",
                'stmt': r"微分方程 $(2x-y^3)y'=y$ 的通解为 \blank[3.0cm]。",
                'ans': r"x=-y^3+Cy^2\quad(\text{另含 }y=0)",
                'sol': (
                    r"\textbf{判型}：含 $x$ 的一次项与 $y^3$，立刻反视 $x$ 为 $y$ 的函数！"
                    r"当 $y\ne 0$ 时改写为 $\dfrac{\D x}{\D y}-\dfrac2y x=-y^2$。"
                    r"积分因子 $\mu(y)=y^{-2}$，同乘得 $(y^{-2}x)'=-1$，积分得 $y^{-2}x=-y+C\Rightarrow x=-y^3+Cy^2$（另含 $y=0$）。"
                ),
                'tip': r"交大填空王牌套路：反过来写 $\D x/\D y$ 三行搞定。",
            },
            {
                'code': 'A4',
                'pts': 3,
                'qtype': '填空',
                'tag': '可分离变量初值',
                'backref': r"模块一（1.1--1.2）/ 重构版 \S 2.1",
                'stmt': r"微分方程 $y'=x\ee^{x^2-y}$ 满足初始条件 $y(0)=0$ 的特解为 \blank[3.0cm]。",
                'ans': r"y=\ln\!\left(\frac{\ee^{x^2}+1}{2}\right)",
                'sol': (
                    r"\textbf{判型}：指数拆分后直接分离变量。"
                    r"$\ee^y\,\D y=x\ee^{x^2}\,\D x\Rightarrow \ee^y=\dfrac12\ee^{x^2}+C$。"
                    r"由 $y(0)=0$ 得 $1=\dfrac12+C\Rightarrow C=\dfrac12$，故 $y=\ln\!\left(\dfrac{\ee^{x^2}+1}{2}\right)$。"
                ),
                'tip': r"右端 $\int x\ee^{x^2}\,\D x=\frac12\ee^{x^2}$ 别漏 $\frac12$。",
            },
            {
                'code': 'A5',
                'pts': 6,
                'qtype': '解答',
                'tag': '一阶齐次初值',
                'backref': r"模块一（1.6--1.7）/ 重构版 \S 2.2",
                'stmt': r"求微分方程 $xy'=y+\sqrt{x^2+y^2}$（$x>0$）满足初始条件 $y(1)=0$ 的特解。",
                'ans': r"y=\frac{x^2-1}{2}\quad(x>0)",
                'sol': (
                    r"\textbf{判型}：$x>0$ 时两边同除 $x$ 得 $y'=\dfrac{y}{x}+\sqrt{1+\left(\dfrac{y}{x}\right)^2}$，是一阶齐次方程（2 分）。"
                    r"令 $u=\dfrac{y}{x}$，则 $u+xu'=u+\sqrt{1+u^2}\Rightarrow xu'=\sqrt{1+u^2}$。"
                    r"分离变量 $\dfrac{\D u}{\sqrt{1+u^2}}=\dfrac{\D x}{x}$，积分得 $\ln\!\left(u+\sqrt{1+u^2}\right)=\ln x+C$（4 分）。"
                    r"代入 $x=1,\ y=0\Rightarrow u(1)=0$，得 $0=0+C\Rightarrow C=0$，故 $u+\sqrt{1+u^2}=x$。"
                    r"取倒数得 $\sqrt{1+u^2}-u=\dfrac1x$，两式相减除以 2 得 $u=\dfrac{x-1/x}{2}=\dfrac{x^2-1}{2x}$，"
                    r"回代得 $y=\dfrac{x^2-1}{2}$（$x>0$）（6 分）。"
                ),
                'tip': r"注意 $x>0$ 保证了 $\sqrt{x^2}=x$；若题目未限 $x>0$ 则须分 $x>0$ 与 $x<0$ 讨论。",
            },
            {
                'code': 'A6',
                'pts': 7,
                'qtype': '解答',
                'tag': '缺 $y$ 型可降阶初值',
                'backref': r"模块三（3.1--3.3）/ 重构版 \S 3",
                'stmt': r"求微分方程 $(1+x^2)y''+2xy'=4x^3$ 满足初始条件 $y(0)=1,\ y'(0)=0$ 的特解。",
                'ans': r"y=\frac13 x^3-x+\arctan x+1",
                'sol': (
                    r"\textbf{判型}：方程缺 $y$，且左端恰好是乘积导数 $[(1+x^2)y']'=4x^3$！（2 分）"
                    r"（若按通法令 $p=y'$ 化首一 $p'+\frac{2x}{1+x^2}p=\frac{4x^3}{1+x^2}$，积分因子也是 $\mu=1+x^2$。）"
                    r"积分一次得 $(1+x^2)y'=x^4+C_1$；代入 $y'(0)=0$ 得 $C_1=0$，故 $y'=\dfrac{x^4}{1+x^2}$ （4 分）。"
                    r"多项式长除拆项：$\dfrac{x^4}{1+x^2}=\dfrac{(x^4-1)+1}{1+x^2}=x^2-1+\dfrac{1}{1+x^2}$。"
                    r"再积分得 $y=\dfrac13 x^3-x+\arctan x+C_2$，代入 $y(0)=1$ 得 $C_2=1$，"
                    r"所求特解为 $y=\dfrac13 x^3-x+\arctan x+1$（7 分）。"
                ),
                'tip': r"给分点：降阶积分一次定 $C_1=0$ 得 4 分；假分式拆分并积分定 $C_2=1$ 得 3 分。",
            },
            {
                'code': 'A7',
                'pts': 7,
                'qtype': '解答',
                'tag': '二阶常系数非齐次初值（叠加 + 单根共振）',
                'backref': r"模块四（4.5、4.8）/ 重构版 \S 4.2--\S 4.3",
                'stmt': r"求微分方程 $y''-3y'+2y=2\ee^x+4x$ 满足初值 $y(0)=3,\ y'(0)=4$ 的特解。",
                'ans': r"y=-4\ee^x+4\ee^{2x}-2x\ee^x+2x+3",
                'sol': (
                    r"\textbf{判型}：二阶常系数非齐次初值（叠加原理）。"
                    r"特征方程 $(\lambda-1)(\lambda-2)=0\Rightarrow \lambda_1=1,\ \lambda_2=2$，齐次通解 $Y=C_1\ee^x+C_2\ee^{2x}$（2 分）。"
                    r"分项求特解：① 对 $2\ee^x$（$1$ 为单根），设 $y_1^*=Ax\ee^x$，代入得 $-A=2\Rightarrow y_1^*=-2x\ee^x$；"
                    r"② 对 $4x$（$0$ 非根），设 $y_2^*=Bx+D$，代入得 $-3B+2(Bx+D)=4x\Rightarrow B=2,\ D=3$，即 $y_2^*=2x+3$（5 分）。"
                    r"通解 $y=C_1\ee^x+C_2\ee^{2x}-2x\ee^x+2x+3$。"
                    r"代入 $y(0)=C_1+C_2+3=3\Rightarrow C_1+C_2=0$；"
                    r"$y'(0)=C_1+2C_2-2+2=4\Rightarrow C_1+2C_2=4$，解得 $C_2=4,\ C_1=-4$。"
                    r"故特解为 $y=-4\ee^x+4\ee^{2x}-2x\ee^x+2x+3$（7 分）。"
                ),
                'tip': r"求 $y'(0)$ 时千万别漏掉特解 $-2x\ee^x+2x$ 的导数项（虽恰好 $-2+2=0$，过程必须写出）。",
            },
            {
                'code': 'A8',
                'pts': 8,
                'qtype': '解答',
                'tag': '伯努利方程初值（$n=2$）',
                'backref': r"模块二（2.10--2.11）/ 重构版 \S 2.4",
                'stmt': r"求微分方程 $xy'+y=y^2\ln x$（$x>0$）满足初始条件 $y(1)=1$ 的特解。",
                'ans': r"y=\frac{1}{\ln x+1}\quad(x>\ee^{-1})",
                'sol': (
                    r"\textbf{判型}：化首一为 $y'+\dfrac1x y=\dfrac{\ln x}{x}y^2$，是 $n=2$ 的伯努利方程（2 分）。"
                    r"因初值 $y(1)=1\ne 0$，两边同除 $y^2$ 并令 $z=\dfrac1y$（$z'=-y^{-2}y'$），"
                    r"化为一阶线性方程 $z'-\dfrac1x z=-\dfrac{\ln x}{x}$（4 分）。"
                    r"积分因子 $\mu=\dfrac1x$，同乘得 $\left(\dfrac{z}{x}\right)'=-\dfrac{\ln x}{x^2}$。"
                    r"分部积分：$\int\left(-\dfrac{\ln x}{x^2}\right)\D x=\dfrac{\ln x}{x}-\int\dfrac{\D x}{x^2}=\dfrac{\ln x+1}{x}+C$（6 分）。"
                    r"乘 $x$ 得 $z=\ln x+1+Cx$。由 $y(1)=1\Rightarrow z(1)=1$，得 $0+1+C=1\Rightarrow C=0$。"
                    r"回代 $y=1/z$ 得特解 $y=\dfrac{1}{\ln x+1}$（$x>\ee^{-1}$）（8 分）。"
                ),
                'tip': r"给分点：认出伯努利并正确变出 $z'-\frac1x z=-\frac{\ln x}{x}$ 得 4 分；分部积分定常数得 4 分。",
            },
        ],
    },
    {
        'key': 'MockB',
        'title': r"混合限时卷 B · 真题压轴冲高盲判卷（45 分钟 · 8 题 · 40 分）",
        'toc_title': '混合限时卷 B · 真题压轴冲高盲判卷（45 分钟 · 40 分）',
        'duration': '45 分钟',
        'full_score': 40,
        'pass_score': 30,
        'intro': (
            r"\textbf{本卷同样不标任何题型}，难度对标交大期末压轴与区分度题（有界性、欧拉复根、缺 $x$ 型、降幂共振、卷积积分方程、分段光滑衔接、变系数已知特解降阶）。"
            r"请掐表 \textbf{45 分钟} 闭卷完成，验收线 \textbf{$\ge 30/40$}。"
        ),
        'problems': [
            {
                'code': 'B1',
                'pts': 3,
                'qtype': '单选',
                'tag': '二阶常系数解的有界性充要条件',
                'backref': r"模块五（5.8--5.9）",
                'stmt': r"设实常数 $a,b$ 使得二阶常系数线性微分方程 $y''-2ay'+(a^2+1)y=x^2\ee^{bx}\cos x$ 的每一个解都在 $(0,+\infty)$ 上有界，则 $a,b$ 满足（\quad）",
                'choices': [
                    r"$a<0,\ b<0$",
                    r"$a\le 0,\ b<0$",
                    r"$a\le 0,\ b\le 0$",
                    r"$a\ge 0,\ b<0$",
                ],
                'choices_cols': 2,
                'ans': r"\text{B（即 }a\le 0,\ b<0\text{）}",
                'sol': (
                    r"\textbf{判型}：非齐次方程全部解有界 $\iff$ 齐次通解有界且特解有界。"
                    r"齐次特征方程 $(\lambda-a)^2+1=0\Rightarrow\lambda=a\pm\mathrm{i}$，为一对单共轭复根，"
                    r"通解 $Y=\ee^{ax}(C_1\cos x+C_2\sin x)$ 在 $(0,+\infty)$ 有界 $\iff a\le 0$（注意 $a=0$ 时 $\cos x,\sin x$ 有界！）。"
                    r"右端含 $x^2\ee^{bx}\cos x$，特解必含 $x^{2+k}\ee^{bx}$ 因子，在 $(0,+\infty)$ 有界 $\iff b<0$（$b=0$ 时多项式无界）。选 B。"
                ),
                'tip': r"警惕 $a=0$ 可取等号、$b=0$ 不可取等号！",
            },
            {
                'code': 'B2',
                'pts': 3,
                'qtype': '单选',
                'tag': '变上限积分方程求高阶导数',
                'backref': r"模块七（7.1--7.2）",
                'stmt': r"设连续函数 $f(x)$ 满足 $f(x)=\ee^{2x}-1-\displaystyle\int_0^x f(t)\,\D t$，则 $f'''(0)=$（\quad）",
                'choices': [r"$2$", r"$4$", r"$6$", r"$8$"],
                'choices_cols': 4,
                'ans': r"\text{C（即 }6\text{）}",
                'sol': (
                    r"\textbf{判型}：变上限积分方程求导化一阶线性。"
                    r"\textbf{解法一（直接递推，10 秒）}：令 $x=0$ 得 $f(0)=0$；"
                    r"逐次求导：$f'(x)=2\ee^{2x}-f(x)\Rightarrow f'(0)=2$；"
                    r"$f''(x)=4\ee^{2x}-f'(x)\Rightarrow f''(0)=4-2=2$；"
                    r"$f'''(x)=8\ee^{2x}-f''(x)\Rightarrow f'''(0)=8-2=6$，选 C。"
                    r"\textbf{解法二（显式求解）}：$f'+f=2\ee^{2x},\ f(0)=0\Rightarrow f(x)=\frac23(\ee^{2x}-\ee^{-x})$，求三阶导在 $0$ 处同样得 $\frac23(8+1)=6$。"
                ),
                'tip': r"选择题只问某一点的导数值时，递推法比解全方程快 5 倍且不易算错系数。",
            },
            {
                'code': 'B3',
                'pts': 3,
                'qtype': '填空',
                'tag': '欧拉方程（共轭复根）',
                'backref': r"模块六（6.1--6.2）",
                'stmt': r"微分方程 $x^2y''-xy'+2y=0$（$x>0$）的通解为 \blank[3.4cm]。",
                'ans': r"y=x\bigl(C_1\cos(\ln x)+C_2\sin(\ln x)\bigr)",
                'sol': (
                    r"\textbf{判型}：欧拉方程。令 $x=\ee^t$（$t=\ln x$），方程化为 $[D(D-1)-D+2]y=(D^2-2D+2)y=0$。"
                    r"特征根 $r=1\pm\mathrm{i}$，故 $y=\ee^t(C_1\cos t+C_2\sin t)=x\bigl(C_1\cos(\ln x)+C_2\sin(\ln x)\bigr)$。"
                ),
                'tip': r"千万别忘 $x^2y''$ 对应 $D(D-1)$ 而不是 $D^2$，少减一个 $D$ 会把特征方程写错！",
            },
            {
                'code': 'B4',
                'pts': 3,
                'qtype': '填空',
                'tag': '缺 $x$ 型可降阶初值',
                'backref': r"模块三（3.4--3.5）",
                'stmt': r"微分方程 $y''=\ee^{2y}$ 满足初始条件 $y(0)=0,\ y'(0)=1$ 的特解为 \blank[2.8cm]。",
                'ans': r"y=-\ln(1-x)\quad(x<1)",
                'sol': (
                    r"\textbf{判型}：缺 $x$ 型二阶可降阶。令 $p=y',\ y''=p\dfrac{\D p}{\D y}$，得 $p\,\D p=\ee^{2y}\,\D y$。"
                    r"积分得 $\dfrac12 p^2=\dfrac12\ee^{2y}+C_1$；代入 $y(0)=0,\ y'(0)=1$ 得 $C_1=0$，故 $p^2=\ee^{2y}$。"
                    r"由 $y'(0)=1>0$ 取正支 $y'=\ee^y$，分离变量 $\ee^{-y}\,\D y=\D x\Rightarrow -\ee^{-y}=x+C_2$。"
                    r"代入 $y(0)=0$ 得 $C_2=-1$，即 $\ee^{-y}=1-x\Rightarrow y=-\ln(1-x)$（$x<1$）。"
                ),
                'tip': r"开方 $p=\pm\ee^y$ 时必须用 $y'(0)=1>0$ 定正负号。",
            },
            {
                'code': 'B5',
                'pts': 6,
                'qtype': '解答',
                'tag': '二阶常系数非齐次（降幂 + 叠加 + 单根共振）',
                'backref': r"模块四（4.11--4.12）",
                'stmt': r"求微分方程 $y''-y'-2y=4\ee^{-x}\sin^2 x$ 的通解。",
                'ans': r"y=C_1\ee^{2x}+C_2\ee^{-x}-\frac23 x\ee^{-x}+\frac{\ee^{-x}}{13}(2\cos 2x+3\sin 2x)",
                'sol': (
                    r"\textbf{判型}：二阶常系数非齐次，右端先降幂！（1 分）"
                    r"特征方程 $(\lambda-2)(\lambda+1)=0\Rightarrow \lambda_1=2,\ \lambda_2=-1$，齐次通解 $Y=C_1\ee^{2x}+C_2\ee^{-x}$（2 分）。"
                    r"右端降幂：$4\ee^{-x}\sin^2 x=2\ee^{-x}-2\ee^{-x}\cos 2x$。利用平移恒等式 $L[u\ee^{-x}]=(u''-3u')\ee^{-x}$ 分求两特解："
                    r"① 对 $2\ee^{-x}$（$-1$ 单根）：设 $u_1=Ax$，则 $-3A=2\Rightarrow A=-\dfrac23$，$y_1^*=-\dfrac23 x\ee^{-x}$（4 分）；"
                    r"② 对 $-2\ee^{-x}\cos 2x$（$-1\pm 2\mathrm{i}$ 非根）：设 $u_2=B\cos 2x+D\sin 2x$，代入 $u_2''-3u_2'=-2\cos 2x$ 得 "
                    r"$(-4B-6D)\cos 2x+(6B-4D)\sin 2x=-2\cos 2x$，解得 $B=\dfrac{2}{13},\ D=\dfrac{3}{13}$（6 分）。"
                    r"叠加即得通解。"
                ),
                'tip': r"用 $L[u\ee^{-x}]=(u''-3u')\ee^{-x}$ 避免对 $\ee^{-x}\cos 2x$ 反复做乘积求导，零出错率！",
            },
            {
                'code': 'B6',
                'pts': 7,
                'qtype': '解答',
                'tag': '卷积型变上限积分方程化二阶常系数初值',
                'backref': r"模块七（7.3--7.4）",
                'stmt': r"求连续函数 $y(x)$，使其满足积分方程 $y(x)=2x+\displaystyle\int_0^x(x-t)y(t)\,\D t$。",
                'ans': r"y(x)=\ee^x-\ee^{-x}\quad(\text{即 }2\sinh x)",
                'sol': (
                    r"\textbf{判型}：含参变上限积分方程，先拆出 $x$ 再逐次求导。"
                    r"改写为 $y(x)=2x+x\int_0^x y(t)\,\D t-\int_0^x ty(t)\,\D t$，令 $x=0$ 得 $y(0)=0$（2 分）。"
                    r"求一次导得 $y'(x)=2+\int_0^x y(t)\,\D t$，令 $x=0$ 得 $y'(0)=2$（4 分）。"
                    r"再求一次导得 $y''(x)=y(x)$，即 $y''-y=0$（5 分）。"
                    r"特征根 $\lambda=\pm 1$，通解 $y=C_1\ee^x+C_2\ee^{-x}$。"
                    r"由 $y(0)=C_1+C_2=0,\ y'(0)=C_1-C_2=2$ 解得 $C_1=1,\ C_2=-1$，故 $y(x)=\ee^x-\ee^{-x}$（7 分）。"
                ),
                'tip': r"记住标准模式：$\frac{\D^2}{\D x^2}\int_0^x(x-t)y(t)\,\D t=y(x)$，且它在 $x=0$ 处的值与一阶导均为 $0$。",
            },
            {
                'code': 'B7',
                'pts': 7,
                'qtype': '解答',
                'tag': '分段微分方程 + 光滑衔接',
                'backref': r"模块六（6.7）/ 重构版 \S 5.1",
                'stmt': r"已知光滑曲线 $y=y(x)$ 经过点 $(0,2)$，当 $x\le 1$ 时满足 $y'+2xy=2x$，当 $x\ge 1$ 时满足 $y''-2y'+y=1$，求 $y(2)$ 的值。",
                'ans': r"y(2)=-1",
                'sol': (
                    r"\textbf{判型}：分段光滑衔接（左一阶线性 + 右二阶常系数重根）。"
                    r"左段（$x\le 1$）：$y'+2xy=2x$ 乘积分因子 $\ee^{x^2}$ 得 $(\ee^{x^2}y)'=2x\ee^{x^2}\Rightarrow y=1+C\ee^{-x^2}$。"
                    r"代入 $y(0)=2$ 得 $C=1$，故 $y=1+\ee^{-x^2}$。算出衔接点 $x=1$ 处的值与导数："
                    r"$y(1)=1+\ee^{-1}$， $y'(1)=-2\ee^{-1}$（3 分）。"
                    r"右段（$x\ge 1$）：$y''-2y'+y=1$，二重特征根 $\lambda=1$，常特解 $y^*=1$，通解 $y=1+(C_1+C_2x)\ee^x$（5 分）。"
                    r"由光滑衔接：$y(1)=1+(C_1+C_2)\ee=1+\ee^{-1}\Rightarrow C_1+C_2=\ee^{-2}$；"
                    r"$y'(1)=(C_1+2C_2)\ee=-2\ee^{-1}\Rightarrow C_1+2C_2=-2\ee^{-2}$。"
                    r"两式相减得 $C_2=-3\ee^{-2},\ C_1=4\ee^{-2}$，故右段为 $y=1+(4-3x)\ee^{x-2}$。"
                    r"代入 $x=2$ 得 $y(2)=1+(4-6)\ee^0=-1$（7 分）。"
                ),
                'tip': r"给分点：左段求解并算准 $y(1),y'(1)$ 得 3 分；右段通解 2 分；联立光滑条件定出 $y(2)=-1$ 得 2 分。",
            },
            {
                'code': 'B8',
                'pts': 8,
                'qtype': '解答',
                'tag': '变系数二阶已知特解反求 $p(x)$ + 降阶法',
                'backref': r"模块六（6.3--6.6）/ 重构版 \S 5.2",
                'stmt': r"已知 $y_1=x^2$ 是二阶变系数微分方程 $x(x-1)y''+p(x)y'+2y=0$（$x>1$）的一个解，求 $p(x)$ 及该方程的通解。",
                'ans': r"p(x)=1-2x\text{；}\quad y=C_1x^2+C_2(2x-1)",
                'sol': (
                    r"\textbf{判型}：变系数已知特解反求系数 + 降阶法/刘维尔公式。"
                    r"第一步：把 $y_1=x^2,\ y_1'=2x,\ y_1''=2$ 代入原方程得 $2x(x-1)+2x\,p(x)+2x^2=0$，"
                    r"整理得 $2x\,p(x)=2x-4x^2\Rightarrow p(x)=1-2x$（2 分）。"
                    r"第二步（降阶法）：令 $y=u(x)x^2$，则 $y'=u'x^2+2ux,\ y''=u''x^2+4u'x+2u$，代入 "
                    r"$x(x-1)y''+(1-2x)y'+2y=0$（$u$ 项自动消零），化为 $x^3(x-1)u''+x^2(2x-3)u'=0$（5 分）。"
                    r"（或直接用刘维尔公式：$P(x)=\dfrac{1-2x}{x(x-1)}=-\dfrac1x-\dfrac{1}{x-1}$，$\ee^{-\int P\D x}=x(x-1)$，"
                    r"故 $y_2=x^2\int\dfrac{x(x-1)}{x^4}\,\D x=x^2\int(x^{-2}-x^{-3})\,\D x=x^2(-x^{-1}+\frac12 x^{-2})=-x+\frac12$。）"
                    r"取常数倍化简的第二基解 $y_2=2x-1$，故通解为 $y=C_1x^2+C_2(2x-1)$（8 分）。"
                ),
                'tip': r"解出 $y_2=2x-1$ 后立刻代回原方程检验：$x(x-1)\cdot 0+(1-2x)\cdot 2+2(2x-1)=0$，3 秒锁定满分！",
            },
        ],
    },
]
