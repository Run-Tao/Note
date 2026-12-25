# -*- coding: utf-8 -*-
"""生成《微分方程真题与分级题库》空白卷 + 答案册两份 LaTeX 源码。

数据真源：
  - _ode_workbook_stats.json（由 _verify_ode_workbook.py 自动算出，禁止手填统计数字）
  - _ode_wb_modules.py（模块 1–7：54 真题 + 8 补题 = 62 题）
  - _ode_wb_mocks.py（混合限时卷 A、B：16 题）

输出：
  - 讲义_微分方程真题与分级题库_空白卷_12-25.tex
  - 讲义_微分方程真题与分级题库_答案册_12-25.tex

用法：D:/anaconda3/python.exe _build_ode_workbook.py
"""
from __future__ import annotations

import json
import os
import re
import sys

from _ode_wb_mocks import MOCK_SETS
from _ode_wb_modules import MODULES

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, ValueError):
    pass

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
STATS_PATH = os.path.join(SRC_DIR, '_ode_workbook_stats.json')
BLANK_TEX = os.path.join(SRC_DIR, '讲义_微分方程真题与分级题库_空白卷_12-25.tex')
ANS_TEX = os.path.join(SRC_DIR, '讲义_微分方程真题与分级题库_答案册_12-25.tex')


def load_stats() -> dict:
    with open(STATS_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def sanity_check(stats: dict) -> None:
    """生成前结构一致性闸门：核对题数、分值、花括号平衡、危险字符。"""
    mod_total = sum(len(m['problems']) for m in MODULES)
    mock_total = sum(len(ms['problems']) for ms in MOCK_SETS)
    assert mod_total == 62, f'模块总题数应为 62，实际 {mod_total}'
    assert mock_total == 16, f'混合卷总题数应为 16，实际 {mock_total}'
    for m in MODULES:
        k = m['key']
        want = stats['by_module'][k]['count'] + stats['supp_counts'][k]
        got = len(m['problems'])
        assert got == want, f'{k} 题数不符：期望 {want}，实际 {got}'
    for ms, key in zip(MOCK_SETS, ['mock_A_scores', 'mock_B_scores']):
        got_scores = [p['pts'] for p in ms['problems']]
        assert got_scores == stats[key], f'{ms["key"]} 分值序列不符：{got_scores} vs {stats[key]}'

    # 检查常见 LaTeX 雷区（裸 Unicode 希腊/不等号、未转义 \dd 当微分、裸 ____）
    bad_chars = ['≤', '≥', '≠', '√', '∞', 'ε', 'δ', 'π', 'λ', 'α', 'β']
    all_probs = [p for m in MODULES for p in m['problems']] + [p for ms in MOCK_SETS for p in ms['problems']]
    for p in all_probs:
        for fld in ('stmt', 'ans', 'sol', 'tip'):
            val = p.get(fld, '')
            for ch in bad_chars:
                assert ch not in val, f'{p["code"]}.{fld} 含裸 Unicode 字符 {ch!r}'
            assert '____' not in val, f'{p["code"]}.{fld} 含裸下划线 ____'
            assert r'\ii' not in val, f'{p["code"]}.{fld} 含未定义宏 \\ii'
        # ans 放入数学模式，禁裸中文分号
        ans_no_text = re.sub(r'\\text\{[^}]*\}', '', p['ans'])
        assert '；' not in ans_no_text and '，' not in ans_no_text, f'{p["code"]}.ans 数学模式含裸中文标点: {p["ans"]}'
        for ch_opt in p.get('choices', []):
            for ch in bad_chars:
                assert ch not in ch_opt, f'{p["code"]} 选项含裸 Unicode {ch!r}'
    print(f'[GATE PASS] 结构校验通过：模块 {mod_total} 题 + 混合卷 {mock_total} 题 = {mod_total + mock_total} 题，0 雷区字符')


def render_choices(choices: list[str], cols: int) -> str:
    labels = ['A', 'B', 'C', 'D', 'E']
    if cols == 1:
        lines = [r'\begin{enumerate}[label=\textbf{(\Alph*)},itemsep=1.5pt,topsep=2pt,leftmargin=2.4em]']
        for opt in choices:
            lines.append(f'  \\item {opt}')
        lines.append(r'\end{enumerate}')
        return '\n'.join(lines) + '\n'
    elif cols == 2:
        rows = []
        for i in range(0, len(choices), 2):
            left = f'\\textbf{{({labels[i]})}} {choices[i]}'
            right = f'\\textbf{{({labels[i+1]})}} {choices[i+1]}' if i + 1 < len(choices) else ''
            suffix = r' \\[3.5pt]' if i + 2 < len(choices) else r' \\'
            rows.append(f'  {left} & {right}{suffix}')
        return (
            '\\par\\nopagebreak\\vspace{3pt}\n'
            '\\noindent\\begin{tabularx}{\\linewidth}{@{}X@{\\hspace{0.5cm}}X@{}}\n'
            + '\n'.join(rows) + '\n'
            '\\end{tabularx}\\par\n'
        )
    elif cols == 3:
        rows = []
        for i in range(0, len(choices), 3):
            cells = []
            for j in range(3):
                idx = i + j
                if idx < len(choices):
                    cells.append(f'\\textbf{{({labels[idx]})}} {choices[idx]}')
                else:
                    cells.append('')
            suffix = r' \\[5pt]' if i + 3 < len(choices) else r' \\'
            rows.append('  ' + ' & '.join(cells) + suffix)
        return (
            '\\par\\nopagebreak\\vspace{3pt}\n'
            '\\noindent\\begin{tabularx}{\\linewidth}{@{}X@{\\hspace{0.3cm}}X@{\\hspace{0.3cm}}X@{}}\n'
            + '\n'.join(rows) + '\n'
            '\\end{tabularx}\\par\n'
        )
    else:  # 4 columns
        cells = [f'\\textbf{{({labels[i]})}} {choices[i]}' for i in range(len(choices))]
        return (
            '\\par\\nopagebreak\\vspace{2pt}\n'
            '\\noindent\\begin{tabularx}{\\linewidth}{@{}X X X X@{}}\n'
            '  ' + ' & '.join(cells) + ' \\\\\n'
            '\\end{tabularx}\\par\n'
        )


def preamble(title: str, subtitle: str, header: str) -> str:
    return f"""% !TeX program = xelatex
% 自动生成（_build_ode_workbook.py），修改题目请改 _ode_wb_modules.py / _ode_wb_mocks.py 后重跑
\\documentclass[11pt,a4paper]{{ctexart}}
\\usepackage[color]{{tlnote}}
\\usepackage{{needspace}}

\\title{{{title}}}
\\author{{陶理}}
\\noteheader{{{header}}}
\\docdate{{2026-12-25}}

\\makeatletter
\\newcommand{{\\showtitle}}{{\\@title}}
\\newcommand{{\\showauthor}}{{\\@author}}
\\newcommand{{\\showdate}}{{\\@date}}
\\makeatother

\\begin{{document}}

\\begin{{center}}
  {{\\LARGE\\bfseries\\color{{tlblue}}\\showtitle\\par}}
  \\vspace{{0.3em}}
  {{\\small\\color{{tlquiet}}{subtitle}\\par}}
  \\vspace{{0.2em}}
  {{\\small\\showauthor\\quad\\showdate\\par}}
\\end{{center}}
\\vspace{{-0.2em}}
\\noindent{{\\color{{tlrule}}\\rule{{\\textwidth}}{{0.5pt}}}}
"""


def build_stats_table(stats: dict) -> str:
    short_labels = {
        'M1': '一阶可分离、线性代换与齐次',
        'M2': '一阶线性（含反视 $x(y)$）与伯努利',
        'M3': '二阶可降阶（缺 $y$ 与缺 $x$）',
        'M4': '二阶常系数线性方程',
        'M5': '解的结构、概念与定性性质',
        'M6': '变系数（欧拉/降阶）与分段光滑',
        'M7': '积分方程、泛函与几何/极限建模',
    }
    rows = []
    for m in MODULES:
        k = m['key']
        d = stats['by_module'][k]
        sc = stats['supp_counts'][k]
        tot = d['count'] + sc
        rows.append(
            f'  {k} & {short_labels[k]} & {d["count"]} 题（{d["pct"]}\\%） & {d["pts"]} 分 & {d["years"]}/18 & {sc} 题 & \\textbf{{{tot} 题}} \\\\'
        )
    total_real = stats['total_real']
    total_pts = stats['total_pts']
    total_supp = sum(stats['supp_counts'].values())
    total_mod = total_real + total_supp
    return (
        '\\begin{center}\\footnotesize\n'
        '\\renewcommand{\\arraystretch}{1.04}\n'
        '\\begin{tabularx}{\\textwidth}{@{}l X c c c c c@{}}\n'
        '\\toprule\n'
        '\\textbf{编号} & \\textbf{题型模块（对齐 12-20 重构版）} & \\textbf{真题数} & \\textbf{真题分} & \\textbf{覆盖卷} & \\textbf{补题} & \\textbf{合计} \\\\\n'
        '\\midrule\n'
        + '\n'.join(rows) + '\n'
        '\\midrule\n'
        f'  合计 & 18 套期末真题（08--26）+ 补题 & {total_real} 题（100\\%） & {total_pts} 分 & 18/18 & {total_supp} 题 & \\textbf{{{total_mod} 题}} \\\\\n'
        '  卷 A/B & 末尾 2 套不标类型混合限时卷 & --- & 各 40 分 & 盲判训练 & 16 题 & \\textbf{16 题} \\\\\n'
        '\\bottomrule\n'
        '\\end{tabularx}\n'
        '\\end{center}\n'
    )


def build_blank(stats: dict) -> str:
    s = preamble(
        '微分方程真题与分级题库 · 空白卷',
        '18 套交大期末真题全量（08--26）+ 梯度补题 + 2 套盲判混合限时卷 · 共 78 题',
        '高等数学 I · 微分方程真题与分级题库（空白卷）',
    )
    s += f"""
\\begin{{notebox}}[这本「纯题本」怎么用（答案与详解在独立答案册）]
\\small
\\begin{{itemize}}[itemsep=0.8pt,topsep=1pt]
  \\item \\textbf{{纯题本、零剧透}}：本册只放题目与统计导航，\\textbf{{不含讲解与答案}}。请先闭卷独立动笔，做完一整块再翻《答案册》对答案与回炉。
  \\item \\textbf{{题源与统计}}：完整收录上海交大 2008--2026 共 {stats['total_papers']} 套高数 A 期末卷全部 \\textbf{{{stats['total_real']} 道}}核心微分方程原题（累计 {stats['total_pts']} 分，卷均 {stats['avg_pts_per_paper']} 分，每卷 {stats['min_count']}--{stats['max_count']} 题、{stats['min_pts']}--{stats['max_pts']} 分），另配 8 道梯度补题与 16 道原创混合限时题，共 \\textbf{{78 题}}。
  \\item \\textbf{{去重标记}}：标有「同 12-20 讲义」的 10 题为近三年原题，若已刷熟可跳过或限时二刷；其余 \\textbf{{68 题全部零重复}}。标 $\\star$ 为进阶/压轴题。
  \\item \\textbf{{口径与边界}}：官方考纲未公布，下表仅反映这 18 套真题分布，不作「必考」推断；22--23 学年为全五选一单选卷；另有 2 道边缘证明题（20--21 Q18 积分因子证单调、24--25 Q18 微分不等式，且后者扫描件倒置残缺）归入证明专题，未计入本册 54 题主池。
\\end{{itemize}}
\\end{{notebox}}

"""
    s += build_stats_table(stats)
    s += '\n\\vspace{-0.5em}\n{\\small\\linespread{1.02}\\selectfont\\setlength{\\parskip}{0pt}\\tableofcontents}\n'

    # Modules 1-7
    for m in MODULES:
        s += (
            f'\n\\clearpage\n\\phantomsection\n'
            f'\\section{{\\texorpdfstring{{{m["title"]}}}{{{m["toc_title"]}}}}}\n'
            f'\\noindent{{\\small\\color{{tlquiet}}对应讲义：{m["ref_sec"]} \\quad｜\\quad 题数：{len(m["problems"])} 题}}\n'
            f'\\vspace{{0.5em}}\n\n'
        )
        for p in m['problems']:
            star = '~$\\star$' if p['star'] >= 2 else ''
            s += f'\\needspace{{4\\baselineskip}}\n'
            s += f'\\noindent\\textbf{{{p["code"]}}}\\,{{\\footnotesize\\color{{tlquiet}}[{p["src"]}]}}{star}\\quad {p["stmt"]}\n'
            if 'choices' in p:
                s += render_choices(p['choices'], p.get('choices_cols', 2))
            else:
                s += '\\par\n'
            s += '\\vspace{0.52em}\n\n'

    # Mock Sets A & B (NO type labels!)
    for ms in MOCK_SETS:
        s += (
            f'\n\\clearpage\n\\phantomsection\n'
            f'\\section{{\\texorpdfstring{{{ms["title"]}}}{{{ms["toc_title"]}}}}}\n'
            f'\\begin{{warnbox}}[闭卷限时规则（不标类型，专练 5 秒判型）]\n'
            f'{ms["intro"]}\n'
            f'\\end{{warnbox}}\n\\vspace{{0.4em}}\n\n'
        )
        for p in ms['problems']:
            s += f'\\needspace{{4\\baselineskip}}\n'
            s += f'\\noindent\\textbf{{{p["code"]}.}}（{p["qtype"]}，{p["pts"]} 分）\\quad {p["stmt"]}\n'
            if 'choices' in p:
                s += render_choices(p['choices'], p.get('choices_cols', 2))
            else:
                s += '\\par\n'
            s += '\\vspace{0.85em}\n\n'

    # Receipt table on final page
    s += r"""
\clearpage
\phantomsection
\section{做题回执与卡壳记录表}

\begin{notebox}[记录纪律]
每刷完一个模块或一套混合卷当场填一行。\textbf{「卡壳点」比「错题」更有价值}——算对了但一开始卡住没认出题型的，一样记下来，对答案册回炉 12-20 重构版对应小节。当前初始做题回执为 0。
\end{notebox}

\begin{center}\small
\renewcommand{\arraystretch}{1.35}
\begin{tabularx}{\textwidth}{@{}l c c c X p{3.0cm}@{}}
\toprule
\textbf{板块} & \textbf{日期} & \textbf{用时} & \textbf{得分/题数} & \textbf{错题号与错因（第几步卡壳）} & \textbf{回炉完成} \\
\midrule
"""
    for m in MODULES:
        s += f'  {m["key"]}（{len(m["problems"])} 题） & & & /{len(m["problems"])} & & $\\square$ \\\\\n'
    for ms in MOCK_SETS:
        label = '混合卷 A' if ms['key'] == 'MockA' else '混合卷 B'
        s += f'  {label}（{ms["duration"]}） & & & /{ms["full_score"]} 分 & & $\\square$ \\\\\n'
    s += r"""\bottomrule
\end{tabularx}
\end{center}

\ver{18 套真题题面逐页高分辨率核实（档案见 \_ode\_exam\_archive\_08-26.md）；全部 78 题答案与统计由 \_verify\_ode\_workbook.py（180/180 PASS）锁定。}
\tagline{先闭卷动笔，再翻答案册；卡住超 5 分钟标星跳过，对答案时把「为什么没认出这一型」写进回执表。}

\end{document}
"""
    return s


def build_answers(stats: dict) -> str:
    s = preamble(
        '微分方程真题与分级题库 · 答案详解册',
        '与《空白卷》78 题一一对应 · 含判型标签、零跳步详解、民间答案勘误与验收线',
        '高等数学 I · 微分方程真题与分级题库（答案册）',
    )
    s += r"""
\begin{notebox}[怎么用这本答案册]
\begin{itemize}[itemsep=1.5pt,topsep=2pt]
  \item \textbf{做完一块再翻}：每题给出「\textbf{判型标签} + \textbf{最终答案} + \textbf{零跳步推导} + \textbf{卡点/勘误}」。混合限时卷 A、B 另附分步给分点与回炉路由。
  \item \textbf{全部答案经程序双重验算}：SymPy 符号残差（含初值、原积分/泛函方程回代）+ mpmath 高精度数值交叉验证，\texttt{\_verify\_ode\_workbook.py} \textbf{180/180 PASS}。
  \item \textbf{民间/自编参考答案勘误汇总}：排查 18 套历史答案册时，实测发现多处正题或选项错误，本册已全部订正并逐题标注：
  ① \textbf{12--13 Q9} 答案册误把 $\ee^{-2x}$ 抄成 $\ee^{2x}$ 致特解全错（订正解 $y=\sqrt{2x}$）；
  ② \textbf{24--25 Q4} 自编答案解析正确但选项字母误标 D（正确选 \textbf{B}）；
  ③ \textbf{08--09 Q16} 答案册额外多求的 $x(t)$ 常数项错（正题 $y(t)$ 无误）；
  ④ \textbf{22--23 Q30} 解法一末行误粘 A 项公式（标答 E 正确）；
  ⑤ 另有多处中间步或抄题笔误（13--14 Q15、16--17 Q16、17--18 Q17、21--22 Q17、23--24 Q10），本册均以原卷题面与脚本验算为准。
\end{itemize}
\end{notebox}

\tableofcontents
"""

    # Modules 1-7 answers
    for m in MODULES:
        s += (
            f'\n\\clearpage\n\\phantomsection\n'
            f'\\section{{\\texorpdfstring{{{m["title"]} · 详解}}{{{m["toc_title"]} · 详解}}}}\n'
            f'\\begin{{keypoint}}[本模块方法定位与验收线]\n'
            f'{m["brief"]}\\\\\n'
            f'\\textbf{{验收线}}：{m["gate"]}\n'
            f'\\end{{keypoint}}\n\\vspace{{0.3em}}\n\n'
        )
        for p in m['problems']:
            s += '\\needspace{6\\baselineskip}\n'
            s += (
                f'\\noindent\\textbf{{{p["code"]}}}\\,{{\\footnotesize\\color{{tlquiet}}[{p["src"]}]}}'
                f'\\quad\\kw{{【{p["tag"]}】}}\\par\\nopagebreak\n'
                f'\\noindent\\textbf{{答案：}}${p["ans"]}$\\par\\nopagebreak\n'
                f'\\noindent\\textbf{{详解：}}{p["sol"]}\\par\\nopagebreak\n'
            )
            if p.get('tip'):
                s += f'\\key{{{p["tip"]}}}\n'
            s += '\\vspace{0.55em}\n\n'

    # Mock Sets A & B answers
    for ms in MOCK_SETS:
        label = '卷 A' if ms['key'] == 'MockA' else '卷 B'
        s += (
            f'\n\\clearpage\n\\phantomsection\n'
            f'\\section{{\\texorpdfstring{{{ms["title"]} · 详解}}{{{ms["toc_title"]} · 详解}}}}\n'
            f'\\begin{{warnbox}}[{label} 验收线与回炉路由]\n'
            f'满分 {ms["full_score"]} 分，建议时间 {ms["duration"]}，\\textbf{{验收线 $\\ge {ms["pass_score"]}/{ms["full_score"]}$}}。'
            f'未达标不要急着加新题，按每题末尾标注的「回炉路由」把对应模块遮住重刷。\n'
            f'\\end{{warnbox}}\n\\vspace{{0.3em}}\n\n'
        )
        for p in ms['problems']:
            s += '\\needspace{6\\baselineskip}\n'
            s += (
                f'\\noindent\\textbf{{{p["code"]}.}}（{p["qtype"]}，{p["pts"]} 分）'
                f'\\quad\\kw{{【揭晓判型：{p["tag"]}】}}\\par\\nopagebreak\n'
                f'\\noindent\\textbf{{答案：}}${p["ans"]}$\\par\\nopagebreak\n'
                f'\\noindent\\textbf{{详解：}}{p["sol"]}\\par\\nopagebreak\n'
                f'\\key{{{p["tip"]} \\quad 回炉：{p["backref"]}。}}\n'
                '\\vspace{0.55em}\n\n'
            )

    # Quick Answer Key Summary Table at the end
    s += r"""
\clearpage
\phantomsection
\section{全册 78 题速查答案索引与总复核说明}

\noindent{\small 方便二刷快速对结果；详细推导见前文各模块对应题号。}
\vspace{0.4em}

\begin{center}\footnotesize
\renewcommand{\arraystretch}{1.02}
\begin{longtable}{@{}l l p{10.6cm}@{}}
\toprule
\textbf{题号} & \textbf{出处} & \textbf{最终答案} \\
\midrule
\endfirsthead
\toprule
\textbf{题号} & \textbf{出处} & \textbf{最终答案} \\
\midrule
\endhead
\midrule
\multicolumn{3}{r}{\scriptsize\color{tlquiet}（续下页）} \\
\endfoot
\bottomrule
\endlastfoot
"""
    for m in MODULES:
        for p in m['problems']:
            short_src = p['src'].split(' · ')[0]
            s += f'  {p["code"]} & {short_src} & ${p["ans"]}$ \\\\\n'
    for ms in MOCK_SETS:
        tag_m = '卷 A' if ms['key'] == 'MockA' else '卷 B'
        for p in ms['problems']:
            s += f'  {p["code"]} & {tag_m}（{p["pts"]}分） & ${p["ans"]}$ \\\\\n'

    s += r"""\end{longtable}
\end{center}

\ver{全部 78 题符号残差、初值、积分/泛函方程回代及 mpmath 数值验证均见脚本\\
\texttt{\_verify\_ode\_workbook.py}（180/180 PASS）；统计数据自动读取自 \texttt{\_ode\_workbook\_stats.json}，无手填数字。}
\tagline{刷题不回炉等于白刷：把做错或卡壳超过 3 分钟的题标星，隔两天闭卷重算同一题。}

\end{document}
"""
    return s


def main() -> int:
    stats = load_stats()
    sanity_check(stats)

    blank_src = build_blank(stats)
    ans_src = build_answers(stats)

    with open(BLANK_TEX, 'w', encoding='utf-8', newline='\r\n') as f:
        f.write(blank_src)
    with open(ANS_TEX, 'w', encoding='utf-8', newline='\r\n') as f:
        f.write(ans_src)

    print(f'Wrote {BLANK_TEX} ({len(blank_src)} chars)')
    print(f'Wrote {ANS_TEX} ({len(ans_src)} chars)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
