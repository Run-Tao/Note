# -*- coding: utf-8 -*-
"""把各卷 tex 源抽成纯正文（body）文件，供统一主文档 \\input。

做四件事：
1. 取 \\begin{document}...\\end{document} 之间（早期草稿 mock_exam.tex 无导言区，直接取全文）；
2. 去掉开头的标题 center 块与紧随的 \\vspace/\\rule/\\medskip；
3. 统一"一、二、三"分段标题写法：\\section*/\\subsection*/\\section{ → \\noindent\\textbf{；
4. 输出到 _unified/body_<key>.tex。

不改变任何题目文字。
"""
import os
import io

HERE = os.path.dirname(os.path.abspath(__file__))
HW = r'D:/Run_Tao/Homework/Advanced Mathematics/期中复习'
OUT = os.path.join(HERE, '_unified')
os.makedirs(OUT, exist_ok=True)

PARTS = [
    ('C',    os.path.join(HERE, '模拟卷C.tex'),   'exam'),
    ('Cans', os.path.join(HERE, '模拟卷C_答案.tex'), 'exam'),
    ('A',    os.path.join(HERE, '模拟卷A.tex'),   'exam'),
    ('Aans', os.path.join(HW, '模拟卷/模拟卷A_答案.tex'), 'exam'),
    ('B',    os.path.join(HW, '模拟卷/模拟卷B.tex'), 'exam'),
    ('Bans', os.path.join(HW, '模拟卷/模拟卷B_答案.tex'), 'exam'),
    ('early', os.path.join(HW, 'mock_exam.tex'),  'plain'),   # 无导言区
    ('calib', os.path.join(HERE, '难度校准卡_11-10.tex'), 'calib'),
]


def read(path):
    return io.open(path, encoding='utf-8').read()


def strip_comments_head(s):
    lines = s.split('\n')
    i = 0
    while i < len(lines) and (lines[i].strip() == '' or lines[i].lstrip().startswith('%')):
        i += 1
    return '\n'.join(lines[i:])


def drop_title_center(s):
    """若开头是 \\begin{center} 标题块，删掉它（到第一个 \\end{center}）。"""
    s = s.lstrip('\n \t')
    # 允许前面有若干 renewcommand / 空行
    for _ in range(4):
        if s.startswith('\\begin{center}'):
            e = s.find('\\end{center}')
            if e == -1:
                break
            s = s[e + len('\\end{center}'):]
            break
        # 跳过开头非 center 的 renewcommand 行
        nl = s.find('\n')
        head = s[:nl] if nl != -1 else s
        if head.strip().startswith('\\renewcommand') or head.strip().startswith('\\setlength') or head.strip() == '':
            s = s[nl + 1:]
            continue
        break
    return s


def drop_leading_fillers(s):
    """去掉标题后紧跟的 \\vspace / \\rule / \\medskip / 空行。"""
    lines = s.split('\n')
    i = 0
    while i < len(lines):
        t = lines[i].strip()
        if t == '' or t.startswith('\\vspace') or t.startswith('\\rule') \
           or t.startswith('\\noindent\\rule') or t.startswith('\\par\\noindent\\rule') \
           or t in ('\\medskip', '\\bigskip', '\\smallskip', '\\par'):
            i += 1
            continue
        break
    return '\n'.join(lines[i:])


def norm_headings(s, kind):
    # 先处理带星号的
    s = s.replace('\\section*{', '\\noindent\\textbf{')
    s = s.replace('\\subsection*{', '\\noindent\\textbf{')
    s = s.replace('\\subsubsection*{', '\\noindent\\textbf{')
    if kind == 'calib':
        # calib 的 \section{一、...} → 统一分段
        s = s.replace('\\section{', '\\noindent\\textbf{')
    return s


def extract(path, kind):
    s = read(path)
    if kind != 'plain':
        assert '\\begin{document}' in s, 'no document env: ' + path
        s = s.split('\\begin{document}', 1)[1]
        if '\\end{document}' in s:
            s = s.split('\\end{document}', 1)[0]
    else:
        s = strip_comments_head(s)

    if kind == 'calib':
        # calib 标题块是手写 \noindent{\Large...}，不是 center；直接从第一个 \section 起截
        idx = s.find('\\section{')
        if idx == -1:
            idx = s.find('\\section*{')
        s = s[idx:] if idx != -1 else s
        # 删掉 calib 开头可能残留的 \renewcommand{\arraystretch}
        s = s.replace('\\renewcommand{\\arraystretch}{1.20}', '', 1)
        s = norm_headings(s, 'calib')
        return s.strip() + '\n'

    s = drop_title_center(s)
    s = drop_leading_fillers(s)
    s = norm_headings(s, kind)
    return s.strip() + '\n'


report = []
for key, path, kind in PARTS:
    if not os.path.exists(path):
        report.append((key, 'MISSING', path))
        continue
    body = extract(path, kind)
    outp = os.path.join(OUT, 'body_%s.tex' % key)
    io.open(outp, 'w', encoding='utf-8').write(body)
    n = body.count('\n')
    # 关键内容抽查：题目/答案标记
    marks = body.count('\\item'), body.count('\\begin{'), body.count('\\end{')
    report.append((key, '%d lines' % n, 'item=%d env=%d/%d' % marks))

print('%-6s %-12s %s' % ('key', 'size', 'detail'))
for r in report:
    print('%-6s %-12s %s' % r)
print('\nwritten to', OUT)
