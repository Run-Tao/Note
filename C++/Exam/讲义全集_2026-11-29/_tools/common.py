# -*- coding: utf-8 -*-
"""C++ 期末讲义全集：数据驱动的 LaTeX / C++ 复核生成器。

设计约束：
1. 所有输出值由 g++ 实跑产生，不手填；
2. 统计数字来自 exam_items.json + exam_stats.py，不在内容里编造；
3. LaTeX 固定 ctexart + tlnote，固定日期，xelatex 两遍；
4. 双轨并进：限时自检不是模拟卷，不写必考/倒计时。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "_tools"

TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "_": r"\_",
    "%": r"\%",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def esc(s: str) -> str:
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in s)


def tx(s: str) -> str:
    """普通文本 -> LaTeX；反引号内视为行内代码（\\texttt{}）。"""
    out = []
    for i, part in enumerate(s.split("`")):
        if not part:
            continue
        if i % 2 == 0:
            out.append(esc(part))
        else:
            out.append(r"\texttt{" + esc(part) + "}")
    out = "".join(out)
    for sym, cmd in (("≥", r"$\geq$"), ("≤", r"$\leq$"),
                     ("≡", r"$\equiv$"), ("≠", r"$\neq$")):
        out = out.replace(sym, cmd)
    return out


def sec(level: int, title: str) -> str:
    names = ["section", "subsection", "subsubsection", "paragraph"]
    return "\\" + names[min(level, 3)] + "{" + tx(title) + "}"


def codeblock(code: str) -> str:
    return "\\begin{verbatim}\n" + code.rstrip() + "\n\\end{verbatim}\n"


# ---------------------------------------------------------------------------
# C++ 实跑复核
# ---------------------------------------------------------------------------
def _collect_cpp(lectures):
    includes = set()
    namespaces = []
    ids = []
    for lec in lectures:
        for item in lec["examples"] + lec["quiz"]:
            ids.append(item["id"])
            lines = item["code"].rstrip().splitlines()
            for line in lines:
                m = re.match(r"\s*#include\s*[<\"]([^>\"]+)[>\"]", line)
                if m:
                    includes.add(m.group(1))
            body_lines = [
                line for line in lines
                if not line.strip().startswith("#include")
                and line.strip() != "using namespace std;"
                and line.strip() != "return 0;"
            ]
            body = "\n".join(body_lines)
            body = re.sub(r"\s*return\s+0\s*;", "", body)
            body, n = re.subn(r"\bint\s+main\s*\(", "void run(", body, count=1)
            if n != 1:
                raise ValueError("no int main() in " + item["id"])
            namespaces.append("namespace %s {\n%s\n}  // namespace %s\n" % (
                item["id"], body, item["id"]))
    src = ["// 自动生成：所有例题与自检代码的输出复核，禁止手填输出。",
           "#include <iostream>"]
    src += ["#include <%s>" % h for h in sorted(includes)]
    src += ["using namespace std;", ""]
    src += namespaces
    src += ["int main() {"]
    for i in ids:
        src.append('    cout << "%s|";' % i)
        src.append("    %s::run();" % i)
        src.append('    cout << "<END>\\n";')
    src += ["    return 0;", "}"]
    return "\n".join(src) + "\n", ids


def verify_cpp(lectures, tag="all"):
    """tag 隔离复核产物：六讲默认 all；专题讲义用自己的 tag，避免覆盖 outputs.json。"""
    src, ids = _collect_cpp(lectures)
    cpp_path = TOOLS / ("verify_%s.cpp" % tag)
    cpp_path.write_text(src, encoding="utf-8")
    exe = TOOLS / ("verify_%s.exe" % tag)
    comp = subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Wextra", "-O2",
         "-Wno-implicit-fallthrough", "-Wno-sizeof-array-argument",
         "-Wno-unused-but-set-parameter",
         str(cpp_path), "-o", str(exe)],
        cwd=TOOLS, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if comp.returncode != 0:
        raise RuntimeError("g++ failed:\n" + comp.stderr)
    warnings = comp.stderr.strip()
    run = subprocess.run([str(exe)], cwd=TOOLS, capture_output=True,
                         text=True, encoding="utf-8", errors="replace")
    if run.returncode != 0:
        raise RuntimeError("verify program failed: " + run.stderr)
    text = run.stdout
    found = {}
    for m in re.finditer(r"([A-Za-z0-9_]+)\|(.*?)<END>", text, re.S):
        found[m.group(1)] = m.group(2).strip()
    missing = [i for i in ids if i not in found]
    if missing:
        raise RuntimeError("missing outputs: " + ", ".join(missing))
    out_name = "outputs.json" if tag == "all" else "outputs_%s.json" % tag
    (TOOLS / out_name).write_text(
        json.dumps(found, ensure_ascii=False, indent=2), encoding="utf-8")
    stray = TOOLS / "cpp_lec_io_test.txt"
    if stray.exists():
        stray.unlink()
    if exe.exists():
        exe.unlink()
    return found, warnings


# ---------------------------------------------------------------------------
# LaTeX 渲染
# ---------------------------------------------------------------------------
def preamble(title: str, noteheader: str, docdate: str = "2026-11-29") -> str:
    return r"""% !TeX program = xelatex
% 自动生成；修改内容请改 _tools/content_l*.py 后重跑 build_all.py
\documentclass[11pt,a4paper]{ctexart}
\usepackage[color]{tlnote}

\title{""" + tx(title) + r"""}
\author{陶理}
\noteheader{""" + tx(noteheader) + r"""}
\docdate{""" + docdate + r"""}
\setlength{\emergencystretch}{6em}
\tolerance=3000

\makeatletter
\newcommand{\showtitle}{\@title}
\newcommand{\showauthor}{\@author}
\newcommand{\showdate}{\@date}
\makeatother

\begin{document}

\begin{center}
  {\LARGE\bfseries\color{tlblue}\showtitle\par}
  \vspace{0.35em}
  {\normalsize\showauthor\quad\showdate\par}
\end{center}
\vspace{-0.3em}
\noindent{\color{tlrule}\rule{\textwidth}{0.5pt}}

"""


POSTAMBLE = r"\end{document}" + "\n"


def _speed_table(lec):
    rows = []
    for label, desc, _dest in lec["speed"]:
        rows.append("  %s & \\pageref{%s} & %s \\\\\n" % (
            tx(desc), lec["prefix"] + ":" + label, tx(lec["speed_dest"][label])))
    return (
        "\\begin{center}\\small\n"
        "\\begin{tabular}{p{0.58\\linewidth}p{0.10\\linewidth}p{0.20\\linewidth}}\n"
        "\\toprule 认题特征 & 页码 & 直接翻到 \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{center}\n"
    )


def render_lecture(lec, outputs, level=0, standalone=True, docdate="2026-11-29",
                   noteheader="C++ 程序设计思想与方法 · 讲义全集"):
    """level=0 独立分册（标题为文档标题）；level=1 合订本中的一讲。"""
    o = []
    if standalone:
        o.append(preamble(lec["title"], noteheader, docdate))
        o.append("{\\small\\tableofcontents}\n")
    else:
        o.append("\\clearpage\n" + sec(0, lec["title"]) + "\n")
        o.append("\\label{lec%s}\n" % lec["no"])

    L = lec["prefix"]
    # 0 怎么用
    o.append(sec(level,"怎么用这一讲") + "\n\\label{%s:usage}\n" % L)
    o.append("\\begin{keypoint}[先读这一段]\n" + tx(lec["usage"]) + "\n\\end{keypoint}\n")
    o.append(_speed_table(lec))
    o.append("\\begin{warnbox}[效力边界与不利结果]\n")
    for i, w in enumerate(lec["adverse"], 1):
        o.append("%d. %s\n" % (i, tx(w)))
    o.append("\\end{warnbox}\n")

    # 1 考情地图
    o.append(sec(level,"考情地图（往届证据，不是本学期承诺）") +
             "\n\\label{%s:map}\n" % L)
    o.append(tx(lec["map_intro"]) + "\n")
    o.append("\\begin{center}\\small\n"
             "\\begin{tabularx}{15.0cm}{@{}c l X c@{}}\n"
             "\\toprule 型 & 认题特征 & 第一动作 & 本讲位置 \\\\\n\\midrule\n")
    for typ, feat, act, _where in lec["map_rows"]:
        o.append("  %s & %s & %s & \\pageref{%s:examples} \\\\\n" % (
            tx(typ), tx(feat), tx(act), L))
    o.append("\\bottomrule\n\\end{tabularx}\n\\end{center}\n")
    o.append("\\begin{center}\\small\n"
             "\\begin{tabular}{p{0.44\\linewidth}p{0.12\\linewidth}p{0.12\\linewidth}p{0.16\\linewidth}}\n"
             "\\toprule 表 B 已判考点（5 套口径） & 覆盖 & 分值 & 本讲 \\\\\n\\midrule\n")
    for cp, cov, pts in lec["map_b"]:
        o.append("  %s & %s & %s & \\pageref{%s:examples} \\\\\n" % (
            tx(cp), tx(cov), tx(pts), L))
    o.append("\\bottomrule\n\\end{tabular}\n\\end{center}\n")
    o.append("\\key{分值栏是 5 套往届卷统计，不是本学期命题承诺；"
             "CP-00 / CP-17 是兜底码，已剔除。}\n")

    # 2 术语与方法
    o.append(sec(level,"术语就地定义与方法框") + "\n\\label{%s:method}\n" % L)
    o.append("\\begin{keypoint}[本讲术语（首次出现处给定义）]\n\\begin{itemize}\n")
    for term, strict, plain in lec["definitions"]:
        o.append("  \\item \\textbf{%s}：%s 人话：%s\n" % (
            tx(term), tx(strict), tx(plain)))
    o.append("\\end{itemize}\n\\end{keypoint}\n")
    for title, body in lec["methods"]:
        o.append("\\begin{methodbox}[%s]\n%s\n\\end{methodbox}\n" % (
            tx(title), tx(body).replace("\n", r"\\")))

    # 3 例题
    o.append(sec(level,"例题全解（先遮住解答自己算）") +
             "\n\\label{%s:examples}\n" % L)
    for ex in lec["examples"]:
        o.append("\\begin{exa}[%s]\n%s\n\\end{exa}\n" % (
            tx(ex["title"]), tx(ex["prompt"])))
        o.append("\\begin{analysis}\n%s\n\\end{analysis}\n" % tx(ex["idea"]))
        o.append(codeblock(ex["code"]))
        o.append("\\begin{solution}\n实跑输出：\\texttt{%s}\n\n%s\n\n\\key{%s}\n\\end{solution}\n" % (
            esc(outputs[ex["id"]]), tx(ex["analysis"]), tx(ex["key"])))

    # 4 限时自检
    o.append(sec(level,"限时自检（20 分 · 不是模拟卷）") +
             "\n\\label{%s:quiz}\n" % L)
    o.append("\\begin{notebox}[这是讲义内练手]\n%s\n\\end{notebox}\n" %
             tx(lec["quiz_note"]))
    for q in lec["quiz"]:
        o.append("\\begin{problem}[%s 分]\n%s\n" % (q["points"], tx(q["prompt"])))
        o.append(codeblock(q["code"]))
        o.append("\\end{problem}\n")

    # 5 答案
    o.append(sec(level,"答案详解与验收线") + "\n\\label{%s:answers}\n" % L)
    for q in lec["quiz"]:
        o.append("\\q{%s}{实跑输出 \\texttt{%s}}\n" % (q["id"], esc(outputs[q["id"]])))
        o.append(tx(q["explanation"]) + "\n")
    o.append("\\begin{warnbox}[验收线]\n"
             "本讲自检共 20 分（4 题 × 5 分）。\\yes\\ 得分 \\textbf{$\\geq$ 15} 才推进下一讲；"
             "低于 15 分按错题号回对应例题，重做一遍并写 1 句错因，不开新卷、不推进。"
             "每题卡住满 5 min 只看一句提示，合上重写。\n\\end{warnbox}\n")

    # 6 高频错误
    o.append(sec(level,"高频错误清单") + "\n\\label{%s:errors}\n" % L)
    o.append("\\begin{warnbox}[错因回炉]\n\\begin{enumerate}\n")
    for e in lec["errors"]:
        o.append("  \\item %s\n" % tx(e))
    o.append("\\end{enumerate}\n\\end{warnbox}\n")

    # 7 速查卡
    o.append(sec(level,"本讲速查卡") + "\n\\label{%s:cheat}\n" % L)
    o.append("\\begin{center}\\small\n"
             "\\begin{tabular}{p{0.25\\linewidth}p{0.65\\linewidth}}\n"
             "\\toprule 主题 & 一句话判据 \\\\\n\\midrule\n")
    for topic, rule in lec["cheatsheet"]:
        o.append("  %s & %s \\\\\n" % (tx(topic), tx(rule)))
    o.append("\\bottomrule\n\\end{tabular}\n\\end{center}\n")
    o.append("\\ver{所有例题与自检输出由 g++ -std=c++17 -Wall -Wextra -O2 实跑复核；"
             "xelatex 两遍；不含模拟卷 / 难度对标 / 倒计时。}\n")

    if standalone:
        o.append(POSTAMBLE)
    return "".join(o)


def render_workbook(lectures, outputs, answers=False):
    title = "C++ 期末练习册（答案册）" if answers else "C++ 期末练习册（空白卷）"
    o = [preamble(title, "C++ 程序设计思想与方法 · 讲义全集")]
    o.append("{\\small\\tableofcontents}\n")
    o.append("\\begin{keypoint}[用法]\n" + tx(
        "从 6 讲讲义中抽出全部 24 道自检题，集中练手。" if not answers else
        "答案册与空白卷题目一一对应；先闭卷做完空白卷再翻本册，翻书只查漏不查答案。") +
        "\n\\end{keypoint}\n")
    o.append("\\begin{warnbox}[效力边界]\n"
             "这 24 题是讲义内自检，\\textbf{不是模拟卷}；分值只作自评刻度。"
             "样本仅 5 套往届卷且卷类混杂，不据此排倒计时。\n\\end{warnbox}\n")
    n = 0
    for lec in lectures:
        o.append("\\section{%s · 自检}\n" % tx(lec["title"]))
        o.append("\\label{wb%s}\n" % lec["no"])
        for q in lec["quiz"]:
            n += 1
            o.append("\\begin{problem}[%s 分 · %s]\n%s\n" % (
                q["points"], lec["prefix"] + q["id"].split("Q")[-1], tx(q["prompt"])))
            o.append(codeblock(q["code"]))
            if answers:
                o.append("\\begin{solution}\n实跑输出：\\texttt{%s}\n\n%s\n\\end{solution}\n" % (
                    esc(outputs[q["id"]]), tx(q["explanation"])))
            else:
                o.append("\\vspace{1.1cm}\n")
            o.append("\\end{problem}\n")
    o.append("\\section{回执表}\n")
    o.append("\\begin{center}\\small\n"
             "\\begin{tabular}{p{0.20\\linewidth}p{0.12\\linewidth}p{0.12\\linewidth}p{0.44\\linewidth}}\n"
             "\\toprule 讲次 & 得分 / 20 & 用时 & 卡壳点（想不起处，做对也记） \\\\\n\\midrule\n")
    for lec in lectures:
        o.append("  第 %s 讲 & & & \\\\\n" % lec["no"])
    o.append("\\bottomrule\n\\end{tabular}\n\\end{center}\n")
    o.append(POSTAMBLE)
    return "".join(o)


def render_cheatsheet(lectures):
    o = [preamble("C++ 期末 · 16 章速查卡", "C++ 程序设计思想与方法 · 讲义全集")]
    o.append("\\begin{keypoint}[考前 30 分钟只翻这一张]\n"
             "本卡只放判据与语法要点，不放例题、不标必考。"
             "按教材 CP-01..CP-16 章序列出；具体例题回对应分册。\n\\end{keypoint}\n")
    o.append("\\begin{center}\\small\n"
             "\\begin{tabular}{p{0.12\\linewidth}p{0.20\\linewidth}p{0.58\\linewidth}}\n"
             "\\toprule 码 & 主题 & 一句话判据 \\\\\n\\midrule\n")
    for lec in lectures:
        for cp, topic, rule in lec["global_cheat"]:
            o.append("  %s & %s & %s \\\\\n" % (tx(cp), tx(topic), tx(rule)))
    o.append("\\bottomrule\n\\end{tabular}\n\\end{center}\n")
    o.append("\\section{读程序题四步法}\n"
             "\\begin{enumerate}\n"
             "\\item \\kw{定类型}：整数 / 浮点、\\texttt{const}、引用、\\texttt{static} 先圈出来。\n"
             "\\item \\kw{逐句走}：循环写前两轮，递归写两层调用栈，别心算跳步。\n"
             "\\item \\kw{盯副作用}：\\texttt{i++} / \\texttt{++i}、赋值表达式的值、引用 / 指针形参改实参。\n"
             "\\item \\kw{查生命周期}：局部对象逆序析构；按值传参调拷贝构造；\\texttt{new} 的对象 \\texttt{delete} 才析构。\n"
             "\\end{enumerate}\n")
    o.append("\\section{不利结果（照写）}\n"
             "\\begin{enumerate}\n"
             "\\item 5 套往届卷跨 2007--2023，卷类混杂，不满足单轨冲刺的 $\\geq$8 套同卷类门槛。\n"
             "\\item CP-00 / CP-17 兜底码合计 60.6%，是数据缺口，不是考点。\n"
             "\\item 2022 卷无答案；2014 / 2007 答案为扫描件或公式丢失。\n"
             "\\item 本学期考纲、题型分值、考期、课堂进度均【待确认】；0 做题回执。\n"
             "\\end{enumerate}\n")
    o.append(POSTAMBLE)
    return "".join(o)


# ---------------------------------------------------------------------------
# 编译
# ---------------------------------------------------------------------------
PDFINFO = "D:/texlive/2026/bin/windows/pdfinfo.exe"


def compile_tex(name: str, tex: str) -> dict:
    path = ROOT / (name + ".tex")
    path.write_text(tex, encoding="utf-8")
    logs = []
    for _ in range(2):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", path.name],
                           cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError("xelatex failed for %s:\n%s" % (name, r.stdout[-3000:]))
        logs.append(r.stdout)
    log = logs[-1]
    pdf = ROOT / (name + ".pdf")
    info = subprocess.run([PDFINFO, str(pdf)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout
    pages = re.search(r"Pages:\s+(\d+)", info)
    bookmarks = 0
    out_path = ROOT / (name + ".out")
    if out_path.exists():
        bookmarks = out_path.read_text(encoding="utf-8", errors="replace").count("\\BOOKMARK")
    report = {
        "name": name,
        "pages": int(pages.group(1)) if pages else None,
        "bookmarks": bookmarks,
        "missing_char": log.count("Missing character"),
        "overfull": len(re.findall(r"Overfull", log, re.I)),
        "latex_error": len(re.findall(r"! LaTeX Error", log)),
        "undefined_ref": len(re.findall(r"Reference .* undefined", log)),
    }
    return report
