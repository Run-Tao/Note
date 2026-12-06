# -*- coding: utf-8 -*-
"""一键生成 C++ 期末讲义全集：代码复核 -> 六讲 PDF -> 合订本 -> 练习册 -> 速查卡。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import content_l1, content_l2, content_l3, content_l4, content_l5, content_l6

LECTURES = [m.LEC for m in (
    content_l1, content_l2, content_l3, content_l4, content_l5, content_l6)]

NAMES = [
    "讲义_第1讲_基础与表达式_2026-11-29",
    "讲义_第2讲_分支循环与数组_2026-11-29",
    "讲义_第3讲_函数与指针_2026-11-29",
    "讲义_第4讲_结构体与模块化_2026-11-29",
    "讲义_第5讲_类对象与多态_2026-11-29",
    "讲义_第6讲_模板IO异常与STL_2026-11-29",
]
COMBINED = "C++期末复习讲义全集_合订本_2026-11-29"
WORKBOOK_BLANK = "C++期末练习册_空白卷_2026-11-29"
WORKBOOK_ANS = "C++期末练习册_答案册_2026-11-29"
CHEAT = "C++期末速查卡_2026-11-29"


def main():
    outputs, warnings = common.verify_cpp(LECTURES)
    print("g++ outputs verified:", len(outputs), "items")
    if warnings.strip():
        print("g++ warnings:\n" + warnings)
    else:
        print("g++ warnings: 0")

    reports = []
    for lec, name in zip(LECTURES, NAMES):
        tex = common.render_lecture(lec, outputs, level=0, standalone=True)
        rep = common.compile_tex(name, tex)
        reports.append(rep)
        print("built", name, rep)

    combined = common.preamble("C++ 程序设计 · 期末复习讲义全集（六讲）",
                               "C++ 程序设计思想与方法 · 讲义全集")
    combined += "{\\small\\tableofcontents}\n"
    combined += "\\begin{notebox}[全集使用顺序]\n" \
                "第 1--4 讲是过程化基础，第 5--6 讲是面向对象与收口专题。" \
                "每讲独立可用：先看认题特征翻对应讲，再做例题与自检。" \
                "全集的 20 分自检是讲义内练手，不是模拟卷。\n\\end{notebox}\n"
    for lec in LECTURES:
        combined += common.render_lecture(lec, outputs, level=1, standalone=False)
    combined += common.POSTAMBLE
    reports.append(common.compile_tex(COMBINED, combined))

    reports.append(common.compile_tex(
        WORKBOOK_BLANK, common.render_workbook(LECTURES, outputs, answers=False)))
    reports.append(common.compile_tex(
        WORKBOOK_ANS, common.render_workbook(LECTURES, outputs, answers=True)))
    reports.append(common.compile_tex(CHEAT, common.render_cheatsheet(LECTURES)))

    report = {
        "items": len(outputs),
        "gpp_warnings": warnings.strip(),
        "outputs": outputs,
        "pdfs": reports,
        "all_clean": all(
            r["missing_char"] == 0 and r["overfull"] == 0
            and r["latex_error"] == 0 and r["undefined_ref"] == 0
            and r["pages"] is not None for r in reports),
    }
    (common.TOOLS / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 使用说明与目录（页码由脚本填入，不手填）
    lines = [
        "# C++ 期末复习讲义全集 · 2026-11-29",
        "",
        "> 完整覆盖教材第 1--16 章，六讲 + 合订本 + 练习册（空白 / 答案）+ 速查卡。",
        "> 这是**双轨并进**模式下的完整整理：出讲义、出练习、出速查卡，**不出模拟卷、不对标、不排倒计时**。",
        "",
        "## 1. 全集清单（页数由 build_report.json 自动填入）",
        "",
        "| 文件 | 页数 | 书签 | 内容 |",
        "| --- | ---: | ---: | --- |",
    ]
    contents = [
        "第 1 讲：第 1--2 章，类型 / 表达式 / 优先级 / 短路",
        "第 2 讲：第 3--5 章，分支 / 循环 / 数组 / 二分",
        "第 3 讲：第 6--7 章，函数传参 / 递归 / 指针 / const",
        "第 4 讲：第 8--9 章，结构体 / 链表 / 模块化",
        "第 5 讲：第 10--12 章，类 / 构造析构 / 重载 / 多态",
        "第 6 讲：第 13--16 章，模板 / I/O / 异常 / STL",
        "六讲合订，带总目录与统一书签",
        "24 道自检题空白卷 + 回执表",
        "24 道自检题答案详解",
        "16 章一句话判据 + 读程序四步法（考前 30 分钟）",
    ]
    for rep, name, desc in zip(reports, NAMES + [COMBINED, WORKBOOK_BLANK, WORKBOOK_ANS, CHEAT], contents):
        lines.append("| `%s.pdf` | %s | %s | %s |" % (
            name, rep["pages"], rep["bookmarks"], desc))
    lines += [
        "",
        "## 2. 怎么用",
        "",
        "1. 先做 `C++诊断卷_2026-11-17.pdf` 12 题（20 min）+ 填 6 行回执——这是唯一瓶颈。",
        "2. 按认题特征翻对应讲；每讲先默写方法框，再遮住解答做 4 道例题。",
        "3. 做该讲 20 分自检（闭卷、不翻书）；低于 15 分回对应例题，不开新卷。",
        "4. 24 题集中练手用 `C++期末练习册_空白卷_2026-11-29.pdf`，答案册最后再翻。",
        "5. 考前 30 分钟只看 `C++期末速查卡_2026-11-29.pdf`。",
        "",
        "## 3. 证据边界",
        "",
        "- 表 B 来自 5 套往届卷（`exam_stats.py` PASS：5 套 / 87 题 / 500 分），"
        "CP-00 / CP-17 兜底码占 60.6% 已剔除。",
        "- 课程未闭合 + 考期未公布 → 双轨并进；第 11 / 16 章是否考仍【待确认】。",
        "- 0 做题回执：例题排序是「材料复发 × 命题权重」的合成排序，不是正确率排序。",
        "- 全部 48 段代码（24 例题 + 24 自检）由 `g++ -std=c++17 -Wall -Wextra -O2` 实跑，"
        "输出写在 `outputs.json`，PDF 里的输出值由脚本插入，未手填。",
        "- 复核时仅屏蔽三类「故意演示」的告警：`-Wno-implicit-fallthrough`（switch 贯穿例题）、"
        "`-Wno-sizeof-array-argument`（数组退化例题）、`-Wno-unused-but-set-parameter`（值传递例题）；"
        "其余告警为 0。",
        "",
        "## 4. 单列专题讲义（不并入六讲合订本）",
        "",
        "- `讲义_链表专题_2026-12-06.pdf`：按高数 / 线代讲义逻辑单独做的链表专题，"
        "真题证据驱动（全库 51 份 PDF 扫描，去重后 4 条独立链表题）+ 术语就地定义 + "
        "6 例题全解 + 4 题 20 分自检 + 验收线 ≥15/20。",
        "- 数据源 `content_linkedlist.py`，构建 `python build_linkedlist.py`；"
        "复核产物 `outputs_linkedlist.json` / `build_report_linkedlist.json` 与本文件的 "
        "`outputs.json` / `build_report.json` 隔离，互不覆盖。",
        "- 订正：`exam_items.json` 把 2014-2015-2 编程第 3 题写成「稀疏矩阵存储(结构体/数组)」，"
        "原始卷实为「带头结点单链表按行序再列序插入」，专题讲义按原件措辞。",
        "",
        "## 5. 重新生成",
        "",
        "```bash",
        "cd D:/Run_Tao/Note/C++/Exam/讲义全集_2026-11-29/_tools",
        "python build_all.py           # 六讲 + 合订本 + 练习册 + 速查卡",
        "python build_linkedlist.py    # 链表专题（单独一份）",
        "```",
        "",
        "改内容只改 `content_l1.py` ... `content_l6.py` / `content_linkedlist.py`，不要直接改 `.tex` / `.pdf`。",
        "",
    ]
    (common.ROOT / "00_使用说明与目录.md").write_text("\n".join(lines), encoding="utf-8")

    print("\nALL_CLEAN =", report["all_clean"])
    for r in reports:
        print("  %-48s pages=%s bookmarks=%s missing=%s overfull=%s errors=%s refs=%s" % (
            r["name"], r["pages"], r["bookmarks"], r["missing_char"],
            r["overfull"], r["latex_error"], r["undefined_ref"]))


if __name__ == "__main__":
    main()
