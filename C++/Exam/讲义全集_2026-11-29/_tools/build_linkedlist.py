# -*- coding: utf-8 -*-
"""单独生成链表专题讲义（不并入六讲合订本，不改六讲产物）。

流水线：g++ 实跑复核 -> xelatex 两遍 -> 质检报告。
改内容只改 content_linkedlist.py，不要直接改 .tex / .pdf。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import content_linkedlist

NAME = "讲义_链表专题_2026-12-06"
DATE = "2026-12-06"
TAG = "linkedlist"


def main():
    lec = content_linkedlist.LEC
    outputs, warnings = common.verify_cpp([lec], tag=TAG)
    print("g++ outputs verified:", len(outputs), "items")
    print("g++ warnings:", warnings.strip() if warnings.strip() else "0")

    tex = common.render_lecture(
        lec, outputs, level=0, standalone=True, docdate=DATE,
        noteheader="C++ 程序设计思想与方法 · 链表专题讲义")
    rep = common.compile_tex(NAME, tex)
    print("built", NAME, rep)

    report = {
        "doc": NAME,
        "items": len(outputs),
        "gpp_warnings": warnings.strip(),
        "outputs": outputs,
        "pdf": rep,
        "all_clean": (
            rep["missing_char"] == 0 and rep["overfull"] == 0
            and rep["latex_error"] == 0 and rep["undefined_ref"] == 0
            and rep["pages"] is not None
        ),
    }
    (common.TOOLS / "build_report_linkedlist.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nALL_CLEAN =", report["all_clean"])
    print("  %-40s pages=%s bookmarks=%s missing=%s overfull=%s errors=%s refs=%s" % (
        rep["name"], rep["pages"], rep["bookmarks"], rep["missing_char"],
        rep["overfull"], rep["latex_error"], rep["undefined_ref"]))


if __name__ == "__main__":
    main()
