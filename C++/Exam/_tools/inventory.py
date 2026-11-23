#!/usr/bin/env python3
"""C++ 真题清点：从文件系统事实生成清单，禁止手填。
用法: python inventory.py <试卷目录>
输出: markdown 表格到 stdout
"""
import os
import re
import subprocess
import sys


def pdf_pages(path):
    try:
        out = subprocess.run(["pdfinfo", path], capture_output=True, text=True,
                             encoding="utf-8", errors="ignore", timeout=30).stdout
        m = re.search(r"^Pages:\s*(\d+)", out, re.M)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def pdf_text_chars(path):
    try:
        out = subprocess.run(["pdftotext", path, "-"], capture_output=True,
                             text=True, encoding="utf-8", errors="ignore", timeout=60).stdout
        return len(out.strip())
    except Exception:
        return 0


def readable(chars, pages):
    if pages is None:
        return "DOC_OLD"
    per = chars / pages if pages else 0
    if chars < 100:
        return "SCAN"
    if per < 200:
        return "FORMULA_LOSS"
    return "TEXT"


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    files = sorted(f for f in os.listdir(d)
                   if os.path.isfile(os.path.join(d, f)) and
                   not f.startswith("~$"))
    # 判定答案文件：文件名含"答案"/"参考"/"讲评"
    ans_words = ("答案", "参考", "讲评", "answer", "Answer")
    rows = []
    paper_n = ans_n = 0
    for f in files:
        path = os.path.join(d, f)
        is_ans = any(w in f for w in ans_words)
        ext = os.path.splitext(f)[1].lower()
        if ext == ".pdf":
            pages = pdf_pages(path)
            chars = pdf_text_chars(path)
            read = readable(chars, pages)
        else:
            pages, chars, read = None, None, f"DOC_OLD({ext})"
        if is_ans:
            ans_n += 1
        else:
            paper_n += 1
        rows.append((f, pages, chars if chars is not None else "-", read,
                     "是" if is_ans else "—"))
    print("| 文件 | 页数 | 文本层字符 | 可读性 | 答案? |")
    print("| --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r[0]} | {r[1] if r[1] else '-'} | {r[2]} | {r[3]} | {r[4]} |")
    print(f"\n**汇总**：共 {len(files)} 个文件，其中卷面候选 {paper_n} 份、答案类 {ans_n} 份。")


if __name__ == "__main__":
    main()
