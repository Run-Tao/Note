# -*- coding: utf-8 -*-
"""外校期中真题：完整性验证 + 文本提取（pymupdf / docx zip-xml）。
输出 _text/<同名>.txt；控制台打印每份页数/字数，供范围核对。
"""
import os, sys, zipfile, re
import pymupdf

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "_text")
os.makedirs(OUT, exist_ok=True)

def docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    xml = re.sub(r"<w:p[ >]", "\n<w:p ", xml)
    txt = re.sub(r"<[^>]+>", "", xml)
    return txt

rows = []
for school in ["西南交通大学", "北京大学"]:
    d = os.path.join(ROOT, school)
    for name in sorted(os.listdir(d)):
        if name.startswith("_"):
            continue
        path = os.path.join(d, name)
        try:
            if name.lower().endswith(".pdf"):
                doc = pymupdf.open(path)
                txt = "\n".join(p.get_text() for p in doc)
                info = f"{len(doc)}页"
                doc.close()
            elif name.lower().endswith(".docx"):
                txt = docx_text(path)
                info = "docx"
            else:
                continue
            with open(os.path.join(OUT, school + "_" + os.path.splitext(name)[0] + ".txt"), "w", encoding="utf-8") as f:
                f.write(txt)
            rows.append((school, name, info, len(txt)))
        except Exception as e:
            rows.append((school, name, "ERROR", str(e)))

for s, n, i, l in rows:
    print(f"{s} | {n} | {i} | 文本{l}字")