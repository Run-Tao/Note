# -*- coding: utf-8 -*-
"""批量下载西南交大线代期中真题（swjtuhub/SWJTU-Courses，GitHub 直链）。
来源页：https://swjtuhub.cn/试卷作业/线性代数/  （2026-11-17 抓取）
只下期中/半期/第1次测试相关文件；期末卷不混入。
"""
import os, urllib.request, urllib.parse, sys

# 走本地 FlClash 代理（直连 raw.githubusercontent 慢且截断，2026-11-17 实测）
PROXY = urllib.request.ProxyHandler({"https": "http://127.0.0.1:7890", "http": "http://127.0.0.1:7890"})
OPENER = urllib.request.build_opener(PROXY)

BASE = "https://raw.githubusercontent.com/swjtuhub/SWJTU-Courses/main/"
DIR = "试卷作业/线性代数/试卷/"
OUT = os.path.dirname(os.path.abspath(__file__))

FILES = [
    "14-15 线性代数 期中.docx",
    "14-15 线性代数 第1次测试.pdf",
    "15-16 线性代数 第1次测试.pdf",
    "17-18 线性代数A 期中答案.pdf",
    "17-18 线性代数B 期中答案.pdf",
    "17-18 线性代数B 期中试卷.pdf",
    "18-19 线性代数A 期中答案.pdf",
    "18-19 线性代数B 期中答案.pdf",
    "19-20 线性代数B 期中试卷.pdf",
    "19-20(2) 线性代数B 期中试卷.pdf",
    "19-20(2) 线性代数B 期中答案.pdf",
    "20-21 线性代数B 期中试卷.pdf",
    "20-21 线性代数B 期中参考答案.docx",
    "21-22(1)线性代数B 期中试卷.pdf",
    "22-23线性代数B半期考试试题.pdf",
    "22-23线性代数B半期考试试题答案.pdf",
    "23-24线性代数B半期试卷 .pdf",
    "24-25线性代数B半期考试试题.pdf",
    "24-25线性代数B半期考试答案.pdf",
]

ok, fail = [], []
for name in FILES:
    url = BASE + urllib.parse.quote(DIR + name)
    dest = os.path.join(OUT, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        ok.append((name, os.path.getsize(dest), "已存在"))
        continue
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with OPENER.open(req, timeout=90) as r:
            data = r.read()
        if len(data) < 1000:
            raise ValueError(f"too small: {len(data)} bytes")
        with open(dest, "wb") as f:
            f.write(data)
        ok.append((name, len(data), "下载"))
    except Exception as e:
        fail.append((name, str(e)))

print(f"=== 成功 {len(ok)} ===")
for n, s, how in ok:
    print(f"  [{how}] {n}  {s} bytes")
print(f"=== 失败 {len(fail)} ===")
for n, e in fail:
    print(f"  {n}: {e}")
sys.exit(1 if fail else 0)