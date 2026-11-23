# -*- coding: utf-8 -*-
"""统一版模拟卷合集 —— 一键重建。

流程：抽取各卷正文（_extract_bodies.py）→ xelatex 编译三遍（让 \\pageref 与书签收敛）
     → 复制到 Downloads/模拟卷合集_11-10.pdf。

用法：cd Resources/Source && /d/anaconda3/python build_unified_collection.py
"""
import os
import sys
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

MASTER = '模拟卷合集_统一版.tex'
BUILD = '_uni'
OUT_PDF = os.path.join(HERE, '..', 'Downloads', '模拟卷合集_11-10.pdf')

# 1) 抽取正文
subprocess.run([sys.executable, '_extract_bodies.py'], check=True)

# 2) 编译三遍
shutil.rmtree(BUILD, ignore_errors=True)
os.makedirs(BUILD, exist_ok=True)
for i in range(3):
    r = subprocess.run(['xelatex', '-interaction=nonstopmode', '-output-directory=' + BUILD, MASTER],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        print('xelatex 第 %d 遍失败，见 %s/%s.log' % (i + 1, BUILD, MASTER[:-4]))
        sys.exit(1)

log = os.path.join(BUILD, MASTER[:-4] + '.log')
err = sum(1 for ln in open(log, encoding='utf-8', errors='ignore') if ln.startswith('!'))
print('编译完成：错误 %d' % err)

# 3) 复制产物
src_pdf = os.path.join(BUILD, MASTER[:-4] + '.pdf')
shutil.copyfile(src_pdf, OUT_PDF)
print('输出：', os.path.normpath(OUT_PDF))
