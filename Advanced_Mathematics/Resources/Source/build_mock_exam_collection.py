# -*- coding: utf-8 -*-
"""模拟卷合集生成器：新编卷首 + 原分册 PDF 保真合并。

不重排、不改动任何一道题；只按顺序合并、写总书签、加合集绝对页码。
运行前需先 xelatex 两遍编译 模拟卷合集_卷首.tex（输出到 _tv/）。
"""
import os
import subprocess
import pymupdf as fitz

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'Downloads')
FRONT = os.path.join(HERE, '_tv', '模拟卷合集_卷首.pdf')
OUT = os.path.join(SRC, '模拟卷合集_11-10.pdf')

# (文件名, 预期页数, 书签标题, 书签层级)；None 表示不单独写书签
PARTS = [
    (FRONT,                          2, '卷首：目录 / 难度对照 / 使用建议', 1),
    ('模拟卷C.pdf',                   2, '一、模拟卷 C（今晚用）',            1),
    ('模拟卷C_答案.pdf',              4, 'C 卷参考答案（含建议给分点）',      2),
    ('模拟卷A.pdf',                   2, '二、模拟卷 A（真题重组）',          1),
    ('模拟卷A_答案.pdf',              4, 'A 卷参考答案',                      2),
    ('模拟卷B.pdf',                   2, '三、模拟卷 B（原创）',              1),
    ('模拟卷B_答案.pdf',              4, 'B 卷参考答案',                      2),
    ('模拟卷_早期草稿.pdf',          2, '四、早期草稿（已废弃·勿与B混淆）', 1),
    ('难度校准卡_11-10.pdf',          3, '五、附录：难度校准卡 D1--D4',       1),
]

# 卷首页脚从 p.1 起，各分册页码按此推算；与卷首目录硬编码页码一致
EXPECTED_TOTAL = 25


def resolve(name):
    return name if os.path.isabs(name) else os.path.join(SRC, name)


def ensure_front():
    """卷首 PDF 不在时自动 xelatex 两遍，保证一条命令即可重建合集。"""
    if os.path.exists(FRONT):
        return
    tex = os.path.join(HERE, '模拟卷合集_卷首.tex')
    assert os.path.exists(tex), '缺少卷首源文件 ' + tex
    os.makedirs(os.path.dirname(FRONT), exist_ok=True)
    for _ in range(2):
        subprocess.run(['xelatex', '-interaction=nonstopmode',
                        '-output-directory', os.path.dirname(FRONT), tex],
                       cwd=HERE, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True)
    assert os.path.exists(FRONT), '卷首编译失败'
    print('（已自动编译卷首 2 页）')


def main():
    ensure_front()
    out = fitz.open()
    toc = []
    cursor = 1
    print('%-34s %6s %s' % ('部分', '页数', '合集页码'))
    print('-' * 66)
    for name, expect, title, level in PARTS:
        path = resolve(name)
        doc = fitz.open(path)
        assert doc.page_count == expect, '%s 期望 %d 页，实得 %d 页' % (name, expect, doc.page_count)
        start = cursor
        out.insert_pdf(doc)
        cursor += doc.page_count
        toc.append([level, title, start])
        print('%-34s %4d   p%d--%d' % (title, doc.page_count, start, cursor - 1))
        doc.close()
    print('-' * 66)
    print('合计 %d 页' % (cursor - 1))
    assert cursor - 1 == EXPECTED_TOTAL, '总页数应为 %d，实得 %d（卷首目录页码需同步改）' % (EXPECTED_TOTAL, cursor - 1)

    out.set_toc(toc)

    # 每页右下角加合集绝对页码（ASCII，避开各分册自带的居中页码）
    total = out.page_count
    for i, page in enumerate(out):
        r = page.rect
        page.insert_text((r.width - 78, r.height - 14),
                         'p.%d / %d' % (i + 1, total),
                         fontsize=7.5, color=(0.55, 0.55, 0.55), fontname='helv',
                         overlay=True)

    out.save(OUT, garbage=4, deflate=True)
    out.close()

    # 校验
    chk = fitz.open(OUT)
    text = ''.join(p.get_text() for p in chk)
    bad = sum(1 for c in text if c in '\ufffd\uffff')
    print('\n校验：页数 %d / 书签 %d / 缺字 %d / %.1f KB' %
          (chk.page_count, len(chk.get_toc()), bad, os.path.getsize(OUT) / 1024))
    assert chk.page_count == EXPECTED_TOTAL
    assert len(chk.get_toc()) == len(toc)
    assert bad == 0
    # 抽查各分册首页确实落在目录声称的页码上
    probes = [(3, '模拟卷C'), (5, '模拟卷C'), (9, '模拟卷A'), (11, '模拟卷A'),
              (15, '期中模拟卷（B）'), (17, '模拟卷B'), (21, '高等数学'), (23, '难度校准卡')]
    for pg, kw in probes:
        t = chk[pg - 1].get_text()
        print('  p%-2d 含「%s」: %s' % (pg, kw, kw in t))
    chk.close()


if __name__ == '__main__':
    main()
