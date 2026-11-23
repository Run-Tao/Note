"""把遗留的早期版《期中模拟卷》改名为「模拟卷_早期草稿.pdf」并加盖醒目印记，
彻底消除它与《模拟卷B》的混淆。仅做 PDF 叠加，不改动任何题目内容。

⚠ 本脚本已于 2026-11-10 应用一次：源文件 期中模拟卷.pdf 已删除、重命名为
模拟卷_早期草稿.pdf 并加盖上下两道红条。请勿重复运行（会叠加双重印记）。
"""
import os
import pymupdf as fitz

# 已加盖印记的产物（同时作源）；重复运行会双重印记，故默认跳过。
SRC = "../Downloads/模拟卷_早期草稿.pdf"
OUT = "../Downloads/模拟卷_早期草稿.pdf"
if os.path.exists(SRC):
    print("已应用过（模拟卷_早期草稿.pdf 已含印记），跳过；如需重做请先移除印记。")
    raise SystemExit(0)

# 红条配色（cmyk 近似的 RGB）
RED = (0.78, 0.10, 0.10)
WHITE = (1, 1, 1)

d = fitz.open(SRC)
W, H = 595, 842  # A4


def center_x(text, fontsize):
    """按字符宽度估算文本宽度以居中对齐（CJK 全角约 fontsize，其余约 0.5）。"""
    w = 0.0
    for ch in text:
        w += fontsize if ord(ch) > 0x2E80 else fontsize * 0.5
    return (W - w) / 2


for p in d:
    # 顶部红条：声明废弃 / 被取代 / 无答案册
    p.draw_rect(fitz.Rect(0, 0, W, 20), color=RED, fill=RED)
    p.insert_text(
        (center_x("⚠ 早期草稿（已废弃） · 已被 A/B/C 三卷取代 · 无答案册", 9.5), 14),
        "⚠ 早期草稿（已废弃） · 已被 A/B/C 三卷取代 · 无答案册",
        fontname="china-s", fontsize=9.5, color=WHITE,
    )
    # 底部红条：明确指向正式 B 卷
    p.draw_rect(fitz.Rect(0, H - 32, W, H), color=RED, fill=RED)
    p.insert_text(
        (center_x("请勿与《模拟卷B》混淆 —— 正式 B 卷见 模拟卷B.pdf 或合集 p15", 9), H - 11),
        "请勿与《模拟卷B》混淆 —— 正式 B 卷见 模拟卷B.pdf 或合集 p15",
        fontname="china-s", fontsize=9, color=WHITE,
    )

if os.path.exists(OUT):
    os.remove(OUT)
d.save(OUT, garbage=4, deflate=True)
d.close()
print("written:", OUT, "pages", fitz.open(OUT).page_count)
