# -*- coding: utf-8 -*-
"""期中范围（交大教材 1-3 章）分值统计：从 exam_items.json 聚合，禁止手填。
考点代码 -> 教材章节映射依据 考点索引.md 447-533 行的教材映射表（2026-11-12 已核实）。
"""
import json
from collections import defaultdict

SRC = r"D:/Run_Tao/_线代真题_2026-11-12/exam_items.json"

# 考点代码 -> 交大教材章（1-3 章为期中范围）
CODE2CH = {
    "LA-01": 2,  # 行列式与代数余子式 -> §2.2
    "LA-02": 2,  # 伴随矩阵 -> §2.3 可逆
    "LA-03": 2,  # 矩阵运算与矩阵方程 -> §2.1
    "LA-04": 2,  # 逆矩阵与分块求逆 -> §2.3/2.4
    "LA-05": 2,  # 初等变换与矩阵的秩 -> §2.5
    "LA-09": 1,  # 线性方程组解的判别 -> §1.3
    "LA-06": 3,  # 线性相关性与线性表示 -> §3.2
    "LA-07": 3,  # 向量组的秩与极大无关组 -> §3.3
    "LA-10": 3,  # 解的结构与通解 -> §3.4
    "LA-08": 4,  # 基、维数、坐标与过渡矩阵 -> §4.2
    "LA-16": 4,  # 线性空间与线性变换 -> §4
    "LA-17": 4,  # 正交与内积 -> §4.3
    "LA-11": 5,  # 特征值 -> §5.1
    "LA-12": 5,  # 相似对角化 -> §5.2
    "LA-13": 5,  # 实对称正交对角化 -> §5.3
    "LA-14": 6,  # 二次型与标准形 -> §6.1
    "LA-15": 6,  # 正定二次型 -> §6.2
    "LA-18": 0,  # 矩阵等价/合同/相似：跨章综合，单独计，不计入 1-3 章
}

data = json.load(open(SRC, encoding="utf-8"))
papers = data["papers"]

# 按章聚合：题数、分值、出现卷数
ch_score = defaultdict(int)
ch_cnt = defaultdict(int)
ch_papers = defaultdict(set)
code_score = defaultdict(int)
code_cnt = defaultdict(int)
code_papers = defaultdict(set)
total = 0
unknown = []

for p in papers:
    pid = p["id"]
    for it in p["items"]:
        code = it["code"]
        sc = int(it["score"])
        total += sc
        if code not in CODE2CH:
            unknown.append((pid, it["no"], code))
            continue
        ch = CODE2CH[code]
        ch_score[ch] += sc
        ch_cnt[ch] += 1
        ch_papers[ch].add(pid)
        code_score[code] += sc
        code_cnt[code] += 1
        code_papers[code].add(pid)

print("=" * 62)
print("交大教材 1-3 章 = 期中范围 · 分值统计（脚本聚合，非手填）")
print("=" * 62)
print(f"数据源: {SRC}")
print(f"样本: {len(papers)} 套卷 / {sum(len(p['items']) for p in papers)} 题 / {total} 分")

print("\n[按教材章聚合]")
print(f"{'章':<6}{'题数':>6}{'分值':>8}{'出现卷数':>10}{'占比':>8}")
for ch in range(0, 7):
    label = {0: "跨章(LA-18)", 1: "第1章", 2: "第2章", 3: "第3章",
             4: "第4章", 5: "第5章", 6: "第6章"}[ch]
    pct = ch_score[ch] / total * 100
    print(f"{label:<6}{ch_cnt[ch]:>6}{ch_score[ch]:>8}{len(ch_papers[ch]):>10}{pct:>7.1f}%")

mid_score = ch_score[1] + ch_score[2] + ch_score[3]
mid_cnt = ch_cnt[1] + ch_cnt[2] + ch_cnt[3]
mid_papers = ch_papers[1] | ch_papers[2] | ch_papers[3]
print(f"\n【期中范围 1-3 章合计】{mid_cnt} 题 / {mid_score} 分 / {mid_score/total*100:.1f}% / 覆盖 {len(mid_papers)}/{len(papers)} 套")
print(f"  校验：1-3 章({mid_score}) + 4-6 章({ch_score[4]+ch_score[5]+ch_score[6]}) + 跨章({ch_score[0]}) = {mid_score+ch_score[4]+ch_score[5]+ch_score[6]+ch_score[0]} (应={total})")

print("\n[期中范围内按考点细分，按分值降序]")
rows = [(c, code_score[c], code_cnt[c], len(code_papers[c]), CODE2CH[c])
        for c in CODE2CH if CODE2CH[c] in (1, 2, 3)]
for c, sc, cnt, np, ch in sorted(rows, key=lambda x: -x[1]):
    print(f"  {c} 第{ch}章  {sc:>4}分 / {cnt:>2}题 / {np:>2}套")

# 2018M 期中卷专项
print("\n[2018M 期中卷 — 唯一同卷类样本，考点分布]")
mp = [p for p in papers if p["id"] == "2018M"]
if mp:
    m = mp[0]
    mcode = defaultdict(int)
    for it in m["items"]:
        mcode[it["code"]] += int(it["score"])
    for c, sc in sorted(mcode.items(), key=lambda x: -x[1]):
        ch = CODE2CH.get(c, "?")
        print(f"  {c} (第{ch}章)  {sc:>3}分")
    print(f"  合计 {sum(mcode.values())} 分 / {len(m['items'])} 题")
    ch3_in_mid = {c: sc for c, sc in mcode.items() if CODE2CH.get(c) == 3}
    if not ch3_in_mid:
        print("  ★ 不利结果：2018M 期中卷【零覆盖第3章】(线性相关/向量组的秩/解的结构)")
        print("    —— 不可拿这一套卷当考试大纲；用户明确的范围=1-3章仍以用户为准")
else:
    print("  未找到 2018M")

if unknown:
    print(f"\n[!] 未映射考点: {unknown}")
print("=" * 62)
