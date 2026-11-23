# -*- coding: utf-8 -*-
"""外校线代期中真题考点频次统计（独立口径，不混期末表A/表B）。
输入: exam_items_midterm.json（逐题编码，2026-11-17 视觉/文本核对后建立）
输出: Note/Linear_Algebra/Exam/外校期中考点统计_2026-11-17.md
规则: 复合题按 codes[0] 主考点计；超范围题(in_scope=false)单列不计入频次；
      points=null 的题只计题频不计分值；UNK 单列。
"""
import json, io, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "..", "Exam", "外校期中考点统计_2026-11-17.md")

NAMES = {
    "LA-01": "行列式与代数余子式", "LA-02": "伴随矩阵", "LA-03": "矩阵运算与矩阵方程",
    "LA-04": "逆矩阵与分块求逆", "LA-05": "初等变换与秩", "LA-06": "线性相关与线性表示",
    "LA-07": "向量组的秩与极大无关组", "LA-08": "基维数坐标过渡矩阵", "LA-09": "解判别",
    "LA-10": "解的结构与通解", "LA-11": "特征值与特征向量", "LA-12": "相似对角化",
    "LA-13": "实对称正交对角化", "LA-14": "二次型标准形", "LA-15": "正定二次型",
    "LA-16": "线性空间线性变换", "LA-17": "正交内积", "LA-18": "等价合同相似",
    "UNK": "考点未知（公式缺失待视觉核对）",
}

data = json.load(io.open(os.path.join(HERE, "exam_items_midterm.json"), encoding="utf-8"))
papers = data["papers"]

# ---- 校验 ----
problems = []
notes = []
for p in papers:
    known = [q["points"] for q in p["questions"] if q["points"] is not None]
    if known and len(known) == len(p["questions"]) and sum(known) != 100:
        if not p["exam_complete"]:
            notes.append("%s 为残卷，可见题分值和=%d（缺页所致，非编码错误）" % (p["id"], sum(known)))
        elif p.get("points_note"):
            notes.append("%s：%s" % (p["id"], p["points_note"]))
        else:
            problems.append("%s 分值和=%s≠100" % (p["id"], sum(known)))
    for q in p["questions"]:
        if q["codes"][0] not in NAMES:
            problems.append("%s q%s 未知码 %s" % (p["id"], q["q"], q["codes"][0]))

# ---- 卷概览 ----
rows_paper = []
for p in papers:
    qs = p["questions"]
    ins = [q for q in qs if q["in_scope"]]
    known = sum(q["points"] for q in qs if q["points"] is not None)
    allpoints = all(q["points"] is not None for q in qs)
    mock = (p["has_answer"] is True and p["exam_complete"]
            and all(q["in_scope"] for q in qs))
    rows_paper.append((p, len(qs), len(ins), known if allpoints else None, mock))

# ---- 频次（in_scope，主考点） ----
cnt = defaultdict(int); pts = defaultdict(int); paperset = defaultdict(set)
oos = []; unk = []
for p in papers:
    for q in p["questions"]:
        if not q["in_scope"]:
            oos.append((p, q)); continue
        c = q["codes"][0]
        if c == "UNK":
            unk.append((p, q)); continue
        cnt[c] += 1
        if q["points"] is not None:
            pts[c] += q["points"]
        paperset[c].add(p["id"])

total_q = sum(cnt.values()); total_pts = sum(pts.values())
order = sorted(cnt, key=lambda c: (-pts[c], -cnt[c], c))

L = []
w = L.append
w("# 外校期中考点统计（2026-11-17）")
w("")
w("> **口径红线**：本表只统计**外校期中卷**（西南交大 9 套 + 北大 3 套），")
w("> 与期末 14 套的表A/表B **完全独立、不合并**。外校卷≠交大考纲，频次只用于练习选题与整卷限时素材，不作押题。")
w("> 编码沿用 `Exam/考点索引.md` 表B 的 LA 码；复合题按主考点（codes[0]）计；")
w("> 超范围题（北大2016 第4题、北大2018 第5/6题）单列剔除；19-20(2) 卷未标分值只计题频；14-15 第7/9题公式缺失记 UNK。")
w("> 数据源：`Resources/Downloads/外校期中真题/exam_items_midterm.json`；生成器：同目录 `统计_外校期中.py`（重跑即刷新本表）。")
w("")
w("## 表 C-1 卷概览")
w("")
w("| 卷 | 学校/学年 | 题数 | 范围内题 | 分值和 | 时长 | 答案 | 卷完整 | 可整卷限时 |")
w("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for p, nq, ni, kp, mock in rows_paper:
    ans = {True: "有", False: "无", "partial": "部分(嵌卷)"}[p["has_answer"]]
    kpstr = str(kp) if kp is not None else "未标"
    if kp is not None and not p["exam_complete"]:
        kpstr += "(残卷)"
    if p.get("points_note"):
        kpstr += "*"
    w("| %s | %s %s | %d | %d | %s | %d min | %s | %s | %s |" % (
        p["id"], p["school"], p["year"], nq, ni,
        kpstr, p["minutes"], ans,
        "是" if p["exam_complete"] else "**残卷**",
        "**是**" if mock else "否"))
w("")
w("可整卷限时 = 有完整答案 + 卷完整 + 全部题在范围内。17-18B 试卷 PDF 缺页（页脚 2/6）故排除。")
w("* 分值和带星号者见文末「校验」说明（源文件自身分值不一致）。")
w("")
w("## 表 C-2 范围内考点频次（按分值降序）")
w("")
w("| 码 | 考点 | 题数 | 分值 | 覆盖卷数 | 占分值% |")
w("| --- | --- | --- | --- | --- | --- |")
for c in order:
    w("| %s | %s | %d | %d | %d | %.1f |" % (
        c, NAMES[c], cnt[c], pts[c], len(paperset[c]), 100.0 * pts[c] / total_pts))
w("| 合计 |（不含 UNK/超范围）| %d | %d | %d 卷 | 100.0 |" % (total_q, total_pts, len(papers)))
w("")
w("## 表 C-3 超范围题（剔除，不计入 C-2）")
w("")
w("| 卷 | 题 | 分值 | 码 | 内容 |")
w("| --- | --- | --- | --- | --- |")
for p, q in oos:
    w("| %s | %d | %d | %s | %s |" % (p["id"], q["q"], q["points"], q["codes"][0], q["note"]))
w("")
w("## 表 C-4 考点未知题（待视觉核对后补编码）")
w("")
w("| 卷 | 题 | 分值 | 说明 |")
w("| --- | --- | --- | --- |")
for p, q in unk:
    w("| %s | %d | %d | %s |" % (p["id"], q["q"], q["points"], q["note"]))
w("")
w("## 与期末表B四轴对照（只对照、不合并）")
w("")
w("期末 14 套表B（`Exam/考点索引.md`）1–3 章四轴：LA-01 行列式 175 / LA-09 解判别 157 / LA-03 矩阵运算 144 / LA-05 初等变换秩 83。")
four = ["LA-01", "LA-09", "LA-03", "LA-05"]
fpts = sum(pts[c] for c in four); fq = sum(cnt[c] for c in four)
w("外校期中同四轴合计：**%d 题 / %d 分**，占外校范围内分值 **%.1f%%**（期末口径为 70.5%%）。" % (fq, fpts, 100.0 * fpts / total_pts))
w("差异提示：外校期中**伴随矩阵 LA-02 与逆矩阵 LA-04 占比明显高于期末**（期中只考 1–3 章，行列式/矩阵工具题密度大）；")
w("向量组 LA-06/07 在西南交大卷中出现少、在北大卷中必考一大题（20 分），与交大作业 10/11（§3.2–3.3）方向一致，练习时北大向量组题可作提高素材。")
w("")
w("## 校验")
w("")
if problems:
    w("**发现问题**：" + "；".join(problems))
else:
    w("完整卷分值和=100（19-20(2) 未标分值除外）、编码均在 LA 表内：PASS。")
for n in notes:
    w("- 说明：" + n)
w("")
w("## 已知陷阱")
w("")
for c in data["meta"]["caveats"]:
    w("- " + c)
w("")

io.open(OUT, "w", encoding="utf-8").write("\n".join(L))
print("written:", os.path.normpath(OUT))
print("papers=%d  in_scope_q=%d  in_scope_pts=%d  oos=%d  unk=%d" % (len(papers), total_q, total_pts, len(oos), len(unk)))
print("four-axis: q=%d pts=%d (%.1f%%)" % (fq, fpts, 100.0 * fpts / total_pts))
for c in order:
    print("%s %s q=%d pts=%d papers=%d" % (c, NAMES[c], cnt[c], pts[c], len(paperset[c])))
print("problems:", problems or "none")
print("notes:", notes or "none")
print("mock-usable:", [p["id"] for p, _, _, _, m in rows_paper if m])