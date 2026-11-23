# -*- coding: utf-8 -*-
"""从 exam_items.json 提取 1-3 章各考点的题号定位，标注答案可用性。
执行卡验收题 = 优先取答案可读卷(2008B/2007B/2009B/2010B/2011B)的分值较高题。
数字全部来自一手数据，禁止手填。
"""
import json
from collections import defaultdict

SRC = r"D:/Run_Tao/_线代真题_2026-11-12/exam_items.json"
ANS_OK = {"2008B", "2007B", "2009B", "2010B", "2011B"}  # 答案可实际核对
CODE2CH = {
    "LA-01": 2, "LA-02": 2, "LA-03": 2, "LA-04": 2, "LA-05": 2,
    "LA-09": 1, "LA-06": 3, "LA-07": 3, "LA-10": 3,
}
CNAME = {
    "LA-01": "行列式与代数余子式", "LA-09": "方程组解的判别", "LA-03": "矩阵运算与矩阵方程",
    "LA-05": "初等变换与秩", "LA-06": "线性相关与线性表示", "LA-10": "解的结构与通解",
    "LA-02": "伴随矩阵", "LA-04": "逆矩阵与分块求逆", "LA-07": "向量组的秩与极大无关组",
}

d = json.load(open(SRC, encoding="utf-8"))
by_code = defaultdict(list)  # code -> [(pid, no, score, ans_ok, desc)]
for p in d["papers"]:
    for it in p["items"]:
        c = it["code"]
        if c in CODE2CH:
            by_code[c].append((p["id"], it["no"], int(it["score"]),
                               p["id"] in ANS_OK, it.get("desc", "")))

order = ["LA-01", "LA-09", "LA-03", "LA-05", "LA-06", "LA-10", "LA-02", "LA-04", "LA-07"]
print("=" * 66)
print("1-3 章考点题号定位（答案可核对卷：2008B/2007B/2009B/2010B/2011B）")
print("=" * 66)
for c in order:
    items = by_code[c]
    total = sum(x[2] for x in items)
    ok = [x for x in items if x[3]]
    # 验收题：答案可读卷里分值最高的 2 题
    ok_sorted = sorted(ok, key=lambda x: (-x[2], x[0]))
    verify = ok_sorted[:2]
    print(f"\n{c} {CNAME[c]} — 全量 {len(items)}题/{total}分 | 答案可核对 {len(ok)}题")
    if verify:
        vs = " ; ".join(f"{p} {no}({sc}分)" for p, no, sc, _, _ in verify)
        print(f"  ★ 验收题(答案可读，取分值最高): {vs}")
    else:
        print("  ★ 无答案可读题 —— 做后只能对讲义结论，不能对官方答案")
    # 全部题号（紧凑）
    allref = " ".join(f"{p}:{no}" for p, no, sc, _, _ in sorted(items, key=lambda x: (x[0], x[1])))
    print(f"  全部定位: {allref}")
print("=" * 66)
