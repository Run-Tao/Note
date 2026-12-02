#!/usr/bin/env python3
"""report_gap_check.py — 日报连续性 + 教案索引一致性检查（零依赖）

用法:
  cd /home/ubuntu/Note && ./.venv/bin/python Mathematical_Modeling/System/report_gap_check.py --from 2026-08-23 --to 2026-12-01

退出码: 0 = 全部通过; 1 = 有缺口/不一致（缺口本身不算失败，用 --strict 才失败）
"""
from __future__ import annotations
import argparse, datetime as dt, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_DIR = os.path.join(ROOT, "Learning_Output", "Daily_Report")
MM = os.path.join(ROOT, "Mathematical_Modeling")
MOC = os.path.join(MM, "00 - MOC", "Mathematical Modeling MOC.md")
ATLAS = os.path.join(MM, "06 - Model Atlas", "模型备赛图谱.md")


def report_gaps(d0: dt.date, d1: dt.date):
    have = {f[:-3] for f in os.listdir(REPORT_DIR)
            if f.endswith(".md") and f[:2] == "20"}
    cur, miss = d0, []
    while cur <= d1:
        if cur.isoformat() not in have:
            miss.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return (d1 - d0).days + 1, (d1 - d0).days + 1 - len(miss), miss


def counters():
    moc = open(MOC, encoding="utf-8").read()
    moc_n = len(re.findall(r"^- \[\[Day", moc, flags=re.M))
    disk = 0
    for dirpath, _, files in os.walk(MM):
        if os.sep + ".git" in dirpath:
            continue
        disk += sum(1 for f in files if re.fullmatch(r"Day.*\.md", f))
    atlas = open(ATLAS, encoding="utf-8").read()
    m = re.search(r"全库 \*\*(\d+) 讲\*\*", atlas)
    atlas_n = int(m.group(1)) if m else -1
    latest = max(int(x) for x in re.findall(r"Day(\d+)", moc)) if moc else 0
    return moc_n, disk, atlas_n, latest, ("Day%d" % latest) in atlas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="d0", default="2026-08-23")
    ap.add_argument("--to", dest="d1", default=(dt.date.today() - dt.timedelta(days=1)).isoformat())
    ap.add_argument("--strict", action="store_true", help="有缺口即非零退出")
    a = ap.parse_args()
    d0, d1 = dt.date.fromisoformat(a.d0), dt.date.fromisoformat(a.d1)

    exp, got, miss = report_gaps(d0, d1)
    print(f"[1] 日报连续性 {d0}→{d1}: 应 {exp} / 实 {got} / 缺 {len(miss)}")
    if miss:
        print("    缺失: " + "  ".join(miss))

    moc_n, disk_n, atlas_n, latest, latest_in_atlas = counters()
    ok1 = moc_n == disk_n
    print(f"[2] MOC 索引 {moc_n} vs 磁盘 Day*.md {disk_n} -> {'OK' if ok1 else 'MISMATCH'}")
    ok2 = atlas_n == moc_n
    print(f"[3] Atlas 文首 {atlas_n} vs MOC {moc_n} -> {'OK' if ok2 else 'MISMATCH'}")
    ok3 = latest_in_atlas
    print(f"[4] Atlas 正文含最新一讲 Day{latest} -> {'OK' if ok3 else 'MISSING'}")

    bad = not (ok1 and ok2 and ok3)
    if a.strict and miss:
        bad = True
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
