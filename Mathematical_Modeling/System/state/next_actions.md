# next_actions.md — 日报作业单（机器可读，每期报告先读后写）

> **规则**：每期日报生成时 **先读本文件 → 写报告 §三 结账 → 覆盖回写本文件**。
> 编号 `A` = 必做（当期不做记为违约）；`B` = 应做；`C` = 可延。
> **新增条款（2026-12-02）**：任何条目连续 2 期未完成，必须补 `due` 与 `drop_if`（放弃条件）；否则不许继续留在这张表上。
> 最后更新：2026-12-02（W49 D3，来源报告 `Daily_Report/2026-12-02.md` §八）

## 已结账（保留一期，供追溯）

- ✅ 2026-12-02 `report_gap_check.py` 入库并跑通（连 3 期违约）
- ✅ 2026-12-02 `next_actions.md` 落地（上期唯一 A 类）
- ✅ 2026-12-02 报告闸门 R1 写入 `Daily_Report/README.md`

## 待办

| # | 级别 | 动作 | 判据（可复现） | due | drop_if |
|---|---|---|---|---|---|
| 1 | A | 报告 cron 错峰 23:00 → 00:10 | `cron` 配置项变更（**需用户授权**） | 2026-12-05 | 用户明确拒绝 ⇒ `wontfix` |
| 2 | A | 12-06 那一讲定名字写进 `Teaching_Plan` | `grep "2026-12-06" Teaching_Plan.md` 有命中 | 2026-12-04 | — |
| 3 | A | `healthcheck.py` 挂上 `report_gap_check` 的三条断言 | `health` json 出现 `atlas_index` 字段 | 2026-12-06 | — |
| 4 | B | 补 8 个缺失日报日（各 5 行） | `report_gap_check.py` 缺口 = 0 或标注 `wontfix` | 2026-12-10 | 12-10 仍缺 ⇒ 写 `wontfix` + 原因 |
| 5 | B | 补 Day93 主题文献 1–3 篇 | `Downloads` PDF 计数 65 → ≥66 且 README 已登记 | 2026-12-04 | — |
| 6 | B | `price_per_plain` 降级 + Day93 §二 标题句改正 | `grep price_per_plain day93_result.json` 为空或改名 | 2026-12-04 | — |
| 7 | C | `elapsed_s` 机制修复（计时写 `timing.txt`） | 复跑两次 `git diff` 为空 | 2026-12-15 | — |
| 8 | C | `gaps.yaml` `version` 语义写死一句话 | `gaps.yaml` 顶部有定义注释 | 2026-12-15 | — |
