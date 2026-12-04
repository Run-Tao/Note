# next_actions.md — 日报作业单（机器可读，每期报告先读后写）

> **规则**：每期日报生成时 **先读本文件 → 写报告 §三 结账 → 覆盖回写本文件**。
> 编号 `A` = 必做（当期不做记为违约）；`B` = 应做；`C` = 可延。
> **新增条款（2026-12-02）**：任何条目连续 2 期未完成，必须补 `due` 与 `drop_if`（放弃条件）；否则不许继续留在这张表上。
> 最后更新：2026-12-04（W49 D5，来源报告 `Daily_Report/2026-12-04.md` §三）

## 已结账（保留一期，供追溯）

- ✅ 2026-12-04 Day95 独立复跑零更正（exit 0 / 37.8 s / `git diff` 仅 `elapsed_s` 34.7→34.82，已 `git checkout --` 还原）
- ✅ 2026-12-04 `next_actions.md` 首次完整结账 + 回写
- ✅ 2026-12-04 Day93 §二 标题句已改（`price_per_plain` 仍待降级，见 #6）
- ✅ 2026-12-02 `report_gap_check.py` 入库并跑通（连 3 期违约）
- ✅ 2026-12-02 `next_actions.md` 落地（上期唯一 A 类）
- ✅ 2026-12-02 报告闸门 R1 写入 `Daily_Report/README.md`

## 待办

| # | 级别 | 动作 | 判据（可复现） | due | drop_if |
|---|---|---|---|---|---|
| 1 | A | 报告 cron：**改判**——不是错峰问题而是出勤问题（12-03 整期缺）。授权时一并：00:10 执行 + 缺期自愈 | `cron` 配置变更（**需用户授权**） | 2026-12-05 | 用户明确拒绝 ⇒ `wontfix` |
| 2 | A | 12-06 那一讲定名字写进 `Teaching_Plan`（第 3 期） | `grep "2026-12-06" Teaching_Plan.md` 有命中（当前 = 0） | 2026-12-04 | — |
| 3 | A | `healthcheck.py` 挂 `report_gap_check` 三条断言 | `health` json 出现 `atlas_index` 字段 | 2026-12-06 | — |
| 4 | B | 补缺失日报日（现 10 天：含 12-03） | `report_gap_check.py` 缺口 = 0 或标注 `wontfix` | 2026-12-10 | 12-10 仍缺 ⇒ 写 `wontfix` + 原因 |
| 5 | B | 补 Day93 主题文献 1–3 篇 | `Downloads` 口径 PDF 计数 64 → ≥65 且 README 已登记 | 2026-12-04 | — |
| 6 | B | `price_per_plain` 降级（Day93 §二 标题已改，本项未做） | `grep -c price_per_plain "08 - Python/daily/2026-12-01/day93_result.json"` = 0 或改名 | 2026-12-05 | — |
| 7 | C | `elapsed_s` 机制修复（计时写 `timing.txt`） | 复跑两次 `git diff` 为空 | 2026-12-15 | — |
| 8 | C | `gaps.yaml` `version` 语义写死一句话 | `gaps.yaml` 顶部有定义注释 | 2026-12-15 | — |
| 9 | **A** | 改掉 Day95 的「反向外推低估 11.6%」——无法由 `day95_result.json` 复算（真值 +1.5%/+9.3% 高估），换成本报告 §2.2 的五格距离表 | `grep -c "11.6%" "04 - Optimization/Day95 - 多一个名额值多少钱0-1背包的间隙是0价目表却是台阶.md"` = 0 | 2026-12-05 | — |
| 10 | B | 闸门 **R2** 写入 `Daily_Report/README.md`：正文每个百分比须能由 `result.json` 经一条命令复算 | README 有 `## 闸门 R2` 节 | 2026-12-06 | — |
| 11 | B | Day94 WIP 收尾（教案 + json + 图）或显式 `_parked` | `ls "08 - Python/daily/2026-12-02/"` 有 json，或目录已移入 `_parked/` | 2026-12-08 | 12-08 仍无 ⇒ 移 `_parked/` |
| 12 | **A** | `health_*.json` 纳入 git + `report_gap_check` 加「health 逐日连续」断言（12-03 已物理丢失） | `git ls-files "*health_2026-12-03.json"` 非空 且 `report_gap_check.py` 输出第 [5] 行 | 2026-12-05 | — |
| 13 | B | 文献口径定案：65 与命令（实测 64）二选一，写进 `Learning_Status`（第 4 次修正） | 命令输出 = 报告写的数 | 2026-12-05 | — |
| 14 | C | MOC 同号重复查清（索引 88 条 vs 去重 87 编号），`report_gap_check` 闸门 [2] 改 `sort -u` 比较 | `[2]` 行显示「去重编号」而非「条数」 | 2026-12-08 | — |
