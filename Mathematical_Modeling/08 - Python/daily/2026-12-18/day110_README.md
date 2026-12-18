---
title: Day110 README · LASSO（坐标下降 / 软阈值 / 正则路径 / 三种尺子定 λ）十问与避坑
type: readme
subject: mathematical-modeling
lesson: Day110
date: 2026-12-18
tags:
  - mathematics
  - mathematical-modeling
  - readme
  - lasso
  - coordinate-descent
  - regularization-path
  - cross-validation
---

# Day110 README · LASSO —— 「这一项该不该进手册」

> 代码：`day110_lasso.py` · 裁判：`day110_check.py` · 产物：`day110_lasso.png` / `day110_result.json`
> 运行：`cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-18/day110_lasso.py"`
> 裁判：`cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-18/day110_check.py"`
> 教案：`04 - Optimization/Day110 - LASSO回归坐标下降软阈值正则路径这一项该不该进手册.md`
> 前接：`08 - Python/daily/2026-12-17/day109_README.md`（林场采伐）

## 场景（数据编的，结构是真的）

云溪县农经站 **300 条村-年记录 × 12 项指标**，预测「亩均纯收入」。真模型只有 3 项：

| 指标 | 真系数 |
|---|---|
| 灌溉保证率 | **+0.38** |
| 到县道距离 | **−0.22** |
| 水肥到位率 | **+0.15** |
| 其余 9 项 | 0 |

**人为塞进 4 列**（年报里常见的毛病）：

| 列 | 塞法 |
|---|---|
| `经营净收入2`（第 10 列） | = `灌溉保证率` **完全复制** ⇒ $X^\top X$ 秩 11、条件数 3.15e16 |
| `劳均耕地2`（第 11 列） | = `劳均耕地` + 5% 噪声 |
| `海拔2`（第 12 列） | = `海拔` + 5% 噪声 |
| `经营净收入`（第 9 列） | 纯噪声（伪指标，跟 y 无关） |

训练 300 条（种子 20261218）/ 测试 80 条（种子 20261219）。

---

## 十问

**1. 这个方法解决什么问题？**
一堆指标（还有重复计量 / 伪指标）一起上，想知道「**哪几项真该留**」+「**留几项预测更好**」。
正是 [[Day51 - 回归诊断OLS四假设与热电厂燃煤单耗账本|Day51]] 清单里那条待办的「Ridge-Lasso-弹性网」中 **Lasso** 那一格。

**2. 为什么不能直接 OLS？**
第 10 列是第 2 列的**完全复制** ⇒ $X^\top X$ 奇异（秩 11），`solve` 当场报 `Singular matrix`；
`lstsq` 的最小范数解把系数摊成 0.03 / 0.27 / **2.85** —— 那个 2.85 没有意义（同样的拟合也可以给 −2.85）。

**3. LASSO 在数学上做了什么？**
在最小二乘后面加 $\lambda\sum|b_j|$。罚的**尖角**（$|b|$ 在 0 的次梯度是 $[-1,1]$）让「不够有用的系数」正好等于 0。
⇒ 同时干两件事：**收缩**（治共线）+ **选择**（出 0）。

**4. 怎么解？**
坐标下降 + **软阈值** $S_\lambda(z)=\operatorname{sign}(z)\max(|z|-\lambda,0)$：每次只动一个坐标，削掉 λ。
凸 ⇒ 局部/全局（[[Day105 - 分布式优化对偶分解与坐标下降五村争水权|Day105]] 的「坐标下降能停在伪局部」在凸问题里不发生）。

**5. 怎么定 λ？**
**不是只有一个答案**：CV / 1se / BIC 三把尺子 ⇒ λ = **0.04528 / 0.00265 / 0.06242**，
非零 **7 / 10 / 4** 项。**论文必须写清用了哪把尺子**，「最优 λ」是伪命题。

**6. 代价是什么？**
系数被**压小**（有偏）；真模型稠密时 CV 会把 λ 压回 0，LASSO 退化成 OLS —— **它不会硬砍真信号**。

**7. LASSO 选的是最好的 k 项吗？**
**不是**：同 $k=6$ 穷举 $\binom{12}{6}=924$ 个子集，最优子集 SSE=188.1075 vs LASSO 支撑 SSE=190.6281 ⇒ **差 1.34%**。
它是「压」不是「选」。

**8. 共两列一样会怎样？**
**劈权重 + 看列序**：原列序 第1列 +0.4805 / 第5列 +0.0041；换列序反过来 ⇒ **谁被留取决于列放在第几**。
⇒ 「LASSO 选变量」在共线面前要加一句：**它挑的是矩阵，不是变量**。

**9. 怎么验证？**
KKT 条件（凸 ⇒ 充分必要，非零处 $\partial f/\partial b_j = \lambda$、零处 $|\partial f/\partial b_j|\le\lambda$）
+ Bootstrap 入选频率 + 换样本复算。

**10. 最该记住的一句话？**
**LASSO 把「这个指标值不值得留」变成一条连续曲线（路径），而不是一个 0/1 判断。**

---

## 闸门（9/9，主脚本断言 + 裁判对账）

| 闸门 | 结果 |
|---|---|
| 手写 CD 与 sklearn 逐系数一致 | ✅ max\|Δb\| = **7.2e-16** |
| 目标值一致 | ✅ 0.3725122757 |
| λ_max 闭式重算 | ✅ 0.530950 = 0.530950 |
| CV 最优 λ 复算 | ✅ 0.045278 = 0.045278 |
| CV 5 折均值 MSE 复算 | ✅ 0.676176 = 0.676176 |
| LASSO 测试 RMSE 复算 | ✅ 0.841435 = 0.841435 |
| OLS 测试 RMSE 复算 | ✅ 0.874305 = 0.874305 |
| **KKT 成立**（非零处 = λ、零处 ≤ λ） | ✅ 非零偏差 **4.2e-17**；零处 max 0.047056 < 0.05 |
| 最优 k 项子集比 LASSO 支撑更低 | ✅ 188.1075 < 190.6281（**−1.34%**） |

## 裁判（`day110_check.py`，独立重写、常量重抄）

| 量 | 主脚本 | 裁判 | 差 |
|---|---|---|---|
| λ_max | 0.530950 | 0.530950 | 0.0e+00 |
| CV λ | 0.045278 | 0.045278 | 0.0e+00 |
| CV MSE | 0.676176 | 0.676176 | 9.7e-14 |
| LASSO RMSE | 0.841435 | 0.841435 | 5.6e-14 |
| OLS RMSE | 0.874305 | 0.874305 | 0.0e+00 |
| 手写 vs sklearn | — | — | 7.2e-16（记录值） |
| KKT 非零偏差 | — | — | 4.2e-17 |
| sklearn 目标 vs 主脚本 obj | 0.3725122757 | 0.3725122757 | 0.0e+00 |

> 裁判还做了**第 ③ 条**：穷举 $\binom{12}{k}$ 子集，找到比 LASSO 更低的最优子集（**这是对「LASSO=选变量」的反驳**，不是对账项）。

## 避坑（本轮真实翻车）

1. 🔴🔴 **`solve(XᵀX, Xᵀy)` 崩 `Singular matrix`**（第 10 列是第 2 列完全复制，秩 11、条件数 3.15e16）→ 换 `lstsq`，
   但「最小范数解的系数没意义」这一条**要写进教案**，不能悄悄换掉。
2. 🔴🔴 **第一版数据「没故事」**：n=150、噪声 0.8 ⇒ 三把尺子都给 10 项；根因是信噪比 / 样本量。
   **把 n 提到 300（并让 BIC 尺子真正挑到 4 项）之后**，CV=7 / 1se=10 / BIC=4 的对照才立起来。
3. 🔴 **CV 曲线的「MSE」不是「最优目标值」**：裁判第一版拿 `sel["cv"]["obj"]`（放回**全量**训练集算的目标 0.3678）
   去比 CV 的 0.6762 ⇒ 差 0.31 被误判 FAIL。**修法：JSON 里加 `cv_mse_at_cv_lam` 字段**，专供裁判。
4. 🔴 **裁判用 SLSQP 解 QP ⇒ 停错**（差 0.236；`success=True` 但解不对）。换「**KKT 条件检查** + **穷举子集**」两条更干净的路。
5. 🔴 **「同支撑比 SSE」时 LASSO 侧用了错缩放的 `alpha`**（`LAM_CHECK/std`）⇒ 造出来的数像、实际不是同一件事。
   **修法：支撑比 SSE 时 LASSO 侧直接用该支撑上的 OLS SSE**，把「支撑」和「拟合」分开写。
6. ⚠ **`np.int64` 不能进 json** → `TypeError: Object of type int64 is not JSON serializable` ⇒ 写成 `int(j)`。
7. ⚠ **json 里的 `null`**：BIC 尺子的 `cv_mse` 本就没有 ⇒ 写 `null`，裁判要跳过。
8. ⚠ **中文字体** `Noto Sans CJK SC` + `axes.unicode_minus=False` 先注册（`-W error` 下缺字形直接崩，第 8 次踩）。
9. ⚠ **CV 图里 1se 离 λ_min 差两个数量级**把 x 轴压扁 → 改成「画 `mean+1se` 水平线 + 在交点竖线」，才读得懂。

## 本轮未做（如实记录）

- **Elastic Net / 分组 LASSO / adaptive LASSO** 没做（只做纯 L1）；
- **L0 最优子集只穷举了 k=6**（$\binom{12}{6}=924$），**全 $2^{12}$ 枚举**没做；
- **pathwise 热启动加速比** 没测（只用 `LassoCV` / `lasso_path` 的实现，没做「和前一个 λ 的热启动」对比）；
- **`p > n` 高维** 没做（本讲 $300 \gg 12$）；
- **系数的 bootstrap 置信区间** 没做（只做「入选频率」）；
- 文献：Tibshirani 1996（Wiley 付费）**仅在线**、Friedman-Hastie-Tibshirani 2010（JSS）**未下载**；
  本轮**已下载** Wu-Lange 2008、Liu-Zhao-Zhang 2015 两篇（见 `Resources/README.md`）；
- **数据是编的**，不可外推。

## 文献（本轮，见 `Resources/README.md`）

- **Wu, T. T., & Lange, K. (2008). Coordinate descent algorithms for lasso penalized regression.** arXiv:0803.3876 — **已下载**（304,741 bytes，`%%EOF` ✅）
- **Liu, J., Zhao, Z., & Zhang, R. (2015). Successive ray refinement and its application to coordinate descent for LASSO.** arXiv:1512.05808 — **已下载**（2,149,272 bytes，`%%EOF` ✅）
- **Tibshirani 1996**（LASSO 原文，JRSS-B）、**Friedman et al. 2010**（glmnet，JSS）**仅在线 / 未下载**
- ⚠ **本轮曾把 `1503.05735`、`0708.1819` 当成 Tibshirani 1996 / Friedman 2010 下载并入库，后经 `arxiv.org/abs` 核标题发现是
  两篇无关数学物理论文，已删除** —— **arXiv 数字 ID 不能靠印象猜，必须回 `abs` 页核标题**。
