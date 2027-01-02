# Resources 资料库

汇总课程、书籍、视频、博客，按 Level 或主题分类。

每条记录：名称、难度（入门 / 进阶）、语言、推荐理由、链接。

- **可下载的文档**（论文、PDF、官方文档、可保存网页）统一下载到 `Downloads/` 子目录，索引记录本地路径，笔记引用本地文件而非外链；
- **仅在线资源**（视频、需登录等）才只记链接，并标注"仅在线"。

建议标注状态：已读 / 在读 / 待读，并定期清理。

---

## 2026-11-11 增补：Strang 教材与名校线代课程

> 背景：课程进度已到「线性相关」，需从零补课。**以下全部链接于 2026-11-11 打开官方一手页面核实**，未采用二手转述。
> 配套讲义：[[补课讲义1_向量与线性组合|第 1 讲 向量与线性组合]] → [[补课讲义2_消元与秩|第 2 讲 消元与秩]] → [[补课讲义3_线性相关|第 3 讲 线性相关（当前进度）]] → [[补课讲义4_国内教材对照补遗|第 4 讲 国内教材对照补遗（同进度补漏）]]。
> **2026-11-12 追加**：[[补课讲义5_二次型与正定|第 5 讲 二次型与正定]] —— 不是课堂顺序的下一讲，而是按全量真题缺口提前补的专题（见下方「应试产物」节）。
> 版本基准：**Gilbert Strang, *Introduction to Linear Algebra*, 6th ed., 2023, Wellesley-Cambridge Press, ISBN 978-17331466-7-8**（官网入口 <https://math.mit.edu/~gs/linearalgebra/>）。库内 Level 笔记沿用第 5 版编号，差异见文末「版本提醒」。

### 已下载到 `Downloads/`（可离线读，笔记引用本地路径）

| 资料 | 难度 / 语言 | 对应进度 | 本地文件 | 状态 |
| --- | --- | --- | --- | --- |
| [第 6 版目录与前言 PDF](https://math.mit.edu/~gs/linearalgebra/ila6/Introduction%20to%20Linear%20Algebra%206th%20edition_02.pdf)（10 页） | 入门 / 英语 | 全部三讲；前言明写「线性无关与列空间已提前到课程最前面」 | `Downloads/ila6_toc_preface.pdf` | 待读 |
| [§1.4 Matrix Multiplication *AB* and *CR*](https://math.mit.edu/~gs/linearalgebra/ila6/ila6_1_4.pdf)（12 页，p.27–38） | 入门 / 英语 | 第 1 讲；$A=CR$ 的出处 | `Downloads/ila6_sec1_4_AB_CR.pdf` | 待读 |
| [§3.5 Dimensions of the Four Subspaces](https://math.mit.edu/~gs/linearalgebra/ila6/ila6_3_5.pdf)（14 页，**p.129–142 节选**） | 进阶 / 英语 | 第 3 讲之后；四个子空间的维数 | `Downloads/ila6_sec3_5_four_subspaces.pdf` | 待读 |
| [Selected Solutions to Problem Sets](https://math.mit.edu/~gs/linearalgebra/ila6/ila6sols.pdf)（141 页，2023-11） | 入门 / 英语 | 配套习题自查 | `Downloads/ila6_selected_solutions.pdf` | 待读 |
| [Boyd & Vandenberghe, *Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/)（473 页；剑桥大学出版社授权作者免费公开） | 进阶 / 英语 | 应用向补充（Stanford ENGR108 / UCLA EE133A 教材），对应库内 ML 方向 | `Downloads/vmls_boyd_vandenberghe.pdf` | 待读 |

五份 PDF 均已校验可正常打开、页数如上；均来自作者 / 出版社 / 大学官网的合法公开版本。

### 仅在线（课程、视频、目录页）

| 课程 / 资源 | 难度 / 语言 | 推荐理由 | 链接 | 状态 |
| --- | --- | --- | --- | --- |
| **MIT OCW 18.06 Linear Algebra, Spring 2010**（Prof. Gilbert Strang 授课，34 讲完整视频 + 文字稿） | 入门 / 英语 | **主课**；Lecture 9「Independence, basis, and dimension」正对当前进度，Lecture 10「The four fundamental subspaces」紧随其后 | [课程主页](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) · [Lecture 9](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-9-independence-basis-and-dimension/) · [Lecture 10](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-10-the-four-fundamental-subspaces/) | 待读（仅在线） |
| **MIT OCW 18.06SC, Fall 2011**（OCW Scholar 自学版：35 讲 + 36 个助教解题视频，其中 6 个有中文） | 入门 / 英语 + 部分中文 | 为零基础自学者重排，Unit I「$A\mathbf{x}=b$ and the Four Subspaces」含 linear dependence / basis / dimension；**最适合本轮补课** | [Syllabus](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/syllabus) | 待读（仅在线） |
| **MIT OCW 18.06 课程包下载页**（Problem Set 1–10 解答、Exam 1–3 与 Final 解答） | 入门 / 英语 | 免费习题与自测，配 `ila6_selected_solutions.pdf` | [下载页](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/download/) | 待读（仅在线） |
| **MIT OCW RES.18-010「A 2020 Vision of Linear Algebra」**（Strang 6 个短片讲推荐主题顺序；另有 2021 Part 6 求零空间、2023 五大分解、2024「$A=CR$」与四子空间） | 入门 / 英语 | 解释「为什么把线性无关与列空间提前」，正是本轮讲义的编排依据 | [视频清单](https://ocw.mit.edu/courses/res-18-010-a-2020-vision-of-linear-algebra-spring-2020/download/) | 待读（仅在线） |
| **MIT OCW 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning, Spring 2018**（先修 18.06；教材 *Linear Algebra and Learning from Data*, 2019） | 进阶 / 英语 | 后续路线：把线代接到深度学习，对应 [[Level7_Linear_Algebra_in_ML\|Level 7]] / [[Level8_Linear_Algebra_in_DL\|Level 8]] | [Syllabus](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/pages/syllabus) | 待读（仅在线） |
| 高教社《线性代数导论》第 5 版中文版（2024-06，ISBN 978-7-04-062132-7） | 入门 / 中文 | 中文术语对照：§3.4「线性无关、基与维数」、§3.5「四个子空间的维数」 | [出版社目录页](https://xuanshu.hep.com.cn/front/book/findBookDetails?bookId=6620038b74ce561611bd9f10) | 待读（仅在线） |
| Stanford ENGR108 / UCLA EE133A 课程页（VMLS 配套） | 进阶 / 英语 | 应用向线代的另一条名校课程线 | [Stanford VMLS 官网](https://web.stanford.edu/~boyd/vmls/) | 待读（仅在线） |

### 按补课进度怎么配（讲义 ↔ 教材 ↔ 讲次）

| 讲义 | Strang 第 6 版 | MIT 18.06 (Spring 2010) | 18.06SC Unit I | 本地 PDF |
| --- | --- | --- | --- | --- |
| 第 1 讲 向量与线性组合 | Ch.1 §1.1–1.4（p.2–38） | L1–L3 | 开头若干 session | `ila6_sec1_4_AB_CR.pdf` |
| 第 2 讲 消元、秩与解的结构 | Ch.2 §2.1–2.4（p.39–74）、Ch.3 §3.1–3.3（p.75–105） | L2、L4、L6、L7、L8 | $A\mathbf{x}=b$ 与四个子空间 | `ila6_toc_preface.pdf` |
| **第 3 讲 线性相关（当前进度）** | **§3.4 Independence, Basis, and Dimension（p.106）**；§3.5（p.120）预告 | **L9**「Independence, basis, and dimension」、L10「The four fundamental subspaces」 | independence / basis / dimension | `ila6_sec3_5_four_subspaces.pdf`、`ila6_selected_solutions.pdf` |
| 第 4 讲 国内教材对照补遗（同进度） | §2.2 p.49 / §2.4 p.64 / §3.1 p.76 / §3.3 p.95 / **Ch.5 Determinants p.191** | **L3, L5, L18–L20, L31** | 换一套术语，不新增进度 | `ila6_toc_preface.pdf` |
| **第 5 讲 二次型、标准形与正定**（**应试 P0 缺口**，课堂尚未讲到） | §6.3（p.239）主题级映射；标准形 / 规范形 / 惯性定理以交大教材 **§6.1–6.2（p.212 / p.220）** 为主 | 按讲次标题（对称阵 / 正定）对齐，不套节号 | 无对应（后半学期内容） | `ila6_toc_preface.pdf`（仅目录核对） |

3Blue1Brown《线性代数的本质》第 1–13 集已在 [[Learning_Roadmap]] 各 Level 的「推荐资料」列出，**不重复登记**，仅作几何直觉补充。

### 2026-11-12 增补：全量真题驱动的应试产物（**本库自产，不在 `Downloads/`**）

> 原件与脚本在 `D:/Run_Tao/_线代真题_2026-11-12/`（**不在 git 库内**，避免 80 MB 二进制进版本库）；库内只留 Markdown 与链接。

| 产物 | 位置 | 说明 |
| --- | --- | --- |
| [[补课讲义5_二次型与正定]] | `Notes/` | 补全量真题暴露的零覆盖缺口（**33 题 171 分 / 12.2%**）；数值复核 `D:/Run_Tao/线代二次型_数值复核.py` **58/58 PASS**；**门禁未过** |
| [[考点索引]] | `Exam/` | 表 A **282 行** / 表 B **18 行**，14 套 / 282 题 / 1400 分；生成器 `build_index.py` + 数据 `exam_items.json` |
| [[题型专题]] / [[应试执行卡]] / [[速查卡]] | `Exam/` | 均由全量表 B 驱动；都写入「先过 [[双轨工作流]] 门禁」前提与 B 类样本偏差 |
| [[真题卷清单]] / `manifest.json` | `Exam/` / 工作目录 | 81 个唯一文件清单与可读性分级；15 个老 `.doc` 已用 Word COM 转 PDF（17/17） |
| [[交大线代历年真题全解讲义_2005-2021]] | `Notes/` + `D:/Run_Tao/线代真题讲义_LaTeX/` | **2026-12-26 新增**：本校 14 套真题（282 题 / 1400 分）全解讲义（256 页 PDF + Markdown）+ 无解析刷题本（61 页 PDF）；14/14 SymPy 592 项复核 PASS，含 62 条原卷/原答案勘误（五联全 0 缺陷） |
| 脚本（工作目录） | `D:/Run_Tao/_线代真题_2026-11-12/` | `build_manifest.py`、`convert_doc.py`、`render_all.py`、`add_papers.py`、`add_pages.py`、`build_index.py`、`merge_full.py` |

> **红线**：**11/14 是 B 类卷**，自动化专业实际考 A 类还是 B 类未获官方确认；上述统计只描述「已读过的 14 套」，不作考试大纲、不出卷、不做难度对标。

### 版本提醒（查资料先看这条）

- 第 **6** 版（2023）第 3 章名为 *The Four Fundamental Subspaces*，§3.4「Independence, Basis, and Dimension」**p.106**、§3.5「Dimensions of the Four Subspaces」**p.120**；第 **5** 版（2016）第 3 章名为 *Vector Spaces and Subspaces*，§3.4 **p.163**、§3.5 **p.180**。**章节号相同、页码不同，章名不同。**
- 18.06 (Spring 2010) 的视频页仍标注第 5 版，并注明录像摄于 **1999 年秋**，与现行版章节不完全对应；18.06SC (Fall 2011) 指定第 4 / 5 版。看视频时按**讲次标题**对齐，不要按节号硬套。
- 官方免费 §3.5 样章是 **p.129–142 的节选**，不是完整 §3.5（全节从 p.120 起）；已实测其首页页眉为 129。引用时须注明「节选」。
- VMLS 的 PDF 是剑桥大学出版社授权作者挂在 Stanford 官网的合法免费版，可离线保存；勿从第三方站点取。
- **行列式的顺序差异**：第 6 版把 Determinants 放在 **Ch.5 p.191**（§5.1 3×3 行列式与余子式 p.192 / §5.2 计算与应用 p.198 / §5.3 面积与体积 p.204），远晚于 §3.4 的线性无关；18.06 对应 **L18–L20**，也晚于 L9 九讲。国内常见教材把它放在线性相关之前，查资料时按主题而非节号对齐。

---

## 2026-11-17 增补：外校期中真题（西南交通大学 + 北京大学）

> 背景：本校期中样本仅 1 套（2018M、无答案）。按高数思路补外校期中真题 → 脚本频次统计 → 解锁整卷限时。
> **以下 22 个文件均于 2026-11-17 真实下载并逐一打开/解析校验**；来源为两校学生资料库 GitHub 仓库原文件（一手仓库，非二手转帖）。
> 来源页：西南交大 <https://swjtuhub.cn/试卷作业/线性代数/>（文件位于 GitHub `swjtuhub/SWJTU-Courses` 仓库 `试卷作业/线性代数/试卷/`）；北大 GitHub `lib-pku/libpku` 仓库 `专业课/线性代数/`（zju-icicles 仓库无线代目录，已核实放弃）。
> **口径红线**：外校卷≠交大考纲；频次独立建表 [[外校期中考点统计_2026-11-17|表 C]]（`Exam/`），**不混期末表A/表B**；外校答案用作模拟答案键前必须 sympy 复核。
> 下载脚本 `Downloads/外校期中真题/西南交通大学/_download_swjtu.py`：raw.githubusercontent 直连慢且截断，**必须走本地代理 127.0.0.1:7890**（FlClash）。

### 已下载到 `Downloads/外校期中真题/`（12 套期中卷逐题编码完毕）

| 卷（学校 / 学年） | 范围匹配教材 1–3 章 | 答案 | 本地文件（相对 `Downloads/外校期中真题/`） | 备注 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 西南交大 2024-25 B 半期 | 全匹配 | **有** | `西南交通大学/24-25线性代数B半期考试试题.pdf` + `…答案.pdf` | 14 题 100 分 90min；**整卷限时首选 D-3**；答案键 sympy **25/25 PASS**；答案 PDF 页头陈旧标 22-23/100min（内容逐题配对确认属 24-25） | 已编码+已复核 |
| 西南交大 2022-23 B 半期 | 全匹配 | **有** | `西南交通大学/22-23线性代数B半期考试试题.pdf` + `…试题答案.pdf` | 14 题 100 分；公式为图像对象，**抄题需视觉核对**；**整卷限时 D-2**；答案键 sympy **26/26 PASS**；答案页头 100min vs 卷面 90min | 已编码+已复核 |
| 西南交大 2020-21 B 期中 | 全匹配 | **有**(docx) | `西南交通大学/20-21 线性代数B 期中试卷.pdf` + `…参考答案.docx` | 14 题 100 分；第 8 题已渲染 `_png/swjtu20-21_p2.png` 核对 | 已编码 |
| 西南交大 2019-20(2) B 期中 | 全匹配 | **有** | `西南交通大学/19-20(2) 线性代数B 期中试卷.pdf` + `…答案.pdf` | 7 题 **60min**；卷面未标每题分值，只计题频 | 已编码 |
| 西南交大 2017-18 B 期中 | 全匹配 | 有 | `西南交通大学/17-18 线性代数B 期中试卷.pdf` + `…答案.pdf` | **残卷**：PDF 缺页（页脚 2/6），11 题截断、12 题起缺失；卷面带批注；不作整卷 | 已编码(可见部分) |
| 西南交大 2023-24 B 半期 | 全匹配 | 无 | `西南交通大学/23-24线性代数B半期试卷 .pdf` | 14 题 100 分；**文件名尾有空格** | 已编码 |
| 西南交大 2021-22 B 期中 | 全匹配 | 无 | `西南交通大学/21-22(1)线性代数B 期中试卷.pdf` | 扫描 2 页，已渲染 `_png/swjtu21-22_p1..2.png` 视觉读题 | 已编码 |
| 西南交大 2019-20(1) B 期中 | 全匹配 | 无 | `西南交通大学/19-20 线性代数B 期中试卷.pdf` | 扫描 3 页，已渲染 `_png/swjtu19-20_p1..3.png` 视觉读题 | 已编码 |
| 西南交大 2014-15 期中 | 全匹配（含 §3.2/3.3 向量组） | 部分(嵌卷) | `西南交通大学/14-15 线性代数 期中.docx` | docx 公式对象未抽出，第 7/9 题考点 UNK；**源文件分值自相矛盾**（证明题头 20 分 vs 逐题 13+5=18，全卷 98）；用前 Word 打开 | 已编码(2 题 UNK) |
| 北大 2016 线代 B（方博汉） | 第 4 题超范围 | 无 | `北京大学/方博汉线代B2016期中.pdf` | 6 题 100 分 110min；**Q4 特征值超范围剔除** | 已编码 |
| 北大 2017 线代 B（方博汉） | 全匹配 | 无 | `北京大学/方博汉线代B2017期中.pdf` | 6 题 100 分；向量组大题可作提高素材 | 已编码 |
| 北大 2018 秋 物院线代 | 第 5/6 题超范围 | 无 | `北京大学/方博汉线代B物院2018秋期中.pdf` | 6 题 100 分；**Q5 对偶基 / Q6 对偶映射超范围剔除** | 已编码 |

### 仅答案 / 小测（不编码，备查）

| 资料 | 本地文件 | 备注 |
| --- | --- | --- |
| 西南交大 17-18 A 期中答案 | `西南交通大学/17-18 线性代数A 期中答案.pdf` | 仅答案无卷 |
| 西南交大 18-19 A / B 期中答案 | `西南交通大学/18-19 线性代数A 期中答案.pdf`、`…B 期中答案.pdf` | 仅答案无卷 |
| 西南交大 14-15 / 15-16 第 1 次测试 | `西南交通大学/14-15 线性代数 第1次测试.pdf`、`15-16 …第1次测试.pdf` | 小测非期中，范围更窄，备查 |

### 本库自产产物（不在 `Downloads/` 的登记例外：脚本与中间件随卷存放）

| 产物 | 位置 | 说明 |
| --- | --- | --- |
| [[外校期中考点统计_2026-11-17]]（表 C） | `Exam/` | 12 卷 / 范围内 130 题 / 1008 分；四轴占 72.6%（期末口径 70.5%）；超范围 3 题、UNK 2 题单列 |
| `exam_items_midterm.json` | `Downloads/外校期中真题/` | 逐题编码（LA 码沿用表B；复合题取主考点） |
| `统计_外校期中.py` | 同上 | 表 C 生成器，重跑即刷新；含分值和校验 |
| `复核_24-25.py` / `复核_22-23.py` | 同上 | 整卷答案键 sympy 复核：**25/25、26/26 PASS**（2026-11-17）；公式以 `_png/swjtu2425*`、`_png/swjtu2223*` 视觉版为准 |
| `_extract_text.py` / `_text/`（22 个 txt） | 同上 | pymupdf 文本层 + docx XML 抽文本 |
| `_download_swjtu.py` | `…/西南交通大学/` | 19/19 下载成功（代理 7890） |
| `_png/`（6 张 150dpi） | 同上 | 扫描卷与缺公式页的视觉核对件 |

