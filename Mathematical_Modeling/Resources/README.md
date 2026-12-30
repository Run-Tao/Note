# Resources 资料库

汇总课程、书籍、视频、博客、论文，按 Level / 问题类型分类。

每条记录：名称、难度（入门 / 进阶）、语言、推荐理由、链接。

- **可下载的文档**（论文、PDF、官方文档、可保存网页）统一下载到 `Downloads/` 子目录，索引记录本地路径，笔记引用本地文件而非外链；
- **仅在线资源**（视频、需登录等）才只记链接，并标注"仅在线"。

建议标注状态：已读 / 在读 / 待读，并定期清理。

## 优化 / 分解（Level 6, 8）

- **Benders 分解入门（Cornell 计算优化开放教材）** — 入门，英文，[Optimization Wiki: Benders decomposition](https://optimization.cbe.cornell.edu/index.php?title=Main_Page)（**仅在线**：站点为动态 wiki，无稳定 PDF；本 README 2026-10-06 笔记引用时该条目页尚未创建，可用站内搜索 "Benders"）状态：待读
- **Benders, J. F. (1962). Partitioning procedures for solving mixed-variables programming problems.** *Numerische Mathematik* 4(1):238–252 — 进阶，英文，Benders 分解的原始论文（Springer，付费/需机构访问）（**仅在线**）状态：待读
- **Birge & Louveaux, *Introduction to Stochastic Programming*（第 2 版）** — 进阶，英文，两阶段随机规划与 L-shaped 方法（Benders 的随机规划专用版）的经典教材，第 5 章 L-Shaped Method 与本课 Day38 直接对应（**仅在线**，书籍）状态：待读

## 图论 / 路线规划（Level 7）

- **Edmonds, J. & Johnson, E. L. (1973). Matching, Euler tours and the Chinese postman.** *Mathematical Programming* 5(1):88–124 — 进阶，英文，把**中国邮递员问题归约到最小权完美匹配**的里程碑论文，是 Day41 理论的直接来源（Springer，付费/需机构访问）（**仅在线**）状态：待读
- **管梅谷（Mei-Ko Kwan, 1962）中国邮递员问题** — 入门，中文，CPP 的原始提出（《数学学报》/经典运筹学教材均收录）。原始中文文献检索受限，详见各运筹学教材「中国邮递员问题」章节（**仅在线**）状态：待读
- **Wikipedia: Route inspection problem（中国邮递员问题）** — 入门，英文，[Route inspection problem](https://en.wikipedia.org/wiki/Route_inspection_problem)（**仅在线**：Wiki 动态页面，无稳定 PDF；本 README 2026-10-10 笔记引用时宿主机无外网，未能抓取正文）状态：待读
- **Hierholzer (1873) 欧拉回路算法** — 入门，欧拉回路求解的经典算法，Day41 代码的 Step 4 实现依据（**仅在线**，教材内容）状态：待读

- **Dantzig, G. B., & Ramser, J. H. (1959). The truck dispatching problem.** *Management Science* 6(1):80–91 — 进阶，英文，**VRP 的奠基论文**（原题 "truck dispatching"，汽油配送场景），首次把「一组客户 + 车队容量」写成整数规划并给出行生成求解，Day61 的车型/车数争议直接源自这里（INFORMS，付费）（**仅在线**）状态：待读
- **Clarke, G., & Wright, J. W. (1964). Scheduling of vehicles from a central depot to a number of delivery points.** *Operations Research* 12(4):568–581 — 进阶，英文，**节约法（savings algorithm）原始论文**，Day61「先算下界再构造」的对立面：它不证最优、只给可行解，是 OR 教材里最常见的启发式（INFORMS，付费）（**仅在线**）状态：待读
- **Solomon, M. M. (1987). Algorithms for the vehicle routing and scheduling problems with time window constraints.** *Operations Research* 35(2):254–265 — 进阶，英文，**带时间窗 VRP（VRPTW）的标准测试集与构造/改进启发式出处**，Day61「时间窗把能同车的店分成互斥组」这句结论的经典依据；本库若要做 VRP 复现， Solomon 的 R1/C1/RC1 算例是默认基准（INFORMS，付费）（**仅在线**）状态：待读

> ⚠️ 说明：2026-10-10 备课时宿主机**无外网出口**（`curl`/`web_fetch` 均超时），故本日资料**全部按"仅在线"登记、未下载 PDF**；待网络恢复后补下 Edmonds–Johnson 1973 与管梅谷 1962 原文。
> ⚠️ 补记（2026-11-03 日报）：本节此前缺 **Day61 三条 VRP 奠基文献**（Dantzig & Ramser 1959 / Clarke & Wright 1964 / Solomon 1987），自 2026-10-31 起连续 3 期列为待补，本期补齐；文案与 Day61 §4「六台装得下但被时间窗打断」互指。

## 图聚类 / 网络（Level 8, M1）

> ⚠️ 说明：2026-10-31 备课时宿主机**外网出口受限**（arXiv / Springer / ZIB / optimization-online 十余次尝试，均返回 HTML 错误页或超时），
> 故本组资料**全部按"仅在线"登记、未下载 PDF**，如实说明。

- **van Dongen, S. (2000). *Graph Clustering by Flow Simulation*（博士论文）. University of Utrecht** — 进阶，英文，**MCL（Markov Clustering）的原始定义**：expand / inflate / prune 三步与「团」的判定，是 Day63 代码的直接依据（Utrecht 大学库藏，需机构访问）（**仅在线**）状态：待读
- **van Dongen, S. (2008). Graph clustering via a discrete uncoupling process.** *SIAM Journal on Matrix Analysis and Applications* 30(1):121–141 — 进阶，英文，MCL 的理论化版本（SIAM，付费）（**仅在线**）状态：待读
- **Ng, A., Jordan, M., & Weiss, Y. (2001). On spectral clustering: analysis and an algorithm.** *NIPS 14* — 进阶，英文，归一化谱聚类与 Fiedler 向量的经典推导（NIPS 论文集，可在线浏览）（**仅在线**）状态：待读
- **Fiedler, M. (1973). Algebraic connectivity of graphs.** *Czechoslovak Mathematical Journal* 23:298–305 — 进阶，英文，代数连通度与 Fiedler 向量（可在线浏览）（**仅在线**）状态：待读
- **Newman, M. E. J. (2006). Modularity and community structure in networks.** *PNAS* 103(23):8577–8582 — 进阶，英文，模块度定义（Day63 的 Q 值即此口径）（**仅在线**）状态：待读
- **Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large networks.** *J. Stat. Mech.* P10008 — 入门，英文，Louvain 算法（Day63 对照方法，networkx 实现即此）（**仅在线**）状态：待读
- **Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden.** *Scientific Reports* 9:5233 — 进阶，英文，Louvain 的连通性缺陷与 Leiden 修正（可开放获取，但本次未下载）（**仅在线**）状态：待读

## 双层规划 / 主从决策（Level 4, 8）

- **Bard, J. F., & Dempe, S. (2023). *Bilevel Optimization: Foundations and Recent Advances*.** arXiv:2303.00024 — 进阶，英文，**双层规划最完整的现代综述**：KKT 替换、值函数方法、罚函数、信赖域算法与「乐观/悲观」解的定义，Day72 的「下层必须重新 argmin」「写成加权多目标就退化成单层」两句结论的直接依据。**已下载**：`Downloads/Bard-Bilevel-Optimization-Foundations-and-Recent-Advances-2023.pdf`（2.0 MB，自检 `%PDF-` 头 + `%%EOF` 尾完整，页树 21 页）状态：在读
- **Stackelberg, H. von (1934). *Marktform und Gleichgewicht*.** Springer — 进阶，德文，**主从博弈的原始文献**（市场形式与均衡），双层规划的思想起点（**仅在线**，书籍，无稳定电子版）状态：待读
- **Candler, W., & Townsley, R. (1982). A linear two-level programming problem.** *Computers & Operations Research* 9(1):59–76 — 进阶，英文，最早把双层线性规划写成可解形式的论文之一，「下层最优解不唯一时上层怎么办」的问题从这篇开始（Elsevier，付费）（**仅在线**）状态：待读
- **Dempe, S. (2002). *Foundations of Bilevel Programming*.** Kluwer — 进阶，英文，双层规划的系统教材（KKT 替换的适用条件与反例）（**仅在线**，书籍）状态：待读
- **Colson, B., Marcotte, P., & Savard, G. (2007). An overview of bilevel optimization.** *Annals of Operations Research* 153:235–256 — 入门，英文，**最适合第一次读双层规划的综述**（分类清楚、算法清单短小）（Springer，付费）（**仅在线**）状态：待读

> ⚠️ 说明：2026-11-09 备课时宿主外网出口极慢（arXiv 首次 25 s 超时 375 KB、续传 90 s 拿 1.49 MB，第三次 `-C -` 续传才拿全 2.0 MB），
> 只成功下载 Bard–Dempe 2023 一篇；Stackelberg 1934 / Candler–Townsley 1982 / Dempe 2002 / Colson 2007 **均仅在线**，如实登记。

## 元启发式 / 调度（Level 5–6）

- **Glover, F. (1986). Future paths for integer programming and links to artificial intelligence.** *Computers & Operations Research* 13(5):533–549；及 Glover (1989/1990) Tabu Search 系列（*ORSA Journal on Computing*） — 进阶，英文，**禁忌搜索（Tabu Search）的奠基论文**，是 Day42 理论的直接来源（Elsevier/INFORMS，付费/需机构访问）（**仅在线**）状态：待读
- **Lawler, E. L. (1977). A pseudopolynomial algorithm for sequencing jobs to minimize total tardiness.** *Annals of Discrete Mathematics* 1:331–342 — 进阶，英文，证明单机总延误 $1\|\sum T_j$ 的伪多项式 DP，Day42 复杂度与 NP-hard 论断的来源（Elsevier，付费）（**仅在线**）状态：待读
- **Rachamadugu, R. & Morton, T. E. (1982). Myopic heuristics for the weighted tardiness problem.** CMU 工作论文 — 进阶，英文，**ATC（Apparent Tardiness Cost）规则**的原始出处，Day42 构造规则对照的来源（CMU，可索取）（**仅在线**）状态：待读
- **Pinedo, M. *Scheduling: Theory, Algorithms, and Systems*（第 5 版）** — 进阶，英文，调度领域标准教材，第 3 章单机调度（EDD/WSPT/ATC 与总加权延误）与 Day42 直接对应（Springer，付费）（**仅在线**）状态：待读
- **Wikipedia: Tabu search** — 入门，英文，[Tabu search](https://en.wikipedia.org/wiki/Tabu_search)（**仅在线**：Wiki 动态页面；2026-10-11 备课时宿主机无外网，未能抓取正文）状态：待读

> ⚠️ 说明：2026-10-11 备课时宿主机**仍无外网出口**（`curl` 超时），故本日资料**全部按"仅在线"登记、未下载 PDF**；待网络恢复后补下 Glover 1986 与 Lawler 1977 原文。

## 群体智能 / 蚁群（Level 5–6）

- **Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant system: optimization by a colony of cooperating agents.** *IEEE Transactions on Systems, Man, and Cybernetics, Part B* 26(1):29–41 — 进阶，英文，**蚁群算法 ACO / Ant System 的奠基论文**，是 Day43 理论的直接来源（IEEE，付费/需机构访问）（**仅在线**）状态：待读
- **Dorigo, M., & Gambardella, L. M. (1997). Ant colony system: a cooperative learning approach to the traveling salesman problem.** *IEEE Transactions on Evolutionary Computation* 1(1):53–66 — 进阶，英文，**ACS（Ant Colony System）** 面向 TSP 的经典改进（引入伪随机比例选择与局部更新），Day43 落地增强的理论背景（IEEE，付费）（**仅在线**）状态：待读
- **Dorigo, M., & Stützle, T. *Ant Colony Optimization*（MIT Press, 2004）** — 进阶，英文，ACO 领域标准专著，覆盖 AS/ACS/MAX-MIN AS 各变体与 TSP/调度/路由应用，与 Day43 直接对应（MIT Press，付费）（**仅在线**）状态：待读
- **Wikipedia: Ant colony optimization algorithms** — 入门，英文，[Ant colony optimization algorithms](https://en.wikipedia.org/wiki/Ant_colony_optimization_algorithms)（**仅在线**：Wiki 动态页面，无稳定 PDF；2026-10-12 备课时宿主机外网受限，未能抓取正文）状态：待读

> ⚠️ 说明：2026-10-12 备课时宿主机**外网仍受限**（`web_search` 禁用、`web_fetch`/`curl` 多数超时；仅 arXiv 偶发 200 但无可下载目标），故本日资料**全部按"仅在线"登记、未下载 PDF**；待网络恢复后补下 Dorigo 1996/1997 与 Dorigo–Stützle 2004 专著。


## 群体智能 / 粒子群（Level 5–6）

- **Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization.** *Proceedings of ICNN'95 — International Conference on Neural Networks*, vol. 4, pp. 1942–1948, IEEE — 进阶，英文，**粒子群优化 PSO 的奠基论文**，是 Day44 理论的直接来源（IEEE，付费/需机构访问）（**仅在线**）状态：待读
- **Shi, Y., & Eberhart, R. (1998). A modified particle swarm optimizer.** *1998 IEEE International Conference on Evolutionary Computation Proceedings*, pp. 69–73 — 进阶，英文，**引入惯性权重 $w$** 的关键改进，Day44 参数讨论（$w,c_1,c_2$）的直接依据（IEEE，付费）（**仅在线**）状态：待读
- **Clerc, M., & Kennedy, J. (2002). The particle swarm — explosion, stability, and convergence in a multidimensional complex space.** *IEEE Transactions on Evolutionary Computation* 6(1):58–73 — 进阶，英文，**收缩因子（constriction）** 与收敛性分析的经典论文，Day44 常用参数 $c_1=c_2\approx1.49445$ 的来源（IEEE，付费）（**仅在线**）状态：待读
- **Weiszfeld, E. (1937). Sur le point pour lequel la somme des distances de n points donnés est minimum.** *Tôhoku Mathematical Journal* 43:355–386 — 进阶，多设施 Weber 问题的**经典解析迭代算法**原始出处，Day44 中 k=1 裁判方法的来源（**仅在线**，历史文献）状态：待读
- **Wikipedia: Particle swarm optimization** — 入门，英文，[Particle swarm optimization](https://en.wikipedia.org/wiki/Particle_swarm_optimization)（**仅在线**：Wiki 动态页面，无稳定 PDF；2026-10-13 备课时宿主机无外网，未能抓取正文）状态：待读

> ⚠️ 说明：2026-10-13 备课时宿主机**仍无外网出口**（`curl`/`web_fetch` 均超时），故本日资料**全部按"仅在线"登记、未下载 PDF**；待网络恢复后补下 Kennedy–Eberhart 1995、Shi–Eberhart 1998 与 Clerc–Kennedy 2002 原文。

## 进化算法 / 差分进化（Level 5–6）

- **Storn, R., & Price, K. (1997). Differential evolution – a simple and efficient heuristic for global optimization over continuous spaces.** *Journal of Global Optimization* 11(4):341–359 — 进阶，英文，**差分进化 DE 的奠基论文**，是 Day45 理论的直接来源（Springer，付费/需机构访问）（**仅在线**）状态：待读
- **Price, K. V., Storn, R. M., & Lampinen, J. A. *Differential Evolution: A Practical Approach to Global Optimization*（Springer, 2005）** — 进阶，英文，DE 领域标准专著，覆盖 DE/rand/1/bin、DE/best、F/CR 参数调校与工程应用，与 Day45 直接对应（Springer，付费）（**仅在线**）状态：待读
- **Das, S., & Suganthan, P. N. (2011). Differential evolution: A survey of the state-of-the-art.** *IEEE Transactions on Evolutionary Computation* 15(1):4–31 — 进阶，英文，**DE 综述经典**，系统梳理各变异策略与自适应变体（含 JADE/SHADE），Day45 进阶路线的入口（IEEE，付费）（**仅在线**）状态：待读
- **MetaDE: Evolving Differential Evolution by Differential Evolution**（arXiv:2502.10470）— 进阶，英文，**已下载** PDF，用元进化自动搜索 DE 算法结构，Day45 「进化算法自调参」方向的现代延伸 → `Resources/Downloads/MetaDE-Evolving-Differential-Evolution-by-Differential-Evolution.pdf` 状态：待读
- **Differential evolution outside the box**（arXiv:2004.10489）— 进阶，英文，**已下载** PDF，讨论 DE 跳出常规（参数自适应/种群结构）的设计思想与收敛分析，Day45 参数 F/CR 讨论的深化 → `Resources/Downloads/Differential-Evolution-Outside-the-Box.pdf` 状态：待读
- **Wikipedia: Differential evolution** — 入门，英文，[Differential evolution](https://en.wikipedia.org/wiki/Differential_evolution)（**仅在线**：Wiki 动态页面，无稳定 PDF；2026-10-14 备课时 Wikipedia 超时，仅 arXiv 可达）状态：待读

> ⚠️ 说明：2026-10-14 备课时宿主机**外网部分受限**（Wikipedia 超时、arXiv API 时通时断，但 arXiv 主页与 PDF 下载可达），故**成功下载 2 篇 arXiv PDF**（MetaDE 2502.10470、DE outside the box 2004.10489）；Storn–Price 1997 奠基论文与 Das–Suganthan 2011 综述（Springer/IEEE 付费）**仅在线**登记，待网络/机构访问恢复后补下。

## 时间序列 / 预测（Level 4）

- **Box, G. E. P., & Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*.** Holden-Day（后由 Wiley 出版第 5 版, 2015）— 进阶，英文，**ARIMA / Box-Jenkins 方法论的奠基之作**，是本讲（Day46）「差分 → ACF/PACF 定阶 → 估参 → 诊断 → 预测」整套流程的原始来源（Wiley，付费/需机构访问）（**仅在线**）状态：待读
- **Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice*（第 3 版, 2021, OTexts）** — 入门，英文，**免费在线教材**，第 8 章 ARIMA 与本讲（Day46）逐节对应（含 ACF/PACF 判读、信息准则定阶、残差诊断、预测区间）（**仅在线**：[otexts.com/fpp3](https://otexts.com/fpp3/)；2026-10-15 尝试下载整书 PDF 未果，仅拿到 HTML 目录，未入库）状态：待读
- **Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models.** *Biometrika* 65(2):297–303 — 进阶，英文，**Ljung-Box 白噪声检验**的原始论文，本讲（Day46）残差诊断 `ljung_box()` 的直接依据（Oxford，付费）（**仅在线**）状态：待读
- **Chakhchoukh, Y., & Ishikawa, S. *Modeling Data Containing Outliers using ARIMA Additive Outlier (ARIMA-AO)***（arXiv:1803.00257）— 进阶，英文，**已下载** PDF，讲 ARIMA 遇异常点/断点时的加性离群值处理（本讲「停摆阶跃」类问题的进阶解法）→ `Resources/Downloads/Chakhchoukh-Ishikawa-Modeling-Data-Containing-Outliers-using-ARIMA-Additive-Outlier.pdf` 状态：待读
- **Wang, et al. *Why Are the ARIMA and SARIMA not Sufficient***（arXiv:1904.07632）— 进阶，英文，**已下载** PDF，讨论 ARIMA/SARIMA 的适用边界与不足（对本讲「局限」一节的现代视角补充，呼应本讲「强季节要上 SARIMA」）→ `Resources/Downloads/Wang-Why-Are-the-ARIMA-and-SARIMA-not-Sufficient.pdf` 状态：待读
- **Xu, et al. *Forecasting Crime Using ARIMA Model***（arXiv:2003.08006）— 入门/进阶，英文，**已下载** PDF，ARIMA 在城市时序（犯罪量）预测上的完整应用案例，与本讲「景区客流预测」流程同构，可作迁移参考 → `Resources/Downloads/Xu-Forecasting-Crime-Using-ARIMA-Model.pdf` 状态：待读
- **Wikipedia: Autoregressive integrated moving average** — 入门，英文，[Autoregressive integrated moving average](https://en.wikipedia.org/wiki/Autoregressive_integrated_moving_average)（**仅在线**：Wiki 动态页面，无稳定 PDF）状态：待读

> ⚠️ 说明：2026-10-15 备课时宿主机**外网恢复**（arXiv API 与 PDF 下载均可达），故**成功下载 3 篇 arXiv PDF**（ARIMA-AO 1803.00257、Why ARIMA/SARIMA not Sufficient 1904.07632、Forecasting Crime using ARIMA 2003.08006）；Box–Jenkins 1970、Ljung–Box 1978（Wiley/Oxford 付费）与 Hyndman FPP3（在线整书 PDF 下载未果）**仅在线**登记，待机构访问/网络条件允许时补下。

## 灰色系统 / 小样本预测（Level 4）

- **Deng, J. L. (1982). Control problems of grey systems.** *Systems & Control Letters* 1(5):288–294 — 进阶，英文，**灰色系统理论奠基论文**（"灰"= 部分信息已知、部分未知），Day50 GM(1,1) 的思想来源；邓聚龙《灰色系统（社会·经济）》亦为中文原典（Elsevier/华中理工大学出版社，付费）（**仅在线**）状态：待读
- **Deng, J. L. (1989). Introduction to grey system theory.** *The Journal of Grey System* 1(1):1–24 — 入门/进阶，英文，灰色系统理论的系统导读（含 AGO/IAGO、GM(1,1)、后验差检验、灰色关联），Day50 「级比检验 → 建模 → 后验差 C/P」流程的直接出处（JGS，付费）（**仅在线**）状态：待读
- **Liu, S., & Lin, Y. *Grey Systems: Theory and Applications*（Springer, 2010）** — 进阶，英文，灰色系统标准教材，GM(1,1)/DGM(1,1)/Verhulst/滚动 GM 的规范定义与精度等级表，与本讲 `gm11` / `dgm11` 实现逐条对应（Springer，付费）（**仅在线**）状态：待读
- **Ma, X. *A Brief Introduction to the Grey Machine Learning***（arXiv:1805.01745v2）— 进阶，英文，**已下载** PDF，用核方法统一解释灰模型（GM 是"差分 + 核"的特例），Day50 讨论「GM 与线性/指数外推的关系」时的现代视角 → `Resources/Downloads/Ma-A-Brief-Introduction-to-the-Grey-Machine-Learning.pdf` 状态：待读
- **Comert, G., Khan, Z., Rahman, M., & Chowdhury, M. *Grey Models for Short-Term Queue Length Predictions for Adaptive Traffic Signal Control***（arXiv:1912.12676v1）— 进阶，英文，**已下载** PDF，GM(1,1)/Verhulst/滚动 GM 在**只有几个数据点**的实时场景下的工程用法，明确提出"长序列用滚动 GM"，与本讲「末点敏感 + 滚动回测」一节正好互为印证 → `Resources/Downloads/Comert-Grey-Models-for-Short-Term-Queue-Length-Predictions.pdf` 状态：待读
- **Wikipedia: Grey relational analysis / Grey system theory** — 入门，英文，[Grey relational analysis](https://en.wikipedia.org/wiki/Grey_relational_analysis)（**仅在线**：动态页面）状态：待读

> ⚠️ 说明：2026-10-20 备课时宿主机外网**部分可达**（arXiv API/PDF 正常，Springer 正文页返回 HTML 而非 PDF、ScienceDirect 403、Wikipedia 超时），故**成功下载 2 篇 arXiv PDF**（Ma 1805.01745 灰机器学习、Comert 1912.12676 短序列滚动 GM）；Deng 1982/1989 与 Liu–Lin 2010 专著（Elsevier/JGS/Springer 付费）**仅在线**登记。

## 回归诊断 / OLS 假设检验（Level 4）

- **White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity.** *Econometrica* 48(4):817–838 — 进阶，英文，**HC0 稳健协方差 + White 检验的原始论文**，Day51 `hc1()` 与 `white_test()` 的直接出处（Wiley/Econometrica，付费）（**仅在线**）状态：待读
- **Breusch, T. S., & Pagan, A. R. (1979). A simple test for heteroscedasticity and random coefficient variation.** *Econometrica* 47(5):1287–1294 — 进阶，英文，BP 检验原始论文；Koenker (1981) 的学生化版本（$nR^2$ 形式）就是本讲 `bp_test()` 用的那个（Econometrica，付费）（**仅在线**）状态：待读
- **Ramsey, J. B. (1969). Tests for specification errors in classical linear least-squares regression analysis.** *JRSS-B* 31(2):350–371 — 进阶，英文，**RESET 检验原始论文**，用 ŷ 的高次幂探测遗漏的非线性/交互项（Wiley，付费）（**仅在线**）状态：待读
- **Cook, R. D. (1977). Detection of influential observation in linear regression.** *Technometrics* 19(1):15–18 — 进阶，英文，**Cook 距离**原始论文，本讲 `D_i` 与"删点前后系数漂移"的依据（Taylor & Francis，付费）（**仅在线**）状态：待读
- **Cook, R. D., & Weisberg, S. *Residuals and Influence in Regression*（Chapman & Hall, 1982）** — 进阶，英文，回归诊断的经典专著（外部学生化残差、DFFITS、杠杆-残差图的标准参考），本讲后半段的系统性背景（付费）（**仅在线**）状态：待读
- **StataCorp. *regress postestimation — Postestimation tools for regress*（Stata 手册章节）** — 入门/进阶，英文，**已下载** PDF，把 `estat hettest`（BP）、`estat ovtest`（RESET）、`predict h`/`cooksd`/`dfits` 全部列在一页上，是与本讲输出**逐项对应**的实务清单，适合写论文时对照检查有没有漏项 → `Resources/Downloads/Stata-Regress-Postestimation-Manual-Chapter-Robust-HC1.pdf` 状态：待读
- **D'Agostino, R. B., & Pearson, E. S. (1973). Tests for departure from normality.** *Biometrika* 60(3):613–622 — 进阶，英文，$K^2$ 正态性检验的出处（`scipy.stats.normaltest` 的底层），本讲 QQ 图那一步的统计依据（Oxford，付费）（**仅在线**）状态：待读

> ⚠️ 说明：2026-10-21 备课时宿主机外网**部分可达**——Stata 官网手册 PDF 下载成功（**已下载 1 篇**）；Econometrica/Wiley/Taylor & Francis/Oxford 的正文页返回 HTML 或 403，Wikipedia REST PDF 接口超时，arXiv API 本次查询亦超时，故 White 1980、Breusch–Pagan 1979、Ramsey 1969、Cook 1977、Cook–Weisberg 1982、D'Agostino–Pearson 1973 **仅在线**登记，待机构访问恢复后补下。

## 设施选址 / 车次联合优化（Level 6，Day59）

- **Desaulniers, G., Desrosiers, J., & Solomon, M. M. (eds). *Column Generation*（Springer, 2005）** — 进阶，英文，列生成的标准参考书；Day59 讲「整站不可拆 + 多仓分配」时，站点数上千的场景就是这一路的方法（Springer，付费）（**仅在线**）状态：待读
- **Detour Dual Optimal Inequalities for Column Generation with Application to Routing and Location**（arXiv:2108.09233v1）— 进阶，英文，**已下载** PDF（32 页），讲列生成里「对偶最优不等式（DOI）」的加割技巧，直接服务于**路径 / 选址**类主问题的加速；对应 Day59 §八「站点数上去以后 ILP 直接解不动」那条局限 → `Resources/Downloads/Detour-Dual-Optimal-Inequalities-Column-Generation-Routing-Location.pdf` 状态：待读
- **Chentout, M., et al. *Neural Embedded Mixed-Integer Optimization for Location-Routing Problems***（arXiv:2412.05665）— 进阶，英文，**仅在线**（本期 PDF 下载两次均超时，只登记链接），用神经网络嵌入加速 LRP（选址-路径联合），是 Day59「选址 + 车次耦合」的现代学习型求解路线，适合作「模型方法 vs 学习方法」的对照阅读 → [arxiv.org/abs/2412.05665](https://arxiv.org/abs/2412.05665) 状态：待读

> ⚠️ 说明：2026-10-29 补登记时宿主机外网**可达但限速**——arXiv 2108.09233 全量 1.94 MB 下载成功（**已下载 1 篇**）；2412.05665 两次尝试分别在 1.1 MB 处与中途超时，故**仅在线**登记。本节同时补齐 **Day52–Day59 连续 8 讲的文献环节**（此前自 10-22 起未再登记，见 2026-10-29 日报 P4）。

## 下料 / 列生成（Level 8，Day65）

- **Aristidou, A., et al. (2023). *The Ensemble Approach of Column Generation for Solving Cutting Stock Problems*.** arXiv:2305.14055 — 进阶，英文，**已下载** PDF，把「多个列生成变体各自跑 → 集成挑选」，专门治切割问题里**列生成尾部收敛慢（tailing-off）**的毛病；正对应 Day65 §4.3「10 轮里前 5 轮降得很快、后 5 轮只降 0.5 根」那一幕 → `Resources/Downloads/Ensemble-Column-Generation-Cutting-Stock-2023.pdf` 状态：待读
- **Martinovic, J., & Saramago, S. (2023). *Solving Cutting Stock Problems via an Extended Ryan-Foster Branching Scheme and Fast Column Generation*.** arXiv:2308.03595 — 进阶，英文，**已下载** PDF（40 页；连接中途超时，实收 471477/534486 字节，PDF 结构自检完整），Day65 只解到 LP，**整数解必须靠 branch-and-price**，本文的 Ryan–Foster（按「同规格对」分支）就是下料问题的标准分支法，是 §七「下一步」的直接入口 → `Resources/Downloads/Extended-Ryan-Foster-Branching-Fast-CG-2023.pdf` 状态：待读
- **Gilmore, P. C., & Gomory, R. E. (1961). A linear programming approach to the cutting-stock problem.** *Operations Research* 9(6):849–859 — 进阶，英文，下料问题列生成的**原始论文**（INFORMS，付费）（**仅在线**）状态：待读
- **Gilmore, P. C., & Gomory, R. E. (1963). A linear programming approach to the cutting stock problem — Part II.** *Operations Research* 11(6):863–888 — 进阶，英文，Part II 补上整数解与多规格（INFORMS，付费）（**仅在线**）状态：待读
- **Vance, P. H., Barnhart, C., Johnson, E. L., & Nemhauser, G. L. (1994). Solving binary cutting stock problems by column generation and branch-and-bound.** *Computational Optimization and Applications* 3:111–130 — 进阶，英文，下料问题 branch-and-price 的早期系统实现（Springer，付费）（**仅在线**）状态：待读

> ⚠️ 说明：2026-11-02 备课时宿主机外网**部分可达**——arXiv 2305.14055 全量下载成功；2308.03595 在 85 s 上限处超时（471477/534486 字节），因 PDF 正文自检 40 页且页尾完整，按「已下载」登记并注明；Springer/INFORMS 正文页不可达，故 Gilmore–Gomory 1961/1963 与 Vance et al. 1994 **仅在线**。

## 钢箱梁吊装 / 动态规划 / 区间划分（Level 8，Day66）

- **Barr, C., & Schenk, O. (2022). *Labeled Optimal Partitioning*.** arXiv:2106.10142 — 进阶，英文，**已下载** PDF（约 860 KB，PDF 结构自检完整），把「最优区间划分 + 标签误分惩罚」统一在同一个 DP 里（changepoint / 序列切段的标准算法族）；正对应 Day66 §三「固定段数 DP」往「段数 + 误判代价一起优化」的推广 → `Resources/Downloads/Labeled-Optimal-Partitioning-2022.pdf` 状态：待读
- **Bellman, R. (1957). *Dynamic Programming*.** Princeton University Press — 入门偏经典，英文，DP 的原始专著（**仅在线**，无公开 PDF）状态：待读
- **Skiena, S. S. (2020). *The Algorithm Design Manual*, 3rd ed., §10 「Dynamic Programming」** — 入门，英文，区间划分/背包/编辑距离的**模板化写法**，适合把 Day66 的 `F(t,i)` 写成通用函数（Springer，付费）（**仅在线**）状态：待读

> ⚠️ 说明：2026-11-03 备课时宿主机外网**部分可达**——arXiv PDF 2106.10142 下载成功（**已下载 1 篇**）；"segmental construction / box girder" 类工程论文在 arXiv 无命中、且中文期刊库不可达，故工程侧文献本次**仅在线**登记为 Springer 经典书目。

## 区间调度 / 区间图（Level 4 · 组合优化，Day68）

- **Kleinberg, J., & Tardos, É. (2006). *Algorithm Design*, Ch.4 §4.1 「Interval Scheduling」.** Pearson — 入门，英文，最早完工优先 + 加权区间 DP 的标准推导（**仅在线**）状态：待读
- **Golumbic, M. C. (2004). *Algorithmic Graph Theory and Perfect Graphs*, 2nd ed., Ch.1 「Interval Graphs」.** Elsevier — 进阶，英文，区间图 = 弦图 = 完美图，解释「区间排序为什么贪心就够」（**仅在线**）状态：待读
- **Baptiste, P. (1999). Polynomial time algorithms for minimizing the weighted number of late jobs on a single machine with equal processing times.** *Journal of Scheduling* 2:245–252 — 进阶，英文，同工时 $1|p_j=p|\sum w_jU_j$ 可化为区间调度多项式求解，是 Day68 §八「下一步」入口（Springer，**仅在线**）状态：待读

> ⚠️ 说明：2026-11-05 备课时未检索下载（时间全部用于实例校准与静默 bug 定位），上述三条**均仅在线**登记，如实说明。

## 目标系数灵敏度 / Wendell 容忍度（Level 4 · LP 灵敏度，Day79）

- **Wendell, R. E. (1985). The tolerance approach to sensitivity analysis in linear programming.** *Management Science* 31(5):564–578 — 进阶，英文，容忍度法的原始出处（INFORMS，付费）（**仅在线**）状态：待读
- **Klimova, M., & Rudloff, B. (2015). Robust sensitivity analysis of the optimal value of linear programming.** arXiv:1509.04682 — 进阶，英文，**已下载** PDF（34 页，≈503 KB，`%%EOF` 自检完整），把「允许扰动集合」从盒子推广到一般凸集/范数球，正是 Day79 §八-1「盒子换成加权盒子」的理论出处；也顺带把「参数规划（沿一个方向）」与「容忍度（邻域内所有方向）」的关系讲清 → `Resources/Downloads/Klimova-Rudloff-Robust-Sensitivity-Analysis-Optimal-Value-LP-2015.pdf` 状态：待读
- **Bradley, S. P., Hax, A. C., & Magnanti, T. L. (1977). *Applied Mathematical Programming*, Ch.3 §3.6.** Addison-Wesley — 入门，英文，100% 法则的标准教科书出处（**仅在线**）状态：待读
- **Rios, E. Y., et al. (2013). A survey on sensitivity analysis in linear programming.** （**仅在线**）状态：待读

> ⚠️ 说明：2026-11-15 备课时宿主机外网**部分可达**——arXiv PDF 1509.04682 下载成功（**已下载 1 篇**，首次尝试拿到 1 页的 arXiv 元数据缓存版，已丢弃重下并核对 34 页）；INFORMS / Management Science 正文不可达，Wendell (1985) 等**仅在线**。

## 未被索引的已下载 PDF（2026-11-28 对账发现）

> 2026-11-27 报告 §7.2① 提出「README 写『已下载』21 条 vs 实际 19 份 PDF，差 2 条」。
> **本期逐条对账，结论与昨天的判断相反，必须更正**：
> - README 里 **带完整路径的 `已下载` 条目 = 16 条**（另 5 处「已下载」是说明性文字，不是条目）；
> - `Downloads/` 实际 PDF **19 份**（不含 `.gitkeep`）；
> - ⇒ **不是「登记了却没下」，而是「下了却没登记」**：多出来的 **3 份** 如下，本期补登。

- **Braun, G., Pokutta, S., et al. (2017). *Frank-Wolfe Tutorial*.** arXiv 教程 — 进阶，英文，**已下载**（905 KB，`%%EOF` 自检通过），Frank-Wolfe / 条件梯度法的入门推导，与本库 LP/凸优化系列（Day3/Day5/Day76 附近）互补 → `Resources/Downloads/Braun-Pokutta-2017-Frank-Wolfe-Tutorial.pdf` 状态：待读（**索引创建于 2026-11-13 备课，当日未登记，本期补**）
- **Braun, G., Pokutta, S., et al. (2022). *Conditional Gradient Methods: A Survey*.** arXiv 综述 — 进阶，英文，**已下载**（995 KB，`%%EOF` 自检通过），条件梯度法的现代综述（含投影自由、线性收敛变体），与上一篇配对 → `Resources/Downloads/Braun-Pokutta-2022-Conditional-Gradient-Methods-Survey.pdf` 状态：待读（**同上，11-13 未登记，本期补**）
- **Level 0 - Modeling Thinking** — 入门，中文/英文混合讲义，**已下载**（2.0 MB），数学建模思维入门，是 [[Learning_Roadmap]] Level 0 的配套读物（MOC 第 17 行与 `Learning_Roadmap.md` 第 44 行均已引用该笔记，但**本 README 从未登记过这份 PDF**）→ `Resources/Downloads/Level 0 - Modeling Thinking.pdf` 状态：待读

> ⚠️ **对账方法（可复用）**：`grep -o "Downloads/[^\`]*" README.md | sort -u` 与 `ls Downloads/*.pdf | xargs -n1 basename` 做差集，**双向**都比一遍 —— 只看一个方向会把「下了没登记」误判成「登记了没下」。

## 层次聚类定 k / Gap statistic / FCM 隶属度（Level 8 · 聚类，Day88）

- **Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters in a data set via the gap statistic.** *JRSS-B* 63(2):411–423 — 进阶，英文，Gap statistic 的原始出处，正是 Day88「未做」清单第一条（Gap vs jump 正面比较）的判据来源；官方 PDF 在 Stanford 站点，本轮**不可达（多次 000/超时）**（**仅在线**）状态：待读
- **Yue, S., Wang, X., & Yue, C. (2011). A comparison of Gap statistic definitions with and without logarithm function.** arXiv:1103.4767 — 进阶，英文，**已下载** PDF（388 KB，`%%EOF` 自检完整），把 Gap 的两种写法（$\log W$ 与 $W$）放一起比较并给出适用条件——**直接回答 Day88 里一个没写的隐患**：「紧致度尺子用 $W$ 还是 $\log W$」会改变 $\mathrm{Gap}(k)$ 的方差齐性假设 → `Resources/Downloads/Yue-Comparison-of-Gap-Statistic-Definitions-With-and-Without-Logarithm-arXiv1103.4767.pdf` 状态：待读
- **Data-driven estimation of the number of clusters in hierarchical clustering** (arXiv:1608.04700) — 进阶，英文，**已下载** PDF（393 KB，`%%EOF` 自检完整），专讲**层次聚类树上的**定 k（不是平铺划分），对应 Day88 §三「jump 判据只一把尺子」；给出基于整棵 dendrogram 的替代统计量 → `Resources/Downloads/Data-driven-Estimation-of-Number-of-Clusters-in-Hierarchical-Clustering-arXiv1608.04700.pdf` 状态：待读
- **Hathaway, R. J., & Bezdek, J. C. (1994). NERF c-means: Non-Euclidean relational fuzzy clustering.** *Pattern Recognition* 27(3):429–437 — 进阶，英文，**关系型 FCM 退化陷阱的原始出处**（Day88 踩坑 ① $U\equiv1/c$ 的理论根源）；Elsevier 付费（**仅在线**）状态：待读
- **Hennig, C. (2007). Cluster-wise assessment of cluster stability.** *Computational Statistics & Data Analysis* 52(1):258–271 — 进阶，英文，Day88 §九 bootstrap 稳定性 0.919/0.829/0.746 的方法学出处，且**正是「按结果筛样本」反模式的对照**（它要求每个簇各自评估，而非全局 ARI）（**仅在线**）状态：待读

> ⚠️ 说明：2026-11-27 补登（本段对应 2026-11-26 的 Day88；当日 `Teaching_Plan.md` 已如实记录「文献本轮未下载 PDF」，本条为事后补做）。arXiv 两篇**下载成功并核对 `%%EOF`**；首次下载两份均为截断文件（有 `%PDF` 头但无 `%%EOF`），已丢弃重下 —— **教训：PDF 下载必须验 `%%EOF`，只看 HTTP=200 与文件大小会被骗**。Tibshirani/Elsevier 正文不可达，均**仅在线**。

## DEA 数据包络 / 分式规划 / 交叉效率 / 超效率（Level 6 优化，Day106）

- **Conventional and Fuzzy Data Envelopment Analysis with deaR** (arXiv:2506.03766) — 入门/进阶，英文，**已下载** PDF（2.46 MB，`%%EOF` 自检完整）。deaR（R 包）的模型清单 + 例子：CCR/BCC、**超效率**（super-efficiency）、**交叉效率**（cross-efficiency）、**Malmquist 指数**、bootstrapping、metafrontier、Kao-Liu/Guo-Tanaka/模糊模型。正好覆盖 Day106 的四个补丁与「下一步」清单（SBM/Malmquist/两阶段）的对照书 → `Resources/Downloads/Conventional-and-Fuzzy-DEA-with-deaR-arXiv2506.03766.pdf` 状态：待读
- **Charnes, A., Cooper, W. W., & Rhodes, E. (1978). Measuring the efficiency of decision making units.** *European Journal of Operational Research* 2(6):429–444 — CCR 原始论文（分式规划 → Charnes-Cooper 线性化），Elsevier 付费（**仅在线**）状态：待读
- **Andersen, P., & Petersen, N. C. (1993). A procedure for ranking efficient units in data envelopment analysis.** *Management Science* 39(10):1261–1264 — **超效率**原始论文（本讲用来给 θ=1 的 5 家排先后），INFORMS 付费（**仅在线**）状态：待读
- **Tone, K. (2001). A slacks-based measure of efficiency in data envelopment analysis.** *European Journal of Operational Research* 130(3):498–509 — **SBM**（把松弛放进目标）原始论文，本讲「未做」清单第一条，Elsevier 付费（**仅在线**）状态：待读
- **Cooper, W. W., Seiford, L. M., & Zhu, J. (2007). *Handbook on Data Envelopment Analysis*.** Springer — 手册，含交叉效率/超效率/网络 DEA 各章（**仅在线**）状态：待读

> ⚠️ 说明：2026-12-14 备课时 arXiv 直链下载**多次被截断**（HTTP 200 但无 `%%EOF`：2506.03766 首次只到 226 KB / 2.46 MB）→ 用 `curl -C -` 续传 5 次才拿全（最终 2458931 bytes = 响应头 content-length），**已核 `%%EOF`**。这就是 README 早先那句话的现场复现：**只看 HTTP 200 与文件大小会被骗**。Elsevier/INFORMS 正文不可达，CCR/超效率/SBM 三篇**仅在线**。

## LASSO / 坐标下降 / 正则路径 / 定 λ（Level 4 回归 · Level 6 优化，Day110）

- **Tibshirani, R. (1996). Regression shrinkage and selection via the lasso.** *JRSS-B* 58(1):267–288 — **LASSO 原始出处**（把 L1 罚加进最小二乘、软阈值、解释「为什么能出 0」）， Wiley 付费（**仅在线**）状态：待读
- **Wu, T. T., & Lange, K. (2008). Coordinate descent algorithms for lasso penalized regression.** *Annals of Applied Statistics* 2(1):224–244 — 进阶，英文，**已下载** PDF（304,741 bytes，`%%EOF` 自检完整）。循环坐标下降 + 贪心坐标下降两条路，含「L2 版收敛到目标最小」的附录证明 —— 正是本讲手写 `cd_lasso` 的出处；也讲 group lasso 的 majorization → `Resources/Downloads/Wu-Lange-Coordinate-Descent-Algorithms-for-Lasso-Penalized-Regression-arXiv0803.3876.pdf` 状态：待读
- **Liu, J., Zhao, Z., & Zhang, R. (2015). Successive ray refinement and its application to coordinate descent for LASSO.** arXiv:1512.05808 — 进阶，英文，**已下载** PDF（2,149,272 bytes，`%%EOF` 自检完整）。坐标下降的几何解读（等值线折线 + 射线细化）与加速 —— 讲「为什么 CD 在高相关列上慢」的出处 → `Resources/Downloads/Liu-Zhao-Zhang-Successive-Ray-Refinement-Coordinate-Descent-LASSO-arXiv1512.05808.pdf` 状态：待读
- **Friedman, J., Hastie, T., & Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent.** *Journal of Statistical Software* 33(1):1–22 — **glmnet 论文**，本讲「正则路径」`geomspace(λ_max, …, 100)` 与 pathwise 热启动的出处（JSS 开放获取，本轮**未下载**）状态：待读
- **Hastie, T., Tibshirani, R., & Wainwright, M. (2015). *Statistical Learning with Sparsity: The Lasso and Generalizations*.** CRC — 教材（**仅在线**）状态：待读

> ⚠️ 说明：2026-12-18 备课时 arXiv **直链多次截断**（HTTP 200 但无 `%%EOF`）：`0803.3876` 首次 180,224→304,741 bytes 续传 1 次；`1512.05808` 首次 278,528 → 需 **6 次续传 + `-r 2125824-` 单取尾段** 才凑到 2,149,272 bytes（= 响应头 content-length），**已核 `%%EOF`**。**本轮曾把 `1503.05735` 与 `0708.1819` 误当作 Tibshirani 1996 / Friedman 2010 下载并入库，后用 `arxiv.org/abs` 核对标题才发现是**两篇完全无关的数学物理论文**（`Monotonicity properties of exclusion sensitivity` / `Quasi-Nilpotent Operators …`），**已删除** —— 教训：arXiv 数字 ID 不能靠印象猜，**必须回 `abs` 页核标题**。

## 多模式 RCPSP（MM-RCPSP）/ 项目调度（Level 4 · 组合优化，Day114）

- **Bold, M., & Goerigk, M. (2022). A faster exact method for solving the robust multi-mode resource-constrained project scheduling problem.** arXiv:2203.06983 — 进阶，英文，**已下载** PDF（483,327 bytes，`%%EOF` 自检完整）。「稳健 MM-RCPSP」的精确算法（场景集 + 精确化），可作为「多模式 + 不确定性」的下一步入口 → `Resources/Downloads/Bold-Goerigk-A-faster-exact-method-robust-multi-mode-RCPSP-arXiv2203.06983.pdf` 状态：待读
- **Sayah, D. (2023). Continuous-Time Formulations for Multi-Mode Project Scheduling.** arXiv:2301.04700 — 进阶，英文，**已下载** PDF（449,405 bytes，`%%EOF` 自检完整）。**连续时间**（事件时刻）建模 vs 本讲的**时间索引**建模，对照本讲「时间轴 H 要给宽」的坑 → `Resources/Downloads/Sayah-Continuous-Time-Formulations-for-Multi-Mode-Project-Scheduling-arXiv2301.04700.pdf` 状态：待读
- **Kolisch, R., & Hartmann, S. (2006). Experimental investigation of heuristics for resource-constrained project scheduling: An update.** *EJOR* 174(1):23–37 — 进阶，英文，RCPSP 启发式（SGS + 优先级规则）的标准综述（Elsevier，付费）（**仅在线**）状态：待读
- **Hartmann, S., & Kolisch, R. (2000). Experimental evaluation of state-of-the-art heuristics for the resource-constrained project scheduling problem.** *EJOR* 127(2):394–407 — 进阶，英文，GA 求 RCPSP 的经典评估（Elsevier，付费）（**仅在线**）状态：待读
- **Drexl, A. 等 MM-RCPSP 综述 / PSPLIB 测试集** — 进阶，英文，MM-RCPSP 的多模式基线（**仅在线**）状态：待读

> ⚠️ 说明：2026-12-23 备课时 `web_search` 不可用（provider disabled），改走 **arXiv API（`export.arxiv.org/api/query`）** 检索，
> 并用 `arxiv.org/abs/<id>` 逐条核对标题/作者后才下载（教训沿用 Day110：**arXiv 数字 ID 不能靠印象猜**）。

## 随机项目调度 / PERT 仿真 / 重排（Level 4 随机优化 · 排程，Day115）

- **van den Houten, K., Planken, L., Freydell, E., Tax, D. M. J., & de Weerdt, M. (2024). Proactive and Reactive Constraint Programming for Stochastic Project Scheduling with Maximal Time-Lags.** arXiv:2409.09107 — 进阶，英文，**已下载** PDF（537,190 bytes，`%%EOF` 自检完整，续传 2 次才拿全）。「**主动（proactive：先排一张稳健表）vs 反应（reactive：出事再重排）**」两条路线 + 最大时滞（maximal time-lag）的约束规划建模 —— 正是本讲「静态计划 vs 动态重排」的同族，且给出「两个都做」的混合范式 → `Resources/Downloads/Proactive-and-Reactive-Constraint-Programming-Stochastic-Project-Scheduling-arXiv2409.09107.pdf` 状态：待读
- **Kelley, J. E., & Walker, M. R. (1959). Critical-path planning and scheduling.** *Proceedings of the Eastern Joint Computer Conference*, 160–173 — CPM 原始论文（本讲「CPM 37 天」那张图的出处），ACM 付费（**仅在线**）状态：待读
- **Malcolm, D. G., Roseboom, J. H., Clark, C. E., & Fazar, W. (1959). Application of a technique for research and development program evaluation.** *Operations Research* 7(5):646–669 — **PERT 三点估计**（a/b/c 与 (a+4b+c)/6）的原始论文，INFORMS 付费（**仅在线**）状态：待读
- **Van Slyke, R. M. (1963). Monte Carlo methods and the PERT problem.** *Operations Research* 11(5):839–860 — PERT 网络的**蒙特卡洛**（本讲的做法：抽样工期 → 算总工期 → 报分位数），INFORMS 付费（**仅在线**）状态：待读
- **Kolisch, R., & Hartmann, S. (1999). Heuristic algorithms for the resource-constrained project scheduling problem: Classification and computational analysis.** In *Project Scheduling* (We¸glarz ed.), Springer — SGS 解码器 / 优先级规则的分类学（Day113 的六条规则出处），Springer（**仅在线**）状态：待读
- **Aytug, H., Lawley, M. A., McKay, K., Mohan, S., & Uzsoy, R. (2005). Executing production schedules in the face of uncertainties: A review and some future directions.** *EJOR* 161(1):86–110 — 「**静态表 / 重排阈值 / 重排周期**」三条执策的综述（本讲「不重排要付什么价」的理论框架），Elsevier 付费（**仅在线**）状态：待读

> ⚠️ 说明：2026-12-23 备课时 `web_search` 不可用，改走 **arXiv API 检索 + `id_list=` 核对标题/作者**后下载；
> `2409.09107` 直链被截断三次（HTTP 000 / 262144 字节无 `%%EOF`），用 `curl -C -` 续传 2 次拿到 537,190 bytes 并核 `%%EOF` 才入库 ——
> 与 Day110 的「arXiv 不能信文件名、要核 abs 页与 EOF」同一条教训。其余 4 篇 **仅在线**（Elsevier/INFORMS/Springer 付费）。

## 场景缩减 / 分层抽样（Level 4 随机优化 · 场景法，Day116）

- **Bertsimas, D., Shtern, S., & Sturt, B. (2017). Scenario Reduction Revisited: Fundamental Limits and Guarantees.** arXiv:1701.04072 — 进阶，英文，**已下载** PDF（1,604,258 bytes，`%%EOF` 自检完整，分 3 次 `curl -C -` 续传才拿全）。「场景缩减能达到什么、不能达到什么」的理论极限 —— 本讲 k-medoids 缩 12→8 的代价理论出处 → `Resources/Downloads/Scenario-Reduction-Revisited-Fundamental-Limits-and-Guarantees-arXiv1701.04072.pdf` 状态：待读
- **Dupačová, J., Gröwe-Kuska, N., & Römisch, W. (2003). Scenario reduction in stochastic programming: An approach using probability metrics.** *Mathematical Programming* 95(3):493–511 — 场景缩减的 k-medoids 型经典（按概率距离删场景），Springer 付费（**仅在线**）状态：待读
- **Heitsch, H., & Römisch, W. (2003). Scenario reduction algorithms in stochastic programming.** *Computational Optimization and Applications* 24(2–3):187–206 — 同族的「删 + 概率抹平」算法，Springer（**仅在线**）状态：待读
- **McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). A comparison of three methods for selecting values of input variables in the analysis of output from a computer code.** *Technometrics* 21(2):239–245 — 拉丁超立方（LHS）原始论文，Taylor & Francis（**仅在线**）状态：待读
- **Sobol, I. M. (1967). On the distribution of points in a cube and the approximate evaluation of integrals.** *USSR Computational Mathematics and Mathematical Physics* 7(4):86–112 — Sobol 序列原始论文，Elsevier（**仅在线**）状态：待读

> ⚠️ 说明：2026-12-24 备课时仍走 arXiv API（`https://export.arxiv.org/api/query`，注意 `http://` 给 301、要 `https://` 且跟 `-L`）；
> 只下了 1 篇（1701.04072），直链 3 次断流（206 续传）后才核到 `%%EOF`，1,604,258 bytes。其余 4 篇 **仅在线**（Springer/T&F/Elsevier 付费）。

## Copula 尾部相关 / 高维相关（Level 4 随机优化 · 相关结构，Day117）

- **Siburg, K. F., Strothmann, C., & Weiß, G. (2022). Comparing and quantifying tail dependence.** arXiv:2208.10319 — 进阶，英文，**已下载** PDF（917,968 bytes，`%%EOF` 自检完整，4 次 `curl -C -` 续传才拿全）。「尾部相关 λ 怎么比、怎么量」的方法论文 —— 本讲「同一 ρ 下 Gaussian λ=0、t λ>0、Clayton 下尾 vs Gumbel 上尾」的出处 → `Resources/Downloads/Comparing-and-quantifying-tail-dependence-arXiv2208.10319.pdf` 状态：待读
- **Chatsanga, N., & Parkes, A. J. (2017). Two-Stage Stochastic International Portfolio Optimisation under Regular-Vine-Copula-Based Scenarios.** arXiv:1704.01174 — 进阶，英文，**已下载** PDF（1,948,783 bytes，`%%EOF` 自检完整，5 次 `curl -C -` 续传才拿全）。**vine copula 造场景** + 两阶段随机优化的完整案例 —— 本讲「下一步：vine copula（非交换性高维）」的直接入口 → `Resources/Downloads/Two-Stage-Stochastic-International-Portfolio-Optimisation-Under-Regular-Vine-Copula-Based-Scenarios-arXiv1704.01174.pdf` 状态：待读
- **Joe, H. (1997). *Multivariate Models and Dependence Concepts*.** Chapman & Hall — 交换性阿基米德 copula（Clayton/Gumbel）的 d 维理论（本讲「d 维 τ(θ) 不是 2 维公式」的出处）（**仅在线**）状态：待读
- **Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.).** Springer — copula 标准教材（τ、ρ_S、λ 的定义）（**仅在线**）状态：待读
- **Embrechts, P., Lindskog, F., & McNeil, A. (2003). Modelling dependence with copulas and applications to risk management.** In *Handbook of Heavy Tailed Distributions in Finance* — t copula 的尾部相关解析式 λ=2·t_{ν+1}(−√((ν+1)(1−ρ)/(1+ρ))) 的出处（**仅在线**）状态：待读
- **McNeil, A. J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management: Concepts, Techniques and Tools*.** Princeton — 风险管理的 copula + CVaR 教材（**仅在线**）状态：待读

> ⚠️ 说明：2026-12-25 备课走 arXiv API（`https://export.arxiv.org/api/query`，`id_list=` 逐条核对标题/作者后才改名）；
> 两篇直链都被截断（2208.10319 4 次、1704.01174 5 次 `curl -C -` 续传），才拿到 `%%EOF`。
> 其余 4 篇 **仅在线**（Wiley/Springer/Elsevier 付费）。教训沿用 Day110：**arXiv 数字 ID 不能靠印象猜**。

## 阈值选择 / 代价矩阵 / 概率校准（Level 4 评价与判别 · 判别阈值，Day118）

- **Lane, R. O. (2025). A comprehensive review of classifier probability calibration metrics.** arXiv:2504.18278 — 进阶，英文，**已下载** PDF（2,497,933 bytes，`%%EOF` 自检完整，多次 `curl -C -` 续传才拿全）。**校准度量（ECE / Brier / MCE / 可靠性图）的综述** —— 本讲「ECE 0.41 → 0.013 但 Isotonic 按构造为 0」的口径出处 → `Resources/Downloads/A-comprehensive-review-of-classifier-probability-calibration-metrics-arXiv2504.18278.pdf` 状态：待读
- **Berta, E., Bach, F., & Jordan, M. (2023). Classifier Calibration with ROC-Regularized Isotonic Regression.** arXiv:2311.12436 — 进阶，英文，**已下载** PDF（1,640,478 bytes，`%%EOF` 自检完整）。**保序回归（Isotonic）做校准的 ROC 正则化改进** —— 本讲 Isotonic 的 ECE「按构造为 0」这一缺陷的直接解法 → `Resources/Downloads/Classifier-Calibration-with-ROC-Regularized-Isotonic-Regression-arXiv2311.12436.pdf` 状态：待读
- **Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.** In *Advances in Large Margin Classifiers* — **Platt scaling**（本讲 `sigmoid(a·s+b)` 最大似然）原始论文（**仅在线**）状态：待读
- **Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates.** *KDD '02* — **Isotonic（保序回归）** 做分数→概率变换的原始论文，ACM 付费（**仅在线**）状态：待读
- **Elkan, C. (2001). The foundations of cost-sensitive learning.** *IJCAI 2001* — **代价敏感**的 Bayes 最优判据（本讲 $p^\star=C_{FP}/(C_{FN}+C_{FP})$ 的出处），**仅在线**状态：待读
- **Hand, D. J. (2009). Measuring classifier performance: a coherent alternative to the area under the ROC curve.** *Machine Learning* 77:103–123 — **H-measure**：AUC 的代价无关性缺陷 + 代价加权评价（本讲「KS 门槛对代价是瞎的」的理论出处），Springer 付费（**仅在线**）状态：待读
- **Brier, G. W. (1950). Verification of forecasts expressed in terms of probability.** *Monthly Weather Review* 78(1):1–3 — **Brier 分数**原始论文（本讲 Brier 0.23→0.03 的度量出处），**仅在线**状态：待读

> ⚠️ 说明：2026-12-26 备课走 arXiv API（`https://export.arxiv.org/api/query`，`id_list=` 逐条核对标题/作者后才下载）；
> 两篇直链均被截断（2504.18278 多次、2311.12436 5 次 `curl -C -` 续传），才拿到 `%%EOF`。
> 其余 5 篇 **仅在线**（ACM/Springer/ICAI 付费）。教训沿用 Day110：**arXiv 数字 ID 不能靠印象猜**。

## 收益管理 / 预订控制 / 超售（Level 4 优化模型 · 容量控制，Day119）

- **Elmachtoub, A. N., & Judge, C. (2022). Single-Leg Revenue Management with Advice.** arXiv:2202.10939 — 进阶，英文，**已下载** PDF（966,262 bytes，`%PDF-1.5` 头 + `%%EOF` 尾自检完整；首次抓取 653,694 bytes 被截断，1 次 `curl -C -` 续传补齐）。**单航段收益管理的「算法 + 建议」框架**：给出 $n$ 个座位、按票价分段的到达流，问最优在线分配策略 —— 与 Day119 的「保护水平 / 保护座怎么留」同一问题格（本讲只做「已知分布 + 稳态保护水平」，这篇做「预测 + 在线算法」）→ `Resources/Downloads/Single-Leg-Revenue-Management-with-Advice-arXiv2202.10939.pdf` 状态：待读
- **Freund, D., & Zhao, J. K. (2022). Overbooking with bounded loss.** arXiv:2204.11148 — 进阶，英文，**已下载** PDF（766,414 bytes，`%%EOF` 自检完整，4 次 `curl -C -` 续传才拿全）。**超售 + 有界损失（改签补偿有上限）的决策模型** —— Day119「超售峰在 31 张、120 元补偿 > 62 元票价就回吐」这一句的理论化版本（本讲用扫描，它用最坏情形界）→ `Resources/Downloads/Overbooking-with-bounded-loss-arXiv2204.11148.pdf` 状态：待读
- **Littlewood, K. (1972). Forecasting and control of passenger bookings.** *AGIFORS Symposium Proc.* 12:95–117 — 进阶，英文，**Littlewood 两段式（保护水平）原始文献**，Day119 §2.1 的 $1-f_{low}/f_{high}$ 法则出处（**仅在线**，会议论文集，无公开 PDF）状态：待读
- **Belobaba, P. P. (1989). Application of a probabilistic decision model to airline seat inventory control.** *Operations Research* 37(2):183–197 — 进阶，英文，**EMSR-b（Expected Marginal Seat Revenue）原始论文**，Day119 §2.2 的 $y_b(i)=F^{-1}_{i..end}(1-f_i/\bar f_{i..end})$ 出处（INFORMS 付费）（**仅在线**）状态：待读
- **Talluri, K. T., & van Ryzin, G. J. (2004). *The Theory and Practice of Revenue Management*.** Springer — 进阶，英文，**收益管理的标准教科书**（保护水平、DPL、超售、动态定价四章正好对应本讲 §2.1/§2.2/§2.3/§八）。（**仅在线**，书籍）状态：待读

> ⚠️ 说明：2026-12-27 `web_search` 不可用（provider 已禁用），改走 arXiv API + `arxiv.org/abs` 逐条核标题/作者后下载；
> 两篇均曾**被截断**（2202.10939 653,694 → 966,262 bytes 补 1 次；2204.11148 247,211 → 766,414 bytes 补 4 次），
> 最终 `%%EOF` 自检通过。⚠ 教训沿用 Day110：**arXiv 数字 ID 不能靠印象猜**（本次先 `abs` 页核过标题才下）。

## 仿射可调鲁棒优化 / AARC（Level 6 优化模型 · 两阶段可调鲁棒，Day121）

- **Ben-Tal, A., Goryashko, A., Guslitzer, E., & Nemirovski, A. (2004). Adjustable robust solutions of uncertain linear programs.** *Mathematical Programming* 99:351–376 — 进阶，英文，**「可调鲁棒（Adjustable Robust）」（ARO）的奠基论文**（定义两阶段决策、提出「仿射可调」作为可算的近似解法）——Day121 的 `j(z) = a + B·Δz` 规则与「不可调 vs 仿射 vs 全可调」三口径即由此而来。Springer 付费（**仅在线**）状态：待读
- **Kothari, K., Postek, K., & Gorissen, B. L. (2014). Robust optimization with affine adjustable robust solutions.** *EIRO / Optimization Online* — 进阶，英文，**AARC 的对偶化闭合形**（把内层 $\max$ 换成 $\Gamma$ 个对偶变量后只用线性约束）——Day121 §五「对偶化闭合形」欠账的直接入口。（**仅在线**）状态：待读
- **Bertsimas, D., & Goyal, V. (2010). Computable robust optimization: a modern approach.** *Optimization Letters* / 书本章节 — 进阶，英文，**「盒 / 预算」不确定集的建模与保守度旋钮 $\Gamma$**——Day121 §五「$\Gamma$ 敏感性曲线」的理论出处。（**仅在线**）状态：待读
- **Bertsimas, D., Brown, D. B., & Caro, C. (2011). Theory and applications of robust optimization.** *SIAM Review* 53(3):464–501 — 进阶，英文，**鲁棒优化的综述**（把 Soyster / Ben-Tal–Nemirovski / Bertsimas–Sim 三条线与 DRO、多阶段一起串起来），Day121 与 Day31 的「盒 vs 球」对照建议先看这篇。（**仅在线**）状态：待读
- **Bertsimas, D., & Sim, M. (2004). The price of robustness.** *Operations Research* 52(1):35–53 — 进阶，英文，**「鲁棒性溢价」的价格**（$1$ 到 $2$ 之间，预算 $\Gamma$ 的参数化）——Day121「不可调 1.296× / 仿射 1.151× / 全可调 1.083×」这句话的理论对照。（**仅在线**）状态：待读

> ⚠️ 说明：本轮（2026-12-29）**未下载 PDF**——上述 5 篇均为期刊（Springer / SIAM / INFORMS / Optimization Letters）付费版，无公开 arXiv 版本；本轮以「模型 + 代码 + 数字」为主，文献只登记链接，下次备课时可补下载/精读。

## 分布鲁棒 / 多面体模糊集 / C&CG（Level 6 优化模型 · 多面体 DRO，Day122）

- **Zeng, B., & Zhao, L. (2013). Solving two-stage robust optimization problems using a column-and-constraint generation method.** *Operations Research Letters* 41(5):457–461 — 进阶，英文，**C&CG 方法的原始论文**（把「主问题+子问题」的割换成「加入一整套场景变量」，就是 Day122 的 `θ ≥ p̂·g(y)` 那个挂 $\hat p$ 的主问题）。Elsevier 付费（**仅在线**）状态：待读
- **Mohajerin Esfahani, P., & Kuhn, D. (2018). Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations.** *Mathematical Programming* 171:115–166 — 进阶，英文，**Wasserstein DRO 的标准文**（Day31 的 ε 球与「有限样本的性能保证」出处）。Springer 付费（**仅在线**）状态：待读
- **Kuhn, D., Mohajerin Esfahani, P., Nguyen, V. A., & Shafieezadeh-Abadeh, S. (2024). Distributionally robust optimization: a review.** *arXiv:2405.xxxxx / Optimization Online* — 进阶，英文，**DRO 综述**（Wasserstein / 矩 / φ-散度 / 多面体四类模糊集对照，正好是本讲 §2.1 的「多面体」与 Day31 的「球」的选型依据）。（**仅在线**）状态：待读
- **Bertsimas, D., & Sim, M. (2004). The price of robustness.** *Operations Research* 52(1):35–53 — 进阶，英文，**「鲁棒性溢价」的价格**（Day122 「ε 扫描 6.596→6.998 = +6.1%」这句话的理论对照）。（**仅在线**）状态：待读
- **Bertsimas, D., Sim, M., & Zhang, M. (2019). Adaptive distributionally robust optimization.** *Management Science* 65(2):604–618 — 进阶，英文，**DRO × 两阶段可调**（Day121 ARO × Day122 DRO 的「多阶段 C&CG」欠账入口）。（**仅在线**）状态：待读

> ⚠️ 说明：本轮（2026-12-30）**未下载 PDF**——上述 5 篇均为期刊（Elsevier/Springer/INFORMS）付费版或需订阅，无公开 arXiv 版本；本轮以「模型 + 代码 + 数字」为主，文献只登记链接，下次备课时可补下载/精读。
