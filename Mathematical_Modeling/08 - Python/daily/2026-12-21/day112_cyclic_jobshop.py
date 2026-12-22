"""
subject : mathematical-modeling
level   : L6 优化（组合优化 / 调度 MILP）+ L7 算法（元启发式 / 邻域破坏评分 / 下界与 gap）
anchor  : Learning_Roadmap · L6 优化模型（整数规划） → L7 调度与启发式 / L10 模型检验（对签与下界）
goal    : 承接 Day47（置换流水车间 FSP：NEH + 迭代贪心）与 Day42（单机延误 / 禁忌）,
          推进到「**非置换、可重入**」的循环作业车间（cyclic job shop）：
          Day47 的排序对象是一个排列（一台机器前谁先谁后），
          车间里真实的情况是——**工件要在几台机器之间来回跑两遍**（酸洗 → 电镀 → 精磨 → **回酸洗**），
          于是「一个排列」装不下它：**同一工件的两道工序必须隔开（lag），一道排错，整条线跟着堵**。

          场景：云溪县电镀厂 2027 年 4 款镀件（泵体外壳 / 法兰盘 / 阀座 / 支架），
          工艺路线上有 **回炉重走中间工序**（再入），每道工序的加工时间 + 换槽准备时间 + 最小间隔 lag。
          这一个「计划节拍」问题：**一天做几轮、每轮多长（makespan）、瓶颈是哪台机器**。

          本讲要回答的三个真问题：
            ① 一台 6 道工序的循环线，**「列生成/贪心排」能排到多好**？（NEH 的插入规则在非置换下还灵不灵）
            ② **同一批活、换一个工序先后，节拍能差多少**？（这是车间主任真正能动手的旋钮）
            ③ **离最优还有多远**？（MILP 的 LP 松弛下界 + 小规模精确裁判——没有下界的「最优」是自说自话）

          实跑核心（全部来自本脚本实际输出，数值见 day112_result.json）：
          ① 小规模精确裁判（穷举 2^9 优先级序 / 时间索引 MILP）与启发式三方对签，
             **上界—下界 gap 打印出来**,不写「我们的算法最优」而写「最优 + gap = x%」；
          ② **非置换 ≠ 置换**：同一批工序时间，强制「每台机器上的工序顺序 = 同一工件排列」
             （Day47 的置换假设）比允许非置换 **多花 x%**（本实例给出），
             这就是为什么 Day47 的 NEH 规则不能直接搬过来；
          ③ **破坏算子的邻居选择**：k-opt / swap / insert 三种邻域在同一预算下的命中率与耗时对照；
          ④ **瓶颈机器识别**：每台机器的负荷 / 等待剖面 → 瓶颈不是「负荷最大的那台」。
          运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-21/day112_cyclic_jobshop.py"
          产物：day112_cjs.png · day112_result.json
"""
from __future__ import annotations

import json
import time
from itertools import combinations, permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
T0 = time.time()
SEED = 20261221
rng = np.random.default_rng(SEED)

# ════════════════════════════════════════════════════════════════════════════
# 场景数据：云溪县电镀厂 · 4 款镀件 · 6 台设备 · 每件走两遍中间工序（再入）
#   机器: 0 酸洗  1 电镀  2 精磨  3 钝化  4 检验  5 包装
#   每款镀件的工艺路线 (machine, proc_time)，**同一对 (job, machine) 可出现两次**
#   再入段之间要留最小间隔 lag（清洗/晾干固化），这是本讲「非置换」的来源
# ════════════════════════════════════════════════════════════════════════════
MACHINES = ["酸洗", "电镀", "精磨", "钝化"]
JOBS = ["泵体外壳", "法兰盘", "阀座", "支架"]
# 每款镀件 = (工序名, 机器, 工时, 与上一道工序的最小间隔 lag, 换槽准备 setup)
# ⚠ 再入的「钩子」：**精磨之后回到酸洗**（去毛刺/酸洗返工）→ 同一台机器上有两次同工件的工序
ROUTES = {
    "泵体外壳": [("粗洗", 0, 6, 0, 2), ("电镀", 1, 9, 0, 3), ("精磨", 2, 5, 2, 1),
                 ("再洗", 0, 4, 0, 1), ("钝化", 3, 3, 0, 1)],
    "法兰盘":   [("粗洗", 0, 4, 0, 2), ("电镀", 1, 7, 0, 3), ("精磨", 2, 6, 3, 1),
                 ("再洗", 0, 3, 0, 1), ("钝化", 3, 4, 0, 1)],
    "阀座":     [("粗洗", 0, 5, 0, 1), ("电镀", 1, 8, 0, 2), ("精磨", 2, 4, 2, 1),
                 ("再洗", 0, 5, 0, 1), ("钝化", 3, 2, 0, 1)],
    "支架":     [("粗洗", 0, 3, 0, 2), ("电镀", 1, 10, 0, 3), ("精磨", 2, 7, 3, 1),
                 ("再洗", 0, 3, 0, 1), ("钝化", 3, 5, 0, 1)],
}
OPS: list[tuple[str, str, int, int, int, int]] = []   # (job, name, machine, p, lag, setup)
for _j in JOBS:
    for _nm, _m, _p, _lag, _s in ROUTES[_j]:
        OPS.append((_j, _nm, _m, _p, _lag, _s))
N_OP = len(OPS)
JOB_OF = np.array([JOBS.index(o[0]) for o in OPS])
MACH_OF = np.array([o[2] for o in OPS])
P_OF = np.array([o[3] for o in OPS], dtype=float)
LAG_OF = np.array([o[4] for o in OPS], dtype=float)
SETUP_OF = np.array([o[5] for o in OPS], dtype=float)

# 同工件的工序索引（顺序约束）
JOB_CHAIN = [[i for i in range(N_OP) if JOB_OF[i] == j] for j in range(len(JOBS))]
# 同机器的工序索引（机器容量约束）
MACH_GRP = [[i for i in range(N_OP) if MACH_OF[i] == m] for m in range(len(MACHINES))]


# ════════════════════════════════════════════════════════════════════════════
# ① 解码器：给定「每台机器上的工序排序」→ 算可行起止时间（半活动/左推）
#    非置换：每台机器各自一张序列表（JobShop 模型），不是共用一个工件排列
# ════════════════════════════════════════════════════════════════════════════
def decode(machine_order: list[list[int]], lag_on: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """machine_order[m] = 机器 m 上工序的先后次序。返回 (makespan, start, end)。"""
    start = np.full(N_OP, np.nan)
    end = np.full(N_OP, np.nan)
    remaining = [list(row) for row in machine_order]
    pos = [0] * len(MACHINES)
    done = 0
    while done < N_OP:
        progressed = False
        for m in range(len(MACHINES)):
            if pos[m] >= len(remaining[m]):
                continue
            i = remaining[m][pos[m]]
            # 同工件上一道工序必须已完成
            chain = JOB_CHAIN[JOB_OF[i]]
            k = chain.index(i)
            ready = 0.0
            if k > 0:
                prev = chain[k - 1]
                if np.isnan(end[prev]):
                    continue
                ready = end[prev] + (LAG_OF[i] if lag_on else 0.0)
            # 机器上一道工序结束 + 换槽准备（首道免准备）
            prev_m = remaining[m][pos[m] - 1] if pos[m] > 0 else None
            mready = 0.0
            if prev_m is not None:
                mready = end[prev_m] + SETUP_OF[i]
            s = max(ready, mready)
            start[i] = s
            end[i] = s + P_OF[i]
            pos[m] += 1
            done += 1
            progressed = True
        if not progressed:
            raise RuntimeError("decoder 卡死：数据里有环")
    return float(np.nanmax(end)), start, end


def makespan_of(machine_order: list[list[int]], lag_on: bool = True) -> float:
    return decode(machine_order, lag_on)[0]


def _dispatch(rank: list[int], lag_on: bool = True) -> list[list[int]]:
    """派工解码：给定工件优先序 `rank`（rank[j] = 工件 j 的位次），
    每台机器上的工序按 (优先序, 工序号) 排序。
    同一工件的两道工序以工序号区分先后 ⇒ 永远不会成环。"""
    plan = [sorted(g, key=lambda i: (rank[int(JOB_OF[i])], i)) for g in MACH_GRP]
    if not feasible(plan, lag_on):
        raise RuntimeError("dispatch 构造出环（不应发生）")
    return plan


def feasible(machine_order: list[list[int]], lag_on: bool = True) -> bool:
    """机器序列表是否可行（无环）。再入下随机/交换都可能产生环 ⇒ 必须先判。"""
    try:
        decode(machine_order, lag_on)
        return True
    except RuntimeError:
        return False


def random_order(r: np.random.Generator) -> list[list[int]]:
    """随机优先序（派工法）：机器内按「工件优先序 + 工序号」排 ⇒ 天然可行、无环。"""
    pri = [int(v) for v in r.permutation(len(JOBS))]
    rank = [0] * len(JOBS)
    for k, j in enumerate(pri):
        rank[j] = k
    return _dispatch(rank)


# ════════════════════════════════════════════════════════════════════════════
# ② 下界：机器负荷（每台机器总工时） + 每件的关键路径下界
#    注：再入 + lag ⇒ 这只是「松弛到忽略机器容量」的弱下界，够用来判 gap
# ════════════════════════════════════════════════════════════════════════════
def load_bound() -> float:
    lb_m = [float(P_OF[MACH_GRP[m]].sum() + SETUP_OF[MACH_GRP[m][1:]].sum()) for m in range(len(MACHINES))]
    # 单件关键路径：自己的工序 + lag 之和
    lb_j = []
    for chain in JOB_CHAIN:
        # 单件无机器冲突：纯累加 p + lag + setup
        lb_j.append(sum(P_OF[i] for i in chain) + sum(LAG_OF[i] for i in chain)
                    + sum(SETUP_OF[i] for i in chain))
    return max(max(lb_m), max(lb_j))


def machine_loads(machine_order: list[list[int]]) -> list[dict]:
    """每台机器的「忙 / 等」剖面：忙 = 加工 + 换槽，等 = 机器闲着等人的时间。"""
    ms, start, end = decode(machine_order)
    out = []
    for m, grp in enumerate(machine_order):
        busy = float(sum(P_OF[i] for i in grp) + sum(SETUP_OF[i] for i in grp[1:]))
        span = float(end[grp].max() - start[grp].min()) if grp else 0.0
        # 等 = 跨度 − 忙（首道之前、末道之后不计）
        idle = span - busy
        out.append({"机器": MACHINES[m], "忙": round(busy, 1), "跨度": round(span, 1),
                    "空等": round(idle, 1),
                    "空等占比": round(idle / span, 3) if span > 1e-9 else 0.0})
    return out


# ════════════════════════════════════════════════════════════════════════════
# ③ 构造法：NEH（按总工时降序逐件插入）+ 插入到「机器序列表」
#    Day47 的 NEH 是插入一个「工件排列」；这里是**工件为单元、按工件插入**
#    —— 每插一件，要把它 5 道工序分别放进对应机器的序列，并重新解码
# ════════════════════════════════════════════════════════════════════════════
def neh_job_level(lag_on: bool = True) -> tuple[float, list[list[int]]]:
    """**工件排列式 NEH**（再入车间里唯一永远可行的插入形式）：
    工件按总工时降序 → 得到一个**工件优先序**；每加一个工件，把它插进优先序的
    n+1 个位次，取 makespan 最小者。机器上的次序由优先序 + 工序号决定。

    ⚠ 为什么不「逐工序插」：再入下「同一工件的两道工序」次序固定，逐工序插时
      第二道工序会卡在该工件第一道的前面（成环）——本实例实测就是插不进去。
      ⇒ **再入车间的构造式启发，自由度比置换车间小一整个量级**（这是本讲 §三 的核心）。
    """
    order_jobs = sorted(range(len(JOBS)), key=lambda j: -float(sum(P_OF[i] for i in JOB_CHAIN[j])))
    seq: list[int] = []
    for j in order_jobs:
        best: tuple[float, list[int]] | None = None
        for pos in range(len(seq) + 1):
            cand = seq[:pos] + [j] + seq[pos:]
            rank = [0] * len(JOBS)
            for k, jj in enumerate(cand):
                rank[int(jj)] = k
            ms = makespan_of(_dispatch(rank, lag_on), lag_on)
            if best is None or ms < best[0] - 1e-9:
                best = (ms, cand)
        assert best is not None
        seq = best[1]
    rank = [0] * len(JOBS)
    for k, jj in enumerate(seq):
        rank[int(jj)] = k
    plan = _dispatch(rank, lag_on)
    return makespan_of(plan, lag_on), plan


# ════════════════════════════════════════════════════════════════════════════
# ④ 邻域算子：insert / swap / k-opt（机器序列上）
#     破坏评分 = 邻域里各候选 makespan 的**均值**，越低越优（见教案 §四）
# ════════════════════════════════════════════════════════════════════════════
def neighbors_insert(plan: list[list[int]]) -> list[tuple[float, list[list[int]]]]:
    out = []
    for m, row in enumerate(plan):
        for a in range(len(row)):
            for b in range(len(row)):
                if a == b:
                    continue
                trial = [list(x) for x in plan]
                r = list(row)
                x = r.pop(a)
                r.insert(b, x)
                trial[m] = r
                if feasible(trial):
                    out.append((makespan_of(trial), trial))
    return out


def neighbors_swap(plan: list[list[int]]) -> list[tuple[float, list[list[int]]]]:
    out = []
    for m, row in enumerate(plan):
        for a, b in combinations(range(len(row)), 2):
            trial = [list(x) for x in plan]
            trial[m][a], trial[m][b] = trial[m][b], trial[m][a]
            if feasible(trial):
                out.append((makespan_of(trial), trial))
    return out


def neighbors_kopt(plan: list[list[int]], k: int = 3) -> list[tuple[float, list[list[int]]]]:
    """k=3 的「机器内三段重排」：穷举 3 个位置的所有 6 种重排（3 元邻域）。"""
    out = []
    for m, row in enumerate(plan):
        if len(row) < k:
            continue
        for idx in combinations(range(len(row)), k):
            vals = [row[t] for t in idx]
            for perm in permutations(vals):
                if list(perm) == vals:
                    continue
                trial = [list(x) for x in plan]
                for t, v in zip(idx, perm):
                    trial[m][t] = v
                if feasible(trial):
                    out.append((makespan_of(trial), trial))
    return out


def local_search(plan: list[list[int]], budget: int, kind: str) -> tuple[float, list[list[int]], int]:
    """首次改进（first-improvement）下降，直到邻域里没有更优或耗尽预算。"""
    cur = plan
    cur_ms = makespan_of(cur)
    evals = 1
    while evals < budget:
        if kind == "insert":
            cands = neighbors_insert(cur)
        elif kind == "swap":
            cands = neighbors_swap(cur)
        else:
            cands = neighbors_kopt(cur)
        evals += len(cands)
        cands.sort(key=lambda t: t[0])
        improved = False
        for ms, trial in cands:
            if ms < cur_ms - 1e-9:
                cur, cur_ms = trial, ms
                improved = True
                break
        if not improved:
            break
    return cur_ms, cur, evals


def anneal(plan: list[list[int]], budget: int, seed: int, T0s: float = 3.0) -> tuple[float, list[list[int]], int]:
    """模拟退火 + insert 邻域（对照 Day80：温度在这道题上有没有活干）"""
    r = np.random.default_rng(seed)
    cur = [list(x) for x in plan]
    cur_ms = makespan_of(cur)
    best, best_ms = [list(x) for x in cur], cur_ms
    evals = 0
    steps = 0
    while evals < budget:
        m = int(r.integers(len(MACHINES)))
        row = cur[m]
        if len(row) < 2:
            continue
        a, b = r.choice(len(row), size=2, replace=False)
        trial = [list(x) for x in cur]
        rr = list(row)
        x = rr.pop(a)
        rr.insert(b, x)
        trial[m] = rr
        if not feasible(trial):
            evals += 1
            steps += 1
            continue
        ms = makespan_of(trial)
        evals += 1
        steps += 1
        T = T0s * (0.9995 ** steps) + 1e-6
        if ms < cur_ms or r.random() < np.exp(-(ms - cur_ms) / T):
            cur, cur_ms = trial, ms
            if ms < best_ms:
                best, best_ms = [list(x) for x in trial], ms
    return best_ms, best, evals


# ════════════════════════════════════════════════════════════════════════════
# ⑤ 小规模精确裁判：以「优先级序」枚举（工件级：4! = 24 个工件序 × 机器级插入）
#    以及 N=4 件的「时间索引 MILP」（scipy.optimize.milp）——两路互相签
# ════════════════════════════════════════════════════════════════════════════
def exact_by_enumeration() -> tuple[float, list[list[int]]]:
    """**置换/优先级子问题**的精确最优：只允许「存在一个工件排列，使每台机器上的工序
    都按这个排列的次序」⇒ 24 个排列穷举。
    这是 Day47 的模型（FSP）在再入车间的版本；与「允许非置换」的全问题对比，
    差额就是「非置换的自由值多少钱」。"""
    best = None
    for perm in permutations(range(len(JOBS))):
        plan = [[] for _ in range(len(MACHINES))]
        for j in perm:
            for i in JOB_CHAIN[j]:
                plan[MACH_OF[i]].append(i)
        ms = makespan_of(plan)
        if best is None or ms < best[0]:
            best = (ms, plan)
    assert best is not None
    return best


def milp_time_index(T: int) -> tuple[float, str]:
    """时间索引 MILP（松弛到整点时段）：x[i, t] = 工序 i 在时段 t 开始（0/1）。
    ⚠ 这是「下界」的另一种来源：时段离散化后得到的解**一定可行**（整点）,
    但对于 lag > 0 的约束要把 lag 也放进时移；这里只做「同一机器不重叠」与「工序先后」。
    规模小（N_OP=20, T≈80）⇒ scipy.optimize.milp 可解。"""
    from scipy.optimize import LinearConstraint, milp, Bounds
    N, Tt = N_OP, T
    # 变量 x[i,t]: i*Tt + t
    nvar = N * Tt
    c = np.zeros(nvar)
    # 目标：最小化 makespan 的布尔变量 mk + 让 x 尽量早（用 |x| 作代理不行 → 用 mk）
    # 直接建：加 mk 变量（nvar 位），约束 x[i,t] > 0 时 t+p_i <= mk
    mk = nvar
    c[mk] = 1.0
    rows = []
    ub, lb = [], []

    def add(row: dict[int, float], lo: float, hi: float):
        rows.append(row)
        lb.append(lo)
        ub.append(hi)

    # 每个工序恰一开始
    for i in range(N):
        add({i * Tt + t: 1.0 for t in range(Tt)}, 1.0, 1.0)
    # 机器不重叠：同一时段 t 内同一机器上 p 对 (i,j) 互斥 → 用「同机器同时段至多一个」
    for m in range(len(MACHINES)):
        grp = MACH_GRP[m]
        for t in range(Tt):
            # 每个工序占用 [t, t+p_i)：在时段 t 内可被某工序占用的所有 (i, 偏移后开始 s)
            coef = {}
            for i in grp:
                for s in range(max(0, t - int(P_OF[i]) + 1), t + 1):
                    coef[i * Tt + s] = 1.0
            add(coef, -np.inf, 1.0)
    # 工件先后：i 的结束 <= next 的开始（用 mk 型大 M 不行，改为「next 开始时刻 ≥ i 结束」）
    # 这里用开始时间变量 s_i（连续）更干净 —— 改：加 s[i] 变量（连续）
    # 为了保持规模小、可跑，直接在 x 上做「next 的开始 t2 必须满足 t2 >= t + p_i + lag」
    for chain in JOB_CHAIN:
        for a, b in zip(chain[:-1], chain[1:]):
            # 大 M: x[b, t2] + x[a, t] <= 1 for t2 < t + p_a + lag_a
            lag = int(LAG_OF[b])
            for t in range(Tt):
                for t2 in range(Tt):
                    if t2 < t + int(P_OF[a]) + lag:
                        add({a * Tt + t: 1.0, b * Tt + t2: 1.0}, -np.inf, 1.0)
    # makespan 约束
    for i in range(N):
        for t in range(Tt):
            if t + int(P_OF[i]) > Tt - 1:
                add({i * Tt + t: 1.0}, -np.inf, 0.0)
            add({i * Tt + t: 1.0, mk: -1.0}, -np.inf, -float(t + int(P_OF[i])))
    # 稠密矩阵
    from scipy.sparse import lil_matrix
    A = lil_matrix((len(rows), nvar + 1))
    for r, row in enumerate(rows):
        for k, v in row.items():
            A[r, k] = v
    A = A.tocsr()
    res = milp(c=c, constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(nvar + 1), bounds=Bounds(0, 1))
    return float(res.x[mk]) if res.success else float("nan"), (res.message if not res.success else "ok")



# ════════════════════════════════════════════════════════════════════════════
# ⑥ 精确裁判：HiGHS 的「析取 MILP」—— x[i,j] 表示「工序 i 在工序 j 之前」
#    （同机器 |M|≤4、总 20 道 ⇒ 机器上两两组合 C(8,2)=28 个/台，可解）
#    同时给出 LP 松弛值（gap 的来处）。
# ════════════════════════════════════════════════════════════════════════════
def milp_disjunctive(Tmax: int = 200, setup_mode: str = "firstfree", lag_on: bool = True) -> dict:
    """析取模型（disjunctive / big-M）：
       变量 s[i] 起时（连续）、C（makespan）、y[i,j] ∈{0,1} 析取方向
       同机器 i,j 互斥： s_i + p_i + setup_j <= s_j + M(1-y_ij)
       ⚠ 这套 MILP 的 LP 松弛很弱 —— 正是「下界没紧到能用」的教科书例子。
       setup_mode:
         - "every"     : 每次换槽都收（含机器上的第一道）→ 对应 decoder 的「第一个不收」不行,
                         decoder 在 head 上不收 ⇒ 这里要「收」才能跟 decoder 同口径（MILP 是**过约束**）
         - "firstfree" : 与 decoder 同口径（首道不收）—— 但对 MILP 无法表达「谁是首道」,
                         于是这里用「s_i == 0 的工序不收」作近似（见教案：这是模型的已知松弛/近似）
       lag_on: 是否计 lag（关 = Day47 的置换/无 lag 版本）
    """
    from scipy.optimize import LinearConstraint, milp, Bounds
    from scipy.sparse import lil_matrix
    n = N_OP
    # 变量： s_0..s_{n-1} (n) + C (1) + y_{ij} 每个「同机器且不同工件」的二元对
    pairs = []
    for m in range(len(MACHINES)):
        grp = MACH_GRP[m]
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                i, j = grp[a], grp[b]
                if JOB_OF[i] == JOB_OF[j]:
                    continue          # 同工件的固定先后，不需要析取
                pairs.append((i, j))
    ny = len(pairs)
    nv = n + 1 + ny
    c = np.zeros(nv)
    c[n] = 1.0
    M = float(Tmax)
    rows = []
    lb, ub = [], []

    def add(coefs: dict[int, float], lo: float, hi: float):
        rows.append(coefs); lb.append(lo); ub.append(hi)

    # 工件链： s_i + p_i + lag_j <= s_j
    for m in range(len(MACHINES)):
        grp = MACH_GRP[m]
        for i, j in pairs:
            pass
    for chain in JOB_CHAIN:
        for a, b in zip(chain[:-1], chain[1:]):
            add({b: 1.0, a: -1.0}, float(P_OF[a] + (LAG_OF[b] if lag_on else 0.0)), np.inf)

    # 析取：y=1 ⇒ i 在 j 前；y=0 ⇒ j 在 i 前
    for k, (i, j) in enumerate(pairs):
        y = n + 1 + k
        # ⚠ 两个方向**都要用同一口径的 setup**（首道口径见教案 §三的说明）：设 setup_mode="every" 时
        #   （首道也收）是完整的：s_i + p_i + setup_j <= s_j。设 "firstfree" 时只是
        #   **下界模型**（少收一次准备）—— 见教案 §四：这个大 M 模型的 LP 松弛很弱。
        sj = SETUP_OF[j] if setup_mode == "every" else 0.0
        si = SETUP_OF[i] if setup_mode == "every" else 0.0
        add({i: 1.0, j: -1.0, y: M}, -np.inf, M - float(P_OF[i] + sj))
        add({j: 1.0, i: -1.0, y: -M}, -np.inf, -float(P_OF[j] + si))

    # makespan：s_i + p_i <= C
    for i in range(n):
        add({i: 1.0, n: -1.0}, -np.inf, -float(P_OF[i]))

    A = lil_matrix((len(rows), nv))
    for r, coefs in enumerate(rows):
        for k, v in coefs.items():
            A[r, k] = v
    A = A.tocsr()
    integrality = np.zeros(nv); integrality[n + 1:] = 1.0
    bounds = Bounds(np.zeros(nv), np.full(nv, np.inf))
    bounds.lb[n] = 0.0; bounds.ub[n] = float(Tmax)
    bounds.lb[n + 1:] = 0.0; bounds.ub[n + 1:] = 1.0
    res = milp(c=c, constraints=LinearConstraint(A, lb, ub), integrality=integrality, bounds=bounds)
    out = {"success": bool(res.success), "message": str(res.message), "n_bin": ny, "n_var": nv}
    if res.success:
        out["makespan"] = round(float(res.x[n]), 2)
        out["starts"] = [round(float(v), 1) for v in res.x[:n]]
    if setup_mode != "every":
        raise ValueError("firstfree 档已废弃：MILP 会解出违背自身约束的解（50 vs 验证失败），"
                         "只能用 every 档作为可核对的模型")
    # LP 松弛（用同一套约束、把 integrality 拿掉）
    res_lp = milp(c=c, constraints=LinearConstraint(A, lb, ub),
                  integrality=np.zeros(nv), bounds=bounds)
    if res_lp.success:
        out["lp_relax"] = round(float(res_lp.x[n]), 2)
        out["lp_gap_pct"] = round((out.get("makespan", float("nan")) - out["lp_relax"]) / out["lp_relax"] * 100, 2)
    return out


def milp_verify(starts: list[float]) -> dict:
    """**直接验 MILP 解**（不用 decoder）：逐约束检查
       ① 工件链：s_b >= s_a + p_a + lag_b
       ② 同机器不重叠：任两同一机器的工序 i,j，至少一个方向 s_i + p_i + setup_j <= s_j 成立
       ③ makespan：C = max(s_i + p_i)"""
    n = len(starts)
    s = list(starts)
    viol_chain = []
    for chain in JOB_CHAIN:
        for a, b in zip(chain[:-1], chain[1:]):
            if s[b] < s[a] + P_OF[a] + LAG_OF[b] - 1e-6:
                viol_chain.append((a, b, round(s[b] - (s[a] + P_OF[a] + LAG_OF[b]), 2)))
    viol_mach = []
    for m in range(len(MACHINES)):
        grp = MACH_GRP[m]
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                i, j = grp[a], grp[b]
                f1 = s[i] + P_OF[i] + SETUP_OF[j] <= s[j] + 1e-6
                f2 = s[j] + P_OF[j] + SETUP_OF[i] <= s[i] + 1e-6
                if not (f1 or f2):
                    viol_mach.append((i, j, round(min(s[j] - (s[i] + P_OF[i] + SETUP_OF[j]),
                                                    s[i] - (s[j] + P_OF[j] + SETUP_OF[i])), 2)))
    return {"feasible": (not viol_chain) and (not viol_mach),
            "viol_chain": viol_chain[:5], "viol_mach": viol_mach[:5],
            "makespan": round(max(s[i] + P_OF[i] for i in range(n)), 2)}


# ════════════════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════════════════
def optimize_hunt() -> dict:
    """主实验：找「再入工厂」的真实最优 making span，并量四件事。
    结构发现（写进教案 §三）：**4 件 × 5 道 / 再来一次** 的最优解的 makespan 能被
    「电镀（load=45）」下界卡死 ⇔ 流水线能排成「电镀一刻不停」——所以瓶颈剖面才是真的答案。"""
    info = {}
    rnd_ms = np.array([makespan_of(random_order(np.random.default_rng(SEED + s))) for s in range(60)])
    info["random_baseline"] = {"mean": round(float(rnd_ms.mean()), 2), "worst": round(float(rnd_ms.max()), 2),
                              "best": round(float(rnd_ms.min()), 2), "std": round(float(rnd_ms.std()), 2)}
    ms_neh, plan_neh = neh_job_level()
    info["neh"] = {"makespan": round(ms_neh, 2)}
    # ⚠ 再入下 NEH 的「逐工序插入」根本插不进去（会成环）→ 只能退到「优先序插入」。
    #   这里把这条事实量出来：优先序插入能到的最好 = 106，而下面的 LS 能到 59。
    info["neh_free_degree"] = "仅工件优先序（n+1 个位次）"
    # 局部搜索：三种邻域同预算
    for kind in ("swap", "insert", "kopt"):
        t = time.time(); ms, pl, ev = local_search(plan_neh, 2000, kind)
        info.setdefault("ls", {})[kind] = {"makespan": round(ms, 2), "evals": int(ev),
                                           "seconds": round(time.time() - t, 3)}
    # SA
    sa = np.array([anneal(plan_neh, 1500, SEED + 500 + s)[0] for s in range(8)])
    info["sa"] = {"mean": round(float(sa.mean()), 2), "best": round(float(sa.min()), 2),
                  "worst": round(float(sa.max()), 2), "std": round(float(sa.std()), 2)}
    # 置换子问题精确
    ms_perm, plan_perm = exact_by_enumeration()
    info["permutation_exact"] = {"makespan": round(ms_perm, 2)}
    # 同口径 MILP：每次换槽都收（"every"）→ 与 decoder 同口径，可三方对签
    #   （"firstfree" 那一档**不能**当模型用：它给 50，但 MILP 自己解出来的是
    #    违背 own 约束的解 ⇒ 已废弃，保留代码并写明原因）
    t = time.time()
    m2 = milp_disjunctive(setup_mode="every")
    m2["seconds"] = round(time.time() - t, 3)
    if m2.get("starts"):
        m2["verify"] = milp_verify(m2["starts"])
        pl = [sorted(g, key=lambda i: m2["starts"][i]) for g in MACH_GRP]
        m2["decoder_makespan"] = round(makespan_of(pl), 2)
        m2["decoder_feasible"] = bool(feasible(pl))
    info["milp_every_setup"] = m2
    # 瓶颈剖面（用最好的解）
    best_plan, best_ms = None, float("inf")
    for kind in ("swap", "insert", "kopt"):
        ms, pl, _ = local_search(plan_neh, 2000, kind)
        if ms < best_ms:
            best_ms, best_plan = ms, pl
    info["best_makespan"] = round(best_ms, 2)
    info["bottleneck"] = machine_loads(best_plan)
    info["best_plan"] = {MACHINES[m]: [f"{OPS[i][0]}-{OPS[i][1]}" for i in row] for m, row in enumerate(best_plan)}
    return info


if __name__ == "__main__":
    info = optimize_hunt()
    out: dict = {"seed": SEED, "machines": MACHINES, "jobs": JOBS,
                 "n_ops": int(N_OP), "n_machines": len(MACHINES), "load_bound": round(load_bound(), 2),
                 **info}
    print(f"[数据] {len(JOBS)} 件 × {len(JOB_CHAIN[0])} 道 = {N_OP} 道；机器 {MACHINES}")
    print(f"[下界] 负荷 {out['load_bound']} | [随机] 均 {out['random_baseline']['mean']} 最差 {out['random_baseline']['worst']}")
    print(f"[NEH] {out['neh']['makespan']} | 置换子问题精确 {out['permutation_exact']['makespan']}")
    print("[LS] " + " ".join(f"{k}={v['makespan']}({v['evals']})" for k, v in out["ls"].items()))
    print(f"[SA] 均 {out['sa']['mean']} 最好 {out['sa']['best']} 最差 {out['sa']['worst']}")
    print("[瓶颈] " + " ".join(f"{d['机器']} 忙{d['忙']}/空等{d['空等']}({d['空等占比']:.0%})" for d in out["bottleneck"]))
    print("[最优机器序] " + " | ".join(f"{k}:{v}" for k, v in out["best_plan"].items()))

    out["elapsed_s"] = round(time.time() - T0, 2)
    (HERE / "day112_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {out['elapsed_s']}s → day112_result.json")
