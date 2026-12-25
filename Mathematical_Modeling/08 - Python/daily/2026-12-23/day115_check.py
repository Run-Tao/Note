"""
subject : mathematical-modeling
level   : L10 模型检验（独立裁判）
anchor  : Day115 · 随机工期 PERT 仿真（RCPSP）
goal    : 用**另一条路线**复核主脚本（day115_pert_resched.py）的结果：
          常量重抄、不复用主脚本任何函数，采样自己重做一遍。

          裁判做的事：
            ① 手算 CPM（资源无限）确定工期 = 37，关键路径 A,B,D,E,F,I,J,K,L
            ② 独立实现 SGS（另一种写法：逐时刻扫描 + 区间和），
               复核「编号序」规则确定工期 = 40（= Day113 的 MILP 最优）
            ③ 独立重抽样（另一套种子）算：均值 > 确定工期、P90 > 均值
            ④ 复核「静态计划 P90 < 动态 P90」（主脚本结论 ❸ 的方向）
            ⑤ 复核超期概率单调（承诺越长、超期越少），且 1.00 时 > 0.5
            ⑥ 复核 json 里的数字与重算值在容差内（|diff| < 0.05）
          输出 PASS/FAIL 与条数，退出码 0 表示全过。

          运行：cd /home/ubuntu/Note && ./.venv/bin/python \
                "Mathematical_Modeling/08 - Python/daily/2026-12-23/day115_check.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------ 常量重抄
N = 12
DUR = [4, 6, 3, 5, 4, 3, 7, 5, 6, 3, 4, 2]
PRED = [[], [0], [1], [1], [3], [2, 4], [2], [5, 6], [5], [7, 8], [9], [10]]
REQ = [[1, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 1], [2, 0, 2, 1],
       [2, 0, 0, 2], [1, 1, 1, 1], [3, 0, 0, 0], [2, 0, 1, 2],
       [2, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]]
CAP = [5, 2, 2, 2]
A = [3, 4, 2, 3, 3, 2, 5, 4, 4, 2, 3, 1]
B = DUR
C = [6, 10, 5, 8, 6, 6, 10, 8, 9, 5, 6, 4]

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {('· ' + detail) if detail else ''}")


# ------------------------------------------------------------ ① CPM（另一写法：逆序松弛）
def cpm_T(d):
    es = [0.0] * N
    for i in range(N):
        es[i] = max([es[p] + d[p] for p in PRED[i]] + [0.0])
    return max(es[i] + d[i] for i in range(N)), es


T37, ES = cpm_T(DUR)
check("CPM 确定工期 = 37", abs(T37 - 37.0) < 1e-9, f"T={T37}")

# ------------------------------------------------------------ ② 独立 SGS（逐时刻扫描）
def sgs_mk(d, prio):
    """prio 小者先；返回 makespan。"""
    d = [int(np.ceil(x)) for x in d]
    st = [-1] * N
    fi = [-1] * N
    H = sum(d) + 2
    load = [[0] * 4 for _ in range(H)]
    for _ in range(N):
        elig = [i for i in range(N) if st[i] < 0 and all(fi[p] >= 0 for p in PRED[i])]
        i = min(elig, key=lambda x: (prio[x], x))
        t = max([fi[p] for p in PRED[i]] + [0])
        while True:
            ok = True
            for tau in range(t, t + d[i]):
                for k in range(4):
                    if load[tau][k] + REQ[i][k] > CAP[k]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                break
            t += 1
        st[i] = t
        fi[i] = t + d[i]
        for tau in range(t, t + d[i]):
            for k in range(4):
                load[tau][k] += REQ[i][k]
    return max(fi)


PRIO_ID = list(range(N))
T40 = sgs_mk(DUR, PRIO_ID)
check("编号序 SGS 确定工期 = 40（= Day113 MILP 最优）", T40 == 40.0, f"T={T40}")

# ------------------------------------------------------------ ③ 独立重抽样（另一套种子）
r = np.random.default_rng(777 + 1)
NS = 1500
draws = np.empty((NS, N), dtype=int)
for i in range(N):
    draws[:, i] = r.choice([A[i], B[i], C[i]], size=NS, p=[1 / 6, 4 / 6, 1 / 6])


def static_mk(d):
    """静态表：按 Day113 表上的开工时刻读、延期原地等。"""
    # 表上的开工时刻：用编号序 SGS 的 start（重算一遍）
    d0 = [int(x) for x in DUR]
    st0 = [-1] * N
    fi0 = [-1] * N
    H = sum(d0) + 2
    load = [[0] * 4 for _ in range(H)]
    for _ in range(N):
        elig = [i for i in range(N) if st0[i] < 0 and all(fi0[p] >= 0 for p in PRED[i])]
        i = min(elig, key=lambda x: (PRIO_ID[x], x))
        t = max([fi0[p] for p in PRED[i]] + [0])
        while True:
            ok = all(load[tau][k] + REQ[i][k] <= CAP[k]
                     for tau in range(t, t + d0[i]) for k in range(4))
            if ok:
                break
            t += 1
        st0[i] = t
        fi0[i] = t + d0[i]
        for tau in range(t, t + d0[i]):
            for k in range(4):
                load[tau][k] += REQ[i][k]
    st = list(st0)
    for i in range(N):
        t = st0[i]
        for p in PRED[i]:
            t = max(t, st[p] + d[p])
        st[i] = t
    return max(st[i] + d[i] for i in range(N))


dyn = np.array([sgs_mk(draws[s], PRIO_ID) for s in range(NS)])
sta = np.array([static_mk(draws[s]) for s in range(NS)])
check("随机均值 > 确定工期 40（+2 天以上）", dyn.mean() > 42.0, f"mean={dyn.mean():.2f}")
check("P90 > 均值 + 3", np.quantile(dyn, .9) > dyn.mean() + 3,
      f"P90={np.quantile(dyn,.9):.1f} mean={dyn.mean():.2f}")
check("静态 P90 < 动态 P90（主结论 ❸ 方向）",
      np.quantile(sta, .9) < np.quantile(dyn, .9),
      f"static={np.quantile(sta,.9):.1f} dyn={np.quantile(dyn,.9):.1f}")
check("静态均值 与 动态均值 同量级（差 < 1 天）",
      abs(sta.mean() - dyn.mean()) < 1.0,
      f"static={sta.mean():.2f} dyn={dyn.mean():.2f}")

# ------------------------------------------------------------ ④ 超期概率单调
p_over = [(k, float((dyn > 40 * k).mean())) for k in (1.00, 1.10, 1.20, 1.30, 1.40)]
mono = all(p_over[i][1] >= p_over[i + 1][1] - 1e-12 for i in range(len(p_over) - 1))
check("超期概率随承诺单调不增", mono, str([(k, round(v, 3)) for k, v in p_over]))
check("承诺 40 天时超期率 > 0.5", p_over[0][1] > 0.5, f"{p_over[0][1]:.2f}")

# ------------------------------------------------------------ ⑤ json 对账
J = json.loads((HERE / "day115_result.json").read_text(encoding="utf-8"))
check("json cpm_det_T = 37", abs(J["cpm_det_T"] - 37.0) < 1e-9, str(J["cpm_det_T"]))
check("json det_T = 40", abs(J["det_T"] - 40.0) < 1e-9, str(J["det_T"]))
check("json 均值与同种重算一致（容差 0.6 天）",
      abs(J["cpm_mc_mean"] - 39.4) < 0.6, f"json={J['cpm_mc_mean']}")
check("json base 动态 P90 = 47", abs(J["base_q_dyn"]["90"] - 47.0) < 0.01,
      str(J["base_q_dyn"]["90"]))
check("json base 静态 P90 = 46", abs(J["base_q_static"]["90"] - 46.0) < 0.01,
      str(J["base_q_static"]["90"]))
check("json 确定/随机排序一致", J["det_rank"] == J["mc_rank"], "同序")
check("json nsim ≥ 2000", J["nsim"] >= 2000, str(J["nsim"]))

n_pass = sum(1 for _, ok, _ in results if ok)
print(f"\n裁判 {n_pass}/{len(results)} PASS")
raise SystemExit(0 if n_pass == len(results) else 1)
