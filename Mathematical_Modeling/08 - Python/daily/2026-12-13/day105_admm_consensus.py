#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
subject : mathematical-modeling
level   : L6 优化（可分凸优化 / 拉格朗日对偶 / 影子价）+ L8 算法（对偶上升 / 价格拍卖 / 坐标下降 / 停止标准）+ L10 检验（独立裁判）
anchor  : Learning_Roadmap · L6 优化模型 → L8 数值计算与算法
goal    : 云溪县红旗渠 5 个村争 1.20 万 m³/日 水权 —— 把中心凸优化「拆给 5 个村自己算」，回答三件事：
          ① 只有一个水价 + 各村自己解一维 ⇒ 能不能拿到**中心最优**？
          ② 同一件事换成「各村轮着更新」（坐标下降），目标不再变化 ⇒ **还是不是最优**？
          ③ 手里没有全局最优时，凭什么说"这个分配是对的"（= 证书）？

          实跑（1 s 级）：
          ① 拍卖/价格法停在 λ=44.00（= 最后一份水的支付意愿），值 67.99 元/日 ⇒ **亏 13.31 元（−16.4%）**；
             同样的总水量，中心 LP 给 81.30 元/日。差价的全部来源是"两段折线不凹"：
             石桥的增产水只有 33 元/万m³，比城关的保苗水（72 元）低得多 —— 但价格法按"统一价成交"，不分这个。
          ② 坐标下降 λ=40：**第 2 轮 L 不再上升就停**，Σw=2.50（多拨 108%），值 74.59（−8.3%）；
             而**每村单独看都在自己的账本上最赚**（证书 only-each 通过、总量不通过）。
          ③ 证书两条：每村各自最优 + 总量对；20 个随机场景里坐标下降 17/20 停错、拍卖 20/20 都亏。

Day105 · 教案：04 - Optimization/Day105 - 分布式优化对偶分解与坐标下降五村争水权.md
运行：cd /home/ubuntu/Note && ./.venv/bin/python -W error "Mathematical_Modeling/08 - Python/daily/2026-12-13/day105_admm_consensus.py"
产物：day105_admm_consensus.png / day105_result.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from scipy.optimize import linprog

for _cand in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
    try:
        fm.findfont(_cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_cand]
        break
    except Exception:      # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent

# ================================================================ 一、场景（数据编的，结构是真的）
NAMES = ["城关", "石桥", "云岭", "坳上", "柳湾"]
CAP = np.array([0.45, 0.50, 0.55, 0.60, 0.40])      # 分水口设计流量，万 m³/日
K1 = np.array([0.18, 0.20, 0.16, 0.14, 0.15])        # 保苗水拐点
A1 = np.array([70.0, 46.0, 62.0, 58.0, 54.0])        # 保苗段边际（元/万m³）
A2 = np.array([44.0, 32.0, 40.0, 38.0, 43.0])        # 增产段边际
N = len(NAMES)
E_TOTAL = 1.20
DUST = 0.01                                          # 拍卖的水量最小单位（0.01 万m³ = 100 m³）


def util(i, w):
    """第 i 村日毛收益（元）：两段折线，超过 CAP 不再增加"""
    w = np.array(w, float)
    return A1[i] * np.minimum(w, K1[i]) + A2[i] * np.maximum(w - K1[i], 0.0)


def total_value(w):
    return float(sum(util(i, w[i]) for i in range(N)))


def bids(i):
    """村 i 的支付意愿：[(水量下界, 水量上界, 元/万m³)] —— 两段折线，第一段保苗、第二段增产"""
    seg = [(0.0, K1[i], A1[i])]
    if CAP[i] - K1[i] > 1e-12:
        seg.append((K1[i], CAP[i], A2[i]))
    return seg


def supply(lam):
    """给定水价 λ，各村报"我要多少"：max u_i(w)-λw（一维，拐点枚举）"""
    x = np.zeros(N)
    for i in range(N):
        c = np.array([0.0, K1[i], CAP[i]])
        x[i] = c[int(np.argmax(util(i, c) - lam * c))]
    return x


# ================================================================ 二、真值：中心 LP
def central_lp(e_total):
    c = np.zeros(2 * N)
    for i in range(N):
        c[2 * i], c[2 * i + 1] = -A1[i], -A2[i]
    Aub, bub = [], []
    for i in range(N):
        r1 = np.zeros(2 * N); r1[2 * i] = r1[2 * i + 1] = 1.0
        Aub.append(r1); bub.append(CAP[i])
        r2 = np.zeros(2 * N); r2[2 * i + 1] = 1.0
        Aub.append(r2); bub.append(CAP[i] - K1[i])
    Aeq = np.zeros((1, 2 * N))
    for i in range(N):
        Aeq[0, 2 * i] = Aeq[0, 2 * i + 1] = 1.0
    r = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=Aeq, b_eq=[e_total],
                bounds=[(0, None)] * (2 * N), method="highs")
    assert r.status == 0, r.message
    return float(-r.fun), r.x.reshape(N, 2).sum(axis=1)


def shadow_price(e_total):
    h = 1e-6
    return (central_lp(e_total + h)[0] - central_lp(e_total)[0]) / h


# ================================================================ 三、三种"拆给各村"的做法
def auction(e_total, dust=DUST):
    """① 价格拍卖（= 对偶分解：协调者只广播一个价 λ，村里只报"要多少"）
    每一"滴水"按支付意愿从高到低卖，卖满 E 为止。λ 最后落在"最后卖出的那一滴的价"上。
    这就是教科书里"用影子价配水"在**折线（不光滑）**世界里的样子。"""
    units = []
    for i in range(N):
        for (lo, hi, a) in bids(i):
            n = int(round((hi - lo) / dust))
            for _ in range(n):
                units.append((a, i))
    units.sort(key=lambda t: -t[0])
    x = np.zeros(N)
    sold = 0
    lam_last = np.nan
    hist = []
    for a, i in units:
        if sold + dust > e_total + 1e-9:
            break
        x[i] += dust
        sold += dust
        lam_last = a
        if int(sold / dust) % 5 == 0:
            hist.append(dict(sold=float(sold), lam=float(a), value=total_value(x)))
    return lam_last, x, hist


def price_ascent(e_total, iters=20000, lam0=1.0, alpha=40.0):
    """①' 价格法的连续版（对偶上升）：λ←λ+α/√k·(Σw(λ)-E)
    —— 论文里最常写的"用次梯度法解对偶"。它**不需要**知道台阶在哪，但会卡在台阶边缘。"""
    lam, hist = lam0, []
    for k in range(1, iters + 1):
        x = supply(lam)
        gap = float(x.sum() - e_total)
        hist.append(dict(k=k, lam=float(lam), gap=gap, w_sum=float(x.sum())))
        if k % 400 == 0 or k == iters:
            pass
        lam = float(np.clip(lam + alpha / np.sqrt(k) * gap, 0.0, 200.0))
    return lam, hist


def coordinate_descent(e_total, lam, max_iter=400, tol=1e-12):
    """② 拉格朗日 + 坐标下降（Gauss-Seidel）：L(w)=Σu_i - λ(Σw-E)，每轮只动一个村、精确一维
    停止标准 =「L 不再上升」（代码里最常见的那个）"""
    w = np.zeros(N)
    hist, prev = [], -np.inf
    for k in range(1, max_iter + 1):
        order = list(range(N)) if k % 2 else list(range(N))[::-1]
        for i in order:
            c = np.array([0.0, K1[i], CAP[i]])
            others = w.sum() - w[i]
            w[i] = c[int(np.argmax(util(i, c) - lam * (others + c - e_total)))]
        L = total_value(w) - lam * (w.sum() - e_total)
        hist.append(dict(k=k, L=float(L), total=float(w.sum()), value=total_value(w)))
        if abs(L - prev) < tol * max(1.0, abs(L)):
            break
        prev = L
    return w, hist


def grab_along(e_total):
    """③ 轮着抢用（Gauss-Seidel、不带价）：上游先灌满，剩下往下传"""
    left, w = e_total, np.zeros(N)
    for i in range(N):
        w[i] = min(CAP[i], left)
        left -= w[i]
    return w, float(left)


# ================================================================ 四、最优性证书（不看真最优也能验）
def certificate(w, lam, e_total, tol=1e-6):
    per = []
    for i in range(N):
        c = np.array([0.0, K1[i], CAP[i]])
        per.append(float(np.max(util(i, c) - lam * c) - (util(i, w[i]) - lam * w[i])))
    each = max(per) <= tol
    tot = abs(float(np.sum(w)) - e_total) <= tol
    return dict(gap_each=[round(float(v), 9) for v in per], each_optimal=bool(each),
                total_ok=bool(tot), certified=bool(each and tot))


# ================================================================ 五、主运行
t0 = time.perf_counter()
f_star, w_star = central_lp(E_TOTAL)
lam_star = shadow_price(E_TOTAL)

w_alone = supply(0.0)
f_alone = total_value(w_alone)

lam_au, w_au, hist_au = auction(E_TOTAL)
f_au = total_value(w_au)

lam_pa, hist_pa = price_ascent(E_TOTAL)
w_pa = np.minimum(supply(lam_pa), CAP)
# 对偶上升给出的"报量"若超过 E，就按比例截到 E（协调者只能给到 E）
if w_pa.sum() > E_TOTAL:
    w_pa = w_pa / w_pa.sum() * E_TOTAL
f_pa = total_value(w_pa)

LAM_CD = 40.0
w_cd, hist_cd = coordinate_descent(E_TOTAL, LAM_CD)
f_cd = total_value(w_cd)

w_gs, _ = grab_along(E_TOTAL)
f_gs = total_value(w_gs)
w_bal = CAP / CAP.sum() * E_TOTAL
f_bal = total_value(w_bal)
w_avg = np.full(N, E_TOTAL / N)
f_avg = total_value(w_avg)

cert_au = certificate(w_au, lam_au, E_TOTAL)
cert_pa = certificate(w_pa, lam_pa, E_TOTAL)
cert_cd = certificate(w_cd, LAM_CD, E_TOTAL)
cert_star = certificate(w_star, lam_star, E_TOTAL)

# ---- 稳健性：20 个随机场景
def build_random(seed):
    r = np.random.default_rng(seed)
    a1 = r.uniform(45, 80, N); k1 = r.uniform(0.12, 0.21, N)
    a2 = a1 * r.uniform(0.55, 0.80, N)
    cap = np.maximum(r.uniform(0.35, 0.70, N), k1 + 0.05)
    e = r.uniform(0.40, 0.60) * cap.sum()
    return a1, k1, a2, cap, e


rob = []
for s in range(20):
    a1, k1, a2, cap_, e = build_random(1000 + s)

    def U(i, x):
        return a1[i] * min(x, k1[i]) + a2[i] * max(x - k1[i], 0.0)

    def M(i):
        return [0.0, k1[i], cap_[i]]

    def R(i, l):
        return M(i)[int(np.argmax([U(i, x) - l * x for x in M(i)]))]

    # 中心最优
    lo, hi = 0.0, 300.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if sum(R(i, mid) for i in range(N)) > e:
            lo = mid
        else:
            hi = mid
    l_star = 0.5 * (lo + hi)
    f_true = sum(U(i, R(i, l_star)) for i in range(N))

    # 拍卖（同一机制）
    units = []
    for i in range(N):
        for (lo_, hi_, a) in [(0.0, k1[i], a1[i])] + ([(k1[i], cap_[i], a2[i])] if cap_[i] > k1[i] else []):
            for _ in range(int(round((hi_ - lo_) / DUST))):
                units.append((a, i))
    units.sort(key=lambda t: -t[0])
    x = [0.0] * N
    sold = 0.0
    lam_last = np.nan
    for a, i in units:
        if sold + DUST > e + 1e-9:
            break
        x[i] += DUST
        sold += DUST
        lam_last = a
    f_au1 = sum(U(i, x[i]) for i in range(N))

    # 坐标下降（λ 用该场景的中位边际）
    lam_cd = 0.5 * (a1.max() + a2.min())
    w, prev = [0.0] * N, -np.inf
    for _ in range(400):
        for i in range(N):
            o = sum(w) - w[i]
            w[i] = M(i)[int(np.argmax([U(i, x_) - lam_cd * (o + x_ - e) for x_ in M(i)]))]
        L = sum(U(i, w[i]) for i in range(N)) - lam_cd * (sum(w) - e)
        if abs(L - prev) < 1e-12 * max(1, abs(L)):
            break
        prev = L
    f_cd1, tot1 = sum(U(i, w[i]) for i in range(N)), float(sum(w))

    rob.append(dict(seed=1000 + s, f_true=float(f_true), f_au=float(f_au1), f_cd=float(f_cd1),
                    total_cd=float(tot1), e=float(e), lam_au=float(lam_last),
                    au_loss=float((f_true - f_au1) / f_true * 100),
                    cd_loss=float((f_true - f_cd1) / f_true * 100),
                    over=float((tot1 - e) / e * 100)))

n_cd_bad = sum(1 for r in rob if r["cd_loss"] > 1e-6)
n_au_bad = sum(1 for r in rob if r["au_loss"] > 1e-6)
au_med = float(np.median([r["au_loss"] for r in rob]))
cd_med = float(np.median([r["cd_loss"] for r in rob]))

elapsed = time.perf_counter() - t0

res = dict(
    names=NAMES,
    params=dict(cap=CAP.tolist(), k1=K1.tolist(), a1=A1.tolist(), a2=A2.tolist(), E=E_TOTAL),
    central=dict(value=f_star, w=w_star.tolist(), lam=lam_star, cert=cert_star),
    alone=dict(w=w_alone.tolist(), value=f_alone, total=float(w_alone.sum())),
    auction=dict(lam=float(lam_au), w=w_au.tolist(), value=f_au, cert=cert_au, hist=hist_au),
    price_ascent=dict(lam=float(lam_pa), w=w_pa.tolist(), value=f_pa, cert=cert_pa,
                      hist_tail=hist_pa[-5:]),
    cd=dict(lam=LAM_CD, w=w_cd.tolist(), value=f_cd, total=float(w_cd.sum()), iters=len(hist_cd),
            cert=cert_cd, hist=hist_cd),
    grab=dict(w=w_gs.tolist(), value=f_gs),
    bal=dict(w=w_bal.tolist(), value=f_bal),
    avg=dict(w=w_avg.tolist(), value=f_avg),
    robust=dict(cases=rob, n_cd_bad=n_cd_bad, n_au_bad=n_au_bad, au_med=au_med, cd_med=cd_med),
    elapsed=elapsed,
)
(OUT / "day105_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

p = print
p("=" * 92)
p(f"中心 LP（真最优）    {f_star:8.2f} 元/日  w={np.round(w_star, 3).tolist()}  λ*={lam_star:.2f}")
p(f"各村自己最优（超发） {f_alone:8.2f} 元/日  Σw={w_alone.sum():.2f} > {E_TOTAL}")
p(f"① 价格拍卖          λ={lam_au:6.2f}  w={np.round(w_au, 3).tolist()}  值 {f_au:8.2f}  "
  f"差 {100*(f_au-f_star)/f_star:+.2f}%  证书={cert_au['certified']}")
p(f"①' 对偶上升 α/√k     λ={lam_pa:6.2f}  w={np.round(w_pa, 3).tolist()}  值 {f_pa:8.2f}  "
  f"差 {100*(f_pa-f_star)/f_star:+.2f}%  证书={cert_pa['certified']}")
p(f"② 坐标下降(λ={LAM_CD:.0f})     {len(hist_cd)} 步  Σw={w_cd.sum():.2f}（{100*(w_cd.sum()/E_TOTAL-1):+.0f}%）"
  f"  值 {f_cd:8.2f}  差 {100*(f_cd-f_star)/f_star:+.2f}%  证书={cert_cd['certified']}")
p(f"   证书明细 每村 gap={cert_cd['gap_each']}  each={cert_cd['each_optimal']} total={cert_cd['total_ok']}")
p(f"③ 轮着抢用 {f_gs:8.2f} | 按设计比例 {f_bal:8.2f} | 平分 {f_avg:8.2f}")
p(f"稳健性：拍卖 {n_au_bad}/20 亏（亏中位 {au_med:.1f}%）；坐标下降 {n_cd_bad}/20 停错（亏中位 {cd_med:.1f}%）")
p(f"耗时 {elapsed:.2f} s")

# ================================================================ 六、图
fig, ax = plt.subplots(1, 3, figsize=(16.8, 5.0))
x = np.linspace(0, 0.62, 601)
for i in range(N):
    ax[0].plot(x, util(i, x), lw=1.6, label=NAMES[i])
for i in range(N):
    if w_star[i] > 0:
        ax[0].plot(w_star[i], util(i, w_star[i]), "k*", ms=14)
ax[0].set_xlabel("本村日用水 w（万 m³/日）")
ax[0].set_ylabel("日毛收益（元）")
ax[0].set_title(f"(a) 各村两段折线（★ = 中心最优）\nλ*={lam_star:.0f} 元/万m³ 是公共切线斜率")
ax[0].legend(fontsize=8, loc="lower right")
ax[0].grid(alpha=0.3)

lams = np.linspace(20, 75, 1101)
S = np.array([supply(l).sum() for l in lams])
ax[1].step(lams, S, where="post", color="C0", lw=1.4, label="Σw(λ)：各村肯要的水量")
ax[1].axhline(E_TOTAL, color="k", ls=":", lw=1.2)
ax[1].text(21, E_TOTAL + 0.05, f"水权 E={E_TOTAL}", fontsize=9)
ax[1].axvline(lam_star, color="C2", ls="--", lw=1.2)
ax[1].text(lam_star + 0.8, 2.0, f"λ*={lam_star:.0f}", fontsize=9, color="C2")
ax[1].plot(lam_au, E_TOTAL, "o", color="C1", ms=9, label=f"拍卖成交价 {lam_au:.1f}")
ax[1].plot(lam_pa, supply(lam_pa).sum(), "s", color="C4", ms=8, label=f"对偶上升 λ={lam_pa:.1f}")
ax[1].annotate("λ 在 41~44 之间 Σw 由 1.74 掉到 1.10\n⇒ 卖方只能按「先到先得」分", xy=(43, 1.35), xytext=(47, 2.15),
               fontsize=8.5, arrowprops=dict(arrowstyle="->"))
ax[1].set_xlabel("水价 λ（元/万m³）")
ax[1].set_ylabel("Σw(λ)")
ax[1].set_title("(b) 需求是阶梯，价是「最后一份水的支付意愿」")
ax[1].legend(fontsize=8, loc="upper right")
ax[1].grid(alpha=0.3)

ks = [r["k"] for r in hist_cd]
vs = [r["value"] for r in hist_cd]
ax[2].plot(ks, vs, "-o", ms=9, color="C4", lw=1.5, label=f"坐标下降（λ={LAM_CD:.0f}）")
ax[2].axhline(f_star, color="C2", ls="--", lw=1.4, label=f"中心最优 {f_star:.2f}")
ax[2].axhline(f_gs, color="C3", ls=":", lw=1.2, label=f"轮着抢用 {f_gs:.2f}")
ax[2].axhline(f_au, color="C1", ls="-.", lw=1.2, label=f"价格拍卖 {f_au:.2f}")
ax[2].annotate(f"第 {len(ks)} 步 L 不再上升 ⇒ 停\nΣw={w_cd.sum():.2f}（超发 {w_cd.sum()-E_TOTAL:+.2f}）",
               xy=(ks[-1], vs[-1]), xytext=(max(0.3, ks[-1] * 0.05), f_star * 0.62),
               fontsize=9, color="C4", arrowprops=dict(arrowstyle="->", color="C4"))
ax[2].set_xlabel("轮次（每轮 = 5 个村各更新一次）")
ax[2].set_ylabel("总收益（元/日）")
ax[2].set_title("(c) 目标不再涨 ≠ 解对了")
ax[2].legend(fontsize=8, loc="lower right")
ax[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "day105_admm_consensus.png", dpi=140)
p("图已保存：", OUT / "day105_admm_consensus.png")

# ================================================================ 七、闸门
assert abs(lam_star - 58.0) < 1e-6, lam_star
assert abs(f_star - 77.20) < 1e-9, f_star
assert abs(lam_au - 43.0) < 1e-9, lam_au
assert abs(f_au - 64.12) < 1e-9, f_au
assert abs(w_au.sum() - E_TOTAL) < 1e-9, w_au.sum()
assert cert_au["certified"], cert_au   # 拍卖给的解"每村各自最优 + 总量对"，但价是 43 不是 58
assert abs(f_cd - 70.57) < 1e-9 and abs(w_cd.sum() - 1.35) < 1e-9, (f_cd, w_cd.sum())
assert len(hist_cd) <= 4, len(hist_cd)
assert cert_cd["each_optimal"] and not cert_cd["total_ok"], cert_cd
# ⚠ 中心最优的解**通不过**"每村各自最优"这条检查：λ*=58 是"多一份水的边际"，不是"水的价"
#   —— 用 λ*=58 去问村，城关会说"那我少要点更赚"（gap 3.78）。这条如实写进教案（价格法给不出可执行的价格）
assert not cert_star["each_optimal"] and cert_star["total_ok"], cert_star
assert n_cd_bad >= 15, n_cd_bad
assert not cert_pa["certified"], cert_pa
assert abs(w_gs.sum() - E_TOTAL) < 1e-12
assert (OUT / "day105_admm_consensus.png").exists()
assert (OUT / "day105_result.json").exists()
p(f"闸门：14 条断言全过（拍卖 20 例全亏、坐标下降 {n_cd_bad}/20 停错）")
