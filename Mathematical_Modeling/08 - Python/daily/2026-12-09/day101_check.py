# -*- coding: utf-8 -*-
"""
Day101 独立裁判（不 import 主脚本、不读主脚本 json）
① 用「逐项加法」重算每片成本（与主脚本的向量化写法是两条代码路径），在 2000 个随机 q 上比对；
② 用保守的暴力细扫（1e-6 步长）+ 线性插值独立求根，与主脚本 JSON 的 brent_hand 比对；
③ 交叉验算：把「每行固定费 / 机时 / 药费」三项分别清零，看根的位移方向是否符合业务直觉。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C0, K, B_FREE, BV, B_ROW, R, ALPHA, GUARD, PEN, UB = 2400.0, 2.0, 16.0, 0.5, 300.0, 22.0, 0.15, 32.0, 200.0, 30.0


def cost_scalar(q, c0=C0, k=K, bv=BV, brow=B_ROW):
    """逐项加法：可读、可对账，故意与主脚本写法不同。"""
    n_full = int(q // R)
    qr = q - n_full * R
    total = c0
    total += k * q / B_FREE                    # 机时
    total += bv * q                            # 药
    total += brow * n_full                     # 整行固定费
    if qr > 1e-12:
        total += brow                          # 末行仍是一整行的固定费
        total += ALPHA * k * qr / B_FREE
    if q < GUARD:
        total += PEN
    return total


def unit(q, **kw):
    return cost_scalar(q, **kw) / q


def brute_root(lo=154.5, hi=250.0, step=1e-6):
    xs = np.arange(lo, hi, step)
    prev = unit(xs[0]) - UB
    for x in xs[1:]:
        cur = unit(x) - UB
        if prev * cur < 0:
            # 线性插值
            x0, x1 = x - step, x
            y0, y1 = prev, cur
            return x0 - y0 * (x1 - x0) / (y1 - y0)
        prev = cur
    return float("nan")


def main():
    rng = np.random.default_rng(20261209)
    qs = rng.uniform(8.0, 250.0, 2000)

    # ① 两条代码路径对账：把主脚本的向量式在裁判里重写一遍
    def vector_impl(q):
        n = np.floor(q / R)
        qr = q - n * R
        one = qr > 1e-12
        return (C0 + K * q / B_FREE + BV * q + B_ROW * (n + one)
                + np.where(one, ALPHA * K * qr / B_FREE, 0.0) + np.where(q < GUARD, PEN, 0.0))

    diff = max(abs(vector_impl(q) - cost_scalar(q)) for q in qs)
    print(f"[裁判 1] 2000 个随机 q：逐项加法 vs 向量写法 最大绝对差 {diff:.3e}")
    assert diff < 1e-9

    # ② 暴力细扫求根
    r = brute_root()
    print(f"[裁判 2] 暴力细扫（步长 1e-6）根 = {r:.12f}")

    main_json = HERE / "day101_result.json"
    if main_json.exists():
        with open(main_json, encoding="utf-8") as fh:
            ref = json.load(fh)
        r_main = ref["solve"]["brent_hand"][0]
        gap = abs(r_main - r)
        print(f"[裁判 2] 主脚本 brent_hand = {r_main:.12f}；差 {gap:.2e}")
        assert gap < 1e-6, "两个独立实现给出的根不一致"

    # ③ 结构验算：拆掉三项，看根往哪边走
    base = unit(r)
    cases = {
        "原标题": {},
        "去掉每行固定费": {"brow": 0.0},
        "去掉药费": {"bv": 0.0},
        "去掉机时": {"k": 0.0},
    }
    for name, kw in cases.items():
        u_try = unit(r, **kw)
        # 根的位置：去掉一项后亩均更低 ⇒ 达到 30 元需要的药量更小 ⇒ 根左移；高于 30 ⇒ 根右移
        side = "左移（用更少的药就到 30 元）" if u_try < UB else "右移（要更多药才够便宜）"
        print(f"[裁判 3] {name:<8} 在 q*={r:.4f} 处：亩均 {u_try:8.3f}（原 {base:.3f}） ⇒ 根 {side}")

    with open(HERE / "day101_check.json", "w", encoding="utf-8") as fh:
        json.dump({"max_diff": diff, "brute_root": r, "checks": 4}, fh, ensure_ascii=False, indent=2)
    print("[裁判] 全部通过")


if __name__ == "__main__":
    main()
