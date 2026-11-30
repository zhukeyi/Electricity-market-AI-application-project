#!/usr/bin/env python3
"""纯算法能力验证：不依赖任何历史提交文件，直接用真实价格喂优化器。

目的：回答「优化器本身是否达到最优」——把预测误差和旧代码干扰全部排除。
对最近 N 个完整运行日，比较：
  LP 全局最优            （独立实现，qc/qd 拆分，无近似）
  优化器 默认参数          （soc_margin=0.01, power_margin=0.01）
  优化器 裕量归零          （soc_margin=0,   power_margin=0）
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

sys.path.insert(0, ".")
from scipy.optimize import linprog
from src.pipeline.data import load_matrix
from src.optimize.storage_lp import optimize as solve
from src.core.params import DEFAULT_STORAGE as P

QB, ETA, PMAX = P.capacity_mwh, P.efficiency, P.power_mw
LO, HI = P.soc_min_mwh, P.soc_max_mwh


def lp_opt(prices, soc0, lo=LO, hi=HI, pmax=PMAX):
    T = len(prices)
    n = 3 * T
    c = np.concatenate([prices, -prices, np.zeros(T)])
    A = np.zeros((T, n)); b = np.zeros(T)
    for t in range(T):
        A[t, 2 * T + t] = 1.0
        if t > 0:
            A[t, 2 * T + t - 1] = -1.0
        A[t, t] = -ETA
        A[t, T + t] = 1.0 / ETA
        b[t] = soc0 if t == 0 else 0.0
    bd = [(0, pmax)] * T + [(0, pmax)] * T + [(lo, hi)] * T
    r = linprog(c, A_eq=A, b_eq=b, bounds=bd, method="highs")
    assert r.success, r.message
    return -r.fun


def soc_traj(q, soc0):
    return soc0 + np.cumsum(np.where(np.asarray(q) < 0, -np.asarray(q) * ETA,
                                     -np.asarray(q) / ETA))


def main():
    m = load_matrix("data/raw/sp15_dam_lmp.csv")
    days = [d for d in m.index if pd.Timestamp("2026-10-20") <= d <= pd.Timestamp("2026-11-21")]
    print(f"样本 {len(days)} 天：{days[0].date()} ~ {days[-1].date()}")
    print(f"\n{'运行日':<12}{'LP最优':>10}{'默认参数':>10}{'裕量归零':>10}"
          f"{'默认损失':>10}{'归零损失':>10}{'默认SOC压线':>12}")
    print("-" * 76)
    rows = []
    for ts in days:
        pa = m.loc[ts].to_numpy()[:24]
        if np.isnan(pa).any():
            continue
        opt = lp_opt(pa, LO)
        s_def = solve(pa, soc_start_mwh=LO, use_milp=True)
        q_def = np.asarray(s_def.day_q(0), float)
        def_rev = float(np.dot(pa, q_def))
        s_zer = solve(pa, soc_start_mwh=LO, use_milp=True,
                      soc_margin_mwh=0.0, power_margin_mw=0.0)
        q_zer = np.asarray(s_zer.day_q(0), float)
        zer_rev = float(np.dot(pa, q_zer))
        tr = soc_traj(q_def, LO)
        margin = min(HI - tr.max(), tr.min() - LO)
        rows.append((opt, def_rev, zer_rev))
        print(f"{str(ts.date()):<12}{opt:>10.2f}{def_rev:>10.2f}{zer_rev:>10.2f}"
              f"{opt-def_rev:>10.2f}{opt-zer_rev:>10.2f}{margin:>12.4f}")

    O = np.array([r[0] for r in rows]); D = np.array([r[1] for r in rows])
    Z = np.array([r[2] for r in rows])
    print("-" * 76)
    print(f"{'合计':<12}{O.sum():>10.2f}{D.sum():>10.2f}{Z.sum():>10.2f}"
          f"{O.sum()-D.sum():>10.2f}{O.sum()-Z.sum():>10.2f}")
    print(f"{'占比':<12}{'':>10}{'':>10}{'':>10}"
          f"{(O.sum()-D.sum())/O.sum()*100:>9.3f}%{(O.sum()-Z.sum())/O.sum()*100:>9.3f}%")
    print(f"\n  默认参数下：平均每日损失 ${np.mean(O-D):.2f}，最差 ${np.max(O-D):.2f}，"
          f"最好 ${np.min(O-D):.2f}")
    print(f"  裕量归零后：平均每日损失 ${np.mean(O-Z):.4f}，最差 ${np.max(O-Z):.4f}")
    print(f"  完全达到最优的天数（裕量归零）：{int((O-Z < 0.01).sum())} / {len(O)}")


if __name__ == "__main__":
    main()
