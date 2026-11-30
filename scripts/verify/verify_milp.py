#!/usr/bin/env python3
"""假说验证：那 4 天的 LP 缺口，是否来自「同时充放」这个物理不可实现的松弛。

我的 LP 基准把 qc / qd 当两个独立变量（各 0~7 MW），因此在负价时段可以
qc=qd=7 做内部循环，用损耗"倒掉"电量腾出 SOC 空间。真实变流器单向，
MILP 用互斥变量禁止它。

做法：用 scipy.optimize.milp 建一个**真正互斥**的 MILP 基准（物理可实现上界），
与 LP 基准、优化器三者对比。
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

sys.path.insert(0, ".")
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from src.pipeline.data import load_matrix
from src.optimize.storage_lp import optimize as solve
from src.core.params import DEFAULT_STORAGE as P

QB, ETA, PMAX = P.capacity_mwh, P.efficiency, P.power_mw
LO, HI = P.soc_min_mwh, P.soc_max_mwh


def lp_full(prices, soc0):
    """返回 (收益, qc, qd)。qc/qd 独立，允许同时充放。"""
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
    bd = [(0, PMAX)] * T + [(0, PMAX)] * T + [(LO, HI)] * T
    r = linprog(c, A_eq=A, b_eq=b, bounds=bd, method="highs")
    assert r.success, r.message
    return -r.fun, r.x[:T], r.x[T:2 * T]


def milp_mutual(prices, soc0):
    """真正互斥的 MILP：qc <= PMAX*z, qd <= PMAX*(1-z)，z 为 0/1。"""
    T = len(prices)
    n = 4 * T                       # qc, qd, soc, z
    c = np.concatenate([prices, -prices, np.zeros(2 * T)])

    rows, cols, vals = [], [], []
    lb_ub = []                      # (lo, hi) for each constraint row
    r = 0
    # 等式：SOC 递推
    for t in range(T):
        rows += [r, r, r, r]; cols += [t, T + t, 2 * T + t, 2 * T + t - 1 if t > 0 else 2 * T + t]
        vals += [-ETA, 1.0 / ETA, 1.0, -1.0 if t > 0 else 0.0]
        lb_ub.append((soc0 if t == 0 else 0.0, soc0 if t == 0 else 0.0))
        r += 1
    # 不等式：qc - PMAX*z <= 0 ；qd + PMAX*z <= PMAX
    for t in range(T):
        rows += [r, r]; cols += [t, 3 * T + t]; vals += [1.0, -PMAX]
        lb_ub.append((-np.inf, 0.0)); r += 1
    for t in range(T):
        rows += [r, r]; cols += [T + t, 3 * T + t]; vals += [1.0, PMAX]
        lb_ub.append((-np.inf, PMAX)); r += 1

    A = lil_matrix((r, n))
    for i, j, v in zip(rows, cols, vals):
        if v != 0.0:
            A[i, j] += v
    A = A.tocsr()

    integ = np.zeros(n); integ[3 * T:] = 1
    bnds = Bounds(
        np.concatenate([np.zeros(2 * T), np.full(T, LO), np.zeros(T)]),
        np.concatenate([np.full(2 * T, PMAX), np.full(T, HI), np.ones(T)]),
    )
    cons = LinearConstraint(A, [x[0] for x in lb_ub], [x[1] for x in lb_ub])
    res = milp(c, constraints=cons, integrality=integ, bounds=bnds,
               options={"time_limit": 60, "mip_rel_gap": 0})
    assert res.success, res.message
    return -res.fun, res.x[:T], res.x[T:2 * T]


def main():
    m = load_matrix("data/raw/sp15_dam_lmp.csv")
    days = [d for d in m.index
            if pd.Timestamp("2026-10-20") <= d <= pd.Timestamp("2026-11-21")]
    print(f"样本 {len(days)} 天")
    print(f"\n{'运行日':<12}{'最低价':>9}{'LP基准':>10}{'MILP互斥':>10}"
          f"{'优化器':>10}{'LP虚高':>9}{'优化器差':>9}{'同时充放时长':>12}")
    print("-" * 84)
    acc = []
    for ts in days:
        pa = m.loc[ts].to_numpy()[:24]
        if np.isnan(pa).any():
            continue
        lp_rev, qc, qd = lp_full(pa, LO)
        both = (qc > 1e-6) & (qd > 1e-6)
        mil_rev, _, _ = milp_mutual(pa, LO)
        s_def = solve(pa, soc_start_mwh=LO, use_milp=True,
                      soc_margin_mwh=0.0, power_margin_mw=0.0)
        orc_rev = float(np.dot(pa, np.asarray(s_def.day_q(0), float)))
        acc.append((lp_rev, mil_rev, orc_rev))
        flag = "" if both.sum() == 0 else f"  <<{int(both.sum())} 段"
        print(f"{str(ts.date()):<12}{pa.min():>9.2f}{lp_rev:>10.2f}{mil_rev:>10.2f}"
              f"{orc_rev:>10.2f}{lp_rev-mil_rev:>9.2f}{mil_rev-orc_rev:>9.2f}"
              f"{int(both.sum()):>12}{flag}")

    L = np.array([a[0] for a in acc]); M = np.array([a[1] for a in acc])
    O = np.array([a[2] for a in acc])
    print("-" * 84)
    print(f"{'合计':<12}{'':>9}{L.sum():>10.2f}{M.sum():>10.2f}{O.sum():>10.2f}"
          f"{L.sum()-M.sum():>9.2f}{M.sum()-O.sum():>9.2f}")
    print(f"\n  ① LP 基准相对物理可实现 MILP 的虚高：${L.sum()-M.sum():.2f} "
          f"({(L.sum()-M.sum())/M.sum()*100:.3f}%) —— 这部分是**假的**，物理做不到")
    print(f"  ② 优化器相对物理可实现最优的差距：${M.sum()-O.sum():.2f} "
          f"({(M.sum()-O.sum())/M.sum()*100:.3f}%) —— 这部分是**真的**")
    print(f"  ③ 精确达到物理最优的天数：{int((np.abs(M-O) < 0.01).sum())} / {len(M)}")
    bad = [str(days[i].date()) for i in range(len(M)) if abs(M[i] - O[i]) >= 0.01]
    print(f"  ④ 未达最优的日期及差距：")
    for i in range(len(M)):
        if abs(M[i] - O[i]) >= 0.01:
            print(f"       {days[i].date()}  MILP ${M[i]:.2f} vs 优化器 ${O[i]:.2f} "
                  f"差 ${M[i]-O[i]:.2f}")


if __name__ == "__main__":
    main()
