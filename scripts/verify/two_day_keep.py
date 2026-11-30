"""两日联合 MILP：把「留多少电到次日」作为显式参数，算真实的两日总账。

背景：赛期每天早高峰都是全天最贵，但电池从 5% 起步无电可放。
疑问：如果前一天留一部分电过夜，能否吃到早高峰？代价是什么？

方法：48 小时联合优化（D 日 + D+1 日），用**实际价**结算（完美预见上限口径）。
约束 D 日末 SOC >= soc_min + x（x = 留电量，存储侧 MWh），其余时段照常。
这排除了"预测误差"的干扰，只看物理与效率本身。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

sys.path.insert(0, ".")
from src.core.params import DEFAULT_STORAGE as S  # noqa: E402
from src.pipeline.data import load_matrix  # noqa: E402

ETA = S.efficiency
PMAX = S.power_mw
LO = S.soc_min_mwh
HI = S.soc_max_mwh
SOC0 = S.soc_init_mwh


def _soc_matrix(n: int) -> sp.csr_matrix:
    """累计矩阵：soc_{t+1} = soc0 - Σ_{s<=t} Qd_s/η + Σ_{s<=t} Qc_s·η。"""
    return sp.csr_matrix(np.tril(np.ones((n, n))))


def solve_two_days(prices: np.ndarray, keep_mwh: float, soc0: float = SOC0) -> tuple[float, np.ndarray]:
    """48 小时联合优化，D 日末至少留 keep_mwh（存储侧）。返回两日总收益与曲线。"""
    n = 48
    L = _soc_matrix(n)
    zero = sp.csr_matrix((n, n))

    # 变量 [Qd(n), Qc(n), z(n)]
    c = np.concatenate([-prices, prices, np.zeros(n)])

    A_hi = sp.hstack([-L / ETA, L * ETA, zero], format="csr")
    b_hi = np.full(n, HI - soc0)
    A_lo = sp.hstack([L / ETA, -L * ETA, zero], format="csr")
    lo_t = np.full(n, LO)
    lo_t[23] = LO + keep_mwh          # 仅约束 D 日末（第 24 段）
    b_lo = soc0 - lo_t

    I = sp.identity(n, format="csr")
    A_mx = sp.vstack([
        sp.hstack([I, zero, -PMAX * I]),
        sp.hstack([zero, I, PMAX * I]),
    ], format="csr")

    A_ub = sp.vstack([A_hi, A_lo, A_mx], format="csr")
    b_ub = np.concatenate([b_hi, b_lo, np.zeros(n), np.full(n, PMAX)])

    lb = np.concatenate([np.zeros(2 * n), np.zeros(n)])
    ub = np.concatenate([np.full(2 * n, PMAX), np.ones(n)])
    integ = np.concatenate([np.zeros(2 * n), np.ones(n)])

    r = milp(c=c, constraints=[LinearConstraint(A_ub, -np.inf, b_ub)],
             integrality=integ, bounds=Bounds(lb, ub),
             options={"time_limit": 60, "mip_rel_gap": 1e-6})
    if r.x is None:
        return float("nan"), np.zeros(n)
    qd, qc = r.x[:n], r.x[n:2 * n]
    q = qd - qc
    return float(np.dot(prices, q)), q


def main() -> None:
    w = load_matrix("data/raw/sp15_dam_lmp.csv")
    w.index = pd.to_datetime(w.index)
    days = [d for d in w.index if d >= pd.Timestamp("2025-01-01")]
    pairs = []
    for i in range(len(days) - 1):
        a, b = days[i], days[i + 1]
        va = w.loc[a].to_numpy(float)
        vb = w.loc[b].to_numpy(float)
        if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
            continue
        pairs.append((a, va, vb))
    print(f"两日窗口 {len(pairs)} 个（2025-01 起，完美预见口径）\n")

    keeps = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    curve = {}
    for k in keeps:
        tot = []
        for _, va, vb in pairs:
            prices = np.concatenate([va, vb])
            r, _ = solve_two_days(prices, k)
            if np.isfinite(r):
                tot.append(r)
        curve[k] = np.array(tot)

    base = curve[0.0]
    print(f"{'留电量(MWh)':>10s} {'两日均值$':>11s} {'对清空$':>9s} {'胜出比例':>8s} {'最差窗口$':>10s}")
    for k in keeps:
        r = curve[k]
        n = min(len(r), len(base))
        d = r[:n] - base[:n]
        print(f"{k:10.1f} {r.mean():11.2f} {d.mean():+9.2f} {(d > 1e-6).mean() * 100:7.0f}% {d.min():+10.2f}")

    print("\n【分位数】留电 2 / 4 MWh 相对清空的差异分布")
    for k in (2.0, 4.0):
        d = curve[k] - base
        print(f"  留 {k:.0f} MWh: 均值 {d.mean():+.2f} | P10 {np.percentile(d, 10):+.1f} | "
              f"P50 {np.percentile(d, 50):+.1f} | P90 {np.percentile(d, 90):+.1f}")

    # 早段/晚段价比的保本检验
    print("\n【保本线检验】留电到次日早段卖，需 p_早/p_晚 > 1/η² = %.3f" % (1 / ETA ** 2))
    ratios = []
    for a, va, vb in pairs:
        ratios.append(vb[:8].max() / va[16:24].mean())
    ratios = np.array(ratios)
    print(f"  实际比值：中位 {np.median(ratios):.2f} | 超 1.384 的窗口 {(ratios > 1 / ETA ** 2).mean() * 100:.0f}%")

    # 赛期 8 天
    print("\n【赛期 8 天】早段峰值 / 晚段均值")
    for d in [x for x in w.index if x >= pd.Timestamp("2026-11-23") and x <= pd.Timestamp("2026-11-29")]:
        v = w.loc[d].to_numpy(float)
        r = v[:8].max() / v[16:24].mean()
        print(f"  {d.date()}  早峰 ${v[:8].max():6.2f} / 晚段均 ${v[16:24].mean():6.2f} = {r:.2f}"
              f"  {'达标' if r > 1 / ETA ** 2 else '不达保本'}")


if __name__ == "__main__":
    main()
