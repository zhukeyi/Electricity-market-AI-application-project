"""终值回测：单日优化（V=0） vs 单日优化 + 终值项。

动机
----
现行优化器每天把电清空（末日不约束、其余日隐含 V=0）。但赛场上反复出现
「早高峰是全天最高价、而电池在早上是空的」。若给末态 SOC 一个价值 λ，
优化器会在「今天卖」与「留到明天卖」之间做比较。

模型
----
    max  Σ p_t·Q_t + λ·SOC_T
    SOC_T = soc0 − Σ Qd/η + Σ Qc·η

等价于把放电价降为 (p − λ/η)、把充电价升为 (p − λ·η)：

    max  Σ (p_t − λ/η)·Qd_t − Σ (p_t − λ·η)·Qc_t

λ 的取值（只用 D−1 及之前的数据，严格无穿越）
  - zero          : λ = 0（现行）
  - morn024       : λ = η × 当日早段(HR1-8)预测最高价
  - morn06        : λ = η × 0.6 × 早段最高价（保守）
  - daymax        : λ = η × 当日全天预测最高价

评测
----
逐日滚动，SOC 链连续传递，用**实际价**结算。输出：总收益、日均、日收益标准差、
留电天数占比、最差日。分数层面不直接可比（μ/σ 事后才知），故只报经济量与波动。

用法：.venv/bin/python scripts/verify/backtest_terminal.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.params import DEFAULT_STORAGE as S
from src.forecast.baseline import PriceForecaster
from src.pipeline.data import load_matrix
from src.validate.feasibility import replay_soc, revenue, validate_dispatch

ETA = S.efficiency
PMAX = S.power_mw - 0.001          # 与生产一致：留 0.001 MW 裕量
SOC_LO = S.soc_min_mwh + 0.01      # 0.710
SOC_HI = S.soc_max_mwh - 0.01      # 13.290


def solve_day(prices: np.ndarray, soc0: float, lam: float) -> np.ndarray:
    """单日 MILP，带终值 λ（$/MWh 存储）。返回两位小数的净出力曲线。"""
    n = 24
    p = np.asarray(prices, float)
    p_d = p - lam / ETA            # 放电的有效价
    p_c = p - lam * ETA            # 充电的有效价
    c = np.concatenate([-p_d, p_c, np.zeros(n)])
    L = sp.csr_matrix(sp.tril(np.ones((n, n))))
    z = sp.csr_matrix((n, n))
    A_hi = sp.hstack([-L / ETA, L * ETA, z], format="csr")
    A_lo = sp.hstack([L / ETA, -L * ETA, z], format="csr")
    # soc0 可能低于 SOC_LO（量化漂移），此时下限约束改为「不得低于硬下限」
    lo = min(SOC_LO, soc0)
    b_hi = np.full(n, SOC_HI - soc0)
    b_lo = np.full(n, soc0 - lo)
    I = sp.identity(n, format="csr")
    A_mx = sp.vstack([
        sp.hstack([I, z, -PMAX * I]),
        sp.hstack([z, I, PMAX * I]),
    ], format="csr")
    A_ub = sp.vstack([A_hi, A_lo, A_mx], format="csr")
    b_ub = np.concatenate([b_hi, b_lo, np.zeros(n), np.full(n, PMAX)])
    lb = np.concatenate([np.zeros(2 * n), np.zeros(n)])
    ub = np.concatenate([np.full(2 * n, PMAX), np.ones(n)])
    integ = np.concatenate([np.zeros(2 * n), np.ones(n)])
    res = milp(c=c, constraints=[LinearConstraint(A_ub, -np.inf, b_ub)],
               integrality=integ, bounds=Bounds(lb, ub),
               options={"time_limit": 30, "mip_rel_gap": 1e-6, "disp": False})
    if res.x is None:
        return np.zeros(n)
    x = res.x
    q = np.maximum(x[:n], 0) - np.maximum(x[n:2 * n], 0)
    q = np.round(q, 2)
    # 取整后若不可行，按 0.9 收缩直到可行（与生产 repair 同策略）
    if not validate_dispatch(q, soc0).feasible:
        for _ in range(40):
            q = np.round(q * 0.9, 2)
            if validate_dispatch(q, soc0).feasible:
                break
        else:
            q = np.zeros(n)
    return q


def lam_of(kind: str, f: np.ndarray) -> float:
    if kind == "zero":
        return 0.0
    morn = float(f[:8].max())
    if kind == "morn024":
        return ETA * morn
    if kind == "morn06":
        return ETA * 0.6 * morn
    if kind == "daymax":
        return ETA * float(f.max())
    raise ValueError(kind)


def run(w: pd.DataFrame, days: list, kind: str) -> dict:
    idx = list(w.index)
    soc = S.soc_init_mwh
    revs, hold = [], []
    for d in days:
        i = idx.index(d)
        hist = w.iloc[:i]
        f = np.asarray(PriceForecaster(method="blend").predict(hist), float)
        act = w.loc[d].to_numpy(float)
        q = solve_day(f, soc, lam_of(kind, f))
        revs.append(float(revenue(q, act)))
        hold.append(bool(float(replay_soc(q, soc)[-1]) > S.soc_min_mwh + 1.0))  # 末态显著高于下限即视为「留电」
        soc = float(replay_soc(q, soc)[-1])
        soc = max(soc, S.soc_min_mwh + 1e-6)
    r = np.array(revs)
    globals().setdefault("CURVES", {})[kind] = r
    return {"kind": kind, "total": r.sum(), "mean": r.mean(), "std": r.std(),
            "worst": r.min(), "p5": float(np.percentile(r, 5)),
            "n200": int((r < -200).sum()), "n400": int((r < -400).sum()),
            "hold_pct": np.mean(hold) * 100, "n": len(r)}


def main() -> None:
    w = load_matrix("data/raw/sp15_dam_lmp.csv")
    days = [d for d in w.index if pd.Timestamp("2025-01-01") <= d <= pd.Timestamp("2026-11-26")]
    print(f"回测区间 {days[0].date()} ~ {days[-1].date()}，共 {len(days)} 天\n")
    rows = [run(w, days, k) for k in ("zero", "morn06", "morn024", "daymax")]
    base = rows[0]["total"]
    print(f"{'策略':8s} {'总收益':>10s} {'日均':>8s} {'日std':>8s} {'最差日':>9s} {'P5':>8s} {'<-200':>6s} {'<-400':>6s} {'留电':>6s} {'对基准':>9s}")
    for r in rows:
        print(f"{r['kind']:8s} {r['total']:10,.0f} {r['mean']:8.2f} {r['std']:8.2f} "
              f"{r['worst']:9.2f} {r['p5']:8.2f} {r['n200']:6d} {r['n400']:6d} "
              f"{r['hold_pct']:5.0f}% {r['total'] - base:+9,.0f}")


def rolling14() -> None:
    """14 天滑窗：终值策略相对基准的胜负分布（与赛期天数对齐）。"""
    z = CURVES["zero"]
    print("\n14 天滑窗对比（窗口数 %d）" % (len(z) - 13))
    for k in ("morn024", "daymax"):
        d = CURVES[k]
        diff = np.array([d[i:i + 14].sum() - z[i:i + 14].sum() for i in range(len(z) - 13)])
        print(f"  {k:8s} 胜出 {np.mean(diff > 0) * 100:4.0f}% | 平均 {diff.mean():+7.0f} | "
              f"最差 {diff.min():+8.0f} | P10 {np.percentile(diff, 10):+8.0f}")


if __name__ == "__main__":
    main()
    rolling14()
