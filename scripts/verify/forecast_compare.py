"""晚段预测横向对比：6 种基线在「峰位命中」与「套利收益」上的表现。

评测口径（三组指标）：
1. 峰位：晚段 HR17–24 内，预测最高价时段与实际最高价时段的一致率；
2. 形状：晚段 7 个小时的秩相关（排序对不对，比绝对水平更重要）；
3. 经济：用统一的代理调度器（7 MW 上限、SOC 0.7–13.3、η=0.85、起始 5%）
   把预测转成充放曲线，再用**实际价**结算，比较相对「完美预见代理」的缺口。

代理调度器只做单次「先充后放」，与优化器结构一致，便于同口径比较方法优劣；
它不替代 MILP，只用于方法排序。

用法：.venv/bin/python scripts/verify/forecast_compare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.forecast.baseline import PriceForecaster
from src.pipeline.data import load_matrix

ETA = 0.85
PMAX = 7.0
CAP = 14.0
SOC_LO, SOC_HI = 0.7, 13.29        # 95% 上限留 0.01 裕量
SOC0 = 0.7
METHODS = ["persistence", "median7", "median14", "dow_median", "blend", "shape_level"]
EV_LO, EV_HI = 17, 24              # 晚段 HR17–24


def dispatch(f: np.ndarray) -> np.ndarray:
    """按预测价把「先充后放」排成一条曲线（7 MW 上限，SOC 约束）。"""
    q = np.zeros(24)
    soc = SOC0
    # 充电：只在 1–20 段里挑最便宜的，保证后面还留放电窗口
    for i in np.argsort(f)[:]:
        if i >= 20 or soc >= SOC_HI:
            break
        qc = min(PMAX, (SOC_HI - soc) / ETA)
        if qc <= 0.005:
            break
        q[i] = -qc
        soc += qc * ETA
    last = max((i for i in range(24) if q[i] < 0), default=-1)
    # 放电：充电完成之后，从最贵往前排
    for i in sorted((j for j in range(24) if j > last), key=lambda j: -f[j]):
        avail = (soc - SOC_LO) * ETA
        if avail <= 0.005:
            break
        qd = min(PMAX, avail)
        q[i] = qd
        soc -= qd / ETA
    return q


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() < 1e-9 or rb.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate(w: pd.DataFrame, days: list[pd.Timestamp], label: str) -> pd.DataFrame:
    idx_all = list(w.index)
    rows = []
    for d in days:
        i = idx_all.index(d)
        hist = w.iloc[:i]
        if len(hist) < 30:
            continue
        act = w.loc[d].to_numpy(float)
        q_pf = dispatch(act)
        rev_pf = float((q_pf * act).sum())
        for m in METHODS:
            f = np.asarray(PriceForecaster(method=m).predict(hist), float)
            if not np.all(np.isfinite(f)):
                continue
            ev_f, ev_a = f[EV_LO - 1:EV_HI], act[EV_LO - 1:EV_HI]
            hit = int(ev_f.argmax() == ev_a.argmax())
            near = int(abs(ev_f.argmax() - ev_a.argmax()) <= 1)
            q = dispatch(f)
            rows.append({
                "method": m, "hit": hit, "near": near,
                "rank": rank_corr(ev_f, ev_a),
                "rev": float((q * act).sum()), "rev_pf": rev_pf,
                "mae": float(np.abs(f - act).mean()),
                "pearson": float(np.corrcoef(f, act)[0, 1]),
            })
    df = pd.DataFrame(rows)
    g = df.groupby("method").agg(
        峰位命中=("hit", "mean"),
        位置误差1h内=("near", "mean"),
        晚段秩相关=("rank", "mean"),
        实收均值=("rev", "mean"),
        距理想=("rev", lambda s: np.nan),
        全曲线MAE=("mae", "mean"),
        全曲线相关=("pearson", "mean"),
    )
    gap = df.assign(g=df.rev_pf - df.rev).groupby("method")["g"].mean()
    g["距理想"] = gap
    g = g.loc[METHODS]
    g.index.name = "方法"
    print(f"\n=== {label}（{df.reset_index().groupby('method').size().iloc[0]} 天）===")
    out = g.copy()
    for c in ("峰位命中", "位置误差1h内"):
        out[c] = (out[c] * 100).round(0).astype(int).astype(str) + "%"
    out["晚段秩相关"] = out["晚段秩相关"].round(3)
    out["实收均值"] = out["实收均值"].round(2)
    out["距理想"] = out["距理想"].round(2)
    out["全曲线MAE"] = out["全曲线MAE"].round(2)
    out["全曲线相关"] = out["全曲线相关"].round(4)
    print(out.to_string())
    return g


def main() -> None:
    w = load_matrix("data/raw/sp15_dam_lmp.csv")
    print(f"宽表 {len(w)} 天：{w.index[0].date()} ~ {w.index[-1].date()}")

    ev_end = pd.Timestamp("2026-11-23")
    y25 = [d for d in w.index if 2025 <= d.year and d <= ev_end]
    nov = [d for d in w.index if d.month == 11 and d.year in (2024, 2025)]
    full = [d for d in w.index if d >= pd.Timestamp("2024-02-01") and d <= ev_end]

    evaluate(w, full, "全样本 2024-02 ~ 2026-11")
    evaluate(w, y25, "2025-01 ~ 2026-11")
    evaluate(w, nov, "11 月（2024 + 2025）")


if __name__ == "__main__":
    main()
