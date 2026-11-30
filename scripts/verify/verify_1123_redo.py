"""首日（2026-11-23）重算：改后策略 vs 实际提交 vs 完美预见。

三件事：
1. 用 11-23 实际出清价复核已提交曲线的收益与 SOC 合规性；
2. 应用「死区残量归位」修正——把为兜住 5% 下限而补的 0.01 MWh 充电，
   从最贵的 HR1 挪到最便宜的可行时段；
3. 解完美预见 MILP，给出当日物理上界，用排行榜锚点换算分数与名次。

用法：.venv/bin/python scripts/verify/verify_1123_redo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.core.params import DEFAULT_STORAGE
from src.optimize.storage_lp import optimize
from src.validate.feasibility import replay_soc, revenue, validate_dispatch

# ------------------------------------------------------------------ 11-23 实际出清价
ACTUAL = np.array([
    54.05583, 53.17850, 53.85951, 53.98968, 55.66000, 54.50396,
    55.57737, 35.52081, 18.17696, 18.19537, 17.12194, 16.26137,
    15.48710, 12.57544,  9.15185, 29.50713, 52.49697, 53.86397,
    53.26479, 54.25562, 54.50186, 53.65098, 53.54928, 53.68280,
])

# ------------------------------------------------------------------ 已提交曲线（文件原文）
SUBMITTED = np.array([
    -0.01, 0.00, 0.00, 0.00, 0.00, 0.00,   # HR1-6
     0.00, 0.00, 0.00, 0.00, -0.80, 0.00,  # HR7-12（HR11 充 0.80）
     0.00, -6.99, -6.99, 0.00, 0.00, 0.00, # HR13-18（HR14/15 各充 6.99）
     0.00, 0.00,  3.69, 0.00,  6.99, 0.00, # HR19-24（HR21 放 3.69、HR23 放 6.99）
])

SOC0 = DEFAULT_STORAGE.soc_init_mwh   # 0.7 MWh = 5%
PMIN = DEFAULT_STORAGE.soc_min_mwh    # 0.7
PMAX = DEFAULT_STORAGE.soc_max_mwh    # 13.3
PMW = DEFAULT_STORAGE.power_mw        # 7.0
ETA = DEFAULT_STORAGE.efficiency      # 0.85


def report(name: str, q: np.ndarray, prices: np.ndarray = ACTUAL) -> dict:
    rep = validate_dispatch(q, SOC0)
    rev = revenue(q, prices)
    traj = replay_soc(q, SOC0)
    print(f"\n--- {name} ---")
    print(f"  收益 ${rev:,.2f} | 可行={rep.feasible} | "
          f"SOC [{min(traj):.6f}, {max(traj):.6f}] 末 {traj[-1]:.6f}")
    if not rep.feasible:
        for v in rep.violations:
            print("   ✗", v)
    nz = [(i + 1, float(x)) for i, x in enumerate(q) if abs(x) > 1e-9]
    print("  动作:", ", ".join(f"HR{h}:{v:+.2f}" for h, v in nz))
    return {"revenue": rev, "feasible": rep.feasible,
            "soc_min": min(traj), "soc_max": max(traj), "soc_end": traj[-1]}


print("=" * 78)
print("2026-11-23 首日重算")
print(f"价格区间 ${ACTUAL.min():.2f} ~ ${ACTUAL.max():.2f}，均价 ${ACTUAL.mean():.2f}")
print(f"最贵 {int(ACTUAL.argmax()) + 1} 段，最便宜 {int(ACTUAL.argmin()) + 1} 段")

base = report("A. 实际提交曲线（原策略）", SUBMITTED)

# ------------------------------------------------------------------ 修正：残量归位
# 归零 HR1 的 -0.01 后，末态 SOC 从 0.706794 掉到 0.698294，跌破 0.7 → 必须补。
# 补的位置决定成本：HR1 = $54.06（当日第 2 贵），补在这里纯属「残量留在原位」。
# 修正目标：把同样 0.01 MW 的补偿充到最便宜的可行时段。
def relocate(charge_mw: float = -0.01, allow_power_edge: bool = False) -> tuple[np.ndarray, int, float]:
    q = SUBMITTED.copy()
    q[0] = 0.0                                   # 撤掉 HR1 的补偿
    # 候选时段：当前为 0 或轻度充电、补 0.01 后不超 Pmax 的时段
    cands = []
    for i in range(24):
        newv = q[i] + charge_mw
        if q[i] > 0:                              # 放电段不能叠加充电
            continue
        if abs(newv) > PMW + 1e-9:                # 超功率
            continue
        if abs(newv) > 7.00 - 0.001 and not allow_power_edge:
            continue                              # 尊重功率裕量
        # 加充后 SOC 峰值不得越上限
        trial = q.copy()
        trial[i] = newv
        if max(replay_soc(trial, SOC0)) > PMAX + 1e-9:
            continue
        cands.append(i)
    i_best = min(cands, key=lambda i: ACTUAL[i])
    q[i_best] = q[i_best] + charge_mw
    return q, i_best + 1, ACTUAL[i_best]


q_fix, hr_fix, p_fix = relocate()
fixed = report(f"B. 修正后（0.01 MWh 补偿挪到 HR{hr_fix} @ ${p_fix:.2f}）", q_fix)

q_agg, hr_agg, p_agg = relocate(allow_power_edge=True)
agg = report(f"C. 激进版（允许 7.00 MW 压线，挪到 HR{hr_agg} @ ${p_agg:.2f}）", q_agg)

# ------------------------------------------------------------------ 完美预见上界
print("\n--- D. 完美预见 MILP（实际价，无裕量，MILP 互斥）---")
sol = optimize(ACTUAL.reshape(1, -1), soc_start_mwh=SOC0, use_milp=True)
q_pf = np.round(sol.q_mw, 2)
pf = report("完美预见（取整后）", q_pf)

# ------------------------------------------------------------------ 分数换算
# 排行榜锚点：第 27 名=我们=65.64，第 26 名=65.65，第 22 名=65.78，
# 第 3 名=65.97，第 2 名=66.12，第 1 名=66.18。
# 若第 1 名恰是完美预见，则由 (66.18-65.64) 对应 (417.96-409.31) 反解 σ。
print("\n" + "=" * 78)
print("分数换算（s = 60 + 10·(R−μ)/σ，μ/σ 由排行榜锚点反解）")
ANCHOR_R1, ANCHOR_S1 = 417.96, 66.18      # 假设：第 1 名 = 完美预见
sigma = 10 * (ANCHOR_R1 - base["revenue"]) / (ANCHOR_S1 - 65.64)
mu = ANCHOR_R1 - (ANCHOR_S1 - 60) * sigma / 10
print(f"  反解 σ=${sigma:.2f}, μ=${mu:.2f}")

def score(rev: float) -> float:
    return float(np.clip(60 + 10 * (rev - mu) / sigma, 0, 100))

for label, r in [("A 原策略", base), ("B 修正", fixed), ("C 激进", agg), ("D 完美预见", pf)]:
    print(f"  {label:10s} R=${r['revenue']:8.2f}  →  s={score(r['revenue']):.2f}")

print(f"\n  Δ(B−A) = ${fixed['revenue'] - base['revenue']:+.2f}"
      f"（{(fixed['revenue'] / base['revenue'] - 1) * 100:+.3f}%），"
      f"分数 {score(fixed['revenue']) - score(base['revenue']):+.3f}")
print(f"  Δ(C−A) = ${agg['revenue'] - base['revenue']:+.2f}，"
      f"分数 {score(agg['revenue']) - score(base['revenue']):+.3f}")
print(f"  距完美预见 ${pf['revenue'] - base['revenue']:+.2f}"
      f"（捕获率 {base['revenue'] / pf['revenue'] * 100:.2f}%）")
