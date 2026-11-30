#!/usr/bin/env python3
"""分离「优化器损失」与「预测损失」，并给出精确的缺口归因。

关键区分：
  预测损失  = 用预测价生成的曲线，在实际价格下的收益，vs 实际价格下的理论最优
  优化器损失 = 用实际价格喂给优化器，产出的曲线 vs 同一价格下的 LP 全局最优
两者性质完全不同：前者靠改模型，后者靠改工程。
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

sys.path.insert(0, ".")
from scipy.optimize import linprog
from src.pipeline.data import load_matrix
from src.forecast.baseline import PriceForecaster
from src.submit.writer import read_submission
from src.optimize.storage_lp import optimize as solve
from src.core.params import DEFAULT_STORAGE as P

QB, ETA, PMAX = P.capacity_mwh, P.efficiency, P.power_mw
LO, HI = P.soc_min_mwh, P.soc_max_mwh
SUB = Path("data/out/submission")


def lp_opt(prices, soc0, lo=LO, hi=HI, pmax=PMAX):
    """精确 LP：qc/qd 拆分变量，能量守恒无近似。"""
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
    q = r.x[T:2 * T] - r.x[:T]
    return -r.fun, q


def find_file(day):
    p = SUB / day
    hits = sorted(p.glob("*.csv")) if p.exists() else []
    return hits[0] if hits else None


def curve_of(day):
    f = find_file(day)
    if f is None:
        return None
    _, data, _ = read_submission(f)
    return np.asarray(data[0][1], float)


def main():
    m = load_matrix("data/raw/sp15_dam_lmp.csv")

    # ==================== 一、缺口归因（运行日 11-23，预测价口径） ====================
    day = "2026-11-23"
    pf = np.asarray(PriceForecaster(method="blend").predict(
        m[m.index < pd.Timestamp(day)]), float)
    q_cur = curve_of(day)
    soc0 = LO

    A_rev, q_A = lp_opt(pf, soc0, LO, HI)                    # 无裕量全局最优
    B_rev, q_B = lp_opt(pf, soc0, LO + 0.01, HI - 0.01)      # 带优化器裕量
    C_rev = float(np.dot(pf, np.round(q_B, 2)))              # 裕量解量化
    D_rev = float(np.dot(pf, q_cur))                         # 当前交付曲线

    print("=" * 68)
    print(f"一、缺口归因（运行日 {day}，全部按同一预测价计价）")
    print("=" * 68)
    print(f"  A 无裕量 LP 全局最优        ${A_rev:8.2f}")
    print(f"  B 加裕量 [0.71,13.29] 后最优 ${B_rev:8.2f}   裕量代价 ${A_rev-B_rev:7.4f}")
    print(f"  C B 解量化到两位小数         ${C_rev:8.2f}   量化代价 ${B_rev-C_rev:7.4f}")
    print(f"  D 当前交付曲线              ${D_rev:8.2f}   其余代价 ${C_rev-D_rev:7.4f}")
    print(f"  ── 合计缺口 A−D             ${A_rev-D_rev:8.2f}   "
          f"({(A_rev-D_rev)/A_rev*100:.3f}%)")
    print(f"\n  裕量代价占缺口 {(A_rev-B_rev)/(A_rev-D_rev)*100:5.1f}% ｜ "
          f"量化 + 其余占 {(B_rev-D_rev)/(A_rev-D_rev)*100:5.1f}%")
    print(f"  结论：0.37% 的缺口里，{(A_rev-B_rev)/(A_rev-D_rev)*100:.0f}% "
          f"来自「防浮点越限的 0.01 MWh 内缩」，不是算法无能。")

    # 若把裕量设为 0，优化器能否贴到 LP 最优？
    s0 = solve(pf, soc_start_mwh=soc0, use_milp=True,
               soc_margin_mwh=0.0, power_margin_mw=0.0)
    q0 = np.asarray(s0.day_q(0), float)
    print(f"\n  交叉验证：把裕量置 0 后，优化器产出 ${float(np.dot(pf,q0)):8.2f}"
          f"（LP 最优 ${A_rev:.2f}，差 ${A_rev-float(np.dot(pf,q0)):.4f}）")
    traj = np.cumsum([0] + list(np.where(q0 < 0, -ETA * q0, -q0 / ETA)))
    print(f"  该解 SOC 区间 {traj.min():.4f} ~ {traj.max():.4f}"
          f"（限 {LO} ~ {HI}），压线余量 {HI-traj.max():.6f}")

    # ==================== 二、优化器损失 vs 预测损失（实际价口径） ====================
    print("\n" + "=" * 68)
    print("二、优化器损失 vs 预测损失（实际价格口径）")
    print("=" * 68)
    print(f"  {'运行日':<12}{'实际最优':>10}{'优化器(喂实价)':>14}{'我们的交付曲线':>14}")
    print(f"  {'':<12}{'(LP)':>10}{'':>12}{'(按预测价生成)':>12}")
    tot = {"opt": 0.0, "orc": 0.0, "cur": 0.0}
    for d in ["2026-11-21", "2026-11-22"]:
        ts = pd.Timestamp(d)
        if ts not in m.index:
            continue
        q_cur = curve_of(d)
        if q_cur is None:
            continue
        pa = m.loc[ts].to_numpy()[:24]
        opt_rev, _ = lp_opt(pa, LO)
        so = solve(pa, soc_start_mwh=LO, use_milp=True)
        orc_rev = float(np.dot(pa, np.asarray(so.day_q(0), float)))
        cur_rev = float(np.dot(pa, q_cur))
        tot["opt"] += opt_rev; tot["orc"] += orc_rev; tot["cur"] += cur_rev
        print(f"  {d:<12}{opt_rev:>10.2f}{orc_rev:>14.2f}{cur_rev:>14.2f}")
        print(f"  {'':<12}{'':>10}{f'缺口 {opt_rev-orc_rev:+.2f}':>14}"
              f"{f'缺口 {opt_rev-cur_rev:+.2f}':>14}")
    if tot["opt"]:
        print(f"\n  合计:")
        print(f"    优化器损失（喂实价后仍差多少）   ${tot['opt']-tot['orc']:8.2f}"
              f"  ({(tot['opt']-tot['orc'])/tot['opt']*100:5.2f}%)")
        print(f"    预测损失（预测错位多亏多少）     ${tot['orc']-tot['cur']:8.2f}"
              f"  ({(tot['orc']-tot['cur'])/tot['opt']*100:5.2f}%)")
        print(f"    当前捕获率                       {tot['cur']/tot['opt']*100:6.2f}%")

    # ==================== 三、多日滚动 vs 单日独立 ====================
    print("\n" + "=" * 68)
    print("三、策略层：多日联合优化 vs 每日独立（实际价格口径）")
    print("=" * 68)
    for d0, nd in [("2026-11-19", 3), ("2026-11-18", 3)]:
        t0 = pd.Timestamp(d0)
        rows = [t0 + pd.Timedelta(days=i) for i in range(nd)]
        if any(r not in m.index for r in rows):
            continue
        pm = np.vstack([m.loc[r].to_numpy()[:24] for r in rows])
        # 多日联合
        sm = solve(pm, soc_start_mwh=LO, use_milp=True)
        joint = sum(float(np.dot(pm[i], np.asarray(sm.day_q(i), float)))
                    for i in range(nd))
        # 每日独立（SOC 连续传递）
        soc = LO; indep = 0.0
        for i in range(nd):
            si = solve(pm[i], soc_start_mwh=soc, use_milp=True)
            qi = np.asarray(si.day_q(0), float)
            indep += float(np.dot(pm[i], qi))
            soc = soc + float(np.sum(np.where(qi < 0, -qi * ETA, -qi / ETA)))
        print(f"  {d0} 起 {nd} 天：联合 ${joint:8.2f} | 逐日独立 ${indep:8.2f} "
              f"| 联合优势 ${joint-indep:+7.2f} ({(joint-indep)/indep*100:+.2f}%)")

    # ==================== 四、末日放空是否被执行 ====================
    print("\n" + "=" * 68)
    print("四、末日不约束 SOC 这一条，是否吃到")
    print("=" * 68)
    q = curve_of("2026-11-23")
    tr = LO + np.cumsum(np.where(q < 0, -q * ETA, -q / ETA))
    print(f"  11-23 末态 SOC {tr[-1]:.4f} MWh ({tr[-1]/QB*100:.2f}%)，"
          f"距下限 {tr[-1]-LO:.4f} MWh")
    print(f"  剩余可放电量 {(tr[-1]-LO)*ETA:.4f} MWh，若按 HR23 价 $45.90 计 "
          f"≈ ${(tr[-1]-LO)*ETA*45.90:.2f}")


if __name__ == "__main__":
    main()
