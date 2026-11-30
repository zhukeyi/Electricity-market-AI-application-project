#!/usr/bin/env python3
"""独立验证：不复用项目 optimize 模块，用 scipy.linprog 直接建模求最优。

验证三层：
  L1 数学最优性 —— 给定「预测价格」，当前曲线是否达到 LP 全局最优
  L2 历史回测   —— 取最近 N 个已完成日，用「实际价格」对比 我们的曲线 vs LP 最优
  L3 空间利用   —— 当前曲线是否贴边（SOC 空间 / 功率上界 / 时段排序）
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

sys.path.insert(0, ".")
from scipy.optimize import linprog
from src.pipeline.data import load_matrix
from src.forecast.baseline import PriceForecaster
from src.submit.writer import read_submission
from src.core.params import DEFAULT_STORAGE as P

QB = P.capacity_mwh
ETA = P.efficiency
PMAX = P.power_mw
LO, HI = P.soc_min_mwh, P.soc_max_mwh
T = 24
SUB = Path("data/out/submission")


def lp_opt(prices, soc0, soc_end_floor=None):
    """min -Σp·q   s.t. SOC 递推、功率与荷电约束。返回 (收益, qc, qd, soc)。"""
    n = 3 * T
    c = np.zeros(n)
    c[:T] = prices          # +p·qc：充电是成本
    c[T:2 * T] = -prices    # -p·qd：放电是收益

    A_eq = np.zeros((T, n)); b_eq = np.zeros(T)
    for t in range(T):
        A_eq[t, 2 * T + t] = 1.0
        if t > 0:
            A_eq[t, 2 * T + t - 1] = -1.0
        A_eq[t, t] = -ETA          # soc_t = soc_{t-1} + ETA·qc - qd/ETA
        A_eq[t, T + t] = 1.0 / ETA
        b_eq[t] = soc0 if t == 0 else 0.0

    bounds = [(0, PMAX)] * T + [(0, PMAX)] * T + [(LO, HI)] * T
    r = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not r.success:
        return None
    x = r.x
    qc, qd, soc = x[:T], x[T:2 * T], x[2 * T:]
    # 同时充放检查
    both = np.where((qc > 1e-6) & (qd > 1e-6))[0]
    return {"rev": -r.fun, "qc": qc, "qd": qd, "soc": soc, "both": both}


def q_to_qcqd(q):
    q = np.asarray(q, float)
    return np.where(q < 0, -q, 0.0), np.where(q > 0, q, 0.0)


def replay(q, soc0):
    s, out = soc0, []
    for v in q:
        s = s + ETA * (-v) if v < 0 else s - v / ETA
        out.append(s)
    return np.array(out)


def get_forecast(m, day, method="blend"):
    hist = m[m.index < pd.Timestamp(day)]
    return np.asarray(PriceForecaster(method=method).predict(hist), float)


def find_file(day):
    hits = sorted((SUB / day).glob("*.csv")) if (SUB / day).exists() else []
    return hits[0] if hits else None


def main():
    m = load_matrix("data/raw/sp15_dam_lmp.csv")
    print(f"[数据] {len(m)} 天，{m.index[0].date()} ~ {m.index[-1].date()}")

    # ============ L1：预测价格下，当前曲线是否 LP 最优 ============
    day = "2026-11-23"
    f = find_file(day)
    if f is None:
        print(f"\n[L1] {day} 无提交文件，跳过")
    else:
        pf = get_forecast(m, day)
        _, data, _ = read_submission(f)
        q = np.asarray(data[0][1], float)
        soc0 = LO

        cur_rev = float(np.dot(pf, q))
        traj = replay(q, soc0)
        opt = lp_opt(pf, soc0)
        gap = opt["rev"] - cur_rev

        print(f"\n{'='*62}\n[L1] 预测价格下的一日最优性（运行日 {day}）\n{'='*62}")
        print(f"  当前曲线收益（按预测价） : ${cur_rev:9.2f}")
        print(f"  LP 全局最优收益          : ${opt['rev']:9.2f}")
        print(f"  缺口                     : ${gap:9.2f}  ({gap/abs(opt['rev'])*100:.2f}%)")
        print(f"  当前 SOC 区间            : {traj.min():.4f} ~ {traj.max():.4f} "
              f"(限 {LO} ~ {HI})")
        print(f"  LP 最优 SOC 区间         : {opt['soc'].min():.4f} ~ {opt['soc'].max():.4f}")
        print(f"  当前贴上限余量           : {HI - traj.max():.4f} MWh")
        print(f"  LP  贴上限余量           : {HI - opt['soc'].max():.4f} MWh")
        print(f"  LP 同时充放时段          : {opt['both'].tolist() if len(opt['both']) else '无'}")

        qc, qd = q_to_qcqd(q)
        oq = opt["qd"] - opt["qc"]
        print(f"\n  {'HR':>3} {'预测价':>8} {'当前Q':>8} {'LP最优Q':>8} {'差异':>7}")
        for t in range(T):
            if abs(q[t]) > 1e-9 or abs(oq[t]) > 1e-9:
                print(f"  {t+1:3d} {pf[t]:8.2f} {q[t]:8.2f} {oq[t]:8.2f} {q[t]-oq[t]:7.2f}")

        # 当前解的损失来源拆解
        src = {}
        # 若允许 soc0 恰好等于下限（去掉 0.71 裕量）
        opt_nomargin = lp_opt(pf, soc0 + 0.01)
        if opt_nomargin:
            src["模型内部 SOC 下限裕量 0.01"] = opt_nomargin["rev"] - float(
                np.dot(pf, np.clip(np.where(q < 0, q, q), -PMAX, PMAX))
            )
        # 量化取两位小数造成的损失：把 LP 解按两位小数取整后复算
        lp_q = np.round(oq, 2)
        src["LP 解量化到两位小数的损耗"] = opt["rev"] - float(np.dot(pf, lp_q))
        print(f"\n  [损失来源拆解]")
        for k, v in src.items():
            print(f"    {k:28s} ${v:+8.4f}")

    # ============ L2：历史日 —— 实际价格下 我们的曲线 vs 独立 LP 最优 ============
    print(f"\n{'='*62}\n[L2] 历史回测：实际价格下 当前策略 vs 独立 LP 最优\n{'='*62}")
    days = [d for d in sorted(x.name for x in SUB.iterdir()
                              if x.is_dir() and x.name.startswith("2026-"))
            if d <= "2026-11-22" and find_file(d)]
    print(f"  可用历史提交日: {days}")
    rows = []
    for d in days:
        if pd.Timestamp(d) not in m.index:
            print(f"  {d}: 实际价格缺失，跳过")
            continue
        pa = m.loc[pd.Timestamp(d)].to_numpy()[:24]
        ff = find_file(d)
        _, data, _ = read_submission(ff)
        q = np.asarray(data[0][1], float)
        cur = float(np.dot(pa, q))
        # 多文件的日用首日 SOC0=5%
        opt = lp_opt(pa, LO)
        rows.append((d, cur, opt["rev"], opt["rev"] - cur))
        print(f"  {d}  当前 ${cur:8.2f} | LP 最优 ${opt['rev']:8.2f} | 缺口 "
              f"${opt['rev']-cur:7.2f} ({(opt['rev']-cur)/abs(opt['rev'])*100:5.2f}%)")
    if rows:
        tot_c = sum(r[1] for r in rows); tot_o = sum(r[2] for r in rows)
        print(f"  合计: 当前 ${tot_c:.2f} | LP 最优 ${tot_o:.2f} | 缺口 "
              f"${tot_o-tot_c:.2f} ({(tot_o-tot_c)/abs(tot_o)*100:.2f}%)")

    # ============ L3：空间与功率利用率 ============
    if f is not None:
        print(f"\n{'='*62}\n[L3] 资源利用率（运行日 {day}，按预测价）\n{'='*62}")
        pf = get_forecast(m, day)
        _, data, _ = read_submission(f)
        q = np.asarray(data[0][1], float)
        traj = replay(q, LO)
        qc, qd = q_to_qcqd(q)
        print(f"  SOC 空间利用 : 占满 {(traj.max()-traj.min())/(HI-LO)*100:5.1f}%  "
              f"({traj.max()-traj.min():.4f} / {HI-LO:.2f} MWh)")
        print(f"  功率利用     : 最大充 {qc.max():.2f} / 最大放 {qd.max():.2f} "
              f"(限 {PMAX})")
        print(f"  动作时段数   : {int((np.abs(q)>1e-9).sum())} / 24")
        print(f"  充放能量     : 充 {qc.sum():.2f} MWh | 放 {qd.sum():.2f} MWh | "
              f"往返损耗 {(qc.sum()*ETA - qd.sum()):.2f} MWh 存留")
        # 有效价差（单位能量收益）
        if qd.sum() > 0 and qc.sum() > 0:
            wc = float(np.dot(pf, qc) / qc.sum()) if qc.sum() else 0
            wd = float(np.dot(pf, qd) / qd.sum()) if qd.sum() else 0
            print(f"  加权充电价 {wc:.2f} | 加权放电价 {wd:.2f} | 比值 {wd/wc if wc > 0 else 0:.2f}x"
                  f" (保本 {1/ETA**2:.3f}x)")


if __name__ == "__main__":
    main()
