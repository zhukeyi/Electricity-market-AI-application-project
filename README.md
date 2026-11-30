# csg-ai-market

全国"AI+电力市场"应用大赛 · **线上组交易决策**赛道求解器。
CAISO SP15 交易枢纽日前储能套利：数据管道 → 价格预测 → MILP 优化 → 归零防护 → 回测评估。

> 技术方案见 `../线上组交易决策_系统级技术方案.md`
> 赛期成果与策略结论见 **[`docs/赛期成果总结-2026-11-30.md`](docs/赛期成果总结-2026-11-30.md)**

## 赛期状态（2026-11-23 ~ 11-30，8 天）

| 指标 | 数值 |
|---|---|
| 累计平均分 / 排名 | **62.21 / 第 12** |
| 实收 / 完美预见 | **$2,620.19 / $2,709.84** |
| 捕获率 | **96.69%** |
| 有效天数 | **8 / 8**（零越限、零缺交） |

同期约 55 支队伍至少一次归零（缺交或 SOC 越界）。

### 已被数据否掉的七条路径

多日联合优化 · 完全跨日搬移 · 终值项 · 留电过夜 · 分散放电 · 分散充电 · 晚段单调约束

每条都有独立回测脚本与量化结论，见成果总结第 4 节。**赛期中不要重复尝试。**

## 快速开始

```bash
# 依赖：numpy pandas scipy（无需 PuLP，用 scipy 内置 HiGHS）
export PY=/path/to/python3.12
export PYTHONPATH=.

$PY -m unittest discover -s tests      # 95 项测试
$PY scripts/run_backtest.py --start 2025-01-01 --end 2025-12-31
$PY scripts/rehearse.py --days 14      # 全链路彩排
```

## 目录

| 路径 | 职责 |
|---|---|
| `src/core/params.py` | **手册参数单一事实源**（14 MWh / 7 MW / η=85% / SOC 5–95%），禁止他处硬编码 |
| `src/caiso/client.py` | OASIS 客户端，双传输（本地直连 / SSH 代理） |
| `src/caiso/parser.py` | XML 解析、DST 异常日剔除、长表→24 时段宽表 |
| `src/forecast/baseline.py` | 6 种预测基线（persistence / median7/14 / dow_median / blend / shape_level） |
| `src/optimize/storage_lp.py` | 24 时段 MILP，**强制充放互斥**（LP 会系统性高估 SOC，见方案 §4.1） |
| `src/validate/feasibility.py` | 独立第二实现校验器 + SOC 空间安全量化 + 收缩修复 |
| `src/backtest/engine.py` | 逐日滚动模拟、捕获率、相对评分估算 |
| `scripts/oasis_pull.py` | Oracle 端自包含抓取（仅标准库） |
| `scripts/fetch_history.py` | 本地抓取驱动（走 SSH 传输） |
| `src/pipeline/clock.py` | **提交时序**：BJ/LA/UTC 三轴换算、截止判定、DST 日识别 |
| `src/pipeline/data.py` | 价格长表↔宽表、幂等合并、数据体检 |
| `src/pipeline/runner.py` | 流水线编排（抓数→预测→优化→写盘→自检→记账→通知） |
| `scripts/pipeline.py` | 流水线 CLI（日常唯一入口） |
| `scripts/daily.sh` | 守护壳：钉死运行日 + 有界重试（cron/systemd 调它） |
| `scripts/rehearse.py` | 全链路彩排：真生成文件 + 真自检 + 按实际价格结算 |

## 每日流水线（无人值守）

**架构**：代码在本地开发，**执行在 Oracle**。原因是本机出口无法访问 `oasis.caiso.com`
（HTTP 000 / DNS SERVFAIL），只有 Oracle 能直连 CAISO。

```
15:00 UTC（= BJ 23:00） systemd timer 触发
   └─ scripts/daily.sh  →  钉死运行日 = LA 明天，失败重试 3 次（间隔 5/10 分钟）
        └─ scripts/pipeline.py
             ① preflight  截止时间 / DST 日 / 赛期 / 队名占位符 检查
             ② fetch      增量抓数（direct / ssh 自动选路；失败可容忍落后 3 天）
             ③ forecast   blend（0.4×昨日 + 0.6×近 7 日中位）
             ④ optimize   MILP → 量化 → 死区清理 → 可行性复核
             ⑤ write      按模板字节规格落盘
             ⑥ verify     回读 + 结构校验 + SOC 链式重放
             ⑦ record     data/out/runs/<日期>.json 与 log.jsonl
             ⑧ notify     可选 webhook（企业微信/钉钉）
```

关键时序：运行日 D 的截止是 **BJ D 日 02:00 = LA D-1 日 10:00**，正是 CAISO 日前报价
关闭时刻；出清结果要到 LA D-1 日 13:00 才发布。**所以 D 日价格只能预测，不能读取。**

### 部署与运维

```bash
# 本地改完代码后上行（含依赖版本锁）
./scripts/sync.sh up
# 首次部署：连数据一起播种，然后在 Oracle 上装 systemd 单元
./scripts/sync.sh up --with-data
ssh -i ~/.ssh/id_rsa_oracle ubuntu@217.142.246.70 'bash ~/csg-ai-market/deploy/install.sh'

./scripts/sync.sh status      # 定时器状态 + 最近一次运行摘要
./scripts/sync.sh down        # 把结果与数据拉回本地（手工上传平台前必做）
```

配置放 `.pipeline.env`（队名、成员、预测方法、webhook），见 `.pipeline.env.example`。
**队名会进入提交文件名，配错等于全部作废** —— 若仍是 `xxxx队`，preflight 会报警。

手工补跑某一天：

```bash
python scripts/pipeline.py --date 2026-11-24 --force --allow-late
python scripts/pipeline.py --check-data          # 只做数据体检
```

### 彩排

```bash
python scripts/rehearse.py --days 14
```

近期实测：14 天（2026-11-01~11-14）总体捕获率 **95.1%**，中位 **96.1%**，
预测相关性中位 0.983，14/14 文件通过字节自检。

## 三条不可违背的规则

1. **提交只能走 `prepare_submission()`** —— 它串起「求解 → 量化 → 校验 → 修复」，绕过即可能归零。
2. **优化器必须用 MILP**（`use_milp=True`）。纯 LP 的 SOC 变化量比真实值低 `min(Qd,Qc)·0.3256`，在充电侧表现为**低估 SOC 上升幅度**，能造出"模型认为贴在上限内、实际冲过 SOC 上限"的曲线（实证：`Qd=1,Qc=3,SOC₀=11.8` → LP 13.17 判可行，真实 13.50 越界）。
3. **SOC 量化不能用逐时段独立截断**（`round_conservative` 仅供对照），必须用 `quantize_feasible` 做 SOC 空间前向修复。

## 手册 V3.0（2026-11-19 发布版）带来的变更

储能参数与赛期**均未变**：14 MWh / Pmax 7 MW / η=85% / SOC 5–95% / 首日 SOC0=5%；
线上组仍为加州运行日 2026-11-23 ~ 12-06 共 14 天，结算 `R = Σ p_DA·Q_DA`，
单日得分 `s_d = min{100, max[0, 60 + 10(R−μ)/σ]}`，总分取 14 天算术均值。

| 事项 | V3.0 内容 | 对实现的影响 |
|---|---|---|
| 提交模板 | 4 列 → **6 列**：`序号, OPR_DT, OPR_HR, INTERVALSTARTTIME_GMT, INTERVALENDTIME_GMT, storage_power_mw` | `src/submit/writer.py` 已重写；旧 4 列文件一律拒收 |
| 时段号 | `OPR_HR` 为 **1..24**（旧版 `skd` 是 0-based 的 `H:00:00`） | 索引偏移已改，GMT 列由 `interval_gmt()` 用 zoneinfo 实算 |
| 日期 | 数字格式 `yyyy/m/d`，**月日不补零**（`2026/12/6`） | `_fmt_date` 已改 |
| GMT 偏移 | 字面量恒为 `-00:00`（非 `+00:00`/`Z`）；HR17 起 GMT 进入次日而 `OPR_DT` 不变 | 有逐行交叉校验与 DST 用例 |
| 标题 | `（线上组）队名 (团队成员甲\乙)——交易决策结果`，成员间用**反斜杠** | 已改 |
| 提交窗口 | BJ D-1 10:00 开放 → **BJ D 02:00 封存**，**以平台收到的最后一次为准** | 允许「先交保底可行解、再覆盖为优化解」；定时器 BJ 23:00 在窗口内 |
| 同分加赛 | 若总分同为 100，改按**去掉 100 上限**后的 14 天均值排序；同为 0 则去掉 0 下限 | 顶格 100 不是终点，超额收益仍有排名价值 |
| 末日 SOC | 手册明确**不约束最终日荷电状态** | 末日可放空至 5%，不必为次日保留电量 |

> ⚠ **官方模板自带的示例曲线不可行，严禁照抄**：HR12/13/14 = −7/−7/−0.82（充电段精确，
> 末态 13.297 MWh，距 95% 上限仅 0.003 MWh，证明作者按 14 MWh/7 MW/η=0.85 反解过）；
> 但 HR17/18/19 = **+10 MW**，既超过 Pmax=7 MW，又使 SOC 跌至 **−157%**。
> 照抄该示例 = 当日全天收益归零。`tests/test_submit.py::TestOfficialSampleCurve` 已锁定此行为。
>
> ⚠ V3.0 只提供 xlsx，**导出 CSV 后的真实字节（BOM/CRLF）尚无平台回执**，
> 首日提交前需人工核对一次平台是否接受。

## 已实测结论（勿重复踩坑）

| 优化想法 | 实测结果 | 结论 |
|---|---|---|
| 价差过滤（低价值日不动作） | 阈值 $20 使比赛期捕获率 96.4%→71.5% | 禁用 |
| 按"预测收益门槛"跳过整日（T=0/10/20/30/50/80） | 681 天（2025-01 起）：合计从 $249,359 单调降到 $247,762；负收益日仅从 31 天减到 20 天，最差日 −$167 到 T=80 才变 −$116，代价是丢掉 $1,597 | 禁用 —— **亏损不可由预测值预判**，负收益日往往正是预测边距最大的日子（如 2026-10-11 预期 $472、实际 −$19） |
| 多日滚动优化（利用"末日不约束"） | h2 降到 83.7%，最差日 −$463 | 禁用，固定 T=1 |
| 价格向均值收缩 | α=0.70 使 2025 捕获率掉到 77.4% | 禁用，α=1.0 |
| 朴素 TB2 极值法 | 最差日 −$571，捕获率 73.8% | 风险不可接受 |
| 单用 persistence | 2024 96.7% 但 2025 86.9% | 不稳，须用 blend |
| 照抄官方示例曲线 | HR17–19 为 +10 MW，超 Pmax 且 SOC 穿底至 −157% | 禁用 —— 当日归零 |
| 只重放前一日文件推初始 SOC | 单日文件被当作"从首日 0.7 起算"，初始 SOC 逐日漂移；实测 11-19 算成 0.698294（真值 0.710176）→ optimize 直接 abort | 已修复：`chain_soc` 必须从首日起链式重放全部历史 |

> 负收益日的成因：预测把充放时段排错，而实际价差又不小，η²=0.7225 下 38% 的
> 保本价差被击穿。这类日子占 4.5%（31/681），单日最差 −$167（约为日均收益的 0.46 倍）。
> 试图用门槛规避它，代价高于收益，故接受其为尾部风险。

## 数据

`data/raw/sp15_dam_lmp.csv`：**25,176 行 / 1,049 个运行日**（2024-01-01 ~ 2026-11-14）真实 DAM LMP 长表。
`data/raw/sp15_dam_matrix.csv`：同数据的 24 时段宽表（历史遗留，`src/pipeline/data.py` 已能自行透视）。
本地出口无法访问 CAISO；由 Oracle ARM（217.142.246.70）抓取后同步。

数据体检会把「与当日应有小时数不符」的日子点名：DST 切换日 23/25 段属正常，
其余（如只有 16 段）说明抓取窗口被截断，必须修掉而不是留着让告警疲劳。
