# -*- coding: utf-8 -*-
"""
05_product.py
产品要素分析：
  1. 费率：管理费、业绩报酬（高水位法）对净收益的侵蚀；费率敏感性
  2. 容量：结合每期持仓与个股 20 日平均成交额、换手率估算规模上限
  3. 调仓频率与换手率统计

输出：
  output/fee_summary.csv
  output/fee_sensitivity.csv
  output/fee_nav.csv
  output/capacity_summary.csv
  output/capacity_series.csv
  output/figures/fig_fee.png / fig_capacity.png
"""
import os
import glob
import numpy as np
import pandas as pd
import config as cfg
import matplotlib.pyplot as plt


def apply_fees(nav, mgmt=cfg.MGMT_FEE, perf=cfg.PERF_FEE, hurdle=cfg.HURDLE):
    """管理费按日计提；业绩报酬按年末计提，高水位法，仅对超过 上年末净值×(1+门槛) 的部分计提"""
    r = nav.pct_change().fillna(0.0)
    dates = nav.index
    vals = []
    val = nav.iloc[0]
    hwm = nav.iloc[0]
    year_end = set(pd.Series(dates).groupby(pd.Series(dates).dt.year).max().values)
    for d in dates:
        val *= (1 + r.loc[d] - mgmt / 252.0)
        if d in year_end:
            threshold = hwm * (1 + hurdle)
            if val > threshold:
                val -= perf * (val - threshold)
            if val > hwm:
                hwm = val
        vals.append(val)
    return pd.Series(vals, index=dates)


def calc_ann(nav):
    n = len(nav) - 1
    return nav.iloc[-1] ** (252.0 / n) - 1


def fee_analysis(nav_df):
    nav = nav_df["研究模型_中性"].dropna()
    nav_b = nav_df["基准模型_中性"].dropna()
    nav_mgmt = apply_fees(nav, perf=0.0)
    nav_all = apply_fees(nav, mgmt=cfg.MGMT_FEE, perf=cfg.PERF_FEE, hurdle=cfg.HURDLE)
    nav_b_all = apply_fees(nav_b, mgmt=cfg.MGMT_FEE, perf=cfg.PERF_FEE, hurdle=cfg.HURDLE)

    rows = [
        {"口径": "费前（扣交易成本与对冲成本后）", "年化收益": calc_ann(nav), "累计收益": nav.iloc[-1] - 1,
         "相对费前年化损耗": 0.0},
        {"口径": f"扣管理费 {cfg.MGMT_FEE*100:.1f}%", "年化收益": calc_ann(nav_mgmt), "累计收益": nav_mgmt.iloc[-1] - 1,
         "相对费前年化损耗": calc_ann(nav) - calc_ann(nav_mgmt)},
        {"口径": f"管理费 {cfg.MGMT_FEE*100:.1f}% + 业绩报酬 {cfg.PERF_FEE*100:.0f}%（门槛{cfg.HURDLE*100:.0f}%，高水位）",
         "年化收益": calc_ann(nav_all), "累计收益": nav_all.iloc[-1] - 1,
         "相对费前年化损耗": calc_ann(nav) - calc_ann(nav_all)},
    ]
    fs = pd.DataFrame(rows)
    fs.to_csv(os.path.join(cfg.OUT, "fee_summary.csv"), index=False, encoding="utf-8-sig")
    print(fs.round(4).to_string())

    # 敏感性
    sens = []
    for m in [0.008, 0.010, 0.012, 0.015, 0.020]:
        for p in [0.0, 0.15, 0.20, 0.25]:
            nv = apply_fees(nav, mgmt=m, perf=p, hurdle=cfg.HURDLE)
            sens.append({"管理费": m, "业绩报酬": p, "净年化收益": calc_ann(nv), "净累计收益": nv.iloc[-1] - 1})
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(cfg.OUT, "fee_sensitivity.csv"), index=False, encoding="utf-8-sig")

    out = pd.DataFrame({"费前": nav, "扣管理费": nav_mgmt, "扣管理费及业绩报酬": nav_all,
                        "基准模型_扣费后": nav_b_all})
    out.to_csv(os.path.join(cfg.OUT, "fee_nav.csv"), encoding="utf-8-sig")

    # 图：费前/费后净值
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(out.index, out["费前"], color=cfg.C_RED, linewidth=1.8, label="研究模型 · 费前")
    ax.plot(out.index, out["扣管理费"], color=cfg.C_ORANGE, linewidth=1.4, linestyle="--", label="研究模型 · 扣管理费")
    ax.plot(out.index, out["扣管理费及业绩报酬"], color=cfg.C_MAIN, linewidth=1.6, label="研究模型 · 扣管理费及业绩报酬")
    ax.plot(out.index, out["基准模型_扣费后"], color=cfg.C_GREY, linewidth=1.2, linestyle=":", label="基准模型 · 扣费后")
    ax.set_title("费率对净值的侵蚀")
    ax.set_ylabel("净值")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_fee.png")); plt.close(fig)
    return fs, sens


def capacity_analysis():
    hold = pd.read_csv(os.path.join(cfg.OUT, "backtest_holdings.csv"), dtype={"code6": str})
    hold = hold[hold["portfolio"] == "研究模型"].copy()
    hold["exec_date"] = pd.to_datetime(hold["exec_date"])
    turn = pd.read_csv(os.path.join(cfg.OUT, "holding_turnover.csv"))
    turn = turn[turn["portfolio"] == "研究模型"].copy()

    # 个股日成交额矩阵
    files = sorted(glob.glob(os.path.join(cfg.DATA, "daily", "*.csv")))
    frames = []
    for f in files:
        d = pd.read_csv(f, usecols=["date", "code", "amount"])
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["code6"] = d["code"].str.split(".").str[1]
    d["date"] = pd.to_datetime(d["date"])
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    amt = d.pivot_table(index="date", columns="code6", values="amount", aggfunc="last").sort_index()
    adv20 = amt.rolling(20, min_periods=15).mean()

    recs = []
    for (sig, ex), g in hold.groupby(["signal_date", "exec_date"]):
        codes = [c for c in g["code6"] if c in adv20.columns and ex in adv20.index]
        if len(codes) < 10:
            continue
        a = adv20.loc[ex, codes].dropna()
        k = len(g)
        adv_mean = a.mean()                                    # 单票平均日成交额（元）
        # 参与率 p：单票单次调仓量 ≤ p × 20日日均成交额；单票权重 1/k，假设整仓换手时 单票交易量 = S/k
        cap_10 = a.min() * k * 0.10 / 1e8                     # 亿元（最严格：按持仓中成交额最小的一只）
        cap_10_med = a.median() * k * 0.10 / 1e8
        cap_20_med = a.median() * k * 0.20 / 1e8
        recs.append({"signal_date": sig, "exec_date": ex, "n_stocks": k, "adv_mean_yi": adv_mean / 1e8,
                     "adv_min_yi": a.min() / 1e8, "adv_median_yi": a.median() / 1e8,
                     "cap_10pct_min_yi": cap_10, "cap_10pct_median_yi": cap_10_med, "cap_20pct_median_yi": cap_20_med})
    cap = pd.DataFrame(recs)
    cap["signal_date"] = pd.to_datetime(cap["signal_date"]); cap["exec_date"] = pd.to_datetime(cap["exec_date"])
    cap.to_csv(os.path.join(cfg.OUT, "capacity_series.csv"), index=False, encoding="utf-8-sig")

    summary = pd.DataFrame([
        {"指标": "组合单票20日日均成交额中位数（亿元）", "数值": cap["adv_median_yi"].median()},
        {"指标": "组合持仓20日日均成交额中位数（亿元）", "数值": cap["adv_mean_yi"].median()},
        {"指标": "日均换手率（单边，%）", "数值": turn["turnover"].mean() / 2 * 100},
        {"指标": "月均双边换手率（%）", "数值": turn["turnover"].mean() * 100},
        {"指标": "年化双边换手率（倍）", "数值": turn["turnover"].mean() * 12},
        {"指标": "平均持仓股票数", "数值": turn["n_stocks"].mean()},
        {"指标": "容量估算：10%参与率·中位口径（亿元）", "数值": cap["cap_10pct_median_yi"].median()},
        {"指标": "容量估算：10%参与率·最严格口径（亿元）", "数值": cap["cap_10pct_min_yi"].median()},
        {"指标": "容量估算：20%参与率·中位口径（亿元）", "数值": cap["cap_20pct_median_yi"].median()},
    ])
    summary.to_csv(os.path.join(cfg.OUT, "capacity_summary.csv"), index=False, encoding="utf-8-sig")
    print(summary.round(2).to_string())
    print("turnover mean", turn["turnover"].mean(), "annual 2-sided", turn["turnover"].mean()*12)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(cap["signal_date"], cap["cap_10pct_median_yi"], color=cfg.C_MAIN, linewidth=1.5, label="10%参与率（中位口径）")
    ax.plot(cap["signal_date"], cap["cap_10pct_min_yi"], color=cfg.C_RED, linewidth=1.3, linestyle="--", label="10%参与率（最严格口径）")
    ax.plot(cap["signal_date"], cap["cap_20pct_median_yi"], color=cfg.C_GREEN, linewidth=1.3, label="20%参与率（中位口径）")
    ax.set_title("容量估算（亿元）")
    ax.set_ylabel("估算规模上限（亿元）")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_capacity.png")); plt.close(fig)
    return cap, turn


if __name__ == "__main__":
    nav_df = pd.read_csv(os.path.join(cfg.OUT, "backtest_nav.csv"), index_col=0, parse_dates=True)
    fee_analysis(nav_df)
    capacity_analysis()
    print("DONE")