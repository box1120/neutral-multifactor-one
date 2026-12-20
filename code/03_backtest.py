# -*- coding: utf-8 -*-
"""
03_backtest.py
构建两个市场中性组合并回测：
  - 基准模型组合：综合得分 = 市值 + EP + BP 等权
  - 研究模型组合：综合得分 = 市值 + EP + BP + ROE + 低波动 + 反转 等权
组合规则：月末中证500成分股内按综合得分取前 20% 等权做多，空头用中证500指数收益模拟股指期货对冲。
交易假设：调仓日收盘成交；单边成本 cf.TRADE_COST；期货年化对冲成本 cf.HEDGE_COST_ANNUAL。

输出：
  output/backtest_nav.csv       日度净值（研究、基准、沪深300、中证500、研究多头腿、基准多头腿）
  output/backtest_metrics.csv   绩效指标
  output/backtest_holdings.csv  每期持仓明细
  output/holding_turnover.csv   每期换手率
  output/figures/fig_nav.png / fig_drawdown.png / fig_annual.png / fig_heatmap.png
"""
import os
import glob
import numpy as np
import pandas as pd
import config as cfg


def load_panel():
    p = pd.read_csv(os.path.join(cfg.OUT, "factor_panel.csv"), dtype={"code6": str})
    for c in ["signal_date", "exec_date", "end_date"]:
        p[c] = pd.to_datetime(p[c])
    return p


def load_daily_matrix():
    files = sorted(glob.glob(os.path.join(cfg.DATA, "daily", "*.csv")))
    frames = []
    for f in files:
        d = pd.read_csv(f, usecols=["date", "code", "pctChg", "tradestatus", "amount", "close"])
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["code6"] = d["code"].str.split(".").str[1]
    d["date"] = pd.to_datetime(d["date"])
    d["ret"] = pd.to_numeric(d["pctChg"], errors="coerce").fillna(0.0) / 100.0
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    ret = d.pivot_table(index="date", columns="code6", values="ret", aggfunc="last").fillna(0.0)
    amount = d.pivot_table(index="date", columns="code6", values="amount", aggfunc="last")
    return ret.sort_index(), amount.sort_index()


def load_index_close():
    out = {}
    for code, name in [("sh.000905", "中证500"), ("sh.000300", "沪深300")]:
        df = pd.read_csv(os.path.join(cfg.DATA, f"index_{code}.csv"))
        df["date"] = pd.to_datetime(df["date"])
        out[name] = df.set_index("date")["close"].astype(float).sort_index()
    return out


def pick_portfolio(panel_t, score_col):
    g = panel_t[panel_t["tradable"] & panel_t["fwd_ret"].notna()].sort_values(score_col, ascending=False)
    k = int(round(len(g) * cfg.TOP_QUANTILE)) if len(g) else 0
    k = max(k, 1) if len(g) else 0
    return g.head(k)


def simulate(panel, ret_mat, idx_close, score_col, name):
    """逐日模拟：多头等权持有 + 中证500空头对冲"""
    periods = panel.groupby("signal_date").agg(exec_date=("exec_date", "first"), end_date=("end_date", "first")).sort_index()
    dates = ret_mat.index
    all_dates = [d for d in dates if d >= periods["exec_date"].min()]
    nav_dates = all_dates
    nav_long = pd.Series(1.0, index=nav_dates)
    nav_net = pd.Series(1.0, index=nav_dates)
    idx_ret = idx_close["中证500"].pct_change().reindex(nav_dates).fillna(0.0)
    hedge_daily = cfg.HEDGE_COST_ANNUAL / 252.0

    holdings_log, turnover_log = [], []
    w_old = pd.Series(dtype=float)   # 上期持仓在调仓日收盘时的漂移权重
    prev_exec = None

    for sig, row in periods.iterrows():
        t0, t1 = row["exec_date"], row["end_date"]
        sel = pick_portfolio(panel[panel["signal_date"] == sig], score_col)
        codes = list(sel["code6"])
        k = len(codes)
        if k == 0:
            continue
        # 上一期漂移至 t0 的权重
        if prev_exec is not None and len(w_old) > 0:
            seg = ret_mat.loc[(ret_mat.index > prev_exec) & (ret_mat.index <= t0), [c for c in w_old.index if c in ret_mat.columns]]
            if len(seg) > 0:
                grow = (1 + seg).prod()
                w_old = (w_old.reindex(grow.index).fillna(0.0) * grow)
                w_old = w_old / w_old.sum()
        # 调仓日（t0 之后第一天开始记为可交易）；调仓发生在 t0 收盘
        w_new = pd.Series(1.0 / k, index=codes)
        union = w_old.index.union(w_new.index)
        turnover = (w_new.reindex(union).fillna(0) - w_old.reindex(union).fillna(0)).abs().sum()
        cost = turnover * cfg.TRADE_COST
        turnover_log.append({"signal_date": sig, "exec_date": t0, "end_date": t1, "n_stocks": k,
                             "turnover": turnover, "cost": cost})
        for c in codes:
            holdings_log.append({"signal_date": sig, "exec_date": t0, "code6": c})

        # 持有期：t0 之后到 t1（含 t1）的交易日；用累计乘积方式填充全局净值
        seg_dates = [d for d in nav_dates if (d > t0) and (d <= t1)]
        lvl_long, lvl_net = 1.0, 1.0
        lvls_l, lvls_n = {}, {}
        w = w_new.copy()
        for j, d in enumerate(seg_dates):
            r = ret_mat.loc[d].reindex(w.index).fillna(0.0)
            rp = float((w * r).sum())
            w = w * (1 + r)
            if w.sum() > 0:
                w = w / w.sum()
            rm = float(idx_ret.loc[d]) if d in idx_ret.index else 0.0
            c_day = cost if j == 0 else 0.0
            lvl_long *= (1 + rp)
            lvl_net *= (1 + rp - rm - hedge_daily - c_day)
            lvls_l[d] = lvl_long
            lvls_n[d] = lvl_net
        # 记录本期末权重（漂移后）
        w_old = w.copy()
        prev_exec = t1
        # 把本段累计水平写入全局序列
        base_long = nav_long.loc[:t0].iloc[-1] if len(nav_long.loc[:t0]) else 1.0
        base_net = nav_net.loc[:t0].iloc[-1] if len(nav_net.loc[:t0]) else 1.0
        for d in seg_dates:
            nav_long.loc[d] = base_long * lvls_l[d]
            nav_net.loc[d] = base_net * lvls_n[d]
        # 填充段内未覆盖日期（不应出现）

    # 段与段之间可能有一天重叠/缺口：用 ffill 后重新归一化（每日收益形态不变）
    nav_long = nav_long.ffill()
    nav_net = nav_net.ffill()
    out = pd.DataFrame({f"{name}_多头": nav_long, f"{name}_中性": nav_net})
    return out, pd.DataFrame(holdings_log), pd.DataFrame(turnover_log)


# ----------------------------------------------------------------------------- 指标
def calc_metrics(nav, daily_ret, benchmark_nav=None, freq=252):
    nav = nav.dropna()
    r = daily_ret.dropna()
    n = len(r)
    ann_ret = nav.iloc[-1] ** (freq / n) - 1
    ann_vol = r.std(ddof=1) * np.sqrt(freq)
    sharpe = (ann_ret - cfg.RF_ANNUAL) / ann_vol if ann_vol > 0 else np.nan
    cummax = nav.cummax()
    dd = nav / cummax - 1
    mdd = dd.min()
    mdd_end = dd.idxmin()
    mdd_start = nav.loc[:mdd_end].idxmax()
    calmar = ann_ret / abs(mdd) if mdd < 0 else np.nan
    monthly = (1 + r).resample("ME").prod() - 1
    out = {
        "累计收益": nav.iloc[-1] - 1,
        "年化收益": ann_ret,
        "年化波动": ann_vol,
        "夏普比率": sharpe,
        "最大回撤": mdd,
        "最大回撤开始": mdd_start.strftime("%Y-%m-%d"),
        "最大回撤结束": mdd_end.strftime("%Y-%m-%d"),
        "卡玛比率": calmar,
        "月胜率": (monthly > 0).mean(),
        "月数": int(len(monthly)),
    }
    if benchmark_nav is not None:
        common = nav.index.intersection(benchmark_nav.index)
        rb = benchmark_nav.pct_change().reindex(common).dropna()
        rp = nav.pct_change().reindex(common).dropna()
        idx = rp.index.intersection(rb.index)
        rp, rb = rp.loc[idx], rb.loc[idx]
        cov = np.cov(rp, rb)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
        corr = np.corrcoef(rp, rb)[0, 1]
        active = rp - rb
        te = active.std(ddof=1) * np.sqrt(freq)
        ann_b = (1 + benchmark_nav.loc[common[0]:common[-1]].iloc[-1] / benchmark_nav.loc[common[0]] - 1) ** (freq / n) - 1
        out.update({"基准累计收益": ann_b, "相对基准超额(年化差)": ann_ret - ann_b,
                    "Beta": beta, "相关系数": corr, "跟踪误差": te,
                    "信息比率": (ann_ret - ann_b) / te if te > 0 else np.nan})
    return out


def make_figures(nav_df, metrics_df, panel, ic_df, ic_sum, qsum):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    # 1. 净值曲线
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = {"研究模型_中性": (cfg.C_RED, "-", 2.0, "研究模型组合（市场中性）"),
              "基准模型_中性": (cfg.C_MAIN, "-", 1.6, "基准模型组合（市场中性）"),
              "沪深300": (cfg.C_GREY, "--", 1.3, "沪深300"),
              "中证500": (cfg.C_GREEN, "-.", 1.3, "中证500")}
    for col, (c, ls, lw, lab) in styles.items():
        if col in nav_df.columns:
            ax.plot(nav_df.index, nav_df[col], color=c, linestyle=ls, linewidth=lw, label=lab)
    ax.set_title("净值曲线对比（2020.02—2025.12）")
    ax.set_ylabel("净值")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_nav.png")); plt.close(fig)

    # 2. 回撤曲线
    fig, ax = plt.subplots(figsize=(9, 4))
    for col, c, ls, lab in [("研究模型_中性", cfg.C_RED, "-", "研究模型组合"), ("基准模型_中性", cfg.C_MAIN, "-", "基准模型组合")]:
        if col in nav_df.columns:
            dd = nav_df[col] / nav_df[col].cummax() - 1
            ax.plot(nav_df.index, dd * 100, color=c, linestyle=ls, linewidth=1.6, label=lab)
    ax.set_title("动态回撤（%）")
    ax.set_ylabel("回撤（%）")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_drawdown.png")); plt.close(fig)

    # 3. 分年度收益
    idx_data = pd.read_csv(os.path.join(cfg.DATA, "index_sh.000905.csv")); idx_data["date"] = pd.to_datetime(idx_data["date"])
    i500 = idx_data.set_index("date")["close"].astype(float)
    idx300 = pd.read_csv(os.path.join(cfg.DATA, "index_sh.000300.csv")); idx300["date"] = pd.to_datetime(idx300["date"])
    i300 = idx300.set_index("date")["close"].astype(float)
    yearly = {}
    for col in ["研究模型_中性", "基准模型_中性"]:
        r = nav_df[col].resample("YE").last().pct_change()
        first = nav_df[col].resample("YE").last()
        yearly[col] = first.pct_change()
    # 首年收益按首日净值算
    def yearly_ret(series):
        res = series.resample("YE").last().pct_change()
        y0 = series.index[0].year
        res.loc[res.index[0]] = series.loc[series.index.year == y0].iloc[-1] / 1.0 - 1
        res.index = res.index.year
        return res
    yr = pd.DataFrame({
        "研究模型": yearly_ret(nav_df["研究模型_中性"]),
        "基准模型": yearly_ret(nav_df["基准模型_中性"]),
        "沪深300": yearly_ret(i300.reindex(nav_df.index).ffill()),
        "中证500": yearly_ret(i500.reindex(nav_df.index).ffill()),
    })
    fig, ax = plt.subplots(figsize=(9, 4.5))
    yr.plot(kind="bar", ax=ax, color=[cfg.C_RED, cfg.C_MAIN, cfg.C_GREY, cfg.C_GREEN], width=0.75)
    ax.set_title("分年度收益率（%）")
    ax.set_ylabel("%"); ax.set_xlabel("")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_annual.png")); plt.close(fig)

    # 4. 研究组合月度收益热力图
    r = nav_df["研究模型_中性"].pct_change().dropna()
    m = (1 + r).resample("ME").prod() - 1
    tab = pd.DataFrame({"year": m.index.year, "month": m.index.month, "ret": m.values * 100}).pivot(index="year", columns="month", values="ret")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    vmax = np.nanmax(np.abs(tab.values))
    im = ax.imshow(tab.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels([f"{i}月" for i in range(1, 13)])
    ax.set_yticks(range(len(tab.index))); ax.set_yticklabels(tab.index)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("研究模型组合月度收益率（%）")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.savefig(os.path.join(cfg.FIG, "fig_heatmap.png")); plt.close(fig)

    # 5. IC 均值柱状图（仅展示主模型与基准/研究因子）
    cn = {"size": "小市值", "ep": "EP", "bp": "BP", "roe": "ROE", "lowvol": "低波动", "rev": "反转",
          "lowturn": "低换手", "基准模型": "基准模型", "研究模型": "研究模型"}
    keep = ["size", "ep", "bp", "roe", "lowvol", "rev", "lowturn", "基准模型", "研究模型"]
    ic_plot = ic_sum[ic_sum["factor"].isin(keep)].reset_index(drop=True)
    qsum = qsum[qsum["factor"].isin(keep)].reset_index(drop=True)
    ic_sum = ic_plot
    fig, ax = plt.subplots(figsize=(9.5, 4))
    x = np.arange(len(ic_sum)); vals = ic_sum["ic_mean"].values * 100
    colors = [cfg.C_MAIN] * (len(ic_sum) - 2) + [cfg.C_ORANGE, cfg.C_RED]
    ax.bar(x, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.15 if v >= 0 else -0.35), f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([cn[f] for f in ic_sum["factor"]])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("月度 RankIC 均值（%）")
    ax.set_title("各因子月度 RankIC 均值")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_ic_bar.png")); plt.close(fig)

    # 6. 五分组年化收益柱状图
    fig, ax = plt.subplots(figsize=(10, 4.2))
    cols = [f"G{i}_ann" for i in range(1, cfg.N_GROUPS + 1)]
    x = np.arange(len(qsum)); w = 0.16
    for i, c in enumerate(cols):
        ax.bar(x + (i - 2) * w, qsum[c].values * 100, width=w, label=f"第{i+1}组")
    ax.set_xticks(x); ax.set_xticklabels([cn[f] for f in qsum["factor"]])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("年化收益（%）"); ax.set_title("因子五分组年化收益（持有期收益，等权）")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_quintile.png")); plt.close(fig)


if __name__ == "__main__":
    panel = load_panel()
    ret_mat, amount = load_daily_matrix()
    idx_close = load_index_close()
    print("panel months", panel["signal_date"].nunique(), flush=True)

    res, hold_res, turn_res = simulate(panel, ret_mat, idx_close, "score_research", "研究模型")
    res_b, hold_base, turn_base = simulate(panel, ret_mat, idx_close, "score_base", "基准模型")

    nav = pd.concat([res, res_b], axis=1)
    nav["中证500"] = idx_close["中证500"].reindex(nav.index).ffill() / idx_close["中证500"].reindex(nav.index).ffill().iloc[0]
    nav["沪深300"] = idx_close["沪深300"].reindex(nav.index).ffill() / idx_close["沪深300"].reindex(nav.index).ffill().iloc[0]

    nav.to_csv(os.path.join(cfg.OUT, "backtest_nav.csv"), encoding="utf-8-sig", index_label="date")
    pd.concat([hold_res.assign(portfolio="研究模型"), hold_base.assign(portfolio="基准模型")]).to_csv(
        os.path.join(cfg.OUT, "backtest_holdings.csv"), index=False, encoding="utf-8-sig")
    pd.concat([turn_res.assign(portfolio="研究模型"), turn_base.assign(portfolio="基准模型")]).to_csv(
        os.path.join(cfg.OUT, "holding_turnover.csv"), index=False, encoding="utf-8-sig")

    rows = {}
    for col in ["研究模型_中性", "基准模型_中性"]:
        r = nav[col].pct_change().fillna(0)
        rows[col] = calc_metrics(nav[col], r.iloc[1:], nav["中证500"])
    for col in ["沪深300", "中证500"]:
        r = nav[col].pct_change().fillna(0)
        rows[col] = calc_metrics(nav[col], r.iloc[1:], None)
    # 多头腿
    for col, bm in [("研究模型_多头", "中证500"), ("基准模型_多头", "中证500")]:
        r = nav[col].pct_change().fillna(0)
        rows[col] = calc_metrics(nav[col], r.iloc[1:], nav[bm])

    mdf = pd.DataFrame(rows).T
    mdf.index.name = "组合"
    mdf.to_csv(os.path.join(cfg.OUT, "backtest_metrics.csv"), encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(mdf.round(4).to_string())

    # 图表（依赖因子检验结果）
    if os.path.exists(os.path.join(cfg.OUT, "ic_summary.csv")):
        ic_sum = pd.read_csv(os.path.join(cfg.OUT, "ic_summary.csv"))
        qsum = pd.read_csv(os.path.join(cfg.OUT, "quintile_summary.csv"))
        make_figures(nav, mdf, panel, None, ic_sum, qsum)
    print("DONE")