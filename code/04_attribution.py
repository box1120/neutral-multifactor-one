# -*- coding: utf-8 -*-
"""
04_attribution.py
收益归因与风险分析：
  1. 每月横截面回归：个股超额收益(相对中证500) = α + Σ β_k × 标准化因子_k + ε
     → 得到各因子的月度收益 λ_k,t 与截距 α_t
  2. 组合收益归因：组合主动收益 = α_t + Σ E_k,t × λ_k,t + 残差
     E_k,t 为组合在因子 k 上的暴露（持仓因子均值）
  3. 风格暴露时序、极端月份、回撤区间、滚动指标

输出：
  output/attribution_lambda.csv    月度因子收益与回归统计
  output/attribution_summary.csv   归因汇总（研究模型、基准模型）
  output/attribution_monthly.csv   月度归因明细
  output/exposures.csv             组合因子暴露
  output/risk_tables.csv           回撤区间、最差月份等
  output/figures/fig_attribution.png / fig_exposure.png / fig_rolling.png
"""
import os
import numpy as np
import pandas as pd
import config as cfg
import matplotlib.pyplot as plt

FACTORS = ["size", "ep", "bp", "roe", "lowvol", "rev"]
FACTOR_CN = {"size": "小市值", "ep": "EP", "bp": "BP", "roe": "ROE", "lowvol": "低波动", "rev": "反转",
             "alpha": "截距项(α)", "resid": "残差"}


def load_panel():
    p = pd.read_csv(os.path.join(cfg.OUT, "factor_panel.csv"), dtype={"code6": str})
    for c in ["signal_date", "exec_date", "end_date"]:
        p[c] = pd.to_datetime(p[c])
    return p


def pick(panel_t, score_col):
    g = panel_t[panel_t["tradable"] & panel_t["fwd_ret"].notna()].sort_values(score_col, ascending=False)
    k = max(int(round(len(g) * cfg.TOP_QUANTILE)), 1)
    return g.head(k)


def cross_section_regression(panel):
    recs = []
    zcols = ["z_" + f for f in FACTORS]
    for d, g in panel.groupby("signal_date"):
        g = g.dropna(subset=["fwd_ret", "idx_ret_500"] + zcols)
        if len(g) < 50:
            continue
        y = (g["fwd_ret"] - g["idx_ret_500"]).values
        X = np.column_stack([np.ones(len(g)), g[zcols].values])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan
        rec = {"signal_date": d, "alpha": beta[0], "r2": r2, "n": len(g)}
        for i, f in enumerate(FACTORS):
            rec["lam_" + f] = beta[i + 1]
        recs.append(rec)
    return pd.DataFrame(recs)


def attribute(panel, lam, score_col, name):
    rows = []
    for d, g in panel.groupby("signal_date"):
        sel = pick(g, score_col)
        lm = lam[lam["signal_date"] == d]
        if len(sel) == 0 or len(lm) == 0:
            continue
        lm = lm.iloc[0]
        active = sel["fwd_ret"].mean() - sel["idx_ret_500"].iloc[0]
        rec = {"signal_date": d, "portfolio": name, "active_ret": active, "alpha": lm["alpha"]}
        tot = lm["alpha"]
        for f in FACTORS:
            e = sel["z_" + f].mean()
            c = e * lm["lam_" + f]
            rec["exp_" + f] = e
            rec["contrib_" + f] = c
            tot += c
        rec["resid"] = active - tot
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize(attr, name):
    rows = []
    total = attr["active_ret"].sum()
    n = len(attr)
    rows.append({"portfolio": name, "item": "主动收益合计", "cum": total, "ann": attr["active_ret"].mean() * 12,
                 "share": 1.0, "t": attr["active_ret"].mean() / attr["active_ret"].std(ddof=1) * np.sqrt(n)})
    items = [("alpha", "alpha")] + [("contrib_" + f, f) for f in FACTORS] + [("resid", "resid")]
    for col, lab in items:
        s = attr[col]
        rows.append({"portfolio": name, "item": FACTOR_CN.get(lab, lab), "cum": s.sum(), "ann": s.mean() * 12,
                     "share": s.sum() / total if total != 0 else np.nan,
                     "t": s.mean() / s.std(ddof=1) * np.sqrt(n) if s.std(ddof=1) > 0 else np.nan})
    return pd.DataFrame(rows)


def drawdown_episodes(nav, top=4):
    nav = nav.dropna()
    peak = nav.cummax()
    dd = nav / peak - 1
    episodes = []
    in_dd = False
    start = None
    for d, v in dd.items():
        if not in_dd and v < -0.005:
            in_dd = True
            start = nav.loc[:d].idxmax()
            trough, trough_val = d, v
        elif in_dd:
            if v < trough_val:
                trough, trough_val = d, v
            if v >= -1e-9:
                episodes.append({
                    "start": start.strftime("%Y-%m-%d"), "trough": trough.strftime("%Y-%m-%d"),
                    "recover": d.strftime("%Y-%m-%d"), "depth": trough_val,
                    "days_to_trough": (trough - start).days, "days_to_recover": (d - start).days})
                in_dd = False
    if in_dd:
        episodes.append({"start": start.strftime("%Y-%m-%d"), "trough": trough.strftime("%Y-%m-%d"),
                         "recover": "未修复", "depth": trough_val,
                         "days_to_trough": (trough - start).days, "days_to_recover": np.nan})
    ep = pd.DataFrame(episodes).sort_values("depth").head(top)
    return ep


def main():
    panel = load_panel()
    lam = cross_section_regression(panel)
    lam.to_csv(os.path.join(cfg.OUT, "attribution_lambda.csv"), index=False, encoding="utf-8-sig")

    attr_r = attribute(panel, lam, "score_research", "研究模型")
    attr_b = attribute(panel, lam, "score_base", "基准模型")
    attr = pd.concat([attr_r, attr_b], ignore_index=True)
    attr.to_csv(os.path.join(cfg.OUT, "attribution_monthly.csv"), index=False, encoding="utf-8-sig")

    summ = pd.concat([summarize(attr_r, "研究模型"), summarize(attr_b, "基准模型")], ignore_index=True)
    summ.to_csv(os.path.join(cfg.OUT, "attribution_summary.csv"), index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string())

    # 风格暴露平均
    exp_cols = ["exp_" + f for f in FACTORS]
    exp_sum = attr.groupby("portfolio")[exp_cols].mean().T
    exp_sum.index = [FACTOR_CN[f] for f in FACTORS]
    exp_sum.to_csv(os.path.join(cfg.OUT, "exposure_average.csv"), encoding="utf-8-sig")
    print(exp_sum.round(3).to_string())

    # 因子收益统计
    lam_stats = lam[[c for c in lam.columns if c.startswith("lam_") or c == "alpha"]].describe().T
    lam_stats["t"] = lam[[c for c in lam.columns if c.startswith("lam_") or c == "alpha"]].mean() / \
                     lam[[c for c in lam.columns if c.startswith("lam_") or c == "alpha"]].std(ddof=1) * np.sqrt(len(lam))
    lam_stats.to_csv(os.path.join(cfg.OUT, "lambda_summary.csv"), encoding="utf-8-sig")
    print(lam_stats.round(4).to_string())

    # ---- 风险表 ----
    nav_df = pd.read_csv(os.path.join(cfg.OUT, "backtest_nav.csv"), index_col=0, parse_dates=True)
    nav_r = nav_df["研究模型_中性"]
    nav_b = nav_df["基准模型_中性"]
    ep_r = drawdown_episodes(nav_r); ep_r["portfolio"] = "研究模型"
    ep_b = drawdown_episodes(nav_b); ep_b["portfolio"] = "基准模型"
    episodes = pd.concat([ep_r, ep_b], ignore_index=True)
    episodes.to_csv(os.path.join(cfg.OUT, "drawdown_episodes.csv"), index=False, encoding="utf-8-sig")
    print(episodes.round(4).to_string())

    # 研究组合最差月份及当月因子收益
    r = attr_r.set_index("signal_date")
    worst = r.sort_values("active_ret").head(6)[["active_ret", "alpha"] + ["contrib_" + f for f in FACTORS] + ["resid"]]
    worst.to_csv(os.path.join(cfg.OUT, "worst_months.csv"), encoding="utf-8-sig")
    print(worst.round(4).to_string())

    # 年度归因
    attr_r2 = attr_r.copy(); attr_r2["year"] = attr_r2["signal_date"].dt.year
    cols = ["active_ret", "alpha"] + ["contrib_" + f for f in FACTORS] + ["resid"]
    yearly = attr_r2.groupby("year")[cols].sum() * 100
    yearly.columns = ["主动收益", "α", "小市值", "EP", "BP", "ROE", "低波动", "反转", "残差"]
    yearly.to_csv(os.path.join(cfg.OUT, "attribution_yearly.csv"), encoding="utf-8-sig")
    print(yearly.round(2).to_string())

    # ---- 图：研究模型累计归因（堆叠柱 + 主动收益折线）----
    a = attr_r.sort_values("signal_date").copy()
    a["year"] = a["signal_date"].dt.year
    ysum = a.groupby("year")[["alpha"] + ["contrib_" + f for f in FACTORS] + ["resid"]].sum() * 100
    ysum["主动收益"] = a.groupby("year")["active_ret"].sum() * 100
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bottoms_pos = np.zeros(len(ysum)); bottoms_neg = np.zeros(len(ysum))
    palette = {"alpha": "#34495e", "contrib_size": "#1f4e79", "contrib_ep": "#5dade2", "contrib_bp": "#85c1e9",
               "contrib_roe": "#27ae60", "contrib_lowvol": "#f39c12", "contrib_rev": "#c0392b", "resid": "#bdc3c7"}
    names = {"alpha": "截距α", "contrib_size": "小市值", "contrib_ep": "EP", "contrib_bp": "BP",
             "contrib_roe": "ROE", "contrib_lowvol": "低波动", "contrib_rev": "反转", "resid": "残差"}
    x = np.arange(len(ysum))
    for c in ["alpha"] + ["contrib_" + f for f in FACTORS] + ["resid"]:
        v = ysum[c].values
        b = np.where(v >= 0, bottoms_pos, bottoms_neg)
        ax.bar(x, v, bottom=b, color=palette[c], label=names[c], width=0.6)
        bottoms_pos = bottoms_pos + np.where(v >= 0, v, 0)
        bottoms_neg = bottoms_neg + np.where(v < 0, v, 0)
    ax.plot(x, ysum["主动收益"].values, "ko-", linewidth=1.5, markersize=5, label="主动收益")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(ysum.index)
    ax.set_ylabel("收益贡献（%，算术累加）")
    ax.set_title("研究模型组合：年度主动收益归因分解")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_attribution.png")); plt.close(fig)

    # ---- 图：风格暴露时序 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    exp_t = attr_r.set_index("signal_date")[exp_cols]
    exp_t.columns = [FACTOR_CN[f] for f in FACTORS]
    colors = ["#1f4e79", "#5dade2", "#85c1e9", "#27ae60", "#f39c12", "#c0392b"]
    for i, c in enumerate(exp_t.columns):
        ax.plot(exp_t.index, exp_t[c], label=c, color=colors[i], linewidth=1.4)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("研究模型组合风格暴露（持仓因子 z 值均值）")
    ax.set_ylabel("暴露")
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_exposure.png")); plt.close(fig)

    # ---- 图：滚动 12 个月收益与夏普 ----
    r_ret = nav_r.pct_change().fillna(0)
    roll_ret = (nav_r / nav_r.shift(252) - 1) * 100
    roll_sharpe = (r_ret.rolling(252).mean() * 252 - cfg.RF_ANNUAL) / (r_ret.rolling(252).std() * np.sqrt(252))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    axes[0].plot(roll_ret.index, roll_ret, color=cfg.C_RED, linewidth=1.5)
    axes[0].set_title("研究模型组合：滚动12个月收益率（%）"); axes[0].grid(alpha=0.3)
    axes[1].plot(roll_sharpe.index, roll_sharpe, color=cfg.C_MAIN, linewidth=1.5)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("滚动12个月夏普比率"); axes[1].grid(alpha=0.3)
    fig.savefig(os.path.join(cfg.FIG, "fig_rolling.png")); plt.close(fig)

    print("DONE")


if __name__ == "__main__":
    main()