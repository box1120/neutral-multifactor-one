# -*- coding: utf-8 -*-
"""
02_factors.py
构造时点股票池与月频因子面板，完成因子有效性检验：
  - 基准因子：市值、EP、BP
  - 研究因子：在基准上加入 ROE（质量）、低波动、短期反转
  - 预处理：去极值(MAD)、标准化、行业中性化（非市值因子再做市值中性化）
  - 检验：月度 RankIC、五分组回测

输出：
  output/factor_panel.csv      因子面板（含下期持有期收益）
  output/ic_summary.csv        IC 检验汇总
  output/quintile_summary.csv  五分组年化收益
  output/spread_summary.csv    多空价差检验
  output/figures/fig_*.png
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy import stats
import config as cfg

RNG = 20241220


# ----------------------------------------------------------------------------- 数据读取
def load_daily():
    files = sorted(glob.glob(os.path.join(cfg.DATA, "daily", "*.csv")))
    dfs = [pd.read_csv(f, dtype={"code": str, "isST": str, "tradestatus": str}) for f in files]
    daily = pd.concat(dfs, ignore_index=True)
    num = ["close", "volume", "amount", "turn", "pctChg"]
    for c in num:
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    daily["code6"] = daily["code"].str.split(".").str[1]
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["code", "date"]).reset_index(drop=True)
    daily["ret"] = daily["pctChg"].fillna(0.0) / 100.0
    # 流通市值 ≈ 成交额 / (换手率/100)：该口径对前复权/不复权价格均一致
    daily["float_shares"] = np.where(daily["turn"] > 0, daily["volume"] / (daily["turn"] / 100.0), np.nan)
    daily["float_mv"] = np.where(daily["turn"] > 0, daily["amount"] * 100.0 / daily["turn"], np.nan)
    g = daily.groupby("code", sort=False)
    daily["vol60"] = g["ret"].transform(lambda x: x.rolling(60, min_periods=50).std()) * np.sqrt(252)
    daily["cum"] = g["ret"].transform(lambda x: (1 + x).cumprod())
    daily["mom20"] = g["cum"].transform(lambda x: x / x.shift(20) - 1)
    daily["mom60"] = g["cum"].transform(lambda x: x / x.shift(60) - 1)
    daily["mom120"] = g["cum"].transform(lambda x: x / x.shift(120) - 1)
    daily["turn20"] = g["turn"].transform(lambda x: x.rolling(20, min_periods=15).mean())
    daily["_illiq"] = daily["ret"].abs() / (daily["amount"] / 1e8)
    daily["illiq"] = daily.groupby("code", sort=False)["_illiq"].transform(lambda x: x.rolling(60, min_periods=40).mean())
    # 上市天数：数据起点(2019-01初)之前已上市的老股票统一记为 999，新上市股票按实际交易日累计
    first_date = g["date"].transform("min")
    daily["listed_days"] = np.where(first_date <= pd.Timestamp("2019-01-10"), 999, g.cumcount() + 1)
    return daily


def load_constituents():
    cons = pd.read_csv(os.path.join(cfg.DATA, "zz500_constituents.csv"), dtype={"code": str, "snapshot_date": str})
    cons["code6"] = cons["code"].str.split(".").str[1]
    cons["snapshot_date"] = pd.to_datetime(cons["snapshot_date"])
    return cons


def load_financials():
    files = sorted(glob.glob(os.path.join(cfg.DATA, "fin", "*.csv")))
    fin = pd.concat([pd.read_csv(f, dtype={"股票代码": str}) for f in files], ignore_index=True)
    fin = fin.rename(columns={"股票代码": "code6", "每股收益": "eps", "每股净资产": "bps", "净资产收益率": "roe",
                              "所处行业": "industry", "最新公告日期": "ann_date", "report_date": "report_date",
                              "销售毛利率": "gross_margin", "净利润-同比增长": "np_yoy",
                              "营业总收入-同比增长": "rev_yoy"})
    fin["ann_date"] = pd.to_datetime(fin["ann_date"], errors="coerce")
    fin["report_date"] = pd.to_datetime(fin["report_date"])
    # 财报可用日 = min(公告日, 法定披露截止日)
    # 法定截止日：Q1→4月30日；Q2→8月31日；Q3→10月31日；Q4→次年4月30日
    q = fin["report_date"].dt.quarter; y = fin["report_date"].dt.year
    deadline = pd.to_datetime(np.where(q == 1, pd.Series(y).astype(str) + "-04-30",
                              np.where(q == 2, pd.Series(y).astype(str) + "-08-31",
                              np.where(q == 3, pd.Series(y).astype(str) + "-10-31",
                                       pd.Series(y + 1).astype(str) + "-04-30"))))
    deadline_s = pd.Series(deadline, index=fin.index)
    fin["ann_date"] = np.minimum(fin["ann_date"].fillna(deadline_s), deadline_s)
    for c in ["eps", "bps", "roe", "gross_margin", "np_yoy", "rev_yoy"]:
        fin[c] = pd.to_numeric(fin[c], errors="coerce")
    fin = fin.dropna(subset=["ann_date"]).sort_values(["code6", "ann_date", "report_date"])
    fin = fin.drop_duplicates(subset=["code6", "report_date"], keep="last")

    # 计算 EPS_TTM：Q4 用全年；其余季度 = 本期累计 + 上一年全年 - 上年同期累计
    # 注意：上一年全年报告与上年同期报告都在本期报告之前已披露，不引入未来信息
    fin["year"] = fin["report_date"].dt.year
    fin["q"] = fin["report_date"].dt.quarter
    ann = fin[fin["q"] == 4][["code6", "year", "eps"]].rename(columns={"eps": "eps_annual"})
    ann["year"] = ann["year"] + 1
    cum = fin[["code6", "year", "q", "eps"]].copy()
    cum["year"] = cum["year"] + 1
    cum = cum.rename(columns={"eps": "eps_prev_same"})
    fin = fin.merge(ann, on=["code6", "year"], how="left")
    fin = fin.merge(cum, on=["code6", "year", "q"], how="left")
    fin["eps_ttm"] = np.where(fin["q"] == 4, fin["eps"], fin["eps"] + fin["eps_annual"] - fin["eps_prev_same"])
    return fin[["code6", "ann_date", "report_date", "eps", "eps_ttm", "bps", "roe", "gross_margin",
                "np_yoy", "rev_yoy", "industry"]]


def load_index():
    idx = pd.concat([pd.read_csv(os.path.join(cfg.DATA, f"index_{c}.csv"), dtype={"date": str})
                     for c in ["sh.000905", "sh.000300", "sh.000852"]], ignore_index=True)
    idx["date"] = pd.to_datetime(idx["date"])
    idx["pct_chg"] = pd.to_numeric(idx["pct_chg"], errors="coerce")
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    return idx


# ----------------------------------------------------------------------------- 预处理工具
def winsorize(s, k=3.0):
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        return s.clip(lo, hi)
    return s.clip(med - k * 1.4826 * mad, med + k * 1.4826 * mad)


def zscore(s):
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return s * 0.0
    return (s - s.mean()) / sd


def neutralize(y, dummies):
    X = np.column_stack([np.ones(len(y))] + [d.values for _, d in dummies.items()])
    beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    resid = y.values - X @ beta
    return pd.Series(resid, index=y.index)


def prepare_dummies(df, min_count=5):
    ind = df["industry"].fillna("其他").replace("", "其他")
    vc = ind.value_counts()
    small = vc[vc < min_count].index
    ind = ind.where(~ind.isin(small), "其他")
    return pd.get_dummies(ind, prefix="ind", dtype=float)


# ----------------------------------------------------------------------------- 因子面板
FACTORS = ["size", "ep", "bp", "roe", "lowvol", "rev"]
CAND = ["roe_ttm", "gm", "np_yoy", "rev_yoy", "lowturn", "mom60", "mom120", "illiq"]
FACTOR_CN = {"size": "小市值", "ep": "EP", "bp": "BP", "roe": "ROE(质量)", "lowvol": "低波动", "rev": "反转",
             "roe_ttm": "ROE_TTM", "gm": "毛利率", "np_yoy": "净利增速", "rev_yoy": "营收增速",
             "lowturn": "低换手", "mom60": "60日动量", "mom120": "120日动量", "illiq": "非流动性",
             "score_base": "基准模型", "score_research": "研究模型"}


def build_panel(daily, cons, fin, idx):
    cal = idx[idx["index_name"] == "中证500"]["date"].sort_values().drop_duplicates().reset_index(drop=True)
    months = pd.period_range(cfg.SIGNAL_MONTHS[0], cfg.SIGNAL_MONTHS[1], freq="M")
    signal_dates = []
    for m in months:
        d = cal[(cal.dt.year == m.year) & (cal.dt.month == m.month)].max()
        signal_dates.append(d)
    signal_dates = sorted(pd.Series(signal_dates).dropna().unique())
    signal_dates = [pd.Timestamp(d) for d in signal_dates]
    exec_map = {}
    for t in signal_dates:
        nxt = cal[cal > t]
        exec_map[t] = nxt.iloc[0] if len(nxt) else pd.NaT
    # 最后一个持有期的结束日：最后一个执行日之后的下一个调仓日（若信号已到期末则取样本末）
    exec_dates = [exec_map[t] for t in signal_dates]

    # 每日累计净值矩阵（列名为 6 位代码，用于计算持有期收益）
    daily_cum = daily.pivot_table(index="date", columns="code6", values="cum", aggfunc="last")
    idx_close = idx[idx["index_name"] == "中证500"].set_index("date")["close"]

    cons_by_date = {d: g for d, g in cons.groupby("snapshot_date")}

    rows = []
    for i, t in enumerate(signal_dates):
        m = t.to_period("M")
        snap_date = cons_by_date.get(pd.Timestamp(year=m.year, month=m.month, day=1) + pd.offsets.MonthEnd(0))
        if snap_date is None:
            # 找最接近的当月截图
            cand = [d for d in cons_by_date if d.year == m.year and d.month == m.month]
            snap_date = cons_by_date[cand[0]] if cand else None
        if snap_date is None:
            continue
        uni = snap_date[["code6", "name"]].drop_duplicates("code6")

        px = daily[daily["date"] == t].set_index("code6")
        df = uni.merge(px[["close", "tradestatus", "isST", "turn", "volume", "float_mv",
                            "vol60", "mom20", "mom60", "mom120", "turn20", "illiq",
                            "listed_days"]].reset_index(), on="code6", how="inner")
        # 基础过滤：停牌、ST、上市不足 250 交易日、数据缺失
        df = df[(df["tradestatus"] == "1") & (df["isST"] == "0") & (df["listed_days"] >= cfg.MIN_LISTED_DAYS)]
        df = df.dropna(subset=["float_mv", "vol60", "mom20"])

        # 对齐最新已公告财务数据
        f_t = fin[fin["ann_date"] <= t]
        f_t = f_t.sort_values(["code6", "report_date", "ann_date"]).drop_duplicates("code6", keep="last")
        df = df.merge(f_t[["code6", "eps_ttm", "bps", "roe", "gross_margin", "np_yoy", "rev_yoy",
                           "industry", "report_date"]], on="code6", how="left")

        df["size"] = -np.log(df["float_mv"])                      # 小市值为高分
        df["ep"] = df["eps_ttm"] / df["close"]                     # 盈利收益率 EP = EPS_TTM / P
        df["ep"] = df["ep"].fillna(df["ep"].quantile(0.01))        # 亏损股给最低分位
        df["bp"] = df["bps"] / df["close"]                         # 账面市值比 BP = BPS / P
        df["bp"] = df["bp"].fillna(df["bp"].quantile(0.01))
        df["roe"] = df["roe"].fillna(df["roe"].median())
        df["lowvol"] = -df["vol60"]
        df["rev"] = -df["mom20"]
        # 备选因子（用于因子筛选研究）
        df["roe_ttm"] = (df["eps_ttm"] / df["bps"].where(df["bps"] > 0)).fillna(df["roe"].median())
        df["gm"] = df["gross_margin"].fillna(df["gross_margin"].median())
        df["np_yoy"] = df["np_yoy"].fillna(df["np_yoy"].median()).clip(-300, 300)
        df["rev_yoy"] = df["rev_yoy"].fillna(df["rev_yoy"].median()).clip(-100, 300)
        df["lowturn"] = -df["turn20"]
        df["mom60"] = df["mom60"]
        df["mom120"] = df["mom120"]
        df["illiq"] = df["illiq"]
        df = df.dropna(subset=["lowturn", "mom60", "mom120", "illiq"])

        # 去极值 + 标准化
        z = pd.DataFrame(index=df.index)
        for f in FACTORS + CAND:
            z[f] = zscore(winsorize(df[f]))

        # 行业中性化；除市值外的因子再做市值中性化（对原始 ln 市值）
        dummies = prepare_dummies(df)
        size_z = zscore(df["float_mv"].apply(np.log))
        for f in FACTORS + CAND:
            if f == "size":
                resid = neutralize(z[f], dummies)
            else:
                dd = dummies.copy()
                dd["_size"] = size_z
                resid = neutralize(z[f], dd)
            z[f] = zscore(resid)

        out = df[["code6", "name", "industry", "float_mv"]].copy()
        out["signal_date"] = t
        for f in FACTORS + CAND:
            out["raw_" + f] = df[f].values
            out["z_" + f] = z[f].values
        out["score_base"] = out[["z_size", "z_ep", "z_bp"]].mean(axis=1)
        wts = pd.Series({("z_" + k): v for k, v in cfg.RESEARCH_WEIGHTS.items()})
        Z = out[wts.index]
        out["score_research"] = (Z * wts).sum(axis=1, skipna=True) / ((Z.notna() * wts).sum(axis=1).replace(0, np.nan))
        out["exec_date"] = exec_dates[i]
        out["end_date"] = exec_dates[i + 1] if i + 1 < len(exec_dates) else cal.max()
        rows.append(out)

    panel = pd.concat(rows, ignore_index=True)

    # 计算持有期收益：执行日收盘 -> 下一执行日收盘
    def period_ret(row):
        s, e = row["exec_date"], row["end_date"]
        col = row["code6"]
        if col not in daily_cum.columns:
            return np.nan
        a = daily_cum.at[s, col] if s in daily_cum.index else np.nan
        b = daily_cum.at[e, col] if e in daily_cum.index else np.nan
        return b / a - 1 if np.isfinite(a) and np.isfinite(b) and a > 0 else np.nan

    cache = {}
    def period_ret_cached(s, e, col):
        key = (s, e, col)
        if key not in cache:
            if s not in daily_cum.index or e not in daily_cum.index or col not in daily_cum.columns:
                cache[key] = np.nan
            else:
                a, b = daily_cum.at[s, col], daily_cum.at[e, col]
                cache[key] = b / a - 1 if np.isfinite(a) and np.isfinite(b) and a > 0 else np.nan
        return cache[key]

    panel["fwd_ret"] = [period_ret_cached(s, e, c) for s, e, c in zip(panel["exec_date"], panel["end_date"], panel["code6"])]
    # 股票在执行日是否可交易（停牌、涨跌停）
    ex = daily[["date", "code6", "tradestatus", "pctChg"]].rename(columns={"date": "exec_date"})
    panel = panel.merge(ex, on=["exec_date", "code6"], how="left")
    panel["tradable"] = (panel["tradestatus"].fillna("0") == "1") & (panel["pctChg"].fillna(0).abs() < 9.8)
    # 下期指数收益（中证500、沪深300）
    for nm, col in [("中证500", "idx_ret_500"), ("沪深300", "idx_ret_300")]:
        ic = idx[idx["index_name"] == nm].set_index("date")["close"]
        vals = {}
        for s, e in zip(panel["exec_date"].unique(), panel["end_date"].unique()):
            if s in ic.index and e in ic.index and ic[s] > 0:
                vals[(s, e)] = ic[e] / ic[s] - 1
            else:
                vals[(s, e)] = np.nan
        panel[col] = [vals.get((s, e), np.nan) for s, e in zip(panel["exec_date"], panel["end_date"])]

    panel["signal_date"] = pd.to_datetime(panel["signal_date"])
    panel["exec_date"] = pd.to_datetime(panel["exec_date"])
    panel["end_date"] = pd.to_datetime(panel["end_date"])
    return panel


# ----------------------------------------------------------------------------- 因子检验
def ic_test(panel):
    test_cols = {f: "z_" + f for f in FACTORS + CAND}
    test_cols.update({"基准模型": "score_base", "研究模型": "score_research"})
    recs = []
    for d, g in panel.groupby("signal_date"):
        g = g.dropna(subset=["fwd_ret"])
        if len(g) < 30:
            continue
        for name, col in test_cols.items():
            ic = stats.spearmanr(g[col], g["fwd_ret"]).statistic
            recs.append({"signal_date": d, "factor": name, "ic": ic, "n": len(g)})
    ic_df = pd.DataFrame(recs)
    ic_df.to_csv(os.path.join(cfg.OUT, "ic_series.csv"), index=False, encoding="utf-8-sig")

    summ = []
    for name, g in ic_df.groupby("factor"):
        m, s = g["ic"].mean(), g["ic"].std(ddof=1)
        n = len(g)
        icir = m / s if s > 0 else np.nan
        tstat = icir * np.sqrt(n)
        summ.append({"factor": name, "ic_mean": m, "ic_std": s, "icir": icir, "t_stat": tstat,
                     "ic_positive_ratio": (g["ic"] > 0).mean(), "months": n, "avg_stocks": g["n"].mean()})
    summ = pd.DataFrame(summ)
    order = FACTORS + CAND + ["基准模型", "研究模型"]
    summ["factor"] = pd.Categorical(summ["factor"], categories=order, ordered=True)
    summ = summ.sort_values("factor")
    summ.to_csv(os.path.join(cfg.OUT, "ic_summary.csv"), index=False, encoding="utf-8-sig")
    return ic_df, summ


def quintile_test(panel):
    test_cols = {f: "z_" + f for f in FACTORS + CAND}
    test_cols.update({"基准模型": "score_base", "研究模型": "score_research"})
    recs = []
    for d, g in panel.groupby("signal_date"):
        g = g.dropna(subset=["fwd_ret"]).copy()
        if len(g) < 50:
            continue
        for name, col in test_cols.items():
            try:
                g["grp"] = pd.qcut(g[col].rank(method="first"), cfg.N_GROUPS, labels=False) + 1
            except Exception:
                continue
            gr = g.groupby("grp")["fwd_ret"].mean()
            for k, v in gr.items():
                recs.append({"signal_date": d, "factor": name, "group": int(k), "ret": v})
    q = pd.DataFrame(recs)
    q["group"] = q["group"].astype(int)
    q.to_csv(os.path.join(cfg.OUT, "quintile_series.csv"), index=False, encoding="utf-8-sig")

    piv = q.pivot_table(index=["factor", "signal_date"], columns="group", values="ret")
    summ, spread = [], []
    for name, g in piv.groupby(level="factor"):
        means = g.mean()
        ann = (1 + means) ** 12 - 1
        ls = g[cfg.N_GROUPS] - g[1]
        m, s = ls.mean(), ls.std(ddof=1)
        n = len(ls)
        mono = stats.spearmanr(range(1, cfg.N_GROUPS + 1), means.values).statistic
        rec = {"factor": name, "monotonicity": mono}
        for k in range(1, cfg.N_GROUPS + 1):
            rec[f"G{k}_ann"] = ann[k]
            rec[f"G{k}_monthly"] = means[k]
        summ.append(rec)
        spread.append({"factor": name, "ls_mean_monthly": m, "ls_ann": (1 + m) ** 12 - 1, "ls_std_monthly": s,
                       "ls_ir": m / s * np.sqrt(12) if s > 0 else np.nan,
                       "ls_t": m / (s / np.sqrt(n)) if s > 0 else np.nan, "months": n})
    summ = pd.DataFrame(summ); spread = pd.DataFrame(spread)
    order = FACTORS + CAND + ["基准模型", "研究模型"]
    summ["factor"] = pd.Categorical(summ["factor"], categories=order, ordered=True)
    spread["factor"] = pd.Categorical(spread["factor"], categories=order, ordered=True)
    summ = summ.sort_values("factor"); spread = spread.sort_values("factor")
    summ.to_csv(os.path.join(cfg.OUT, "quintile_summary.csv"), index=False, encoding="utf-8-sig")
    spread.to_csv(os.path.join(cfg.OUT, "spread_summary.csv"), index=False, encoding="utf-8-sig")
    return q, summ, spread


if __name__ == "__main__":
    print("loading...", flush=True)
    daily = load_daily()
    cons = load_constituents()
    fin = load_financials()
    idx = load_index()
    print("daily", daily.shape, "cons", cons.shape, "fin", fin.shape, flush=True)
    # 数据质量抽查
    print(daily[daily["date"] == daily["date"].max()][["code", "close", "turn", "float_mv", "amount"]].head(3).to_string())
    print("eps_ttm sample:", fin[["code6", "report_date", "eps", "eps_ttm", "bps", "roe"]].dropna().tail(3).to_string())
    panel = build_panel(daily, cons, fin, idx)
    panel.to_csv(os.path.join(cfg.OUT, "factor_panel.csv"), index=False, encoding="utf-8-sig")
    print("panel", panel.shape, "months", panel["signal_date"].nunique(), flush=True)
    ic_df, ic_sum = ic_test(panel)
    print(ic_sum.round(3).to_string())
    q, qsum, spread = quintile_test(panel)
    print(qsum.round(3).to_string())
    print(spread.round(3).to_string())
    print("DONE")