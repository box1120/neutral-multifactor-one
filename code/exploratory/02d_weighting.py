# -*- coding: utf-8 -*-
"""02d_weighting.py 研究模型打分方式对比之二：滚动ICIR加权 / 半衰期加权等"""
import os
import importlib.util
import numpy as np
import pandas as pd
from scipy import stats
import config as cfg

spec = importlib.util.spec_from_file_location("bt", os.path.join(cfg.BASE, "code", "03_backtest.py"))
bt = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt)
panel = bt.load_panel()
ret_mat, amount = bt.load_daily_matrix()
idx_close = bt.load_index_close()

FS = ["size", "ep", "bp", "lowvol", "lowturn", "rev"]
dates = sorted(panel["signal_date"].unique())
ic = pd.DataFrame(index=dates, columns=FS, dtype=float)
for d in dates:
    g = panel[panel["signal_date"] == d].dropna(subset=["fwd_ret"])
    for f in FS:
        ic.loc[d, f] = stats.spearmanr(g["z_" + f], g["fwd_ret"]).statistic

def rolling_score(window, mode="icir", pool=FS, min_w=0.0):
    """按过去 window 个月（不含当月）的 IC 均值或 ICIR 确定因子权重"""
    sc = pd.Series(index=panel.index, dtype=float)
    for d in dates:
        past = ic.loc[:d].iloc[:-1].tail(window)   # 不含当月
        if len(past) < 6:
            w = pd.Series(1.0 / len(pool), index=pool)
        else:
            m = past[pool].mean(); s = past[pool].std(ddof=1)
            if mode == "ic":
                raw = m.clip(lower=0)
            else:
                raw = (m / s).clip(lower=0)
            if raw.sum() <= 0:
                w = pd.Series(1.0 / len(pool), index=pool)
            else:
                w = raw / raw.sum()
            if min_w > 0:
                w = w.clip(lower=min_w); w = w / w.sum()
        m = panel["signal_date"] == d
        sc.loc[m] = sum(w[f] * panel.loc[m, "z_" + f] for f in pool)
    return sc.fillna(0)

tests = {
    "R1 roll12 ICIR (6因子)": rolling_score(12, "icir"),
    "R2 roll24 ICIR (6因子)": rolling_score(24, "icir"),
    "R3 roll12 IC均值 (6因子)": rolling_score(12, "ic"),
    "R4 roll12 ICIR (基准+lowvol+lowturn)": rolling_score(12, "icir", pool=["size", "ep", "bp", "lowvol", "lowturn"]),
    "R5 roll12 ICIR 仅新增3因子": rolling_score(12, "icir", pool=["lowvol", "lowturn", "rev"]),
    "R6 roll12 ICIR (base+lowturn)": rolling_score(12, "icir", pool=["size", "ep", "bp", "lowturn"]),
    "R7 roll12 ICIR minw0.1 (6因子)": rolling_score(12, "icir", min_w=0.10),
}
for name, sc in tests.items():
    col = name.split()[0]
    panel["sc_" + col] = sc
    res, _, _ = bt.simulate(panel, ret_mat, idx_close, "sc_" + col, col)
    r = res[f"{col}_中性"].pct_change().fillna(0).iloc[1:]
    m = bt.calc_metrics(res[f"{col}_中性"], r, None)
    res2 = res[f"{col}_多头"]
    m2 = bt.calc_metrics(res2, res2.pct_change().fillna(0).iloc[1:], None)
    print(f"{name:40s} 中性: 年化={m['年化收益']*100:.2f}% 波动={m['年化波动']*100:.2f}% 夏普={m['夏普比率']:.2f} 回撤={m['最大回撤']*100:.1f}% 卡玛={m['卡玛比率']:.2f} | 多头年化={m2['年化收益']*100:.2f}%", flush=True)

# 保存滚动ICIR权重时间序列供查看
ic.to_csv(os.path.join(cfg.OUT, "factor_ic_timeseries.csv"), encoding="utf-8-sig")