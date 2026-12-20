# -*- coding: utf-8 -*-
"""02b_factor_compare.py 组合打分方案对比（研究模型因子组合筛选）"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import config as cfg

panel = pd.read_csv(os.path.join(cfg.OUT, "factor_panel.csv"), dtype={"code6": str})
panel["signal_date"] = pd.to_datetime(panel["signal_date"])
print("每月股票数（前6个月/后3个月）:", panel.groupby("signal_date").size().iloc[[0, 1, 2, 3, 4, 5, -3, -2, -1]].to_dict())

combos = {
    "A size+ep+bp+lowvol": ["size", "ep", "bp", "lowvol"],
    "B +lowturn": ["size", "ep", "bp", "lowvol", "lowturn"],
    "C +lowturn+rev": ["size", "ep", "bp", "lowvol", "lowturn", "rev"],
    "D no size: ep+bp+lowvol+lowturn+rev": ["ep", "bp", "lowvol", "lowturn", "rev"],
    "E ep+bp+lowvol+lowturn": ["ep", "bp", "lowvol", "lowturn"],
    "F all base+lowvol+lowturn+rev+ill": ["size", "ep", "bp", "lowvol", "lowturn", "rev", "illiq"],
    "G base only": ["size", "ep", "bp"],
    "H base+roe+rev": ["size", "ep", "bp", "roe", "rev"],
}
rows = []
for name, fs in combos.items():
    score = panel[["z_" + f for f in fs]].mean(axis=1)
    tmp = panel.assign(sc=score)
    ics = []
    for d, g in tmp.groupby("signal_date"):
        g = g.dropna(subset=["fwd_ret"])
        if len(g) < 50:
            continue
        ics.append(stats.spearmanr(g["sc"], g["fwd_ret"]).statistic)
    ics = pd.Series(ics)
    rows.append({"combo": name, "IC": ics.mean(), "ICIR": ics.mean() / ics.std(ddof=1),
                 "t": ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)), "win": (ics > 0).mean()})
print(pd.DataFrame(rows).round(4).to_string())

# 分年度 IC（组合 C 与 A）
for name in ["A size+ep+bp+lowvol", "C +lowturn+rev", "G base only"]:
    fs = combos[name]
    tmp = panel.assign(sc=panel[["z_" + f for f in fs]].mean(axis=1))
    tmp["year"] = tmp["signal_date"].dt.year
    res = {}
    for y, gy in tmp.groupby("year"):
        ics = [stats.spearmanr(g["sc"], g["fwd_ret"]).statistic for _, g in gy.groupby("signal_date") if len(g) > 50]
        res[y] = round(np.mean(ics), 4)
    print(name, res)