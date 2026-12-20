# -*- coding: utf-8 -*-
"""02f_weight_grid2.py 研究模型最终权重确认：EP为主因子，其余因子权重微调"""
import os
import importlib.util
import numpy as np
import pandas as pd
import config as cfg

spec = importlib.util.spec_from_file_location("bt", os.path.join(cfg.BASE, "code", "03_backtest.py"))
bt = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt)
panel = bt.load_panel()
ret_mat, amount = bt.load_daily_matrix()
idx_close = bt.load_index_close()
Z = {f: panel["z_" + f] for f in ["size", "ep", "bp", "lowvol", "lowturn", "rev"]}

grid = {
    "H1 .50ep .15bp .15lv .15lt .05rev": 0.50*Z["ep"] + 0.15*Z["bp"] + 0.15*Z["lowvol"] + 0.15*Z["lowturn"] + 0.05*Z["rev"],
    "H2 .45ep .15bp .15lv .15lt .10rev": 0.45*Z["ep"] + 0.15*Z["bp"] + 0.15*Z["lowvol"] + 0.15*Z["lowturn"] + 0.10*Z["rev"],
    "H3 .50ep .125bp .125lv .125lt .125rev": 0.50*Z["ep"] + 0.125*Z["bp"] + 0.125*Z["lowvol"] + 0.125*Z["lowturn"] + 0.125*Z["rev"],
    "H4 .50ep .20bp .15lv .15lt (G5)": 0.50*Z["ep"] + 0.20*Z["bp"] + 0.15*Z["lowvol"] + 0.15*Z["lowturn"],
    "H5 .50ep .1667bp .1667lv .1667lt (G1)": 0.50*Z["ep"] + (Z["bp"] + Z["lowvol"] + Z["lowturn"])/6,
}
for name, sc in grid.items():
    col = name.split()[0]
    panel["sc_" + col] = sc
    res, _, _ = bt.simulate(panel, ret_mat, idx_close, "sc_" + col, col)
    r = res[f"{col}_中性"].pct_change().fillna(0).iloc[1:]
    m = bt.calc_metrics(res[f"{col}_中性"], r, None)
    res2 = res[f"{col}_多头"]
    m2 = bt.calc_metrics(res2, res2.pct_change().fillna(0).iloc[1:], None)
    # 分年度中性收益
    yr = res[f"{col}_中性"].resample("YE").last().pct_change()
    yr.iloc[0] = res[f"{col}_中性"].loc[:"2020-12-31"].iloc[-1] - 1
    ys = " ".join(f"{d.year}:{v*100:+.1f}%" for d, v in yr.items())
    print(f"{name:38s} 中性年化={m['年化收益']*100:.2f}% 夏普={m['夏普比率']:.2f} 回撤={m['最大回撤']*100:.1f}% 卡玛={m['卡玛比率']:.2f} 多头={m2['年化收益']*100:.2f}% | {ys}", flush=True)