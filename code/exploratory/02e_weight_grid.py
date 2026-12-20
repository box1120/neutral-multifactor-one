# -*- coding: utf-8 -*-
"""02e_weight_grid.py 研究模型打分权重网格（固定权重、可解释）"""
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
# 先看因子相关性
print(panel[["z_" + f for f in ["size", "ep", "bp", "lowvol", "lowturn", "rev"]]].corr().round(2).to_string())

grid = {
    "G1 0.5ep+0.5(bp,lowvol,lowturn)": 0.5 * Z["ep"] + 0.5 * (Z["bp"] + Z["lowvol"] + Z["lowturn"]) / 3,
    "G2 0.5ep+0.17bp+0.17lowvol+0.16lowturn": 0.5 * Z["ep"] + 0.17 * Z["bp"] + 0.17 * Z["lowvol"] + 0.16 * Z["lowturn"],
    "G3 0.4ep+0.2bp+0.2lowvol+0.2lowturn": 0.4 * Z["ep"] + 0.2 * Z["bp"] + 0.2 * Z["lowvol"] + 0.2 * Z["lowturn"],
    "G4 0.5ep+0.25bp+0.125lowvol+0.125lowturn": 0.5 * Z["ep"] + 0.25 * Z["bp"] + 0.125 * Z["lowvol"] + 0.125 * Z["lowturn"],
    "G5 0.5ep+0.2bp+0.15lowvol+0.15lowturn": 0.5 * Z["ep"] + 0.2 * Z["bp"] + 0.15 * Z["lowvol"] + 0.15 * Z["lowturn"],
    "G6 0.4ep+0.2bp+0.2size+0.1lowvol+0.1lowturn": 0.4 * Z["ep"] + 0.2 * Z["bp"] + 0.2 * Z["size"] + 0.1 * Z["lowvol"] + 0.1 * Z["lowturn"],
}
for name, sc in grid.items():
    col = name.split()[0]
    panel["sc_" + col] = sc
    res, _, _ = bt.simulate(panel, ret_mat, idx_close, "sc_" + col, col)
    r = res[f"{col}_中性"].pct_change().fillna(0).iloc[1:]
    m = bt.calc_metrics(res[f"{col}_中性"], r, None)
    res2 = res[f"{col}_多头"]
    m2 = bt.calc_metrics(res2, res2.pct_change().fillna(0).iloc[1:], None)
    print(f"{name:44s} 中性: 年化={m['年化收益']*100:.2f}% 波动={m['年化波动']*100:.2f}% 夏普={m['夏普比率']:.2f} 回撤={m['最大回撤']*100:.1f}% 卡玛={m['卡玛比率']:.2f} | 多头年化={m2['年化收益']*100:.2f}% 夏普={m2['夏普比率']:.2f}", flush=True)