# -*- coding: utf-8 -*-
"""02c_combo_backtest.py 研究模型打分方式对比：IC + 组合回测指标"""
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

def mean_z(cols):
    return panel[["z_" + c for c in cols]].mean(axis=1)

panel["sc_base"] = mean_z(["size", "ep", "bp"])
variants = {
    "V0 base": None,
    "V1 base+0.5*(lowvol,lowturn,rev)": 0.5 * panel["sc_base"] + 0.5 * mean_z(["lowvol", "lowturn", "rev"]),
    "V2 base+lowvol": mean_z(["size", "ep", "bp", "lowvol"]),
    "V3 base+lowturn": mean_z(["size", "ep", "bp", "lowturn"]),
    "V4 base+lowvol+lowturn": mean_z(["size", "ep", "bp", "lowvol", "lowturn"]),
    "V5 base+lowvol+rev": mean_z(["size", "ep", "bp", "lowvol", "rev"]),
    "V6 base+lowturn+rev": mean_z(["size", "ep", "bp", "lowturn", "rev"]),
    "V7 ep+bp+lowvol+lowturn+rev": mean_z(["ep", "bp", "lowvol", "lowturn", "rev"]),
    "V8 base+all3 equal": mean_z(["size", "ep", "bp", "lowvol", "lowturn", "rev"]),
    "V9 0.5base+0.25(lowvol)+0.25(lowturn)": 0.5 * panel["sc_base"] + 0.25 * mean_z(["lowvol"]) + 0.25 * mean_z(["lowturn"]),
}
for name, sc in variants.items():
    col = name.split()[0]
    panel["sc_" + col] = panel["sc_base"] if sc is None else sc
    res, _, _ = bt.simulate(panel, ret_mat, idx_close, "sc_" + col, col)
    r = res[f"{col}_中性"].pct_change().fillna(0).iloc[1:]
    nav = res[f"{col}_中性"]
    m = bt.calc_metrics(nav, r, None)
    ics = [stats.spearmanr(g["sc_" + col], g["fwd_ret"]).statistic for _, g in panel.groupby("signal_date") if len(g) > 50]
    print(f"{name:42s} IC={np.mean(ics):.4f} t={np.mean(ics)/np.std(ics,ddof=1)*np.sqrt(len(ics)):.2f} "
          f"年化={m['年化收益']*100:.2f}% 波动={m['年化波动']*100:.2f}% 夏普={m['夏普比率']:.2f} 回撤={m['最大回撤']*100:.1f}% 卡玛={m['卡玛比率']:.2f}", flush=True)