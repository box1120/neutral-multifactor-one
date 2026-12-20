# -*- coding: utf-8 -*-
"""02g_final_weights.py 修复 EPS_TTM 后的研究模型权重对比（IC 与中性回测）"""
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
Z = {f: panel["z_" + f] for f in ["size", "ep", "bp", "lowvol", "lowturn", "rev"]}
dates = sorted(panel["signal_date"].unique())

def score(w):
    s = sum(v * Z[k] for k, v in w.items())
    return s

def ic_stat(sc):
    r = []
    for d in dates:
        g = panel[(panel["signal_date"] == d)].dropna(subset=["fwd_ret"])
        r.append(stats.spearmanr(sc[g.index], g["fwd_ret"]).statistic)
    r = np.array(r, dtype=float)
    r = r[np.isfinite(r)]
    return r.mean(), r.mean() / r.std(ddof=1) * np.sqrt(len(r))

grid = {
    "B0 基准 size+ep+bp": {"size": 1/3, "ep": 1/3, "bp": 1/3},
    "W1 等权5 size+ep+bp+lv+lt": {"size": .2, "ep": .2, "bp": .2, "lowvol": .2, "lowturn": .2},
    "W2 等权6 +rev": {"size": 1/6, "ep": 1/6, "bp": 1/6, "lowvol": 1/6, "lowturn": 1/6, "rev": 1/6},
    "W3 去size 等权5 ep+bp+lv+lt+rev": {"ep": .2, "bp": .2, "lowvol": .2, "lowturn": .2, "rev": .2},
    "W4 去size 等权4 ep+bp+lv+lt": {"ep": .25, "bp": .25, "lowvol": .25, "lowturn": .25},
    "W5 .20ep .25bp .25lv .20lt .10rev": {"ep": .20, "bp": .25, "lowvol": .25, "lowturn": .20, "rev": .10},
    "W6 .15ep .25bp .30lv .25lt .05rev": {"ep": .15, "bp": .25, "lowvol": .30, "lowturn": .25, "rev": .05},
    "W7 去size .15ep .30bp .25lv .25lt .05rev": {"ep": .15, "bp": .30, "lowvol": .25, "lowturn": .25, "rev": .05},
    "W8 等权5 含size 不含ep": {"size": .2, "bp": .2, "lowvol": .2, "lowturn": .2, "rev": .2},
}
for name, w in grid.items():
    col = name.split()[0]
    sc = score(w)
    panel["sc_" + col] = sc
    icm, ict = ic_stat(sc)
    res, _, _ = bt.simulate(panel, ret_mat, idx_close, "sc_" + col, col)
    r = res[f"{col}_中性"].pct_change().fillna(0).iloc[1:]
    m = bt.calc_metrics(res[f"{col}_中性"], r, None)
    res2 = res[f"{col}_多头"]
    m2 = bt.calc_metrics(res2, res2.pct_change().fillna(0).iloc[1:], None)
    print(f"{name:42s} IC={icm:.3f} t={ict:.2f} | 中性 年化={m['年化收益']*100:.2f}% 波动={m['年化波动']*100:.2f}% 夏普={m['夏普比率']:.2f} 回撤={m['最大回撤']*100:.1f}% 卡玛={m['卡玛比率']:.2f} | 多头={m2['年化收益']*100:.2f}% 夏普={m2['夏普比率']:.2f}", flush=True)