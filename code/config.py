# -*- coding: utf-8 -*-
"""全局参数配置"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# ---- 样本与调仓 ----
SAMPLE_START = "2020-01-01"      # 信号起点（2020年1月末首次调仓）
SAMPLE_END = "2025-12-31"
SIGNAL_MONTHS = ("2020-01", "2025-11")   # 月末生成信号的自然月范围
MIN_LISTED_DAYS = 250            # 上市满约1年才纳入
TOP_QUANTILE = 0.2               # 多头组合取综合得分前20%
N_GROUPS = 5                     # 因子分组回测组数

# 研究模型因子列表（在基准模型 市值+EP+BP 基础上加入，经因子检验后确定）
# 研究模型因子权重：与各因子单因子 IC 均值成正比并取整
# IC 均值：BP 0.047、低波动 0.061、低换手 0.054、EP 0.032、反转 0.018、市值 0.009
# 市值 IC 接近 0 被剔除；其余五因子取 BP 25%、低波动 25%、低换手 25%、EP 20%、反转 5%
RESEARCH_WEIGHTS = {"ep": 0.20, "bp": 0.25, "lowvol": 0.25, "lowturn": 0.25, "rev": 0.05}
RESEARCH_FACTORS = list(RESEARCH_WEIGHTS.keys())

# ---- 成本假设 ----
TRADE_COST = 0.0012              # 单边交易成本（佣金+印花税+滑点）
HEDGE_COST_ANNUAL = 0.03         # 股指期货年化对冲成本（贴水）
RF_ANNUAL = 0.015                # 无风险利率

# ---- 产品费率假设 ----
MGMT_FEE = 0.012                 # 管理费 1.2%/年
PERF_FEE = 0.20                  # 业绩报酬 20%
HURDLE = 0.05                    # 业绩报酬计提门槛（年化 5%）

# ---- 绘图 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 10.5

C_MAIN = "#1f4e79"
C_RED = "#c0392b"
C_GREEN = "#2e7d32"
C_GREY = "#7f8c8d"
C_ORANGE = "#d35400"