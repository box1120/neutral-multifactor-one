import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
FIG = os.path.join(OUT, "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
SAMPLE_START = "2020-01-01"
SAMPLE_END = "2025-12-31"
SIGNAL_MONTHS = ("2020-01", "2025-11")
MIN_LISTED_DAYS = 250
TOP_QUANTILE = 0.2
N_GROUPS = 5
RESEARCH_WEIGHTS = {"ep": 0.20, "bp": 0.25, "lowvol": 0.25, "lowturn": 0.25, "rev": 0.05}
RESEARCH_FACTORS = list(RESEARCH_WEIGHTS.keys())
TRADE_COST = 0.0012
HEDGE_COST_ANNUAL = 0.03
RF_ANNUAL = 0.015
MGMT_FEE = 0.012
PERF_FEE = 0.20
HURDLE = 0.05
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
