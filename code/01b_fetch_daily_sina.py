# -*- coding: utf-8 -*-
"""
01b_fetch_daily_sina.py
用新浪行情接口（akshare stock_zh_a_hist_sina，前复权）补齐每日行情：
输出字段与 baostock 版本保持一致：date, code, close, volume, amount, turn, pctChg, tradestatus, isST
  - close：前复权收盘价；volume：股；amount：元；turn：换手率(%)；pctChg：由前复权收盘价计算的涨跌幅(%)
  - tradestatus：成交量>0 记为 1；isST：按成分股名称是否含 ST 标记
"""
import os
import time
import pandas as pd
import akshare as ak
import config as cfg

DAILY_DIR = os.path.join(cfg.DATA, "daily")
FIELDS = ["date", "code", "close", "volume", "amount", "turn", "pctChg", "tradestatus", "isST"]


def main():
    cons = pd.read_csv(os.path.join(cfg.DATA, "zz500_constituents.csv"), dtype={"code": str})
    codes = sorted(cons["code"].dropna().unique())
    name_map = cons.sort_values("snapshot_date").drop_duplicates("code", keep="last").set_index("code")["name"].to_dict()
    todo = [c for c in codes if not (os.path.exists(os.path.join(DAILY_DIR, f"{c}.csv"))
                                     and os.path.getsize(os.path.join(DAILY_DIR, f"{c}.csv")) > 2000)]
    print("total", len(codes), "todo", len(todo), flush=True)
    failed = []
    for i, c in enumerate(todo):
        ok = False
        for attempt in range(4):
            try:
                t = ak.stock_zh_a_hist_sina(symbol=c.replace(".", ""), period="daily",
                                            start_date="20190101", end_date="20251231", adjust="qfq")
                if t is None or len(t) < 30:
                    break
                t["date"] = t["date"].astype(str)
                t = t.sort_values("date").reset_index(drop=True)
                t["code"] = c
                t["close"] = pd.to_numeric(t["close"], errors="coerce")
                t["turn"] = pd.to_numeric(t["turnover"], errors="coerce") * 100
                t["pctChg"] = t["close"].pct_change() * 100
                t.loc[0, "pctChg"] = 0.0
                t["volume"] = pd.to_numeric(t["volume"], errors="coerce").fillna(0)
                t["amount"] = pd.to_numeric(t["amount"], errors="coerce")
                t["tradestatus"] = (t["volume"] > 0).astype(int).astype(str)
                t["isST"] = "1" if "ST" in str(name_map.get(c, "")) else "0"
                t[FIELDS].to_csv(os.path.join(DAILY_DIR, f"{c}.csv"), index=False, encoding="utf-8-sig")
                ok = True
                break
            except Exception as e:
                time.sleep(2 + attempt * 2)
        if not ok:
            failed.append(c)
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(todo)} failed={len(failed)}", flush=True)
        time.sleep(0.25)
    print("done failed", len(failed), failed[:30], flush=True)


if __name__ == "__main__":
    main()