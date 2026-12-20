# -*- coding: utf-8 -*-
"""
01_fetch_data.py
获取本项目所需的全部原始数据并保存到 data/ 目录：
  1. 中证500指数历史成分股（每个月末截面，用于构造时点股票池，避免幸存者偏差）
  2. 成分股日线行情与估值（收盘价、涨跌幅、换手率、成交额、交易状态、ST标记、PE_TTM、PB_MRQ）
  3. 指数日线（中证500、沪深300、中证1000）
  4. 季度业绩报表（ROE、每股净资产、每股收益、行业、公告日期）

数据来源：
  - Baostock（证券宝）免费接口：成分股、日线行情、指数
  - 东方财富业绩报表（经 akshare 封装）：季度财务指标

脚本采用逐项落盘、断点续传设计：中途断线后重新运行即可从断点继续。
"""
import os
import time
import socket
import pandas as pd
import baostock as bs
import akshare as ak

socket.setdefaulttimeout(25)  # 防止 baostock 连接挂起

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
DAILY_DIR = os.path.join(DATA, "daily")
CONS_FILE = os.path.join(DATA, "zz500_constituents.csv")
os.makedirs(DAILY_DIR, exist_ok=True)

START = "2019-01-02"
END = "2025-12-31"


def log(*a):
    print(*a, flush=True)


def bs_login():
    try:
        bs.logout()
    except Exception:
        pass
    for _ in range(5):
        try:
            r = bs.login()
            if r.error_code == "0":
                return True
        except Exception as e:
            log("login err", e)
        time.sleep(2)
    return False


def bs_rows(query_fn, *args, **kwargs):
    """执行 baostock 查询并返回行列表，失败返回 None；遇到网络异常会重连"""
    for attempt in range(4):
        try:
            rs = query_fn(*args, **kwargs)
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code == "0":
                return rows
            log("query error", rs.error_code, rs.error_msg)
        except Exception as e:
            log("query exception", type(e).__name__, str(e)[:80])
            bs_login()
        time.sleep(1.5)
    return None


def month_end_dates(start="2019-12", end="2025-12"):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start=start, end=end, freq="ME")]


def quarter_ends():
    qs = []
    for y in range(2018, 2026):
        for md in ["03-31", "06-30", "09-30", "12-31"]:
            d = f"{y}-{md}"
            if "2018-03-31" <= d <= "2025-09-30":
                qs.append(d)
    return qs


def fetch_constituents():
    done = set()
    if os.path.exists(CONS_FILE):
        done = set(pd.read_csv(CONS_FILE, usecols=["snapshot_date"], dtype=str)["snapshot_date"].unique())
    for d in month_end_dates():
        if d in done:
            continue
        rows = bs_rows(bs.query_zz500_stocks, date=d)
        if rows is None:
            log("FAILED constituent", d); continue
        df = pd.DataFrame(rows, columns=["update_date", "code", "name"])
        df["snapshot_date"] = d
        df = df[["snapshot_date", "update_date", "code", "name"]]
        df.to_csv(CONS_FILE, mode="a", header=not os.path.exists(CONS_FILE), index=False, encoding="utf-8-sig")
        log("cons", d, len(df))
        time.sleep(0.1)


def fetch_index():
    for code, name in [("sh.000905", "中证500"), ("sh.000300", "沪深300"), ("sh.000852", "中证1000")]:
        path = os.path.join(DATA, f"index_{code}.csv")
        if os.path.exists(path):
            continue
        rows = bs_rows(bs.query_history_k_data_plus, code,
                       "date,code,open,high,low,close,preclose,volume,amount,pctChg",
                       start_date=START, end_date=END, frequency="d", adjustflag="3")
        if rows is None:
            log("FAILED index", code); continue
        df = pd.DataFrame(rows, columns=["date", "index_code", "open", "high", "low", "close",
                                         "preclose", "volume", "amount", "pct_chg"])
        df["index_name"] = name
        df.to_csv(path, index=False, encoding="utf-8-sig")
        log("index", code, len(df))


DAILY_FIELDS = ["date", "code", "close", "volume", "amount", "turn", "pctChg", "tradestatus", "isST"]


def _daily_worker_init():
    import baostock as _bs
    socket.setdefaulttimeout(30)
    try:
        _bs.logout()
    except Exception:
        pass
    for _ in range(5):
        r = _bs.login()
        if r.error_code == "0":
            break
        time.sleep(2)


def _fetch_one(code):
    """单个股票日线：9个字段，单次请求，失败自动重连重试"""
    import baostock as _bs
    path = os.path.join(DAILY_DIR, f"{code}.csv")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return (code, 0)
    fields = ",".join(DAILY_FIELDS)
    for attempt in range(8):
        try:
            rs = _bs.query_history_k_data_plus(code, fields, start_date=START, end_date=END,
                                               frequency="d", adjustflag="3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code == "0" and len(rows) > 50:
                pd.DataFrame(rows, columns=DAILY_FIELDS).to_csv(path, index=False, encoding="utf-8-sig")
                return (code, len(rows))
            time.sleep(1.0)
        except Exception:
            try:
                _bs.login()
            except Exception:
                pass
            time.sleep(1.0)
    return (code, -1)


def fetch_daily():
    from multiprocessing import Pool
    cons = pd.read_csv(CONS_FILE, dtype={"code": str})
    codes = sorted(cons["code"].dropna().unique())
    todo = [c for c in codes if not (os.path.exists(os.path.join(DAILY_DIR, f"{c}.csv"))
                                      and os.path.getsize(os.path.join(DAILY_DIR, f"{c}.csv")) > 1000)]
    log("成分股并集数量:", len(codes), "待抓取:", len(todo))
    failed = []
    with Pool(processes=6, initializer=_daily_worker_init) as pool:
        for i, (code, n) in enumerate(pool.imap_unordered(_fetch_one, todo, chunksize=4)):
            if n < 0:
                failed.append(code)
            if (i + 1) % 50 == 0:
                log(f"daily {i+1}/{len(todo)} failed={len(failed)}")
    log("daily done, failed:", len(failed), failed[:10])


def fetch_financials():
    fin_dir = os.path.join(DATA, "fin")
    os.makedirs(fin_dir, exist_ok=True)
    for q in quarter_ends():
        path = os.path.join(fin_dir, f"{q}.csv")
        if os.path.exists(path) and os.path.getsize(path) > 100:
            continue
        df = None
        for attempt in range(4):
            try:
                df = ak.stock_yjbb_em(date=q.replace("-", ""))
                break
            except Exception as e:
                log("fin retry", q, str(e)[:80]); time.sleep(3)
        if df is None:
            log("FAILED fin", q); continue
        df["report_date"] = q
        df.to_csv(path, index=False, encoding="utf-8-sig")
        log("fin", q, df.shape)
        time.sleep(0.3)


if __name__ == "__main__":
    bs_login()
    try:
        fetch_constituents()
        fetch_index()
        fetch_daily()
        fetch_financials()
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    log("ALL DONE")