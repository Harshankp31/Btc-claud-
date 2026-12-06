"""
BTC futures AI algo (research / backtest only, not financial advice).
Single file. Just run:  python btc_algo.py
"""
import os
import subprocess
import sys

# ---- auto-install missing packages ----
for pkg, mod in [("ccxt", "ccxt"), ("pandas", "pandas"), ("numpy", "numpy"),
                 ("lightgbm", "lightgbm"), ("matplotlib", "matplotlib")]:
    try:
        __import__(mod)
    except ImportError:
        print(f"Installing {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import ccxt
import numpy as np
import pandas as pd
import lightgbm as lgb

# ---------------- SETTINGS (edit here) ----------------
TIMEFRAME = "1h"        # 15m, 1h, 4h
DAYS = 730              # history to download
HORIZON = 4             # predict direction N bars ahead
THRESHOLD = 0.03        # trade only if probability edge > this (0.03 = 53%/47%)
FEE = 0.0004            # 0.04% per side
SLIPPAGE = 0.0002       # 0.02% per side
FUNDING_8H = 0.0001     # 0.01% per 8h, paid by longs, received by shorts
LEVERAGE = 1.0
SYMBOL = "BTC/USDT:USDT"
EXCHANGES = ["binanceusdm", "bybit", "okx"]   # tries in order (some block US IPs)
# ------------------------------------------------------


def download():
    os.makedirs("data", exist_ok=True)
    path = f"data/btc_{TIMEFRAME}_{DAYS}d.csv"
    if os.path.exists(path):
        print("Using cached data")
        return pd.read_csv(path, index_col="time", parse_dates=True)

    last_err = None
    for name in EXCHANGES:
        try:
            print(f"Downloading from {name} ...")
            ex = getattr(ccxt, name)({"enableRateLimit": True})
            step = ex.parse_timeframe(TIMEFRAME) * 1000
            since = ex.milliseconds() - DAYS * 86_400_000
            rows = []
            while since < ex.milliseconds():
                batch = ex.fetch_ohlcv(SYMBOL, TIMEFRAME, since=since, limit=1000)
                if not batch:
                    break
                rows += batch
                since = batch[-1][0] + step
                if len(batch) < 2:
                    break
            df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
            df["time"] = pd.to_datetime(df["time"], unit="ms")
            df = df.drop_duplicates("time").set_index("time").sort_index()
            if len(df) < 1000:
                raise RuntimeError("too little data")
            df.to_csv(path)
            print(f"Got {len(df)} candles")
            return df
        except Exception as e:
            last_err = e
            print(f"  {name} failed: {str(e)[:120]}")
    raise SystemExit(f"All exchanges failed. Last error: {last_err}")


def features(df):
    c = df["close"]
    r = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 6, 12, 24, 72):
        f[f"ret_{n}"] = c.pct_change(n)
    for n in (12, 24, 72):
        f[f"vol_{n}"] = r.rolling(n).std()
    d = c.diff()
    up = d.clip(lower=0).rolling(14).mean()
    dn = (-d.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + up / (dn + 1e-12))
    f["macd"] = (c.ewm(span=12).mean() - c.ewm(span=26).mean()) / c
    f["dist_ema50"] = c / c.ewm(span=50).mean() - 1
    v = df["volume"]
    f["vol_z"] = (v - v.rolling(48).mean()) / (v.rolling(48).std() + 1e-12)
    f["range"] = (df["high"] - df["low"]) / c
    f["close_pos"] = (c - df["low"]) / (df["high"] - df["low"] + 1e-12)
    f["hour"] = df.index.hour
    f["dow"] = df.index.dayofweek
    return f


def walk_forward(X, y, train_min, step, gap):
    prob = pd.Series(np.nan, index=X.index)
    total = (len(X) - train_min) // step + 1
    k = 0
    for start in range(train_min, len(X), step):
        end = min(start + step, len(X))
        model = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=15,
            min_child_samples=100, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, verbose=-1,
        )
        model.fit(X.iloc[: start - gap], y.iloc[: start - gap])
        prob.iloc[start:end] = model.predict_proba(X.iloc[start:end])[:, 1]
        k += 1
        if k % 10 == 0:
            print(f"  walk-forward {k}/{total}")
    return prob


def backtest(close, prob, bars_per_year):
    pos = pd.Series(0.0, index=close.index)
    pos[prob > 0.5 + THRESHOLD] = 1.0
    pos[prob < 0.5 - THRESHOLD] = -1.0
    pos = pos * LEVERAGE
    held = pos.shift(1).fillna(0.0)          # signal at close t, earn t -> t+1
    ret = close.pct_change().fillna(0.0)
    cost = held.diff().abs().fillna(0.0) * (FEE + SLIPPAGE)
    bar_hours = 24 * 365 / bars_per_year
    funding = held * FUNDING_8H * (bar_hours / 8)
    return held * ret - cost - funding, held


def report(net, bars_per_year, name):
    eq = (1 + net).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    sharpe = net.mean() / (net.std() + 1e-12) * np.sqrt(bars_per_year)
    print(f"{name:<11} return {eq.iloc[-1] - 1:8.1%} | sharpe {sharpe:5.2f} | max drawdown {dd:7.1%}")
    return eq


def main():
    df = download()
    bars_per_year = 365 * 86400 / ccxt.Exchange.parse_timeframe(TIMEFRAME)

    X = features(df)
    future = df["close"].shift(-HORIZON)
    y = (future / df["close"] - 1 > 0).astype(int)
    ok = X.notna().all(axis=1) & future.notna()
    X, y, close = X[ok], y[ok], df["close"][ok]

    print("Training (walk-forward) ...")
    prob = walk_forward(X, y, train_min=len(X) // 3, step=24 * 7, gap=HORIZON)
    net, held = backtest(close, prob, bars_per_year)

    m = prob.notna()
    print(f"\nTest bars: {int(m.sum())} | position changes: {int(held[m].diff().abs().gt(0).sum())}")
    eq = report(net[m], bars_per_year, "Strategy")
    bh = report(close.pct_change().fillna(0)[m], bars_per_year, "Buy & hold")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        eq.plot(label="Strategy")
        bh.plot(label="Buy & hold")
        plt.legend()
        plt.title("Out-of-sample equity")
        plt.tight_layout()
        plt.savefig("equity.png", dpi=120)
        print("Saved equity.png")
    except Exception as e:
        print("Plot skipped:", e)


if __name__ == "__main__":
    main()
