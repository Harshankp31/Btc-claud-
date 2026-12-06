"""BTC perpetual futures: LightGBM walk-forward backtest.
Research tool only. Not financial advice."""
import argparse
import os

import ccxt
import numpy as np
import pandas as pd
import lightgbm as lgb


def fetch_ohlcv(tf="1h", days=730, symbol="BTC/USDT:USDT", exchange="binanceusdm"):
    os.makedirs("data", exist_ok=True)
    path = f"data/btc_{tf}_{days}d.csv"
    if os.path.exists(path):
        return pd.read_csv(path, index_col="time", parse_dates=True)
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})
    step = ex.parse_timeframe(tf) * 1000
    since = ex.milliseconds() - days * 86_400_000
    rows = []
    while True:
        batch = ex.fetch_ohlcv(symbol, tf, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + step
        if len(batch) < 2 or since >= ex.milliseconds():
            break
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df = df.drop_duplicates("time").set_index("time").sort_index()
    df.to_csv(path)
    return df


def make_features(df):
    c, r = df["close"], df["close"].pct_change()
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
    """Expanding window. `gap` bars are purged so labels never leak future data."""
    prob = pd.Series(np.nan, index=X.index)
    for start in range(train_min, len(X), step):
        end = min(start + step, len(X))
        m = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=15,
            min_child_samples=100, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, verbose=-1,
        )
        m.fit(X.iloc[: start - gap], y.iloc[: start - gap])
        prob.iloc[start:end] = m.predict_proba(X.iloc[start:end])[:, 1]
    return prob


def backtest(close, prob, th, fee, slip, lev, funding, bars_per_year):
    pos = pd.Series(0.0, index=close.index)
    pos[prob > 0.5 + th] = 1.0
    pos[prob < 0.5 - th] = -1.0
    pos = pos.where(prob.notna(), 0.0) * lev
    held = pos.shift(1).fillna(0.0)  # decide at close t, earn from t to t+1
    ret = close.pct_change().fillna(0.0)
    cost = held.diff().abs().fillna(0.0) * (fee + slip)
    bar_hours = 24 * 365 / bars_per_year
    fund = held * funding * (bar_hours / 8)  # longs pay, shorts receive
    net = held * ret - cost - fund
    return net, held


def stats(net, bars_per_year, name):
    eq = (1 + net).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    sharpe = net.mean() / (net.std() + 1e-12) * np.sqrt(bars_per_year)
    print(f"{name:<12} return {eq.iloc[-1]-1:8.1%}  sharpe {sharpe:5.2f}  maxDD {dd:7.1%}")
    return eq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tf", default="1h")
    p.add_argument("--days", type=int, default=730)
    p.add_argument("--horizon", type=int, default=4, help="bars ahead to predict")
    p.add_argument("--threshold", type=float, default=0.03, help="min prob edge to trade")
    p.add_argument("--fee", type=float, default=0.0004)
    p.add_argument("--slip", type=float, default=0.0002)
    p.add_argument("--funding", type=float, default=0.0001, help="per 8h, paid by longs")
    p.add_argument("--lev", type=float, default=1.0)
    a = p.parse_args()

    df = fetch_ohlcv(a.tf, a.days)
    bpy = 365 * 86400 / ccxt.Exchange.parse_timeframe(a.tf)
    X = make_features(df)
    y = (df["close"].shift(-a.horizon) / df["close"] - 1 > 0).astype(int)
    ok = X.notna().all(axis=1) & df["close"].shift(-a.horizon).notna()
    X, y, close = X[ok], y[ok], df["close"][ok]

    prob = walk_forward(X, y, train_min=len(X) // 3, step=24 * 7, gap=a.horizon)
    net, held = backtest(close, prob, a.threshold, a.fee, a.slip, a.lev, a.funding, bpy)

    m = prob.notna()
    print(f"\nOut-of-sample bars: {m.sum()} | trades: {int(held.diff().abs().gt(0).sum())}")
    eq = stats(net[m], bpy, "Strategy")
    bh = stats(close.pct_change().fillna(0)[m], bpy, "Buy & hold")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        eq.plot(label="Strategy"); bh.plot(label="Buy&Hold")
        plt.legend(); plt.title("Walk-forward equity"); plt.savefig("equity.png", dpi=120)
        print("Saved equity.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
