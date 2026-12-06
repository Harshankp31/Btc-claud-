"""
BTC futures AI algo - MOBILE VERSION (research / backtest only, not financial advice).
Needs only: numpy.   No pandas, no ccxt, no lightgbm, no matplotlib.
Works in Pydroid 3, Termux, Colab.   Run:  python btc_algo.py
"""
import json
import os
import time
from urllib.request import Request, urlopen

import numpy as np

# ---------------- SETTINGS (edit here) ----------------
TIMEFRAME = "1h"       # "15m", "1h" or "4h"
DAYS = 120             # history to download (smaller = faster)
HORIZON = 4            # predict direction N bars ahead
THRESHOLD = 0.02       # trade only if probability is beyond 0.5 +/- this
FEE = 0.0004           # 0.04% per side
SLIPPAGE = 0.0002      # 0.02% per side
FUNDING_8H = 0.0001    # 0.01% per 8h, paid by longs, received by shorts
LEVERAGE = 1.0
# ------------------------------------------------------

TF = {"15m": (900, "15m", "15"), "1h": (3600, "1h", "60"), "4h": (14400, "4h", "240")}
SEC, BINANCE_ITV, BYBIT_ITV = TF[TIMEFRAME]


def get(url):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


def from_binance():
    now = int(time.time() * 1000)
    start = now - DAYS * 86_400_000
    rows = []
    while start < now:
        url = ("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT"
               f"&interval={BINANCE_ITV}&startTime={start}&limit=1000")
        b = get(url)
        if not b:
            break
        rows += b
        start = b[-1][0] + SEC * 1000
        print(f"  {len(rows)} candles", flush=True)
        if len(b) < 2:
            break
    return [tuple(float(x) for x in r[:6]) for r in rows]


def from_bybit():
    now = int(time.time() * 1000)
    limit_t = now - DAYS * 86_400_000
    end, rows = now, []
    while end > limit_t:
        url = ("https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT"
               f"&interval={BYBIT_ITV}&end={end}&limit=1000")
        res = get(url)["result"]["list"]
        if not res:
            break
        rows += res
        end = int(res[-1][0]) - 1
        print(f"  {len(rows)} candles", flush=True)
        if len(res) < 2:
            break
    out = [tuple(float(x) for x in r[:6]) for r in rows]
    return [r for r in out if r[0] >= limit_t]


def download():
    os.makedirs("data", exist_ok=True)
    path = f"data/btc_{TIMEFRAME}_{DAYS}d.csv"
    if os.path.exists(path):
        print("Using saved data")
        return np.loadtxt(path, delimiter=",")
    rows = None
    for name, fn in (("Binance", from_binance), ("Bybit", from_bybit)):
        try:
            print(f"Downloading from {name} ...")
            rows = fn()
            if len(rows) > 500:
                break
        except Exception as e:
            print(f"  {name} failed: {str(e)[:100]}")
            rows = None
    if not rows:
        raise SystemExit("Download failed. Check internet / VPN and try again.")
    arr = np.array(sorted(set(rows)))
    arr = arr[:-1]  # drop the unfinished last candle
    np.savetxt(path, arr, delimiter=",", fmt="%.8f")
    return arr


# ---------------- features ----------------
def roll_mean(x, n):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def roll_std(x, n):
    return np.sqrt(np.maximum(roll_mean(x * x, n) - roll_mean(x, n) ** 2, 0))


def ema(x, span):
    a = 2 / (span + 1)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def lag_ret(c, n):
    out = np.full(len(c), np.nan)
    out[n:] = c[n:] / c[:-n] - 1
    return out


def make_features(t, h, l, c, v):
    r = np.zeros(len(c))
    r[1:] = c[1:] / c[:-1] - 1
    d = np.zeros(len(c))
    d[1:] = np.diff(c)
    cols = [lag_ret(c, n) for n in (1, 3, 6, 12, 24, 72)]
    cols += [roll_std(r, n) for n in (12, 24, 72)]
    up, dn = roll_mean(np.clip(d, 0, None), 14), roll_mean(np.clip(-d, 0, None), 14)
    cols.append(100 - 100 / (1 + up / (dn + 1e-12)))
    cols.append((ema(c, 12) - ema(c, 26)) / c)
    cols.append(c / ema(c, 50) - 1)
    cols.append((v - roll_mean(v, 48)) / (roll_std(v, 48) + 1e-12))
    cols.append((h - l) / c)
    cols.append((c - l) / (h - l + 1e-12))
    hour = (t // 3_600_000) % 24
    cols.append(np.sin(2 * np.pi * hour / 24))
    cols.append(np.cos(2 * np.pi * hour / 24))
    return np.column_stack(cols)


# ---------------- model: logistic regression (numpy) ----------------
def fit(X, y, epochs=300, lr=0.1, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.clip((X - mu) / sd, -5, 5)
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(epochs):
        g = 1 / (1 + np.exp(-(Z @ w + b))) - y
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return mu, sd, w, b


def predict(model, X):
    mu, sd, w, b = model
    Z = np.clip((X - mu) / sd, -5, 5)
    return 1 / (1 + np.exp(-(Z @ w + b)))


# ---------------- run ----------------
def report(net, bpy, name):
    eq = np.cumprod(1 + net)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    sharpe = net.mean() / (net.std() + 1e-12) * np.sqrt(bpy)
    print(f"{name:<11} return {eq[-1] - 1:8.1%} | sharpe {sharpe:5.2f} | max DD {dd:7.1%}")


def main():
    print("Starting ... (needs internet)", flush=True)
    data = download()
    t, c, h, l, v = data[:, 0], data[:, 4], data[:, 2], data[:, 3], data[:, 5]
    n = len(c)
    bpy = 365 * 86400 / SEC
    print(f"{n} candles loaded")

    X = make_features(t, h, l, c, v)
    f0 = 80                                   # skip warm-up rows with NaN
    y = np.zeros(n)
    y[: n - HORIZON] = (c[HORIZON:] > c[:-HORIZON]).astype(float)

    print("Training (walk-forward) ...")
    step = 7 * 86400 // SEC
    train_min = f0 + (n - f0) // 3
    prob = np.full(n, np.nan)
    for s in range(train_min, n, step):
        e = min(s + step, n)
        model = fit(X[f0: s - HORIZON], y[f0: s - HORIZON])
        prob[s:e] = predict(model, X[s:e])
        print(f"  trained {min(e, n)}/{n}", flush=True)

    pos = np.zeros(n)
    pos[prob > 0.5 + THRESHOLD] = 1.0
    pos[prob < 0.5 - THRESHOLD] = -1.0
    held = np.zeros(n)
    held[1:] = pos[:-1] * LEVERAGE            # decide at close t, earn t -> t+1
    ret = np.zeros(n)
    ret[1:] = c[1:] / c[:-1] - 1
    turnover = np.zeros(n)
    turnover[1:] = np.abs(np.diff(held))
    net = held * ret - turnover * (FEE + SLIPPAGE) - held * FUNDING_8H * (SEC / 3600) / 8

    m = ~np.isnan(prob)
    print(f"\nTest candles: {int(m.sum())} | position changes: {int((turnover[m] > 0).sum())}")
    report(net[m], bpy, "Strategy")
    report(ret[m], bpy, "Buy & hold")

    last = prob[-1]
    sig = "LONG" if pos[-1] > 0 else "SHORT" if pos[-1] < 0 else "FLAT"
    print(f"\nLatest model signal: {sig} (prob up = {last:.3f})")
    print("Backtest only. Paper trade first. Not financial advice.")


if __name__ == "__main__":
    main()
