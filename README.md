# BTC AI Futures Algo

Walk-forward LightGBM backtester for BTC/USDT perpetual futures (Binance via `ccxt`).

**Research only. Not financial advice. Most retail algos lose money after costs.**

## Run

```
pip install -r requirements.txt
python btc_algo.py --tf 1h --days 730
```

Options: `--horizon 4 --threshold 0.03 --fee 0.0004 --slip 0.0002 --funding 0.0001 --lev 1`

## What it does
1. Downloads OHLCV candles (cached in `data/`)
2. Builds features (returns, volatility, RSI, MACD, volume, time)
3. Trains LightGBM with expanding walk-forward windows and a purge gap (no look-ahead)
4. Backtests long/short signals including fees, slippage and funding
5. Prints return / Sharpe / max drawdown vs buy & hold, saves `equity.png`

## Next steps
- Add funding rate and open interest as features
- Add stop-loss and a daily loss cap
- Paper trade on testnet for weeks before any real money
- Never enable withdrawals on API keys; keep keys in `.env`

## Phone tip
Run it free in Google Colab or GitHub Codespaces.
