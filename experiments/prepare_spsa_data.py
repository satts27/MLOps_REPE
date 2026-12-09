from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, CCIIndicator, EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from experiments import Baseline_yfinance as baseline


def add_research_features(data: pd.DataFrame) -> pd.DataFrame:
    ticker_frames = []
    for ticker, source in data.groupby("tic", sort=False):
        frame = source.sort_values("datadate").copy()
        close = frame["adjcp"].astype(float)
        high = frame["high"].astype(float)
        low = frame["low"].astype(float)
        daily_return = close.pct_change()

        frame["macd"] = MACD(close).macd()
        frame["rsi"] = RSIIndicator(close).rsi()
        frame["cci"] = CCIIndicator(high, low, close).cci()
        frame["adx"] = ADXIndicator(high, low, close).adx()
        frame["realized_vol_20"] = daily_return.rolling(20).std() * np.sqrt(252)
        frame["atr_pct"] = AverageTrueRange(high, low, close).average_true_range() / close
        bands = BollingerBands(close, window=20, window_dev=2)
        frame["bollinger_width_20"] = (
            (bands.bollinger_hband() - bands.bollinger_lband())
            / bands.bollinger_mavg().replace(0, np.nan)
        )
        frame["daily_range_pct"] = (high - low) / close
        for window in (20, 50):
            sma = SMAIndicator(close, window=window).sma_indicator()
            ema = EMAIndicator(close, window=window).ema_indicator()
            frame[f"sma_distance_{window}"] = close / sma - 1
            frame[f"ema_distance_{window}"] = close / ema - 1
        frame["daily_return"] = daily_return
        ticker_frames.append(frame)

    featured = pd.concat(ticker_frames, ignore_index=True)
    featured = featured.sort_values(["datadate", "tic"]).reset_index(drop=True)
    featured = baseline.add_turbulence(featured)
    required_features = (
        "macd", "rsi", "cci", "adx", "realized_vol_20", "atr_pct",
        "bollinger_width_20", "daily_range_pct", "sma_distance_20",
        "sma_distance_50", "ema_distance_20", "ema_distance_50", "turbulence",
    )
    featured = featured.replace([np.inf, -np.inf], np.nan)
    featured = featured.dropna(subset=["adjcp", *required_features])
    featured["datadate"] = pd.to_datetime(featured["datadate"])
    return featured.sort_values(["datadate", "tic"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare causal market features for the SPSA feature study."
    )
    parser.add_argument("--tickers", nargs="+", default=baseline.TICKERS)
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--output", type=Path, default=Path("data/spsa_processed.csv"))
    args = parser.parse_args()

    raw = baseline.download_data(args.tickers, args.start, args.end)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no market data.")
    processed = add_research_features(raw)
    if processed.empty:
        raise RuntimeError("Feature warmup removed all rows; expand the date range.")
    counts = processed.groupby("datadate")["tic"].nunique()
    processed = processed[
        processed["datadate"].isin(counts[counts == len(args.tickers)].index)
    ].copy()
    if processed.empty:
        raise RuntimeError("No complete dates remain after feature warmup.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    processed["datadate"] = processed["datadate"].dt.strftime("%Y-%m-%d")
    processed.to_csv(args.output, index=False)
    print(
        f"Saved {len(processed):,} rows across {processed['datadate'].nunique():,} "
        f"dates and {processed['tic'].nunique()} tickers to {args.output}"
    )


if __name__ == "__main__":
    main()
