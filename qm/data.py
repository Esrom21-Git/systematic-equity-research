"""Market data: daily OHLCV in long format, cached locally.

Source order: OpenBB (if installed) -> yfinance. Tickers use Yahoo style ("BRK-B").
Delisted names are often missing from free sources; `coverage()` in universe.py
reports how much of the historical index we actually have prices for.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CACHE = Path.cwd() / "data_cache"
TRADING_DAYS = 252
FIELDS = ["open", "high", "low", "close", "volume"]


def _from_openbb(tickers: list[str], start: str) -> pd.DataFrame:
    from openbb import obb  # optional dependency

    frames = []
    for t in tickers:
        try:
            df = obb.equity.price.historical(t, start_date=start, provider="yfinance").to_df()
        except Exception as exc:  # noqa: BLE001 - one bad ticker must not stop the run
            log.debug("openbb failed for %s: %s", t, exc)
            continue
        df = df[FIELDS].assign(ticker=t)
        frames.append(df)
    if not frames:
        raise RuntimeError("OpenBB returned no data")
    out = pd.concat(frames)
    out.index.name = "date"
    return out.reset_index()


def _from_yfinance(tickers: list[str], start: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, group_by="column")
    raw.columns = raw.columns.set_names(["field", "ticker"])
    long = raw.stack("ticker", future_stack=True).reset_index()
    long.columns = [str(c).lower() for c in long.columns]
    return long.rename(columns={"index": "date"})[["date", "ticker", *FIELDS]]


def load_ohlcv(tickers: list[str], years: int = 10, refresh: bool = False) -> pd.DataFrame:
    """Long DataFrame: date, ticker, open, high, low, close, volume.

    A ticker the source returns nothing for is not silently dropped: it is logged as a
    warning and recorded in `result.attrs["load_report"]`, because a download failure
    and a genuine delisting look identical downstream and must not be confused.
    """
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "ohlcv.parquet"
    if path.exists() and not refresh:
        cached = pd.read_parquet(path)
        if set(tickers) <= set(cached["ticker"].unique()):
            return cached[cached["ticker"].isin(tickers)]
    start = (pd.Timestamp.today() - pd.DateOffset(years=years + 1)).strftime("%Y-%m-%d")
    # Tickers already arrive as current symbols: see universe.membership_spells.
    asked = tickers
    try:
        long = _from_openbb(asked, start)
        source = "openbb"
        log.info("loaded prices from OpenBB")
    except Exception as exc:  # noqa: BLE001
        log.info("OpenBB unavailable (%s); using yfinance", exc)
        long = _from_yfinance(asked, start)
        source = "yfinance"
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None)
    long = long.dropna(subset=["close"])

    before = len(long)
    long = long.dropna(subset=["close"]).sort_values(["date", "ticker"])
    received = set(long["ticker"].unique())
    missing = sorted(set(tickers) - received)
    rows = long.groupby("ticker").size()
    report = {
        "source": source,
        "requested": len(tickers),
        "received": len(received),
        "missing": missing,
        "rows_dropped_no_close": int(before - len(long)),
        "min_rows_per_ticker": int(rows.min()) if len(rows) else 0,
        "thin_tickers": sorted(rows[rows < 60].index),  # under ~3 months of bars
    }
    if missing:
        log.warning("no data returned for %d of %d tickers: %s%s", len(missing),
                    len(tickers), ", ".join(missing[:10]),
                    " ..." if len(missing) > 10 else "")
    if report["thin_tickers"]:
        log.warning("%d tickers have fewer than 60 bars: %s", len(report["thin_tickers"]),
                    ", ".join(report["thin_tickers"][:10]))
    long.to_parquet(path, index=False)
    long.attrs["load_report"] = report
    return long


def close_matrix(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Wide close prices (dates x tickers)."""
    return ohlcv.pivot(index="date", columns="ticker", values="close").sort_index()


def demo_ohlcv(n_stocks: int = 150, years: int = 10, seed: int = 7) -> pd.DataFrame:
    """Synthetic OHLCV with slowly varying drifts, so momentum is real by construction.

    For testing the pipeline only. Results on this data say nothing about markets.
    """
    rng = np.random.default_rng(seed)
    n = years * TRADING_DAYS
    drift = np.empty((n, n_stocks))
    d = rng.normal(0, 0.10, n_stocks) / TRADING_DAYS
    for i in range(n):
        d = 0.998 * d + rng.normal(0, 0.006, n_stocks) / TRADING_DAYS
        drift[i] = d
    market = rng.normal(0.08 / TRADING_DAYS, 0.16 / np.sqrt(TRADING_DAYS), n)
    beta = rng.uniform(0.6, 1.5, n_stocks)
    idio = rng.uniform(0.15, 0.50, n_stocks) / np.sqrt(TRADING_DAYS)
    rets = drift + np.outer(market, beta) + rng.normal(0, 1, (n, n_stocks)) * idio
    close = rng.uniform(10, 300, n_stocks) * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range(end="2026-10-30", periods=n)
    tickers = [f"S{i:03d}" for i in range(n_stocks)]
    c = pd.DataFrame(close, index=idx, columns=tickers)
    o = c.shift(1).fillna(c)
    span = np.abs(rng.normal(0, 0.01, c.shape))
    h = np.maximum(o, c) * (1 + span)
    lo = np.minimum(o, c) * (1 - span)
    v = pd.DataFrame(rng.lognormal(13, 0.5, c.shape), index=idx, columns=tickers)
    frames = {"open": o, "high": h, "low": lo, "close": c, "volume": v}
    long = pd.concat({k: f.stack() for k, f in frames.items()}, axis=1)
    long.index.names = ["date", "ticker"]
    return long.reset_index()
