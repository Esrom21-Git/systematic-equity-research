"""Real-data loader, tested offline against a fake yfinance response of the real shape."""

import sys
import types

import numpy as np
import pandas as pd

from qm import data


def _fake_yf_download(tickers, **kwargs):
    idx = pd.bdate_range("2025-01-01", periods=5, name="Date")
    cols = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], tickers],
                                      names=["Price", "Ticker"])
    df = pd.DataFrame(np.arange(len(idx) * len(cols), dtype=float).reshape(len(idx), -1),
                      index=idx, columns=cols)
    df.loc[idx[0], ("Close", tickers[1])] = np.nan  # a missing bar must be dropped
    return df


def test_yfinance_path_produces_long_ohlcv(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=_fake_yf_download))
    monkeypatch.setitem(sys.modules, "openbb", None)  # force the fallback
    monkeypatch.setattr(data, "CACHE", tmp_path)
    out = data.load_ohlcv(["AAA", "BRK-B"], years=1)
    assert list(out.columns) == ["date", "ticker", *data.FIELDS]
    assert len(out) == 9 and set(out["ticker"]) == {"AAA", "BRK-B"}
    px = data.close_matrix(out)
    assert px.shape == (5, 2) and np.isnan(px.loc[px.index[0], "BRK-B"])
    assert (tmp_path / "ohlcv.parquet").exists()
    again = data.load_ohlcv(["AAA"], years=1)  # served from cache
    assert set(again["ticker"]) == {"AAA"}
