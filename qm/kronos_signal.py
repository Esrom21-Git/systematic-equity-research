"""Kronos (shiyu-coder/Kronos, MIT) as a signal: forecast the next month of daily
candles for every stock at each month-end, and score = forecast close / last close - 1.

Lookahead guard: Kronos was pre-trained on historical market data. Scoring dates the
model may have seen in training makes a backtest look better than reality. By default
we refuse dates before `TRAINING_CUTOFF`; pass `allow_contaminated=True` to override,
and every such result is tagged `contaminated=True`.

The model code now lives in `qm/vendor/kronos` (MIT, vendored), so no clone is
needed; only the pretrained weights are fetched, from Hugging Face on first use:
    pip install -e ".[kronos]"
    qm kronos --model kronos

For a forecaster with no pretraining contamination at all, see `qm.forecaster`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Conservative: the Kronos paper appeared in Aug 2025. Raise this if the authors
# publish an exact training-data end date.
TRAINING_CUTOFF = pd.Timestamp("2025-09-01")
PRICE_COLS = ["open", "high", "low", "close", "volume"]


class Forecaster(Protocol):
    def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, **kwargs
                      ) -> list[pd.DataFrame]: ...


def load_vendored_kronos(model: str = "NeoQuasar/Kronos-small",
                         tokenizer: str = "NeoQuasar/Kronos-Tokenizer-base",
                         device: str | None = None, max_context: int = 512) -> Forecaster:
    """Kronos from the in-repo copy at `qm/vendor/kronos` -- no clone, no sys.path hack.

    Needs the `kronos` extra for torch. Pretrained weights are still downloaded from
    Hugging Face on first use, so `TRAINING_CUTOFF` still applies to this forecaster.
    """
    from .vendor.kronos import Kronos, KronosPredictor, KronosTokenizer

    tok = KronosTokenizer.from_pretrained(tokenizer)
    mdl = Kronos.from_pretrained(model)
    return KronosPredictor(mdl, tok, device=device, max_context=max_context)


def load_kronos(kronos_repo: str | Path, model: str = "NeoQuasar/Kronos-small",
                tokenizer: str = "NeoQuasar/Kronos-Tokenizer-base",
                device: str | None = None, max_context: int = 512) -> Forecaster:
    """Kronos from an external clone. Prefer `load_vendored_kronos`; this stays for
    pointing at a different Kronos revision than the one we vendored."""
    sys.path.insert(0, str(Path(kronos_repo).resolve()))
    from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore

    tok = KronosTokenizer.from_pretrained(tokenizer)
    mdl = Kronos.from_pretrained(model)
    return KronosPredictor(mdl, tok, device=device, max_context=max_context)


def kronos_scores(
    ohlcv: pd.DataFrame,
    dates: pd.DatetimeIndex,
    forecaster: Forecaster,
    lookback: int = 400,
    horizon: int = 21,
    sample_count: int = 5,
    batch_size: int = 64,
    allow_contaminated: bool = False,
    training_cutoff: pd.Timestamp | None = TRAINING_CUTOFF,
) -> pd.DataFrame:
    """Long DataFrame: date, ticker, kronos_ret, contaminated.

    `training_cutoff` is the date before which the forecaster may have seen the
    answers already, so scores are untrustworthy. It defaults to Kronos's cutoff.
    Pass `None` for a forecaster we trained ourselves walk-forward, which has no
    such date -- see `qm.forecaster.own_scores`.
    """
    if training_cutoff is not None and not allow_contaminated:
        early = dates[dates < training_cutoff]
        if len(early):
            log.warning("skipping %d dates before training cutoff %s", len(early),
                        training_cutoff.date())
        dates = dates[dates >= training_cutoff]

    by_ticker = {t: g.set_index("date").sort_index()[PRICE_COLS]
                 for t, g in ohlcv.groupby("ticker")}
    rows = []
    for d in dates:
        y_ts = pd.Series(pd.bdate_range(d + pd.offsets.BDay(1), periods=horizon))
        batch = []
        for t, g in by_ticker.items():
            hist = g.loc[:d].dropna().tail(lookback)
            if len(hist) == lookback and hist.index[-1] == d:
                batch.append((t, hist))
        for i in range(0, len(batch), batch_size):
            chunk = batch[i:i + batch_size]
            preds = forecaster.predict_batch(
                [h.reset_index(drop=True) for _, h in chunk],
                [pd.Series(h.index) for _, h in chunk],
                [y_ts] * len(chunk),
                pred_len=horizon, T=1.0, top_p=0.9, sample_count=sample_count, verbose=False)
            for (t, h), p in zip(chunk, preds, strict=True):
                ret = float(p["close"].iloc[-1] / h["close"].iloc[-1] - 1)
                rows.append({"date": d, "ticker": t, "kronos_ret": ret,
                             "contaminated": bool(training_cutoff is not None
                                                  and d < training_cutoff)})
        log.info("%s scored %s: %d stocks", type(forecaster).__name__, d.date(), len(batch))
    return pd.DataFrame(rows, columns=["date", "ticker", "kronos_ret", "contaminated"])


class DriftForecaster:
    """Test double: forecasts the last close compounding at the series' recent mean return."""

    def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, **kwargs):
        out = []
        for df, y in zip(df_list, y_timestamp_list, strict=True):
            mu = df["close"].pct_change().tail(63).mean()
            path = df["close"].iloc[-1] * np.cumprod(np.full(pred_len, 1 + mu))
            out.append(pd.DataFrame({"close": path}, index=pd.DatetimeIndex(y)))
        return out
