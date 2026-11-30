"""Our own forecaster: behaviour.

Its leakage guarantees live in tests/test_leakage.py with every other
nothing-from-the-future test, including the ones that let us drop Kronos's
training cutoff for this model.
"""

import numpy as np
import pandas as pd
import pytest

from qm.forecaster import WindowForecaster, own_scores
from qm.kronos_signal import TRAINING_CUTOFF

SCORE_DATE = pd.Timestamp("2026-06-30")
SMALL = {"lookback": 300, "horizon": 5, "min_train_rows": 500}


# -- behaviour -----------------------------------------------------------------


def test_scores_dates_kronos_cannot(ohlcv):
    """The point of owning the model: months before Kronos's cutoff are usable."""
    d = pd.DatetimeIndex([pd.Timestamp("2023-06-30")])
    assert d[0] < TRAINING_CUTOFF
    out = own_scores(ohlcv, d, **SMALL)
    assert len(out) == ohlcv["ticker"].nunique()
    assert out["kronos_ret"].notna().all()
    assert not out["contaminated"].any()


def test_scores_vary_across_stocks(ohlcv):
    out = own_scores(ohlcv, pd.DatetimeIndex([SCORE_DATE]), **SMALL)
    assert out["kronos_ret"].std() > 0


def test_seed_makes_scores_reproducible(ohlcv):
    d = pd.DatetimeIndex([SCORE_DATE])
    pd.testing.assert_frame_equal(own_scores(ohlcv, d, seed=1, **SMALL),
                                  own_scores(ohlcv, d, seed=1, **SMALL))


def test_refuses_to_fit_on_too_little_history(ohlcv):
    fc = WindowForecaster(ohlcv, horizon=21, min_train_rows=10**9)
    with pytest.raises(RuntimeError, match="training rows"):
        fc._ensure_fit(SCORE_DATE)


def test_predicted_path_ends_at_the_implied_return(ohlcv):
    """kronos_scores reads the last close of the path, so the path must land there."""
    fc = WindowForecaster(ohlcv, horizon=5, min_train_rows=500)
    g = ohlcv[ohlcv["ticker"] == sorted(ohlcv["ticker"].unique())[0]]
    g = g.set_index("date").sort_index()[["open", "high", "low", "close", "volume"]]
    hist = g.loc[:SCORE_DATE].tail(300)
    y = pd.Series(pd.bdate_range(SCORE_DATE + pd.offsets.BDay(1), periods=5))
    (path,) = fc.predict_batch([hist.reset_index(drop=True)], [pd.Series(hist.index)],
                               [y], pred_len=5)
    assert len(path) == 5 and path.index[-1] == y.iloc[-1]
    assert np.isfinite(path["close"]).all() and (path["close"] > 0).all()


def test_samples_share_one_calendar_when_listings_start_late(ohlcv):
    """Tickers with different start dates must still be sampled on the same dates.

    Otherwise each sampled date holds only a sliver of the universe and the
    cross-sectional demeaning has nothing meaningful to demean against.
    """
    tickers = sorted(ohlcv["ticker"].unique())[:6]
    late = tickers[-1]
    ragged = ohlcv[ohlcv["ticker"].isin(tickers)].copy()
    # Drop the first 37 days of one ticker: 37 is deliberately not a multiple of stride.
    first_dates = sorted(ragged.loc[ragged["ticker"] == late, "date"].unique())[:37]
    ragged = ragged[~((ragged["ticker"] == late) & (ragged["date"].isin(first_dates)))]

    fc = WindowForecaster(ragged, horizon=5, min_train_rows=10)
    per_ticker = {t: set(fc._ticker_samples(t).index) for t in tickers}
    shared = set(fc._sample_dates)
    for t, dates in per_ticker.items():
        assert dates <= shared, f"{t} sampled off the shared calendar"
    # The late starter's dates must be a subset of an early starter's, not an offset grid.
    assert per_ticker[late] <= per_ticker[tickers[0]]
