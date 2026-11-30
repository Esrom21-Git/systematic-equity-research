"""The most important tests in the repo: nothing may use information from the future."""

import numpy as np
import pandas as pd
import pytest

from qm.data import close_matrix
from qm.factor_lab import LIBRARY
from qm.features import build_panel
from qm.forecaster import FEATURE_NAMES, WindowForecaster, feature_frame, own_scores
from qm.kronos_signal import TRAINING_CUTOFF, DriftForecaster, kronos_scores
from qm.model import MODEL_KINDS, walk_forward
from qm.signals import all_features


def _shock_after(px: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    shocked = px.copy()
    shocked.loc[shocked.index > t] *= np.random.default_rng(1).uniform(0.3, 3.0, px.shape[1])
    return shocked


@pytest.mark.parametrize("name", list(all_features(pd.DataFrame({"x": [1.0, 2.0]}))))
def test_core_signals_ignore_future(px, name):
    t = px.index[600]
    a = all_features(px)[name].loc[t]
    b = all_features(_shock_after(px, t))[name].loc[t]
    pd.testing.assert_series_equal(a, b)


@pytest.mark.parametrize("cand", LIBRARY, ids=[c.name for c in LIBRARY])
def test_factor_lab_candidates_ignore_future(px, cand):
    t = px.index[600]
    pd.testing.assert_series_equal(cand.fn(px).loc[t], cand.fn(_shock_after(px, t)).loc[t])


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_model_scores_ignore_future_labels(px, kind):
    panel = build_panel(px)
    cut = panel.index.get_level_values("date").unique()[45]
    s1 = walk_forward(panel, min_train_months=40, retrain_every=100, kind=kind)
    scrambled = panel.copy()
    later = scrambled.index.get_level_values("date") >= cut
    scrambled.loc[later, "fwd_ret"] = np.random.default_rng(0).normal(size=later.sum())
    s2 = walk_forward(scrambled, min_train_months=40, retrain_every=100, kind=kind)
    at = s1.index.get_level_values("date") == cut
    np.testing.assert_allclose(s1[at].to_numpy(), s2[at].to_numpy())


def test_kronos_refuses_dates_before_training_cutoff(ohlcv):
    dates = pd.DatetimeIndex([pd.Timestamp("2024-06-28"), pd.Timestamp("2026-06-30")])
    out = kronos_scores(ohlcv, dates, DriftForecaster(), lookback=200, horizon=5)
    assert (out["date"] >= TRAINING_CUTOFF).all() and not out["contaminated"].any()
    tagged = kronos_scores(ohlcv, dates, DriftForecaster(), lookback=200, horizon=5,
                           allow_contaminated=True)
    assert tagged.loc[tagged["date"] < TRAINING_CUTOFF, "contaminated"].all()


def test_kronos_only_sees_history_up_to_scoring_date(ohlcv):
    d = pd.DatetimeIndex([pd.Timestamp("2026-06-30")])
    a = kronos_scores(ohlcv, d, DriftForecaster(), lookback=200, horizon=5)
    future = ohlcv.copy()
    future.loc[future["date"] > d[0], "close"] *= 5
    b = kronos_scores(future, d, DriftForecaster(), lookback=200, horizon=5)
    pd.testing.assert_frame_equal(a, b)


# -- our own forecaster (qm/forecaster.py) -------------------------------------
#
# This model is trained on our own data, so unlike Kronos it could in principle
# peek at labels from the future. These tests are what let us score every month
# instead of only those after Kronos's training cutoff.

OWN_DATE = pd.Timestamp("2026-06-30")
OWN_SMALL = {"lookback": 300, "horizon": 5, "min_train_rows": 500}


def _shock_ohlcv_after(df, t, factor=3.0):
    out = df.copy()
    out.loc[out.index > t, ["open", "high", "low", "close"]] *= factor
    return out


@pytest.fixture(scope="module")
def one_ticker(ohlcv):
    first = sorted(ohlcv["ticker"].unique())[0]
    return ohlcv[ohlcv["ticker"] == first].set_index("date").sort_index()


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_forecaster_features_ignore_future(one_ticker, name):
    t = one_ticker.index[600]
    a = feature_frame(one_ticker).loc[t, name]
    b = feature_frame(_shock_ohlcv_after(one_ticker, t)).loc[t, name]
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_forecaster_scores_ignore_future_prices(ohlcv):
    """Shocking every price after the scoring date must not move that date's scores.

    Covers both halves at once: the window features may not read future prices, and
    the training set may not hold a label that was still unknown on the day.
    """
    d = pd.DatetimeIndex([OWN_DATE])
    a = own_scores(ohlcv, d, **OWN_SMALL)
    future = ohlcv.copy()
    future.loc[future["date"] > OWN_DATE, "close"] *= 5
    pd.testing.assert_frame_equal(a, own_scores(future, d, **OWN_SMALL))


def test_forecaster_training_labels_were_knowable(ohlcv):
    fc = WindowForecaster(ohlcv, horizon=21, min_train_rows=500)
    train = fc._training_set(OWN_DATE)
    assert len(train) > 500
    assert (train["known_by"] <= OWN_DATE).all()
    px = close_matrix(ohlcv)
    cutoff = px.index[px.index.get_indexer([OWN_DATE])[0] - 21]
    assert train.index.max() <= cutoff


def test_forecaster_refits_when_scoring_date_moves_backwards(ohlcv):
    """A model fit on later data must never score an earlier date."""
    fc = WindowForecaster(ohlcv, horizon=5, min_train_rows=500)
    fc._ensure_fit(OWN_DATE)
    assert fc._fit_asof == OWN_DATE
    fc._ensure_fit(pd.Timestamp("2024-06-28"))
    assert fc._fit_asof == pd.Timestamp("2024-06-28")
