"""Our own candle forecaster: no third-party model code and no pretrained weights.

Why this exists. The Kronos benchmark in `kronos_signal` is pretrained on market
history that overlaps any backtest we run, so `TRAINING_CUTOFF` throws away every
month before 2025-09 and leaves far too little sample to judge anything. This model
is trained here, by us, on our own data, and refit walk-forward as the backtest
advances -- so there is no pretraining contamination and the full history is usable.

It is deliberately not a deep sequence model. Monthly stock returns are mostly noise;
with one market's daily bars to learn from, a shallow heavily-regularised tree
ensemble on backward-looking window statistics is the honest choice, and it matches
the ML layer in `model.py`. Expect it to forecast individual candles *worse* than
Kronos, which saw a far larger corpus. What it buys is independence and a backtest
you can believe.

Contract. `WindowForecaster` implements `kronos_signal.Forecaster`, so it drops into
`kronos_scores()` unchanged and inherits that function's history-slicing guarantees.

One semantic caveat. The target is the forward return *cross-sectionally demeaned*
within each date, because the backtest only ever ranks stocks against each other in
the same month, and removing the common market move strips out the component that is
hardest to predict and contributes most of the variance. So the `close` path this
forecaster emits is a *relative* performance path, not an absolute price forecast.
Only its ordering across stocks is meaningful; do not read it as a price target.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

log = logging.getLogger(__name__)

TD = 252
RET_HORIZONS = (1, 5, 21, 63, 126, 252)
VOL_WINDOWS = (21, 63)
MA_WINDOWS = (21, 63, 200)

FEATURE_NAMES: list[str] = (
    [f"ret_{h}" for h in RET_HORIZONS]
    + [f"vol_{w}" for w in VOL_WINDOWS]
    + [f"px_over_ma_{w}" for w in MA_WINDOWS]
    + ["near_high_252", "off_low_252", "range_pos_21", "atr_rel_21",
       "vol_ratio_21_63", "ret_skew_63", "choppiness_21", "dollar_vol_z_63"]
)


def feature_frame(hist: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking window statistics for one ticker, indexed by date.

    `hist` is a date-indexed OHLCV frame for a single ticker, sorted ascending. Every
    column here is built only from `shift`/`rolling`, so the row at date t uses prices
    up to and including t and nothing later -- the same contract as `qm.signals`.
    Used for both training and prediction so the two paths cannot drift apart.
    """
    c, h, lo, v = hist["close"], hist["high"], hist["low"], hist["volume"]
    r = c.pct_change()
    out = {}

    for n in RET_HORIZONS:
        out[f"ret_{n}"] = c / c.shift(n) - 1
    for w in VOL_WINDOWS:
        out[f"vol_{w}"] = r.rolling(w).std() * np.sqrt(TD)
    for w in MA_WINDOWS:
        out[f"px_over_ma_{w}"] = c / c.rolling(w).mean() - 1

    out["near_high_252"] = c / h.rolling(TD).max() - 1
    out["off_low_252"] = c / lo.rolling(TD).min() - 1

    rng21 = h.rolling(21).max() - lo.rolling(21).min()
    out["range_pos_21"] = (c - lo.rolling(21).min()) / rng21.replace(0, np.nan)
    out["atr_rel_21"] = (h - lo).rolling(21).mean() / c

    out["vol_ratio_21_63"] = out["vol_21"] / out["vol_63"].replace(0, np.nan)
    out["ret_skew_63"] = r.rolling(63).skew()
    out["choppiness_21"] = r.abs().rolling(21).mean() / r.rolling(21).std().replace(0, np.nan)

    dv = np.log((c * v).replace(0, np.nan))
    out["dollar_vol_z_63"] = (dv - dv.rolling(63).mean()) / dv.rolling(63).std().replace(0, np.nan)

    frame = pd.DataFrame(out, index=hist.index)
    return frame.replace([np.inf, -np.inf], np.nan)[FEATURE_NAMES]


def _make_model(seed: int = 0) -> HistGradientBoostingRegressor:
    # Same regularisation philosophy as qm.model: shallow, large leaves, strong L2.
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=500,
        l2_regularization=1.0, random_state=seed)


class WindowForecaster:
    """Forecasts a relative `close` path from a window of daily bars.

    Trained on every ticker in `ohlcv`, refit walk-forward: before scoring date `d`
    the training set holds only samples whose label window had already closed by `d`
    (window end + `horizon` trading days <= d), so no label from the future is ever
    seen. `tests/test_leakage.py` enforces this.
    """

    def __init__(
        self,
        ohlcv: pd.DataFrame,
        horizon: int = 21,
        stride: int = 5,
        retrain_every: int = 63,  # calendar days, i.e. refit roughly every two months
        min_train_rows: int = 2000,
        seed: int = 0,
    ) -> None:
        self.horizon = horizon
        self.stride = stride
        self.retrain_every = retrain_every
        self.min_train_rows = min_train_rows
        self.seed = seed
        self._by_ticker = {
            t: g.set_index("date").sort_index()
            for t, g in ohlcv.groupby("ticker")
        }
        # Thin the training set on one shared calendar, not per ticker: tickers start
        # on different days, so a per-ticker stride would scatter samples across dates
        # and leave each date with too thin a cross-section to demean against.
        calendar = pd.DatetimeIndex(sorted({d for g in self._by_ticker.values() for d in g.index}))
        self._sample_dates = calendar[::stride]
        self._cache: dict[str, pd.DataFrame] = {}
        self._model: HistGradientBoostingRegressor | None = None
        self._fit_asof: pd.Timestamp | None = None

    # -- training ---------------------------------------------------------------

    def _ticker_samples(self, ticker: str) -> pd.DataFrame:
        """Features plus forward return for one ticker, with the label's known-by date."""
        if ticker not in self._cache:
            g = self._by_ticker[ticker]
            feats = feature_frame(g)
            close = g["close"]
            fwd = close.shift(-self.horizon) / close - 1
            # The label for the window ending at date s is only observable at s+horizon.
            known_by = pd.Series(g.index, index=g.index).shift(-self.horizon)
            sample = feats.assign(fwd=fwd.to_numpy(), known_by=known_by.to_numpy())
            sample = sample[sample.index.isin(self._sample_dates)].dropna()
            self._cache[ticker] = sample
        return self._cache[ticker]

    def _training_set(self, asof: pd.Timestamp) -> pd.DataFrame:
        frames = []
        for t in self._by_ticker:
            s = self._ticker_samples(t)
            frames.append(s[s["known_by"] <= asof])
        train = pd.concat(frames)
        if train.empty:
            return train
        # Demean the label within each date: the backtest only ranks stocks against
        # their peers in the same month, so the common market move is not our job.
        train = train.assign(target=train["fwd"] - train.groupby(level=0)["fwd"].transform("mean"))
        return train

    def _ensure_fit(self, asof: pd.Timestamp) -> None:
        stale = (
            self._model is None
            or self._fit_asof is None
            # Refit when asof moves backwards too: a model fit on later data must
            # never score an earlier date, whatever order the caller uses.
            or asof < self._fit_asof
            or (asof - self._fit_asof).days >= self.retrain_every
        )
        if not stale:
            return
        train = self._training_set(asof)
        if len(train) < self.min_train_rows:
            raise RuntimeError(
                f"only {len(train)} training rows available as of {asof.date()}; "
                f"need {self.min_train_rows}. Use a longer history or lower "
                f"min_train_rows."
            )
        self._model = _make_model(self.seed).fit(train[FEATURE_NAMES], train["target"])
        self._fit_asof = asof
        log.info("forecaster refit as of %s on %d rows", asof.date(), len(train))

    # -- Forecaster protocol ----------------------------------------------------

    def predict_batch(
        self,
        df_list: list[pd.DataFrame],
        x_timestamp_list: list[pd.Series],
        y_timestamp_list: list[pd.Series],
        pred_len: int,
        **kwargs: object,
    ) -> list[pd.DataFrame]:
        asof = max(pd.Timestamp(x.iloc[-1]) for x in x_timestamp_list)
        self._ensure_fit(asof)
        model = self._model
        if model is None:  # unreachable: _ensure_fit raises instead of leaving None
            raise RuntimeError("forecaster is not fitted")

        rows = []
        for df, x in zip(df_list, x_timestamp_list, strict=True):
            hist = df.copy()
            hist.index = pd.DatetimeIndex(x)
            rows.append(feature_frame(hist).iloc[-1])
        feats = pd.DataFrame(rows).reset_index(drop=True)
        pred = model.predict(feats[FEATURE_NAMES])

        out = []
        for df, y, r in zip(df_list, y_timestamp_list, pred, strict=True):
            last = float(df["close"].iloc[-1])
            steps = np.arange(1, pred_len + 1) / pred_len
            path = last * np.power(1.0 + float(r), steps)
            out.append(pd.DataFrame({"close": path}, index=pd.DatetimeIndex(y)))
        return out


def own_scores(
    ohlcv: pd.DataFrame,
    dates: pd.DatetimeIndex,
    lookback: int = 400,
    horizon: int = 21,
    batch_size: int = 64,
    retrain_every: int = 63,  # calendar days
    stride: int = 5,
    min_train_rows: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Score every date with our own walk-forward forecaster.

    Same output shape as `kronos_scores` (date, ticker, kronos_ret, contaminated) so
    the two are directly comparable, but `training_cutoff=None`: this model never saw
    any of these dates during training, so every month in the sample is usable and
    `contaminated` is always False.
    """
    from .kronos_signal import kronos_scores

    fc = WindowForecaster(ohlcv, horizon=horizon, stride=stride,
                          retrain_every=retrain_every, min_train_rows=min_train_rows,
                          seed=seed)
    return kronos_scores(ohlcv, dates, fc, lookback=lookback, horizon=horizon,
                         batch_size=batch_size, training_cutoff=None)


def feature_importance(
    ohlcv: pd.DataFrame, asof: pd.Timestamp, horizon: int = 21, seed: int = 0
) -> pd.Series:
    """Gain-free sanity check: |correlation| of each feature with the demeaned label."""
    fc = WindowForecaster(ohlcv, horizon=horizon, seed=seed)
    train = fc._training_set(pd.Timestamp(asof))
    corr = train[FEATURE_NAMES].corrwith(train["target"], method="spearman")
    return corr.abs().sort_values(ascending=False)
