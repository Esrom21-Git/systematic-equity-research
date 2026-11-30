"""The AI layer: gradient-boosted trees that learn which mix of features predicts
next month's relative return, trained walk-forward so they never see the future.

Target: cross-sectional percentile rank of next-month return, centred at 0.
At scoring month t the training set is every row dated strictly before t; those
labels end at or before t, so they were known when month t's scores are made.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from .features import FEATURE_SIGNS, FEATURES

log = logging.getLogger(__name__)


MODEL_KINDS = ("trees", "ridge")


def naive_blend(panel: pd.DataFrame, features: list[str] | None = None) -> pd.Series:
    """The baseline any fitted model has to beat: a sign-aligned, equal-weight average
    of its own inputs. No parameters, nothing estimated, nothing to overfit.

    Features are already z-scored within each month, so averaging them is a fair
    combination. Directions come from `FEATURE_SIGNS`, declared from the literature
    before any fitting. Report this next to every model: a model that cannot beat the
    unweighted mean of its own features is adding variance, not information.
    """
    features = features or FEATURES
    signed = [panel[f] * FEATURE_SIGNS[f] for f in features]
    return pd.concat(signed, axis=1).mean(axis=1).rename("blend")


def make_model(seed: int = 0, kind: str = "trees", n_train: int | None = None):
    """`trees` is the original gradient-boosted model. `ridge` is a hard-shrinkage
    linear model, which is the standard choice when cross-sectional R-squared is this
    close to zero: as the penalty grows it converges on `naive_blend`, so it can only
    depart from the baseline where the data genuinely pays for it.

    The ridge penalty scales with the number of training rows. That is a declared
    prior (shrink hard), not a value tuned on a holdout -- see DESIGN.md.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {MODEL_KINDS}")
    if kind == "ridge":
        return make_pipeline(Ridge(alpha=max(1.0, float(n_train or 1000))))
    # Shallow, heavily regularised: monthly stock returns are mostly noise.
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=200,
        l2_regularization=1.0, random_state=seed)


def rank_target(panel: pd.DataFrame) -> pd.Series:
    return panel.groupby(level="date")["fwd_ret"].rank(pct=True) - 0.5


def walk_forward(
    panel: pd.DataFrame,
    min_train_months: int = 36,
    retrain_every: int = 6,
    features: list[str] | None = None,
    seed: int = 0,
    kind: str = "trees",
) -> pd.Series:
    """Out-of-sample model scores indexed like `panel` (from month `min_train_months` on)."""
    features = features or FEATURES
    data = panel.assign(target=rank_target(panel))
    dates = data.index.get_level_values("date").unique().sort_values()
    scores, model = [], None
    for i, d in enumerate(dates[min_train_months:]):
        if model is None or i % retrain_every == 0:
            train = data[data.index.get_level_values("date") < d].dropna(subset=["target"])
            model = make_model(seed, kind, n_train=len(train)).fit(train[features],
                                                                   train["target"])
            log.debug("retrained at %s on %d rows", d.date(), len(train))
        today = data.xs(d, level="date", drop_level=False)
        scores.append(pd.Series(model.predict(today[features]), index=today.index))
    return pd.concat(scores).rename("ml_score")


def feature_importance(panel: pd.DataFrame, features: list[str] | None = None,
                       holdout_months: int = 24, seed: int = 0) -> pd.Series:
    """Permutation importance on the last `holdout_months`, model fit on earlier months."""
    features = features or FEATURES
    data = panel.assign(target=rank_target(panel)).dropna(subset=["target"])
    dates = data.index.get_level_values("date").unique().sort_values()
    cut = dates[-holdout_months]
    is_train = data.index.get_level_values("date") < cut
    train, test = data[is_train], data[~is_train]
    model = make_model(seed).fit(train[features], train["target"])
    res = permutation_importance(model, test[features], test["target"], n_repeats=5,
                                 random_state=seed)
    return pd.Series(res.importances_mean, index=features).sort_values(ascending=False)
