"""Monthly feature panel with forward-return labels."""

from __future__ import annotations

import pandas as pd

from .signals import all_features, cs_zscore

FEATURES = ["mom_12_1", "risk_adj_mom", "resid_mom", "near_high", "rev_1m", "vol"]

# Direction declared from the literature BEFORE any fitting, in the same spirit as
# factor_lab's candidates. Only the sign-free baseline blend uses these; the fitted
# models learn their own signs. A feature whose real sign disagrees is evidence
# against the prior, not a reason to flip it here.
FEATURE_SIGNS: dict[str, int] = {
    "mom_12_1": +1,      # Jegadeesh & Titman (1993): past winners keep winning
    "risk_adj_mom": +1,  # same, scaled by volatility
    "resid_mom": +1,     # Blitz, Huij & Martens (2011)
    "near_high": +1,     # George & Hwang (2004): proximity to the 52-week high
    "rev_1m": -1,        # Jegadeesh (1990): one-month returns reverse
    "vol": -1,           # Ang et al. (2006): the low-volatility anomaly
}
assert set(FEATURE_SIGNS) == set(FEATURES), "every feature needs a declared direction"


def month_ends(px: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(px.groupby([px.index.year, px.index.month]).tail(1).index)


def sample_monthly(
    daily: dict[str, pd.DataFrame], dates: pd.DatetimeIndex, members: pd.DataFrame | None
) -> dict[str, pd.DataFrame]:
    """Take month-end rows, drop non-members, then z-score within that month's universe."""
    out = {}
    for name, df in daily.items():
        m = df.loc[dates]
        if members is not None:
            m = m.where(members.reindex(index=dates, columns=m.columns, fill_value=False))
        out[name] = cs_zscore(m)
    return out


def build_panel(
    px: pd.DataFrame, members: pd.DataFrame | None = None, min_history: int = 260
) -> pd.DataFrame:
    """Long DataFrame indexed by (date, ticker): z-scored features, price, fwd_ret.

    fwd_ret is the return from this month-end to the next one (the label). The last
    month has no label and is kept for live scoring. `members` (dates x tickers bool)
    restricts each month to that month's index members.
    """
    dates = month_ends(px)
    dates = dates[dates >= px.index[min(min_history, len(px) - 1)]]
    feats = sample_monthly(all_features(px), dates, members)
    monthly = px.loc[dates]
    fwd = monthly.shift(-1) / monthly - 1
    panel = pd.concat({**feats, "fwd_ret": fwd, "price": monthly}, axis=1)
    panel = panel.stack(future_stack=True)
    panel.index.names = ["date", "ticker"]
    return panel.dropna(subset=FEATURES)
