"""Daily signal panels (dates x tickers).

Contract: the value at date t uses prices up to and including t, nothing later.
tests/test_leakage.py enforces this for every signal and every factor-lab candidate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TD = 252
SKIP = 21


def momentum(px: pd.DataFrame, lookback: int = TD, skip: int = SKIP) -> pd.DataFrame:
    """Return from t-lookback to t-skip: P[t-skip] / P[t-lookback] - 1."""
    return px.shift(skip) / px.shift(lookback) - 1


def momentum_12_1(px: pd.DataFrame) -> pd.DataFrame:
    return momentum(px, TD, SKIP)


def volatility(px: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    return px.pct_change().rolling(window).std() * np.sqrt(TD)


def near_high(px: pd.DataFrame) -> pd.DataFrame:
    """0 at the 52-week high, negative below it."""
    return px / px.rolling(TD).max() - 1


def reversal_1m(px: pd.DataFrame) -> pd.DataFrame:
    return px / px.shift(SKIP) - 1


def market_beta_and_resid(px: pd.DataFrame, window: int = TD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling beta to the equal-weight market and the residual daily returns.

    beta_i = cov(r_i, r_m) / var(r_m) over `window` days; resid = r_i - beta_i * r_m.
    """
    r = px.pct_change()
    m = r.mean(axis=1)
    beta = r.rolling(window).cov(m).div(m.rolling(window).var(), axis=0)
    return beta, r - beta.mul(m, axis=0)


def residual_momentum(px: pd.DataFrame, window: int = TD) -> pd.DataFrame:
    """Blitz, Huij & Martens (2011): momentum of beta-adjusted returns, scaled by their noise.

    score = sum(resid over t-252..t-21) / std(resid over the window)
    """
    _, resid = market_beta_and_resid(px, window)
    cum = resid.shift(SKIP).rolling(window - SKIP).sum()
    return cum / resid.rolling(window).std()


def all_features(px: pd.DataFrame) -> dict[str, pd.DataFrame]:
    mom = momentum_12_1(px)
    vol = volatility(px)
    return {
        "mom_12_1": mom,
        "risk_adj_mom": mom / vol,
        "resid_mom": residual_momentum(px),
        "near_high": near_high(px),
        "rev_1m": reversal_1m(px),
        "vol": vol,
    }


def cs_zscore(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Cross-sectional z-score per row (NaNs ignored), clipped to limit outliers."""
    z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)
    return z.clip(-clip, clip)
