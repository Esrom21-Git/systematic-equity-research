"""Statistics with multiple-testing awareness.

- IC: monthly Spearman rank correlation between a signal and next-month return.
- Holm-Bonferroni: controls family-wise error when many factors are tested.
- Probabilistic / Deflated Sharpe ratio (Bailey & Lopez de Prado, 2012/2014):
  the probability the true Sharpe beats a benchmark, adjusting for skew, fat tails,
  sample length and, for DSR, the number of strategies tried.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

N = NormalDist()
EULER_GAMMA = 0.5772156649


def monthly_ic(panel: pd.DataFrame, col: str) -> pd.Series:
    df = panel[[col, "fwd_ret"]].dropna()
    ranked = df.groupby(level="date").rank()
    return ranked.groupby(level="date").apply(lambda g: g[col].corr(g["fwd_ret"])).dropna()


def t_stat(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 3 or x.std() == 0:
        return float("nan")
    return float(x.mean() / x.std() * math.sqrt(len(x)))


def p_two_sided(t: float) -> float:
    return float("nan") if math.isnan(t) else 2 * (1 - N.cdf(abs(t)))


def ic_summary(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        ic = monthly_ic(panel, c)
        t = t_stat(ic)
        rows.append({"signal": c, "mean_IC": ic.mean(), "IC_std": ic.std(), "t_stat": t,
                     "p_value": p_two_sided(t), "hit_rate": (ic > 0).mean(), "months": len(ic)})
    return pd.DataFrame(rows).sort_values("t_stat", ascending=False, ignore_index=True)


def holm(pvalues: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (same index as input)."""
    p = pvalues.dropna().sort_values()
    m = len(p)
    adj = (p * np.arange(m, 0, -1)).cummax().clip(upper=1.0)
    return adj.reindex(pvalues.index)


def sharpe(r: pd.Series, periods: int = 12) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * math.sqrt(periods)) if r.std() > 0 else float("nan")


def probabilistic_sharpe(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > sr_benchmark). Uses per-period (not annualised) Sharpe."""
    r = r.dropna()
    n = len(r)
    if n < 10 or r.std() == 0:
        return float("nan")
    sr = r.mean() / r.std()
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # pandas gives excess kurtosis
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    return float(N.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sharpes: list[float]) -> float:
    """PSR against the Sharpe you'd expect from the best of `n_trials` useless strategies.

    trial_sharpes: per-period Sharpe ratios of all strategies tried (for their variance).
    """
    if n_trials < 2:
        return probabilistic_sharpe(r)
    var = float(np.nanvar(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else 0.0
    z1 = N.inv_cdf(1 - 1 / n_trials)
    z2 = N.inv_cdf(1 - 1 / (n_trials * math.e))
    sr0 = math.sqrt(var) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    return probabilistic_sharpe(r, sr0)
