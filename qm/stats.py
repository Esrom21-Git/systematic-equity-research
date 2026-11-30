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


def effective_trials(trial_returns: pd.DataFrame) -> float:
    """Independent trials implied by correlated strategy returns.

    `deflated_sharpe` assumes N *independent* trials drawn from one distribution.
    Momentum variants on a single universe over a single period correlate at 0.7-0.9,
    so passing the raw count overstates how much searching really happened and sets
    the bar too high. The standard correlation adjustment is

        N_eff = N / (1 + (N - 1) * mean_pairwise_correlation)

    which returns N when the trials are uncorrelated and falls towards 1 as they
    become the same strategy wearing different names. Report both numbers: raw N is
    the honest count of things tried, N_eff is the count the formula actually wants.
    """
    df = trial_returns.dropna(how="all", axis=1)
    n = df.shape[1]
    if n < 2:
        return float(n)
    corr = df.corr()
    off = corr.where(~np.eye(n, dtype=bool)).stack()
    rho = float(off.mean()) if len(off) else 0.0
    rho = max(0.0, rho)  # negative average correlation cannot buy extra trials
    return float(n / (1 + (n - 1) * rho))


def excess_summary(r: pd.Series, benchmark: pd.Series, periods: int = 12) -> dict:
    """Benchmark-relative statistics: does this beat the benchmark, and how surely?

    PSR and DSR ask whether a Sharpe ratio could have come from noise. Neither asks
    whether one strategy beats another -- that is a paired test on the per-period
    difference, which is what this returns. The t-statistic here is the number that
    answers "is the edge real", and the information ratio is its effect size.
    """
    pair = pd.concat([r.rename("r"), benchmark.rename("b")], axis=1).dropna()
    d = pair["r"] - pair["b"]
    if len(d) < 3 or d.std() == 0:
        return {"months": len(d), "excess_ann": float("nan"), "tracking_error": float("nan"),
                "info_ratio": float("nan"), "t_stat": float("nan"),
                "p_value": float("nan"), "hit_rate": float("nan"),
                "worst_12m_excess": float("nan")}
    te = float(d.std() * math.sqrt(periods))
    ir = float(d.mean() / d.std() * math.sqrt(periods))
    t = t_stat(d)
    roll = d.rolling(periods).sum()
    return {
        "months": len(d),
        "excess_ann": float(d.mean() * periods),
        "tracking_error": te,
        "info_ratio": ir,
        "t_stat": t,
        "p_value": p_two_sided(t),
        "hit_rate": float((d > 0).mean()),
        "worst_12m_excess": float(roll.min()) if roll.notna().any() else float("nan"),
    }

