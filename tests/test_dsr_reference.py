"""Independent reproduction of PSR and DSR, built from the published formulas.

The point of this file is that it shares no code with `qm.stats`. Everything is
rebuilt here from first principles -- moments by explicit summation, the normal CDF
from `math.erf`, the inverse CDF by bisection -- and then compared with the module.
A bug copied into both would defeat the exercise, so nothing is imported from the
implementation under test except the functions being checked.

References:
  Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier",
    Journal of Risk 15(2). PSR, equation for the probabilistic Sharpe ratio.
  Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality",
    Journal of Portfolio Management 40(5). DSR and E[max SR].
"""

import math

import numpy as np
import pandas as pd
import pytest

from qm import stats

EULER_MASCHERONI = 0.5772156649015329


# -- an independent toolkit ----------------------------------------------------


def norm_cdf(x: float) -> float:
    """Standard normal CDF via erf, with no dependence on the module under test."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard normal by bisection. Slow, obvious, and independent."""
    if not 0.0 < p < 1.0:
        raise ValueError(p)
    lo, hi = -40.0, 40.0
    for _ in range(300):
        mid = (lo + hi) / 2.0
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def moments(x: list[float]) -> tuple[float, float, float, float]:
    """Mean, sample sd, sample skewness and sample kurtosis, by explicit summation.

    The bias-corrected (Fisher) estimators are written out here rather than taken
    from a library, because those are the ones `qm.stats` consumes via pandas:

        G1 = n / ((n-1)(n-2)) * sum(d^3) / s^3
        G2 = n(n+1) / ((n-1)(n-2)(n-3)) * sum(d^4) / s^4
             - 3(n-1)^2 / ((n-2)(n-3))              [excess]

    and the returned kurtosis is G2 + 3, i.e. non-excess, which is what the PSR
    expression expects. An earlier version of this file used the population
    estimators and disagreed with the module by about 0.16 in kurtosis on a
    twelve-point sample -- enough to matter, and the reason the convention is
    spelled out instead of assumed.
    """
    n = len(x)
    mean = sum(x) / n
    dev = [v - mean for v in x]
    var = sum(d * d for d in dev) / (n - 1)
    sd = math.sqrt(var)
    s3 = sum(d ** 3 for d in dev)
    s4 = sum(d ** 4 for d in dev)
    g1 = n / ((n - 1) * (n - 2)) * s3 / sd ** 3
    excess = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * s4 / sd ** 4
              - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    return mean, sd, g1, excess + 3.0


def psr_reference(x: list[float], sr_benchmark: float = 0.0) -> float:
    """PSR, Bailey & Lopez de Prado (2012).

        PSR(SR*) = Z[ (SR - SR*) sqrt(n - 1) / sqrt(1 - g1 SR + (g2 - 1)/4 SR^2) ]

    with SR the per-period Sharpe, g1 skewness and g2 kurtosis (not excess).
    """
    n = len(x)
    mean, sd, g1, g2 = moments(x)
    sr = mean / sd
    denom = math.sqrt(1.0 - g1 * sr + (g2 - 1.0) / 4.0 * sr * sr)
    return norm_cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom)


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """E[max SR] over N independent trials, Bailey & Lopez de Prado (2014).

        E[max SR] ~ sqrt(V) [ (1 - g) Z^-1(1 - 1/N) + g Z^-1(1 - 1/(N e)) ]

    with g the Euler-Mascheroni constant and V the variance of trial Sharpes.
    """
    z1 = norm_ppf(1.0 - 1.0 / n_trials)
    z2 = norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_trial_sr) * ((1.0 - EULER_MASCHERONI) * z1
                                      + EULER_MASCHERONI * z2)


def dsr_reference(x: list[float], n_trials: int, trial_sr: list[float]) -> float:
    if n_trials < 2:
        return psr_reference(x)
    var = float(np.var(trial_sr, ddof=1)) if len(trial_sr) > 1 else 0.0
    return psr_reference(x, expected_max_sharpe(n_trials, var))


# -- the toolkit itself is checked against known values ------------------------


def test_reference_normal_functions_are_correct():
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_cdf(1.959963985) == pytest.approx(0.975, abs=1e-6)
    assert norm_cdf(-1.0) == pytest.approx(0.158655254, abs=1e-8)
    assert norm_ppf(0.975) == pytest.approx(1.959963985, abs=1e-6)
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)
    for p in (0.01, 0.3, 0.84, 0.999):
        assert norm_cdf(norm_ppf(p)) == pytest.approx(p, abs=1e-9)


def test_reference_moments_match_hand_values():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 8.0]
    mean, sd, g1, g2 = moments(x)
    assert mean == pytest.approx(23.0 / 6.0)
    # Sample sd by hand: deviations from 23/6, squared, over n-1.
    dev = [v - 23.0 / 6.0 for v in x]
    assert sd == pytest.approx(math.sqrt(sum(d * d for d in dev) / 5.0))
    # The estimators must agree with the convention the module consumes.
    ser = pd.Series(x)
    assert g1 == pytest.approx(float(ser.skew()), rel=1e-9)
    assert g2 == pytest.approx(float(ser.kurt()) + 3.0, rel=1e-9)
    assert g1 > 0, "this sample is right-skewed"


def test_reference_moments_are_zero_skew_on_a_symmetric_sample():
    mean, _, g1, _ = moments([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    assert g1 == pytest.approx(0.0, abs=1e-12)


# -- nontrivial reproductions --------------------------------------------------


def _skewed_sample(n=120, seed=7):
    """Deliberately non-normal: PSR's skew and kurtosis terms must actually bite."""
    rng = np.random.default_rng(seed)
    x = rng.standard_t(df=4, size=n) * 0.03 + 0.008   # fat tails
    x[::17] -= 0.09                                    # occasional large losses
    return [float(v) for v in x]


def test_psr_matches_the_module_on_a_nontrivial_sample():
    x = _skewed_sample()
    s = pd.Series(x)
    _, _, g1, g2 = moments(x)
    assert abs(g1) > 0.3, "the sample must be skewed or the test is trivial"
    assert g2 > 4.0, "and fat-tailed"
    assert psr_reference(x) == pytest.approx(stats.probabilistic_sharpe(s), abs=1e-9)


def test_psr_matches_against_a_nonzero_benchmark():
    x = _skewed_sample(seed=11)
    s = pd.Series(x)
    for bench in (0.05, 0.1, 0.25):
        assert psr_reference(x, bench) == pytest.approx(
            stats.probabilistic_sharpe(s, bench), abs=1e-9)


def test_expected_max_sharpe_matches_published_shape():
    """E[max SR] must grow with N and scale with the spread of trial Sharpes."""
    vals = [expected_max_sharpe(n, 0.09) for n in (2, 5, 15, 100, 1000)]
    assert vals == sorted(vals), "more trials means a higher bar"
    assert expected_max_sharpe(100, 0.36) == pytest.approx(
        2.0 * expected_max_sharpe(100, 0.09), rel=1e-12), "scales with sqrt(V)"
    # Independently: at N=1000 the bar is roughly 3.2 standard deviations of the
    # trial Sharpe distribution, which is the order the 2014 paper reports.
    assert 3.0 < expected_max_sharpe(1000, 1.0) < 3.5


def test_dsr_matches_the_module_on_a_nontrivial_case():
    x = _skewed_sample(seed=3)
    s = pd.Series(x)
    rng = np.random.default_rng(0)
    trials = [float(v) for v in rng.normal(0.08, 0.22, 40)]
    for n in (2, 7, 40, 500):
        assert dsr_reference(x, n, trials) == pytest.approx(
            stats.deflated_sharpe(s, n, trials), abs=1e-9), f"N={n}"


def test_dsr_falls_back_to_psr_below_two_trials():
    x = _skewed_sample(seed=5)
    s = pd.Series(x)
    assert dsr_reference(x, 1, []) == pytest.approx(stats.deflated_sharpe(s, 1, []),
                                                    abs=1e-12)
    assert stats.deflated_sharpe(s, 1, []) == stats.probabilistic_sharpe(s)


def test_dsr_is_never_above_psr_and_falls_as_trials_rise():
    x = _skewed_sample(seed=9)
    s = pd.Series(x)
    rng = np.random.default_rng(1)
    trials = [float(v) for v in rng.normal(0.1, 0.3, 200)]
    psr = stats.probabilistic_sharpe(s)
    previous = psr + 1e-12
    for n in (2, 10, 50, 250, 2000):
        d = stats.deflated_sharpe(s, n, trials)
        assert d <= psr + 1e-12
        assert d <= previous + 1e-12, "the bar must not fall as the search widens"
        previous = d


def test_a_worked_example_by_hand():
    """One fully explicit case, checkable with a calculator.

    Twelve monthly returns, alternating +3% and -1%:
      mean            = 0.01
      sample variance = 0.0004 * 12/11 = 4.363636e-4,  sd = 0.0208893187
      per-period SR   = 0.01 / 0.0208893187 = 0.4787135539
      skewness        = 0 (symmetric)
      kurtosis        = 0.5555555556 (non-excess, Fisher estimator, n=12)
      PSR denominator = sqrt(1 - 0 + (0.5555556 - 1)/4 * SR^2) = 0.9871864247
      PSR             = Phi(0.4787136 * sqrt(11) / 0.9871864) = Phi(1.6083216)
    """
    x = [0.03, -0.01] * 6
    mean, sd, g1, g2 = moments(x)
    assert mean == pytest.approx(0.01)
    assert sd == pytest.approx(0.0208893187, abs=1e-10)
    assert g1 == pytest.approx(0.0, abs=1e-12)
    assert g2 == pytest.approx(5.0 / 9.0, abs=1e-10)

    sr = mean / sd
    assert sr == pytest.approx(0.4787135539, abs=1e-10)
    denom = math.sqrt(1.0 - g1 * sr + (g2 - 1.0) / 4.0 * sr * sr)
    assert denom == pytest.approx(0.9871864247, abs=1e-10)

    z = sr * math.sqrt(len(x) - 1) / denom
    assert z == pytest.approx(1.6083216, abs=1e-6)
    expected = norm_cdf(z)
    assert expected == pytest.approx(0.9461176, abs=1e-6)

    assert psr_reference(x) == pytest.approx(expected, abs=1e-12)
    assert stats.probabilistic_sharpe(pd.Series(x)) == pytest.approx(expected, abs=1e-9)
