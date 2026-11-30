# Design and methodology

## Research question

Does any of these beat an equal-weight benchmark after costs **and after tax**,
out of sample?

1. Classic and residual momentum (rules, no fitting)
2. A gradient-boosted model combining momentum-family features
3. Our own candle forecaster, trained here and refit walk-forward
4. Kronos forecasts (pre-trained foundation model, used zero-shot) as the benchmark for 3

The bar is set by the simple rules: the ML model and either forecaster only earn a place
by beating them.

## Timing conventions

- Signals at date t use prices up to and including t's close.
- Portfolios form at month-end close t and earn the return to month-end t+1.
- The ML model scoring month t is trained only on rows dated before t, whose labels
  end at or before t.
- Our forecaster scoring date t is trained only on windows whose label had already
  been observed by t: window end + horizon <= t. It refits as t advances, and refits
  again if asked to score an earlier date, so a later fit can never score an earlier day.
- Enforced by `tests/test_leakage.py`: shocking prices after t must not change any signal
  or factor candidate at t, and scrambling labels from t onward must not change the
  model's scores at t.

## Threats to validity and what we do about them

| Threat | Mitigation | Remaining gap |
|---|---|---|
| Survivorship bias | Monthly universe = that month's S&P 500 members (fja05680 dataset) | Free price sources miss many delisted names; `qm research` logs price coverage. Delisting returns not modelled. |
| Lookahead in features or labels | Timing conventions above, leakage tests | Index-change announcement dates not modelled |
| Lookahead via pre-trained models | Kronos refuses dates before `TRAINING_CUTOFF`; overrides are tagged `contaminated`. Our own forecaster avoids the problem entirely: it is trained here, walk-forward, so no cutoff applies | Exact Kronos training end date is not published; cutoff is conservative. Our model is weaker per-candle than a large pretrained one -- the trade is accuracy for an honest sample |
| Multiple testing / p-hacking | Directions declared before testing; Holm correction per batch; trial log counts every test ever run; deflated Sharpe reported in the `DSR` column of every backtest, counting logged trials plus the strategies in the table | Researcher degrees of freedom outside the lab (e.g. choosing feature sets). An empty trial log makes DSR no stricter than PSR, so `qm research` warns when the log is missing |
| Overfitting the ML model | Shallow trees, large leaves, L2, walk-forward only; must beat rule-based signals | Hyperparameters chosen a priori, not tuned; that is deliberate |
| Costs | 10 bps per unit one-way turnover by default, configurable | No slippage or market impact; large-cap only keeps this small |
| Tax | Capital gains modelled with cost basis and holding period per holding; after-tax table reported next to pre-tax | One averaged lot per ticker rather than FIFO lots; tax charged on realisation, not in April; state tax and wash sales not modelled |
| A model that looks clever but is not | `naive_blend`, the unweighted mean of the model's own sign-aligned features, is reported on the same months as every model | The blend itself is still a choice of features; the factor lab governs that |
| Small samples | Probabilistic Sharpe ratio reported with every backtest | ~10 years ≈ 120 monthly observations; wide error bars are expected |

## Factor lab decision rule

A candidate is accepted only if all hold:

1. Holm-adjusted discovery p-value < 0.05 (first 60% of months)
2. Discovery IC has the declared sign (no flipping after looking)
3. Holdout IC keeps that sign with t ≥ 1.0 (last 40% of months, unseen in step 1)
4. Mean cross-sectional rank correlation with every existing feature ≤ 0.7

Every trial is appended to `research/factor_log.jsonl`. The total trial count feeds the
deflated Sharpe ratio, so the bar rises as more ideas are tried.

## The baseline a model has to beat

`naive_blend` averages the model's own features after aligning them to the directions
declared in `FEATURE_SIGNS`, which come from the literature, not from fitting. It has no
parameters, so it cannot overfit, and it is reported beside every fitted model on the
same months -- the blend needs no training window, so comparing full-sample would hand
it a head start the model never had.

This gate earns its place. On the synthetic data, the gradient-boosted model scores an
IC of -0.001 while the blend scores +0.005 and the rule-based signals around +0.019. The
model is rank-correlated about +0.3 with the momentum features, so it is carrying the
signal and roughly an equal weight of noise that cancels it. Cutting capacity improves
it monotonically, and a hard-shrinkage ridge -- which converges on the blend as its
penalty grows -- recovers an IC of +0.021. The lesson is not "trees are bad"; the
synthetic generator is linear, so trees have no interactions to find and only noise to
fit. The lesson is that a model with more capacity than the data can pay for destroys
signal, and without the baseline in the table that is invisible.

So the model kind is a reported choice, not a default to be trusted: `--model-kind
trees` or `ridge`. Which one survives is decided by the gate on real data, not by
whichever backtest looked best on the demo.

## Tax is part of the strategy, not an afterthought

A top-decile book rebalanced monthly realises almost all of its gains inside the
one-year mark, so in a taxable account they are short-term and taxed as ordinary
income. The equal-weight benchmark sells only when index membership drifts, so it
defers nearly everything indefinitely. The two are therefore not comparable pre-tax.

On the synthetic data at 35% short / 15% long, the blend's Sharpe falls from 0.78 to
0.54 while the benchmark's falls from 0.70 to 0.59 -- the pre-tax edge inverts, and a
strategy that looked like it beat the index no longer does. The magnitude is synthetic
and means nothing; the mechanism is structural and applies to any real result. 88% of
the active book's realised gains were short-term.

The ridge penalty is deliberately not tuned on a holdout: it scales with the number of
training rows, which encodes the declared prior "shrink hard" rather than a number
chosen by looking at results.

## Why train our own forecaster

Kronos is pretrained on market history that overlaps any backtest we can run, so
`TRAINING_CUTOFF` leaves only a handful of months to judge it on -- far too few to
separate skill from luck. A model we train ourselves has no such overlap: it sees only
data that existed before each scoring date, so every month in the sample counts.

The cost is capacity. One market's daily bars is a small corpus, so a shallow
regularised tree ensemble on backward-looking window statistics is the honest choice,
and we expect it to forecast individual candles worse than Kronos does. Both are scored
through the same adapter and reported side by side, so the comparison is explicit rather
than assumed.

Its target is the forward return demeaned across that date's cross-section, because the
backtest only ranks stocks against their peers in the same month. The `close` path it
emits is therefore a relative performance path; only its ordering across stocks means
anything, and it should not be read as a price target.

## Why not let an LLM write factors?

RD-Agent generates and executes factor code. Here candidates are reviewed Python
functions with a written hypothesis and citation. If an LLM proposer is added, it should
only choose among templates and parameters, never execute free-form code, and its
proposals still pass through the same multiple-testing gate.

## Synthetic data

`demo_ohlcv` plants slowly varying drifts so momentum works by construction. It exists to
test the pipeline end to end and in CI. Its numbers are not evidence of anything.
