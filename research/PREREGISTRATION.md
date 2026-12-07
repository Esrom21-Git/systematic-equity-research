# Pre-registration: the first real-data run

> **SUPERSEDED by [FREEZE.md](FREEZE.md).** This document was never committed to: its
> blanks were never filled and no run was made against it. The data audit then showed the
> data could not support the single definitive run it describes, so the evaluation was
> re-scoped as exploratory and frozen in `FREEZE.md` instead. That is the specification
> the published result was measured against. This file is kept unchanged below as a
> record of what was originally planned. Results are summarised in
> [../RESULTS.md](../RESULTS.md).

Status: **DRAFT — not yet committed to.** Fill in the two blanks below, commit this file,
and only then run `qm research` on real data. Committing it first is the whole point: the
deflated Sharpe ratio and the factor log already in this repo protect against p-hacking
only if the thresholds exist before the numbers do.

Date committed: `__________`     Commit hash of this file: `__________`

## The question

Does any strategy in this repo beat an equal-weight portfolio of the same universe,
out of sample, after costs and after tax?

Not "does momentum work" — that is settled in the literature. The question is whether
*this implementation, in this account, at this size* clears its own benchmark.

## The run

One run. If the data loads, that is the run.

```bash
qm factor-lab --years 10                 # first: establishes the trial count
qm kronos --forecaster both --months 24  # optional: puts forecasters in the tables
qm research --years 10 --tax-short <RATE> --tax-long <RATE>
```

The factor-lab run has to come first and without `--no-log`. It writes
`research/factor_log.jsonl`, and the number of lines in that file is the denominator
the deflated Sharpe in threshold 3 is measured against. With no log the deflation runs
over only the handful of strategies in the backtest table, which is a far lower bar
than this document intends; `qm research` prints a warning when the log is empty.

- Universe: point-in-time S&P 500 members, monthly (`--no-pit` is not used)
- Portfolio: top decile by score, equal weight, rebalanced monthly
- Costs: 10 bps per unit of one-way turnover
- Benchmark: equal weight over the same point-in-time universe, same months
- Both `--model-kind trees` and `--model-kind ridge` are run and reported

Account tax rates, to be filled in before committing:
short-term `__________`, long-term `__________`.
If the account is tax-sheltered, write `0` and `0` and say which account.

## Thresholds, declared now

The primary metric is **after-tax Sharpe ratio versus the benchmark's after-tax Sharpe**,
over the same months. Pre-tax numbers are reported for diagnosis only and decide nothing.

A strategy passes only if **all five** hold:

1. After-tax Sharpe exceeds the benchmark's after-tax Sharpe.
2. Mean IC t-statistic >= 2.0 over the out-of-sample window.
3. Deflated Sharpe > 0.95, as printed in the `DSR` column of the backtest table.
   That column counts every trial in `research/factor_log.jsonl` plus every strategy
   in the table. If the warning about an empty log appears, this threshold is void and
   the run does not count.
4. Maximum drawdown no more than 5 percentage points worse than the benchmark's.
5. For a *fitted* model or forecaster specifically: it beats `naive_blend` on IC over
   the same window. Anything that cannot beat the unweighted mean of its own features
   is dropped in favour of the blend, whatever its backtest Sharpe says. This applies
   to `qm/forecaster.py` as much as to the tree and ridge models.

Four out of five is a fail. Partial credit is how false positives get published.

## What a failure means, and what it does not license

If nothing passes, the result is: **buy the index.** That is a real finding and it gets
written up in `research/` like any other.

Specifically ruled out in advance, because each one manufactures a false positive:

- re-tuning hyperparameters and re-running
- adding features, factors or forecasters and re-running
- changing the universe, the window, or the rebalance frequency
- switching to a benchmark that is easier to beat
- dropping the tax model because it is inconvenient
- reporting the pre-tax table as the headline

If an idea genuinely arrives after the run, it goes in the factor log as a new trial and
raises the bar for everything after it. That is what the trial count is for.

## Gaps accepted in advance

These are known, unfixed, and must not be discovered later as excuses:

- Delisting returns are not modelled, so survivorship bias remains. The direction is
  known: it flatters the strategy.
- Free data sources miss many delisted names. `qm research` logs price coverage; if
  coverage is below 90% of historical members in any month, say so in the write-up.
- No slippage or market impact. Large-cap and small size keeps this small, not zero.
- About 120 monthly observations. Error bars are wide and PSR is reported for that reason.
- The tax model uses one averaged lot per ticker, not FIFO lots, and charges tax in the
  month of realisation rather than in April. See `qm/backtest.py`.

## If something passes

Passing does not mean trading it. It means proceeding to the next gate:

1. Write up the result, including every number, not just the favourable ones.
2. Paper trade monthly for at least 12 months: generate picks, record them with a
   timestamp *before* the month starts, append-only, no edits.
3. Compare the paper record to what this backtest predicted. A paper Sharpe less than
   half the backtest Sharpe means the backtest is wrong, not that the market is.
4. Only then discuss real money, and then only in a tax-sheltered account unless the
   after-tax case was the one that passed.

## Kill criteria, declared now for later

Once live, stop and re-evaluate if any of these occurs. Written now so they are not
negotiated during a drawdown:

- Rolling 12-month return trails the benchmark by more than 10 percentage points.
- Drawdown exceeds the backtest's worst drawdown by more than 5 percentage points.
- Realised monthly turnover exceeds the backtested turnover by more than 50%.
- Two consecutive months where executed picks differ from the model's picks, for any
  reason. That is a process failure and matters more than performance.

Stopping means moving to the benchmark, not to a revised strategy.
