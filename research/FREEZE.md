# Frozen specification for the first real-data evaluation

This file fixes the windows, strategies, eligibility rules and cost assumptions
**before** any real-data performance is examined, and is committed before the
evaluation runs.

A note on what that commit does and does not prove. Git is **version history, not
timestamp evidence**: a commit's author and committer dates can both be set by
whoever makes it (`git commit --date`, `GIT_COMMITTER_DATE`), so the ordering here is
a local record under our own control, not independent attestation. It is useful
because it makes a later edit visible, not because it proves when anything happened.
Independent evidence would need an external receipt over the file's hash; none
exists. The same limitation applies to the integrity records in the paper ledgers,
which are labelled `evidence_class: "local"` for this reason.

It supersedes the thresholds in [PREREGISTRATION.md](PREREGISTRATION.md) for this
evaluation. That file described a single definitive run; the data audit showed the data
cannot support one, so this is scoped as **exploratory** instead.

Frozen at commit: `ac1fc6a` (the commit that introduced this file)     Date: 2026-11-30

## Why this is exploratory and not definitive

`qm audit` returned **BLOCKED** on the real 10-year universe:

- 115 of 721 requested tickers return no data at all, including **SIVB** and **FRC**,
  two banks that failed in 2023. Their delisting returns are exactly the downside a
  long-only strategy would have taken.
- Coverage of actual index members runs from 83% in 2017 to 99% in 2026.
- 95 departed tickers still carry prices, some under symbols reassigned to other
  companies.

No result from this data can establish that the strategy beats its benchmark. A
definitive claim requires a source with delisting returns. What this evaluation can do
is produce an exploratory result with its limitations stated, and show whether the
answer is even close enough to be worth pursuing further.

## Windows (frozen)

Dates are actual month-end trading days from the panel, not calendar month ends.

| Window | Span | Months | Member coverage |
|---|---|---|---|
| **Primary development** | 2021-01-29 .. 2024-11-29 | 47 | min 90.3%, mean 94.1% |
| **Secondary development** | 2017-11-30 .. 2024-11-29 | 85 | min 83.4%, mean 90.6% |
| **Sealed holdout** | 2024-12-31 .. 2026-11-27 | 24 | min 97.6%, mean 98.9% |

The primary window is every month whose coverage reaches 90%. The secondary window is
the full available panel over the same development period.

**The difference between primary and secondary is "window sensitivity", not a bias
estimate.** The two windows differ in both period and composition, so the gap cannot
isolate the effect of the missing names. It shows only whether the conclusion depends
on which window is used.

**The holdout is sealed.** It is not examined during development, not used to choose
between strategies, and is opened exactly once, against the specification frozen here.
If the specification changes after development, the change is disclosed in this file
and the holdout remains sealed until a later, separately frozen specification.

Per-month coverage and the missing-name list are reported with every result:
`research/coverage_by_month.csv` and the `missing_tickers` table from `qm audit`.

## Strategies (frozen)

Two, both rule-based with no fitted parameters:

1. **`mom_12_1`** -- plain 12-1 month momentum, the textbook signal.
2. **`naive_blend`** -- the sign-aligned, unweighted mean of the six features, with
   directions declared in `FEATURE_SIGNS` from the literature before any fitting.

Benchmark: **equal weight over the identical eligible universe**, point-in-time.

**The ML models and both forecasters are excluded from this evaluation.** They come
back only once this comparison is reliable, and only through the baseline gate. Nothing
is added to this list after the primary window is examined.

## Eligibility (frozen)

Identical for strategies and benchmark, computed once by `backtest.eligible()` and
passed to both. A name is eligible in month *t* when it has, at *t*: a price, a
forward return, a score, and point-in-time index membership.

- Point-in-time membership is **required**. `--no-pit` admits 85 of the 95 stale or
  reassigned tickers and must not be used for any result from this data.
- A held name that leaves the eligible set is **counted, not silently dropped**
  (`vanished_positions` in the backtest output). On the current data this is zero in
  every month. **If it becomes non-zero, the affected result is reported as
  inconclusive**, because the exit is unpriced.
- A missing price stays NaN. It is never treated as a zero return.

## Costs and tax (frozen)

Reported in this order, and the first is the headline:

1. **After trading costs only** -- 10 bps per unit of one-way turnover. This is the
   primary basis of comparison.
2. **Taxable scenarios**, as clearly-labelled sensitivities, not as the headline:
   35% short-term / 15% long-term, and 20%/15%. The benchmark receives the **same**
   tax treatment and the same liquidation assumption, so the comparison stays like
   for like.

Unrealised gains at the end of a window are reported (`deferred`), not charged. The
intended account type is **unresolved**, so no after-tax investment conclusion is
drawn from this evaluation -- the taxable scenarios only show how much the account
type matters.

## What is reported (frozen)

Not a single best Sharpe ratio. For every strategy, against the benchmark, on each
window:

- benchmark-relative: annualised excess return, tracking error, information ratio,
  **t-statistic on the paired monthly difference**, hit rate, worst rolling 12-month excess
- absolute: CAGR, volatility, Sharpe, max drawdown, months
- turnover per month, and cost sensitivity at 0, 5, 10, 20 and 40 bps
- uncertainty: PSR, and DSR with **both** the raw trial count and the
  correlation-adjusted effective count from `stats.effective_trials`, since the
  momentum variants correlate about 0.73 pairwise and raw N overstates the search
- data quality alongside every number: coverage range and missing-name count

## How the result will be described

- **"Inconclusive"** if the excess-return t-statistic does not clear 2.0, if the sign
  flips between the primary and secondary windows, or if any month reports a vanished
  position.
- **"Exploratory evidence of an edge, not established"** if it clears 2.0 on the
  primary window, holds its sign on the secondary, and survives cost sensitivity to
  20 bps. This still does not license trading, because of the missing-name gap.
- **"Underperforms on this data"** if the excess is negative. Reported plainly, with
  the limitations above, and **without** claiming anything about whether momentum
  works in general. This data cannot support that claim in either direction.

No other framing is used, and the wording is chosen here rather than after seeing the
numbers.

## Disclosure log

Any change to this specification after it is committed is appended here with its
reason and date. An empty log is the claim that nothing changed.

- **2026-11-30 — data corrected, specification unchanged.** 18 verified symbol
  renames were added (`qm/corporate_actions.py`), so those companies are now present
  during their actual membership months instead of absent. Renamed pairs are also
  collapsed into one continuous name, because treating UTX and RTX as two names made
  the backtest book an exit for a position a holder actually kept.

  The windows, strategies, eligibility rules, cost assumptions, reporting and verdict
  wording are all **unchanged**. Only the input data improved, so the re-run is
  directly comparable to the archived pre-correction results in `research/archive/`.

  Effects: missing members 115 -> 97 of a 703-name canonical universe; audit verdict
  BLOCKED -> PRELIMINARY; primary-window coverage min 90.3% -> 92.1% (mean 94.1% ->
  95.0%); secondary min 83.4% -> 86.0% (mean 90.6% -> 92.3%). The coverage figures in
  the window table above are the pre-correction values and are left as written.

  Conclusion unchanged: both strategies inconclusive. The holdout remains sealed.

- **2026-12-01 — December skipped, specification unchanged.** The 2026-11-30 signal
  was valid but its execution window (2026-12-01 14:35–14:45 UTC) began five minutes
  after the regular open, leaving no room to complete broker acceptance without
  rushing it. Recorded in every ledger as `skip` with the reason "skipped: broker
  acceptance incomplete", kept in the monthly report, and **no return backfilled**.
  Per the frozen rule the next eligible window is 2027-01-04 14:35–14:45 UTC, derived
  from the exchange calendar: December's final session is 2026-12-31 and 2027-01-01 is
  a holiday. No rule changed; this is the skip rule operating as written.
