# Results

**Verdict: no demonstrated edge. Preliminary.** Neither strategy beats an equal-weight
benchmark of the same point-in-time S&P 500 universe by a margin that can be
distinguished from noise. This is a statement about this implementation on this data,
not a claim that momentum cannot work.

## The numbers

Frozen specification in [research/FREEZE.md](research/FREEZE.md), after 10 bps of
turnover cost, against equal weight over the identical eligible universe. The sealed
holdout (2024-12-31 to 2026-11-27) has **not** been opened.

| Window | Strategy | Excess / yr | t | Info ratio | Tracking error | Months |
|---|---|---|---|---|---|---|
| Primary, 2021-01 to 2024-11 | `mom_12_1` | **+1.83%** | **+0.37** | +0.19 | 9.72% | 47 |
| Primary | `blend` | −0.83% | −0.17 | −0.09 | 9.51% | 47 |
| Secondary, 2017-11 to 2024-11 | `mom_12_1` | +0.40% | +0.11 | +0.04 | 9.49% | 85 |
| Secondary | `blend` | −2.57% | −0.68 | −0.26 | 9.98% | 85 |

The frozen hurdle was t ≥ 2.0. Both strategies are **inconclusive**: tracking error is
roughly five times the excess, so 47 months cannot tell a 1.8% edge from zero. The
momentum point estimate is positive in both windows but halves in the longer one, so
the conclusion is also window-sensitive.

## Why it is preliminary

- **97 of 703** index members return no price data at all. Among them are **SIVB** and
  **FRC**, two banks that failed in 2023; their near-total losses are exactly the
  downside a long-only book would have taken, and their absence flatters the result.
- Member coverage is 92.1% minimum (95.0% mean) in the primary window and 86.0% minimum
  (92.3% mean) in the secondary, rising over time, which is the signature of missing
  failures rather than missing data.
- 18 verified symbol renames are included. Acquisitions are not substituted, because an
  acquirer's history is a different company's returns.

## Reproducibility

The published figures are a faithful transcription of the saved run
[`research/archive/20261130T073400Z_evaluate`](research/archive/20261130T073400Z_evaluate/):
`mom_12_1` primary excess 0.018347 (1.83%), t 0.3735, 47 months, matching to every
reported digit.

**The run itself cannot currently be re-executed from its original inputs.** Three
things are missing:

1. **The price snapshot.** `data_cache/ohlcv.parquet` was git-ignored and is no longer on
   disk. A fresh download would be a different dataset, so it is not substituted.
2. **A clean code commit.** The run recorded `git: 44e6554-dirty`, produced from an
   uncommitted tree. The evaluation code is identical between `60ea7a3` and `main`, so
   `60ea7a3` is the closest clean commit, but the dirty state was not recorded.
3. **A strong data fingerprint.** The stored fingerprint is a ticker count, a date range
   and the sum of the last day's prices. It cannot verify that a reconstructed snapshot
   matches the original's history.

Until a snapshot is restored and its hash recorded, the result should be read as
reported-but-unreproduced.

## Broker execution

**Unverified.** A read-only connection check has passed against the Alpaca paper
account (active, $100,000 cash, flat, no open orders), but no order has been submitted.
Acceptance requires both the whole-share and fractional probes to finish flat with zero
open orders and at most $0.01 unexplained across the run. That has not happened.

## What would change the conclusion

A source with delisting returns, a reproducible price snapshot, and a longer clean
sample. A forward paper record only counts once the probe passes and the formal `v2`
ledgers have accumulated real holding periods.
