# quant-momentum

Public research repo: can a disciplined momentum strategy, an ML ranking model, or a
candle forecaster beat simple benchmarks on US large caps,
**once survivorship, lookahead, costs and multiple testing are handled honestly?**

Research only. Not investment advice. **Paper trading only**: the broker adapter is
hardwired to Alpaca's paper endpoint and there is no code path to a live account.

## Result so far

**No demonstrated edge, and preliminary.** Plain 12-1 momentum beat equal weight by
+1.83% a year over 47 months, t = +0.37, against a frozen hurdle of t >= 2.0. The blend
underperformed. 97 of 703 index members have no price data, including two failed banks,
so the result is flattered rather than hurt by the gaps. The published figures match
their saved run exactly, but that run cannot yet be re-executed from its original
inputs. Broker execution is unverified. Full summary: [RESULTS.md](RESULTS.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[data,dev]"
pytest                                   # 258 tests (1 needs the kronos extra), incl. lookahead checks on every signal
qm research --demo                       # full pipeline offline on synthetic data
qm research                              # real data: point-in-time S&P 500, 10 years
qm research --max-price 100              # restrict picks to stocks under $100
qm factor-lab                            # test candidate factors (appends to the trial log)
```

Every run reports two things that decide whether the strategy has a case at all:

```bash
qm research --model-kind ridge           # trees (default) or hard-shrinkage linear
qm research --tax-short 0.35 --tax-long 0.15   # after-tax table; 0 = sheltered account
```

- **The baseline gate.** `naive_blend` is the sign-aligned, unweighted mean of the
  model's own features -- no parameters, nothing fitted. It is reported next to every
  model on the same months. A model that cannot beat the mean of its own inputs is
  adding variance, not information, and the run says so in words.
- **Tax.** Rebalancing a concentrated book monthly realises gains almost entirely
  short-term; the equal-weight benchmark defers nearly all of its. Comparing them
  pre-tax flatters the active strategy, so pass your real rates and read table 3b.
- **Deflated Sharpe.** Every backtest row carries a DSR alongside its PSR, deflated
  by the trial count in `research/factor_log.jsonl` plus the strategies in the table.
  Run `qm factor-lab` without `--no-log` first, or the count is zero and the
  adjustment does nothing -- the run warns you when that happens.
- **Forecasters face the same gate.** Cached `qm kronos` scores are compared with the
  blend on exactly the months they cover and, above 12 months, get their own backtest
  and after-tax rows. Below that they are reported but kept out of the tables.

The evaluation is frozen in [research/FREEZE.md](research/FREEZE.md), which supersedes
[research/PREREGISTRATION.md](research/PREREGISTRATION.md). The deflated Sharpe and the
trial log only protect you if the thresholds exist before the numbers do.

The exploratory `research` workflow is **manual-only** (`workflow_dispatch`); it no
longer runs on a schedule. CI still runs on every push and pull request.

### Candle forecasters

Two are available, both scored through the same adapter so they are directly comparable:

```bash
qm kronos --months 12                    # our own model (default); then rerun `qm research`
qm kronos --forecaster both --months 12  # ours and Kronos side by side
qm research                              # prints each forecaster's IC
```

**Ours** (`qm/forecaster.py`) is trained here, on our own data, refit walk-forward as the
backtest advances. No third-party code, no downloaded weights, and -- because it never saw
any of the dates it scores -- no training cutoff, so the whole sample is usable.

**Kronos** is vendored at `qm/vendor/kronos/` (MIT, see [CREDITS.md](CREDITS.md)), so no
clone is needed. It needs torch, and it still downloads pretrained weights:

```bash
pip install -e ".[kronos]"
qm kronos --forecaster kronos --months 12
pytest tests/test_kronos_integration.py
```

Because Kronos was pretrained on overlapping market history, it only scores dates after
`TRAINING_CUTOFF`; earlier dates are skipped, or tagged `contaminated` if you force them
with `--allow-contaminated`. That restriction is the reason our own model exists.

## What's in it

| Module | Role |
|---|---|
| `qm/universe.py` | Point-in-time S&P 500 membership (vendored, see CREDITS) and price-coverage report |
| `qm/data.py` | Daily OHLCV via OpenBB, falling back to yfinance; parquet cache; synthetic generator |
| `qm/signals.py` | Momentum 12-1, volatility, risk-adjusted and residual momentum, 52-week high, reversal |
| `qm/features.py` | Monthly panel, z-scored within each month's universe, with next-month labels |
| `qm/model.py` | Ranking model (trees or ridge), walk-forward; `naive_blend` baseline; importance |
| `qm/factor_lab.py` | Propose → test → keep/discard loop with Holm correction, holdout, redundancy filter |
| `qm/forecaster.py` | Our own candle forecaster: window features, trained walk-forward, no cutoff |
| `qm/kronos_signal.py` | Scoring adapter shared by both forecasters, plus the training-cutoff guard |
| `qm/vendor/kronos/` | Vendored Kronos model code (MIT), used as the benchmark |
| `qm/stats.py` | IC, t-stats, Holm, probabilistic and deflated Sharpe ratio |
| `qm/backtest.py` | Top-decile monthly backtest with turnover costs and capital gains tax |
| `qm/runs.py` | Saves config, data fingerprint and git commit with every run |

### Research and paper trading

```bash
qm audit                                 # what the data is, before measuring anything
qm evaluate                              # the frozen exploratory evaluation
qm paper --broker sim                    # one paper cycle, no credentials needed
qm broker-check                          # acceptance 1: read-only, submits nothing
qm broker-test --yes                     # acceptance 2: ONE small order, reconciled
qm report                                # the monthly report
```

- [research/FREEZE.md](research/FREEZE.md) - the frozen evaluation specification
- [research/STATISTICS.md](research/STATISTICS.md) - PSR, DSR, and the effective
  trial-count estimator, with its inputs and limitations
- [paper/README.md](paper/README.md) - the forward paper record and its guards

See [DESIGN.md](DESIGN.md) for the methodology, decisions, and known threats to validity.

## Roadmap

- [x] Point-in-time universe, walk-forward ML, factor lab, CI
- [x] Own candle forecaster (no cutoff) with vendored Kronos as a benchmark
- [x] Baseline gate (`naive_blend`) and after-tax backtest
- [x] Frozen exploratory evaluation on real data, and write-up ([RESULTS.md](RESULTS.md))
- [ ] Restore a reproducible price snapshot with a content hash, so the published run can
      be re-executed from its original inputs
- [ ] Broker acceptance: whole-share and fractional probes flat, zero open orders,
      at most $0.01 unexplained
- [ ] Delisting returns (CRSP-style) to close the remaining survivorship gap
- [ ] Paper trading: monthly picks, manual approval, append-only ledger, kill switch
- [ ] Port execution simulation to nautilus_trader (slippage, fills)
- [ ] Optional LLM news check that can veto a pick but never choose one
