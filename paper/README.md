# Forward paper record

Three strategies tracked from the same start date, each with its own append-only
ledger. **Our ledger is the system of record.** The broker is a counterparty we
reconcile against every cycle; when the two disagree that is logged as an incident,
never fixed by adopting the broker's number.

| Ledger | Strategy |
|---|---|
| `mom_12_1-v1/ledger.jsonl` | plain 12-1 month momentum, top decile, equal weight |
| `blend-v1/ledger.jsonl` | sign-aligned unweighted mean of the six features |
| `equal_weight-v1/ledger.jsonl` | benchmark: all point-in-time members, equal weight |

Rules are frozen in `PAPER_RULES` (`qm/cycle.py`). Changing any of them requires a new
version string and therefore a new ledger, so a record is never a blend of two
specifications. Starting cash 100,000; monthly rebalance; fractional shares; 5 bps
assumed slippage; 0.5% cash buffer.

## Running a cycle

```bash
qm paper --broker sim            # no credentials, no network; deterministic fills
qm paper --broker alpaca         # needs .env with paper credentials
```

Credentials live in `.env` (git-ignored). Copy `.env.example` and fill it in. Paper
keys only; never commit them and never paste a secret into a chat or an issue. If one
is exposed, rotate it.

## What the cycle guarantees

- **Decision before action.** The `signal` record — target weights plus a fingerprint
  of the data they came from — is written and flushed before any order exists. A crash
  mid-cycle cannot let the record be rewritten to match whatever filled.
- **No duplicate orders.** Each order id is derived from (version, cycle, ticker, side);
  an id already in the ledger is skipped, so re-running a cycle is a no-op.
- **Stale data aborts.** Prices older than 5 business days stop the cycle before any
  order is placed.
- **Reconciliation every cycle**, with mismatches recorded as incidents.
- **No invented fills.** An accepted-but-unfilled order stays an order.
- **Append-only.** `Ledger.verify()` re-reads the file and fails on any sequence gap.

## Changes made before the record opened

Two problems the first real-data cycle exposed, both fixed before this record began.
The dry run that found them is preserved in `dryrun/`.

1. **Whole-share execution made the benchmark unimplementable.** At 100,000 across 496
   equally weighted names each position is about 200, so every name priced above that
   rounded to zero: 186 names dropped and 37.5% of intended weight unheld, turning the
   benchmark into a cheap-stock fund. Execution is now fractional.
2. **Targeting 100% of equity overdrew cash** by about 50 per book once slippage was
   charged. Hence the 0.5% cash buffer.

## Status

Cycle 1 (2026-11) complete for all three strategies: full reconciliation, zero
incidents, ledgers verified. Fills are simulated — `--broker alpaca` has not yet run,
because credentials are not set.

**This is operational evidence, not investment evidence.** The first three months test
whether the machinery is dependable. Judging the strategies needs far longer, and the
historical research conclusion is unchanged: no demonstrated edge.
