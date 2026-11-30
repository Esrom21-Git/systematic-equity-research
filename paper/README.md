# Forward paper record

Three strategies, each with its own append-only ledger. **Our ledger is the system of
record.** The broker is a counterparty reconciled against it every cycle; disagreement
is logged as an incident, never resolved by adopting the broker's number.

| Ledger | Strategy |
|---|---|
| `mom_12_1-v1/ledger.jsonl` | plain 12-1 month momentum, top decile, equal weight |
| `blend-v1/ledger.jsonl` | sign-aligned unweighted mean of the six features |
| `equal_weight-v1/ledger.jsonl` | benchmark: all point-in-time members, equal weight |

Rules are frozen in `PAPER_RULES` (`qm/cycle.py`). Changing one requires a new version
string and a new ledger, so a record is never a blend of two specifications. Starting
cash 100,000; monthly; fractional shares; 5 bps assumed slippage; 0.5% cash buffer.

## Status: no formal record has started yet

The 2026-11 entries are an **operational test**, qualified in the ledgers themselves
(`kind: qualification`). The accurate description of what happened is:

> **First internal simulated rebalance completed.**

Not a monthly cycle, and not a performance observation. Specifically:

- The 2026-11 selection used prices through **2026-11-27** and labelled them a November
  month-end signal. November 2026 ends on its final session **2026-11-30**, closing
  21:00 UTC; the 27th was the early-close half day after Thanksgiving. A selection made
  before the month's final session closes is a partial-month signal.
- **Fills were simulated.** No broker was contacted. Alpaca integration is written and
  credential-gated but has never made a call, so it is untested.
- A performance observation needs the subsequent holding period, which has not elapsed.

The formal record begins at the first cycle that passes `qm.market_calendar.timing_gate`
— the month's final session closed and its bar present. Earlier entries stay exactly as
written; the qualification is appended, not substituted.

## Running a cycle

```bash
qm paper --broker sim            # no credentials, no network; deterministic fills
qm paper --broker alpaca         # needs .env with paper credentials
```

Credentials live in `.env` (git-ignored). Copy `.env.example`. Paper keys only; never
commit them and never paste a secret into a chat or an issue. If one is exposed, rotate it.

## What the cycle enforces

- **Month must be over.** The exchange calendar (`exchange_calendars`, XNYS) decides,
  including holidays and early closes. `pd.bdate_range` would have called 2026-11-26
  (Thanksgiving) a session and missed that the 27th closed three hours early. A cycle
  run before the close records an incident and submits nothing.
- **Decision before action.** The `signal` record — target weights plus a fingerprint of
  the data behind them — is flushed before any order exists.
- **Independent attestation.** Sequence numbers only order writes in our own file, which
  is evidence about us. So the selection's content hash is recorded together with the
  **venue's own server clock**, read before submission. A third party can compare that
  against the venue's own order timestamps. The digest commits to the holdings without
  revealing them.
- **Per-asset tradability.** Fractional support at Alpaca is per-asset, not
  account-wide. Each name's `tradable` and `fractionable` flags are checked before
  submission: untradable names are excluded loudly and weights renormalised,
  whole-share-only names are floored with the shortfall reported. Silently dropping
  them would distort the benchmark the way whole-share rounding already did once.
- **Interrupted submissions recover.** If the venue accepts and fills an order and the
  connection drops before we record it, restarting looks the order up by its stable
  `client_order_id` and writes the missing fill before planning anything new. Without
  this, a restart would re-plan from a stale position and buy the same thing twice.
- **Stale data aborts** before any order.
- **No duplicate orders.** Ids derive from (version, cycle, ticker, side).
- **No invented fills.** An accepted-but-unfilled order stays an order.
- **Append-only.** `Ledger.verify()` re-reads the file and fails on a sequence gap.

## Changes made before any formal record opened

Problems found by running it, each fixed before the record it would have corrupted.
The dry run that exposed the first two is preserved in `dryrun/`.

1. **Whole-share execution made the benchmark unimplementable.** At 100,000 across 496
   equally weighted names each position is about 200, so every name above that rounded
   to zero: 186 names dropped, 37.5% of intended weight unheld, benchmark turned into a
   cheap-stock fund. Execution is now fractional.
2. **Targeting 100% of equity overdrew cash** by about 50 per book once slippage was
   charged. Hence the 0.5% buffer.
3. **The month-end timing rule was not enforced at all**, which produced the qualified
   2026-11 entries above.

## What this is not

Operational evidence only, and not yet a full cycle's worth: the machinery runs, the
guards fire. It says nothing about the strategies. The historical research conclusion
is unchanged — **no demonstrated edge, on preliminary data**.
