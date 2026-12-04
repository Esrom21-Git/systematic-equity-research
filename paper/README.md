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
— the month's final session closed and its bar present — **and** broker acceptance.

**2026-12 is recorded as skipped: broker acceptance incomplete.** The December 1 window
offered only five minutes of regular session before it opened (open 14:30 UTC, window
14:35–14:45 UTC), which is not enough room to complete acceptance without rushing it.
The month stays in the monthly report. **Its return is `N/A` because the formal
portfolio had not started** — not because the month returned zero.

That distinction matters once the book holds stocks. A skip explains why nothing
traded; it does not excuse the month from valuation. A book that fell from 100,000 to
97,000 with no trades and no cash flows **returned −3% that month**, and `qm skip`
records a month-end mark so that return appears. If the book holds positions and the
month's final bar is missing, `qm skip` refuses rather than recording an unvalued skip,
because that would hide a real return and understate drawdowns.

The next eligible window is derived from the calendar, not assumed: December's final
session is **Thursday 2026-12-31** (closing 21:00 UTC), 2027-01-01 is not a session, so
the next session is **Monday 2027-01-04** and the window is **14:35–14:45 UTC**, i.e.
**06:35–06:45 Pacific**.

Earlier entries stay exactly as written; qualifications and skips are appended, never
substituted.

## Running a cycle

```bash
qm paper --broker sim            # no credentials, no network; deterministic fills
qm broker-check                  # acceptance 1: read-only, submits nothing
qm broker-test --yes             # acceptance 2: whole-share AND fractional probes
qm skip --cycle 2026-12 --reason "..."   # record a month as deliberately not traded
qm paper --broker alpaca         # needs .env with paper credentials
```

Credentials live in `.env` (git-ignored). Copy `.env.example`. Paper keys only; never
commit them and never paste a secret into a chat or an issue. If one is exposed, rotate it.

### Failure rehearsal and Windows scheduling

Run `python -m pip install -e ".[dev]"` and `python -m pytest -v tests/test_paper_faults.py`.
The real CLI runs in disposable directories, with an offline price fixture and a clock
inside the frozen window. Clean data must produce simulated fills and reconciliation.
A missing required ticker, or one with only a prior session's close, must deliver a JSON
alert to the test HTTP receiver, exit 2, and write no order, fill, or equity snapshot to
the affected book. An unchanged price observed on the correct date is valid. The check
uses raw, dated closes and the full point-in-time membership list plus held positions;
a provider falsely stamping an old price with today's date cannot be detected this way.

On Windows the same suite registers a uniquely named **disposable** task, confirms it
imports disabled, starts only its offline rehearsal on demand, checks the scheduler's
`LastTaskResult` and receipt at the receiver, then removes it. A Linux pass does not
verify this step.

To prepare a deployment definition on the Windows host, use the installed environment's
Python and a private state directory outside the checkout. This example covers the one
signal month **December 2026** (execution in January 2027):

```powershell
$state = Join-Path $env:LOCALAPPDATA "QM-paper-simulator"
New-Item -ItemType Directory -Force $state | Out-Null
python -m qm.paper_task render --first-signal-month 2026-12 --last-signal-month 2026-12 --state-dir "$state" --output "$state\monthly.xml"
```

Rendering only writes an XML file and refuses to overwrite it. If imported, it is
**disabled**. Each trigger uses the exchange calendar and expires at the end of its
frozen execution window; there is no delayed start, retry, or start on demand. The
task is bound to the registering user's interactive session and the exact Python
interpreter used to render it. For real-data simulation install `.[data,dev]` there.
Configure a receiver that accepts a JSON POST and returns 2xx in the private
`alert-url.txt` in the state directory; never commit its URL. Review delivery before
enabling any simulator schedule. The wrapper logs the child exit code to `paper-task.log`
and returns it unchanged. Replay uses `paper/replay/`; scheduled simulation refreshes bars
and keeps its separate book in `paper/scheduled-sim/` within that state directory.

The task has no route to Alpaca. Before considering a separate venue rollout, complete
the read-only check and both reconciled probes, isolate each book's venue account, and
establish opening balances independent of the qualified November simulator fills.
Nothing in a rehearsal starts the formal record, backfills December, or supplies a return.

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

## When broker acceptance counts as passed

Three outcomes, not two. **`incomplete` is not a pass**: a probe submitted while the
market is closed is accepted and queued, which demonstrates nothing about fills,
positions or cash. Calling that a pass would retire the risk on paper without retiring
it in fact.

A run passes only when **all six** hold:

1. the probe is retrievable by our own `client_order_id`;
2. the buy filled, at a quantity and price the venue confirms;
3. the unwind filled too;
4. the ending position equals the starting position;
5. the cash change is explained by the fills and any fees, within 0.01;
6. no probe order is left open at the venue.

On a timeout, the original order is **looked up, never resubmitted** — a resubmission
under a new id could double the position. `pending_cancel` is treated as still in
flight rather than terminal, because the venue may yet fill it.

**Whole-share and fractional are separate checks.** A one-share SPY probe exercises
whole-share execution only, and Alpaca marks fractional eligibility per asset, so it
says nothing about the fractional path the strategy actually submits. `qm broker-test`
runs both and records them independently; the benchmark is not ready until the
fractional probe passes.

Isolation is at the account level, not the file level: the probe moves real paper
positions and cash, so it is unwound and the residual reported, leaving a known
starting balance. A separate paper account is cleaner still.

## What this is not

Operational evidence only, and not yet a full cycle's worth: the machinery runs, the
guards fire. It says nothing about the strategies. The historical research conclusion
is unchanged — **no demonstrated edge, on preliminary data**.
