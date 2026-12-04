"""One monthly paper-trading cycle: select, plan, execute, reconcile, report.

The ordering is the point. Selections and target weights are written to the ledger and
flushed to disk *before* a single order exists, together with a fingerprint of the data
they came from. If the process dies halfway through, what we intended is already
durable and cannot be quietly rewritten to match what happened.

Operational guards, each tied to a way a forward record goes wrong:

- **Stale data.** Prices older than `MAX_STALE_BUSINESS_DAYS` abort the cycle before
  any order. A signal from last month's prices is worse than no signal.
- **Duplicate orders.** Every order id is derived from (version, cycle, ticker, side),
  and any id already in the ledger is skipped. Re-running a cycle is therefore safe.
- **Reconciliation.** Our positions are compared with the broker's every cycle, and a
  mismatch is recorded as an incident rather than resolved by adopting their number.
- **No invented fills.** An accepted-but-unfilled order stays an order. Reconciliation
  is what closes the gap.

Nothing here chooses a strategy or a parameter: those are frozen in `PAPER_RULES`.
Changing any of them requires a new version string and therefore a new ledger.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from . import broker as bk
from . import market_calendar as mcal
from .features import build_panel, month_ends
from .ledger import Ledger, client_order_id
from .model import naive_blend
from .runs import fingerprint

log = logging.getLogger(__name__)

# Frozen paper-trading rules. A change here means a new version and a new ledger.
PAPER_RULES: dict[str, Any] = {
    "universe": "point-in-time S&P 500 members",
    "selection": "top 10% by score, equal weight",
    "rebalance": "monthly, on the last available trading day",
    "signal_source": "validated prices from the completed month's final exchange session",
    "execution": "market orders, fractional shares to 4dp",
    "execution_session": "the first trading session after the signal session",
    "execution_window_local": ("09:35", "09:45"),
    "execution_tz": "America/New_York",
    "missed_window_policy": ("submit no new rebalance orders; retain existing holdings, "
                             "or cash for a new portfolio; record the incident; include "
                             "the month in subsequent performance reporting"),
    "outstanding_order_policy": ("cancel anything still unfilled when the window closes, "
                                 "then reconcile; a restart days later must not initiate "
                                 "the missed trades"),
    "share_precision": 4,
    "top_frac": 0.10,
    "starting_cash": 100_000.0,
    "slippage_bps": 5.0,
    # Invest slightly under full equity so slippage and commission cannot
    # overdraw cash. Targeting 100% left every book about $50 short.
    "cash_buffer": 0.005,
    "min_names": 20,
    # A ledger/venue balance difference above this blocks new orders.
    "balance_tolerance": 0.01,
    # Required headroom between intended buy notional and available
    # buying power, after what open orders already reserve.
    "affordability_margin": 0.002,
}
STRATEGIES = {"mom_12_1": "mom_12_1", "blend": "blend", "equal_weight": None}
# v1 holds November's rehearsal: simulator fills that left 49/49/496 positions and
# a qualification record saying it is not the formal record. Those balances would be
# counted as the opening book, so the formal record starts in a FRESH ledger at v2
# and v1 is preserved untouched as rehearsal history.
VERSION_SUFFIX = "v2"

# One Alpaca paper account means one strategy can be broker-executed; the others are
# modelled on the simulator so the comparison still exists. The benchmark is tracked
# separately rather than competing for the same account, which also keeps the first
# broker reconciliation small enough to actually verify by hand.
BROKER_STRATEGY = "mom_12_1"
MAX_STALE_BUSINESS_DAYS = 5
# Below this the spread costs more than the rebalance is worth.
MIN_TRADE_DOLLARS = 1.0


def version_for(strategy: str) -> str:
    return f"{strategy}-{VERSION_SUFFIX}"


def cycle_id(asof: pd.Timestamp) -> str:
    return asof.strftime("%Y-%m")


@dataclass
class CycleResult:
    strategy: str
    cycle: str
    signals: int
    orders: int
    fills: int
    incidents: list[str]
    snapshot: dict[str, Any]
    reconciliation: dict[str, Any]


def signal_digest(payload: dict[str, Any]) -> str:
    """Content hash of a selection, so it can be attested without revealing it."""
    import hashlib
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def check_staleness(px: pd.DataFrame, now: pd.Timestamp | None = None) -> str | None:
    """Is the price table as a whole too old to trade on?

    This is the coarse check and it is deliberately not sufficient on its own: it
    looks at the newest date anywhere in the table, so a single still-updating
    ticker keeps it quiet while another has stopped. `check_required_closes` is the
    per-ticker check that actually guards an order.

    Price bars are dated tz-naive while clocks (ours and the venue's) are UTC, so
    the comparison is done on calendar dates to keep the two comparable.
    """
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is not None:
        now = now.tz_convert("UTC").tz_localize(None)
    now = now.normalize()
    last = pd.Timestamp(px.index.max()).normalize()
    gap = len(pd.bdate_range(last, now)) - 1
    if gap > MAX_STALE_BUSINESS_DAYS:
        return (f"prices end {last.date()}, {gap} business days before {now.date()}; "
                f"limit is {MAX_STALE_BUSINESS_DAYS}")
    return None


def check_required_closes(px: pd.DataFrame, session: pd.Timestamp,
                          required: list[str]) -> tuple[str | None, list[dict]]:
    """Every name we need must have an observed close on `session`.

    The whole-table check cannot see this. One current ticker whose feed is healthy
    hides another that stopped updating, and the hidden one still gets a weight, a
    price from whenever it last traded, and an order. That is the failure this
    exists to catch.

    `required` is every name the cycle depends on: the active members being scored
    and everything already held, since a held name needs a mark even if it is not
    being bought. An unchanged price is accepted -- a flat day is a real day -- but
    an *absent* bar is not, and neither is a name whose last observation predates
    the session.

    Returns (problem or None, per-ticker detail). The detail names each offending
    ticker and the last date it was actually seen, so the cause is diagnosable
    rather than just reported.
    """
    session = pd.Timestamp(session).normalize()
    index = px.index.normalize()
    if session not in index:
        return (f"the required session {session.date()} is absent from the price "
                f"table entirely"), []

    row = px.loc[px.index[index == session][0]]
    problems: list[dict] = []
    for ticker in sorted(set(required)):
        if ticker not in px.columns:
            problems.append({"ticker": ticker, "issue": "not in the price table",
                             "last_seen": None})
            continue
        value = row.get(ticker)
        if value is None or pd.isna(value):
            seen = px[ticker].last_valid_index()
            problems.append({
                "ticker": ticker,
                "issue": f"no close observed on {session.date()}",
                "last_seen": None if seen is None else str(seen.date()),
            })
    if not problems:
        return None, []
    shown = ", ".join(
        f"{p['ticker']} (last seen {p['last_seen'] or 'never'})" for p in problems[:8])
    more = "" if len(problems) <= 8 else f" and {len(problems) - 8} more"
    return (f"{len(problems)} required name(s) have no observed close on "
            f"{session.date()}: {shown}{more}"), problems


def target_weights(panel: pd.DataFrame, asof: pd.Timestamp, strategy: str,
                   top_frac: float) -> pd.Series:
    """Equal weights over the top slice by score, or the whole universe for the benchmark.

    Uses only rows dated `asof`, so nothing after the selection date can influence it.
    """
    rows = panel.xs(asof, level="date")
    col = STRATEGIES[strategy]
    if col is None:                      # the benchmark holds everything, equally
        names = rows.index
    else:
        scores = rows[col].dropna()
        n = max(1, int(len(scores) * top_frac))
        names = scores.nlargest(n).index
    if not len(names):
        return pd.Series(dtype=float)
    return pd.Series(1.0 / len(names), index=sorted(names))


def plan_orders(targets: pd.Series, prices: pd.Series, equity: float,
                held: pd.Series, version: str, cycle: str,
                already: set[str],
                whole_only: set[str] | None = None) -> tuple[list[bk.Order], list[str]]:
    """Orders to move `held` towards `targets`. Skips duplicates.

    Fractional by default. A ticker in `whole_only` is floored to whole shares,
    because the venue will reject a fraction of it, and the resulting shortfall is
    reported rather than absorbed.
    """
    whole_only = whole_only or set()
    notes: list[str] = []
    want: dict[str, float] = {}
    unfunded: list[str] = []
    rounded: list[tuple[str, float]] = []
    for ticker, weight in targets.items():
        price = prices.get(ticker)
        if price is None or pd.isna(price) or price <= 0:
            notes.append(f"no usable price for {ticker}; not ordered")
            continue
        # Fractional shares, because whole-share rounding is an artefact of the
        # rules rather than a real constraint: at $100k across ~500 equally
        # weighted names each position is about $200, so every name priced above
        # that would round to zero and the book would silently become a
        # cheap-stock fund. Alpaca supports fractional quantities.
        exact = equity * weight / float(price)
        if ticker in whole_only:
            shares = float(np.floor(exact))
            if shares >= 1:
                rounded.append((ticker, (exact - shares) * float(price)))
        else:
            shares = round(exact, PAPER_RULES["share_precision"])
        if shares <= 0:
            unfunded.append(ticker)
            continue
        want[ticker] = shares
    if rounded:
        short = sum(d for _, d in rounded)
        notes.append(
            f"{len(rounded)} names are whole-share only at the venue; rounding them "
            f"down leaves {short:,.2f} of intended exposure unheld")
    if unfunded:
        lost = float(targets.reindex(unfunded).sum())
        notes.append(
            f"{len(unfunded)} of {len(targets)} target names need more than "
            f"{equity:,.0f} x weight for one whole share, so {lost:.1%} of intended "
            f"weight is unheld; the book is biased towards cheaper names")

    orders: list[bk.Order] = []
    for ticker in sorted(set(want) | set(held.index)):
        delta = want.get(ticker, 0.0) - float(held.get(ticker, 0.0))
        price = float(prices.get(ticker, float("nan")))
        # Skip trades too small to be worth the spread rather than too small to
        # be a whole share.
        if not np.isfinite(price) or abs(delta) * price < MIN_TRADE_DOLLARS:
            continue
        side = "buy" if delta > 0 else "sell"
        oid = client_order_id(version, cycle, ticker, side)
        if oid in already:
            notes.append(f"{side} {ticker} already submitted this cycle; skipped")
            continue
        orders.append(bk.Order(ticker, side, abs(delta), oid))
    return orders, notes


def reconcile(ours: pd.Series, theirs: pd.Series, tolerance: float = 1e-6) -> dict:
    """Compare our ledger positions with the broker's. Disagreement is an incident."""
    idx = ours.index.union(theirs.index)
    a = ours.reindex(idx).fillna(0.0)
    b = theirs.reindex(idx).fillna(0.0)
    diff = (a - b).abs()
    bad = diff[diff > tolerance]
    return {
        "names_checked": int(len(idx)),
        "matched": int((diff <= tolerance).sum()),
        "mismatched": int(len(bad)),
        "detail": {k: {"ours": float(a[k]), "broker": float(b[k])} for k in bad.index},
    }


def prices_for(px: pd.DataFrame, asof: pd.Timestamp) -> pd.Series:
    return px.loc[asof].dropna()


def recover_interrupted(led: Ledger, broker: bk.Broker, version: str, cycle: str,
                        targets: pd.Series) -> list[str]:
    """Write fills the venue holds that our ledger is missing.

    Covers the interrupted-submission case: the venue accepted and filled an order,
    then the connection dropped before we recorded it. Because every order id is
    derived from (version, cycle, ticker, side), the ids can be regenerated without
    any local state and looked up at the venue.
    """
    candidates = []
    for ticker in targets.index:
        for side in ("buy", "sell"):
            candidates.append(client_order_id(version, cycle, ticker, side))
    known = {r.get("client_order_id") for r in led.read("fill")}
    try:
        found = broker.lookup_orders([c for c in candidates if c not in known])
    except Exception as exc:  # noqa: BLE001
        log.error("could not look up orders at the venue: %s", exc)
        return []

    written = []
    for cid, info in found.items():
        qty = float(info.get("filled_qty") or 0)
        price = float(info.get("filled_avg_price") or 0)
        if qty <= 0 or price <= 0:
            continue
        if cid not in led.submitted_order_ids():
            led.append("order", {"ticker": info["ticker"], "side": info["side"],
                                 "qty": qty, "client_order_id": cid,
                                 "reference_price": price,
                                 "note": "reconstructed from the venue after an "
                                         "interrupted submission"}, cycle=cycle)
        led.append("fill", {"ticker": info["ticker"], "side": info["side"], "qty": qty,
                            "price": price, "commission": 0.0,
                            "client_order_id": cid,
                            "note": "recovered from the venue, not observed locally"},
                   cycle=cycle)
        written.append(cid)
    return written


def run_cycle(strategy: str, panel: pd.DataFrame, px: pd.DataFrame,
              asof: pd.Timestamp, broker: bk.Broker,
              root: Any = None, now: pd.Timestamp | None = None,
              require_closed_month: bool = True,
              required_names: list[str] | None = None) -> CycleResult:
    """Run one cycle for one strategy. Writes the decision before acting on it."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected {sorted(STRATEGIES)}")
    version, cycle = version_for(strategy), cycle_id(asof)
    led = Ledger(version) if root is None else Ledger(version, root=root)
    if not led.path.exists():
        led.open_ledger(PAPER_RULES["starting_cash"], PAPER_RULES | {"strategy": strategy})

    incidents: list[str] = []
    stale = check_staleness(px, now)
    if stale:
        led.append("incident", {"severity": "abort", "problem": stale}, cycle=cycle)
        log.error("cycle %s aborted for %s: %s", cycle, strategy, stale)
        return CycleResult(strategy, cycle, 0, 0, 0, [stale], {}, {})

    # The month must be over. A selection made before the final session closes is a
    # partial-month signal wearing a month-end label, which is what cycle 1 did.
    if require_closed_month:
        session, why = mcal.timing_gate(px, now=now, month=asof)
        if session is None:
            led.append("incident", {"severity": "abort", "problem": why,
                                    "rule": "month-end session must have closed"},
                       cycle=cycle)
            log.error("cycle %s blocked for %s: %s", cycle, strategy, why)
            return CycleResult(strategy, cycle, 0, 0, 0, [why], {}, {})
        if session != asof.normalize():
            why = (f"selection date {asof.date()} is not the month's final session "
                   f"{session.date()}")
            led.append("incident", {"severity": "abort", "problem": why}, cycle=cycle)
            return CycleResult(strategy, cycle, 0, 0, 0, [why], {}, {})

    # The execution window. Orders go in a fixed slot on the session AFTER the
    # signal session, so the signal uses only completed-month prices and execution
    # is at a time frozen in advance rather than whenever the script happens to run.
    if require_closed_month:
        state, win_start, win_end = mcal.window_state(
            asof, now=now,
            start_local=PAPER_RULES["execution_window_local"][0],
            end_local=PAPER_RULES["execution_window_local"][1],
            tz=PAPER_RULES["execution_tz"])
        if state != "open":
            if state == "early":
                why = (f"execution window {win_start:%Y-%m-%d %H:%M %Z} to "
                       f"{win_end:%H:%M %Z} has not opened yet")
                severity = "info"
            else:
                why = (f"execution window {win_start:%Y-%m-%d %H:%M %Z} to "
                       f"{win_end:%H:%M %Z} has passed; per the frozen policy no new "
                       f"rebalance orders are submitted, holdings are retained, and "
                       f"{cycle} is still included in performance reporting")
                severity = "alert"
            # Outstanding orders are still looked up and reconciled: an interrupted
            # execution must be finished even when the window has closed.
            recovered = recover_interrupted(led, broker, version, cycle,
                                            target_weights(panel, asof, strategy,
                                                           PAPER_RULES["top_frac"]))
            if recovered:
                rec_msg = (f"recovered {len(recovered)} fills after the window state "
                           f"was {state}")
                incidents.append(rec_msg)
                led.append("incident", {"severity": "alert", "problem": rec_msg,
                                        "client_order_ids": recovered}, cycle=cycle)
            led.append("incident", {"severity": severity, "problem": why,
                                    "window_state": state,
                                    "policy": PAPER_RULES["missed_window_policy"]},
                       cycle=cycle)
            log.warning("cycle %s %s for %s: %s", cycle, state, strategy, why)
            snap = led.snapshot(prices_for(px, asof))
            led.append("snapshot", snap, cycle=cycle)
            rec = reconcile(led.positions(), broker.positions())
            led.append("reconcile", rec, cycle=cycle)
            return CycleResult(strategy, cycle, 0, 0, len(recovered),
                               [why] + incidents, snap, rec)

    prices = px.loc[asof].dropna()
    targets = target_weights(panel, asof, strategy, PAPER_RULES["top_frac"])

    # Per-ticker close check. Everything the cycle depends on must have an observed
    # close at the signal session. A failure here stops before any order OR equity
    # mark is written -- recording a mark from a stale price puts a wrong number into
    # the forward record just as surely as trading on it would.
    #
    # `required_names` must be every ACTIVE MEMBER, not just the names that reached
    # `targets`. A member whose close is missing loses its features and is dropped by
    # build_panel before scoring, so checking only the selected names would miss the
    # exact failure this guards: a stock that silently left the universe because its
    # feed stopped. Held names are always included, since a position needs a mark
    # even when it is not being traded.
    required = sorted(set(required_names or targets.index)
                      | set(led.positions().index))
    if required:
        problem, detail = check_required_closes(px, asof, required)
        if problem:
            led.append("incident", {"severity": "abort", "problem": problem,
                                    "missing_closes": detail,
                                    "rule": "every required name needs an observed "
                                            "close at the signal session"},
                       cycle=cycle)
            log.error("cycle %s blocked for %s: %s", cycle, strategy, problem)
            return CycleResult(strategy, cycle, len(targets), 0, 0,
                               [problem] + incidents, {}, {})

    if len(targets) < PAPER_RULES["min_names"]:
        problem = (f"only {len(targets)} names selected, below the "
                   f"{PAPER_RULES['min_names']} minimum")
        led.append("incident", {"severity": "abort", "problem": problem}, cycle=cycle)
        return CycleResult(strategy, cycle, len(targets), 0, 0, [problem], {}, {})

    # The decision, written and flushed before any order exists.
    selection = {
        "asof": str(asof.date()),
        "strategy": strategy,
        "n_names": int(len(targets)),
        "weights": {k: round(float(v), 8) for k, v in targets.items()},
        "data": fingerprint(px.loc[:asof]),
    }
    digest = signal_digest(selection)
    led.append("signal", selection | {
        "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "digest": digest,
    }, cycle=cycle)

    # A LOCAL integrity record, and no more than that.
    #
    # What it does: binds a content hash of the selection to the venue clock and our
    # own clock, written before any order exists, so a later edit to the recorded
    # weights is detectable by recomputing the digest.
    #
    # What it does NOT do: establish independently that the selection preceded the
    # orders. We control the digest, the clock value we copied down, and the file
    # they sit in, so their association is ours to assert. Reading the venue clock
    # proves only that we read a clock. Independent evidence needs an external
    # receipt binding this exact digest to a time -- an RFC 3161 timestamp authority
    # or equivalent -- which is NOT implemented. `external_receipt` stays null until
    # one is implemented and exercised, and the claim stays "local" until then.
    venue_clock = None
    try:
        venue_clock = broker.clock()
    except Exception as exc:  # noqa: BLE001 - evidence gathering, not control flow
        led.append("incident", {"severity": "warn",
                                "problem": f"could not read the venue clock: {exc}"},
                   cycle=cycle)
    led.append("integrity", {
        "digest": digest,
        "digest_algorithm": "sha256 over the canonical JSON selection",
        "evidence_class": "local",
        "venue_clock_as_read": None if venue_clock is None else str(venue_clock),
        "venue_clock_source": type(broker).__name__,
        "local_clock": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "external_receipt": None,
        "limitation": "self-recorded; does not independently establish that the "
                      "selection preceded submission. An external timestamp receipt "
                      "over this digest would; none exists yet.",
    }, cycle=cycle)

    # Recover anything the venue accepted that we never recorded. The failure this
    # guards: we submit, the venue fills, the connection drops before the fill is
    # written. Restarting without this would re-plan from a stale position and buy
    # the same thing twice. Stable client_order_id values make the lookup possible.
    recovered = recover_interrupted(led, broker, version, cycle, targets)
    if recovered:
        msg = f"recovered {len(recovered)} fills the venue held but we had not recorded"
        incidents.append(msg)
        led.append("incident", {"severity": "alert", "problem": msg,
                                "client_order_ids": recovered}, cycle=cycle)

    held = led.positions()

    # Size from OUR ledger, not the venue. The ledger is the system of record, so
    # using the venue equity to size while accounting from the ledger lets the two
    # diverge: a test with a 1,000,000 venue balance against a 100,000 ledger drove
    # ledger cash to -820,374. The venue number is reconciled, not trusted.
    own = led.snapshot(prices)
    equity = float(own.get("equity", led.cash()))
    venue_equity = None
    try:
        venue_equity = float(broker.account().get("equity"))
    except Exception as exc:  # noqa: BLE001
        led.append("incident", {"severity": "warn",
                                "problem": f"could not read the venue account: {exc}"},
                   cycle=cycle)
    if venue_equity is not None and equity > 0:
        drift = abs(venue_equity - equity) / equity
        if drift > PAPER_RULES["balance_tolerance"]:
            # An unexplained balance difference BLOCKS the cycle. Trading through it
            # would mean acting on a book we cannot account for: either the venue
            # holds something we did not record, or we recorded something it never
            # executed, and both are reasons to stop rather than to size around.
            # It becomes "explained" only when an operator appends an `explanation`
            # record covering this cycle, which is a deliberate human act.
            excused = [e for e in led.read("explanation") if e.get("cycle") == cycle]
            msg = (f"venue equity {venue_equity:,.2f} differs from our ledger "
                   f"{equity:,.2f} by {drift:.1%}, over the "
                   f"{PAPER_RULES['balance_tolerance']:.0%} tolerance")
            if not excused:
                msg += "; no explanation record for this cycle, so no orders"
                incidents.append(msg)
                led.append("incident", {"severity": "abort", "problem": msg,
                                        "venue_equity": venue_equity,
                                        "ledger_equity": equity,
                                        "drift": drift}, cycle=cycle)
                log.error("cycle %s blocked for %s: %s", cycle, strategy, msg)
                return CycleResult(strategy, cycle, len(targets), 0, 0, incidents,
                                   led.snapshot(prices), {})
            msg += f"; proceeding on {len(excused)} explanation record(s)"
            incidents.append(msg)
            led.append("incident", {"severity": "alert", "problem": msg,
                                    "explanations": [e.get("reason") for e in excused],
                                    "venue_equity": venue_equity,
                                    "ledger_equity": equity}, cycle=cycle)
    # Fractional support is per-asset at Alpaca, so ask before assuming. A name the
    # venue will not trade is excluded loudly, and a whole-share-only name is rounded
    # with the shortfall reported -- never silently dropped, which is the mistake
    # whole-share execution already made once.
    status: dict[str, Any] = {}
    try:
        status = broker.asset_status(sorted(targets.index))
    except Exception as exc:  # noqa: BLE001
        led.append("incident", {"severity": "warn",
                                "problem": f"could not read asset status: {exc}"},
                   cycle=cycle)
    blocked = sorted(t for t, a in status.items() if not a.tradable)
    whole_only = sorted(t for t, a in status.items() if a.tradable and not a.fractionable)
    intended = targets.copy()
    if blocked:
        lost = float(targets.reindex(blocked).sum())
        # The frozen target weights are preserved. Renormalising over what remains
        # would quietly overweight the executable names and produce a different
        # portfolio than the one specified, so the unexecutable allocation is left
        # in cash and the intended-versus-achieved gap is reported instead. A
        # broker-eligible universe is a legitimate alternative specification, but it
        # needs its own version string and the same treatment for the benchmark.
        msg = (f"{len(blocked)} target names are not tradable at the venue; "
               f"{lost:.1%} of intended weight stays in cash rather than being "
               f"redistributed: {', '.join(blocked[:8])}")
        incidents.append(msg)
        led.append("incident", {"severity": "alert", "problem": msg,
                                "tickers": blocked,
                                "intended_weight_unexecutable": lost,
                                "policy": "preserve frozen weights, hold the "
                                          "difference in cash"}, cycle=cycle)
        targets = targets.drop(index=blocked)
        if not len(targets):
            return CycleResult(strategy, cycle, 0, 0, 0, incidents, {}, {})

    investable = equity * (1.0 - PAPER_RULES["cash_buffer"])
    orders, notes = plan_orders(targets, prices, investable, held, version, cycle,
                                led.submitted_order_ids(), whole_only=set(whole_only))
    incidents += notes

    # Intended allocations come from the ledger; affordability is checked against
    # the venue. Alpaca reserves buying power for open buy orders, so gross cash is
    # the wrong number to compare with.
    buy_notional = sum(o.qty * float(prices.get(o.ticker, 0.0))
                       for o in orders if o.side == "buy")
    if buy_notional > 0:
        try:
            acct = broker.account()
            reserved = sum(float(o.get("notional") or 0.0)
                           for o in broker.open_orders()
                           if str(o.get("side", "")).lower() == "buy")
        except Exception as exc:  # noqa: BLE001
            acct, reserved = {}, 0.0
            led.append("incident", {"severity": "warn",
                                    "problem": f"could not check affordability: {exc}"},
                       cycle=cycle)
        # The venue's buying power is ALREADY net of open buy orders, so `reserved`
        # must not be subtracted from it again; it is kept only for the record. The
        # figure is also margin-inflated -- an Alpaca paper account typically has
        # multiplier 2 -- so affordability is capped at cash to keep an unlevered
        # long-only book from buying on margin. The fallback, used only when the
        # venue reports no buying power at all, is the one place `reserved` applies.
        candidates = [float(acct[k]) for k in
                      ("cash", "non_marginable_buying_power", "buying_power")
                      if acct.get(k) is not None]
        available = (min(candidates) if candidates
                     else float(acct.get("cash", 0.0)) - reserved)
        needed = buy_notional * (1.0 + PAPER_RULES["affordability_margin"])
        if acct and needed > float(available):
            msg = (f"intended buys total {buy_notional:,.2f} but only "
                   f"{float(available):,.2f} is available at the venue "
                   f"({reserved:,.2f} reserved by open orders); no orders submitted")
            incidents.append(msg)
            led.append("incident", {"severity": "abort", "problem": msg,
                                    "buy_notional": buy_notional,
                                    "available": float(available),
                                    "venue_cash": acct.get("cash"),
                                    "venue_buying_power": acct.get("buying_power"),
                                    "venue_multiplier": acct.get("multiplier"),
                                    "reserved_for_open_orders": reserved}, cycle=cycle)
            log.error("cycle %s blocked for %s: %s", cycle, strategy, msg)
            return CycleResult(strategy, cycle, len(targets), 0, 0, incidents,
                               led.snapshot(prices), {})

    for o in orders:
        led.append("order", {"ticker": o.ticker, "side": o.side, "qty": o.qty,
                             "client_order_id": o.client_order_id,
                             "reference_price": float(prices.get(o.ticker, float("nan")))},
                   cycle=cycle)

    fills = broker.submit(orders) if orders else []
    for f in fills:
        led.append("fill", {"ticker": f.ticker, "side": f.side, "qty": f.qty,
                            "price": f.price, "commission": f.commission,
                            "client_order_id": f.client_order_id}, cycle=cycle)
    unfilled = len(orders) - len(fills)
    if unfilled:
        msg = f"{unfilled} of {len(orders)} orders did not fill"
        incidents.append(msg)
        led.append("incident", {"severity": "warn", "problem": msg}, cycle=cycle)

    snap = led.snapshot(prices)
    # Intended versus achieved, so the gap is a reported number rather than a
    # silent difference between the specification and the book.
    achieved_value = {t: float(q) * float(prices.get(t, float("nan")))
                      for t, q in led.positions().items()}
    total = sum(v for v in achieved_value.values() if v == v)
    achieved_w = {t: v / total for t, v in achieved_value.items() if total > 0 and v == v}
    gap = {t: round(float(intended.get(t, 0.0)) - achieved_w.get(t, 0.0), 6)
           for t in sorted(set(intended.index) | set(achieved_w))}
    snap = snap | {
        "intended_names": int(len(intended)),
        "achieved_names": int(len(achieved_w)),
        "intended_weight_held": round(float(sum(
            intended.get(t, 0.0) for t in achieved_w)), 6),
        "largest_weight_gaps": dict(sorted(gap.items(), key=lambda kv: -abs(kv[1]))[:10]),
    }
    led.append("snapshot", snap, cycle=cycle)
    rec = reconcile(led.positions(), broker.positions())
    led.append("reconcile", rec, cycle=cycle)
    if rec["mismatched"]:
        msg = f"{rec['mismatched']} positions disagree with the broker"
        incidents.append(msg)
        led.append("incident", {"severity": "alert", "problem": msg,
                                "detail": rec["detail"]}, cycle=cycle)

    problems = led.verify()
    if problems:
        incidents += [f"ledger integrity: {p}" for p in problems]

    return CycleResult(strategy, cycle, len(targets), len(orders), len(fills),
                       incidents, snap, rec)


def prepare_panel(px: pd.DataFrame, members: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Panel with the paper strategies' columns, plus the latest selection date."""
    panel = build_panel(px, members)
    panel = panel.join(naive_blend(panel))
    asof = month_ends(px).max()
    if asof not in panel.index.get_level_values("date"):
        asof = panel.index.get_level_values("date").max()
    return panel, asof
