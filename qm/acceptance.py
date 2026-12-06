"""Broker acceptance checks. Nothing here touches the formal forward record.

The gap these close is concrete: demonstrating that our code and Alpaca agree about
the same orders, positions and cash. Until that is demonstrated against the live paper
endpoint, every broker behaviour is verified only against our own simulator, which was
written to the documented API and may differ from it.

Three outcomes, not two. `pass` and `fail` are the obvious ones; **`incomplete`** is
the important addition. A probe submitted while the market is closed is accepted and
queued rather than filled, which demonstrates nothing about fills, positions or cash.
Calling that a pass would retire the risk on paper without retiring it in fact, so it
is reported as incomplete and the run has to be repeated during a regular session.

A run counts as **passed only when every one of these holds**:

1. the probe is retrievable by our own `client_order_id`;
2. the buy filled, with a quantity and price the venue confirms;
3. the unwind filled too;
4. the ending position equals the starting position;
5. the cash change is explained by the fills and any fees;
6. no probe order is left open at the venue.

Fractional execution is a **separate** check. A one-share probe exercises whole-share
execution only, and Alpaca marks fractional eligibility per asset, so the strategy's
own path -- fractional quantities -- is not proven by it. `acceptance_suite` runs both
and records them independently.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import broker as bk
from .ledger import Ledger, client_order_id

log = logging.getLogger(__name__)

INTEGRATION_ROOT = Path("paper") / "integration"
INTEGRATION_VERSION = "integration-test"
DEFAULT_PROBE = "SPY"
DEFAULT_QTY = 1.0
# A fractional probe small enough to be trivial but not so small the venue rejects it.
DEFAULT_FRACTIONAL_QTY = 0.01
POLL_SECONDS = 2.0
POLL_ATTEMPTS = 15
# Cash should reconcile to the fills; anything beyond this needs explaining.
CASH_TOLERANCE = 0.01
# The same tolerance applied to the account balance between runs.
BALANCE_TOLERANCE = 0.01
# Alpaca statuses that mean the order is done, one way or another.
TERMINAL = {"filled", "canceled", "cancelled", "rejected", "expired", "done_for_day"}
# pending_cancel is NOT terminal: the venue may still fill it.
IN_FLIGHT = {"pending_cancel", "pending_new", "accepted", "new", "partially_filled",
             "pending_replace"}


@dataclass
class CheckResult:
    status: str = "pass"          # "pass" | "incomplete" | "fail"
    findings: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def note(self, msg: str) -> None:
        self.findings.append(msg)

    def fail(self, msg: str) -> None:
        self.status = "fail"
        self.findings.append(f"FAIL: {msg}")

    def incomplete(self, msg: str) -> None:
        """Nothing is wrong, but nothing was proven either."""
        if self.status != "fail":
            self.status = "incomplete"
        self.findings.append(f"INCOMPLETE: {msg}")


def read_only_check(broker: bk.Broker) -> CheckResult:
    """Step 1: verify the account we are pointed at, without submitting anything."""
    r = CheckResult()
    try:
        acct = broker.account()
    except Exception as exc:  # noqa: BLE001
        r.fail(f"could not read the account: {exc}")
        return r
    r.detail["account"] = acct

    status = str(acct.get("status", "unknown"))
    r.note(f"account status: {status}")
    if acct.get("trading_blocked") or acct.get("account_blocked"):
        r.fail("the venue reports trading or the account as blocked")
    if status not in ("ACTIVE", "unknown"):
        r.note(f"account status is {status}, not ACTIVE; check before trading")

    for key in ("equity", "cash", "buying_power"):
        if key in acct:
            r.note(f"{key}: {float(acct[key]):,.2f}")
        else:
            r.unverified.append(f"the venue did not report {key}")

    try:
        pos = broker.positions()
        r.detail["positions"] = pos.to_dict()
        r.note(f"positions: {len(pos)}"
               + (f" ({', '.join(list(pos.index)[:6])}...)" if len(pos) else ""))
    except Exception as exc:  # noqa: BLE001
        r.fail(f"could not read positions: {exc}")

    try:
        open_orders = broker.open_orders()
        r.detail["open_orders"] = open_orders
        r.note(f"open orders: {len(open_orders)}")
        for o in open_orders[:5]:
            r.note(f"  {o.get('side')} {o.get('qty')} {o.get('ticker')} "
                   f"[{o.get('status')}]")
    except Exception as exc:  # noqa: BLE001
        r.fail(f"could not read open orders: {exc}")

    try:
        clock = broker.clock()
        r.detail["venue_clock"] = str(clock)
        r.note(f"venue clock: {clock}")
    except Exception as exc:  # noqa: BLE001
        r.unverified.append(f"venue clock unreadable: {exc}")

    try:
        mkt = broker.market_status()
        r.detail["market"] = mkt
        if mkt.get("is_open"):
            r.note(f"market is OPEN (next close {mkt.get('next_close')})")
        else:
            r.note(f"market is CLOSED; next open {mkt.get('next_open')}. An order "
                   f"submitted now will be accepted and queued, not filled, so "
                   f"acceptance cannot be completed until the session opens.")
    except Exception as exc:  # noqa: BLE001
        r.unverified.append(f"market status unreadable: {exc}")

    mult = float(acct.get("multiplier", 1) or 1)
    if mult > 1:
        r.note(f"account multiplier is {mult:g}, so buying power is margin-inflated; "
               f"affordability is capped at cash to keep the book unlevered")
    return r


def _resolve(broker: bk.Broker, oid: str, r: CheckResult,
             attempts: int, seconds: float) -> dict:
    """Poll the venue for one order until it is terminal, by our own id.

    This is also the timeout path. Nothing is ever resubmitted: if a request fails or
    times out, the original order is looked up first, because a resubmission under a
    new id could double the position. `pending_cancel` is deliberately treated as
    still in flight -- the venue may yet fill it -- so a cancel in progress never
    reads as a finished order.
    """
    found: dict = {}
    for attempt in range(attempts):
        try:
            found = broker.lookup_orders([oid]).get(oid, {})
        except Exception as exc:  # noqa: BLE001
            r.note(f"lookup attempt {attempt + 1} failed ({exc}); retrying the "
                   f"lookup, never the order")
            if attempt < attempts - 1:
                time.sleep(seconds)
            continue
        status = str(found.get("status", "")).lower()
        if found and status in TERMINAL:
            return found
        if found and status in IN_FLIGHT:
            r.detail.setdefault("in_flight_seen", []).append(status)
        if attempt < attempts - 1:
            time.sleep(seconds)
    return found


def recorded_fills(led: Ledger) -> dict[str, float]:
    """Filled quantity per client_order_id, as our ledger has it."""
    out: dict[str, float] = {}
    for f in led.read("fill"):
        oid = f.get("client_order_id")
        if oid:
            out[oid] = out.get(oid, 0.0) + float(f["qty"])
    return out


def unresolved_probe_orders(led: Ledger) -> list[dict]:
    """Probe orders whose recorded fills fall short of the quantity ordered.

    Short does not yet mean unresolved: an order the venue cancelled after a
    partial fill is short forever, and is perfectly settled. Only the venue can
    say which, so this returns candidates to ask about, not conclusions.
    """
    filled = recorded_fills(led)
    return [o for o in led.read("order")
            if o.get("client_order_id")
            and filled.get(o["client_order_id"], 0.0) + 1e-9 < float(o["qty"])]


def reconcile_on_restart(led: Ledger, broker: bk.Broker, r: CheckResult,
                         poll_attempts: int, poll_seconds: float) -> bool:
    """Settle the books against the venue after a restart. READ-ONLY.

    This never submits an order. Not a buy, not an unwind, nothing. A restart is
    exactly the moment when our picture of the account is least reliable, and
    trading to "correct" it unattended can turn a recoverable gap into a real
    position. So it looks the original orders up by their own client_order_id,
    compares fills, cash and positions against the ledger, and stops if anything
    is unresolved, leaving the decision to a human.

    Returns True when the caller must stop.
    """
    stop = False
    ours = recorded_fills(led)

    for order in unresolved_probe_orders(led):
        oid = order["client_order_id"]
        ticker, side = order["ticker"], order["side"]
        mine = ours.get(oid, 0.0)
        found = _resolve(broker, oid, r, poll_attempts, poll_seconds)

        if not found:
            r.fail(f"cannot determine what happened to {side} {order['qty']:g} "
                   f"{ticker} (order {oid}): the venue returned nothing. Resolve it "
                   f"by hand. Nothing was submitted.")
            stop = True
            continue

        status = str(found.get("status", "")).lower()
        venue_filled = float(found.get("filled_qty") or 0)
        price = float(found.get("filled_avg_price") or 0)

        if status in IN_FLIGHT:
            r.incomplete(f"{side} {order['qty']:g} {ticker} is still {status} at the "
                         f"venue. Nothing submitted; rerun once it settles.")
            stop = True
        elif venue_filled > mine + 1e-9:
            # The venue filled more than we recorded: our ledger was behind, almost
            # always because the process died between submission and the fill. The
            # ledger is corrected so it tells the truth, and then we stop, because
            # the account now holds something this probe did not account for.
            led.append("fill", {
                "ticker": ticker, "side": side, "qty": venue_filled - mine,
                "price": price, "commission": 0.0, "client_order_id": oid,
                "note": "recorded on restart from the venue; read-only reconcile, "
                        "no order was submitted"}, cycle=order.get("cycle"))
            r.incomplete(
                f"the ledger was missing {venue_filled - mine:g} {ticker} of {side} "
                f"from order {oid}; recorded it from the venue. The position is NOT "
                f"unwound here: close it by hand, then rerun.")
            stop = True
        else:
            r.note(f"order {oid}: {status} at the venue, filled {venue_filled:g}, "
                   f"which matches the ledger; settled")

    # Positions must agree. A difference means one of the two records is wrong,
    # and acting on either before knowing which is how a position gets doubled.
    try:
        venue_pos = broker.positions()
    except Exception as exc:  # noqa: BLE001
        r.fail(f"could not read positions to reconcile against: {exc}")
        return True
    ledger_pos = led.positions()
    names = set(venue_pos.index) | set(ledger_pos.index)
    diffs = {n: (float(ledger_pos.get(n, 0.0)), float(venue_pos.get(n, 0.0)))
             for n in names
             if abs(float(ledger_pos.get(n, 0.0))
                    - float(venue_pos.get(n, 0.0))) > 1e-9}
    if diffs:
        r.detail["position_mismatch"] = diffs
        r.fail(f"ledger and venue disagree on {len(diffs)} position(s): "
               f"{ {k: f'ledger {a:g} vs venue {b:g}' for k, (a, b) in diffs.items()} }. "
               f"Nothing submitted.")
        stop = True

    # The probe must start from a flat book. Anything held is a leftover that a
    # human has to close, since this function will not trade.
    held = {k: float(v) for k, v in ledger_pos.items() if abs(float(v)) > 1e-9}
    if held:
        r.detail["held_on_restart"] = held
        r.incomplete(f"the probe book is not flat: {held}. Close these by hand "
                     f"before running the probe again; restart recovery is "
                     f"read-only and will not trade.")
        stop = True

    # Cash is reported rather than enforced: the integration ledger opens at zero,
    # so only the movement is comparable, not the level.
    try:
        r.detail["cash_on_restart"] = {
            "venue": float(broker.account().get("cash", float("nan"))),
            "ledger_net_from_fills": float(led.cash()),
        }
    except Exception as exc:  # noqa: BLE001
        r.unverified.append(f"venue cash unreadable during reconcile: {exc}")

    return stop


def last_confirmed_balance(led: Ledger) -> dict | None:
    """The most recent venue cash balance this probe recorded and trusted."""
    confirmed = [s for s in led.read("snapshot") if "confirmed_balance" in s]
    return confirmed[-1] if confirmed else None


def cash_flow_since(led: Ledger, after_seq: int) -> float:
    """Net cash the ledger says moved after `after_seq`, from fills and fees.

    Signed from the account's point of view: a buy is money out, a sell money in,
    and commission is always a cost.
    """
    total = 0.0
    for f in led.read("fill"):
        if int(f.get("seq", 0)) <= after_seq:
            continue
        sign = -1.0 if f["side"] == "buy" else 1.0
        total += sign * float(f["qty"]) * float(f["price"])
        total -= float(f.get("commission", 0.0) or 0.0)
    return total


def record_confirmed_balance(led: Ledger, broker: bk.Broker, cycle: str,
                             label: str = "", reconciled: float | None = None,
                             r: CheckResult | None = None) -> bool:
    """Pin the closing cash that actually reconciled. Returns False to stop.

    `reconciled` is the closing figure the probe's own arithmetic arrived at:
    verified opening plus the fills and fees observed. Pinning a fresh read
    instead would launder any movement between the final reconciliation and this
    moment straight into the baseline, where the next run would accept it as
    given. So the venue is asked once more and must still agree; if it does not,
    nothing is pinned and the probe fails.
    """
    try:
        cash = float(broker.account().get("cash"))
    except Exception as exc:  # noqa: BLE001
        log.warning("could not record a confirmed balance: %s", exc)
        if r is not None:
            r.fail(f"could not read the closing balance to pin: {exc}")
        return False

    if reconciled is not None and abs(cash - reconciled) > BALANCE_TOLERANCE:
        if r is not None:
            r.detail["closing_balance_drift"] = {
                "reconciled": reconciled, "venue": cash,
                "drift": cash - reconciled}
            r.fail(f"cash moved after the probe reconciled: the run accounted for "
                   f"{reconciled:,.2f} but the venue now reports {cash:,.2f}, a "
                   f"difference of {cash - reconciled:,.2f}. No baseline was "
                   f"saved; the next run must not start from an unexplained "
                   f"number.")
        return False
    cash = reconciled if reconciled is not None else cash
    # Tagged with the probe it belongs to, so a reader of the ledger can tell
    # which run pinned the baseline rather than meeting an unlabelled snapshot.
    led.append("snapshot", {"confirmed_balance": cash, "probe": label,
                            "note": "closing cash that reconciled, pinned as the "
                                    "baseline for the next run"}, cycle=cycle)
    return True


def preflight_account(led: Ledger, broker: bk.Broker, r: CheckResult,
                      cycle: str, label: str = "") -> bool:
    """Account must be quiet and explained before a new probe. Returns True to stop.

    Two conditions, both checked against the venue and both hard:

    * **No open orders at all.** Not just ours. Anything working on the dedicated
      paper account can fill during the probe and move the position and cash
      underneath it, which would make every reconciliation that follows wrong
      without being obviously wrong.
    * **Cash explained.** The venue balance must equal the last balance this probe
      confirmed, plus the fills and fees recorded since. A difference means money
      moved for a reason the ledger cannot account for, and the probe would be
      measuring against a baseline it does not understand.

    Nothing is submitted when either fails, and a check that cannot be performed
    counts as a failure: not knowing is not the same as being clear.
    """
    try:
        open_orders = broker.open_orders()
    except Exception as exc:  # noqa: BLE001
        r.fail(f"could not confirm the account has no open orders: {exc}. "
               f"Nothing was submitted.")
        return True
    if open_orders:
        r.detail["pre_existing_open_orders"] = open_orders
        shown = [(o.get("side"), o.get("qty"), o.get("ticker"), o.get("status"))
                 for o in open_orders[:5]]
        r.fail(f"{len(open_orders)} order(s) already open on the paper account: "
               f"{shown}. They could fill during the probe and move the book "
               f"underneath it. Clear them first; nothing was submitted.")
        return True
    r.note("no orders are open on the account")

    try:
        venue_cash = float(broker.account().get("cash"))
    except Exception as exc:  # noqa: BLE001
        r.fail(f"could not read the account balance to reconcile: {exc}. "
               f"Nothing was submitted.")
        return True

    baseline = last_confirmed_balance(led)
    if baseline is None:
        # Nothing to compare against yet. Pin this balance so the next run has a
        # baseline, and say so rather than implying a check happened.
        led.append("snapshot", {"confirmed_balance": venue_cash, "probe": label,
                                "note": "first run; no prior balance to reconcile "
                                        "against, so this one becomes the baseline"},
                   cycle=cycle)
        r.note(f"no prior confirmed balance; pinning {venue_cash:,.2f} as the "
               f"baseline for the next run")
        r.detail["verified_opening_cash"] = venue_cash
        return False

    expected = float(baseline["confirmed_balance"]) + cash_flow_since(
        led, int(baseline.get("seq", 0)))
    drift = venue_cash - expected
    r.detail["balance_check"] = {
        "last_confirmed": float(baseline["confirmed_balance"]),
        "fills_and_fees_since": expected - float(baseline["confirmed_balance"]),
        "expected": expected, "venue": venue_cash, "drift": drift,
    }
    if abs(drift) > BALANCE_TOLERANCE:
        r.fail(f"account cash is {venue_cash:,.2f} but the ledger explains only "
               f"{expected:,.2f} (last confirmed {float(baseline['confirmed_balance']):,.2f} "
               f"plus {expected - float(baseline['confirmed_balance']):,.2f} of fills "
               f"and fees); {drift:,.2f} is unexplained. Nothing was submitted.")
        return True
    r.note(f"cash reconciles: {venue_cash:,.2f} against {expected:,.2f} expected, "
           f"drift {drift:,.4f}")
    r.detail["verified_opening_cash"] = venue_cash
    return False


def integration_test(broker: bk.Broker, ticker: str = DEFAULT_PROBE,
                     qty: float = DEFAULT_QTY,
                     root: Path = INTEGRATION_ROOT,
                     poll_attempts: int = POLL_ATTEMPTS,
                     poll_seconds: float = POLL_SECONDS,
                     unwind: bool = True,
                     label: str = "whole-share") -> CheckResult:
    """Step 2: one small order, retrieved by id, filled, reconciled, then unwound."""
    r = CheckResult()
    cycle = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H%M%SZ}-{label}"
    led = Ledger(INTEGRATION_VERSION, root=root)
    if not led.path.exists():
        led.open_ledger(0.0, {"purpose": "broker integration test, not a strategy"})
    r.detail["label"] = label
    r.detail["cycle"] = cycle

    # Settle the books against the venue FIRST, read-only. Each run mints a cycle
    # id from the clock, so a restart would otherwise create a new
    # client_order_id and submit a second buy against a position the venue has
    # already filled.
    if reconcile_on_restart(led, broker, r, poll_attempts, poll_seconds):
        _record_snapshot(led, r, broker, cycle)
        return r

    try:
        status = broker.asset_status([ticker])[ticker]
        r.detail["asset_status"] = {"tradable": status.tradable,
                                    "fractionable": status.fractionable}
        r.note(f"{ticker}: tradable={status.tradable} fractionable={status.fractionable}")
        if not status.tradable:
            r.fail(f"{ticker} is not tradable; pick another probe")
            return r
        if qty != int(qty) and not status.fractionable:
            r.fail(f"{ticker} is not fractionable, so a {qty:g} share probe cannot "
                   f"test the path the strategy uses; pick a fractionable name")
            return r
    except Exception as exc:  # noqa: BLE001
        r.unverified.append(f"asset status unreadable: {exc}")

    # The session must be CONFIRMED open before anything is submitted. Defaulting
    # to open when the clock cannot be read is the dangerous way round: an order
    # sent into a closed market is accepted and queued, then fills unattended at
    # the next open, at a price nothing here ever saw. So an unreadable clock is
    # treated exactly like a closed one, and no order is created at all.
    market_open = False
    try:
        mkt = broker.market_status()
        market_open = bool(mkt.get("is_open"))
        r.detail["market"] = mkt
        r.note("market is OPEN" if market_open else
               f"market is CLOSED; next open {mkt.get('next_open')}")
    except Exception as exc:  # noqa: BLE001
        r.detail["market"] = {"is_open": None, "error": str(exc)}
        r.note(f"market status unreadable ({exc}); treating as closed")
        r.unverified.append("market status, which could not be read")

    if not market_open:
        r.incomplete(
            "the session is not confirmed open, so NO order was submitted. A queued "
            "order would fill unattended at the next open. Rerun during a regular "
            "session.")
        r.unverified += ["fill semantics against a real fill",
                         "position and cash reconciliation against the venue",
                         "that the probe can be unwound and the balance restored"]
        _record_snapshot(led, r, broker, cycle)
        return r

    # The account must be quiet and explained before anything is submitted.
    if preflight_account(led, broker, r, cycle, label):
        _record_snapshot(led, r, broker, cycle)
        return r

    before_pos = float(broker.positions().get(ticker, 0.0))
    # The opening cash is the figure preflight VERIFIED, not a fresh read. Reading
    # again would silently absorb anything that moved in between: an adjustment
    # landing right after the check would already be baked into the new number, so
    # the closing reconciliation would balance and the movement would vanish.
    before_cash = float(r.detail.get("verified_opening_cash",
                                     broker.account().get("cash", 0.0)))
    r.detail["before"] = {"position": before_pos, "cash": before_cash,
                          "cash_source": "verified by preflight"}
    r.note(f"before: {before_pos:g} {ticker}, cash {before_cash:,.2f} "
           f"(carried from the opening check)")

    oid = client_order_id(INTEGRATION_VERSION, cycle, ticker, "buy")
    led.append("order", {"ticker": ticker, "side": "buy", "qty": qty,
                         "client_order_id": oid, "probe": label,
                         "note": "integration probe, not a strategy order"},
               cycle=cycle)
    try:
        broker.submit([bk.Order(ticker, "buy", qty, oid)])
    except Exception as exc:  # noqa: BLE001
        r.note(f"submission raised ({exc}); looking the order up before concluding, "
               f"since the venue may have accepted it")
        if not _resolve(broker, oid, r, 2, poll_seconds):
            r.fail(f"submission raised and no order exists at the venue: {exc}")
            return r

    # Criterion 1: retrievable by our own id.
    found = _resolve(broker, oid, r, poll_attempts, poll_seconds)
    if not found:
        r.fail(f"the venue returned nothing for client_order_id {oid}; "
               f"interrupted-submission recovery cannot work without this")
        return r
    r.detail["looked_up"] = found
    r.note(f"retrieved by client_order_id: status={found.get('status')} "
           f"filled_qty={found.get('filled_qty')} "
           f"avg_price={found.get('filled_avg_price')}")

    # Criterion 2: the buy actually filled.
    filled_qty = float(found.get("filled_qty") or 0)
    price = float(found.get("filled_avg_price") or 0)
    if filled_qty > 0 and price > 0:
        led.append("fill", {"ticker": ticker, "side": "buy", "qty": filled_qty,
                            "price": price, "commission": 0.0,
                            "client_order_id": oid, "probe": label}, cycle=cycle)
        r.note(f"buy filled: {filled_qty:g} at {price:,.4f}")
        if filled_qty + 1e-9 < qty:
            # Only part of the probe filled. The account is still unwound below,
            # using the CONFIRMED quantity rather than the requested one, but the
            # probe did not do what it set out to do and must not read as a pass
            # or let the next probe start on the strength of it.
            r.incomplete(
                f"only {filled_qty:g} of the requested {qty:g} {ticker} filled "
                f"(order {found.get('status')}); unwinding the confirmed "
                f"{filled_qty:g} only")
    else:
        why = ("the market is closed, so the probe is queued rather than filled"
               if not market_open else
               f"the order is {found.get('status')} and has not filled within "
               f"{poll_attempts} polls")
        r.incomplete(f"no fill to reconcile: {why}. Rerun during a regular session.")
        r.unverified += ["fill semantics against a real fill",
                         "position and cash reconciliation against the venue",
                         "that the probe can be unwound and the balance restored"]
        _record_snapshot(led, r, broker, cycle)
        return r

    # Criterion 3: the unwind fills too.
    if unwind:
        close_id = client_order_id(INTEGRATION_VERSION, cycle, ticker, "sell")
        led.append("order", {"ticker": ticker, "side": "sell", "qty": filled_qty,
                             "client_order_id": close_id, "probe": label,
                             "note": "unwinding the integration probe"}, cycle=cycle)
        try:
            broker.submit([bk.Order(ticker, "sell", filled_qty, close_id)])
        except Exception as exc:  # noqa: BLE001
            r.note(f"unwind submission raised ({exc}); looking it up before retrying")
        closed = _resolve(broker, close_id, r, poll_attempts, poll_seconds)
        close_qty = float(closed.get("filled_qty") or 0)
        close_price = float(closed.get("filled_avg_price") or 0)
        if close_qty > 0 and close_price > 0:
            led.append("fill", {"ticker": ticker, "side": "sell", "qty": close_qty,
                                "price": close_price, "commission": 0.0,
                                "client_order_id": close_id, "probe": label,
                                "note": "unwind of the integration probe"},
                       cycle=cycle)
            r.note(f"unwind filled: {close_qty:g} at {close_price:,.4f}")
        else:
            r.fail(f"the unwind did not fill (status {closed.get('status')}); the "
                   f"probe position is still open and must be closed before the "
                   f"formal book is initialised")
            _record_snapshot(led, r, broker, cycle)
            return r

    # Criterion 4: the position is back where it started.
    final_pos = float(broker.positions().get(ticker, 0.0))
    final_cash = float(broker.account().get("cash", 0.0))
    r.detail["after"] = {"position": final_pos, "cash": final_cash}
    r.note(f"after: {final_pos:g} {ticker}, cash {final_cash:,.2f}")
    if abs(final_pos - before_pos) > 1e-9:
        r.fail(f"{ticker} is {final_pos:g} after the test, not the {before_pos:g} it "
               f"started at; close it before initialising the formal book")
    else:
        r.note(f"position restored: {ticker} back to {before_pos:g}")

    # Criterion 5: the cash change is explained by the fills.
    expected = filled_qty * price - (close_qty * close_price if unwind else 0.0)
    observed = before_cash - final_cash
    residual = observed - expected
    r.detail["cash"] = {"expected_from_fills": expected, "observed": observed,
                        "unexplained_residual": residual}
    if abs(residual) <= CASH_TOLERANCE:
        r.note(f"cash explained: {observed:,.4f} spent against {expected:,.4f} "
               f"from the fills; residual {residual:,.4f} within tolerance")
    else:
        r.fail(f"cash moved {observed:,.4f} but the fills account for only "
               f"{expected:,.4f}; {residual:,.4f} is unexplained. Identify the fee "
               f"or accounting difference before trading the strategy.")

    # Criterion 6: nothing of ours is left open.
    try:
        ours = {oid} | ({close_id} if unwind else set())
        still_open = [o for o in broker.open_orders()
                      if o.get("client_order_id") in ours]
        r.detail["probe_orders_still_open"] = still_open
        if still_open:
            r.fail(f"{len(still_open)} probe order(s) are still open at the venue: "
                   f"{[o.get('status') for o in still_open]}")
        else:
            r.note("no probe orders remain open")
    except Exception as exc:  # noqa: BLE001
        # Not knowing is not the same as knowing there are none. A probe order
        # left working would fill later, unattended, against a book this test
        # has already declared flat.
        r.fail(f"could not confirm whether probe orders remain open: {exc}. "
               f"Check the venue by hand before running anything else.")

    led.append("reconcile", {"ticker": ticker, "probe": label,
                             "position_before": before_pos,
                             "position_after": final_pos,
                             "cash_expected": expected, "cash_observed": observed,
                             "unexplained_residual": residual}, cycle=cycle)
    if r.status == "pass":
        # final_cash was read during criterion 5 and already reconciled against
        # the carried opening, so it is the figure to pin.
        record_confirmed_balance(led, broker, cycle, label,
                                 reconciled=final_cash, r=r)
    _record_snapshot(led, r, broker, cycle)
    return r


def _record_snapshot(led: Ledger, r: CheckResult, broker: bk.Broker,
                     cycle: str) -> None:
    problems = led.verify()
    if problems:
        r.fail(f"integration ledger integrity: {problems}")
    r.detail["broker_class"] = type(broker).__name__
    led.append("snapshot", {"broker_class": type(broker).__name__,
                            "venue_verified": type(broker).__name__ == "AlpacaPaper",
                            "probe": r.detail.get("label"),
                            "status": r.status,
                            "findings": r.findings,
                            "unverified": r.unverified,
                            "passed": r.status == "pass"}, cycle=cycle)


def acceptance_suite(broker: bk.Broker, whole_ticker: str = DEFAULT_PROBE,
                     fractional_ticker: str = DEFAULT_PROBE,
                     fractional_qty: float = DEFAULT_FRACTIONAL_QTY,
                     root: Path = INTEGRATION_ROOT,
                     **kw) -> dict[str, CheckResult]:
    """Both probes, recorded separately.

    A one-share order exercises whole-share execution. The strategy submits
    fractional quantities, and Alpaca marks fractional eligibility per asset, so the
    benchmark is not ready until a fractional order has gone through the same path.
    Neither result is allowed to stand in for the other.
    """
    out = {"whole-share": integration_test(broker, whole_ticker, 1.0, root=root,
                                           label="whole-share", **kw)}
    if out["whole-share"].status != "pass":
        # Incomplete is not a pass. A whole-share probe that never filled, or
        # filled only partly, has not established that the path works, so the
        # fractional probe would be testing on an unverified foundation.
        log.error("skipping the fractional probe: the whole-share probe was %s",
                  out["whole-share"].status)
        return out
    out["fractional"] = integration_test(broker, fractional_ticker, fractional_qty,
                                         root=root, label="fractional", **kw)
    return out


def unverified_after(read: CheckResult | None,
                     integration: CheckResult | None) -> list[str]:
    """What remains unverified against the live venue, for the report to carry."""
    out: list[str] = []
    if read is None:
        out.append("read-only connection: account, balance, positions, open orders")
    else:
        out += read.unverified
    if integration is None:
        out += ["order submission against the live venue",
                "retrieval by client_order_id",
                "fill field semantics",
                "position and cash reconciliation against the venue",
                "that the probe can be unwound and the balance restored",
                "fractional execution, which the strategy depends on"]
    else:
        out += integration.unverified
    return out
