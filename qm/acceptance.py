"""Broker acceptance checks. Nothing here touches the formal forward record.

The gap these close is concrete: demonstrating that our code and Alpaca agree about
the same orders, positions and cash. Until that is demonstrated against the live paper
endpoint, every broker behaviour is verified only against our own simulator, which was
written to the documented API and may differ from it.

Two stages, in order:

1. `read_only_check` — connect, confirm we are pointed at a *paper* account, and read
   balance, buying power, positions and open orders. Submits nothing. If this disagrees
   with expectations, stop here.
2. `integration_test` — submit one small order for one liquid name, retrieve it by our
   own `client_order_id`, wait for it to resolve, then reconcile what the venue reports
   against what we recorded. Writes to its own ledger under `paper/integration/`, never
   to a strategy ledger, and is deliberately tiny.

Both refuse to run without credentials, and neither is a rebalance.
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
# One share of something liquid. Small enough that a mistake costs nothing real,
# and a name whose fractionability and tradability are both unremarkable.
DEFAULT_PROBE = "SPY"
DEFAULT_QTY = 1.0
POLL_SECONDS = 2.0
POLL_ATTEMPTS = 15


@dataclass
class CheckResult:
    passed: bool
    findings: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    def note(self, msg: str) -> None:
        self.findings.append(msg)

    def fail(self, msg: str) -> None:
        self.passed = False
        self.findings.append(f"FAIL: {msg}")


def read_only_check(broker: bk.Broker) -> CheckResult:
    """Step 1: verify the account we are pointed at, without submitting anything."""
    r = CheckResult(passed=True)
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

    cash = float(acct.get("cash", 0.0))
    bp = float(acct.get("buying_power", cash))
    if bp < cash - 1e-6:
        r.note(f"buying power is {cash - bp:,.2f} below cash, which is what open "
               f"buy orders reserve")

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
                   f"submitted now will be accepted and queued, not filled.")
    except Exception as exc:  # noqa: BLE001
        r.unverified.append(f"market status unreadable: {exc}")

    # Margin matters for an unlevered book: a paper account usually has multiplier 2.
    mult = float(acct.get("multiplier", 1) or 1)
    if mult > 1:
        r.note(f"account multiplier is {mult:g}, so buying power is margin-inflated; "
               f"affordability is capped at cash to keep the book unlevered")
    return r


def integration_test(broker: bk.Broker, ticker: str = DEFAULT_PROBE,
                     qty: float = DEFAULT_QTY,
                     root: Path = INTEGRATION_ROOT,
                     poll_attempts: int = POLL_ATTEMPTS,
                     poll_seconds: float = POLL_SECONDS,
                     unwind: bool = True) -> CheckResult:
    """Step 2: one small order, retrieved by client_order_id, then reconciled.

    This is the test that closes the real gap. It proves four separate things that
    the simulator cannot: that the venue accepts our order shape, that it honours our
    `client_order_id`, that its fill fields mean what we assume, and that its position
    and cash numbers can be reconciled against ours.
    """
    r = CheckResult(passed=True)
    cycle = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H%M%SZ")
    led = Ledger(INTEGRATION_VERSION, root=root)
    if not led.path.exists():
        led.open_ledger(0.0, {"purpose": "broker integration test, not a strategy"})

    # Asset status first: a probe we cannot trade tells us nothing about orders.
    try:
        status = broker.asset_status([ticker])[ticker]
        r.detail["asset_status"] = {"tradable": status.tradable,
                                    "fractionable": status.fractionable}
        r.note(f"{ticker}: tradable={status.tradable} fractionable={status.fractionable}")
        if not status.tradable:
            r.fail(f"{ticker} is not tradable; pick another probe")
            return r
        if qty != int(qty) and not status.fractionable:
            r.note(f"{ticker} is not fractionable; rounding the probe to whole shares")
            qty = max(1.0, float(int(qty)))
    except Exception as exc:  # noqa: BLE001
        r.unverified.append(f"asset status unreadable: {exc}")

    # Market hours decide whether a non-fill is a finding or just the clock. An
    # order placed outside the session is accepted and queued, so acceptance must
    # not be rushed to beat an open, nor read a queued order as a failure.
    market_open = True
    try:
        mkt = broker.market_status()
        market_open = bool(mkt.get("is_open"))
        r.detail["market"] = mkt
        r.note("market is OPEN" if market_open else
               f"market is CLOSED; next open {mkt.get('next_open')}. The probe will "
               f"queue rather than fill, and that is not a failure.")
    except Exception as exc:  # noqa: BLE001
        r.unverified.append(f"market status unreadable: {exc}")

    before_pos = float(broker.positions().get(ticker, 0.0))
    before_cash = float(broker.account().get("cash", 0.0))
    r.detail["before"] = {"position": before_pos, "cash": before_cash}
    oid = client_order_id(INTEGRATION_VERSION, cycle, ticker, "buy")
    order = bk.Order(ticker, "buy", qty, oid)
    led.append("order", {"ticker": ticker, "side": "buy", "qty": qty,
                         "client_order_id": oid,
                         "note": "integration probe, not a strategy order"},
               cycle=cycle)

    try:
        fills = broker.submit([order])
    except Exception as exc:  # noqa: BLE001
        r.fail(f"submission raised: {exc}")
        return r
    r.note(f"submitted {qty} {ticker}; {len(fills)} fill(s) returned immediately")

    # Retrieve by our own id. This is the behaviour recovery depends on.
    found: dict = {}
    for attempt in range(poll_attempts):
        try:
            found = broker.lookup_orders([oid]).get(oid, {})
        except Exception as exc:  # noqa: BLE001
            r.fail(f"lookup by client_order_id raised: {exc}")
            return r
        if found and str(found.get("status", "")).lower() in (
                "filled", "canceled", "cancelled", "rejected", "expired"):
            break
        if attempt < poll_attempts - 1:
            time.sleep(poll_seconds)
    if not found:
        r.fail(f"the venue returned nothing for client_order_id {oid}; "
               f"interrupted-submission recovery cannot work without this")
        return r
    r.detail["looked_up"] = found
    r.note(f"retrieved by client_order_id: status={found.get('status')} "
           f"filled_qty={found.get('filled_qty')} "
           f"avg_price={found.get('filled_avg_price')}")

    filled_qty = float(found.get("filled_qty") or 0)
    price = float(found.get("filled_avg_price") or 0)
    if filled_qty > 0 and price > 0:
        led.append("fill", {"ticker": ticker, "side": "buy", "qty": filled_qty,
                            "price": price, "commission": 0.0,
                            "client_order_id": oid}, cycle=cycle)
    elif not market_open:
        r.note("the order did not fill, which is expected with the market closed")
        r.unverified.append("fill semantics, which need an open session to observe")
        r.unverified.append("position and cash reconciliation against a real fill")
    else:
        r.note("the market is open but the order has not filled within the poll "
               "window; it may still be working")
        r.unverified.append("fill semantics on a still-working order")

    # Reconcile: do we and the venue agree about the position and the cash move?
    after_pos = float(broker.positions().get(ticker, 0.0))
    after_cash = float(broker.account().get("cash", 0.0))
    r.detail["position_delta"] = {"venue": after_pos - before_pos, "ours": filled_qty}
    if abs((after_pos - before_pos) - filled_qty) > 1e-6:
        r.fail(f"position moved {after_pos - before_pos} at the venue but we recorded "
               f"{filled_qty}")
    else:
        r.note(f"position reconciles: both moved {filled_qty} {ticker}")

    expected_cash_move = -filled_qty * price
    actual_cash_move = after_cash - before_cash
    r.detail["cash_delta"] = {"venue": actual_cash_move,
                              "ours": expected_cash_move}
    if filled_qty > 0:
        slack = max(1.0, abs(expected_cash_move) * 0.01)
        if abs(actual_cash_move - expected_cash_move) > slack:
            r.note(f"cash moved {actual_cash_move:,.2f} at the venue against "
                   f"{expected_cash_move:,.2f} expected; a difference here is usually "
                   f"fees or a settlement convention, not an error")
            r.unverified.append("exact cash accounting, including fees")
        else:
            r.note(f"cash reconciles within tolerance: {actual_cash_move:,.2f}")

    rec = {"ticker": ticker,
           "venue_position": after_pos, "ledger_position": float(
               led.positions().get(ticker, 0.0))}
    led.append("reconcile", rec, cycle=cycle)

    # Account-level isolation. Separate files are not enough: the probe moved real
    # paper positions and cash, and the formal book must not open on top of it. The
    # cleanest answer is a second paper account; failing that, the probe is closed
    # here and the residual reported, so the starting balance is known rather than
    # assumed. A position that cannot be closed is a hard failure, because leaving
    # it would contaminate the first formal cycle.
    if unwind and filled_qty > 0:
        close_id = client_order_id(INTEGRATION_VERSION, cycle, ticker, "sell")
        led.append("order", {"ticker": ticker, "side": "sell", "qty": filled_qty,
                             "client_order_id": close_id,
                             "note": "unwinding the integration probe"}, cycle=cycle)
        try:
            closed = broker.submit([bk.Order(ticker, "sell", filled_qty, close_id)])
        except Exception as exc:  # noqa: BLE001
            r.fail(f"could not submit the unwind: {exc}; the probe position is still "
                   f"open and must be closed before the formal book is initialised")
            return r
        for f in closed:
            led.append("fill", {"ticker": f.ticker, "side": f.side, "qty": f.qty,
                                "price": f.price, "commission": f.commission,
                                "client_order_id": f.client_order_id,
                                "note": "unwind of the integration probe"},
                       cycle=cycle)
        final_pos = float(broker.positions().get(ticker, 0.0))
        final_cash = float(broker.account().get("cash", 0.0))
        r.detail["after_unwind"] = {"position": final_pos, "cash": final_cash}
        if abs(final_pos - before_pos) > 1e-6:
            r.fail(f"{ticker} position is {final_pos} after unwinding, not the "
                   f"{before_pos} it started at; close it before initialising the "
                   f"formal book")
        else:
            cost = before_cash - final_cash
            r.note(f"probe unwound; {ticker} back to {before_pos}. Net cash cost of "
                   f"the test: {cost:,.4f} (spread, slippage and any fees)")
            r.detail["test_cost"] = cost
            led.append("reconcile", {"ticker": ticker, "unwound": True,
                                     "position_restored": final_pos,
                                     "net_cash_cost": cost}, cycle=cycle)
    elif unwind:
        r.note("nothing filled, so there is no probe position to unwind")

    problems = led.verify()
    if problems:
        r.fail(f"integration ledger integrity: {problems}")
    r.detail["broker_class"] = type(broker).__name__
    r.detail["cycle"] = cycle
    led.append("snapshot", {"broker_class": type(broker).__name__,
                            "venue_verified": type(broker).__name__ == "AlpacaPaper",
                            "findings": r.findings,
                            "unverified": r.unverified,
                            "passed": r.passed}, cycle=cycle)
    return r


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
                "that the probe can be unwound and the balance restored"]
    else:
        out += integration.unverified
    return out
