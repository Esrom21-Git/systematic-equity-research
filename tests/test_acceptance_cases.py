"""Failure modes of the Alpaca acceptance probe, against a simulated broker.

Each case drives the real `qm.acceptance` code and asserts on the exact orders
submitted, because the thing that matters is what reaches the venue. Exit codes
follow the CLI mapping: pass 0, fail 2, incomplete 3.

The clean run submits exactly buy 1, sell 1, buy 0.01, sell 0.01 and nothing else.
Every failure case stops after the whole-share probe, so the fractional probe never
starts on an unverified foundation.
"""

import pandas as pd
import pytest

from qm import acceptance as acc
from qm import broker as bk
from qm.ledger import Ledger

MARKS = pd.Series({"SPY": 500.0})
EXIT = {"pass": 0, "fail": 2, "incomplete": 3}
OPEN = {"is_open": True, "next_close": "2026-12-07T16:00:00-05:00"}


class Recording(bk.SimBroker):
    """A simulator that records every order it is asked to submit."""

    def __init__(self, **kw):
        super().__init__(prices=MARKS, cash=100_000.0, **kw)
        self.submitted: list[str] = []

    def market_status(self):
        return dict(OPEN)

    def submit(self, orders):
        for o in orders:
            self.submitted.append(f"{o.side} {o.qty:g} {o.ticker}")
        return super().submit(orders)


def exit_code(results: dict) -> int:
    worst = "pass"
    for res in results.values():
        if res.status == "fail":
            worst = "fail"
        elif res.status == "incomplete" and worst != "fail":
            worst = "incomplete"
    return EXIT[worst]


# -- the clean run, which every failure case is measured against ---------------


def test_clean_run_submits_exactly_four_orders_and_reconciles(tmp_path):
    broker = Recording()
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    assert exit_code(out) == 0
    assert [r.status for r in out.values()] == ["pass", "pass"]
    assert broker.submitted == ["buy 1 SPY", "sell 1 SPY",
                                "buy 0.01 SPY", "sell 0.01 SPY"]
    assert broker.positions().get("SPY", 0.0) == pytest.approx(0.0)
    whole = out["whole-share"]
    assert whole.detail["cash"]["unexplained_residual"] == pytest.approx(0, abs=1e-9)
    assert whole.detail["probe_orders_still_open"] == []


# -- case 1: the session is not confirmed open --------------------------------


class ClosedMarket(Recording):
    def market_status(self):
        return {"is_open": False, "next_open": "2026-12-07T09:30:00-05:00"}


class ClockUnavailable(Recording):
    def market_status(self):
        raise ConnectionError("clock endpoint timed out")


@pytest.mark.parametrize("cls,why", [(ClosedMarket, "closed"),
                                     (ClockUnavailable, "clock unreadable")])
def test_no_order_is_submitted_unless_the_session_is_confirmed_open(cls, why,
                                                                    tmp_path):
    """An unreadable clock must be treated as closed, not assumed open.

    An order queued into a closed market fills unattended at the next open, at a
    price nothing here ever saw.
    """
    broker = cls()
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    assert broker.submitted == [], f"{why}: nothing may be submitted"
    assert out["whole-share"].status == "incomplete"
    assert exit_code(out) == 3
    assert "fractional" not in out, "the fractional probe must not start"


class PendingForever(Recording):
    """Market open, but the buy never leaves the working state."""

    def submit(self, orders):
        for o in orders:
            self.submitted.append(f"{o.side} {o.qty:g} {o.ticker}")
            self._accepted[o.client_order_id] = {
                "ticker": o.ticker, "side": o.side, "filled_qty": 0.0,
                "filled_avg_price": 0.0, "status": "new"}
        return []


def test_a_buy_that_stays_pending_sends_no_duplicate_and_no_fractional(tmp_path):
    broker = PendingForever()
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    assert broker.submitted == ["buy 1 SPY"], "exactly one buy, never a second"
    assert out["whole-share"].status == "incomplete"
    assert exit_code(out) == 3
    assert "fractional" not in out


# -- case 1 continued: restart while the original buy fills -------------------


class FillsWhileDown(Recording):
    """The venue fills the pending buy between one run and the next."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.pending: dict[str, dict] = {}

    def submit(self, orders):
        for o in orders:
            self.submitted.append(f"{o.side} {o.qty:g} {o.ticker}")
            rec = {"ticker": o.ticker, "side": o.side, "filled_qty": 0.0,
                   "filled_avg_price": 0.0, "status": "new"}
            self._accepted[o.client_order_id] = rec
            self.pending[o.client_order_id] = rec
        return []

    def settle(self):
        """Fill everything outstanding, as the venue would while we are down."""
        for rec in self.pending.values():
            price = float(MARKS[rec["ticker"]])
            qty = 1.0 if rec["side"] == "buy" else rec["filled_qty"]
            rec.update(filled_qty=qty, filled_avg_price=price, status="filled")
            sign = 1.0 if rec["side"] == "buy" else -1.0
            self._qty[rec["ticker"]] = self._qty.get(rec["ticker"], 0.0) + sign * qty
            self.cash -= sign * qty * price
        self.pending.clear()

    def submit_settling(self, orders):
        return bk.SimBroker.submit(self, orders)


def test_restart_looks_up_the_original_order_and_sends_no_second_buy(tmp_path):
    """The crash case: we submit, we die, the venue fills while we are down.

    On restart the original client_order_id must be looked up and the fill
    recovered. Minting a new cycle id and submitting again would buy twice.
    """
    broker = FillsWhileDown()

    first = acc.integration_test(broker, root=tmp_path, poll_attempts=2,
                                 poll_seconds=0)
    assert first.status == "incomplete"
    assert broker.submitted == ["buy 1 SPY"]
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    assert led.read("fill") == [], "nothing was observed locally"

    # The venue fills it while the process is down.
    broker.settle()
    assert broker.positions().get("SPY") == pytest.approx(1.0)

    # Restart. From here the simulator fills normally so the unwind can complete.
    broker.submit = broker.submit_settling
    second = acc.integration_test(broker, root=tmp_path, poll_attempts=2,
                                  poll_seconds=0)

    buys = [o for o in broker.submitted if o.startswith("buy")]
    assert buys == ["buy 1 SPY"], f"a second buy was sent: {broker.submitted}"
    assert any("looking them up by their original client_order_id" in f
               for f in second.findings)
    assert any("recovered a fill" in f for f in second.findings)
    assert second.status == "incomplete", "a recovered run is not a clean pass"
    assert broker.positions().get("SPY", 0.0) == pytest.approx(0.0), (
        "the recovered position must be unwound")
    assert led.verify() == []


class LookupBlind(Recording):
    """Submitted, then the venue will not say what happened to it."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.blind = False

    def submit(self, orders):
        for o in orders:
            self.submitted.append(f"{o.side} {o.qty:g} {o.ticker}")
            self._accepted[o.client_order_id] = {
                "ticker": o.ticker, "side": o.side, "filled_qty": 0.0,
                "filled_avg_price": 0.0, "status": "new"}
        return []

    def lookup_orders(self, client_order_ids):
        return {} if self.blind else super().lookup_orders(client_order_ids)


def test_restart_stops_when_it_cannot_verify_what_happened(tmp_path):
    """Not knowing is a stop. Guessing risks doubling or abandoning a position."""
    broker = LookupBlind()
    acc.integration_test(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    assert broker.submitted == ["buy 1 SPY"]

    broker.blind = True
    second = acc.integration_test(broker, root=tmp_path, poll_attempts=2,
                                  poll_seconds=0)
    assert second.status == "fail"
    assert any("cannot determine what happened" in f for f in second.findings)
    assert broker.submitted == ["buy 1 SPY"], "nothing new may be submitted"


# -- case 2: a partial fill is not a pass -------------------------------------


class PartialThenCancel(Recording):
    """0.4 of the 1-share buy fills; the remainder is cancelled."""

    def submit(self, orders):
        out = []
        for o in orders:
            self.submitted.append(f"{o.side} {o.qty:g} {o.ticker}")
            qty = 0.4 if (o.side == "buy" and o.qty == 1.0) else o.qty
            price = float(MARKS[o.ticker])
            self._accepted[o.client_order_id] = {
                "ticker": o.ticker, "side": o.side, "filled_qty": qty,
                "filled_avg_price": price,
                "status": "canceled" if qty != o.qty else "filled"}
            sign = 1.0 if o.side == "buy" else -1.0
            self._qty[o.ticker] = self._qty.get(o.ticker, 0.0) + sign * qty
            self.cash -= sign * qty * price
            self._seen.add(o.client_order_id)
            out.append(bk.Fill(o.ticker, o.side, qty, price, o.client_order_id))
        return out


def test_partial_fill_unwinds_only_the_confirmed_quantity(tmp_path):
    broker = PartialThenCancel()
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    assert broker.submitted == ["buy 1 SPY", "sell 0.4 SPY"], (
        "the unwind must use the confirmed 0.4, not the requested 1")
    assert out["whole-share"].status == "incomplete", "a partial fill is not a pass"
    assert exit_code(out) == 3
    assert "fractional" not in out, "0.01 must not start after a partial fill"
    assert broker.positions().get("SPY", 0.0) == pytest.approx(0.0)
    assert any("only 0.4 of the requested 1" in f
               for f in out["whole-share"].findings)


# -- case 3: an unverifiable open-orders check is not "none open" -------------


class OpenOrdersQueryFails(Recording):
    def open_orders(self):
        raise ConnectionError("open-orders query failed")


def test_unverifiable_open_orders_check_fails_rather_than_passing(tmp_path):
    """"Could not check" must never be recorded as "zero open orders".

    A probe order left working would fill later, against a book this test has
    already declared flat.
    """
    broker = OpenOrdersQueryFails()
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    assert broker.submitted == ["buy 1 SPY", "sell 1 SPY"], "both legs still run"
    assert out["whole-share"].status == "fail"
    assert exit_code(out) == 2
    assert "fractional" not in out
    assert any("could not confirm whether probe orders remain open" in f
               for f in out["whole-share"].findings)


# -- the gate itself -----------------------------------------------------------


def test_only_a_pass_starts_the_fractional_probe(tmp_path):
    """Incomplete is not a pass, which is the whole reason the state exists."""
    assert acc.acceptance_suite(Recording(), root=tmp_path, poll_attempts=2,
                                poll_seconds=0).keys() == {"whole-share",
                                                           "fractional"}
    assert acc.acceptance_suite(ClosedMarket(), root=tmp_path / "b",
                                poll_attempts=2,
                                poll_seconds=0).keys() == {"whole-share"}
