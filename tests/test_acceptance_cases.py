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


def test_restart_records_the_fill_but_never_trades(tmp_path):
    """The crash case: we submit, we die, the venue fills while we are down.

    On restart the original client_order_id is looked up and the fill recorded,
    but NOTHING is submitted -- not a second buy, and not an unwind. A restart is
    when our picture of the account is least reliable, and trading to correct it
    unattended turns a recoverable gap into a real position.
    """
    broker = FillsWhileDown()

    first = acc.integration_test(broker, root=tmp_path, poll_attempts=2,
                                 poll_seconds=0)
    assert first.status == "incomplete"
    assert broker.submitted == ["buy 1 SPY"]
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    assert led.read("fill") == [], "nothing was observed locally"

    broker.settle()                      # the venue fills while we are down
    assert broker.positions().get("SPY") == pytest.approx(1.0)

    second = acc.integration_test(broker, root=tmp_path, poll_attempts=2,
                                  poll_seconds=0)

    assert broker.submitted == ["buy 1 SPY"], (
        f"restart must submit nothing at all, got {broker.submitted}")
    assert second.status == "incomplete"
    assert any("recorded it from the venue" in f for f in second.findings)
    assert any("close it by hand" in f for f in second.findings)
    # The ledger now tells the truth about the position, and still holds it.
    assert led.positions().get("SPY") == pytest.approx(1.0)
    assert broker.positions().get("SPY") == pytest.approx(1.0)
    assert led.verify() == []


def test_a_held_position_blocks_the_probe_until_a_human_clears_it(tmp_path):
    """Read-only recovery cannot flatten the book, so it must refuse to trade on."""
    broker = FillsWhileDown()
    acc.integration_test(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    broker.settle()
    acc.integration_test(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)

    third = acc.integration_test(broker, root=tmp_path, poll_attempts=2,
                                 poll_seconds=0)
    assert broker.submitted == ["buy 1 SPY"], "still nothing new"
    assert third.status == "incomplete"
    assert any("not flat" in f for f in third.findings)
    assert third.detail["held_on_restart"] == {"SPY": pytest.approx(1.0)}


def test_a_cancelled_partial_already_unwound_stays_flat(tmp_path):
    """Short forever, but settled. The restart must not re-trade it."""
    broker = PartialThenCancel()
    acc.integration_test(broker, root=tmp_path, poll_attempts=2, poll_seconds=0)
    assert broker.submitted == ["buy 1 SPY", "sell 0.4 SPY"]
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    assert led.positions().empty, "the partial was already unwound"

    before = list(broker.submitted)
    r = acc.CheckResult()
    stop = acc.reconcile_on_restart(led, broker, r, poll_attempts=2, poll_seconds=0)
    assert broker.submitted == before, "a settled partial must not be re-traded"
    assert stop is False, "nothing is unresolved, so the probe may proceed"
    assert any("matches the ledger; settled" in f for f in r.findings)
    assert broker.positions().get("SPY", 0.0) == pytest.approx(0.0)


def test_restart_stops_when_the_ledger_and_venue_disagree(tmp_path):
    """One of the two records is wrong, and acting before knowing which doubles."""
    broker = Recording()
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    led.open_ledger(0.0, {"purpose": "test"})
    led.append("order", {"ticker": "SPY", "side": "buy", "qty": 1.0,
                         "client_order_id": "ghost"}, cycle="c1")
    led.append("fill", {"ticker": "SPY", "side": "buy", "qty": 1.0, "price": 500.0,
                        "client_order_id": "ghost"}, cycle="c1")

    r = acc.CheckResult()
    stop = acc.reconcile_on_restart(led, broker, r, poll_attempts=1, poll_seconds=0)
    assert stop is True
    assert r.status == "fail"
    assert any("disagree on 1 position" in f for f in r.findings)
    assert broker.submitted == [], "nothing may be submitted on a mismatch"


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
    """The read-only check succeeds; the probe's final check is what errors.

    Failing every call would stop the run before anything is submitted, which is
    a different scenario. The case under test is a run that submitted, filled and
    unwound, and then could not confirm nothing was left working.
    """

    def open_orders(self):
        if self.submitted:          # the probe has started
            raise ConnectionError("open-orders query failed")
        return super().open_orders()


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


# -- the same cases, driven through the CLI -----------------------------------
#
# The checks above exercise qm.acceptance directly. These drive `qm broker-test`
# itself, so the exit code a scheduler or a human would actually see is the thing
# under test, not an internal status enum.


def _cli_args(**kw):
    import argparse
    base = {"ticker": "SPY", "qty": 1.0, "fractional_qty": 0.01, "yes": True}
    base.update(kw)
    return argparse.Namespace(**base)


def _run_cli(monkeypatch, tmp_path, broker):
    """Run cmd_broker_test against `broker`, returning its exit code."""
    from qm import cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_require_alpaca", lambda: broker)
    try:
        cli.cmd_broker_test(_cli_args())
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0


def test_cli_exits_zero_on_a_clean_run(monkeypatch, tmp_path):
    broker = Recording()
    assert _run_cli(monkeypatch, tmp_path, broker) == 0
    assert broker.submitted == ["buy 1 SPY", "sell 1 SPY",
                                "buy 0.01 SPY", "sell 0.01 SPY"]
    assert broker.positions().get("SPY", 0.0) == pytest.approx(0.0)


@pytest.mark.parametrize("cls,why", [(ClosedMarket, "market closed"),
                                     (ClockUnavailable, "clock unreadable")])
def test_cli_exits_three_and_submits_nothing_when_not_confirmed_open(
        cls, why, monkeypatch, tmp_path):
    broker = cls()
    assert _run_cli(monkeypatch, tmp_path, broker) == 3, why
    assert broker.submitted == [], f"{why}: nothing may reach the venue"


def test_cli_exits_three_on_a_buy_that_never_fills(monkeypatch, tmp_path):
    broker = PendingForever()
    assert _run_cli(monkeypatch, tmp_path, broker) == 3
    assert broker.submitted == ["buy 1 SPY"], "no duplicate, no fractional"


def test_cli_exits_three_on_a_cancelled_partial_fill(monkeypatch, tmp_path):
    broker = PartialThenCancel()
    assert _run_cli(monkeypatch, tmp_path, broker) == 3
    assert broker.submitted == ["buy 1 SPY", "sell 0.4 SPY"], (
        "unwind the confirmed 0.4 only, and never start the fractional probe")
    assert broker.positions().get("SPY", 0.0) == pytest.approx(0.0)


def test_cli_exits_two_when_open_orders_cannot_be_checked(monkeypatch, tmp_path):
    broker = OpenOrdersQueryFails()
    assert _run_cli(monkeypatch, tmp_path, broker) == 2, (
        "not knowing is a failure, not a pass")
    assert broker.submitted == ["buy 1 SPY", "sell 1 SPY"]


def test_cli_restart_shares_one_ledger_and_submits_nothing(monkeypatch, tmp_path):
    """Two CLI runs, same integration ledger, venue fills in between.

    This is the supervised-probe scenario: a clean checkout, one ledger across
    restarts. The second run must reconcile read-only and submit nothing.
    """
    broker = FillsWhileDown()
    assert _run_cli(monkeypatch, tmp_path, broker) == 3
    assert broker.submitted == ["buy 1 SPY"]

    broker.settle()
    assert _run_cli(monkeypatch, tmp_path, broker) == 3
    assert broker.submitted == ["buy 1 SPY"], "the restart must not trade"

    led = Ledger(acc.INTEGRATION_VERSION,
                 root=tmp_path / "paper" / "integration")
    assert led.positions().get("SPY") == pytest.approx(1.0), (
        "the ledger records the truth, and leaves the position for a human")
    assert led.verify() == []


class AllOpenOrdersQueriesFail(Recording):
    def open_orders(self):
        raise ConnectionError("open-orders query failed")


def test_cli_exits_two_when_the_read_only_check_itself_fails(monkeypatch, tmp_path):
    """A refusal before submission still has to use the documented mapping.

    SystemExit with a string yields exit code 1, which a scheduler reads as an
    unexpected crash rather than a deliberate refusal.
    """
    broker = AllOpenOrdersQueriesFail()
    assert _run_cli(monkeypatch, tmp_path, broker) == 2
    assert broker.submitted == [], "nothing may be submitted after a failed check"


# -- the account must be quiet and explained before a probe -------------------


class HasOpenOrders(Recording):
    """Someone else's order is already working on the account."""

    def open_orders(self):
        return [{"client_order_id": "not-ours", "ticker": "AAPL", "side": "buy",
                 "qty": 10.0, "notional": 2000.0, "status": "new"}]


def test_cli_refuses_to_probe_while_any_order_is_open(monkeypatch, tmp_path):
    """Not just our orders. Anything working can fill during the probe and move
    the book underneath it, making every later reconciliation quietly wrong."""
    broker = HasOpenOrders()
    assert _run_cli(monkeypatch, tmp_path, broker) == 2
    assert broker.submitted == [], "nothing may be submitted with orders open"


def test_cli_refuses_when_cash_cannot_be_explained(monkeypatch, tmp_path):
    """Second run against a balance the ledger cannot account for.

    The first run pins a baseline. Money then moves for a reason the ledger never
    saw, so the second run must stop rather than measure against a baseline it
    does not understand.
    """
    broker = Recording()
    assert _run_cli(monkeypatch, tmp_path, broker) == 0, "first run pins a baseline"
    submitted_after_first = list(broker.submitted)

    broker.cash -= 250.0          # an unexplained withdrawal between runs

    assert _run_cli(monkeypatch, tmp_path, broker) == 2
    assert broker.submitted == submitted_after_first, (
        "the second run must submit nothing")

    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path / "paper" / "integration")
    assert any("confirmed_balance" in s for s in led.read("snapshot"))


def test_a_clean_second_run_reconciles_against_the_pinned_balance(tmp_path):
    """The baseline must account for the probe's own fills and fees, not just
    the opening number, or every run after the first would look unexplained."""
    broker = Recording()
    first = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2,
                                 poll_seconds=0)
    assert all(v.status == "pass" for v in first.values())

    second = acc.integration_test(broker, root=tmp_path, poll_attempts=2,
                                  poll_seconds=0)
    assert second.status == "pass", second.findings
    check = second.detail["balance_check"]
    assert abs(check["drift"]) <= acc.BALANCE_TOLERANCE
    assert any("cash reconciles" in f for f in second.findings)


def test_an_unreadable_open_orders_query_blocks_the_probe(tmp_path):
    """A check that cannot be performed counts as a failure."""
    broker = AllOpenOrdersQueriesFail()
    r = acc.CheckResult()
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    led.open_ledger(0.0, {"purpose": "test"})
    assert acc.preflight_account(led, broker, r, "c1") is True
    assert r.status == "fail"
    assert any("could not confirm the account has no open orders" in f
               for f in r.findings)
    assert broker.submitted == []


# -- cash must be accounted for across the whole probe, not just at the ends --
#
# Two windows where a movement could previously slip through unnoticed. Both are
# modelled by letting the read that matters return the honest figure and moving
# the money immediately afterwards, which is what a real adjustment landing
# between two calls would look like.


def _move_cash_after_preflight(monkeypatch, delta=-250.0):
    """Money moves the instant the opening check returns, and not before.

    Pinned to the function boundary rather than to a count of account() calls:
    several code paths read cash, and arming on a call index made the test
    depend on how many of them ran, which is not what is under test.
    """
    real = acc.preflight_account
    fired = {"done": False}

    def spy(led, brk, r, cycle, label=""):
        stop = real(led, brk, r, cycle, label)
        if not stop and not fired["done"]:
            fired["done"] = True
            brk.cash += delta
        return stop

    monkeypatch.setattr(acc, "preflight_account", spy)


def _move_cash_before_baseline(monkeypatch, delta=-250.0):
    """Money moves after the probe reconciles, just before the baseline is pinned."""
    real = acc.record_confirmed_balance
    fired = {"done": False}

    def spy(led, brk, cycle, label="", reconciled=None, r=None):
        if not fired["done"]:
            fired["done"] = True
            brk.cash += delta
        return real(led, brk, cycle, label, reconciled=reconciled, r=r)

    monkeypatch.setattr(acc, "record_confirmed_balance", spy)


def test_cash_moved_after_the_opening_check_is_caught(monkeypatch, tmp_path):
    """$250 leaves right after preflight verifies the opening cash.

    The probe used to re-read cash for its own opening figure, so the withdrawal
    was already baked in, the closing reconciliation balanced, and the movement
    disappeared. The opening figure is now the one preflight verified.
    """
    broker = Recording()
    _move_cash_after_preflight(monkeypatch)
    assert _run_cli(monkeypatch, tmp_path, broker) == 2
    assert broker.submitted == ["buy 1 SPY", "sell 1 SPY"], "no fractional order"


def test_cash_moved_after_the_opening_check_is_reported_as_unexplained(
        monkeypatch, tmp_path):
    broker = Recording()
    _move_cash_after_preflight(monkeypatch)
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2,
                               poll_seconds=0)
    assert out["whole-share"].status == "fail"
    assert "fractional" not in out
    assert any("is unexplained" in f for f in out["whole-share"].findings)
    # The residual is cash SPENT beyond what the fills explain, so a withdrawal
    # of 250 reads as +250: that much more left the account than can be accounted for.
    assert out["whole-share"].detail["cash"]["unexplained_residual"] == pytest.approx(
        250.0, abs=0.01)


def test_cash_moved_before_the_baseline_is_saved_is_caught(monkeypatch, tmp_path):
    """$250 leaves after the whole-share probe reconciles, before the pin.

    The baseline used to be a fresh read, so the withdrawal was laundered
    straight into it and the next run would have accepted it as given.
    """
    broker = Recording()
    _move_cash_before_baseline(monkeypatch)
    assert _run_cli(monkeypatch, tmp_path, broker) == 2
    assert broker.submitted == ["buy 1 SPY", "sell 1 SPY"], "no fractional order"


def test_no_baseline_is_pinned_when_cash_moves_before_the_pin(monkeypatch, tmp_path):
    """The next run must not start from an unexplained number."""
    broker = Recording()
    _move_cash_before_baseline(monkeypatch)
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2,
                               poll_seconds=0)
    assert out["whole-share"].status == "fail"
    assert "fractional" not in out
    assert any("cash moved after the probe reconciled" in f
               for f in out["whole-share"].findings)
    assert out["whole-share"].detail["closing_balance_drift"]["drift"] == (
        pytest.approx(-250.0, abs=0.01))

    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    pinned = [s for s in led.read("snapshot") if "confirmed_balance" in s]
    assert len(pinned) == 1, "only the first-run baseline; the bad one is not pinned"


def test_the_clean_run_still_passes_and_pins_the_reconciled_closing(tmp_path):
    """The guards must not fire on a correct run."""
    broker = Recording()
    out = acc.acceptance_suite(broker, root=tmp_path, poll_attempts=2,
                               poll_seconds=0)
    assert [r.status for r in out.values()] == ["pass", "pass"]
    assert broker.submitted == ["buy 1 SPY", "sell 1 SPY",
                                "buy 0.01 SPY", "sell 0.01 SPY"]
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    pinned = [s["confirmed_balance"] for s in led.read("snapshot")
              if "confirmed_balance" in s]
    assert pinned, "a clean run must pin a baseline"
    assert pinned[-1] == pytest.approx(float(broker.account()["cash"]), abs=0.01)
