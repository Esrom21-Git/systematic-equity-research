"""Paper trading: ledger integrity, the operational guards, and one full cycle.

The test that matters most is `test_signal_is_recorded_before_any_order`. Everything
else in this file protects a number; that one protects the honesty of the record,
because a forward result is only evidence if the decision provably came first.
"""

import json

import pandas as pd
import pytest

from qm import broker as bk
from qm import cycle as cy
from qm.ledger import Ledger, client_order_id
from qm.model import naive_blend


@pytest.fixture
def led(tmp_path):
    led = Ledger("test-v1", root=tmp_path)
    led.open_ledger(10_000.0, {"rule": "example"})
    return led


# -- ledger --------------------------------------------------------------------


def test_opening_twice_is_refused(led):
    with pytest.raises(FileExistsError, match="new version"):
        led.open_ledger(10_000.0, {"rule": "example"})


def test_unknown_record_kind_is_refused(led):
    with pytest.raises(ValueError, match="unknown record kind"):
        led.append("whatever", {})


def test_sequence_is_dense_and_verify_passes(led):
    for i in range(5):
        led.append("cash", {"amount": float(i)}, cycle="2026-01")
    assert [r["seq"] for r in led.read()] == [1, 2, 3, 4, 5, 6]
    assert led.verify() == []


def test_verify_detects_a_tampered_sequence(led):
    led.append("cash", {"amount": 1.0})
    lines = led.path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[-1])
    rec["seq"] = 99                      # someone edited the file
    lines[-1] = json.dumps(rec)
    led.path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    assert any("sequence" in p for p in led.verify())


def test_positions_and_cash_come_from_fills(led):
    led.append("fill", {"ticker": "AAA", "side": "buy", "qty": 10, "price": 100.0,
                        "commission": 1.0})
    led.append("fill", {"ticker": "AAA", "side": "sell", "qty": 4, "price": 110.0})
    led.append("dividend", {"amount": 5.0})
    assert led.positions().to_dict() == {"AAA": 6.0}
    # 10000 - 10*100 - 1 + 4*110 + 5
    assert led.cash() == pytest.approx(10_000 - 1000 - 1 + 440 + 5)


def test_a_closed_position_disappears_from_positions(led):
    led.append("fill", {"ticker": "AAA", "side": "buy", "qty": 3, "price": 10.0})
    led.append("fill", {"ticker": "AAA", "side": "sell", "qty": 3, "price": 11.0})
    assert led.positions().empty


def test_snapshot_flags_positions_it_cannot_mark(led):
    led.append("fill", {"ticker": "AAA", "side": "buy", "qty": 1, "price": 10.0})
    snap = led.snapshot(pd.Series({"BBB": 5.0}))
    assert snap["unpriced"] == ["AAA"]


def test_appending_without_opening_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        Ledger("nope-v1", root=tmp_path).append("cash", {"amount": 1.0})


# -- duplicate-order guard -----------------------------------------------------


def test_order_ids_are_deterministic_and_distinct():
    a = client_order_id("v1", "2026-01", "AAPL", "buy")
    assert a == client_order_id("v1", "2026-01", "AAPL", "buy")
    assert a != client_order_id("v1", "2026-01", "AAPL", "sell")
    assert a != client_order_id("v1", "2026-02", "AAPL", "buy")
    assert a != client_order_id("v2", "2026-01", "AAPL", "buy")
    assert len(a) == 32


def test_sim_broker_rejects_a_repeated_order_id():
    b = bk.SimBroker(prices=pd.Series({"AAA": 10.0}))
    order = bk.Order("AAA", "buy", 5, "fixed-id")
    assert len(b.submit([order])) == 1
    assert b.submit([order]) == [], "the same id must not fill twice"
    assert b.positions().to_dict() == {"AAA": 5.0}


def test_planner_skips_orders_already_in_the_ledger():
    targets = pd.Series({"AAA": 1.0})
    prices = pd.Series({"AAA": 10.0})
    already = {client_order_id("v1", "2026-01", "AAA", "buy")}
    orders, notes = cy.plan_orders(targets, prices, 1000.0, pd.Series(dtype=float),
                                   "v1", "2026-01", already)
    assert orders == []
    assert any("already submitted" in n for n in notes)


def test_order_validation_rejects_nonsense():
    with pytest.raises(ValueError):
        bk.Order("AAA", "hold", 1, "x")
    with pytest.raises(ValueError):
        bk.Order("AAA", "buy", 0, "x")


# -- other guards --------------------------------------------------------------


def test_staleness_aborts_on_old_prices():
    idx = pd.bdate_range("2024-01-01", periods=10)
    px = pd.DataFrame({"AAA": 1.0}, index=idx)
    assert cy.check_staleness(px, pd.Timestamp("2024-03-01")) is not None
    assert cy.check_staleness(px, idx[-1]) is None


def test_reconcile_reports_disagreement():
    ours = pd.Series({"AAA": 10.0, "BBB": 5.0})
    theirs = pd.Series({"AAA": 10.0, "BBB": 4.0})
    r = cy.reconcile(ours, theirs)
    assert r["mismatched"] == 1 and r["matched"] == 1
    assert r["detail"]["BBB"] == {"ours": 5.0, "broker": 4.0}


def test_fractional_shares_fund_expensive_names():
    """The reason execution is fractional: whole shares would drop this name.

    At 1,000 of equity and a 50% target, a 10,000 stock needs 0.05 shares. Whole-share
    rounding would buy none of it and silently turn the book into a cheap-stock fund,
    which is what the first real-data cycle showed: 37.5% of intended weight unheld.
    """
    targets = pd.Series({"CHEAP": 0.5, "DEAR": 0.5})
    prices = pd.Series({"CHEAP": 1.0, "DEAR": 10_000.0})
    orders, notes = cy.plan_orders(targets, prices, 1000.0, pd.Series(dtype=float),
                                   "v1", "2026-01", set())
    by_ticker = {o.ticker: o.qty for o in orders}
    assert set(by_ticker) == {"CHEAP", "DEAR"}
    assert by_ticker["DEAR"] == pytest.approx(0.05)
    assert by_ticker["CHEAP"] == pytest.approx(500.0)
    assert not any("unheld" in n for n in notes)


def test_a_target_too_small_even_for_a_fraction_is_reported():
    """Surfaced, never silently dropped."""
    targets = pd.Series({"ABSURD": 1.0})
    prices = pd.Series({"ABSURD": 1e9})
    orders, notes = cy.plan_orders(targets, prices, 1.0, pd.Series(dtype=float),
                                   "v1", "2026-01", set())
    assert orders == []
    assert any("unheld" in n for n in notes)


def test_trades_below_the_dollar_minimum_are_skipped():
    """Rebalancing a few cents costs more in spread than it corrects."""
    targets = pd.Series({"AAA": 1.0})
    prices = pd.Series({"AAA": 100.0})
    held = pd.Series({"AAA": 10.0})          # target is also 10 shares at 1000 equity
    orders, _ = cy.plan_orders(targets, prices, 1000.0, held, "v1", "2026-01", set())
    assert orders == []


def test_credentials_treat_the_example_placeholder_as_absent(monkeypatch):
    monkeypatch.setenv(bk.ENV_KEY, "YOUR_NEW_PAPER_KEY")
    monkeypatch.setenv(bk.ENV_SECRET, "YOUR_NEW_PAPER_SECRET")
    ok, why = bk.credentials_present()
    assert not ok and "placeholder" in why


def test_credentials_description_never_contains_the_secret(monkeypatch):
    monkeypatch.setenv(bk.ENV_KEY, "AKFAKEKEYID12345")
    monkeypatch.setenv(bk.ENV_SECRET, "s3cr3t-value-that-must-not-leak")
    ok, why = bk.credentials_present()
    assert ok
    assert "s3cr3t" not in why and "must-not-leak" not in why
    assert "2345" in why, "last four of the key id is enough to tell keys apart"


def test_load_env_returns_names_not_values(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("FOO_TEST_VAR=supersecret" + chr(10), encoding="utf-8")
    monkeypatch.delenv("FOO_TEST_VAR", raising=False)
    names = bk.load_env(f)
    assert names == ["FOO_TEST_VAR"]
    assert "supersecret" not in str(names)


def test_shell_environment_beats_the_env_file(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("FOO_TEST_VAR=fromfile" + chr(10), encoding="utf-8")
    monkeypatch.setenv("FOO_TEST_VAR", "fromshell")
    bk.load_env(f)
    import os
    assert os.environ["FOO_TEST_VAR"] == "fromshell"


# -- a full cycle --------------------------------------------------------------


@pytest.fixture
def cycle_inputs(px):
    """Panel, prices, the month-end session, and a `now` inside the order window.

    Two gates have to be satisfied: the month's final session must have closed
    (otherwise the signal is a partial month) and `now` must fall inside the frozen
    execution window on the following session (otherwise no orders are submitted).
    """
    from qm import market_calendar as mcal
    from qm.features import build_panel
    panel = build_panel(px)
    panel = panel.join(naive_blend(panel))
    asof = panel.index.get_level_values("date").max()
    # Inside the frozen execution window on the session after the signal session.
    # Just-after-the-close is too early now: the window opens at 09:35 the next day.
    start, _ = mcal.execution_window(
        asof, start_local=cy.PAPER_RULES["execution_window_local"][0],
        end_local=cy.PAPER_RULES["execution_window_local"][1],
        tz=cy.PAPER_RULES["execution_tz"])
    return panel, px, asof, start + pd.Timedelta(minutes=1)


def test_full_cycle_runs_and_reconciles(cycle_inputs, tmp_path):
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=cy.PAPER_RULES["starting_cash"])
    r = cy.run_cycle("equal_weight", panel, px, asof, broker,
                     root=tmp_path, now=after_close)
    assert r.signals > 0 and r.orders > 0 and r.fills == r.orders
    assert r.reconciliation["mismatched"] == 0
    assert Ledger(cy.version_for("equal_weight"), root=tmp_path).verify() == []


def test_signal_is_recorded_before_any_order(cycle_inputs, tmp_path):
    """The decision must be durable before anything acts on it.

    Without this, a crash mid-cycle would let the record be rewritten to match
    whatever happened to fill, and the forward evidence would be worthless.
    """
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=cy.PAPER_RULES["starting_cash"])
    cy.run_cycle("equal_weight", panel, px, asof, broker,
                 root=tmp_path, now=after_close)
    records = Ledger(cy.version_for("equal_weight"), root=tmp_path).read()
    signal_seq = next(r["seq"] for r in records if r["kind"] == "signal")
    order_seqs = [r["seq"] for r in records if r["kind"] == "order"]
    fill_seqs = [r["seq"] for r in records if r["kind"] == "fill"]
    assert order_seqs and fill_seqs
    assert signal_seq < min(order_seqs) < min(fill_seqs)


def test_signal_records_the_data_it_was_computed_from(cycle_inputs, tmp_path):
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=cy.PAPER_RULES["starting_cash"])
    cy.run_cycle("equal_weight", panel, px, asof, broker,
                 root=tmp_path, now=after_close)
    signal = Ledger(cy.version_for("equal_weight"), root=tmp_path).read("signal")[0]
    assert signal["data"]["last_date"] <= str(asof.date()), (
        "the fingerprint must not include prices after the selection date")
    assert signal["n_names"] == len(signal["weights"])


def test_rerunning_a_cycle_does_not_double_the_book(cycle_inputs, tmp_path):
    """Re-running the same cycle must be a no-op, not a second round of buying."""
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    first = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"])
    cy.run_cycle("equal_weight", panel, px, asof, first, root=tmp_path,
                 now=after_close)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    before = led.positions()

    second = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"])
    r2 = cy.run_cycle("equal_weight", panel, px, asof, second, root=tmp_path,
                      now=after_close)
    assert r2.orders == 0, "every order id was already in the ledger"
    pd.testing.assert_series_equal(led.positions(), before)


def test_unknown_strategy_is_refused(cycle_inputs, tmp_path):
    panel, px, asof, _ = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna())
    with pytest.raises(ValueError, match="unknown strategy"):
        cy.run_cycle("made_up", panel, px, asof, broker, root=tmp_path)


def test_cash_never_goes_negative_after_a_cycle(cycle_inputs, tmp_path):
    """Targeting 100% of equity overdrew every book by about $50 once slippage
    was charged. The buffer in PAPER_RULES exists to stop that."""
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=100_000.0,
                          slippage_bps=cy.PAPER_RULES["slippage_bps"])
    cy.run_cycle("equal_weight", panel, px, asof, broker,
                 root=tmp_path, now=after_close)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    assert led.cash() > 0, f"cash went to {led.cash():.2f}"
    assert broker.account()["cash"] > 0


# -- timing gate ---------------------------------------------------------------
#
# Cycle 1 used 2026-11-27 prices and called them a November month-end signal.
# November 2026 ends on the 30th; the 27th was the half-day after Thanksgiving.
# These tests pin the rule that found that error.


def test_november_2026_month_end_is_the_30th_not_the_27th():
    from qm import market_calendar as mcal
    assert mcal.month_end_session(pd.Timestamp("2026-11-15")) == pd.Timestamp("2026-11-30")
    assert mcal.is_early_close(pd.Timestamp("2026-11-27")), "the half-day after Thanksgiving"
    assert not mcal.is_early_close(pd.Timestamp("2026-11-30"))


def test_gate_blocks_before_the_final_session_closes():
    from qm import market_calendar as mcal
    px = pd.DataFrame({"AAA": 1.0}, index=pd.DatetimeIndex(["2026-11-27"]))
    close = mcal.session_close(pd.Timestamp("2026-11-30"))
    session, why = mcal.timing_gate(px, now=close - pd.Timedelta(hours=1))
    assert session is None and "not complete" in why


def test_gate_blocks_when_the_final_bar_is_missing():
    """The exact shape of the cycle 1 error: month closed, bar absent."""
    from qm import market_calendar as mcal
    px = pd.DataFrame({"AAA": 1.0}, index=pd.DatetimeIndex(["2026-11-27"]))
    close = mcal.session_close(pd.Timestamp("2026-11-30"))
    session, why = mcal.timing_gate(px, now=close + pd.Timedelta(hours=1))
    assert session is None and "bar is missing" in why


def test_gate_passes_once_closed_and_present():
    from qm import market_calendar as mcal
    px = pd.DataFrame({"AAA": 1.0},
                      index=pd.DatetimeIndex(["2026-11-27", "2026-11-30"]))
    close = mcal.session_close(pd.Timestamp("2026-11-30"))
    session, why = mcal.timing_gate(px, now=close + pd.Timedelta(hours=1))
    assert why is None and session == pd.Timestamp("2026-11-30")


def test_cycle_submits_nothing_when_the_month_is_incomplete(cycle_inputs, tmp_path):
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=cy.PAPER_RULES["starting_cash"])
    from qm import market_calendar as mcal
    before_close = mcal.session_close(asof) - pd.Timedelta(hours=1)
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=before_close)
    assert r.orders == 0 and r.fills == 0
    assert any("not complete" in i for i in r.incidents)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    assert led.read("order") == [] and led.read("fill") == []
    assert led.read("incident"), "the block must be recorded, not merely returned"


# -- per-asset tradability (item 3) --------------------------------------------


def test_untradable_weight_stays_in_cash_and_the_gap_is_reported(cycle_inputs, tmp_path):
    """Frozen weights are preserved rather than renormalised.

    Rescaling over the executable names would overweight them and produce a
    different portfolio than the one specified. The unexecutable allocation is
    left in cash and the intended-versus-achieved gap is reported.
    """
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    blocked = sorted(prices.index)[:3]
    broker = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"],
                          not_tradable=tuple(blocked))
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=after_close)
    assert any("stays in cash" in i for i in r.incidents)
    assert not set(blocked) & set(r.snapshot["positions"])
    # The excluded weight is NOT redistributed, so it shows up as idle cash.
    start = cy.PAPER_RULES["starting_cash"]
    n = r.signals + len(blocked)
    expected_idle = len(blocked) / n
    assert r.snapshot["cash"] / start > expected_idle * 0.5
    assert r.snapshot["intended_names"] > r.snapshot["achieved_names"]
    assert r.snapshot["intended_weight_held"] < 1.0


def test_whole_share_only_names_are_rounded_and_the_shortfall_reported():
    targets = pd.Series({"FRAC": 0.5, "WHOLE": 0.5})
    prices = pd.Series({"FRAC": 100.0, "WHOLE": 300.0})
    orders, notes = cy.plan_orders(targets, prices, 1000.0, pd.Series(dtype=float),
                                   "v1", "2026-01", set(), whole_only={"WHOLE"})
    qty = {o.ticker: o.qty for o in orders}
    assert qty["FRAC"] == pytest.approx(5.0)
    assert qty["WHOLE"] == 1.0, "500/300 floors to 1 whole share"
    assert any("whole-share only" in n for n in notes)


# -- interrupted submission recovery (item 4) ----------------------------------


def test_fill_lost_to_a_dropped_connection_is_recovered_on_restart(cycle_inputs, tmp_path):
    """The venue filled it; we never heard. Restarting must not buy it twice."""
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    victim = sorted(prices.index)[0]

    # First attempt: the venue accepts and fills everything, but the fill for
    # `victim` never reaches us.
    flaky = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"],
                         drop_after_accept=(victim,))
    cy.run_cycle("equal_weight", panel, px, asof, flaky, root=tmp_path, now=after_close)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    assert victim not in led.positions().index, "the fill was lost, as intended"
    assert victim in flaky.positions().index, "but the venue holds it"

    # Restart against the same venue state. Recovery must find it by client_order_id.
    r2 = cy.run_cycle("equal_weight", panel, px, asof, flaky, root=tmp_path,
                      now=after_close)
    assert any("recovered" in i for i in r2.incidents)
    assert victim in led.positions().index
    assert led.positions()[victim] == pytest.approx(flaky.positions()[victim])
    assert r2.reconciliation["mismatched"] == 0, "recovery must close the gap"
    assert led.verify() == []


def test_recovery_does_not_duplicate_an_already_recorded_fill(cycle_inputs, tmp_path):
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    broker = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"])
    cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path, now=after_close)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    before = led.positions()
    cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path, now=after_close)
    pd.testing.assert_series_equal(led.positions(), before)


# -- independent attestation ---------------------------------------------------


def test_integrity_record_is_local_and_says_so(cycle_inputs, tmp_path):
    """It is a tamper-check on our own file, not independent evidence.

    We control the digest, the clock value we copied down, and the file they sit in,
    so their association is ours to assert. The record must label itself as local and
    must not carry an external receipt it does not have.
    """
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=cy.PAPER_RULES["starting_cash"],
                          now=after_close)
    cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path, now=after_close)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    signal = led.read("signal")[0]
    rec = led.read("integrity")[0]
    assert rec["digest"] == signal["digest"], "the hash must cover the recorded selection"
    assert rec["evidence_class"] == "local"
    assert rec["external_receipt"] is None, "no receipt exists, so none may be claimed"
    assert "does not independently establish" in rec["limitation"]
    assert rec["venue_clock_as_read"] == str(after_close)
    assert rec["seq"] < min(r["seq"] for r in led.read("order"))
    assert not any(t in rec["digest"] for t in list(signal["weights"])[:3])


def test_digest_detects_an_edited_selection(cycle_inputs, tmp_path):
    """What the local record is actually good for: catching a later edit."""
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=cy.PAPER_RULES["starting_cash"],
                          now=after_close)
    cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path, now=after_close)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    signal = led.read("signal")[0]
    tampered = {k: signal[k] for k in ("asof", "strategy", "n_names", "weights", "data")}
    first = sorted(tampered["weights"])[0]
    tampered["weights"][first] += 0.01
    assert cy.signal_digest(tampered) != signal["digest"]


def test_digest_changes_if_the_selection_changes():
    a = cy.signal_digest({"weights": {"AAA": 0.5, "BBB": 0.5}})
    b = cy.signal_digest({"weights": {"AAA": 0.6, "BBB": 0.4}})
    assert a != b
    assert a == cy.signal_digest({"weights": {"BBB": 0.5, "AAA": 0.5}}), "order-independent"


# -- execution window ----------------------------------------------------------


def test_execution_window_is_on_the_session_after_the_signal():
    from qm import market_calendar as mcal
    sig = pd.Timestamp("2026-11-30")
    assert mcal.next_session(sig) == pd.Timestamp("2026-12-01")
    start, end = mcal.execution_window(sig)
    assert str(start) == "2026-12-01 14:35:00+00:00"   # 09:35 New York
    assert str(end) == "2026-12-01 14:45:00+00:00"


def test_execution_window_is_clipped_to_an_early_close():
    """A window must never land after the market has shut."""
    from qm import market_calendar as mcal
    start, end = mcal.execution_window(pd.Timestamp("2026-11-25"),
                                       start_local="09:35", end_local="09:45")
    close = mcal.session_close(pd.Timestamp("2026-11-27"))
    assert end <= close
    # And a window deliberately set after an early close collapses onto it.
    late_start, late_end = mcal.execution_window(pd.Timestamp("2026-11-25"),
                                                 start_local="14:00", end_local="15:00")
    assert late_start == close and late_end == close


def test_window_state_transitions():
    from qm import market_calendar as mcal
    sig = pd.Timestamp("2026-11-30")
    start, end = mcal.execution_window(sig)
    assert mcal.window_state(sig, now=start - pd.Timedelta(minutes=1))[0] == "early"
    assert mcal.window_state(sig, now=start)[0] == "open"
    assert mcal.window_state(sig, now=end)[0] == "open"
    assert mcal.window_state(sig, now=end + pd.Timedelta(seconds=1))[0] == "missed"


def _window_now(asof, offset):
    from qm import market_calendar as mcal
    start, _ = mcal.execution_window(
        asof, start_local=cy.PAPER_RULES["execution_window_local"][0],
        end_local=cy.PAPER_RULES["execution_window_local"][1],
        tz=cy.PAPER_RULES["execution_tz"])
    return start + offset


def test_cycle_waits_when_the_window_has_not_opened(cycle_inputs, tmp_path):
    panel, px, asof, _ = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(),
                          cash=cy.PAPER_RULES["starting_cash"])
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=_window_now(asof, -pd.Timedelta(hours=2)))
    assert r.orders == 0 and any("has not opened" in i for i in r.incidents)
    assert Ledger(cy.version_for("equal_weight"), root=tmp_path).read("order") == []


def test_missed_window_submits_nothing_and_retains_holdings(cycle_inputs, tmp_path):
    """The frozen policy: no new orders, keep what we hold, record it, still report."""
    panel, px, asof, _ = cycle_inputs
    prices = px.loc[asof].dropna()
    broker = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"])
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=_window_now(asof, pd.Timedelta(days=4)))
    assert r.orders == 0 and r.fills == 0
    assert any("has passed" in i for i in r.incidents)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    assert led.read("order") == [], "a late restart must not initiate missed trades"
    assert led.positions().empty, "nothing held, and nothing bought late"
    # The month is still accounted for: a snapshot and a reconcile were written.
    assert led.read("snapshot") and led.read("reconcile")
    assert led.verify() == []


def test_missed_window_still_recovers_an_interrupted_submission(cycle_inputs, tmp_path):
    """Interrupted execution is finished even after the window closes."""
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    victim = sorted(prices.index)[0]
    flaky = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"],
                         drop_after_accept=(victim,))
    cy.run_cycle("equal_weight", panel, px, asof, flaky, root=tmp_path,
                 now=_window_now(asof, pd.Timedelta(minutes=1)))
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    assert victim not in led.positions().index

    r2 = cy.run_cycle("equal_weight", panel, px, asof, flaky, root=tmp_path,
                      now=_window_now(asof, pd.Timedelta(days=4)))
    assert any("recovered" in i for i in r2.incidents)
    assert victim in led.positions().index
    assert r2.orders == 0, "recovery must not become a late rebalance"


# -- balance guard and affordability (blocking, not merely logged) --------------


def test_balance_mismatch_blocks_new_orders(cycle_inputs, tmp_path):
    """An unexplained ledger/venue difference must stop the cycle.

    Trading through it means acting on a book we cannot account for: either the
    venue holds something we never recorded, or we recorded something it never
    executed. Both are reasons to stop rather than to size around.
    """
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    # The venue reports far more equity than our freshly opened ledger holds.
    broker = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"] * 3)
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=after_close)
    assert r.orders == 0 and r.fills == 0
    assert any("no explanation record" in i for i in r.incidents)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    assert led.read("order") == [], "nothing may be submitted while unexplained"
    aborts = [i for i in led.read("incident") if i["severity"] == "abort"]
    assert aborts, "the block must be recorded as an abort"


def test_an_explanation_record_permits_proceeding(cycle_inputs, tmp_path):
    """Explained differences are a deliberate human act, recorded in the ledger."""
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    broker = bk.SimBroker(prices=prices, cash=cy.PAPER_RULES["starting_cash"] * 3)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    led.open_ledger(cy.PAPER_RULES["starting_cash"],
                    cy.PAPER_RULES | {"strategy": "equal_weight"})
    led.append("explanation", {"reason": "funded the paper account by hand"},
               cycle=cy.cycle_id(asof))
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=after_close)
    assert r.orders > 0, "an explained difference should not block"
    assert any("proceeding on 1 explanation" in i for i in r.incidents)


def test_unaffordable_buys_are_blocked_not_trimmed(cycle_inputs, tmp_path):
    """Affordability is checked against the venue, which reserves for open orders."""
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    start = cy.PAPER_RULES["starting_cash"]
    broker = bk.SimBroker(prices=prices, cash=start)
    # An open buy order at the venue reserves nearly all the buying power.
    broker._open.append({"client_order_id": "x", "ticker": "ZZZ", "side": "buy",
                         "qty": 1.0, "notional": start * 0.99, "status": "new"})
    assert broker.account()["buying_power"] == pytest.approx(start * 0.01)
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=after_close)
    assert r.orders == 0 and r.fills == 0
    assert any("is available at the venue" in i for i in r.incidents)
    assert Ledger(cy.version_for("equal_weight"), root=tmp_path).read("order") == []


def test_open_buy_orders_reserve_buying_power():
    b = bk.SimBroker(prices=pd.Series({"AAA": 10.0}), cash=1000.0)
    assert b.account()["buying_power"] == 1000.0
    b._open.append({"side": "buy", "notional": 400.0})
    assert b.account()["buying_power"] == 600.0
    b._open.append({"side": "sell", "notional": 900.0})
    assert b.account()["buying_power"] == 600.0, "sells do not reserve buying power"


# -- acceptance checks ---------------------------------------------------------


def test_read_only_check_reports_without_submitting():
    from qm import acceptance as acc
    b = bk.SimBroker(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.read_only_check(b)
    assert r.passed
    assert any("cash: 50,000.00" in f for f in r.findings)
    assert any("open orders: 0" in f for f in r.findings)
    assert b.positions().empty, "a read-only check must not trade"


def test_read_only_check_fails_on_a_blocked_account():
    from qm import acceptance as acc

    class Blocked(bk.SimBroker):
        def account(self):
            return super().account() | {"status": "ACCOUNT_CLOSED",
                                        "trading_blocked": True}

    r = acc.read_only_check(Blocked(prices=pd.Series({"SPY": 1.0})))
    assert not r.passed
    assert any("blocked" in f for f in r.findings)


def test_integration_test_meets_every_pass_criterion(tmp_path):
    """All six criteria, or it is not a pass."""
    from qm import acceptance as acc
    b = bk.SimBroker(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.integration_test(b, ticker="SPY", qty=1.0, root=tmp_path,
                             poll_attempts=1, poll_seconds=0)
    assert r.status == "pass", r.findings
    assert any("retrieved by client_order_id" in f for f in r.findings)   # 1
    assert any("buy filled" in f for f in r.findings)                     # 2
    assert any("unwind filled" in f for f in r.findings)                  # 3
    assert any("position restored" in f for f in r.findings)              # 4
    assert any("cash explained" in f for f in r.findings)                 # 5
    assert any("no probe orders remain open" in f for f in r.findings)    # 6
    assert r.detail["cash"]["unexplained_residual"] == pytest.approx(0.0, abs=1e-9)
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    assert led.verify() == []
    assert led.positions().empty, "the probe must be closed, not left open"


def test_integration_test_fails_when_lookup_returns_nothing(tmp_path):
    """Recovery depends on lookup by client_order_id, so this must be a hard fail."""
    from qm import acceptance as acc

    class NoLookup(bk.SimBroker):
        def lookup_orders(self, client_order_ids):
            return {}

    b = NoLookup(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.integration_test(b, ticker="SPY", qty=1.0, root=tmp_path,
                             poll_attempts=1, poll_seconds=0)
    assert not r.passed
    assert any("recovery cannot work" in f for f in r.findings)


def test_integration_test_refuses_an_untradable_probe(tmp_path):
    from qm import acceptance as acc
    b = bk.SimBroker(prices=pd.Series({"SPY": 500.0}), not_tradable=("SPY",))
    r = acc.integration_test(b, ticker="SPY", root=tmp_path, poll_attempts=1,
                             poll_seconds=0)
    assert not r.passed and any("not tradable" in f for f in r.findings)


def test_unverified_list_is_explicit_before_anything_runs():
    from qm import acceptance as acc
    gaps = acc.unverified_after(None, None)
    assert any("read-only connection" in g for g in gaps)
    assert any("client_order_id" in g for g in gaps)
    assert any("reconciliation against the venue" in g for g in gaps)


# -- buying power semantics ----------------------------------------------------


def test_reserved_buying_power_is_not_subtracted_twice():
    """The venue reports buying power already net of open buy orders.

    Subtracting the reserve again would understate what is available and block
    affordable rebalances for no reason.
    """
    b = bk.SimBroker(prices=pd.Series({"AAA": 10.0}), cash=1000.0)
    b._open.append({"side": "buy", "notional": 400.0})
    acct = b.account()
    assert acct["buying_power"] == 600.0, "already net of the 400 reserve"
    assert acct["reserved_for_open_orders"] == 400.0, "informational only"
    # The cycle must use 600, not 600 - 400.
    candidates = [float(acct[k]) for k in
                  ("cash", "non_marginable_buying_power", "buying_power")
                  if acct.get(k) is not None]
    assert min(candidates) == 600.0


def test_margin_inflated_buying_power_cannot_lever_the_book(cycle_inputs, tmp_path):
    """An Alpaca paper account typically has multiplier 2.

    Taking its buying power at face value would let an unlevered long-only book buy
    about twice its equity. Affordability is capped at cash.
    """
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    start = cy.PAPER_RULES["starting_cash"]

    class Margin(bk.SimBroker):
        def account(self):
            a = super().account()
            # The venue offers 2x, and reports cash honestly.
            return a | {"buying_power": a["cash"] * 2,
                        "non_marginable_buying_power": a["cash"],
                        "multiplier": 2.0}

    broker = Margin(prices=prices, cash=start)
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=after_close)
    led = Ledger(cy.version_for("equal_weight"), root=tmp_path)
    bought = sum(float(f["qty"]) * float(f["price"])
                 for f in led.read("fill") if f["side"] == "buy")
    assert r.orders > 0
    assert bought <= start * 1.001, f"bought {bought:,.2f} against {start:,.2f} cash"


def test_simulator_and_adapter_agree_on_buying_power_keys():
    """Consistency: the cycle reads the same keys from either broker."""
    sim = bk.SimBroker(prices=pd.Series({"AAA": 1.0}), cash=10.0).account()
    for key in ("cash", "buying_power", "non_marginable_buying_power", "multiplier"):
        assert key in sim, f"the simulator must report {key} like the adapter does"
    assert sim["multiplier"] == 1.0, "the simulator is an unlevered cash account"


# -- market hours --------------------------------------------------------------


def test_closed_market_non_fill_is_incomplete_not_a_pass(tmp_path):
    """A queued order proves nothing about fills, positions or cash.

    Calling it a pass would retire the risk on paper without retiring it in fact,
    so the run is incomplete and has to be repeated during a regular session.
    """
    from qm import acceptance as acc

    class Closed(bk.SimBroker):
        def market_status(self):
            return {"is_open": False, "next_open": "2026-12-01T14:30:00Z",
                    "next_close": None, "source": "test"}

        def submit(self, orders):
            for o in orders:
                self._accepted[o.client_order_id] = {
                    "ticker": o.ticker, "side": o.side, "filled_qty": 0.0,
                    "filled_avg_price": 0.0, "status": "new"}
                self._open.append({"client_order_id": o.client_order_id,
                                   "ticker": o.ticker, "side": o.side,
                                   "qty": o.qty, "notional": 0.0, "status": "new"})
            return []

    b = Closed(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.integration_test(b, ticker="SPY", qty=1.0, root=tmp_path,
                             poll_attempts=1, poll_seconds=0)
    assert r.status == "incomplete", "not a pass, and not a failure either"
    assert not r.passed
    assert any("market is CLOSED" in f for f in r.findings)
    assert any("Rerun during a regular session" in f for f in r.findings)
    assert any("reconciliation against the venue" in u for u in r.unverified)


def test_read_only_check_reports_market_and_margin():
    from qm import acceptance as acc

    class Margin(bk.SimBroker):
        def account(self):
            return super().account() | {"multiplier": 4.0}

        def market_status(self):
            return {"is_open": False, "next_open": "2026-12-01T14:30:00Z",
                    "next_close": None, "source": "test"}

    r = acc.read_only_check(Margin(prices=pd.Series({"SPY": 1.0}), cash=100.0))
    assert any("market is CLOSED" in f for f in r.findings)
    assert any("multiplier is 4" in f and "unlevered" in f for f in r.findings)


def test_unwind_failure_is_a_hard_failure(tmp_path):
    """A probe position left open would contaminate the first formal cycle."""
    from qm import acceptance as acc

    class StuckSell(bk.SimBroker):
        def submit(self, orders):
            buys = [o for o in orders if o.side == "buy"]
            if not buys:
                return []          # sells silently do nothing
            return super().submit(buys)

    b = StuckSell(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.integration_test(b, ticker="SPY", qty=1.0, root=tmp_path,
                             poll_attempts=1, poll_seconds=0)
    assert r.status == "fail"
    assert any("must be closed before the formal book" in f for f in r.findings)


# -- the tightened criteria ----------------------------------------------------


def test_unexplained_cash_change_is_a_failure(tmp_path):
    """Criterion 5: a cash move the fills do not account for must not pass."""
    from qm import acceptance as acc

    class SkimsCash(bk.SimBroker):
        def submit(self, orders):
            fills = super().submit(orders)
            self.cash -= 5.0          # an unexplained charge
            return fills

    b = SkimsCash(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.integration_test(b, ticker="SPY", qty=1.0, root=tmp_path,
                             poll_attempts=1, poll_seconds=0)
    assert r.status == "fail"
    assert any("is unexplained" in f for f in r.findings)
    assert abs(r.detail["cash"]["unexplained_residual"]) > acc.CASH_TOLERANCE


def test_a_probe_order_left_open_is_a_failure(tmp_path):
    """Criterion 6: nothing of ours may remain working at the venue."""
    from qm import acceptance as acc

    class LeavesOpen(bk.SimBroker):
        def submit(self, orders):
            fills = super().submit(orders)
            for o in orders:
                self._open.append({"client_order_id": o.client_order_id,
                                   "ticker": o.ticker, "side": o.side,
                                   "qty": o.qty, "notional": 0.0,
                                   "status": "pending_cancel"})
            return fills

    b = LeavesOpen(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.integration_test(b, ticker="SPY", qty=1.0, root=tmp_path,
                             poll_attempts=1, poll_seconds=0)
    assert r.status == "fail"
    assert any("still open at the venue" in f for f in r.findings)


def test_pending_cancel_is_not_treated_as_terminal():
    """Alpaca distinguishes pending_cancel from canceled; the venue may still fill."""
    from qm import acceptance as acc
    assert "pending_cancel" in acc.IN_FLIGHT
    assert "pending_cancel" not in acc.TERMINAL
    assert "canceled" in acc.TERMINAL and "cancelled" in acc.TERMINAL


def test_a_failed_submission_looks_the_order_up_before_concluding(tmp_path):
    """A timeout must never lead to a resubmission under a new id."""
    from qm import acceptance as acc

    class RaisesButAccepts(bk.SimBroker):
        def submit(self, orders):
            fills = super().submit(orders)       # the venue did accept it
            if orders and orders[0].side == "buy":
                raise TimeoutError("connection dropped after accept")
            return fills

    b = RaisesButAccepts(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    r = acc.integration_test(b, ticker="SPY", qty=1.0, root=tmp_path,
                             poll_attempts=2, poll_seconds=0)
    assert any("looking the order up before concluding" in f for f in r.findings)
    assert any("retrieved by client_order_id" in f for f in r.findings)
    # Exactly one buy, not two: the order was found, not resubmitted.
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    buys = [f for f in led.read("fill") if f["side"] == "buy"]
    assert len(buys) == 1


# -- fractional is a separate check -------------------------------------------


def test_suite_runs_whole_share_and_fractional_separately(tmp_path):
    """A one-share probe does not prove the fractional path the strategy uses."""
    from qm import acceptance as acc
    b = bk.SimBroker(prices=pd.Series({"SPY": 500.0}), cash=50_000.0)
    out = acc.acceptance_suite(b, root=tmp_path, poll_attempts=1, poll_seconds=0)
    assert set(out) == {"whole-share", "fractional"}
    assert all(r.status == "pass" for r in out.values())
    led = Ledger(acc.INTEGRATION_VERSION, root=tmp_path)
    probes = {s.get("probe") for s in led.read("snapshot")}
    assert probes == {"whole-share", "fractional"}, "recorded independently"


def test_suite_skips_the_fractional_probe_if_whole_share_fails(tmp_path):
    from qm import acceptance as acc
    b = bk.SimBroker(prices=pd.Series({"SPY": 500.0}), not_tradable=("SPY",))
    out = acc.acceptance_suite(b, root=tmp_path, poll_attempts=1, poll_seconds=0)
    assert set(out) == {"whole-share"}
    assert out["whole-share"].status == "fail"


def test_fractional_probe_refuses_a_whole_share_only_asset(tmp_path):
    """Alpaca marks fractional eligibility per asset, so this must be checked."""
    from qm import acceptance as acc
    b = bk.SimBroker(prices=pd.Series({"BRK-A": 700_000.0}), cash=1e9,
                     whole_share_only=("BRK-A",))
    r = acc.integration_test(b, ticker="BRK-A", qty=0.01, root=tmp_path,
                             poll_attempts=1, poll_seconds=0, label="fractional")
    assert r.status == "fail"
    assert any("not fractionable" in f for f in r.findings)
