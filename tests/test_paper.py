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
    """Panel, prices, the month-end session, and a `now` just after it closed.

    `now` has to be past the session close or the timing gate blocks the cycle,
    which is the whole point of the gate: a selection made before the final
    session closes is a partial-month signal wearing a month-end label.
    """
    from qm import market_calendar as mcal
    from qm.features import build_panel
    panel = build_panel(px)
    panel = panel.join(naive_blend(panel))
    asof = panel.index.get_level_values("date").max()
    after_close = mcal.session_close(asof) + pd.Timedelta(hours=1)
    return panel, px, asof, after_close


def test_full_cycle_runs_and_reconciles(cycle_inputs, tmp_path):
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=1_000_000.0)
    r = cy.run_cycle("equal_weight", panel, px, asof, broker,
                     root=tmp_path, now=after_close)
    assert r.signals > 0 and r.orders > 0 and r.fills == r.orders
    assert r.reconciliation["mismatched"] == 0
    assert Ledger("equal_weight-v1", root=tmp_path).verify() == []


def test_signal_is_recorded_before_any_order(cycle_inputs, tmp_path):
    """The decision must be durable before anything acts on it.

    Without this, a crash mid-cycle would let the record be rewritten to match
    whatever happened to fill, and the forward evidence would be worthless.
    """
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=1_000_000.0)
    cy.run_cycle("equal_weight", panel, px, asof, broker,
                 root=tmp_path, now=after_close)
    records = Ledger("equal_weight-v1", root=tmp_path).read()
    signal_seq = next(r["seq"] for r in records if r["kind"] == "signal")
    order_seqs = [r["seq"] for r in records if r["kind"] == "order"]
    fill_seqs = [r["seq"] for r in records if r["kind"] == "fill"]
    assert order_seqs and fill_seqs
    assert signal_seq < min(order_seqs) < min(fill_seqs)


def test_signal_records_the_data_it_was_computed_from(cycle_inputs, tmp_path):
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=1_000_000.0)
    cy.run_cycle("equal_weight", panel, px, asof, broker,
                 root=tmp_path, now=after_close)
    signal = Ledger("equal_weight-v1", root=tmp_path).read("signal")[0]
    assert signal["data"]["last_date"] <= str(asof.date()), (
        "the fingerprint must not include prices after the selection date")
    assert signal["n_names"] == len(signal["weights"])


def test_rerunning_a_cycle_does_not_double_the_book(cycle_inputs, tmp_path):
    """Re-running the same cycle must be a no-op, not a second round of buying."""
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    first = bk.SimBroker(prices=prices, cash=1_000_000.0)
    cy.run_cycle("equal_weight", panel, px, asof, first, root=tmp_path,
                 now=after_close)
    led = Ledger("equal_weight-v1", root=tmp_path)
    before = led.positions()

    second = bk.SimBroker(prices=prices, cash=1_000_000.0)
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
    led = Ledger("equal_weight-v1", root=tmp_path)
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
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=1_000_000.0)
    before_close = after_close - pd.Timedelta(hours=3)
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=before_close)
    assert r.orders == 0 and r.fills == 0
    assert any("not complete" in i for i in r.incidents)
    led = Ledger("equal_weight-v1", root=tmp_path)
    assert led.read("order") == [] and led.read("fill") == []
    assert led.read("incident"), "the block must be recorded, not merely returned"


# -- per-asset tradability (item 3) --------------------------------------------


def test_untradable_names_are_excluded_loudly_and_weights_renormalised(cycle_inputs, tmp_path):
    panel, px, asof, after_close = cycle_inputs
    prices = px.loc[asof].dropna()
    blocked = sorted(prices.index)[:3]
    broker = bk.SimBroker(prices=prices, cash=1_000_000.0, not_tradable=tuple(blocked))
    r = cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path,
                     now=after_close)
    assert any("not tradable" in i for i in r.incidents)
    assert not set(blocked) & set(r.snapshot["positions"]), "excluded names must not be held"
    # Weights are renormalised over what remains, so cash is still deployed.
    assert r.snapshot["cash"] < 1_000_000.0 * 0.02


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
    flaky = bk.SimBroker(prices=prices, cash=1_000_000.0,
                         drop_after_accept=(victim,))
    cy.run_cycle("equal_weight", panel, px, asof, flaky, root=tmp_path, now=after_close)
    led = Ledger("equal_weight-v1", root=tmp_path)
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
    broker = bk.SimBroker(prices=prices, cash=1_000_000.0)
    cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path, now=after_close)
    led = Ledger("equal_weight-v1", root=tmp_path)
    before = led.positions()
    cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path, now=after_close)
    pd.testing.assert_series_equal(led.positions(), before)


# -- independent attestation ---------------------------------------------------


def test_selection_is_attested_against_an_independent_clock(cycle_inputs, tmp_path):
    """Our sequence numbers only order writes in our own file.

    The attestation records the selection's content hash together with the venue's
    server time, read before any order is submitted, so a third party can check that
    the selection existed before the venue saw an order.
    """
    panel, px, asof, after_close = cycle_inputs
    broker = bk.SimBroker(prices=px.loc[asof].dropna(), cash=1_000_000.0,
                          now=after_close)
    cy.run_cycle("equal_weight", panel, px, asof, broker, root=tmp_path, now=after_close)
    led = Ledger("equal_weight-v1", root=tmp_path)
    signal = led.read("signal")[0]
    att = led.read("attestation")[0]
    assert att["digest"] == signal["digest"], "the hash must cover the recorded selection"
    assert att["broker_time_before_orders"] == str(after_close)
    assert att["seq"] < min(r["seq"] for r in led.read("order"))
    # The digest must not leak the holdings it commits to.
    assert not any(t in att["digest"] for t in list(signal["weights"])[:3])


def test_digest_changes_if_the_selection_changes():
    a = cy.signal_digest({"weights": {"AAA": 0.5, "BBB": 0.5}})
    b = cy.signal_digest({"weights": {"AAA": 0.6, "BBB": 0.4}})
    assert a != b
    assert a == cy.signal_digest({"weights": {"BBB": 0.5, "AAA": 0.5}}), "order-independent"
