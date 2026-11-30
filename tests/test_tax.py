"""Capital gains tax on realised gains.

The headline claim this layer exists to test: a monthly-rebalanced concentrated book
realises its gains short-term, while the equal-weight benchmark defers almost
everything, so comparing the two pre-tax flatters the active strategy.
"""

import pandas as pd
import pytest

from qm import backtest as bt
from qm.backtest import _TaxBook
from qm.config import ResearchConfig, TaxConfig
from qm.features import build_panel

TAXED = TaxConfig(short_rate=0.35, long_rate=0.15)


# -- lot accounting ------------------------------------------------------------


def test_short_term_gain_pays_the_short_rate():
    book = _TaxBook(TAXED)
    assert book.rebalance(pd.Series({"A": 1.0}), nav=1.0) == 0.0  # buying realises nothing
    book.accrue(pd.Series({"A": 0.5}))  # +50%, one month held
    tax_fraction = book.rebalance(pd.Series(dtype=float), nav=1.5)  # sell everything
    assert book.tax_paid == pytest.approx(0.5 * 0.35)
    assert tax_fraction == pytest.approx(0.5 * 0.35 / 1.5)
    assert book.short_gain == pytest.approx(0.5) and book.long_gain == pytest.approx(0.0)


def test_gain_held_over_a_year_pays_the_long_rate():
    book = _TaxBook(TAXED)
    book.rebalance(pd.Series({"A": 1.0}), nav=1.0)
    for _ in range(12):
        book.accrue(pd.Series({"A": 0.0}))
    book.accrue(pd.Series({"A": 0.5}))  # 13 months held, then +50%
    book.rebalance(pd.Series(dtype=float), nav=1.5)
    assert book.tax_paid == pytest.approx(0.5 * 0.15)
    assert book.long_gain == pytest.approx(0.5) and book.short_gain == pytest.approx(0.0)


def test_losses_carry_forward_and_offset_later_gains():
    book = _TaxBook(TAXED)
    book.rebalance(pd.Series({"A": 1.0}), nav=1.0)
    book.accrue(pd.Series({"A": -0.5}))
    book.rebalance(pd.Series(dtype=float), nav=0.5)  # realise a 0.5 loss
    assert book.tax_paid == 0.0
    assert book.carry_forward == pytest.approx(0.5)

    book.rebalance(pd.Series({"B": 1.0}), nav=0.5)
    book.accrue(pd.Series({"B": 1.0}))  # +100%, a 0.5 gain
    book.rebalance(pd.Series(dtype=float), nav=1.0)
    assert book.tax_paid == 0.0, "the carried loss should wipe out this gain"
    assert book.carry_forward == pytest.approx(0.0)


def test_holding_an_unchanged_book_realises_nothing():
    book = _TaxBook(TAXED)
    target = pd.Series({"A": 0.5, "B": 0.5})
    book.rebalance(target, nav=1.0)
    book.accrue(pd.Series({"A": 0.2, "B": 0.2}))
    book.rebalance(target, nav=1.2)  # same weights, so nothing is sold
    assert book.tax_paid == 0.0
    assert book.deferred_gain == pytest.approx(0.2, abs=1e-9)


# -- integration with the backtest --------------------------------------------


def test_zero_rates_change_nothing(px):
    """The default must be exactly the old behaviour, to the last bit."""
    panel = build_panel(px)
    plain = bt.backtest(panel, panel["mom_12_1"])
    zero = bt.backtest(panel, panel["mom_12_1"], tax=TaxConfig())
    pd.testing.assert_series_equal(plain, zero, check_names=False)


def test_tax_reduces_returns(px):
    panel = build_panel(px)
    pre = bt.backtest(panel, panel["mom_12_1"])
    post = bt.backtest(panel, panel["mom_12_1"], tax=TAXED)
    assert (post <= pre + 1e-12).all()
    assert post.sum() < pre.sum()
    assert post.attrs["tax_paid"] > 0


def test_turnover_decides_who_pays(px):
    """The structural point: rebalancing monthly pays tax the benchmark defers."""
    panel = build_panel(px)
    active = bt.backtest(panel, panel["mom_12_1"], tax=TAXED)
    bench = bt.equal_weight(panel, tax=TAXED)
    assert active.attrs["tax_paid"] > bench.attrs["tax_paid"]
    # The benchmark's gains are mostly still unrealised; the active book paid as it went.
    assert bench.attrs["deferred_gain"] > 0


def test_most_active_gains_are_short_term(px):
    panel = build_panel(px)
    r = bt.backtest(panel, panel["mom_12_1"], tax=TAXED)
    short, long_ = r.attrs["short_gain"], r.attrs["long_gain"]
    assert short > long_, "a monthly strategy should realise mostly short-term gains"


def test_summarize_reports_tax_only_when_modelled(px):
    panel = build_panel(px)
    plain = bt.summarize(bt.backtest(panel, panel["mom_12_1"]), "x")
    taxed = bt.summarize(bt.backtest(panel, panel["mom_12_1"], tax=TAXED), "x")
    assert "tax_paid" not in plain
    assert "tax_paid" in taxed and "deferred" in taxed


def test_config_exposes_tax_and_defaults_to_off():
    assert not ResearchConfig().tax().active
    assert ResearchConfig(tax_short=0.35).tax().active
    assert ResearchConfig(tax_short=0.35).tax().short_rate == 0.35


# -- eligibility and vanishing holdings ---------------------------------------
#
# On the real 10-year data neither of these fires: names are either fully present
# or fully absent, so the strategy and benchmark eligibility sets coincide exactly
# and no held name ever leaves mid-hold. These tests construct the pathological
# panel anyway, so a future data source that returns partial history is caught
# loudly instead of quietly changing the numbers.


def _toy_panel(months=6, tickers=("A", "B", "C", "D")):
    dates = pd.date_range("2024-01-31", periods=months, freq="ME")
    idx = pd.MultiIndex.from_product([dates, list(tickers)], names=["date", "ticker"])
    n = len(idx)
    # Returns vary by ticker, so dropping a name actually moves the equal-weight mean;
    # a constant return would make the universe-forcing test unable to detect anything.
    panel = pd.DataFrame({
        "fwd_ret": [0.01 * (1 + i % len(tickers)) for i in range(n)],
        "price": [100.0] * n,
        "score": [float(i % len(tickers)) for i in range(n)],
    }, index=idx)
    return panel


def test_eligibility_requires_price_return_and_score():
    panel = _toy_panel()
    rows = bt.eligible(panel, panel["score"])
    assert len(rows) == len(panel)
    holed = panel.copy()
    holed.iloc[3, holed.columns.get_loc("fwd_ret")] = float("nan")
    assert len(bt.eligible(holed, holed["score"])) == len(panel) - 1


def test_max_price_filter_applies_to_eligibility():
    panel = _toy_panel()
    panel.loc[panel.index[0], "price"] = 500.0
    assert len(bt.eligible(panel, panel["score"], max_price=200.0)) == len(panel) - 1


def test_vanishing_holding_is_counted_not_silently_dropped():
    """A held name that leaves the eligible set must be surfaced."""
    panel = _toy_panel(months=4)
    # Drop ticker D entirely after the first month; it is the top score (3.0).
    keep = ~((panel.index.get_level_values("ticker") == "D")
             & (panel.index.get_level_values("date") > panel.index[0][0]))
    holed = panel[keep]
    r = bt.backtest(holed, holed["score"], top_frac=0.5)
    assert r.attrs["vanished_positions"] >= 1, "the disappearance must be counted"
    assert r.attrs["vanished_weight"] > 0
    assert "vanished" in bt.summarize(r, "x")


def test_no_vanishing_when_the_panel_is_complete():
    panel = _toy_panel()
    r = bt.backtest(panel, panel["score"], top_frac=0.5)
    assert r.attrs["vanished_positions"] == 0
    assert "vanished" not in bt.summarize(r, "x")


def test_benchmark_can_be_forced_onto_the_strategy_universe():
    """Same names, same months, or the comparison is not like for like."""
    panel = _toy_panel()
    panel.loc[panel.index[0], "price"] = 500.0  # excluded from the strategy by price
    rows = bt.eligible(panel, panel["score"], max_price=200.0)
    forced = bt.equal_weight(panel, universe=rows)
    unforced = bt.equal_weight(panel)
    assert len(forced) == rows.index.get_level_values("date").nunique()
    assert not forced.equals(unforced), "forcing the universe must actually change it"
