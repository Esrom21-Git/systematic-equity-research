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
