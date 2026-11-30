"""The rename table, re-verified from membership data rather than trusted.

This exists because the first version of the verification was wrong: it asked whether
the new symbol had price history covering the old symbol's membership period, which
every large acquirer does. That wrongly accepted PXD->XOM, WFM->AMZN, ATVI->MSFT and
CERN->ORCL, which would have replaced each target's real membership returns with its
acquirer's. The test below is the one that discriminates.
"""

import pandas as pd
import pytest

from qm.corporate_actions import (
    RENAMES,
    UNRECOVERABLE,
    apply_renames,
    expand_requests,
)
from qm.universe import membership_spells


@pytest.fixture(scope="module")
def spells():
    """Raw spells: canonicalised ones already have the renames collapsed, so they
    could not disprove a mapping."""
    return membership_spells(canonical=False)


def _spans(spells, ticker):
    g = spells[spells["ticker"] == ticker]
    return [(r.start_date, r.end_date if pd.notna(r.end_date) else pd.Timestamp.max)
            for r in g.itertuples(index=False)]


@pytest.mark.parametrize("old,new", sorted(RENAMES.items()))
def test_rename_pair_was_never_two_simultaneous_members(spells, old, new):
    """Two symbols in the index at the same time are two companies, not one renamed."""
    for a1, b1 in _spans(spells, old):
        for a2, b2 in _spans(spells, new):
            assert not (a2 < b1 and a1 < b2), (
                f"{old} and {new} overlap in the index, so {new} cannot be {old} renamed")


@pytest.mark.parametrize("old,new", sorted(RENAMES.items()))
def test_rename_hands_over_without_a_gap(spells, old, new):
    """A reticker shows the new spell starting as the old one ends."""
    old_end = max(b for _, b in _spans(spells, old))
    new_spans = _spans(spells, new)
    assert new_spans, f"{new} has no membership spell to verify against"
    gap = (min(a for a, _ in new_spans) - old_end).days
    assert -10 <= gap <= 400, f"{old}->{new} hands over after {gap} days, not a rename"


def test_known_acquisitions_are_not_in_the_rename_table():
    """Explicitly guard the four the broken test let through."""
    for old, wrong in (("PXD", "XOM"), ("WFM", "AMZN"), ("ATVI", "MSFT"),
                       ("CERN", "ORCL")):
        assert RENAMES.get(old) != wrong, f"{old}->{wrong} is an acquisition"
        assert old in UNRECOVERABLE, f"{old} must be recorded as unrecoverable"


def test_every_rename_target_is_a_different_symbol():
    for old, new in RENAMES.items():
        assert old != new, f"{old} maps to itself"


def test_renames_and_unrecoverable_do_not_overlap():
    assert not (set(RENAMES) & set(UNRECOVERABLE)), (
        "a ticker is either recoverable by rename or documented as missing, not both")


def test_bank_failures_are_recorded_as_missing_downside():
    """SIVB and FRC are the returns whose absence most flatters a long-only strategy."""
    for t in ("SIVB", "FRC"):
        assert t in UNRECOVERABLE
        assert "-100%" in UNRECOVERABLE[t]


def test_expand_requests_adds_current_symbols_only_when_needed():
    out = expand_requests(["AAPL", "ANTM"])
    assert "ELV" in out and "ANTM" in out and "AAPL" in out
    assert expand_requests(["AAPL"]) == ["AAPL"]


def _bars(ticker, n=5, price=10.0):
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"date": idx, "ticker": ticker, "open": price, "high": price,
                         "low": price, "close": price, "volume": 1.0})


def test_apply_renames_fills_an_empty_old_symbol():
    ohlcv = _bars("ELV", price=42.0)
    out = apply_renames(ohlcv, ["ANTM"])
    assert set(out["ticker"]) == {"ELV", "ANTM"}
    assert (out.loc[out["ticker"] == "ANTM", "close"] == 42.0).all()


def test_apply_renames_never_overwrites_a_symbol_that_has_its_own_data():
    ohlcv = pd.concat([_bars("ELV", price=42.0), _bars("ANTM", price=7.0)],
                      ignore_index=True)
    out = apply_renames(ohlcv, ["ANTM"])
    assert (out.loc[out["ticker"] == "ANTM", "close"] == 7.0).all()
    assert len(out) == len(ohlcv), "nothing should be added"


def test_apply_renames_is_a_no_op_without_the_current_symbol():
    ohlcv = _bars("AAPL")
    out = apply_renames(ohlcv, ["ANTM"])
    assert out.equals(ohlcv)
