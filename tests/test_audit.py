"""Data audit. These tests exist because the first version of the split check was wrong.

It blocked whenever a one-day move landed near a round split ratio, which condemned
the March 2020 oil crash (OXY -52%, APA -54%) as unadjusted 2:1 splits. The fix is to
test whether the move retraces: a split never does, a crash usually partly does. These
tests pin that distinction down so it cannot regress.
"""

import numpy as np
import pandas as pd

from qm import audit as au
from qm.data import close_matrix, demo_ohlcv


def _long(px: pd.DataFrame) -> pd.DataFrame:
    """Wide closes -> the long OHLCV shape the audit expects."""
    out = px.stack().rename("close").reset_index()
    out.columns = ["date", "ticker", "close"]
    for col in ("open", "high", "low"):
        out[col] = out["close"]
    out["volume"] = 1e6
    return out


def _flat_series(n=80, price=100.0):
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.Series(price, index=idx, dtype=float)


def test_clean_prices_produce_no_jump_findings():
    px = _flat_series().to_frame("AAA")
    report = au.AuditReport()
    au.audit_adjustment(report, _long(px))
    assert report.stats["suspicious_jumps"] == 0
    assert not report.blocking and not report.warnings


def test_unadjusted_split_is_flagged_but_never_blocks():
    """Halve the price permanently: a 2:1 split that does not retrace."""
    s = _flat_series()
    s.iloc[40:] = 50.0
    report = au.AuditReport()
    au.audit_adjustment(report, _long(s.to_frame("AAA")))
    likely = report.tables["likely_unadjusted_splits"]
    assert len(likely) == 1
    assert likely.iloc[0]["near_split_ratio"] == "2:1"
    assert report.warnings, "an unadjusted split must be reported"
    assert not report.blocking, "but it must not block; a human confirms corporate actions"


def test_crash_that_retraces_is_not_called_a_split():
    """A -50% day that rebounds is a price move, not a corporate action.

    This is the March 2020 energy pattern that the first version of this check
    wrongly condemned.
    """
    s = _flat_series()
    s.iloc[40] = 50.0          # -50% in one session
    s.iloc[41:] = 85.0         # rebounds most of the way, so the move retraces
    report = au.AuditReport()
    au.audit_adjustment(report, _long(s.to_frame("AAA")))
    assert len(report.tables["likely_unadjusted_splits"]) == 0
    assert not report.blocking


def test_membership_spells_are_coherent():
    """The vendored point-in-time universe must not contradict itself."""
    report = au.AuditReport()
    au.audit_membership(report)
    assert not report.blocking, report.blocking
    assert report.stats["spells"] > 1000


def test_sampling_cannot_block_on_coverage():
    """A partial universe has low coverage by construction; that is not a finding."""
    px = close_matrix(demo_ohlcv(n_stocks=5, years=3))
    full = au.AuditReport()
    au.audit_survivorship(full, px, sampled=False)
    sampled = au.AuditReport()
    au.audit_survivorship(sampled, px, sampled=True)
    assert full.blocking, "a real run with 0% coverage must block"
    assert not sampled.blocking, "a sampled run must not"


def test_missing_prices_are_never_treated_as_zero():
    """A gap must stay NaN. A flat series would make every return zero by
    construction, so this uses a moving price and inserts the gap into it."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=80)
    s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80))), index=idx)
    s.iloc[30:40] = np.nan
    report = au.AuditReport()
    au.audit_missing_returns(report, s.to_frame("AAA"))
    assert report.stats["missing_price_cells"] == 10
    assert report.stats["exact_zero_returns"] == 0, "a gap must not become a zero return"
    assert len(report.tables["interior_gaps"]) == 1


def test_verdict_escalates_with_severity():
    clean, warned, blocked = au.AuditReport(), au.AuditReport(), au.AuditReport()
    warned.warn("x")
    blocked.block("y")
    blocked.warn("x")
    for r, expected in ((clean, "CLEAN"), (warned, "PRELIMINARY"), (blocked, "BLOCKED")):
        r.verdict = ("BLOCKED" if r.blocking else "PRELIMINARY" if r.warnings else "CLEAN")
        assert r.verdict == expected


def test_report_formats_without_crashing_on_an_empty_audit():
    text = au.format_report(au.AuditReport())
    assert "Data audit verdict" in text
