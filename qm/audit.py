"""Data audit: establish what the data actually is before anyone measures performance.

This runs *before* the first real evaluation and deliberately reports nothing about
returns or Sharpe ratios. Its only job is to say how trustworthy the inputs are, so a
later result can be labelled honestly rather than defended afterwards.

Checks, in the order they can invalidate everything downstream:

1. Membership spells -- is the point-in-time universe itself coherent?
2. Download completeness -- which requested tickers came back, and which did not.
   A failed download and a real delisting look identical downstream, so they are
   counted separately and never merged.
3. Survivorship -- what share of each month's actual members we hold prices for.
4. Adjustment -- are dividends and splits applied? Unadjusted splits show up as
   impossible one-day returns, so we look for them directly.
5. Execution timing -- are the month-end dates real trading days, and does the label
   line up with the month it claims to cover?
6. Missing returns -- confirm gaps stay NaN and are never treated as zero.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import month_ends
from .universe import coverage, membership_spells

log = logging.getLogger(__name__)

# A one-day move this large is almost certainly a corporate action, not a price move.
SPLIT_RATIO_FLOOR = 1.5
# Common split ratios, for naming what an unadjusted jump probably is.
KNOWN_SPLITS = (2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0)


@dataclass
class AuditReport:
    verdict: str = "unknown"
    blocking: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    stats: dict[str, object] = field(default_factory=dict)

    def block(self, msg: str) -> None:
        self.blocking.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def note(self, msg: str) -> None:
        self.notes.append(msg)


def audit_membership(report: AuditReport) -> None:
    """Is the point-in-time universe coherent before we trust it for anything?"""
    s = membership_spells()
    report.stats["spells"] = len(s)
    report.stats["unique_tickers"] = int(s["ticker"].nunique())

    reversed_ = s[s["end_date"].notna() & (s["end_date"] < s["start_date"])]
    if len(reversed_):
        report.block(f"{len(reversed_)} membership spells end before they start")

    # Overlapping spells for one ticker would double-count it in a month.
    overlaps = 0
    for _, g in s.sort_values("start_date").groupby("ticker"):
        ends = g["end_date"].fillna(pd.Timestamp.max).to_numpy()
        starts = g["start_date"].to_numpy()
        overlaps += int((starts[1:] < ends[:-1]).sum())
    if overlaps:
        report.block(f"{overlaps} overlapping membership spells (a ticker counted twice)")

    # The S&P 500 should hold roughly 500 names at every point in time.
    dates = pd.date_range(s["start_date"].min(), pd.Timestamp.today(), freq="YS")
    counts = {}
    for d in dates:
        live = s[(s["start_date"] <= d) & (s["end_date"].isna() | (s["end_date"] > d))]
        counts[d.date()] = len(live)
    sizes = pd.Series(counts, name="members")
    report.tables["index_size_by_year"] = sizes.to_frame()
    off = sizes[(sizes < 480) | (sizes > 520)]
    if len(off):
        report.warn(f"index size outside 480-520 in {len(off)} sampled years "
                    f"(min {sizes.min()}, max {sizes.max()})")
    else:
        report.note(f"index size stayed in 480-520 across {len(sizes)} sampled years")


def audit_downloads(report: AuditReport, requested: list[str],
                    ohlcv: pd.DataFrame) -> None:
    """Which requested tickers came back, and are the absences delistings or failures?"""
    load = ohlcv.attrs.get("load_report", {})
    received = set(ohlcv["ticker"].unique())
    missing = sorted(set(requested) - received)
    report.stats["requested"] = len(requested)
    report.stats["received"] = len(received)
    report.stats["missing"] = len(missing)
    report.stats["source"] = load.get("source", "unknown")

    # Split the absences: a name that left the index is a plausible delisting; a name
    # still in the index today that returned nothing is a data failure.
    s = membership_spells()
    current = set(s.loc[s["end_date"].isna(), "ticker"])
    delisted_missing = [t for t in missing if t not in current]
    current_missing = [t for t in missing if t in current]

    report.tables["missing_tickers"] = pd.DataFrame({
        "ticker": missing,
        "kind": ["failed download (still in index)" if t in current
                 else "absent, left the index earlier" for t in missing],
    })
    if current_missing:
        report.block(f"{len(current_missing)} tickers are current index members but "
                     f"returned no data, which is a download failure, not a delisting: "
                     f"{', '.join(current_missing[:8])}")
    if delisted_missing:
        report.warn(f"{len(delisted_missing)} former members returned no data. These are "
                    f"the survivorship gap: their delisting returns are unmodelled, and "
                    f"the direction of that bias flatters any strategy")
    if load.get("thin_tickers"):
        report.warn(f"{len(load['thin_tickers'])} tickers have under 60 bars; too short "
                    f"to form a 12-month signal, so they enter as NaN not as zero")
    if load.get("rows_dropped_no_close"):
        report.note(f"{load['rows_dropped_no_close']} rows had no close price and were "
                    f"dropped; they are absent, not zero")


def audit_survivorship(report: AuditReport, px: pd.DataFrame,
                       sampled: bool = False,
                       evaluated: pd.DatetimeIndex | None = None) -> None:
    """What share of each month's real members do we actually hold prices for?

    `sampled=True` means only part of the universe was requested, so low coverage is
    an artefact of the sample and cannot block. The number is still reported, because
    a sample's coverage shape still shows whether absences cluster in the past.
    """
    all_months = month_ends(px)
    cov_all = coverage(all_months, set(px.columns))
    # Block on the months a strategy actually trades. The first year or so of the
    # price history is signal warmup that `build_panel` discards, so its coverage
    # cannot invalidate a result that never used it. Both are reported.
    cov = cov_all if evaluated is None else cov_all.reindex(evaluated).dropna()
    report.stats["coverage_min_all_months"] = float(cov_all.min())
    report.stats["evaluated_months"] = len(cov)
    report.tables["coverage_by_year"] = (
        cov_all.groupby(cov_all.index.year).agg(["min", "mean"]).round(3))
    report.stats["coverage_min"] = float(cov.min())
    report.stats["coverage_mean"] = float(cov.mean())
    report.stats["coverage_latest"] = float(cov.iloc[-1])

    if sampled:
        report.note(f"coverage is {cov.mean():.0%} because only part of the universe "
                    f"was requested; rerun without --limit before trusting any result")
    elif cov.min() < 0.80:
        report.block(f"price coverage of index members falls to {cov.min():.0%} "
                     f"in {cov.idxmin().date()}; below 80% the universe is not the index")
    elif cov.min() < 0.90:
        report.warn(f"price coverage dips to {cov.min():.0%} in {cov.idxmin().date()}; "
                    f"results from months under 90% should be called preliminary")
    else:
        report.note(f"price coverage never falls below {cov.min():.0%}")

    # Coverage that improves steadily towards the present is the signature of
    # survivorship bias: we hold today's winners and are missing yesterday's failures.
    early, late = cov.iloc[: len(cov) // 4].mean(), cov.iloc[-len(cov) // 4:].mean()
    if late - early > 0.05:
        report.warn(f"coverage rises from {early:.0%} early to {late:.0%} late, the "
                    f"signature of missing delisted names rather than missing data")


def audit_adjustment(report: AuditReport, ohlcv: pd.DataFrame) -> None:
    """Are splits adjusted away? Magnitude alone cannot tell -- reversal can.

    An earlier version of this check blocked whenever a one-day move landed near a
    round split ratio. That was wrong: the March 2020 oil crash put OXY at -52%,
    TRGP at -53% and APA at -54% in a single session, all of which look like 2:1
    splits by magnitude alone. A split, however, never reverses, while a crash
    usually retraces part of the move within days. So we test the reversal, and we
    never block on this check -- an unadjusted split is reported for a human to
    confirm against the issuer's corporate actions.
    """
    px = ohlcv.pivot(index="date", columns="ticker", values="close").sort_index()
    ratio = px / px.shift(1)
    rows = []
    for ticker in ratio.columns:
        r = ratio[ticker].dropna()
        if r.empty:
            continue
        for direction, series in (("up", r), ("down", 1 / r.replace(0, np.nan))):
            for date, value in series[series > SPLIT_RATIO_FLOOR].items():
                near = min(KNOWN_SPLITS, key=lambda k: abs(k - value))
                round_ratio = abs(near - value) < 0.15
                # How much of the move came back over the next three sessions?
                fwd = px[ticker].loc[date:].head(4)
                retrace = float("nan")
                if len(fwd) == 4 and fwd.iloc[0] != 0:
                    move = fwd.iloc[0] / px[ticker].shift(1).loc[date] - 1
                    after = fwd.iloc[-1] / fwd.iloc[0] - 1
                    if move != 0:
                        retrace = -after / move
                rows.append({
                    "ticker": ticker, "date": date, "direction": direction,
                    "ratio": round(float(value), 3),
                    "near_split_ratio": f"{near:g}:1" if round_ratio else "",
                    "retrace_3d": None if pd.isna(retrace) else round(retrace, 2),
                })
    table = pd.DataFrame(rows)
    report.tables["suspicious_jumps"] = table
    report.stats["suspicious_jumps"] = len(table)

    if not len(table):
        report.note(f"no one-day move exceeds {SPLIT_RATIO_FLOOR}x")
        return
    # A likely unadjusted split: near a round ratio AND essentially no retracement.
    likely = table[(table["near_split_ratio"] != "")
                   & (table["retrace_3d"].fillna(0) < 0.05)]
    report.stats["likely_unadjusted_splits"] = len(likely)
    report.tables["likely_unadjusted_splits"] = likely
    if len(likely):
        report.warn(f"{len(likely)} one-day moves sit near a round split ratio and do "
                    f"not retrace within three sessions; confirm each against the "
                    f"issuer's corporate actions before trusting those names")
    report.note(f"{len(table)} one-day moves exceed {SPLIT_RATIO_FLOOR}x; "
                f"{len(table) - len(likely)} retrace and so look like real price moves")


def audit_stale_tickers(report: AuditReport, px: pd.DataFrame) -> None:
    """Departed tickers that still have prices, which may be a different company.

    A ticker is recycled once its original issuer is gone: STI was SunTrust until
    2019, and the symbol now serves an unrelated company. Point-in-time masking keeps
    those later bars out of the panel, which is exactly why `--no-pit` is unsafe on
    real data rather than merely less rigorous.
    """
    spells = membership_spells()
    closed = {t: g["end_date"].max() for t, g in spells.groupby("ticker")
              if not g["end_date"].isna().any()}
    rows = []
    for ticker in px.columns:
        if ticker not in closed:
            continue
        last = px[ticker].last_valid_index()
        if last is not None and last > closed[ticker] + pd.DateOffset(months=6):
            rows.append({"ticker": ticker, "left_index": closed[ticker].date(),
                         "prices_until": last.date(),
                         "years_after": round((last - closed[ticker]).days / 365.25, 1)})
    cols = ["ticker", "left_index", "prices_until", "years_after"]
    table = (pd.DataFrame(rows).sort_values("years_after", ascending=False)
             if rows else pd.DataFrame(columns=cols))
    report.tables["stale_or_reused_tickers"] = table
    report.stats["stale_or_reused_tickers"] = len(table)
    if len(table):
        report.warn(f"{len(table)} departed tickers still carry prices 6+ months after "
                    f"leaving the index; some symbols have been reassigned to other "
                    f"companies. Point-in-time masking excludes these, so --no-pit must "
                    f"not be used for any real-data result")


def audit_timing(report: AuditReport, px: pd.DataFrame) -> None:
    """Month-end dates must be real trading days, and labels must match their month."""
    dates = month_ends(px)
    report.stats["month_ends"] = len(dates)
    not_trading = [d for d in dates if d not in px.index]
    if not_trading:
        report.block(f"{len(not_trading)} month-end dates are not trading days in the "
                     f"price index, so the portfolio forms on a day with no close")

    # month_ends takes the last available bar per calendar month. If a month's last
    # bar is far from its true month end, that month's data is incomplete.
    stale = []
    for d in dates:
        true_end = d + pd.offsets.MonthEnd(0)
        gap = len(pd.bdate_range(d, true_end)) - 1
        if gap > 3:
            stale.append({"month_end_used": d.date(), "calendar_end": true_end.date(),
                          "business_days_short": gap})
    report.tables["stale_month_ends"] = pd.DataFrame(stale)
    if stale:
        report.warn(f"{len(stale)} months end more than 3 business days before the "
                    f"calendar month end, so those months are missing bars")

    gaps = pd.Series(px.index).diff().dt.days.dropna()
    big = gaps[gaps > 7]
    report.stats["max_gap_days"] = int(gaps.max()) if len(gaps) else 0
    if len(big):
        report.warn(f"{len(big)} gaps longer than a week in the trading calendar "
                    f"(largest {int(big.max())} days); check for missing history")


def audit_missing_returns(report: AuditReport, px: pd.DataFrame) -> None:
    """A missing price must stay NaN. Treating it as a zero return invents performance."""
    rets = px.pct_change(fill_method=None)
    report.stats["price_cells"] = int(px.size)
    report.stats["missing_price_cells"] = int(px.isna().sum().sum())
    report.stats["missing_share"] = round(float(px.isna().mean().mean()), 4)

    exact_zero = int((rets == 0).sum().sum())
    report.stats["exact_zero_returns"] = exact_zero
    if exact_zero > 0.01 * rets.notna().sum().sum():
        report.warn(f"{exact_zero} returns are exactly zero (>1% of observations), "
                    f"which can mean a stale or forward-filled price rather than a flat day")

    # A price that reappears after a gap would make one return span the whole gap.
    resurrected = []
    for ticker in px.columns:
        v = px[ticker]
        first, last = v.first_valid_index(), v.last_valid_index()
        if first is None:
            continue
        inner = v.loc[first:last]
        if inner.isna().any():
            runs = inner.isna().astype(int).groupby(inner.notna().cumsum()).sum()
            worst = int(runs.max())
            if worst >= 5:
                resurrected.append({"ticker": ticker, "longest_inner_gap_days": worst})
    report.tables["interior_gaps"] = pd.DataFrame(resurrected)
    if resurrected:
        report.warn(f"{len(resurrected)} tickers have interior gaps of 5+ days; the "
                    f"return across such a gap spans the whole gap, not one day")


def run_audit(requested: list[str], ohlcv: pd.DataFrame, px: pd.DataFrame,
              synthetic: bool = False, sampled: bool = False,
              evaluated: pd.DatetimeIndex | None = None) -> AuditReport:
    """`synthetic=True` skips the checks that compare tickers against real index
    membership, which is meaningless for generated data, and says so rather than
    reporting a coverage failure that is an artefact of the test fixture."""
    report = AuditReport()
    audit_membership(report)
    if synthetic:
        report.note("synthetic tickers are not index members, so the download, "
                    "survivorship and coverage checks are skipped as meaningless here")
    else:
        audit_downloads(report, requested, ohlcv)
        audit_survivorship(report, px, sampled=sampled, evaluated=evaluated)
    audit_adjustment(report, ohlcv)
    if not synthetic:
        audit_stale_tickers(report, px)
    audit_timing(report, px)
    audit_missing_returns(report, px)
    report.verdict = ("BLOCKED" if report.blocking
                      else "PRELIMINARY" if report.warnings
                      else "CLEAN")
    return report


def format_report(report: AuditReport) -> str:
    out = [f"Data audit verdict: {report.verdict}", ""]
    if report.verdict == "BLOCKED":
        out.append("Do not evaluate performance until the blocking items are resolved.")
    elif report.verdict == "PRELIMINARY":
        out.append("Any result from this data must be labelled preliminary, with the "
                   "warnings below stated alongside it.")
    out.append("")
    for label, items in (("BLOCKING", report.blocking), ("WARNINGS", report.warnings),
                         ("NOTES", report.notes)):
        if items:
            out.append(f"{label}:")
            out += [f"  - {m}" for m in items]
            out.append("")
    out.append("Measurements:")
    for k, v in report.stats.items():
        out.append(f"  {k}: {v}")
    return chr(10).join(out)
