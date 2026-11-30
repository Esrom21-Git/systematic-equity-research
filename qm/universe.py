"""Point-in-time S&P 500 membership, to avoid survivorship bias.

Data: fja05680/sp500 `sp500_ticker_start_end.csv` (MIT), vendored in qm/vendor/.
Each row is one membership spell: ticker, start_date, end_date (blank = still a member).
"""

from __future__ import annotations

from importlib import resources

import pandas as pd


def _norm(t: str) -> str:
    return t.strip().upper().replace(".", "-")


def membership_spells() -> pd.DataFrame:
    with resources.files("qm.vendor").joinpath("sp500_ticker_start_end.csv").open() as f:
        df = pd.read_csv(f, parse_dates=["start_date", "end_date"])
    df["ticker"] = df["ticker"].map(_norm)
    return df


def ever_members(since: str | pd.Timestamp) -> list[str]:
    """Every ticker that was in the index at any point on or after `since`."""
    s = membership_spells()
    since = pd.Timestamp(since)
    alive = s["end_date"].isna() | (s["end_date"] >= since)
    return sorted(s.loc[alive, "ticker"].unique())


def membership_mask(dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Boolean frame (dates x tickers): True if the ticker was a member on that date."""
    s = membership_spells()
    s = s[s["ticker"].isin(tickers)]
    mask = pd.DataFrame(False, index=dates, columns=tickers)
    for row in s.itertuples(index=False):
        end = row.end_date if pd.notna(row.end_date) else pd.Timestamp.max
        mask.loc[(dates >= row.start_date) & (dates < end), row.ticker] = True
    return mask


def coverage(dates: pd.DatetimeIndex, have_prices: set[str]) -> pd.Series:
    """Per date: share of that date's members we have prices for (1.0 = no survivorship gap)."""
    s = membership_spells()
    out = {}
    for d in dates:
        live = s[(s["start_date"] <= d) & (s["end_date"].isna() | (s["end_date"] > d))]
        members = set(live["ticker"])
        out[d] = len(members & have_prices) / max(1, len(members))
    return pd.Series(out, name="coverage")
