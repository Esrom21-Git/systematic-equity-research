"""Point-in-time S&P 500 membership, to avoid survivorship bias.

Data: fja05680/sp500 `sp500_ticker_start_end.csv` (MIT), vendored in qm/vendor/.
Each row is one membership spell: ticker, start_date, end_date (blank = still a member).
"""

from __future__ import annotations

from importlib import resources

import pandas as pd

from .corporate_actions import RENAMES


def _norm(t: str) -> str:
    return t.strip().upper().replace(".", "-")


def membership_spells(canonical: bool = True) -> pd.DataFrame:
    """Membership spells, by default under each company's current symbol.

    A renamed company appears in the raw file twice -- United Technologies as UTX
    until 2020 and as RTX after -- which would make the strategy sell a position it
    actually kept: a UTX holder received RTX shares, so the position transferred
    rather than vanished. Canonicalising collapses the pair into one continuous name
    so no artificial exit is ever created. `canonical=False` returns the raw file,
    which is what the rename table is verified against.
    """
    with resources.files("qm.vendor").joinpath("sp500_ticker_start_end.csv").open() as f:
        df = pd.read_csv(f, parse_dates=["start_date", "end_date"])
    df["ticker"] = df["ticker"].map(_norm)
    if not canonical:
        return df
    df["ticker"] = df["ticker"].replace(RENAMES)
    return _merge_spells(df)


def _merge_spells(df: pd.DataFrame) -> pd.DataFrame:
    """Join spells of one ticker that touch or overlap, so a rename reads as one spell."""
    out = []
    for ticker, g in df.sort_values(["ticker", "start_date"]).groupby("ticker"):
        start = None
        end = None
        for row in g.itertuples(index=False):
            r_end = row.end_date if pd.notna(row.end_date) else pd.Timestamp.max
            if start is None:
                start, end = row.start_date, r_end
            elif row.start_date <= end + pd.Timedelta(days=10):
                end = max(end, r_end)
            else:
                out.append({"ticker": ticker, "start_date": start, "end_date": end})
                start, end = row.start_date, r_end
        if start is not None:
            out.append({"ticker": ticker, "start_date": start, "end_date": end})
    res = pd.DataFrame(out)
    res["end_date"] = res["end_date"].replace(pd.Timestamp.max, pd.NaT)
    return res


def ever_members(since: str | pd.Timestamp) -> list[str]:
    """Every ticker that was in the index at any point on or after `since`."""
    s = membership_spells()
    since = pd.Timestamp(since)
    alive = s["end_date"].isna() | (s["end_date"] >= since)
    return sorted(s.loc[alive, "ticker"].unique())


def members_on(session: pd.Timestamp) -> list[str]:
    """Expected names independently of which symbols the price feed returned."""
    s = membership_spells()
    active = (s["start_date"] <= session) & (s["end_date"].isna() | (session < s["end_date"]))
    return sorted(s.loc[active, "ticker"].unique())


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
