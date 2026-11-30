"""Symbol changes, and an explicit record of the history we cannot recover.

The free data source returns nothing for 115 of the 721 tickers that were S&P 500
members in the last decade. Those absences are not one thing, and treating them as
one thing is how survivorship bias gets smuggled in:

- A **rename** is one legal entity changing ticker. Its returns continue
  uninterrupted, so the new symbol's history legitimately covers the old symbol's
  membership months. These are recoverable, and `RENAMES` holds the verified ones.
- An **acquisition** is two entities. The acquirer's history must never stand in for
  the target's: the target's final return is the deal consideration, not whatever the
  acquirer did next. Substituting it would replace a company's real membership
  returns with a different company's. These are *not* recoverable here.
- A **failure** (SIVB, FRC) ends near zero. That return is exactly the downside a
  long-only strategy would have taken, and its absence flatters every result.

How RENAMES was verified. Candidates were proposed from corporate history, then
tested against our own point-in-time membership rather than against prices: if two
symbols were S&P 500 members at the same time they are different companies, so the
mapping is rejected. A rename shows the new spell beginning the same day the old one
ends. All 18 entries below passed with a 0-day handoff.

An earlier attempt verified candidates by asking whether the new symbol had price
history covering the old symbol's membership period. That test is useless -- every
large acquirer has long history -- and it wrongly accepted PXD->XOM, WFM->AMZN,
ATVI->MSFT and CERN->ORCL. The membership-overlap test replaces it, and
`tests/test_corporate_actions.py` re-checks the invariant so the table cannot rot.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

# Verified symbol changes of one continuing company: old -> current symbol.
# Every entry had its new membership spell start the same day the old one ended.
RENAMES: dict[str, str] = {
    "ABC": "COR",     # AmerisourceBergen -> Cencora
    "ANTM": "ELV",    # Anthem -> Elevance Health
    "ARNC": "HWM",    # Arconic Inc -> Howmet Aerospace
    "BLL": "BALL",    # Ball Corporation ticker change
    "CDAY": "DAY",    # Ceridian -> Dayforce
    "COG": "CTRA",    # Cabot Oil & Gas -> Coterra Energy
    "CTL": "LUMN",    # CenturyLink -> Lumen Technologies
    "FLT": "CPAY",    # FleetCor -> Corpay
    "HRS": "LHX",     # Harris -> L3Harris Technologies
    "JEC": "J",       # Jacobs Engineering -> Jacobs Solutions
    "MYL": "VTRS",    # Mylan -> Viatris
    "NLOK": "GEN",    # NortonLifeLock -> Gen Digital
    "PEAK": "DOC",    # Healthpeak Properties ticker change
    "PKI": "RVTY",    # PerkinElmer -> Revvity
    "RE": "EG",       # Everest Re -> Everest Group
    "TMK": "GL",      # Torchmark -> Globe Life
    "UTX": "RTX",     # United Technologies -> RTX
    "WLTW": "WTW",    # Willis Towers Watson ticker change
}

# Why each remaining absence cannot be fixed by a symbol mapping. Kept explicit so a
# later reader sees a documented gap rather than an unexplained hole. "acquired by X"
# means X's history is NOT a substitute; the missing figure is the deal consideration.
UNRECOVERABLE: dict[str, str] = {
    "SIVB": "bank failure 2023; terminal return near -100%, entirely missing",
    "FRC": "bank failure 2023; terminal return near -100%, entirely missing",
    "ABMD": "acquired by JNJ", "AET": "acquired by CVS", "AGN": "acquired by ABBV",
    "ALXN": "acquired by AZN", "ANDV": "acquired by MPC", "ATVI": "acquired by MSFT",
    "BCR": "acquired by BDX", "CELG": "acquired by BMY", "CERN": "acquired by ORCL",
    "COL": "acquired by RTX", "DRE": "acquired by PLD", "ESRX": "acquired by CI",
    "ETFC": "acquired by MS", "KORS": "renamed CPRI, but both were members at once",
    "LLL": "merged into LHX", "LLTC": "acquired by ADI", "LVLT": "acquired by CTL",
    "MXIM": "acquired by ADI", "MON": "acquired by Bayer", "NBL": "acquired by CVX",
    "PBCT": "acquired by MTB", "PXD": "acquired by XOM", "RHT": "acquired by IBM",
    "RTN": "merged into RTX", "STJ": "acquired by ABT", "TIF": "acquired by LVMH",
    "TSS": "acquired by GPN", "TWX": "acquired by AT&T, later WBD",
    "WCG": "acquired by CNC", "WFM": "acquired by AMZN", "XLNX": "acquired by AMD",
    "HCP": "renamed via PEAK then DOC; chain not continuous in the membership data",
    "SYMC": "renamed via NLOK then GEN; chain not continuous in the membership data",
    "FBHS": "renamed FBIN; new symbol has no membership spell to verify against",
    "HFC": "renamed DINO; new symbol has no membership spell to verify against",
    "TWTR": "taken private 2022; no post-deal public history",
}


def expand_requests(tickers: list[str]) -> list[str]:
    """Add the current symbol for any requested ticker that was later renamed."""
    extra = [RENAMES[t] for t in tickers if t in RENAMES]
    return sorted(set(tickers) | set(extra))


def apply_renames(ohlcv: pd.DataFrame, requested: list[str]) -> pd.DataFrame:
    """Fill a renamed ticker's history from its current symbol.

    Only fills a ticker that came back empty, and only from a verified rename, so a
    symbol that genuinely has its own data is never overwritten. Point-in-time
    masking keeps each symbol to its own membership spell, and the spells of a rename
    pair do not overlap by construction, so the company is never counted twice.
    """
    have = set(ohlcv["ticker"].unique())
    added = []
    for old in requested:
        new = RENAMES.get(old)
        if old in have or new is None or new not in have:
            continue
        rows = ohlcv[ohlcv["ticker"] == new].copy()
        rows["ticker"] = old
        added.append(rows)
        log.info("filled %s from its current symbol %s (%d bars)", old, new, len(rows))
    if not added:
        return ohlcv
    out = pd.concat([ohlcv, *added], ignore_index=True)
    log.info("recovered %d renamed tickers", len(added))
    return out.sort_values(["date", "ticker"], ignore_index=True)
