"""Monthly long-only backtest with turnover costs and, optionally, capital gains tax.

Scores observed at month-end t buy at t's close and earn the t -> t+1 return.
Costs: `cost_bps` per unit of one-way turnover, charged when the book changes.

Tax matters here more than it does for most strategies. Rebalancing a concentrated
book every month realises gains almost entirely inside the one-year mark, so in a
taxable account they are short-term and taxed as ordinary income, while the
equal-weight benchmark this is measured against defers nearly all of its gains
indefinitely. Comparing the two pre-tax flatters the active strategy. Pass a
`TaxConfig` to see the gap after tax; the default (`None`) leaves behaviour unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats
from .config import TaxConfig


class _TaxBook:
    """Cost basis and holding period per holding, so realised gains can be taxed.

    The approximations, stated plainly rather than buried:

    - One averaged lot per ticker, not FIFO lots. Adding to a position blends its
      holding period instead of opening a second lot, so the short/long split is
      approximate for positions that are topped up. For a monthly strategy almost
      everything realises short-term anyway, so the error is small.
    - Capital losses offset gains in the same month and otherwise carry forward
      indefinitely, offsetting short-term gains first because they are taxed higher.
      That is roughly US treatment for an investor with no gains elsewhere.
    - Tax is charged in the month the gain is realised, not in the April it is
      actually due. This overstates the drag slightly by ignoring the float.
    - Gains still unrealised when the run ends are reported by `deferred_gain`,
      not charged. A buy-and-hold benchmark carries a large deferred liability;
      an active strategy carries almost none, having paid as it went.
    """

    def __init__(self, cfg: TaxConfig) -> None:
        self.cfg = cfg
        self.value: dict[str, float] = {}
        self.basis: dict[str, float] = {}
        self.months_held: dict[str, float] = {}
        self.carry_forward = 0.0  # unused capital losses, in portfolio currency
        self.tax_paid = 0.0
        self.short_gain = 0.0
        self.long_gain = 0.0

    def rebalance(self, target_weights: pd.Series, nav: float) -> float:
        """Move the book to `target_weights`; return tax owed as a fraction of nav."""
        target = {t: float(w) * nav for t, w in target_weights.items()}
        realised_short = realised_long = 0.0

        for ticker in set(self.value) | set(target):
            held = self.value.get(ticker, 0.0)
            want = target.get(ticker, 0.0)
            if want < held - 1e-15:  # selling: realise a share of the gain
                sold_fraction = (held - want) / held
                gain = sold_fraction * (held - self.basis.get(ticker, 0.0))
                if self.months_held.get(ticker, 0.0) >= self.cfg.long_term_months:
                    realised_long += gain
                else:
                    realised_short += gain
                self.basis[ticker] = self.basis.get(ticker, 0.0) * (1 - sold_fraction)
            elif want > held + 1e-15:  # buying: blend the holding period
                if want > 0:
                    self.months_held[ticker] = (
                        held * self.months_held.get(ticker, 0.0) / want)
                self.basis[ticker] = self.basis.get(ticker, 0.0) + (want - held)
            self.value[ticker] = want

        for ticker in [t for t, v in self.value.items() if v <= 1e-15]:
            del self.value[ticker]
            self.basis.pop(ticker, None)
            self.months_held.pop(ticker, None)

        self.short_gain += realised_short
        self.long_gain += realised_long
        tax = self._apply(realised_short, realised_long)
        self.tax_paid += tax
        return tax / nav if nav > 0 else 0.0

    def _apply(self, short: float, long_: float) -> float:
        """Net losses against gains, carry the rest forward, return tax owed."""
        for bucket in ("short", "long"):
            amount = short if bucket == "short" else long_
            if amount > 0 and self.carry_forward > 0:  # losses offset gains
                used = min(self.carry_forward, amount)
                amount -= used
                self.carry_forward -= used
            if amount < 0:  # a fresh loss becomes carry-forward
                self.carry_forward += -amount
                amount = 0.0
            if bucket == "short":
                short = amount
            else:
                long_ = amount
        return short * self.cfg.short_rate + long_ * self.cfg.long_rate

    def accrue(self, returns: pd.Series) -> None:
        """Let the month's returns run through the book and age every holding."""
        for ticker in list(self.value):
            self.value[ticker] *= 1 + float(returns.get(ticker, 0.0))
            self.months_held[ticker] = self.months_held.get(ticker, 0.0) + 1

    @property
    def deferred_gain(self) -> float:
        """Gain still unrealised, i.e. tax deferred rather than avoided."""
        return sum(self.value.values()) - sum(self.basis.values())


def backtest(panel: pd.DataFrame, score: pd.Series, top_frac: float = 0.10,
             cost_bps: float = 10.0, max_price: float | None = None,
             tax: TaxConfig | None = None) -> pd.Series:
    df = panel[["fwd_ret", "price"]].join(score.rename("score"), how="inner").dropna()
    if max_price is not None:
        df = df[df["price"] < max_price]
    rets: dict[pd.Timestamp, float] = {}
    turnovers: list[float] = []
    prev = pd.Series(dtype=float)
    book = _TaxBook(tax) if tax is not None else None
    nav = 1.0
    for d, g in df.groupby(level="date"):
        g = g.droplevel("date")
        n = max(1, int(len(g) * top_frac))
        w = pd.Series(1.0 / n, index=g["score"].nlargest(n).index)
        turnover = w.subtract(prev, fill_value=0).abs().sum()
        turnovers.append(float(turnover))
        gross = float((w * g.loc[w.index, "fwd_ret"]).sum())
        tax_drag = book.rebalance(w, nav) if book is not None else 0.0
        rets[d] = gross - turnover * cost_bps / 1e4 - tax_drag
        if book is not None:
            book.accrue(g.loc[w.index, "fwd_ret"])
            nav *= 1 + rets[d]
        prev = w
    out = pd.Series(rets).sort_index()
    # One-way turnover per month, averaged: the driver of both costs and tax.
    out.attrs["turnover"] = float(np.mean(turnovers)) if turnovers else float("nan")
    out.attrs["names_held"] = int(len(prev))
    if book is not None:
        out.attrs["tax_paid"] = book.tax_paid
        out.attrs["deferred_gain"] = book.deferred_gain
        out.attrs["short_gain"] = book.short_gain
        out.attrs["long_gain"] = book.long_gain
    return out


def long_short(panel: pd.DataFrame, col: str, quantile: float = 0.2) -> pd.Series:
    """Top-minus-bottom quantile spread return per month (no costs): a pure factor test."""
    df = panel[[col, "fwd_ret"]].dropna()

    def spread(g: pd.DataFrame) -> float:
        lo, hi = g[col].quantile([quantile, 1 - quantile])
        return g.loc[g[col] >= hi, "fwd_ret"].mean() - g.loc[g[col] <= lo, "fwd_ret"].mean()

    return df.groupby(level="date").apply(spread)


def equal_weight(panel: pd.DataFrame, max_price: float | None = None,
                 tax: TaxConfig | None = None) -> pd.Series:
    """The benchmark. With `tax`, it still pays tax on the drift of index membership,
    but it never sells to rebalance, which is most of the point."""
    df = panel.dropna(subset=["fwd_ret"])
    if max_price is not None:
        df = df[df["price"] < max_price]
    if tax is None:
        return df.groupby(level="date")["fwd_ret"].mean()

    rets: dict[pd.Timestamp, float] = {}
    book = _TaxBook(tax)
    nav = 1.0
    for d, g in df.groupby(level="date"):
        g = g.droplevel("date")
        w = pd.Series(1.0 / len(g), index=g.index)
        tax_drag = book.rebalance(w, nav)
        rets[d] = float(g["fwd_ret"].mean()) - tax_drag
        book.accrue(g["fwd_ret"])
        nav *= 1 + rets[d]
    out = pd.Series(rets).sort_index()
    out.attrs["tax_paid"] = book.tax_paid
    out.attrs["deferred_gain"] = book.deferred_gain
    return out


def summarize(r: pd.Series, name: str) -> dict:
    attrs = r.attrs
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / 12
    out = {
        "strategy": name,
        "CAGR": eq.iloc[-1] ** (1 / years) - 1,
        "vol": r.std() * np.sqrt(12),
        "sharpe": stats.sharpe(r),
        "PSR": stats.probabilistic_sharpe(r),
        "max_dd": (eq / eq.cummax() - 1).min(),
        "months": len(r),
    }
    if "turnover" in attrs:
        out["turnover"] = attrs["turnover"]
    if "tax_paid" in attrs:
        out["tax_paid"] = attrs["tax_paid"]
        out["deferred"] = attrs["deferred_gain"]
    return out
