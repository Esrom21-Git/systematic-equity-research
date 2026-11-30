"""Run configuration. Every saved run stores this so results can be reproduced."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TaxConfig:
    """Capital gains tax on realised gains. Zero rates mean no tax is modelled.

    US defaults are deliberately not baked in: rates depend on bracket, state and
    account type. 0.35 short / 0.15 long is a plausible higher-bracket taxable
    account; in an IRA or ISA both are 0 and this whole layer is irrelevant.
    """

    short_rate: float = 0.0  # gains on positions held < long_term_months
    long_rate: float = 0.0
    long_term_months: int = 12

    @property
    def active(self) -> bool:
        return self.short_rate > 0 or self.long_rate > 0


@dataclass(frozen=True)
class ResearchConfig:
    years: int = 10
    top_frac: float = 0.10  # fraction of the universe held each month
    cost_bps: float = 10.0  # cost per unit of one-way turnover
    max_price: float | None = None  # e.g. 100 to study stocks under $100
    min_train_months: int = 36  # ML model starts scoring after this many months
    retrain_every: int = 6  # months between ML retrains
    model_kind: str = "trees"  # "trees" or "ridge" (see qm/model.py)
    point_in_time: bool = True  # restrict each month to that month's S&P 500 members
    tax_short: float = 0.0  # short-term capital gains rate; 0 = untaxed account
    tax_long: float = 0.0
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def tax(self) -> TaxConfig:
        return TaxConfig(short_rate=self.tax_short, long_rate=self.tax_long)


@dataclass(frozen=True)
class FactorLabConfig:
    discovery_frac: float = 0.6  # first 60% of months for discovery, rest is holdout
    alpha: float = 0.05  # family-wise error rate after Holm correction
    min_holdout_t: float = 1.0  # holdout IC must keep its sign with at least this t-stat
    max_redundancy: float = 0.7  # max mean rank-correlation with existing features
