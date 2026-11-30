"""The frozen exploratory evaluation. Implements research/FREEZE.md and nothing else.

This module deliberately offers no options that would let the specification drift:
the windows, the two strategies, the benchmark, the cost ladder and the tax
sensitivities are constants here, matching the committed freeze. Changing any of
them means editing this file, which shows up in the diff and has to be disclosed in
the freeze document's log.

The sealed holdout is defined here but never evaluated by `run_development`. Opening
it is a separate, explicit call.
"""

from __future__ import annotations

import logging

import pandas as pd

from . import backtest as bt
from . import stats
from .config import TaxConfig
from .model import naive_blend
from .universe import coverage

log = logging.getLogger(__name__)

# Frozen in research/FREEZE.md at commit ac1fc6a.
PRIMARY = (pd.Timestamp("2021-01-29"), pd.Timestamp("2024-11-29"))
SECONDARY = (pd.Timestamp("2017-11-30"), pd.Timestamp("2024-11-29"))
HOLDOUT = (pd.Timestamp("2024-12-31"), pd.Timestamp("2026-11-27"))

STRATEGIES = ("mom_12_1", "blend")
BENCHMARK = "equal weight (PIT, same universe)"
COST_BPS = 10.0
COST_LADDER = (0.0, 5.0, 10.0, 20.0, 40.0)
TAX_SCENARIOS = {
    "35/15 (higher bracket, taxable)": TaxConfig(short_rate=0.35, long_rate=0.15),
    "20/15 (lower bracket, taxable)": TaxConfig(short_rate=0.20, long_rate=0.15),
}
TOP_FRAC = 0.10
MIN_T_STAT = 2.0


def prepare(px: pd.DataFrame, members: pd.DataFrame | None) -> pd.DataFrame:
    """Panel with the frozen strategy columns. Point-in-time membership is required."""
    if members is None:
        raise ValueError(
            "point-in-time membership is required: --no-pit admits 85 of the 95 stale "
            "or reassigned tickers and must not be used for any real-data result")
    from .features import build_panel

    panel = build_panel(px, members)
    return panel.join(naive_blend(panel))


def window(panel: pd.DataFrame, span: tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    dates = panel.index.get_level_values("date")
    return panel[(dates >= span[0]) & (dates <= span[1])]


def evaluate_window(panel: pd.DataFrame, px: pd.DataFrame,
                    span: tuple[pd.Timestamp, pd.Timestamp], label: str) -> dict:
    """Everything the freeze says to report, for one window. No Sharpe-only summaries."""
    p = window(panel, span)
    months = p.index.get_level_values("date").unique().sort_values()
    cov = coverage(months, set(px.columns))

    out: dict[str, object] = {
        "label": label,
        "span": f"{months.min().date()} .. {months.max().date()}",
        "months": len(months),
        "coverage_min": float(cov.min()),
        "coverage_mean": float(cov.mean()),
    }

    # One eligibility set per strategy, and the benchmark is forced onto the same rows.
    rows = {s: bt.eligible(p, p[s]) for s in STRATEGIES}
    series, excess, ladders, inconclusive = {}, {}, {}, []

    for name in STRATEGIES:
        elig = rows[name]
        bench = bt.equal_weight(p, universe=elig)
        r = bt.backtest(p, p[name], top_frac=TOP_FRAC, cost_bps=COST_BPS)
        if r.attrs.get("vanished_positions"):
            inconclusive.append(
                f"{name}: {r.attrs['vanished_positions']} held positions left the "
                f"eligible set with their exit unpriced")
        series[name] = r
        excess[name] = stats.excess_summary(r, bench)
        ladders[name] = {
            f"{c:g}bps": stats.sharpe(bt.backtest(p, p[name], top_frac=TOP_FRAC,
                                                  cost_bps=c))
            for c in COST_LADDER
        }

    bench_all = bt.equal_weight(p, universe=rows[STRATEGIES[0]])
    series[BENCHMARK] = bench_all

    # Absolute table, with DSR on both the raw and the correlation-adjusted count.
    trial_returns = pd.DataFrame({k: v for k, v in series.items()})
    n_raw = len(series)
    n_eff = stats.effective_trials(trial_returns)
    pool = [float(v.mean() / v.std()) for v in series.values() if v.std() > 0]
    table = pd.DataFrame([bt.summarize(v, k) for k, v in series.items()])
    table["DSR_rawN"] = [stats.deflated_sharpe(series[k], n_raw, pool)
                         for k in table["strategy"]]
    table["DSR_effN"] = [stats.deflated_sharpe(series[k], max(2, round(n_eff)), pool)
                         for k in table["strategy"]]

    out["absolute"] = table
    out["excess"] = pd.DataFrame(excess).T
    out["cost_ladder"] = pd.DataFrame(ladders).T
    out["n_raw"] = n_raw
    out["n_effective"] = round(float(n_eff), 2)
    out["inconclusive"] = inconclusive

    # Tax scenarios, as labelled sensitivities with identical treatment for the benchmark.
    tax_rows = []
    for scenario, cfg in TAX_SCENARIOS.items():
        for name in STRATEGIES:
            r = bt.backtest(p, p[name], top_frac=TOP_FRAC, cost_bps=COST_BPS, tax=cfg)
            b = bt.equal_weight(p, universe=rows[name], tax=cfg)
            e = stats.excess_summary(r, b)
            tax_rows.append({"scenario": scenario, "strategy": name,
                             "sharpe": stats.sharpe(r), "bench_sharpe": stats.sharpe(b),
                             "excess_ann": e["excess_ann"], "t_stat": e["t_stat"],
                             "tax_paid": r.attrs["tax_paid"],
                             "bench_tax_paid": b.attrs["tax_paid"]})
    out["tax"] = pd.DataFrame(tax_rows)
    return out


def describe(primary: dict, secondary: dict) -> str:
    """The wording was fixed in the freeze, before any of these numbers existed."""
    lines = []
    for name in STRATEGIES:
        pe = primary["excess"].loc[name]
        se = secondary["excess"].loc[name]
        t, sign_flip = pe["t_stat"], (pe["excess_ann"] > 0) != (se["excess_ann"] > 0)
        ladder = primary["cost_ladder"].loc[name]
        if primary["inconclusive"] or secondary["inconclusive"]:
            verdict = "INCONCLUSIVE (unpriced exits)"
        elif pd.isna(t) or abs(t) < MIN_T_STAT:
            verdict = f"INCONCLUSIVE (excess t = {t:+.2f}, under {MIN_T_STAT})"
        elif sign_flip:
            verdict = "INCONCLUSIVE (excess sign flips between windows)"
        elif pe["excess_ann"] < 0:
            verdict = "UNDERPERFORMS ON THIS DATA"
        elif ladder["20bps"] <= 0:
            verdict = "INCONCLUSIVE (edge does not survive 20 bps costs)"
        else:
            verdict = "EXPLORATORY EVIDENCE OF AN EDGE, NOT ESTABLISHED"
        lines.append(f"  {name}: {verdict}")
        lines.append(f"     primary excess {pe['excess_ann']:+.2%}/yr, t {t:+.2f}, "
                     f"IR {pe['info_ratio']:+.2f}; secondary excess "
                     f"{se['excess_ann']:+.2%}/yr, t {se['t_stat']:+.2f}")
    return chr(10).join(lines)
