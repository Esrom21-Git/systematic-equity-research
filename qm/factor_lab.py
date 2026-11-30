"""Factor lab: a disciplined propose -> compute -> test -> keep/discard loop.

Inspired by Microsoft RD-Agent's research loop, with three safeguards it does not
enforce by default:

1. Direction is declared up front. A factor that is significant with the wrong sign
   is rejected, not flipped; flipping after looking is data snooping.
2. Multiple testing. Discovery p-values are Holm-corrected across the batch, and every
   trial ever run is counted in the log so the deflated Sharpe ratio uses the full count.
3. Untouched holdout. The last part of the sample is only used once a factor passes
   discovery, and it must keep its sign there.

Candidates are plain Python functions reviewed in code. Nothing generated at runtime is
executed; an LLM proposer, if added, should only pick parameters for these templates.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import signals as sg
from . import stats
from .backtest import long_short
from .config import FactorLabConfig
from .features import FEATURES, month_ends, sample_monthly

log = logging.getLogger(__name__)
LOG_PATH = Path("research") / "factor_log.jsonl"
DEMO_LOG_PATH = Path("research") / "factor_log_demo.jsonl"  # synthetic runs never count

Factor = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class Candidate:
    name: str
    hypothesis: str  # why it should work, written before testing
    reference: str
    fn: Factor


def _info_discreteness(px: pd.DataFrame) -> pd.DataFrame:
    """Da, Gurun & Warachka (2014) 'frog in the pan': momentum built from many small
    moves persists more than momentum from a few big jumps. Signal = mom * continuity."""
    r = px.pct_change()
    win = sg.TD - sg.SKIP
    pos = (r > 0).astype(float).shift(sg.SKIP).rolling(win).mean()
    neg = (r < 0).astype(float).shift(sg.SKIP).rolling(win).mean()
    mom = sg.momentum_12_1(px)
    info_disc = np.sign(mom) * (neg - pos)  # low = continuous
    return mom * (1 - info_disc)


def _max_effect(px: pd.DataFrame) -> pd.DataFrame:
    return -px.pct_change().rolling(sg.SKIP).max()


def _idio_vol(px: pd.DataFrame) -> pd.DataFrame:
    _, resid = sg.market_beta_and_resid(px)
    return -resid.rolling(sg.SKIP * 3).std()


def _low_beta(px: pd.DataFrame) -> pd.DataFrame:
    beta, _ = sg.market_beta_and_resid(px)
    return -beta


LIBRARY: list[Candidate] = [
    Candidate("mom_6_1", "Shorter-horizon momentum also persists.",
              "Jegadeesh & Titman (1993)", lambda p: sg.momentum(p, 126, 21)),
    Candidate("mom_intermediate", "Returns 12-7 months ago drive momentum more than recent ones.",
              "Novy-Marx (2012)", lambda p: sg.momentum(p, 252, 147)),
    Candidate("frog_in_pan", "Gradual momentum is under-reacted to and persists longer.",
              "Da, Gurun & Warachka (2014)", _info_discreteness),
    Candidate("trend_200d", "Price above its 200-day average signals trend continuation.",
              "Moskowitz, Ooi & Pedersen (2012), cross-sectional variant",
              lambda p: p / p.rolling(200).mean() - 1),
    Candidate("low_max", "Lottery-like stocks with huge recent up-days are overpriced.",
              "Bali, Cakici & Whitelaw (2011)", _max_effect),
    Candidate("low_idio_vol", "High idiosyncratic volatility stocks underperform.",
              "Ang, Hodrick, Xing & Zhang (2006)", _idio_vol),
    Candidate("low_beta", "Low-beta stocks earn more than CAPM implies.",
              "Frazzini & Pedersen (2014)", _low_beta),
    Candidate("low_skew", "Positively skewed stocks are overpriced.",
              "Boyer, Mitton & Vorkink (2010)", lambda p: -p.pct_change().rolling(252).skew()),
]


@dataclass
class Result:
    name: str
    disc_ic: float
    disc_t: float
    disc_p: float
    holm_p: float
    hold_ic: float
    hold_t: float
    redundancy: float
    most_similar: str
    ls_sharpe: float
    dsr: float
    decision: str
    reason: str


def _redundancy(cand: pd.DataFrame, existing: dict[str, pd.DataFrame]) -> tuple[float, str]:
    """Mean cross-sectional rank correlation with the most similar existing feature."""
    best, who = 0.0, ""
    cr = cand.rank(axis=1)
    for name, ex in existing.items():
        c = cr.corrwith(ex.rank(axis=1), axis=1).mean()
        if abs(c) > abs(best):
            best, who = float(c), name
    return best, who


def prior_trials(log_path: Path = LOG_PATH) -> int:
    if not log_path.exists():
        return 0
    with log_path.open() as f:
        return sum(1 for _ in f)


def logged_trials(log_path: Path = LOG_PATH) -> tuple[int, list[float]]:
    """(trials ever logged, their per-period long-short Sharpes) for deflated Sharpe.

    The log stores `ls_sharpe` annualised at 12 periods a year; `deflated_sharpe`
    wants per-period figures, so divide the annualisation back out. Records without
    a usable Sharpe still count towards the trial total -- the count is what raises
    the bar, and dropping a trial because its Sharpe was NaN would understate it.
    """
    if not log_path.exists():
        return 0, []
    n, sharpes = 0, []
    with log_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                log.warning("skipping unparseable line %d of %s", n, log_path)
                continue
            sr = rec.get("ls_sharpe")
            if isinstance(sr, (int, float)) and not np.isnan(sr):
                sharpes.append(float(sr) / np.sqrt(12))
    return n, sharpes


def evaluate(
    px: pd.DataFrame,
    candidates: Iterable[Candidate] = LIBRARY,
    members: pd.DataFrame | None = None,
    cfg: FactorLabConfig | None = None,
    log_path: Path | None = LOG_PATH,
    accepted: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Test every candidate, apply the decision rules, append to the trial log."""
    cfg = cfg or FactorLabConfig()
    candidates = list(candidates)
    dates = month_ends(px)
    dates = dates[dates >= px.index[min(260, len(px) - 1)]]
    monthly_px = px.loc[dates]
    fwd = (monthly_px.shift(-1) / monthly_px - 1).stack(future_stack=True).rename("fwd_ret")
    existing = accepted or sample_monthly(
        {k: v for k, v in sg.all_features(px).items() if k in FEATURES}, dates, members)
    cut = dates[int(len(dates) * cfg.discovery_frac)]

    raw: list[dict] = []
    ls_returns: dict[str, pd.Series] = {}
    for c in candidates:
        z = sample_monthly({c.name: c.fn(px)}, dates, members)[c.name]
        panel = pd.concat([z.stack(future_stack=True).rename(c.name), fwd], axis=1)
        panel.index.names = ["date", "ticker"]
        ic = stats.monthly_ic(panel, c.name)
        disc, hold = ic[ic.index < cut], ic[ic.index >= cut]
        red, who = _redundancy(z, existing)
        ls_returns[c.name] = long_short(panel, c.name)
        raw.append({"name": c.name, "disc_ic": disc.mean(), "disc_t": stats.t_stat(disc),
                    "hold_ic": hold.mean(), "hold_t": stats.t_stat(hold),
                    "redundancy": red, "most_similar": who})

    df = pd.DataFrame(raw).set_index("name")
    df["disc_p"] = df["disc_t"].map(stats.p_two_sided)
    df["holm_p"] = stats.holm(df["disc_p"])
    n_trials = prior_trials(log_path) + len(df) if log_path else len(df)
    per_period_sr = [r.mean() / r.std() for r in ls_returns.values() if r.std() > 0]
    df["ls_sharpe"] = [stats.sharpe(ls_returns[n]) for n in df.index]
    df["dsr"] = [stats.deflated_sharpe(ls_returns[n], n_trials, per_period_sr) for n in df.index]

    decisions = [_decide(row, cfg) for _, row in df.iterrows()]
    df["decision"] = [d for d, _ in decisions]
    df["reason"] = [r for _, r in decisions]
    df = df.reset_index()

    if log_path is not None:
        _append_log(df, candidates, log_path, n_trials)
    cols = ["name", "disc_ic", "disc_t", "holm_p", "hold_ic", "hold_t", "redundancy",
            "most_similar", "ls_sharpe", "dsr", "decision", "reason"]
    return df[cols]


def _decide(row: pd.Series, cfg: FactorLabConfig) -> tuple[str, str]:
    if np.isnan(row["holm_p"]) or row["holm_p"] >= cfg.alpha:
        return "reject", f"not significant after Holm (p={row['holm_p']:.3f})"
    if row["disc_ic"] < 0:
        return "reject", "significant with the opposite sign to the hypothesis"
    if not row["hold_t"] >= cfg.min_holdout_t:
        return "reject", f"failed holdout (t={row['hold_t']:.2f})"
    if abs(row["redundancy"]) > cfg.max_redundancy:
        return "reject", f"redundant with {row['most_similar']} (corr={row['redundancy']:.2f})"
    return "accept", "passed discovery, holdout, and redundancy checks"


def _append_log(df: pd.DataFrame, cands: list[Candidate], path: Path, n_trials: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {c.name: c for c in cands}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with path.open("a") as f:
        for rec in df.to_dict(orient="records"):
            c = meta[rec["name"]]
            rec.update(timestamp=now, hypothesis=c.hypothesis, reference=c.reference,
                       trials_to_date=n_trials)
            f.write(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v)
                                for k, v in rec.items()}) + "\n")
    log.info("appended %d trials to %s", len(df), path)
