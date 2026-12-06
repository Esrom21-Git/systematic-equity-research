"""Command line: `qm research`, `qm factor-lab`, `qm kronos`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import acceptance as acc
from . import audit as au
from . import backtest as bt
from . import broker as bk
from . import cycle as cy
from . import evaluate as ev
from . import market_calendar as mcal
from . import report as rp
from . import stats
from .config import FactorLabConfig, ResearchConfig
from .data import CACHE, close_matrix, demo_ohlcv, load_ohlcv
from .factor_lab import DEMO_LOG_PATH, LOG_PATH, logged_trials
from .factor_lab import evaluate as run_factor_lab
from .features import FEATURES, build_panel, month_ends
from .model import feature_importance, naive_blend, walk_forward
from .runs import save_run
from .universe import coverage, ever_members, membership_mask

log = logging.getLogger("qm")
KRONOS_CACHE = CACHE / "kronos.parquet"
# Demo scores are synthetic; keep them out of the cache a real run reads.
DEMO_KRONOS_CACHE = CACHE / "kronos_demo.parquet"
# Below this many months a backtest is noise, not evidence, so a thin
# forecaster is reported but kept out of the table of multi-year numbers.
MIN_FORECASTER_MONTHS = 12
BENCHMARK = "equal weight (benchmark)"


Loaded = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]


def _load(demo: bool, years: int, pit: bool) -> Loaded:
    if demo:
        ohlcv = demo_ohlcv(years=years)
        return ohlcv, close_matrix(ohlcv), None
    start = pd.Timestamp.today() - pd.DateOffset(years=years)
    ohlcv = load_ohlcv(ever_members(start), years)
    px = close_matrix(ohlcv)
    members = membership_mask(px.index, list(px.columns)) if pit else None
    if pit:
        cov = coverage(month_ends(px), set(px.columns))
        log.info("price coverage of historical members: min %.0f%%, latest %.0f%%",
                 100 * cov.min(), 100 * cov.iloc[-1])
    return ohlcv, px, members


def _join_forecasters(panel: pd.DataFrame, cache: Path) -> tuple[pd.DataFrame, list]:
    """Join cached forecaster scores onto the panel and gate them against the blend.

    Returns the panel plus (display name, column) for each forecaster with enough
    months to backtest. The blend is measured on exactly the months the forecaster
    covers, which is the only fair comparison when one has 12 months and the other
    has ten years.
    """
    if not cache.exists():
        return panel, []
    cached = pd.read_parquet(cache)
    if "model" not in cached.columns:
        cached = cached.assign(model="kronos")  # cache predates --forecaster
    print()
    print("   Forecasters, each against the baseline on the months it actually covers:")
    usable = []
    for name, g in cached.groupby("model"):
        col = f"fc_{name}"
        clean = g[~g["contaminated"]].set_index(["date", "ticker"])
        panel = panel.join(clean["kronos_ret"].rename(col))
        sub = panel[[col, "blend", "fwd_ret"]].dropna()
        months = sub.index.get_level_values("date").nunique()
        if months < 3:
            print(f"   {name}: only {months} usable months, too few to report")
            continue
        ic = stats.ic_summary(sub.rename(columns={col: name}), [name, "blend"]).set_index("signal")
        gap = ic.loc[name, "mean_IC"] - ic.loc["blend", "mean_IC"]
        print(f"   {name}: mean IC {ic.loc[name, 'mean_IC']:+.4f}  "
              f"t {ic.loc[name, 't_stat']:+.2f}  hit {ic.loc[name, 'hit_rate']:.0%}  "
              f"over {months} months | blend on those months "
              f"{ic.loc['blend', 'mean_IC']:+.4f} -> gap {gap:+.5f} "
              f"({'beats' if gap > 0 else 'LOSES TO'} the baseline)")
        if months >= MIN_FORECASTER_MONTHS:
            usable.append((f"forecaster: {name}", col))
        else:
            print(f"      {months} months is too thin to backtest "
                  f"(needs {MIN_FORECASTER_MONTHS}); excluded from the tables below.")
    return panel, usable


def _with_dsr(series: dict, log_path: Path) -> pd.DataFrame:
    """Summary table plus deflated Sharpe, which is PSR against the Sharpe the best of
    N useless strategies would have shown.

    N is every trial in the factor log plus every strategy in this table, because each
    row here is also a trial. An empty log therefore deflates over this table alone,
    which is a far lower bar than the pre-registration assumes; the caller says so.
    """
    n_logged, logged_sr = logged_trials(log_path)
    here = [float(r.mean() / r.std()) for r in series.values() if r.std() > 0]
    n_trials = n_logged + len(series)
    pool = logged_sr + here
    table = pd.DataFrame([bt.summarize(r, name) for name, r in series.items()])
    table["DSR"] = [stats.deflated_sharpe(series[n], n_trials, pool)
                    for n in table["strategy"]]
    return table


def cmd_research(a: argparse.Namespace) -> None:
    cfg = ResearchConfig(years=a.years, cost_bps=a.cost_bps, max_price=a.max_price,
                         point_in_time=not a.no_pit, model_kind=a.model_kind,
                         tax_short=a.tax_short, tax_long=a.tax_long)
    _, px, members = _load(a.demo, cfg.years, cfg.point_in_time)
    print(f"Prices: {px.shape[1]} tickers, {px.index[0].date()} to {px.index[-1].date()}"
          + (" (synthetic demo)" if a.demo else ""))
    panel = build_panel(px, members)

    ic = stats.ic_summary(panel, FEATURES)
    print("\n1) Signal research: IC = rank correlation with next-month return")
    print(ic.to_string(index=False))

    print()
    print(f"2) ML model ({cfg.model_kind}), walk-forward, vs the baseline it must beat")
    panel = panel.join(naive_blend(panel))
    panel = panel.join(walk_forward(panel, cfg.min_train_months, cfg.retrain_every,
                                    seed=cfg.seed, kind=cfg.model_kind))
    # Score both on the same months: the blend needs no training, so on the full
    # sample it would get a head start the fitted model never had.
    scored = panel["ml_score"].dropna().index.get_level_values("date")
    same_window = panel[panel.index.get_level_values("date") >= scored.min()]
    ml_ic = stats.ic_summary(same_window, ["blend", "ml_score"])
    print(ml_ic.to_string(index=False))
    by_signal = ml_ic.set_index("signal")["mean_IC"]
    gap = by_signal["ml_score"] - by_signal["blend"]
    print(f"   -> the fitted model {'beats' if gap > 0 else 'LOSES TO'} the unweighted "
          f"mean of its own features (IC gap {gap:+.5f}).")
    if gap <= 0:
        print("      A model that cannot beat its own inputs is adding variance, "
              "not information.")
    imp = feature_importance(panel).rename("importance").to_frame()
    print("   permutation importance (last 24 months):",
          ", ".join(f"{k} {v:.4f}" for k, v in imp["importance"].items()))

    # Demo and live scores live in separate files, so this is safe in either mode.
    log_path = DEMO_LOG_PATH if a.demo else LOG_PATH
    panel, forecasters = _join_forecasters(panel, DEMO_KRONOS_CACHE if a.demo
                                           else KRONOS_CACHE)

    oos_start = panel["ml_score"].dropna().index.get_level_values("date").min()
    p = panel[panel.index.get_level_values("date") >= oos_start]
    print()
    print(f"3) Backtest from {oos_start.date()}: top {cfg.top_frac:.0%}, monthly, "
          f"{cfg.cost_bps:g} bps per unit turnover")
    kw = {"top_frac": cfg.top_frac, "cost_bps": cfg.cost_bps, "max_price": cfg.max_price}
    candidates = [
        (f"ML model ({cfg.model_kind})", p["ml_score"]),
        ("naive blend (baseline)", p["blend"]),
        ("residual momentum", p["resid_mom"]),
        ("risk-adj momentum", p["risk_adj_mom"]),
        *[(disp, p[col]) for disp, col in forecasters],
    ]
    series = {name: bt.backtest(p, s, **kw) for name, s in candidates}
    series[BENCHMARK] = bt.equal_weight(p, cfg.max_price)
    results = _with_dsr(series, log_path)
    print(results.to_string(index=False))
    n_logged, _ = logged_trials(log_path)
    if n_logged == 0:
        print(f"   NOTE: {log_path} is empty, so DSR is deflated over only the "
              f"{len(series)} strategies here. Run `qm factor-lab` without --no-log "
              "first; the pre-registration threshold assumes a real trial count.")

    taxcfg = cfg.tax()
    if taxcfg.active:
        print()
        print(f"3b) After capital gains tax ({taxcfg.short_rate:.0%} short-term, "
              f"{taxcfg.long_rate:.0%} long-term). Turnover decides who pays.")
        taxed = {name: bt.backtest(p, s, tax=taxcfg, **kw) for name, s in candidates}
        taxed[BENCHMARK] = bt.equal_weight(p, cfg.max_price, tax=taxcfg)
        after = _with_dsr(taxed, log_path)
        print(after.to_string(index=False))
        pre = results.set_index("strategy")["sharpe"]
        post = after.set_index("strategy")["sharpe"]
        bench = BENCHMARK
        kept = [s for s in post.index if s != bench and post[s] > post[bench]]
        print(f"   -> pre-tax, {(pre.drop(bench) > pre[bench]).sum()} of "
              f"{len(pre) - 1} strategies beat the benchmark on Sharpe; "
              f"after tax, {len(kept)} do.")
        if not kept:
            print("      Every edge here is paid to the tax authority. In a taxable "
                  "account this strategy has no case.")

    last = panel.index.get_level_values("date").max()
    today = panel.xs(last, level="date")
    if cfg.max_price is not None:
        today = today[today["price"] < cfg.max_price]
    ranking = today.sort_values("ml_score", ascending=False)
    print(f"\n4) Ranking as of {last.date()} (top {a.top})")
    print(ranking[["price", "ml_score", "resid_mom", "risk_adj_mom", "near_high"]]
          .head(a.top).to_string())

    if not a.no_save:
        out = save_run("research", cfg.to_dict() | {"demo": a.demo}, px,
                       {"signal_ic": ic, "ml_ic": ml_ic, "importance": imp,
                        "backtest": results, "ranking": ranking}
                       | ({"backtest_after_tax": after} if taxcfg.active else {}))
        print(f"\nSaved run to {out}")


def cmd_audit(a: argparse.Namespace) -> None:
    """Report what the data is, before anything measures what the strategy does."""
    if a.demo:
        ohlcv = demo_ohlcv(years=a.years)
        requested = sorted(ohlcv["ticker"].unique())
        print("Auditing SYNTHETIC data. This checks the audit itself, not real data.")
    else:
        start = pd.Timestamp.today() - pd.DateOffset(years=a.years)
        requested = ever_members(start)
        if a.limit:
            requested = requested[: a.limit]
            print(f"Sampling the first {a.limit} of the historical universe.")
        print(f"Requesting {len(requested)} tickers over {a.years} years ...")
        ohlcv = load_ohlcv(requested, a.years, refresh=a.refresh)
    px = close_matrix(ohlcv)
    evaluated = None
    if not a.demo:
        from .features import build_panel
        from .universe import membership_mask
        months = month_ends(px)
        panel = build_panel(px, membership_mask(months, list(px.columns)))
        evaluated = panel.index.get_level_values('date').unique().sort_values()
    report = au.run_audit(requested, ohlcv, px, synthetic=a.demo,
                          sampled=bool(a.limit), evaluated=evaluated)
    print()
    print(au.format_report(report))
    for name, table in report.tables.items():
        if len(table):
            print()
            print(f"-- {name} ({len(table)} rows, first 15) --")
            print(table.head(15).to_string())
    if not a.no_save:
        out = save_run("audit", {"years": a.years, "demo": a.demo, "limit": a.limit}, px,
                       {k: v for k, v in report.tables.items() if len(v)})
        print()
        print(f"Saved audit to {out}")
    if report.verdict == "BLOCKED":
        raise SystemExit(2)


def cmd_evaluate(a: argparse.Namespace) -> None:
    """Run the frozen exploratory evaluation (research/FREEZE.md). Holdout stays sealed."""
    if a.demo:
        raise SystemExit("evaluate is for real data only; the frozen windows are "
                         "calendar dates that synthetic data does not cover")
    _, px, members = _load(False, a.years, pit=True)
    panel = ev.prepare(px, members)
    print("Frozen exploratory evaluation (research/FREEZE.md).")
    print("The sealed holdout is NOT examined here.")
    print()
    results = {}
    for label, span in (("PRIMARY development", ev.PRIMARY),
                        ("SECONDARY development (preliminary)", ev.SECONDARY)):
        r = ev.evaluate_window(panel, px, span, label)
        results[label] = r
        print("=" * 78)
        print(f"{label}: {r['span']}  ({r['months']} months)")
        print(f"member coverage: min {r['coverage_min']:.1%}, mean {r['coverage_mean']:.1%}")
        print()
        print("Absolute, after 10 bps turnover cost:")
        print(r["absolute"].to_string(index=False))
        print()
        print("Benchmark-relative (equal weight, identical universe):")
        print(r["excess"].to_string())
        print()
        print("Sharpe vs cost assumption:")
        print(r["cost_ladder"].to_string())
        print()
        print(f"trials: raw {r['n_raw']}, correlation-adjusted effective "
              f"{r['n_effective']} (DSR shown both ways)")
        if r["inconclusive"]:
            print("INCONCLUSIVE:")
            for m in r["inconclusive"]:
                print(f"  - {m}")
        print()
        print("Tax sensitivities (same treatment applied to the benchmark):")
        print(r["tax"].to_string(index=False))
        print()

    print("=" * 78)
    print("VERDICT, using wording fixed in the freeze before these numbers existed:")
    print(ev.describe(results["PRIMARY development"],
                      results["SECONDARY development (preliminary)"]))
    print()
    # Measured here rather than written down, so these cannot go stale when the
    # data changes underneath them.
    from .corporate_actions import UNRECOVERABLE
    requested = ever_members(pd.Timestamp.today() - pd.DateOffset(years=a.years))
    missing = sorted(set(requested) - set(px.columns))
    failures = [t for t in missing if "-100%" in UNRECOVERABLE.get(t, "")]
    print("Limitations that apply to every number above:")
    print(f"  - {len(missing)} of {len(requested)} index members return no data at all; "
          f"their delisting returns are absent")
    if failures:
        print(f"    among them {', '.join(failures)}, which failed outright: their "
              f"terminal loss is exactly the downside this book would have taken")
    for label, r in results.items():
        print(f"  - {label}: member coverage min {r['coverage_min']:.1%}, "
              f"mean {r['coverage_mean']:.1%}")
    print("  - see research/coverage_by_month.csv for coverage month by month")
    print("  - preliminary: this cannot establish that the strategy beats its benchmark")

    if not a.no_save:
        tables = {}
        for label, r in results.items():
            key = label.split()[0].lower()
            tables[f"{key}_absolute"] = r["absolute"]
            tables[f"{key}_excess"] = r["excess"]
            tables[f"{key}_cost_ladder"] = r["cost_ladder"]
            tables[f"{key}_tax"] = r["tax"]
        out = save_run("evaluate", {"years": a.years, "freeze": "ac1fc6a"}, px, tables)
        print()
        print(f"Saved to {out}")


def _alert(subject: str, lines: list[str]) -> None:
    """Deliver a failure where it will be seen, and record that we tried.

    Writes an alert file the scheduler wrapper reads, and prints to stderr so a
    console or log capture also carries it. Deliberately not email or a webhook:
    an alert path that needs credentials is one that silently stops working.
    """
    import sys

    out = Path("paper") / "alerts"
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%SZ}"
    path = out / f"{stamp}_alert.txt"
    body = chr(10).join([subject, ""] + lines)
    path.write_text(body + chr(10), encoding="utf-8")
    print(f"ALERT written to {path}", file=sys.stderr)
    print(body, file=sys.stderr)


def cmd_paper(a: argparse.Namespace) -> None:
    """Run one monthly paper cycle for each tracked strategy."""
    loaded = bk.load_env()
    if loaded:
        print(f"loaded {len(loaded)} variables from .env")
    ok, why = bk.credentials_present()
    print(f"Alpaca paper credentials: {why}")
    if a.broker == "alpaca" and not ok:
        raise SystemExit(
            "Cannot use --broker alpaca without credentials. Copy .env.example to "
            ".env and fill in your paper keys, or run with --broker sim.")

    _, px, members = _load(a.demo, a.years, pit=True)
    panel, asof = cy.prepare_panel(px, members)
    print(f"selection date: {asof.date()}  ({px.shape[1]} tickers)")
    stale = cy.check_staleness(px, px.index.max() if a.demo else None)
    print(f"staleness: {stale if stale else 'prices are current'}")
    print()

    # Synthetic prices end when the generator says they do, so comparing them with
    # the wall clock measures the fixture, not the pipeline. Demo runs also write to
    # their own directory so they can never pollute the real forward record.
    now = px.index.max() if a.demo else None
    root = Path("paper/demo") if a.demo else None
    if a.demo:
        print("DEMO: synthetic data, staleness measured against the data's own end,")
        print("      ledgers under paper/demo/ and not part of the forward record.")
        print()
    # Every active member must have an observed close, not just the ones that
    # survived into the panel. A member dropped because its feed stopped would
    # otherwise never be checked.
    if members is not None and asof in members.index:
        row = members.loc[asof]
        required_names = sorted(t for t in px.columns if bool(row.get(t, False)))
    else:
        # Synthetic data has no index membership, so every column is in scope.
        required_names = sorted(px.columns)
    print(f"required closes: {len(required_names)} active names"
          + (" (+ anything held)" if required_names else ""))

    prices = px.loc[asof].dropna()
    results = []
    for strategy in sorted(cy.STRATEGIES):
        broker = (bk.get_broker("alpaca") if a.broker == "alpaca"
                  else bk.get_broker("sim", prices=prices,
                                     cash=cy.PAPER_RULES["starting_cash"],
                                     slippage_bps=cy.PAPER_RULES["slippage_bps"]))
        r = cy.run_cycle(strategy, panel, px, asof, broker, root=root,
                         now=now, required_names=required_names)
        results.append(r)
        print(f"-- {strategy} ({cy.version_for(strategy)}) cycle {r.cycle} --")
        print(f"   selected {r.signals} names, {r.orders} orders, {r.fills} fills")
        if r.snapshot:
            print(f"   cash {r.snapshot['cash']:,.2f}  "
                  f"equity {r.snapshot.get('equity', float('nan')):,.2f}  "
                  f"positions {len(r.snapshot['positions'])}")
        if r.reconciliation:
            print(f"   reconciled {r.reconciliation['matched']}/"
                  f"{r.reconciliation['names_checked']} positions")
        for i in r.incidents:
            print(f"   INCIDENT: {i}")
        print(f"   ledger: {(root or Path('paper'))}/{cy.version_for(strategy)}/ledger.jsonl")
        print()

    total = sum(len(r.incidents) for r in results)
    print(f"{len(results)} strategies, {total} incidents recorded.")
    print("Our ledger is the system of record; the broker is reconciled against it.")

    # A run that aborted every book used to exit 0, so a scheduler saw success and
    # nobody was told. Failure has to be visible in the exit code and in an alert,
    # not only in the log nobody reads.
    aborted = [r for r in results if r.orders == 0 and r.fills == 0 and r.incidents]
    traded = [r for r in results if r.fills > 0]
    if aborted:
        print()
        print(f"ALERT: {len(aborted)} of {len(results)} books submitted nothing.")
        for r in aborted:
            print(f"  {r.strategy}: {r.incidents[0]}")
        _alert(f"qm paper: {len(aborted)}/{len(results)} books aborted",
               [f"{r.strategy}: {'; '.join(r.incidents)}" for r in aborted])
        if not traded:
            print("No book traded. Exiting 2 so the scheduler records a failure.")
            raise SystemExit(2)
        print(f"{len(traded)} book(s) traded. Exiting 2 anyway: a partial run needs "
              f"a human before the next cycle.")
        raise SystemExit(2)


def _require_alpaca() -> object:
    loaded = bk.load_env()
    if loaded:
        print(f"loaded {len(loaded)} variables from .env")
    ok, why = bk.credentials_present()
    print(f"Alpaca paper credentials: {why}")
    if not ok:
        raise SystemExit(
            "No usable paper credentials. Copy .env.example to .env and fill in "
            "APCA_API_KEY_ID and APCA_API_SECRET_KEY, then retry. Paper keys only; "
            "never commit them and never paste a secret into a chat.")
    return bk.get_broker("alpaca")


def _show(result: object, title: str) -> None:
    print()
    print(f"== {title}: {'PASS' if result.passed else 'FAIL'} ==")
    for f in result.findings:
        print(f"  {f}")
    if result.unverified:
        print("  still unverified:")
        for u in result.unverified:
            print(f"    - {u}")


def cmd_broker_check(a: argparse.Namespace) -> None:
    """Acceptance step 1: read-only. Confirms the account; submits nothing."""
    broker = _require_alpaca()
    print(broker.describe())
    r = acc.read_only_check(broker)
    _show(r, "read-only check")
    if not r.passed:
        raise SystemExit(2)
    print()
    print("Nothing was submitted. Next: qm broker-test (submits ONE small order).")


def cmd_broker_test(a: argparse.Namespace) -> None:
    """Acceptance step 2: one small order, retrieved by id, then reconciled."""
    broker = _require_alpaca()
    print(broker.describe())
    read = acc.read_only_check(broker)
    _show(read, "read-only check")
    if not read.passed:
        # Exit 2, not a bare string. SystemExit("...") yields exit code 1, which
        # is outside the documented mapping (0 pass / 2 fail / 3 incomplete) and
        # would read to a scheduler as an unexpected crash rather than a refusal.
        print("Read-only checks must pass before anything is submitted. "
              "Nothing was sent.")
        raise SystemExit(2)
    if not a.yes:
        raise SystemExit(
            f"This submits real paper orders: {a.qty:g} {a.ticker} whole-share "
            f"and {a.fractional_qty:g} {a.ticker} fractional, each unwound. "
            f"Re-run with --yes to proceed. It writes to paper/integration/, "
            f"never to a strategy ledger.")
    results = acc.acceptance_suite(broker, whole_ticker=a.ticker,
                                   fractional_ticker=a.ticker,
                                   fractional_qty=a.fractional_qty)
    for label, r in results.items():
        _show(r, f"{label} probe")
    print()
    print(f"Ledger: {acc.INTEGRATION_ROOT / acc.INTEGRATION_VERSION / 'ledger.jsonl'}")
    statuses = {k: v.status for k, v in results.items()}
    print(f"Outcome: {statuses}")
    if any(v == "fail" for v in statuses.values()):
        print("A failure means do not proceed. Fix the cause and rerun.")
        raise SystemExit(2)
    if any(v == "incomplete" for v in statuses.values()):
        print("Incomplete is not a pass: rerun during a regular session. A queued")
        print("order proves nothing about fills, positions or cash.")
        raise SystemExit(3)
    print("Both probes passed. The benchmark path (fractional) is now exercised.")
    print("Next: qm report, then a formal rebalance only once the data gate and")
    print("execution window also pass.")


def cmd_skip(a: argparse.Namespace) -> None:
    """Record a cycle as deliberately not traded, and still value the book.

    Two separate facts, which must not be conflated. The skip record explains why
    nothing traded. The month-end valuation says what happened to the portfolio
    anyway: a book that fell from 100,000 to 97,000 with no trades and no cash flows
    returned -3% that month, and omitting that would understate drawdowns and flatter
    the record. A return is `N/A` only when there was no portfolio to value.
    """
    from .ledger import Ledger

    versions = [cy.version_for(s) for s in sorted(cy.STRATEGIES)]
    ledgers = {v: Ledger(v) for v in versions}
    for v, led in ledgers.items():
        if not led.path.exists():
            strategy = v.rsplit("-", 1)[0]
            led.open_ledger(cy.PAPER_RULES["starting_cash"],
                            cy.PAPER_RULES | {"strategy": strategy})

    # Prices are only needed if something is actually held.
    holders = {v: led for v, led in ledgers.items() if len(led.positions())}
    prices, session = None, None
    if holders:
        _, px, _ = _load(a.demo, a.years, pit=True)
        session = mcal.month_end_session(pd.Timestamp(f"{a.cycle}-01"))
        if session not in px.index:
            raise SystemExit(
                f"cannot value {a.cycle}: the final session {session.date()} has no "
                f"bar yet (prices end {px.index.max().date()}). A skipped month still "
                f"needs a month-end valuation, so refusing to record a skip without "
                f"one while {len(holders)} ledger(s) hold positions.")
        prices = px.loc[session].dropna()
        print(f"valuing at {session.date()} ({len(prices)} marks)")

    for version, led in ledgers.items():
        if [r for r in led.read("skip") if r.get("cycle") == a.cycle]:
            print(f"{version}: {a.cycle} already recorded as skipped; unchanged")
            continue
        held = led.positions()
        if len(held):
            snap = led.snapshot(prices)
            led.append("snapshot", snap | {
                "valuation_only": True,
                "valued_at": str(session.date()),
                "note": "month-end mark with no trades; the return for this month is "
                        "real even though nothing was rebalanced",
            }, cycle=a.cycle)
            valued = f"valued at {snap.get('equity', float('nan')):,.2f}"
        else:
            valued = "no positions, so the return for this month is N/A"
        led.append("skip", {
            "reason": a.reason,
            "traded": False,
            "include_in_reporting": True,
            "valued": bool(len(held)),
            "valuation_note": ("month-end mark recorded; the month has a real return"
                               if len(held) else
                               "no portfolio existed, so the return is N/A rather "
                               "than zero"),
            "note": "no orders were submitted for this cycle",
        }, cycle=a.cycle)
        print(f"{version}: {a.cycle} skipped - {a.reason}; {valued}")
    print()
    print("Skipped months stay in the monthly report. A month with holdings carries")
    print("its real return; only a month with no portfolio reports N/A.")


def cmd_report(a: argparse.Namespace) -> None:
    """Generate the monthly report, keeping the four kinds of evidence apart."""
    # All ledgers on disk plus the formal ones, so preserved rehearsal history and
    # its skip records stay visible instead of vanishing when the suffix moves.
    formal = [cy.version_for(s) for s in sorted(cy.STRATEGIES)]
    versions = sorted(set(rp.discover_versions()) | set(formal))
    out = Path("research") / "reports"
    out.mkdir(parents=True, exist_ok=True)
    day = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"
    existing = sorted(out.glob(f"{day}_v*_report.md"))

    # A correction never overwrites: it is a new version that names what it
    # supersedes and why. Regenerating without a reason is refused, so a report
    # cannot be quietly replaced.
    if existing and not a.supersedes_reason:
        raise SystemExit(
            f"{len(existing)} report(s) already exist for {day} "
            f"(latest {existing[-1].name}). A corrected report must say why: rerun "
            f"with --supersedes-reason \"...\". The existing file is kept.")
    version = len(existing) + 1
    path = out / f"{day}_v{version}_report.md"
    run_id = f"{day}_v{version}"
    text = rp.build(versions, run_id=run_id,
                    supersedes=existing[-1].name if existing else None,
                    supersedes_reason=a.supersedes_reason)
    path.write_text(text, encoding="utf-8")
    print(text)
    print()
    print(f"Written to {path}")
    if existing:
        print(f"Supersedes {existing[-1].name}, which is unchanged.")


def cmd_factor_lab(a: argparse.Namespace) -> None:
    _, px, members = _load(a.demo, a.years, not a.no_pit)
    cfg = FactorLabConfig()
    log_path = None if a.no_log else (DEMO_LOG_PATH if a.demo else LOG_PATH)
    res = run_factor_lab(px, members=members, cfg=cfg, log_path=log_path)
    pd.set_option("display.max_colwidth", 60)
    print(f"Factor lab: {len(res)} candidates, discovery = first {cfg.discovery_frac:.0%} "
          f"of months, Holm alpha = {cfg.alpha}")
    print(res.to_string(index=False))
    kept = res.loc[res["decision"] == "accept", "name"].tolist()
    print(f"\nAccepted: {', '.join(kept) if kept else 'none'}")
    if log_path is not None:
        print(f"Every trial is appended to {log_path} (the count feeds the deflated Sharpe).")


def cmd_kronos(a: argparse.Namespace) -> None:
    """Score stocks with our own forecaster, with Kronos, or with both."""
    from .forecaster import own_scores
    from .kronos_signal import (
        TRAINING_CUTOFF,
        DriftForecaster,
        kronos_scores,
        load_kronos,
        load_vendored_kronos,
    )

    ohlcv, px, _ = _load(a.demo, a.years, pit=False)
    dates = month_ends(px)[-a.months:]
    frames = []

    if a.forecaster in ("ours", "both"):
        # No training cutoff: refit walk-forward, so every month in the sample counts.
        log.info("scoring %d months with our own forecaster", len(dates))
        frames.append(own_scores(ohlcv, dates, seed=a.seed).assign(model="ours"))

    if a.forecaster in ("kronos", "both"):
        if a.demo:
            fc = DriftForecaster()  # offline stand-in; demo data is synthetic anyway
        elif a.kronos_repo is not None:
            fc = load_kronos(a.kronos_repo, a.model)
        else:
            fc = load_vendored_kronos(a.model)
        clean = dates[dates >= TRAINING_CUTOFF]
        log.info("scoring with Kronos: %d of %d dates are after its training cutoff",
                 len(clean), len(dates))
        frames.append(kronos_scores(ohlcv, dates, fc, sample_count=a.samples,
                                    allow_contaminated=a.allow_contaminated)
                      .assign(model="kronos"))

    scores = pd.concat(frames, ignore_index=True)
    path = DEMO_KRONOS_CACHE if a.demo else KRONOS_CACHE
    CACHE.mkdir(exist_ok=True)
    scores.to_parquet(path, index=False)
    for name, g in scores.groupby("model"):
        print(f"{name}: {len(g)} stock-months over {g['date'].nunique()} dates")
    print(f"Saved -> {path}")
    if a.forecaster == "both":
        print("Run `qm research` to see each forecaster's IC side by side.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qm", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--demo", action="store_true", help="synthetic data, works offline")
        p.add_argument("--years", type=int, default=10)
        p.add_argument("--no-pit", action="store_true", help="ignore point-in-time membership")

    r = sub.add_parser("research", help="signals, ML walk-forward, backtest, ranking")
    common(r)
    r.add_argument("--max-price", type=float)
    r.add_argument("--cost-bps", type=float, default=10.0)
    r.add_argument("--top", type=int, default=15)
    r.add_argument("--model-kind", choices=["trees", "ridge"], default="trees",
                   help="trees = gradient boosting (default); ridge = hard-shrinkage linear")
    r.add_argument("--tax-short", type=float, default=0.0,
                   help="short-term capital gains rate, e.g. 0.35; 0 = untaxed account")
    r.add_argument("--tax-long", type=float, default=0.0, help="long-term rate, e.g. 0.15")
    r.add_argument("--no-save", action="store_true")
    r.set_defaults(func=cmd_research)

    d = sub.add_parser("audit", help="audit the data before measuring any performance")
    common(d)
    d.add_argument("--limit", type=int, help="audit only the first N tickers (quick check)")
    d.add_argument("--refresh", action="store_true", help="re-download instead of using cache")
    d.add_argument("--no-save", action="store_true")
    d.set_defaults(func=cmd_audit)

    e = sub.add_parser("evaluate", help="run the frozen exploratory evaluation")
    common(e)
    e.add_argument("--no-save", action="store_true")
    e.set_defaults(func=cmd_evaluate)

    pp = sub.add_parser("paper", help="run one monthly paper-trading cycle")
    common(pp)
    pp.add_argument("--broker", choices=["sim", "alpaca"], default="sim",
                    help="sim needs no credentials and no network (default)")
    pp.set_defaults(func=cmd_paper)

    bc = sub.add_parser("broker-check",
                        help="acceptance step 1: read-only account verification")
    bc.set_defaults(func=cmd_broker_check)

    bt = sub.add_parser("broker-test",
                        help="acceptance step 2: submit ONE small paper order and reconcile")
    bt.add_argument("--ticker", default=acc.DEFAULT_PROBE)
    bt.add_argument("--qty", type=float, default=acc.DEFAULT_QTY,
                    help="whole-share probe size (default 1)")
    bt.add_argument("--fractional-qty", type=float, default=acc.DEFAULT_FRACTIONAL_QTY,
                    help="fractional probe size; the strategy submits fractions, so "
                         "this is the path that must pass before the benchmark is ready")
    bt.add_argument("--yes", action="store_true",
                    help="required: confirms a real paper order will be submitted")
    bt.set_defaults(func=cmd_broker_test)

    sk = sub.add_parser("skip",
                        help="record a cycle as not traded, and value the book anyway")
    common(sk)
    sk.add_argument("--cycle", required=True, help="the cycle id, e.g. 2026-12")
    sk.add_argument("--reason", required=True)
    sk.set_defaults(func=cmd_skip)

    rr = sub.add_parser("report", help="generate the monthly report")
    rr.add_argument("--supersedes-reason",
                    help="required to issue a corrected report for a day that "
                         "already has one; the earlier report is kept unchanged")
    rr.set_defaults(func=cmd_report)

    f = sub.add_parser("factor-lab", help="test candidate factors with multiple-testing control")
    common(f)
    f.add_argument("--no-log", action="store_true", help="do not append to the trial log")
    f.set_defaults(func=cmd_factor_lab)

    k = sub.add_parser("kronos",
                       help="score stocks with a candle forecaster: ours, Kronos, or both")
    common(k)
    k.add_argument("--forecaster", choices=["ours", "kronos", "both"], default="ours",
                   help="ours = trained here walk-forward, no cutoff (default); "
                        "kronos = the vendored pretrained model; both = compare them")
    k.add_argument("--kronos-repo", type=Path, default=None,
                   help="use an external Kronos clone instead of qm/vendor/kronos")
    k.add_argument("--model", default="NeoQuasar/Kronos-small",
                   help="Hugging Face weights for Kronos (unused by --forecaster ours)")
    k.add_argument("--months", type=int, default=12)
    k.add_argument("--samples", type=int, default=5)
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--allow-contaminated", action="store_true",
                   help="score dates Kronos may have trained on (results are tagged)")
    k.set_defaults(func=cmd_kronos)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
    a.func(a)


if __name__ == "__main__":
    main()
