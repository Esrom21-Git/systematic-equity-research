"""The monthly report. Its first job is to keep four kinds of evidence apart.

Conflating these is how a paper record turns into a claim it cannot support, so the
report is built in four labelled sections and refuses to merge them:

1. **Historical findings** — backtests on past data. Preliminary, bounded by the data
   audit, and the only section with enough observations to say anything statistical.
2. **Simulator results** — what the internal `SimBroker` did. Deterministic fills at a
   supplied mark. Evidence that the machinery works, and nothing about markets.
3. **Broker integration** — the Alpaca adapter. Reported as untested until a real
   submission, fill recovery and reconciliation have actually happened.
4. **Forward performance** — realised returns from the paper record. Requires a
   completed holding period; until one exists this section reports that it is empty
   rather than computing something from a single rebalance.

Everything here is read from committed state: the ledgers, the saved runs, and the
audit. Nothing is recomputed in a way that could disagree with what was recorded.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .acceptance import INTEGRATION_ROOT, INTEGRATION_VERSION
from .ledger import PAPER_DIR, Ledger
from .runs import git_commit

log = logging.getLogger(__name__)

NL = chr(10)


@dataclass
class Section:
    title: str
    status: str
    lines: list[str] = field(default_factory=list)

    def render(self) -> str:
        head = f"## {self.title}{NL}{NL}**Status: {self.status}**"
        body = NL.join(self.lines) if self.lines else "_Nothing to report._"
        return f"{head}{NL}{NL}{body}"


def _ledger_summary(version: str, root: Path = PAPER_DIR) -> dict:
    led = Ledger(version, root=root)
    records = led.read()
    if not records:
        return {"version": version, "exists": False}
    kinds: dict[str, int] = {}
    for r in records:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    cycles = sorted({r.get("cycle") for r in records if r.get("cycle")}
                    - {"qualification"})
    quals = led.read("qualification")
    incidents = led.read("incident")
    snaps = led.read("snapshot")
    skips = led.read("skip")
    return {
        "skips": [(r.get("cycle"), r.get("reason"), bool(r.get("valued")))
                  for r in skips],
        "version": version,
        "exists": True,
        "records": len(records),
        "kinds": kinds,
        "cycles": cycles,
        "integrity": led.verify() or ["OK"],
        "qualified": [q.get("status") for q in quals],
        "incidents": [f"[{i.get('severity')}] {i.get('problem')}" for i in incidents],
        "positions": len(led.positions()),
        "cash": led.cash(),
        "last_snapshot": snaps[-1] if snaps else None,
        "fills": kinds.get("fill", 0),
    }


def forward_performance(version: str, root: Path = PAPER_DIR) -> tuple[str, list[str]]:
    """Realised forward returns, or an explicit statement that none exist yet.

    A return needs two marks on the same book. One rebalance gives one mark, so any
    number computed from it would be an artefact of the opening trade rather than
    performance. This returns the reason instead.
    """
    led = Ledger(version, root=root)
    # A valuation-only snapshot from a skipped month counts: no trades happened, but
    # the book still moved, and that movement is part of the forward record.
    snaps = [s for s in led.read("snapshot") if "equity" in s]
    if len(snaps) < 2:
        return "no observations yet", [
            f"`{version}` has {len(snaps)} equity snapshot(s). A return needs two "
            f"marks on the same book, so no forward performance can be computed.",
        ]
    eq = pd.Series({s["cycle"]: float(s["equity"]) for s in snaps}).sort_index()
    rets = eq.pct_change().dropna()
    return f"{len(rets)} monthly observation(s)", [
        f"- equity path: {', '.join(f'{k}: {v:,.2f}' for k, v in eq.items())}",
        f"- monthly returns: {', '.join(f'{k}: {v:+.2%}' for k, v in rets.items())}",
        "",
        "Too few observations for any statistical statement; reported as a record "
        "of what happened, not as evidence.",
    ]


def latest_run(kind: str, root: Path = Path("research") / "runs") -> dict | None:
    if not root.exists():
        return None
    runs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.endswith(kind))
    if not runs:
        return None
    meta = runs[-1] / "run.json"
    out = {"path": str(runs[-1])}
    if meta.exists():
        out |= json.loads(meta.read_text(encoding="utf-8"))
    return out


def _excess_table(run_dir: Path) -> list[str]:
    """Render the saved benchmark-relative tables, whatever windows they cover."""
    rows: list[str] = []
    files = sorted(run_dir.glob("*_excess.csv"))
    if not files:
        return rows
    rows += ["| Window | Strategy | Excess/yr | t | IR | Months |",
             "|---|---|---|---|---|---|"]
    for f in files:
        window = f.name.replace("_excess.csv", "")
        df = pd.read_csv(f, index_col=0)
        for name, r in df.iterrows():
            rows.append(
                f"| {window} | `{name}` | {float(r['excess_ann']):+.2%} | "
                f"{float(r['t_stat']):+.2f} | {float(r['info_ratio']):+.2f} | "
                f"{int(r['months'])} |")
    return rows


def discover_versions(root: Path = PAPER_DIR) -> list[str]:
    """Every ledger on disk, not just the current formal one.

    The formal book moved to a fresh suffix so November's rehearsal balances could
    not be counted as the opening position. Reporting only the current suffix would
    have silently dropped that rehearsal history and December's skip record with it,
    so the report reads what is actually there.
    """
    if not root.exists():
        return []
    found = sorted(d.name for d in root.iterdir()
                   if d.is_dir() and (d / "ledger.jsonl").exists())
    return found


def version_label(version: str, formal_suffix: str) -> str:
    """Whether a ledger is the formal record or preserved rehearsal history."""
    return "formal" if version.endswith(f"-{formal_suffix}") else "rehearsal"


def provenance(run_id: str, versions: list[str], root: Path = PAPER_DIR,
               supersedes: str | None = None,
               supersedes_reason: str | None = None) -> list[str]:
    """Everything needed to regenerate this report, recorded in the report itself.

    A report that cannot be tied back to the exact code, configuration and data it
    came from is an assertion rather than a result. Note that the commit hash below
    identifies a version, not a time: git dates are author-suppliable, so this is
    provenance, not attestation.
    """
    run = latest_run("evaluate")
    lines = [
        "| Field | Value |", "|---|---|",
        f"| Report run id | `{run_id}` |",
        f"| Code commit | `{git_commit() or 'not a git checkout'}` |",
        f"| Ledgers | {', '.join(f'`{v}`' for v in versions)} |",
    ]
    for v in versions:
        led = Ledger(v, root=root)
        records = led.read()
        opened = next((r for r in records if r["kind"] == "open"), None)
        lines.append(
            f"| `{v}` config hash | "
            f"`{(opened or {}).get('rules_hash', 'no ledger')}` |")
        lines.append(f"| `{v}` records | {len(records)} |")
    if run:
        data = run.get("data", {})
        lines += [
            f"| Evaluation run | `{Path(run['path']).name}` |",
            f"| Evaluation commit | `{run.get('git', 'unknown')}` |",
            f"| Data fingerprint | {data.get('tickers', '?')} tickers, "
            f"{data.get('first_date', '?')} to {data.get('last_date', '?')}, "
            f"checksum `{data.get('checksum', '?')}` |",
        ]
    else:
        lines.append("| Evaluation run | none found |")
    if supersedes:
        lines.append(f"| Supersedes | `{supersedes}` |")
        lines.append(f"| Reason for correction | {supersedes_reason} |")
    return lines


def broker_evidence(root: Path = INTEGRATION_ROOT) -> tuple[bool, list[str]]:
    """Broker-confirmed results from the acceptance ledger, if any exist.

    Returns (verified, lines). `verified` is True only when a run against
    `AlpacaPaper` actually passed: the status stays UNTESTED until the venue calls
    succeed, so a simulator run can never promote this section.
    """
    led = Ledger(INTEGRATION_VERSION, root=root)
    records = led.read()
    if not records:
        return False, ["No acceptance run has been recorded at all."]

    snaps = [r for r in records if r["kind"] == "snapshot"]
    venue_runs = [s for s in snaps if s.get("venue_verified")]
    lines: list[str] = []

    if not venue_runs:
        kinds = {s.get("broker_class") for s in snaps}
        lines.append(
            f"{len(snaps)} acceptance run(s) recorded, all against "
            f"{', '.join(sorted(k for k in kinds if k)) or 'an unknown broker'}. "
            f"None ran against the live venue, so nothing here is confirmed.")
        return False, lines

    latest = venue_runs[-1]
    cycle = latest.get("cycle")
    orders = [r for r in records if r["kind"] == "order" and r.get("cycle") == cycle]
    fills = [r for r in records if r["kind"] == "fill" and r.get("cycle") == cycle]
    recs = [r for r in records if r["kind"] == "reconcile" and r.get("cycle") == cycle]

    lines.append(f"Acceptance run `{cycle}` against the live paper venue: "
                 f"**{'PASS' if latest.get('passed') else 'FAIL'}**.")
    lines.append("")
    if orders:
        lines += ["Broker-confirmed order ids:", ""]
        for o in orders:
            lines.append(f"- `{o['client_order_id']}` - {o['side']} "
                         f"{o['qty']:g} {o['ticker']}"
                         + (f" ({o['note']})" if o.get("note") else ""))
        lines.append("")
    if fills:
        lines += ["Execution details:", "",
                  "| Ticker | Side | Qty | Price | Order id |", "|---|---|---|---|---|"]
        for f in fills:
            lines.append(f"| {f['ticker']} | {f['side']} | {f['qty']:g} | "
                         f"{float(f['price']):,.4f} | `{f['client_order_id']}` |")
        lines.append("")
    for r in recs:
        if "net_cash_cost" in r:
            lines.append(f"- probe unwound; position restored to "
                         f"{r.get('position_restored')}, net cash cost of the test "
                         f"{float(r['net_cash_cost']):,.4f}")
        else:
            lines.append(f"- reconciliation on {r.get('ticker')}: venue "
                         f"{r.get('venue_position')}, ledger {r.get('ledger_position')}")
    lines.append("")
    lines += ["Findings:", ""] + [f"- {f}" for f in latest.get("findings", [])]
    if latest.get("unverified"):
        lines += ["", "Still unverified after this run:", ""]
        lines += [f"- {u}" for u in latest["unverified"]]
    lines += ["", f"Acceptance ledger integrity: "
                  f"{', '.join(led.verify()) if led.verify() else 'OK'}"]
    return bool(latest.get("passed")), lines


def build(versions: list[str], root: Path = PAPER_DIR, run_id: str | None = None,
          supersedes: str | None = None,
          supersedes_reason: str | None = None) -> str:
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    run_id = run_id or pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    parts = [f"# Monthly report{NL}{NL}Generated {stamp}.", ""]
    if supersedes:
        parts.append(
            f"> **Correction.** This report supersedes `{supersedes}`. "
            f"Reason: {supersedes_reason} The superseded report is kept unchanged.")
        parts.append("")
    parts.append("## 0. Provenance")
    parts.append("")
    parts.append(NL.join(provenance(run_id, versions, root, supersedes,
                                    supersedes_reason)))
    parts.append("")
    parts.append(
        "Four kinds of evidence are kept separate below. They are not "
        "interchangeable, and only the historical section has enough observations "
        "to support a statistical claim.")
    parts.append("")

    # ---- 1. historical -------------------------------------------------------
    hist = Section("1. Historical findings (backtest)", "preliminary; no demonstrated edge")
    run = latest_run("evaluate")
    hist.lines.append(
        "From the frozen specification in `research/FREEZE.md`, read back from the "
        "saved run rather than written down here, so these figures cannot go stale.")
    hist.lines.append("")
    if run is None:
        hist.status = "no saved evaluation found"
        hist.lines.append("No `*_evaluate` run exists under `research/runs/`. "
                          "Run `qm evaluate` to produce one.")
    else:
        table = _excess_table(Path(run["path"]))
        if table:
            hist.lines += table
        else:
            hist.lines.append(
                f"Saved run `{run['path']}` has no excess tables to read.")
        hist.lines += [
            "",
            "Judged against the frozen t >= 2.0 hurdle. Tracking error is an order of "
            "magnitude larger than the excess, so the uncertainty swamps the estimate.",
            "",
            "Data audit verdict **PRELIMINARY**: index members with no data at all are "
            "absent from the universe entirely, including SIVB and FRC, two banks that "
            "failed in 2023 whose near-total losses are exactly the downside a "
            "long-only book would have taken. See `research/coverage_by_month.csv`.",
            "",
            "The sealed holdout has **not** been examined.",
            "",
            f"Source: `{run['path']}` (git `{run.get('git', 'unknown')}`).",
        ]
    parts.append(hist.render())
    parts.append("")

    # ---- 2. simulator --------------------------------------------------------
    sim = Section("2. Simulator results (internal)",
                  "machinery exercised; says nothing about markets")
    sim.lines += [
        "Fills come from `qm.broker.SimBroker`: deterministic, at a supplied mark, "
        "with assumed slippage. No venue is involved.",
        "",
    ]
    for v in versions:
        s = _ledger_summary(v, root)
        if not s["exists"]:
            sim.lines.append(f"- `{v}`: no ledger.")
            continue
        from .cycle import VERSION_SUFFIX
        label = version_label(v, VERSION_SUFFIX)
        sim.lines.append(
            f"- `{v}` ({label}): {s['records']} records, "
            f"cycles {s['cycles'] or 'none'}, {s['fills']} fills, "
            f"{s['positions']} positions, cash {s['cash']:,.2f}, "
            f"integrity {', '.join(s['integrity'])}")
        for cyc, reason, valued in s.get("skips", []):
            sim.lines.append(
                f"  - **{cyc} skipped**: {reason}"
                + (" (month-end valuation recorded)" if valued
                   else " (no portfolio, so no valuation)"))
        for q in s["qualified"]:
            sim.lines.append(f"  - qualified: {q}")
        for i in s["incidents"][:6]:
            sim.lines.append(f"  - incident {i}")
    parts.append(sim.render())
    parts.append("")

    # ---- 3. broker integration ----------------------------------------------
    verified, evidence = broker_evidence()
    broker = Section("3. Broker integration (Alpaca paper)",
                     "VERIFIED against the live paper venue" if verified
                     else "UNTESTED")
    broker.lines += evidence
    if not verified:
        broker.lines += [
            "",
            "The adapter is written and credential-gated. Until the calls above "
            "succeed, none of the following is verified against the venue:",
            "",
            "- order submission and acceptance",
            "- `filled_qty` / `filled_avg_price` semantics on a partially filled order",
            "- per-asset `tradable` and `fractionable` flags",
            "- `get_order_by_client_id` lookup used for interrupted-submission recovery",
            "- account, buying power and position reporting used for reconciliation",
            "- that a probe position can be unwound and the balance restored",
            "",
            "All of these are currently verified only against the internal simulator, "
            "which was written to the documented API and may differ from it. The next "
            "broker milestone is a real paper submission, retrieval by client order "
            "id, fill observation and reconciliation.",
        ]
    parts.append(broker.render())
    parts.append("")

    # ---- 4. forward performance ---------------------------------------------
    from .cycle import VERSION_SUFFIX
    fwd = Section("4. Forward performance", "no observations yet")
    formal = [v for v in versions if version_label(v, VERSION_SUFFIX) == "formal"]
    rehearsal = [v for v in versions if v not in formal]
    if rehearsal:
        fwd.lines += [
            f"Rehearsal ledgers are excluded from forward performance: "
            f"{', '.join(f'`{v}`' for v in rehearsal)}. Their simulator fills are "
            f"preserved as history and are not part of the formal record, which "
            f"starts fresh so those balances are never counted as an opening "
            f"position.",
            ""]
    all_skips = []
    for v in versions:
        all_skips += _ledger_summary(v, root).get("skips", [])
    if all_skips:
        fwd.lines += [
            "**Skipped cycles.** These months stay in the record. A skip explains why "
            "nothing traded; it does not excuse the month from valuation. A month with "
            "holdings carries its real return, marked at the month-end close, because a "
            "book that fell with no trades still fell. `N/A` means there was no "
            "portfolio to value, not that the month returned zero. Nothing is "
            "backfilled either way.",
            "",
            "| Cycle | Reason | Return |", "|---|---|---|"]
        seen = set()
        for cyc, reason, valued in all_skips:
            if cyc in seen:
                continue
            seen.add(cyc)
            fwd.lines.append(
                f"| {cyc} | {reason} | "
                + ("marked to market; see the equity path below |" if valued
                   else "N/A - no portfolio had started |"))
        fwd.lines.append("")
    statuses = []
    for v in (formal or versions):
        status, lines = forward_performance(v, root)
        statuses.append(status)
        fwd.lines.append(f"**`{v}`** - {status}")
        fwd.lines += [f"  {line}" for line in lines]
        fwd.lines.append("")
    if all(s == "no observations yet" for s in statuses):
        fwd.status = "no observations yet"
        fwd.lines.append(
            "A monthly performance observation requires the holding period after a "
            "rebalance to elapse. None has. The first internal simulated rebalance "
            "is an operational result, not a performance one.")
    else:
        fwd.status = "; ".join(statuses)
    parts.append(fwd.render())
    parts.append("")

    parts.append("## What this report does not say")
    parts.append("")
    parts.append(NL.join([
        "- It does not claim an edge. The historical result is inconclusive and the "
        "forward record is empty.",
        "- It does not claim the broker integration works. It has never run.",
        "- It does not treat simulator fills as market evidence.",
        "- It does not combine the four sections into a single performance number, "
        "because they are different kinds of claim.",
    ]))
    return NL.join(parts) + NL
