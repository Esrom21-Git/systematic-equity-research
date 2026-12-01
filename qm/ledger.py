"""Append-only ledger: our own record of what we decided and what happened.

The broker is a counterparty, not the system of record. Its view can be wrong, lag,
or silently change; ours is written once, never edited, and reconciled against theirs
every cycle. When the two disagree the disagreement is recorded as an incident rather
than resolved by overwriting our history.

Design rules, each of which exists to stop a specific way forward records get fudged:

- **Append-only.** Records are written with `append`, never rewritten in place. A
  correction is a new record that supersedes an earlier one, so the original decision
  stays visible. `verify()` re-reads the file and fails on any gap in the sequence.
- **Decisions before actions.** A `signal` record carries the target weights and the
  data fingerprint they were computed from, and is flushed to disk *before* any order
  is created. If the process dies mid-cycle, what we intended is already durable and
  cannot be rewritten to match what happened.
- **Deterministic order ids.** Every order's `client_order_id` is derived from
  (strategy version, cycle, ticker, side), so resubmitting the same intent is
  detectable instead of becoming a second position. This is the duplicate-order guard.
- **One file per strategy version.** A change to selection or execution rules starts a
  new ledger, so a forward record is never a blend of two specifications.

Nothing here talks to a broker or to the network.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

PAPER_DIR = Path("paper")
SCHEMA_VERSION = 1

# Record kinds. Anything not listed is rejected, so a typo cannot create a new
# silent category that later readers miss.
KINDS = (
    "open",          # ledger created: starting cash, strategy version, rules hash
    "signal",        # timestamped selection and target weights, before any order
    "integrity",     # LOCAL integrity record: selection hash + clocks. Not
                     # independent evidence; see the note in qm/cycle.py.
    "qualification", # a note on what earlier entries do and do not establish
    "explanation",   # an operator account of a known ledger/venue difference,
                     # which is what makes that difference "explained"
    "order",         # intent submitted to the broker
    "fill",          # broker-reported execution
    "cash",          # deposits, withdrawals, fees not attached to a fill
    "dividend",      # cash dividend received
    "snapshot",      # our computed positions and cash at a point in time
    "reconcile",     # comparison of our snapshot against the broker's
    "skip",          # a cycle deliberately not traded, with its reason. The month
                     # stays in reporting and no return is ever backfilled for it.
    "incident",      # anything operational that needs a human: staleness, mismatch
)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def client_order_id(version: str, cycle: str, ticker: str, side: str) -> str:
    """Deterministic id for one intended order.

    The same intent always produces the same id, so a retry after a crash or a
    double-run of the cycle is recognised by the broker as a duplicate rather than
    filling twice. Truncated to 32 chars because brokers limit the field.
    """
    raw = f"{version}|{cycle}|{ticker.upper()}|{side.lower()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


@dataclass
class Ledger:
    """One strategy version's forward record, stored as JSON lines."""

    version: str
    root: Path = PAPER_DIR
    _seq: int = field(default=0, init=False)

    @property
    def path(self) -> Path:
        return self.root / self.version / "ledger.jsonl"

    # -- writing ---------------------------------------------------------------

    def open_ledger(self, starting_cash: float, rules: dict[str, Any]) -> None:
        """Create the ledger. Refuses to touch one that already exists."""
        if self.path.exists():
            raise FileExistsError(
                f"{self.path} already exists. A new specification needs a new version, "
                f"so that a forward record is never a blend of two rule sets.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self.append("open", {
            "schema": SCHEMA_VERSION,
            "version": self.version,
            "starting_cash": float(starting_cash),
            "rules": rules,
            "rules_hash": hashlib.sha256(
                json.dumps(rules, sort_keys=True, default=str).encode()).hexdigest()[:16],
        })

    def append(self, kind: str, payload: dict[str, Any],
               cycle: str | None = None) -> dict[str, Any]:
        """Write one record and flush it, so a crash cannot lose a decision."""
        if kind not in KINDS:
            raise ValueError(f"unknown record kind {kind!r}; expected one of {KINDS}")
        if not self.path.exists() and kind != "open":
            raise FileNotFoundError(f"{self.path} does not exist; call open_ledger first")
        if self._seq == 0 and self.path.exists():
            self._seq = self._last_seq()
        self._seq += 1
        record = {"seq": self._seq, "ts": _utc(), "kind": kind,
                  "cycle": cycle, **payload}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()
        return record

    def _last_seq(self) -> int:
        last = 0
        for rec in self.read():
            last = max(last, int(rec.get("seq", 0)))
        return last

    # -- reading ---------------------------------------------------------------

    def read(self, kind: str | None = None, cycle: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    log.error("%s line %d is not valid JSON; ledger is corrupt", self.path, n)
                    raise
                if kind is not None and rec.get("kind") != kind:
                    continue
                if cycle is not None and rec.get("cycle") != cycle:
                    continue
                out.append(rec)
        return out

    def verify(self) -> list[str]:
        """Re-read the file and report anything that breaks the append-only contract."""
        problems = []
        records = self.read()
        if not records:
            return [f"{self.path} is empty or missing"]
        if records[0]["kind"] != "open":
            problems.append("first record is not 'open'")
        seqs = [r.get("seq") for r in records]
        if seqs != list(range(1, len(records) + 1)):
            problems.append(f"sequence is not 1..{len(records)} without gaps: "
                            f"found {len(set(seqs))} distinct of {len(records)}")
        times = [r.get("ts", "") for r in records]
        if times != sorted(times):
            problems.append("timestamps are not monotonically non-decreasing")
        return problems

    # -- derived state ---------------------------------------------------------

    def cycles(self) -> list[str]:
        seen = [r.get("cycle") for r in self.read() if r.get("cycle")]
        return sorted(set(seen))

    def submitted_order_ids(self) -> set[str]:
        """Every client_order_id we have already sent. The duplicate-order guard."""
        return {r["client_order_id"] for r in self.read("order")
                if r.get("client_order_id")}

    def positions(self) -> pd.Series:
        """Our own share count per ticker, from fills alone."""
        qty: dict[str, float] = {}
        for f in self.read("fill"):
            sign = 1.0 if f["side"] == "buy" else -1.0
            qty[f["ticker"]] = qty.get(f["ticker"], 0.0) + sign * float(f["qty"])
        held = {k: v for k, v in qty.items() if abs(v) > 1e-9}
        return pd.Series(held, dtype=float).sort_index()

    def cash(self) -> float:
        """Cash from the opening balance, fills, costs, dividends and adjustments."""
        total = 0.0
        for r in self.read():
            if r["kind"] == "open":
                total += float(r["starting_cash"])
            elif r["kind"] == "fill":
                sign = -1.0 if r["side"] == "buy" else 1.0
                total += sign * float(r["qty"]) * float(r["price"])
                total -= float(r.get("commission", 0.0) or 0.0)
            elif r["kind"] in ("cash", "dividend"):
                total += float(r["amount"])
        return total

    def snapshot(self, prices: pd.Series | None = None) -> dict[str, Any]:
        """Our view of the book: positions, cash, and equity if prices are supplied."""
        pos = self.positions()
        out: dict[str, Any] = {"positions": pos.to_dict(), "cash": self.cash()}
        if prices is not None and len(pos):
            marks = prices.reindex(pos.index)
            out["unpriced"] = sorted(marks[marks.isna()].index)
            out["market_value"] = float((pos * marks).dropna().sum())
            out["equity"] = out["market_value"] + out["cash"]
        elif prices is not None:
            out["unpriced"] = []
            out["market_value"] = 0.0
            out["equity"] = out["cash"]
        return out
