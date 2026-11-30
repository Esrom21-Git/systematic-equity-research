"""Experiment tracking: every run saves its config, data fingerprint, git commit, and tables."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RUNS_DIR = Path("research") / "runs"


def git_commit() -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001 - not a git checkout, or git missing
        return None


def fingerprint(px: pd.DataFrame) -> dict:
    return {"tickers": int(px.shape[1]), "first_date": str(px.index[0].date()),
            "last_date": str(px.index[-1].date()),
            "checksum": float(round(px.iloc[-1].sum(skipna=True), 4))}


def save_run(kind: str, config: dict, px: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RUNS_DIR / f"{stamp}_{kind}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"kind": kind, "config": config, "data": fingerprint(px), "git": git_commit(),
            "created_utc": stamp}
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str))
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv")
    return out
