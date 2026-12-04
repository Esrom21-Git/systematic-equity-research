"""Exercise the actual CLI in a child process; only bars, wall clock and venue are simulated."""

import json
import os
import subprocess
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue

import numpy as np
import pandas as pd
import pytest

from qm import market_calendar as cal
from qm.cycle import STRATEGIES, version_for
from qm.ledger import Ledger
from qm.universe import members_on

SESSION = pd.Timestamp("2026-11-30")
MONTH = "2026-11"


@pytest.fixture(scope="module")
def raw_closes():
    # More than two years: the residual momentum signal needs a full burn-in.
    dates = cal.sessions_in_month(SESSION)
    last = dates[-2]
    idx = pd.bdate_range(end=last, periods=540).append(pd.DatetimeIndex([SESSION]))
    names = members_on(SESSION)
    rng = np.random.default_rng(1927)
    return pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (len(idx), len(names))).cumsum(axis=0)),
                        index=idx, columns=names)


@pytest.fixture
def receiver():
    received = Queue()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/alerts", received
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def make_replay(tmp_path, raw, mode):
    data = raw.copy()
    name = data.columns[0]
    if mode == "missing":
        data = data.drop(columns=name)  # symbol never arrives, including in the header
    elif mode == "stale":
        data.loc[SESSION, name] = np.nan  # previous session has a legitimate finite price
    elif mode == "clean":
        data.loc[SESSION, name] = data[name].iloc[-2]  # unchanged but actually observed today
    else:
        raise ValueError(mode)
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    data.to_parquet(fixture / "closes.parquet")
    clock = cal.execution_window(SESSION)[0] + pd.Timedelta(minutes=1)
    (fixture / "clock.txt").write_text(clock.isoformat(), encoding="utf-8")
    return fixture, name


def assert_fault_books(root, name):
    for strategy in STRATEGIES:
        records = Ledger(version_for(strategy), root=root).read()
        assert Counter(r["kind"] for r in records) == {"open": 1, "incident": 1}
        assert records[-1]["symbols"] == [name]
        assert records[-1]["expected_session"] == str(SESSION.date())


@pytest.mark.parametrize("mode", ["clean", "missing", "stale"])
def test_paper_cli_faults(tmp_path, raw_closes, receiver, mode):
    fixture, name = make_replay(tmp_path, raw_closes, mode)
    url, received = receiver
    env = dict(os.environ, QM_PAPER_ALERT_URL=url, NO_PROXY="127.0.0.1",
               PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, "-m", "qm.cli", "paper", "--broker", "sim",
                             "--sim-replay", str(fixture), "--signal-month", MONTH],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90)
    root = tmp_path / "paper/replay"
    assert not any((tmp_path / "paper" / version_for(s)).exists() for s in STRATEGIES)
    if mode == "clean":
        assert result.returncode == 0, result.stderr
        assert received.empty()
        for s in STRATEGIES:
            ledger = Ledger(version_for(s), root=root)
            assert ledger.read("order") and ledger.read("fill")
            assert len(ledger.read("snapshot")) == 1
            assert ledger.read("reconcile")[0]["mismatched"] == 0
        return
    assert result.returncode == 2, result.stderr
    alerts = [received.get(timeout=2) for _ in STRATEGIES]
    assert {a["strategy"] for a in alerts} == set(STRATEGIES)
    for a in alerts:
        assert a["cycle"] == MONTH
        assert name in a["problems"][0] and "2026-11-30" in a["problems"][0]
        assert ("2026-11-27" if mode == "stale" else "no previous") in a["problems"][0]
    assert_fault_books(root, name)


def test_disallow_replay_at_a_venue(tmp_path):
    from qm.cli import main

    with pytest.raises(SystemExit, match="simulator-only"):
        main(["paper", "--broker", "alpaca", "--sim-replay", str(tmp_path)])


def test_held_name_no_longer_in_universe_still_needs_a_mark(tmp_path, raw_closes):
    from qm import cycle
    from qm.broker import SimBroker

    ledger = Ledger("equal_weight-v1", root=tmp_path)
    ledger.open_ledger(100_000, {})
    ledger.append("fill", {"side": "buy", "qty": 1, "price": 100, "ticker": "DEPARTED"})
    panel, _ = cycle.prepare_panel(raw_closes, None)
    clock = cal.execution_window(SESSION)[0] + pd.Timedelta(minutes=1)
    out = cycle.run_cycle("equal_weight", panel, raw_closes, SESSION,
                          SimBroker(raw_closes.iloc[-1]), root=tmp_path, now=clock,
                          required_names=raw_closes.columns)
    assert out.failed and "DEPARTED" in out.incidents[0]
    assert not ledger.read("order") and not ledger.read("snapshot")
