"""The failure drill: make the real command fail on purpose, three ways.

`exit 0` on a successful run proves nothing about failure. The bug this file exists
for is the one that went unnoticed: every book aborted and `qm paper` still exited 0,
so a scheduler recorded success and nobody was told.

These tests drive the real `cli.cmd_paper`, not a stand-in, under three data
conditions. Only the clean run may produce fills.

| Condition | Expected |
|---|---|
| clean | fills written, no SystemExit |
| one required ticker missing its close | no fills, no equity mark, exit 2, alert |
| one ticker stale but valid-looking | no fills, no equity mark, exit 2, alert |

The stale case is the dangerous one. A missing ticker is conspicuous; a stale close
looks like a real price and gets traded on unless every required name is checked
individually against the expected session.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from qm import cli
from qm import cycle as cy
from qm import market_calendar as mcal
from qm.data import close_matrix, demo_ohlcv
from qm.features import month_ends
from qm.ledger import Ledger

NS = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}


@pytest.fixture(scope="module")
def clean_prices():
    """Synthetic prices whose last session is a real month-end.

    Wide enough that a top decile clears PAPER_RULES["min_names"], or every book
    would abort on universe size and the data checks would never be reached.
    """
    return close_matrix(demo_ohlcv(n_stocks=250, years=8))


def _args():
    return argparse.Namespace(demo=True, years=8, no_pit=False, broker="sim")


def _inside_window(px):
    asof = month_ends(px).max()
    start, _ = mcal.execution_window(
        asof, start_local=cy.PAPER_RULES["execution_window_local"][0],
        end_local=cy.PAPER_RULES["execution_window_local"][1],
        tz=cy.PAPER_RULES["execution_tz"])
    return asof, start + pd.Timedelta(minutes=1)


def _run(monkeypatch, tmp_path, px):
    """Drive the real `cli.cmd_paper` with `px`, inside the window, under tmp_path.

    `now` is forced inside the execution window so the window gate is satisfied and
    the data checks are what decide the outcome. The original `run_cycle` is captured
    before patching, since `cli.cy` is the same module object as `cy`.
    """
    monkeypatch.chdir(tmp_path)
    asof, now = _inside_window(px)
    original = cy.run_cycle
    monkeypatch.setattr(cli, "_load", lambda *a, **k: (None, px, None))
    monkeypatch.setattr(cli.cy, "run_cycle",
                        lambda *a, **k: original(*a, **{**k, "now": now}))
    return cli.cmd_paper(_args())


def _ledgers(tmp_path):
    return {s: Ledger(cy.version_for(s), root=tmp_path / "paper" / "demo")
            for s in sorted(cy.STRATEGIES)}


def _fills_and_marks(tmp_path):
    fills = marks = 0
    for led in _ledgers(tmp_path).values():
        fills += len(led.read("fill"))
        marks += len([s for s in led.read("snapshot") if "equity" in s])
    return fills, marks


# -- condition 1: clean ---------------------------------------------------------


def test_clean_data_produces_fills_and_does_not_raise(monkeypatch, tmp_path,
                                                      clean_prices):
    _run(monkeypatch, tmp_path, clean_prices)      # must not raise
    fills, marks = _fills_and_marks(tmp_path)
    assert fills > 0, "the clean run is the only one allowed to trade"
    assert marks > 0


# -- condition 2: one required ticker missing its close ------------------------


def test_one_missing_close_blocks_every_book(monkeypatch, tmp_path, clean_prices):
    px = clean_prices.copy()
    asof = month_ends(px).max()
    # A name that is in the universe and scored, but has no close on the session.
    victim = sorted(px.columns)[0]
    px.loc[asof, victim] = pd.NA

    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, px)
    assert exc.value.code == 2, "a failed run must report failure"

    fills, marks = _fills_and_marks(tmp_path)
    assert fills == 0, "no book may trade with a required close missing"
    assert marks == 0, "and no equity mark may be written from a stale book"
    alerts = list((tmp_path / "paper" / "alerts").glob("*_alert.txt"))
    assert alerts, "an alert must be delivered"
    body = alerts[0].read_text(encoding="utf-8")
    assert "aborted" in body


def test_the_missing_ticker_and_date_are_recorded(monkeypatch, tmp_path,
                                                  clean_prices):
    """The incident has to name the ticker, or the cause is not diagnosable."""
    px = clean_prices.copy()
    asof = month_ends(px).max()
    victim = sorted(px.columns)[0]
    px.loc[asof, victim] = pd.NA

    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, px)

    led = _ledgers(tmp_path)["mom_12_1"]
    aborts = [i for i in led.read("incident") if i.get("severity") == "abort"]
    assert aborts
    detail = aborts[-1]
    assert victim in str(detail.get("problem", "")) or any(
        d.get("ticker") == victim for d in detail.get("missing_closes", []))
    assert str(asof.date()) in str(detail.get("problem", ""))


# -- condition 3: one ticker stale but valid-looking --------------------------


def test_a_stale_but_plausible_close_blocks_every_book(monkeypatch, tmp_path,
                                                       clean_prices):
    """The dangerous case: the price looks real because it was real, last month.

    The whole-table staleness check cannot see this, because every other ticker is
    current and the table's newest date is unchanged.
    """
    px = clean_prices.copy()
    sessions = month_ends(px)
    asof = sessions.max()
    victim = sorted(px.columns)[1]
    # Stop updating this one a month before the signal session, leaving its last
    # observed price in place: a plausible number, from the wrong day.
    stop = sessions[-2]
    px.loc[px.index > stop, victim] = pd.NA

    # The coarse check is silent, which is exactly the problem.
    assert cy.check_staleness(px, now=asof) is None

    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, px)
    assert exc.value.code == 2

    fills, marks = _fills_and_marks(tmp_path)
    assert fills == 0 and marks == 0
    led = _ledgers(tmp_path)["mom_12_1"]
    problem = str([i for i in led.read("incident")
                   if i.get("severity") == "abort"][-1].get("problem"))
    assert victim in problem


def test_an_unchanged_price_that_was_observed_is_accepted(clean_prices):
    """A flat day is a real day. Only an absent bar is a failure."""
    px = clean_prices.copy()
    sessions = month_ends(px)
    asof = sessions.max()
    victim = sorted(px.columns)[2]
    px.loc[asof, victim] = px.loc[sessions[-2], victim]   # same price, observed today

    problem, detail = cy.check_required_closes(px, asof, [victim])
    assert problem is None and detail == []


def test_a_held_name_is_required_even_if_not_scored(clean_prices):
    """A position needs a mark even when it is not being traded."""
    px = clean_prices.copy()
    asof = month_ends(px).max()
    held = sorted(px.columns)[3]
    px.loc[asof, held] = pd.NA
    problem, detail = cy.check_required_closes(px, asof, [held])
    assert problem is not None
    assert detail[0]["ticker"] == held
    assert detail[0]["last_seen"] is not None, "the last date seen must be recorded"


# -- the scheduler definition --------------------------------------------------


def test_task_is_registered_disabled_and_never_catches_up():
    xml = ET.parse(Path("scripts") / "paper_task.xml").getroot()
    assert xml.find(".//t:Settings/t:Enabled", NS).text == "false", (
        "the task must be registered disabled")
    assert xml.find(".//t:StartWhenAvailable", NS).text == "false", (
        "a missed window must be skipped, never run late")


def test_task_expiry_is_after_the_final_run():
    """Windows will not start a task once the trigger's end boundary has passed."""
    xml = ET.parse(Path("scripts") / "paper_task.xml").getroot()
    start = pd.Timestamp(xml.find(".//t:StartBoundary", NS).text)
    end = pd.Timestamp(xml.find(".//t:EndBoundary", NS).text)
    assert end > start, "the expiry must be after the last intended run"


def test_task_runs_the_simulator_only():
    xml = ET.parse(Path("scripts") / "paper_task.xml").getroot()
    args = xml.find(".//t:Exec/t:Arguments", NS).text
    assert "paper_cycle.ps1" in args
    wrapper = (Path("scripts") / "paper_cycle.ps1").read_text(encoding="utf-8")
    assert "--broker sim" in wrapper, "a scheduled task must not touch the broker"
    assert "--broker alpaca" not in wrapper


def test_wrapper_passes_the_exit_code_through():
    """The bug was a scheduler seeing success while every book aborted."""
    wrapper = (Path("scripts") / "paper_cycle.ps1").read_text(encoding="utf-8")
    assert "$code = $LASTEXITCODE" in wrapper
    assert "exit $code" in wrapper
