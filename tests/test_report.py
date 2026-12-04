"""The report must keep four kinds of evidence apart and overclaim none of them."""

import json

import pandas as pd
import pytest

from qm import report as rp
from qm.ledger import Ledger


@pytest.fixture
def paper_root(tmp_path):
    led = Ledger("demo-v1", root=tmp_path)
    led.open_ledger(100_000.0, {"rule": "example"})
    return tmp_path


def test_forward_performance_refuses_to_compute_from_one_mark(paper_root):
    """One rebalance gives one mark. A return needs two."""
    led = Ledger("demo-v1", root=paper_root)
    led.append("snapshot", {"cash": 1.0, "equity": 100_000.0}, cycle="2026-11")
    status, lines = rp.forward_performance("demo-v1", root=paper_root)
    assert status == "no observations yet"
    assert any("needs two marks" in line for line in lines)


def test_forward_performance_reports_a_return_once_two_marks_exist(paper_root):
    led = Ledger("demo-v1", root=paper_root)
    led.append("snapshot", {"cash": 1.0, "equity": 100_000.0}, cycle="2026-11")
    led.append("snapshot", {"cash": 1.0, "equity": 102_000.0}, cycle="2026-12")
    status, lines = rp.forward_performance("demo-v1", root=paper_root)
    assert status == "1 monthly observation(s)"
    assert any("+2.00%" in line for line in lines)
    assert any("Too few observations" in line for line in lines)


def test_forward_section_is_empty_when_nothing_has_elapsed(paper_root):
    led = Ledger("demo-v1", root=paper_root)
    led.append("snapshot", {"cash": 1.0, "equity": 100_000.0}, cycle="2026-11")
    text = rp.build(["demo-v1"], root=paper_root)
    forward = text.split("## 4. Forward performance")[1]
    assert "no observations yet" in forward
    assert "operational result, not a performance one" in forward


def test_broker_section_is_marked_untested(paper_root):
    text = rp.build(["demo-v1"], root=paper_root)
    broker = text.split("## 3. Broker integration")[1].split("## 4.")[0]
    assert "UNTESTED" in broker
    assert "No acceptance run has been recorded" in broker
    assert "get_order_by_client_id" in broker


def test_simulator_section_disclaims_market_evidence(paper_root):
    text = rp.build(["demo-v1"], root=paper_root)
    sim = text.split("## 2. Simulator results")[1].split("## 3.")[0]
    assert "says nothing about markets" in sim
    assert "No venue is involved" in sim


def test_the_four_sections_are_present_and_ordered(paper_root):
    text = rp.build(["demo-v1"], root=paper_root)
    want = ["## 1. Historical findings", "## 2. Simulator results",
            "## 3. Broker integration", "## 4. Forward performance"]
    positions = [text.index(h) for h in want]
    assert positions == sorted(positions), "sections must stay in order"


def test_report_states_what_it_does_not_say(paper_root):
    text = rp.build(["demo-v1"], root=paper_root)
    tail = text.split("## What this report does not say")[1]
    assert "does not claim an edge" in tail
    assert "does not claim the broker integration works" in tail
    assert "does not combine the four sections" in tail


def test_historical_section_says_so_when_no_run_exists(paper_root, monkeypatch):
    monkeypatch.setattr(rp, "latest_run", lambda *a, **k: None)
    text = rp.build(["demo-v1"], root=paper_root)
    hist = text.split("## 1. Historical findings")[1].split("## 2.")[0]
    assert "no saved evaluation found" in hist
    assert "Run `qm evaluate`" in hist


def test_historical_figures_are_read_from_the_run_not_hardcoded(paper_root, tmp_path,
                                                               monkeypatch):
    """Writing the numbers into the source let them go stale once already."""
    run = tmp_path / "fake_evaluate"
    run.mkdir()
    pd.DataFrame(
        {"excess_ann": [0.1234], "t_stat": [9.87], "info_ratio": [1.5],
         "months": [42]}, index=["made_up_strategy"],
    ).to_csv(run / "primary_excess.csv")
    (run / "run.json").write_text(json.dumps({"git": "deadbeef"}), encoding="utf-8")
    monkeypatch.setattr(rp, "latest_run",
                        lambda *a, **k: {"path": str(run), "git": "deadbeef"})
    text = rp.build(["demo-v1"], root=paper_root)
    assert "made_up_strategy" in text, "figures must come from the saved run"
    assert "+12.34%" in text and "+9.87" in text
    assert "deadbeef" in text


def test_ledger_qualification_and_integrity_are_surfaced(paper_root):
    led = Ledger("demo-v1", root=paper_root)
    led.append("qualification", {"status": "operational test, NOT the formal record"},
               cycle="qualification")
    led.append("incident", {"severity": "alert", "problem": "something went wrong"},
               cycle="2026-11")
    text = rp.build(["demo-v1"], root=paper_root)
    assert "operational test, NOT the formal record" in text
    assert "something went wrong" in text
    assert "integrity OK" in text


def test_missing_ledger_is_reported_not_skipped(paper_root):
    text = rp.build(["demo-v1", "absent-v9"], root=paper_root)
    assert "`absent-v9`: no ledger." in text


# -- reproducibility -----------------------------------------------------------


def test_provenance_records_what_is_needed_to_regenerate(paper_root):
    text = rp.build(["demo-v1"], root=paper_root, run_id="2026-12-01_v1")
    prov = text.split("## 0. Provenance")[1].split("## 1.")[0]
    assert "2026-12-01_v1" in prov
    assert "Code commit" in prov
    assert "config hash" in prov, "the frozen rules must be identified by hash"
    assert "`demo-v1` records" in prov


def test_provenance_names_the_evaluation_data_fingerprint(paper_root, tmp_path,
                                                          monkeypatch):
    run = tmp_path / "fake_evaluate"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({
        "git": "cafed00d",
        "data": {"tickers": 606, "first_date": "2015-11-30",
                 "last_date": "2026-11-27", "checksum": 122195.7071},
    }), encoding="utf-8")
    monkeypatch.setattr(rp, "latest_run", lambda *a, **k: {
        "path": str(run), "git": "cafed00d",
        "data": {"tickers": 606, "first_date": "2015-11-30",
                 "last_date": "2026-11-27", "checksum": 122195.7071}})
    text = rp.build(["demo-v1"], root=paper_root, run_id="r1")
    assert "606 tickers" in text
    assert "122195.7071" in text
    assert "cafed00d" in text


def test_a_correction_names_what_it_supersedes_and_why(paper_root):
    text = rp.build(["demo-v1"], root=paper_root, run_id="2026-12-01_v2",
                    supersedes="2026-12-01_v1_report.md",
                    supersedes_reason="the historical table was read from a stale run.")
    assert "**Correction.**" in text
    assert "supersedes `2026-12-01_v1_report.md`" in text
    assert "stale run" in text
    assert "kept unchanged" in text
    prov = text.split("## 0. Provenance")[1].split("## 1.")[0]
    assert "Supersedes" in prov and "Reason for correction" in prov


def test_provenance_says_so_when_there_is_no_evaluation_run(paper_root, monkeypatch):
    monkeypatch.setattr(rp, "latest_run", lambda *a, **k: None)
    text = rp.build(["demo-v1"], root=paper_root, run_id="r1")
    assert "| Evaluation run | none found |" in text


# -- broker section cannot be promoted by a simulator run ----------------------


def _acceptance_ledger(root, broker_class, passed=True):
    from qm.acceptance import INTEGRATION_VERSION
    led = Ledger(INTEGRATION_VERSION, root=root)
    if not led.path.exists():
        led.open_ledger(0.0, {"purpose": "test"})
    cycle = "2026-12-01T000000Z"
    led.append("order", {"ticker": "SPY", "side": "buy", "qty": 1.0,
                         "client_order_id": "abc123"}, cycle=cycle)
    led.append("fill", {"ticker": "SPY", "side": "buy", "qty": 1.0, "price": 501.25,
                        "client_order_id": "abc123"}, cycle=cycle)
    led.append("reconcile", {"ticker": "SPY", "unwound": True,
                             "position_restored": 0.0,
                             "net_cash_cost": 0.5}, cycle=cycle)
    led.append("snapshot", {"broker_class": broker_class,
                            "venue_verified": broker_class == "AlpacaPaper",
                            "findings": ["position reconciles"],
                            "unverified": [], "passed": passed}, cycle=cycle)
    return led


def test_no_acceptance_run_keeps_broker_untested(tmp_path):
    verified, lines = rp.broker_evidence(root=tmp_path)
    assert not verified
    assert any("No acceptance run" in line for line in lines)


def test_a_simulator_run_cannot_promote_the_broker_section(tmp_path, paper_root):
    """Only a real venue run may change the status."""
    _acceptance_ledger(tmp_path, "SimBroker")
    verified, lines = rp.broker_evidence(root=tmp_path)
    assert not verified
    assert any("None ran against the live venue" in line for line in lines)


def test_broker_section_stays_untested_in_the_full_report(tmp_path, paper_root,
                                                          monkeypatch):
    """A simulator acceptance run must not flip the status in the assembled report."""
    real = rp.broker_evidence
    _acceptance_ledger(tmp_path, "SimBroker")
    monkeypatch.setattr(rp, "broker_evidence", lambda root=None: real(root=tmp_path))
    text = rp.build(["demo-v1"], root=paper_root, run_id="r1")
    section = text.split("## 3. Broker integration")[1].split("## 4.")[0]
    assert "UNTESTED" in section
    assert "None ran against the live venue" in section


def test_a_live_venue_run_reports_order_ids_and_execution(tmp_path):
    _acceptance_ledger(tmp_path, "AlpacaPaper")
    verified, lines = rp.broker_evidence(root=tmp_path)
    body = chr(10).join(lines)
    assert verified
    assert "abc123" in body, "broker-confirmed order id must be reported"
    assert "501.25" in body, "execution price must be reported"
    assert "net cash cost of the test" in body
    assert "position reconciles" in body


def test_a_failed_live_run_is_not_reported_as_verified(tmp_path):
    _acceptance_ledger(tmp_path, "AlpacaPaper", passed=False)
    verified, lines = rp.broker_evidence(root=tmp_path)
    assert not verified
    assert any("FAIL" in line for line in lines)


# -- skipped cycles stay in the record ----------------------------------------


def test_an_unvalued_skip_reports_na_not_zero(paper_root):
    """No portfolio means N/A. It does not mean the month returned zero."""
    led = Ledger("demo-v1", root=paper_root)
    led.append("skip", {"reason": "skipped: broker acceptance incomplete",
                        "traded": False, "valued": False,
                        "include_in_reporting": True}, cycle="2026-12")
    text = rp.build(["demo-v1"], root=paper_root, run_id="r1")
    forward = text.split("## 4. Forward performance")[1]
    assert "skipped: broker acceptance incomplete" in forward
    assert "N/A - no portfolio had started" in forward
    assert "not that the month returned zero" in forward


def test_a_skip_with_holdings_still_carries_its_return(paper_root):
    """A book that fell with no trades still fell.

    The skip explains why nothing traded; the valuation says what happened. Omitting
    it would understate drawdowns and flatter the record.
    """
    led = Ledger("demo-v1", root=paper_root)
    led.append("fill", {"ticker": "AAA", "side": "buy", "qty": 100.0, "price": 1000.0},
               cycle="2026-11")
    led.append("snapshot", {"cash": 0.0, "equity": 100_000.0}, cycle="2026-11")
    led.append("snapshot", {"cash": 0.0, "equity": 97_000.0, "valuation_only": True},
               cycle="2026-12")
    led.append("skip", {"reason": "acceptance incomplete", "traded": False,
                        "valued": True}, cycle="2026-12")
    text = rp.build(["demo-v1"], root=paper_root, run_id="r1")
    forward = text.split("## 4. Forward performance")[1]
    assert "marked to market" in forward
    assert "-3.00%" in forward, "the month returned -3% even though nothing traded"
    status, _ = rp.forward_performance("demo-v1", root=paper_root)
    assert status == "1 monthly observation(s)"


def test_a_skip_does_not_create_an_equity_mark(paper_root):
    """A skipped month must not become a flat return."""
    led = Ledger("demo-v1", root=paper_root)
    led.append("snapshot", {"cash": 1.0, "equity": 100_000.0}, cycle="2026-11")
    led.append("skip", {"reason": "acceptance incomplete", "valued": False},
               cycle="2026-12")
    status, _ = rp.forward_performance("demo-v1", root=paper_root)
    assert status == "no observations yet", (
        "a skip with no holdings is not a mark; only a valuation is")


def test_skips_are_listed_in_the_simulator_section_too(paper_root):
    led = Ledger("demo-v1", root=paper_root)
    led.append("skip", {"reason": "acceptance incomplete", "valued": False},
               cycle="2026-12")
    text = rp.build(["demo-v1"], root=paper_root, run_id="r1")
    sim = text.split("## 2. Simulator results")[1].split("## 3.")[0]
    assert "2026-12 skipped" in sim
    assert "no portfolio, so no valuation" in sim


# -- a held book must not be skipped without a valuation -----------------------


def test_skip_refuses_when_a_held_book_cannot_be_valued(tmp_path, monkeypatch):
    """Recording an unvalued skip on a live book would hide that month's return."""
    import argparse

    import pandas as pd

    from qm import cli
    from qm import cycle as cy

    monkeypatch.chdir(tmp_path)
    for strategy in sorted(cy.STRATEGIES):
        led = Ledger(cy.version_for(strategy))
        led.open_ledger(100_000.0, {"strategy": strategy})
        led.append("fill", {"ticker": "AAA", "side": "buy", "qty": 1.0,
                            "price": 100.0}, cycle="2027-05")

    # Prices that stop before the month we are asked to skip.
    idx = pd.bdate_range("2027-05-03", "2027-05-28")
    monkeypatch.setattr(cli, "_load",
                        lambda *a, **k: (None, pd.DataFrame({"AAA": 1.0}, index=idx),
                                         None))
    args = argparse.Namespace(cycle="2027-06", reason="test", demo=False, years=10,
                              no_pit=False)
    with pytest.raises(SystemExit, match="cannot value"):
        cli.cmd_skip(args)


def test_skip_values_a_held_book_when_the_bar_exists(tmp_path, monkeypatch):
    import argparse

    import pandas as pd

    from qm import cli
    from qm import cycle as cy
    from qm import market_calendar as mcal

    monkeypatch.chdir(tmp_path)
    for strategy in sorted(cy.STRATEGIES):
        led = Ledger(cy.version_for(strategy))
        led.open_ledger(100_000.0, {"strategy": strategy})
        led.append("fill", {"ticker": "AAA", "side": "buy", "qty": 100.0,
                            "price": 1000.0}, cycle="2027-05")

    session = mcal.month_end_session(pd.Timestamp("2027-06-15"))
    idx = pd.DatetimeIndex([session])
    monkeypatch.setattr(cli, "_load",
                        lambda *a, **k: (None, pd.DataFrame({"AAA": [970.0]}, index=idx),
                                         None))
    args = argparse.Namespace(cycle="2027-06", reason="acceptance incomplete",
                              demo=False, years=10, no_pit=False)
    cli.cmd_skip(args)

    led = Ledger(cy.version_for("blend"))
    snap = [s for s in led.read("snapshot") if s.get("valuation_only")]
    assert len(snap) == 1
    # 100 shares at 970 against a 100,000 basis: the month lost 3% with no trades.
    assert snap[0]["equity"] == pytest.approx(97_000.0)
    skip = led.read("skip")[0]
    assert skip["valued"] is True
    assert "real return" in skip["valuation_note"]


# -- rehearsal history must not vanish when the formal suffix moves ------------


def test_discover_finds_every_ledger_not_just_the_formal_one(tmp_path):
    from qm.ledger import Ledger as L
    for v in ("mom_12_1-v1", "mom_12_1-v2", "blend-v1"):
        led = L(v, root=tmp_path)
        led.open_ledger(100_000.0, {"v": v})
    assert rp.discover_versions(tmp_path) == ["blend-v1", "mom_12_1-v1", "mom_12_1-v2"]


def test_discover_ignores_directories_without_a_ledger(tmp_path):
    (tmp_path / "not-a-ledger").mkdir()
    assert rp.discover_versions(tmp_path) == []


def test_versions_are_labelled_rehearsal_or_formal():
    assert rp.version_label("mom_12_1-v2", "v2") == "formal"
    assert rp.version_label("mom_12_1-v1", "v2") == "rehearsal"


def test_rehearsal_fills_are_excluded_from_forward_performance(tmp_path):
    """November's simulator balances must never count as an opening position."""
    from qm.cycle import VERSION_SUFFIX
    from qm.ledger import Ledger as L

    rehearsal = L(f"demo-v{int(VERSION_SUFFIX[1:]) - 1}", root=tmp_path)
    rehearsal.open_ledger(100_000.0, {"purpose": "rehearsal"})
    rehearsal.append("fill", {"ticker": "AAA", "side": "buy", "qty": 49.0,
                              "price": 100.0}, cycle="2026-11")
    rehearsal.append("snapshot", {"cash": 1.0, "equity": 99_000.0}, cycle="2026-11")
    rehearsal.append("snapshot", {"cash": 1.0, "equity": 95_000.0}, cycle="2026-12")

    formal = L(f"demo-{VERSION_SUFFIX}", root=tmp_path)
    formal.open_ledger(100_000.0, {"purpose": "formal"})

    text = rp.build(rp.discover_versions(tmp_path), root=tmp_path, run_id="r1")
    forward = text.split("## 4. Forward performance")[1]
    assert "Rehearsal ledgers are excluded" in forward
    assert "no observations yet" in forward, (
        "the rehearsal's two marks must not become a forward return")
    sim = text.split("## 2. Simulator results")[1].split("## 3.")[0]
    assert "(rehearsal)" in sim, "but the history stays visible"
