"""Generate an inert Windows task definition, or run its simulator-only action."""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from . import market_calendar as cal
from .cycle import PAPER_RULES
from .paper_alerts import alert

NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"


def isolated_dir(path: Path) -> Path:
    path = path.resolve()
    if any((parent / ".git").exists() for parent in (path, *path.parents)):
        raise ValueError("Choose a separate state directory outside a Git checkout.")
    return path


def task_xml(first: str, last: str, state: Path, *, replay: Path | None = None) -> bytes:
    """One absolute trigger per signal month. Never registers or enables a task."""
    months = pd.period_range(first, last, freq="M")
    if not 1 <= len(months) <= 12:
        raise ValueError("Specify 1 to 12 signal months and an explicit final month.")
    state = isolated_dir(state)
    task = ET.Element("Task", version="1.2", xmlns=NS)
    registration = ET.SubElement(task, "RegistrationInfo")
    ET.SubElement(registration, "Description").text = "Monthly QM simulator; no Alpaca execution."
    triggers = ET.SubElement(task, "Triggers")
    for month in months:
        session = cal.month_end_session(month.start_time)
        t0, t1 = cal.execution_window(session, *PAPER_RULES["execution_window_local"],
                                      tz=PAPER_RULES["execution_tz"])
        trigger = ET.SubElement(triggers, "TimeTrigger")
        ET.SubElement(trigger, "StartBoundary").text = t0.isoformat()
        ET.SubElement(trigger, "EndBoundary").text = t1.isoformat()
        ET.SubElement(trigger, "Enabled").text = "true"
    principals = ET.SubElement(task, "Principals")
    operator = ET.SubElement(principals, "Principal", id="Operator")
    domain = os.environ.get("USERDOMAIN")
    user = getpass.getuser()
    ET.SubElement(operator, "UserId").text = f"{domain}\\{user}" if domain else user
    ET.SubElement(operator, "LogonType").text = "InteractiveToken"
    ET.SubElement(operator, "RunLevel").text = "LeastPrivilege"
    settings = ET.SubElement(task, "Settings")
    for key, val in [("MultipleInstancesPolicy", "IgnoreNew"),
                     ("DisallowStartIfOnBatteries", "false"), ("StopIfGoingOnBatteries", "false"),
                     ("StartWhenAvailable", "false"), ("AllowStartOnDemand", "false"),
                     ("Enabled", "false"), ("ExecutionTimeLimit", "PT15M")]:
        ET.SubElement(settings, key).text = val
    action = ET.SubElement(ET.SubElement(task, "Actions", Context="Operator"), "Exec")
    ET.SubElement(action, "Command").text = sys.executable
    args = ["-m", "qm.paper_task", "run", "--state-dir", str(state)]
    if replay is not None:
        args += ["--sim-replay", str(replay.resolve())]
    ET.SubElement(action, "Arguments").text = subprocess.list2cmdline(args)
    ET.SubElement(action, "WorkingDirectory").text = str(state)
    ET.indent(task)
    return ET.tostring(task, encoding="utf-16", xml_declaration=True)


def run(state: Path, replay: Path | None) -> int:
    state = isolated_dir(state)
    state.mkdir(parents=True, exist_ok=True)
    config = state / "alert-url.txt"
    if config.exists():
        os.environ["QM_PAPER_ALERT_URL"] = config.read_text(encoding="utf-8-sig").strip()
    if not os.environ.get("QM_PAPER_ALERT_URL"):
        print("Missing alert receiver; no cycle started.", file=sys.stderr)
        return 2
    now = pd.Timestamp.now(tz="UTC") if replay is None else pd.Timestamp(
        (replay / "clock.txt").read_text().strip())
    local = now.tz_convert(PAPER_RULES["execution_tz"]).tz_localize(None)
    month = str(local.to_period("M") - 1)
    # Derive the signal month from the clock, never from the last downloaded bar.
    session = cal.month_end_session(pd.Period(month, freq="M").start_time)
    opening, closing = PAPER_RULES["execution_window_local"]
    where, _, _ = cal.window_state(session, now, start_local=opening, end_local=closing,
                                   tz=PAPER_RULES["execution_tz"])
    if where != "open":
        alert("scheduler", month, [f"Execution window is {where}; no cycle started."])
        return 2
    args = [sys.executable, "-m", "qm.cli", "paper", "--broker", "sim", "--signal-month", month]
    args += ["--isolated-sim"] if replay is None else ["--sim-replay", str(replay.resolve())]
    with (state / "paper-task.log").open("a", encoding="utf-8") as log:
        print(f"starting signal month {month} at {now.isoformat()}", file=log, flush=True)
        code = subprocess.run(args, cwd=state, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"exit={code}", file=log, flush=True)
    if code not in (0, 2):  # Guard failures already reported by the CLI.
        alert("scheduler", month, [f"Paper CLI exited {code}; see paper-task.log."])
    return code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render", help="write disabled task XML; no registration")
    render.add_argument("--first-signal-month", required=True)
    render.add_argument("--last-signal-month", required=True)
    render.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("run", help="run the simulator action; cannot use Alpaca")
    for p in (render, execute):
        p.add_argument("--state-dir", type=Path, required=True)
        p.add_argument("--sim-replay", type=Path, help="use an isolated offline fixture")
    a = parser.parse_args()
    if a.command == "render":
        xml = task_xml(a.first_signal_month, a.last_signal_month, a.state_dir, replay=a.sim_replay)
        with a.output.open("xb") as f:
            f.write(xml)
        print(f"Disabled task definition: {a.output}")
    else:
        try:
            code = run(a.state_dir, a.sim_replay)
        except Exception as exc:
            alert("scheduler", "startup", [f"Wrapper failed ({type(exc).__name__}); no retry."])
            code = 1
        raise SystemExit(code)


if __name__ == "__main__":
    main()
