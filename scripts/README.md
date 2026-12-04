# Scheduler

One wrapper, one task definition, and a deliberate failure drill.

## What it does and does not do

`paper_cycle.ps1` runs `qm paper --broker sim` and **passes the CLI's exit code back
to Windows**, so `LastTaskResult` is nonzero when a run fails. That is the whole point:
a run where every book aborted used to exit `0`, so a scheduler recorded success and
nobody was told.

It does **not** decide when to trade. The CLI owns the frozen execution window
(09:35–09:45 America/New_York on the session after the signal session), and a run
outside it aborts there. So a task that fires late **skips** the cycle rather than
catching it up — a late order would execute at a price the signal never saw.

It is **simulator only**. The broker leg is turned on by hand after acceptance passes,
never by a scheduled task.

## Installing

The task is registered **disabled**. Enable it only once the failure drill below has
been run and you have decided you want unattended runs.

```powershell
# Register, disabled, with an expiry AFTER the final intended run.
# Windows will not start a task once its trigger EndBoundary has passed, so the
# boundary must be later than the last run you want, not equal to it.
schtasks /Create /TN "quant-momentum paper" /XML scripts\paper_task.xml
schtasks /Change /TN "quant-momentum paper" /DISABLE

# Check it
schtasks /Query  /TN "quant-momentum paper" /V /FO LIST | Select-String "Status|Next Run|Last Result"

# Remove it
schtasks /Delete /TN "quant-momentum paper" /F
```

Three fields in `paper_task.xml` must be edited before registering:

- **`WorkingDirectory`** - ships as the placeholder `%QM_REPO%`. Replace it with your
  own checkout path. It is a placeholder on purpose: a committed absolute path would
  publish whoever's machine it came from, and `tests/test_scheduler.py` fails if one
  reappears.
- **`StartBoundary`** - local time, and it must fall inside the execution window on
  the target session.
- **`EndBoundary`** - after the last run you intend.

```powershell
# substitute your checkout, then register the local copy
(Get-Content scripts\paper_task.xml) -replace '%QM_REPO%', (Get-Location).Path |
  Set-Content scripts\paper_task.local.xml
schtasks /Create /TN "quant-momentum paper" /XML scripts\paper_task.local.xml
```

`paper_task.local.xml` is git-ignored, so your path stays on your machine.

The file is UTF-8. If `schtasks` rejects it (older builds insist on UTF-16):

```powershell
Get-Content scripts\paper_task.xml | Set-Content -Encoding Unicode scripts\paper_task.utf16.xml
schtasks /Create /TN "quant-momentum paper" /XML scripts\paper_task.utf16.xml
```

## The failure drill — run this before enabling anything

A success path proves nothing about failure. `pytest tests/test_scheduler.py` drives the
**real** `qm paper` command under three data conditions and asserts:

| Condition | Expected |
|---|---|
| clean data | fills written, exit `0` |
| one required ticker missing its close | **no fills, no equity mark**, exit `2`, alert written |
| one ticker stale but valid-looking | **no fills, no equity mark**, exit `2`, alert written |

The stale case is the dangerous one. A missing ticker is conspicuous; a stale close
looks like a real price and will be traded on unless something checks each required
name individually against the expected session.

To drive the wrapper itself rather than the CLI:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\paper_cycle.ps1
echo "exit code: $LASTEXITCODE"      # must be nonzero when the run fails
```
