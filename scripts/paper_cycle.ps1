<#
.SYNOPSIS
  Scheduler wrapper for one paper cycle. Simulator only.

.DESCRIPTION
  Runs `qm paper --broker sim` and passes the CLI's exit code back to Windows, so
  Task Scheduler's LastTaskResult is nonzero when a run fails. A wrapper that
  swallowed the code would reproduce exactly the bug this exists to fix: every book
  aborting while the scheduler recorded success.

  It does NOT decide when to trade. The CLI owns the frozen execution window, and a
  run outside it aborts there. That is deliberate: if this wrapper fires late, the
  cycle is skipped rather than caught up, because a late catch-up order would be
  executed at a price the signal never saw.

  Simulator only, by design. The broker leg is enabled by hand after acceptance
  passes, never by a scheduled task.

.PARAMETER RepoRoot
  The quant-momentum checkout. Defaults to this script's parent directory.

.PARAMETER Python
  Python to use. Defaults to `python` on PATH.
#>
[CmdletBinding()]
param(
  [string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $PSCommandPath)),
  [string]$Python = "python"
)

$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $RepoRoot

$logDir = Join-Path $RepoRoot "paper/logs"
if (-not (Test-Path -LiteralPath $logDir)) {
  New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}
$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd'T'HHmmss'Z'")
$log = Join-Path $logDir "$stamp`_paper.log"

"=== qm paper (simulator) started $stamp UTC ===" | Tee-Object -FilePath $log

& $Python -m qm.cli paper --broker sim 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE

"=== exit code $code ===" | Tee-Object -FilePath $log -Append

if ($code -ne 0) {
  # Surface it where a human will see it, in addition to the alert file the CLI
  # writes. An alert nobody receives is the same as no alert.
  $msg = "qm paper FAILED with exit code $code. See $log and paper/alerts/."
  Write-Error $msg
  try {
    Write-EventLog -LogName Application -Source "Application" -EventId 1000 `
      -EntryType Error -Message $msg -ErrorAction SilentlyContinue
  } catch {
    # Event log writes need a registered source; the alert file is the fallback.
  }
}

# Pass the code through so LastTaskResult reflects reality.
exit $code
