# Archived results (pre data-correction)

These are the original runs, preserved unchanged so the effect of the data
correction is auditable rather than asserted.

- `*_audit` — the data audit that returned BLOCKED: 115 of 721 tickers returned
  no data, member coverage 83%–99%.
- `*_evaluate` — the first exploratory evaluation on that data, run against the
  frozen specification at commit `ac1fc6a`. Both strategies inconclusive
  (`mom_12_1` primary excess +1.96%/yr, t +0.39; `blend` −0.77%/yr, t −0.16).

What changed afterwards: `qm/corporate_actions.py` added 18 verified symbol
renames, so those companies are now present during their actual membership
months instead of absent entirely. The frozen specification itself was NOT
changed — same windows, strategies, eligibility and costs — so the re-run is
comparable to these numbers.

The sealed holdout was not examined in either set.

## The published run (added later)

- `20261130T073400Z_evaluate` — the run behind the published result: `mom_12_1` primary
  excess +1.83%/yr, t +0.37, 47 months. Produced after the data correction, against the
  same frozen specification. Archived here because it previously existed only in the
  git-ignored `research/runs/`, so the run backing the headline number was not in the
  repository at all.

  It recorded `git: 44e6554-dirty`, meaning it was produced from an uncommitted tree.
  Its input price snapshot was not preserved. See [../../RESULTS.md](../../RESULTS.md)
  for what that means for reproducibility.

