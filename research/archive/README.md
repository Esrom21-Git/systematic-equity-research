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
