# Statistics: what each number means, what it assumes, and what it cannot say

Three questions get confused with each other constantly, so they are kept apart here:

1. **Could this Sharpe ratio have come from noise?** — PSR.
2. **Could it have come from noise, given how many things we tried?** — DSR.
3. **Does it beat the benchmark?** — neither of the above. A paired test on the
   per-period difference, reported as `excess_summary`.

Question 3 is the investment question. PSR and DSR are absolute-performance tests and
answer it only by accident. The first real-data evaluation showed the two disagreeing
sharply: `mom_12_1` posted DSR 0.93 while its excess t-statistic against equal weight
was 0.37. A DSR-only gate at 0.95 would have come within a whisker of passing a
strategy with no measurable edge over the benchmark.

## Probabilistic Sharpe Ratio

Bailey & López de Prado (2012), *The Sharpe Ratio Efficient Frontier*, Journal of Risk
15(2).

    PSR(SR*) = Z[ (SR - SR*) * sqrt(n - 1) / sqrt(1 - g1*SR + (g2 - 1)/4 * SR^2) ]

`SR` is the **per-period** Sharpe (not annualised), `n` the number of periods, `g1`
skewness and `g2` kurtosis (non-excess). Implemented in `qm.stats.probabilistic_sharpe`.

Assumptions and limits:

- **Per-period, not annualised.** Monthly returns give a monthly Sharpe and `n` months.
  Annualising first would inflate the statistic by roughly sqrt(12). `qm.stats.sharpe`
  annualises for reporting; PSR deliberately does not, and the round trip through the
  factor log divides the annualisation back out.
- **Returns are treated as i.i.d.** Monthly equity returns are close enough for this to
  be usable and not close enough for the result to be precise. Serial correlation in a
  momentum book will bias PSR upward.
- **Short samples are weak.** With 47 months the statistic has wide error bars. It rises
  with `n` mechanically, so comparing PSR across windows of different length says more
  about the window than the strategy.

## Deflated Sharpe Ratio

Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*, Journal of Portfolio
Management 40(5). DSR is PSR measured against the Sharpe the **best of N useless
strategies** would be expected to show:

    E[max SR] ≈ sqrt(V) * [ (1 - γ) * Z^-1(1 - 1/N) + γ * Z^-1(1 - 1/(N·e)) ]
    DSR       = PSR(E[max SR])

with `γ` the Euler–Mascheroni constant (0.5772156649) and `V` the variance of the trial
Sharpe ratios. Implemented in `qm.stats.deflated_sharpe`.

### Independently reproduced

`tests/test_dsr_reference.py` rebuilds both formulas from scratch and compares them with
the module. It shares no code with `qm.stats`: the normal CDF comes from `math.erf`, the
inverse CDF from bisection, and the moments from explicit summation. It checks

- the reference toolkit itself against known values (Φ(1.95996) = 0.975, and so on);
- PSR against the module on a deliberately skewed, fat-tailed sample (|skew| > 0.3,
  kurtosis > 4) and against non-zero benchmarks;
- DSR against the module at N = 2, 7, 40 and 500;
- `E[max SR]` growing with N and scaling with sqrt(V);
- one **fully worked example** with every intermediate value written out, so the chain
  can be checked on a calculator: twelve alternating +3%/−1% monthly returns give
  sd 0.0208893187, SR 0.4787135539, kurtosis 5/9, denominator 0.9871864247,
  z 1.6083216 and PSR 0.9461176.

Writing the reference caught a real convention trap. The first version used *population*
skewness and kurtosis; the module consumes pandas' *bias-corrected Fisher* estimators.
On a twelve-point sample the two differ by about 0.16 in kurtosis — enough to move the
answer. The estimators are now written out explicitly rather than assumed.

## The effective trial count

DSR's `E[max SR]` assumes **N independent trials**. Ours are not independent: the
momentum variants are the same idea in different clothing. Measured on the panel, their
long–short returns correlate **0.73 on average pairwise** (0.88–0.94 among the three
momentum factors). Passing the raw count overstates how much searching really happened
and sets the bar too high.

`qm.stats.effective_trials` applies the standard correlation adjustment:

    N_eff = N / (1 + (N - 1) * rho_bar)

where `rho_bar` is the mean off-diagonal correlation of the trial return series. It
returns N when trials are uncorrelated and falls towards 1 as they become the same
strategy. Negative average correlation is clipped to zero, because anti-correlated
trials do not buy extra independent searches.

**Inputs**: a DataFrame of per-period trial returns, one column per trial. Not Sharpe
ratios — the correlation has to be computed on the return series, since a handful of
Sharpe scalars has no correlation structure to measure.

**Measured**: four momentum variants give **N_eff = 1.26**, not 4. The three strategies
plus benchmark in the first evaluation gave **N_eff ≈ 1.09**.

### Limitations, stated plainly

- **It is a heuristic, not a theorem.** The adjustment comes from the effective-sample-
  size literature and is exact only for an equicorrelated Gaussian structure. Real trial
  correlations are neither equal nor stationary.
- **It needs overlapping return series.** Trials run on different windows, or recorded
  only as a Sharpe in the factor log, cannot be correlated with each other, so for those
  the raw count is all there is.
- **It cannot see unrecorded trials.** Every judgement call made outside the factor log —
  choosing six features, choosing top-decile, choosing monthly — is a trial that neither
  N nor N_eff counts. Both are lower bounds on the real search.
- **The pool dominates the answer.** Holding N fixed at 15, DSR swings from **0.94 to
  0.02** purely on the dispersion of the trial Sharpes fed in. That makes pool
  composition a bigger lever than the trial count, and mixing incompatible strategy
  types — long–short factor spreads with net-of-cost top-decile books — is a real error
  that was present in an earlier version of the reporting.

Because of the last two points, **both numbers are always reported**: `DSR_rawN` is the
honest count of things tried, `DSR_effN` is the count the formula actually wants. Where
they disagree, the disagreement is the finding.

## Why the 0.95 threshold was not lowered

On synthetic data the best strategy reached DSR 0.17 against only 8 logged trials, which
suggested 0.95 might be unreachable. The correct response was to check the formula and
its inputs rather than move the bar, and doing so found that the *inputs* were wrong —
raw N for correlated trials, and a mixed Sharpe pool — not the threshold. The threshold
in `research/PREREGISTRATION.md` stands at 0.95, now applied to a documented effective
count, and no factor-lab run has been made for the purpose of manufacturing a
denominator.
