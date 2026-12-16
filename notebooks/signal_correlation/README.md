# Signal correlation between condition-averaged rate timelines

Do two units' **mean responses to a fixation have the same shape**, and does
that depend on what the animal was looking at?

## How this differs from `../pair_spike_coordination/`

| | spike coordination | this notebook |
|---|---|---|
| input | per-fixation 1 ms spike trains | condition-averaged 10 ms rate timelines |
| measures | do they fire together on the *same* fixation | do their mean responses have the same *shape* |
| quantity | **noise** correlation | **signal** correlation |
| null | circular shift within fixation | cross-session unit pairing |

Averaging over fixations removes trial-by-trial covariation entirely, so nothing
here is noise correlation. The two are independent: a pair can share a response
profile and be independent trial to trial, or the reverse. Section 5 asks
whether they are related in this data.

## Why the null has to be another unit

Every unit is fixation-locked, so every mean timeline has structure around
fixation onset and any two of them correlate before shared tuning is involved. A
null that only scrambles time would confirm that trivial structure rather than
test the interesting claim.

The null is a **cross-session pairing**: unit A against a unit of the same region
recorded on a *different* session — fixation-locked, real, same pipeline, but
sharing no session, array or behaviour.

## The confound that decides this analysis

A mean timeline estimated from 168 fixations is noisier than one from 1169, and
a correlation between two noisy estimates is attenuated towards zero.
Interactive-face fixations outnumber the others ~6:1, so interactive-face
timelines are the cleanest and correlate best with anything.

The cross-session null does **not** absorb this — the null partner shares no
tuning, so its correlation sits near zero whatever the trial count.

Spearman's correction for attenuation is the textbook remedy and is **not usable
here**: it needs each timeline's reliability, and these means are smoothed before
averaging while the SEMs are not correspondingly reduced, so the estimate comes
out negative for most units. `estimate_timeline_reliability` computes it anyway
as a diagnostic that reports the problem rather than hiding it.

**Stratification is used instead.** The interactive-to-object trial-count ratio
ranges from ~1 to ~16 across pairs, so the comparison is repeated inside strata:
shared tuning predicts a flat difference, estimation noise predicts one that
grows with the ratio.

## Running it

```bash
conda run -n gaze_processing python notebooks/signal_correlation/_build_notebook.py
```

Reads the combined ±500 ms 10 ms-binned condition averages — the same export the
population PCA and mRNN use — plus the selective-unit calls and, for section 5,
the per-session outputs from `../pair_spike_coordination/`.

## Caveats

1. Trial-count imbalance is the dominant methodological problem; stratification
   controls it but does not remove it. A properly matched comparison needs the
   per-trial data re-averaged at matched counts.
2. Cross-region pairs are far fewer and noisier; treat those panels as weak.
3. The reliability estimate is negative for most units because the timelines are
   smoothed. Diagnostic only.

## Manuscript panels

From the repository root, run
`conda run -n gaze_processing python notebooks/signal_correlation/export_paper.py`.
It caches the (expensive, ~7 minute) pairwise crosscorrelations to
`pair_correlations_cache.pkl` next to the figures on first run and reuses that
cache on every later run; delete it to force a recompute. The PDF and 400 dpi
PNG files, plus the CSVs below, go in `figures/paper` under the signal
correlation output directory.

- **A** (`A_signal_schematic`) is a minimalist schematic, not a data figure.
  Neuron 1 and neuron 2 each get their own tick-free axis; neuron 2's whole
  axes box is shifted left of neuron 1's by a fixed fraction of the figure
  (visually encoding the `TAU_MS` lag) and the two are linked by dotted guides
  and an arrow labelled τ. Two centre sub-columns, "Int face" and "Non-int
  face" under a shared "Neural pair crosscorrelations" heading, each stack two
  example crosscorrelation traces (from `EXAMPLES`), a three-dot vertical
  ellipsis, and one more representative trace standing in for the rest of the
  region's pairs.
- **B** (`B_signal_boxplots`) is one box per region x condition (no fliers):
  the within-pair, null-corrected mean correlation over ±250 ms
  (`WINDOW_METRIC`, the window mean, not zero lag — see the module docstring
  for why). The mean marker is a filled black diamond where that distribution
  is significantly different from zero (paired Wilcoxon vs 0, FDR-corrected
  across all 12 region x condition cells; written to
  `B_signal_boxplots_zero_stats.csv`, alongside the same test on the zero-lag
  metric for comparison) and a hollow white diamond otherwise. Horizontal
  brackets with asterisks mark FDR-corrected between-condition contrasts
  (`B_signal_boxplots_stats.csv`).
- **C** (`C_signal_traces`) is the four regions' lag-resolved null-corrected
  correlation, one panel per region with linked y-axes and its own "Lag (ms)"
  label. A row of small square markers below the traces flags lags where the
  three conditions differ (Friedman test per lag bin, needs >= 10 pairs with
  non-identical values, FDR-pooled across all region x bin tests —
  `C_signal_traces_bin_stats.csv`).
