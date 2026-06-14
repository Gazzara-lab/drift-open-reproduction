# Verification report

This package was subjected to an independent verification pass before release. This
document summarizes what was checked and how a reader can re-run the checks themselves.

## Scope

Verify that every quantitative claim in the paper is supported by the released data, that
the comparison to the original paper is accurate, and that the bibliography is correct.

## What was verified (and how to re-check it)

**1. Internal consistency — every reported number recomputed from raw data.**
All overall statistics (macro/micro metrics, Wilcoxon, bootstrap CI, Cohen's *d*,
win/loss/tie counts, zero-prediction rates) were recomputed directly from
`results/bare_2507_1000_eval.json` and `results/drift_2507_1000_eval.json`.

> Re-run: `python scripts/verify_numbers.py` — recomputes the headline numbers with no
> external data and asserts they match the published values and the per-file aggregates.
> Subgroup tables are re-derived by `python scripts/recompute_stats.py` (needs TELBench).

Result: macro F1 0.2003 (bare) / 0.4991 (DRIFT); gap +0.2989; Wilcoxon W = 18,277.5,
*p* = 3.81×10⁻⁸⁷; bootstrap 95% CI [0.2756, 0.3225]; Cohen's *d* = 0.7995;
win/loss/tie 617/94/289; empty-predictions 498/5. All consistent.

**2. External comparison — original paper values read from the source.**
The GPT-5.4 baseline (bare F1 33.93%, DRIFT F1 52.48%, gap 18.55pp, FEA 20.80%, easy-split
recall bare 34.0% / DRIFT 63.33%) was confirmed against Table 2 of arXiv:2606.02060 directly.
See [`paper_comparison/original_values_checked.md`](paper_comparison/original_values_checked.md),
which also documents a multi-model-average pitfall that was explicitly avoided.

**3. Methodology — apples-to-apples metric.**
The metric definitions (span match over string-ID sets; macro-F1 as the mean of
per-instance F1; FEA as first-span match) match the official DRIFT evaluation. The dataset
integrity (TELBench n=1000) and the "minimal modification" claim (only the auditor model
changes; bare ≈1 call, DRIFT ≈3 calls/instance) were checked against the run logs.

**4. Bibliography — checked entry by entry.**
An earlier draft contained three LLM-introduced citation errors (a non-existent Pineau
2018 entry, wrong authors/year for Sinha et al., and a hallucinated/misspelled author list
for Besta et al.). All three were corrected to verified sources, plus four minor fixes
(author initials, an arXiv id, effect-size wording, and an easy-split recall label). The
current bibliography (11 entries) is correct.

## Verdict

The science is sound and independently re-computable; the comparison to the original is
accurate; the bibliography is correct. The reproduction stands on its released artifacts.

*Nothing in this package depends on trusting the authors' word: the headline numbers are
re-derivable from the included per-instance data in one command.*
