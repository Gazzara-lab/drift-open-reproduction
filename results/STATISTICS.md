# Statistical Analysis — DRIFT vs BARE (MLRC 2026)

**Benchmark:** TELBench (n=1,000 paired instances)
**Models:** Qwen3-235B-a22b-2507 (both settings)
**Metric:** Span-level macro F1 score
**Date:** 2026-06-11

---

## 1. Overall Results

| Metric | BARE | DRIFT | Gap |
|--------|------|-------|-----|
| Mean F1 | 20.0% | 49.9% | **+29.9pp** |
| Median F1 | 0.0% | 50.0% | +30.0pp |
| Std Dev F1 | 31.4% | 32.4% | — |

## 2. Paired Statistical Tests

### Pairwise Outcomes

| Outcome | Count | Percentage |
|---------|-------|------------|
| DRIFT > BARE (DRIFT wins) | 617 | 61.7% |
| BARE > DRIFT (BARE wins) | 94 | 9.4% |
| Tie (equal F1) | 289 | 28.9% |
| **Total** | **1000** | **100%** |

**Win ratio (DRIFT:BARE):** 6.6:1

### Wilcoxon Signed-Rank Test

- **Test:** Wilcoxon signed-rank (two-sided, paired)
- **W statistic:** 18277.5
- **p-value (two-sided):** 3.81e-87
- **p-value (one-sided, DRIFT > BARE):** 1.91e-87
- **Non-zero differences:** 711 out of 1000
- **Interpretation:** The improvement is statistically significant at p < 0.001

### Bootstrap Confidence Interval

- **Method:** Non-parametric bootstrap with 10,000 resamples
- **Mean F1 gap:** 29.9pp
- **95% CI:** [27.6pp, 32.3pp]
- **CI width:** 4.7pp
- **Interpretation:** We are 95% confident the true mean improvement lies between 27.6pp and 32.3pp

### Effect Size (Cohen's d)

- **Cohen's d (paired):** 0.7995
- **Effect size category:** medium
- **Interpretation:** By Cohen's conventions (0.2=small, 0.5=medium, 0.8=large), this is a medium effect

---

## 3. Subgroup Analysis

### 3.1 By Difficulty

| Difficulty | n | BARE F1 | DRIFT F1 | Gap (pp) | Cohen's d | p-value | 95% CI (pp) |
|------------|---|---------|----------|----------|-----------|---------|-------------|
| easy | 600 | 21.5% | 54.4% | +32.9 | 0.796 | 1.95e-51 | [29.6, 36.1] |
| hard | 400 | 17.8% | 43.2% | +25.4 | 0.845 | 1.68e-38 | [22.5, 28.4] |

### 3.2 By Framework

| Framework | n | BARE F1 | DRIFT F1 | Gap (pp) | Cohen's d | p-value | 95% CI (pp) |
|-----------|---|---------|----------|----------|-----------|---------|-------------|
| miroflow | 489 | 23.6% | 53.5% | +30.0 | 0.761 | 2.46e-41 | [26.5, 33.4] |
| oagent | 511 | 16.6% | 46.5% | +29.8 | 0.842 | 8.82e-48 | [26.8, 32.8] |

### 3.3 By Benchmark (Source)

| Benchmark | n | BARE F1 | DRIFT F1 | Gap (pp) | Cohen's d | p-value | 95% CI (pp) |
|-----------|---|---------|----------|----------|-----------|---------|-------------|
| browsecomp | 373 | 22.0% | 47.7% | +25.7 | 0.725 | 2.93e-30 | [22.1, 29.3] |
| gaia | 348 | 20.8% | 52.1% | +31.4 | 0.843 | 4.39e-33 | [27.4, 35.3] |
| xbench | 279 | 16.4% | 50.1% | +33.7 | 0.849 | 3.07e-27 | [29.0, 38.3] |

### 3.4 By Number of Gold Error Spans

| Gold Count | n | BARE F1 | DRIFT F1 | Gap (pp) | Cohen's d | Wins/Losses/Ties | p-value | 95% CI (pp) |
|------------|---|---------|----------|----------|-----------|------------------|---------|-------------|
| 1 | 298 | 18.6% | 48.2% | +29.5 | 0.642 | 143/25/130 | 1.89e-20 | [24.3, 34.8] |
| 2 | 274 | 20.8% | 53.5% | +32.7 | 0.909 | 177/22/75 | 2.44e-28 | [28.4, 36.9] |
| 3 | 197 | 19.2% | 50.0% | +30.8 | 0.882 | 133/19/45 | 5.04e-20 | [25.9, 35.7] |
| 4 | 130 | 21.8% | 48.5% | +26.7 | 0.948 | 90/19/21 | 1.26e-15 | [21.8, 31.5] |
| 5+ | 101 | 21.5% | 46.9% | +25.5 | 0.988 | 74/9/18 | 4.64e-13 | [20.6, 30.4] |

### 3.5 By Agent Model

| Model | n | BARE F1 | DRIFT F1 | Gap (pp) | Cohen's d | p-value |
|-------|---|---------|----------|----------|-----------|---------|
| browsecomp-claude45 | 167 | 24.1% | 46.6% | +22.4 | 0.652 | 6.08e-13 |
| browsecomp-gemini25pro | 154 | 23.4% | 48.0% | +24.5 | 0.719 | 2.54e-13 |
| browsecomp-gpt5 | 52 | 10.9% | 50.3% | +39.4 | 1.000 | 8.27e-07 |
| gaia-val-claude45 | 132 | 14.4% | 43.2% | +28.8 | 0.778 | 2.98e-12 |
| gaia-val-gemini25 | 64 | 20.5% | 61.2% | +40.7 | 1.008 | 1.83e-08 |
| gaia-val-gemini25pro | 72 | 36.2% | 51.2% | +15.1 | 0.513 | 6.28e-05 |
| gaia-val-gpt5 | 80 | 17.6% | 60.4% | +42.7 | 1.196 | 4.22e-11 |
| xbench-claude45 | 100 | 10.1% | 43.3% | +33.3 | 0.961 | 1.12e-11 |
| xbench-gemini25pro | 106 | 23.1% | 49.3% | +26.1 | 0.658 | 5.01e-09 |
| xbench-gpt-5 | 35 | 22.4% | 63.0% | +40.6 | 1.014 | 2.54e-05 |
| xbench-gpt5 | 38 | 9.2% | 58.6% | +49.4 | 1.050 | 1.35e-05 |

---

## 4. Zero Predictions Analysis

A key difference between BARE and DRIFT is in the willingness to make predictions.
BARE frequently predicts **zero error spans** (the model declines to identify any errors),
while DRIFT's structured pipeline almost always produces at least one prediction.

### 4.1 Overall Zero-Prediction Counts

| Setting | pred_count = 0 | Percentage |
|---------|---------------|------------|
| BARE | 498 | 49.8% |
| DRIFT | 5 | 0.5% |

- **Only BARE predicts zero (DRIFT predicts ≥1):** 494 cases
- **Only DRIFT predicts zero (BARE predicts ≥1):** 1 cases
- **Both predict zero:** 4 cases

### 4.2 Zero Predictions by Subgroup

**By difficulty:**

| difficulty | n | BARE zero-pred | BARE % | DRIFT zero-pred | DRIFT % |
|----------|---|---------------|--------|----------------|---------|
| easy | 600 | 311 | 51.8% | 5 | 0.8% |
| hard | 400 | 187 | 46.8% | 0 | 0.0% |

**By framework:**

| framework | n | BARE zero-pred | BARE % | DRIFT zero-pred | DRIFT % |
|----------|---|---------------|--------|----------------|---------|
| miroflow | 489 | 218 | 44.6% | 0 | 0.0% |
| oagent | 511 | 280 | 54.8% | 5 | 1.0% |

**By bench:**

| bench | n | BARE zero-pred | BARE % | DRIFT zero-pred | DRIFT % |
|----------|---|---------------|--------|----------------|---------|
| browsecomp | 373 | 153 | 41.0% | 0 | 0.0% |
| gaia | 348 | 171 | 49.1% | 4 | 1.1% |
| xbench | 279 | 174 | 62.4% | 1 | 0.4% |

**By gold_count:**

| gold_count | n | BARE zero-pred | BARE % | DRIFT zero-pred | DRIFT % |
|----------|---|---------------|--------|----------------|---------|
| 1 | 298 | 167 | 56.0% | 0 | 0.0% |
| 2 | 274 | 143 | 52.2% | 4 | 1.5% |
| 3 | 197 | 96 | 48.7% | 1 | 0.5% |
| 4 | 130 | 57 | 43.9% | 0 | 0.0% |
| 5+ | 101 | 35 | 34.6% | 0 | 0.0% |

---

## 5. Summary of Key Findings

1. **The +30pp improvement is statistically robust.** Wilcoxon signed-rank test yields p = 3.81e-87 with DRIFT winning 617 out of 711 non-tied cases (win ratio 6.6:1).

2. **The effect is precisely estimated.** Bootstrap 95% CI for the mean gap is [27.6pp, 32.3pp] — a narrow interval confirming the ~30pp estimate.

3. **The effect size is medium (d = 0.799).** This indicates a practically meaningful improvement, not just statistical significance from large n.

4. **The improvement is consistent across subgroups.** All difficulty levels, frameworks, benchmarks, and gold count ranges show positive gaps with p < 0.001.

5. **BARE's primary failure mode is non-prediction.** 49.8% of BARE cases produce zero predictions vs. 0.5% for DRIFT. DRIFT's structured pipeline forces commitment to predictions.

---

*Analysis computed with scipy.stats (Wilcoxon) and numpy (bootstrap, 10,000 resamples, seed=42).*
*All tests are paired (same 1,000 TELBench instances evaluated under both settings).*
