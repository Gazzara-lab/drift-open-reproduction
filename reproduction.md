# Reproduction guide

Two levels: **(A) verify the released numbers** (30 seconds, no external data), and
**(B) reproduce the runs from scratch** (~6–8 hours, needs TELBench + an OpenRouter key).

---

## A. Verify the released numbers (no data download)

```bash
pip install -r requirements.txt
python scripts/verify_numbers.py        # recomputes headline stats from results/*_eval.json
python scripts/export_tables.py         # regenerates per_instance_predictions.csv + aggregate_metrics.json
```

`verify_numbers.py` recomputes macro/micro metrics, the Wilcoxon test, the bootstrap CI
(seed = 42), Cohen's *d*, win/loss/tie counts and zero-prediction rates straight from the
per-instance evaluation files, and asserts they match the published values and the original
paper's GPT-5.4 row. No API key, no dataset.

---

## B. Reproduce the evaluation from scratch

### Prerequisites
- Python 3.13 (runs were on 3.13.5; verification works on 3.12).
- An OpenRouter account and key: `export OPENROUTER_API_KEY=...`
- The upstream DRIFT framework and the TELBench dataset (below).

### 1. Install upstream DRIFT (unmodified, pinned)
```bash
git clone https://github.com/NJU-LINK/DRIFT
cd DRIFT
git checkout 1280b373b5af1954bf0577bf6d58b38e1bce341e   # v0.1.0
pip install -e .
cd ..
```

### 2. Get TELBench
Download from HuggingFace (`NJU-LINK/TELBench`), decrypt with the passphrase published by
the authors, verify the SHA-256, and place the 1,000-instance file under `data/TELBench/`.
The dataset is **not** redistributed in this repo.

### 3. Run both settings
```bash
python scripts/run_drift.py --setting all
# -> results/bare_2507_1000_eval.json
# -> results/drift_2507_1000_eval.json
```
`run_drift.py` only sets the OpenRouter environment and delegates to the official
`drift-eval` engine (the exact upstream commands live in `configs/qwen3_235b_openrouter.yaml`;
confirm them against the DRIFT v0.1.0 README). The **only** substantive change versus the
original is the auditor model (Qwen3-235B-a22b-2507 instead of GPT-5.4).

### 4. Recompute statistics and figures
```bash
python scripts/recompute_stats.py    # -> results/statistics_data.json + STATISTICS.md (subgroups need TELBench metadata)
python scripts/generate_figures.py   # -> results/figures/fig1..4.png
python scripts/export_tables.py      # -> results/per_instance_predictions.csv + aggregate_metrics.json
```

### 5. Build the paper (optional)
```bash
cd paper
tectonic main.tex      # or upload paper/ to Overleaf
```

---

## Expected outcome
- Macro F1: bare 20.0%, DRIFT 49.9% (gap +29.9pp).
- Wilcoxon *p* = 3.81×10⁻⁸⁷, 95% CI [27.6, 32.3]pp, Cohen's *d* = 0.80.
- Empty-prediction rate: bare 49.8% → DRIFT 0.5%.
- Total cost ~$3.70 (see `cost_report.md`); wall-clock ~6–8h, dominated by API latency.

Minor variation is expected from API-side routing/non-determinism; the treatment effect and
its statistical significance are stable.
